"""FP8 Engram tables for a Hy4-flash FITQ 2.0 package.

    python3 -m quantization.mcq.engram_fp8 write --source SNAPSHOT --output DIR
    python3 -m quantization.mcq.engram_fp8 attach --tables DIR --package PACKAGE
    python3 -m quantization.mcq.engram_fp8 check --source SNAPSHOT --tables DIR [--blocks N]

The engine reads Engram rows in FP8 only, and a FITQ 2.0 package has its tables in BF16. ``write`` converts the tables
of the original checkpoint: one ``engram-fp8-layer-*-part-00000.safetensors`` per table and ``engram-fp8.json``, which
names the checkpoint and the SHA256 of every BF16 table. Every row is decoded and compared with the source model's own
expression. ``attach`` copies the tables into a finished package and declares them in its ``cuteafd.json``. It refuses
a package made from another checkpoint, or whose own BF16 tables have another SHA256.

``check`` converts blocks of each table again and compares their bytes with ``--tables``: a directory ``write`` made,
or a package with FP8 tables in one file each.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct

import torch

from . import fitq2, fitq2_verify
from .mc_package import mc_manifest
from .source import SnapshotSource

SCHEMA = "cuteafd-engram-fp8-v1"
MANIFEST = "engram-fp8.json"
TENSOR = "model.layers.{}.engram_layer.multi_head_embedding.embedding.weight"
WIDTH = 96
ROW_BYTES = mc_manifest.ENGRAM_ROW_BYTES
BLOCK_ROWS = 65_536
COPY_BYTES = 64 << 20
# The Transformers commit whose `_fp8_round_trip` `pack_rows` follows.
REFERENCE_REVISION = "c2ec850510a37978ea83df226589623d5f2be776"


def pack_rows(values):
    """BF16 ``[rows, 96]`` -> U8 ``[rows, 100]``: E4M3 codes, then the row's BF16 scale as F32."""
    if values.dtype != torch.bfloat16 or values.ndim != 2 or values.shape[1] != WIDTH:
        raise ValueError("Engram rows are BF16 [rows, 96]")
    if not torch.isfinite(values).all():
        raise ValueError("an Engram row is not finite")
    largest = torch.finfo(torch.float8_e4m3fn).max
    scale = values.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / largest
    codes = (values / scale).clamp(-largest, largest).to(torch.float8_e4m3fn)
    expected = values + (codes.to(torch.bfloat16) * scale - values)   # the source model's expression
    codes = codes.view(torch.uint8)
    # That expression can change the sign of a zero.
    codes = torch.where(codes & 0x7F == 0, torch.signbit(expected).to(torch.uint8) << 7, codes)
    packed = torch.cat((codes, scale.float().view(torch.uint8)), dim=1)
    if not torch.equal(unpack_rows(packed).view(torch.int16), expected.view(torch.int16)):
        raise ValueError("an FP8 Engram row does not decode to the source model's value")
    return packed


def unpack_rows(packed):
    """The engine's decode: BF16(F32 code * scale)."""
    codes = packed[:, :WIDTH].contiguous().view(torch.float8_e4m3fn).float()
    return (codes * packed[:, WIDTH:].clone(memory_format=torch.contiguous_format).view(torch.float32)).to(torch.bfloat16)


def table_layers(snapshot):
    """Zero-based layer -> rows of its table, from the config."""
    config = json.loads((snapshot / "config.json").read_text())
    if config["model_type"] != "hy_v4_flash":
        raise ValueError(f"not a Hy4-flash checkpoint: {config['model_type']}")
    text = config["text_config"]
    sizes = text["engram_layer_head_vocab_sizes"]
    return {number - 1: sum(map(sum, sizes[str(number)])) for number in sorted(text["engram_layer_ids"])}


def _pool(workers):
    # Each block is one thread's work: PyTorch's own CPU threads have crashed (#1249).
    return ThreadPoolExecutor(workers, initializer=torch.set_num_threads, initargs=(1,))


def _table(inventory, layer, rows):
    extent = inventory[TENSOR.format(layer)]
    if extent.dtype != "BF16" or extent.shape != (rows, WIDTH):
        raise ValueError(f"{extent.name} is {extent.dtype} {extent.shape}, the config expects BF16 {(rows, WIDTH)}")
    return extent


def _read(source, fd, extent):
    raw = bytearray(source._exact(fd, extent.nbytes, extent.offset, extent.file))
    return raw, torch.frombuffer(raw, dtype=torch.bfloat16).reshape(extent.shape)


def _header(tensors, metadata):
    """Safetensors length and header. ``tensors`` maps names to dtype, shape and bytes, in file order."""
    header, end = {"__metadata__": metadata}, 0
    for name, (dtype, shape, size) in tensors.items():
        header[name] = dict(dtype=dtype, shape=list(shape), data_offsets=[end, end + size])
        end += size
    text = json.dumps(header, sort_keys=True, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text


class _File:
    """A file with its SHA256 (``expected``, if given), complete only under its own name."""
    def __init__(self, path, expected=None):
        self.expected = expected
        self.path, self.partial, self.digest = path, path.with_name(path.name + ".partial"), hashlib.sha256()

    def __enter__(self):
        self.stream = self.partial.open("xb")
        return self

    def write(self, data):
        self.stream.write(data)
        self.digest.update(data)

    def __exit__(self, kind, *_):
        with self.stream:
            self.stream.flush()
            os.fsync(self.stream.fileno())
        if kind is None:
            if self.expected not in (None, self.digest.hexdigest()):
                raise ValueError(f"{self.path.name} has SHA256 {self.digest.hexdigest()}, declared is {self.expected}")
            self.partial.rename(self.path)


def _write_table(source, extent, layer, output, pool, workers):
    rows = extent.shape[0]
    tensor, file = mc_manifest.engram_part_names(extent.name, layer, 0)
    original = hashlib.sha256()
    metadata = dict(engram_layout=mc_manifest.ENGRAM_LAYOUT, row_start="0")
    fd = source.open_file(extent.file)

    def convert(start):
        raw, values = _read(source, fd, extent.rows(start, min(start + BLOCK_ROWS, rows)))
        return raw, pack_rows(values).numpy()

    try:
        with _File(output / file) as out:
            out.write(_header({tensor: ("U8", (rows, ROW_BYTES), rows * ROW_BYTES)}, metadata))
            step = BLOCK_ROWS * workers * 2
            for first in range(0, rows, step):
                for raw, packed in pool.map(convert, range(first, min(first + step, rows), BLOCK_ROWS)):
                    original.update(raw)
                    out.write(packed)
        source.check_file(extent.file, fd)
    finally:
        os.close(fd)
    return dict(tensor=extent.name, sha256=original.hexdigest(),
                parts=[dict(tensor=tensor, file=file, rows=rows, sha256=out.digest.hexdigest())])


def write(snapshot, output, *, workers=8):
    source, output = SnapshotSource(snapshot), Path(output)
    if not source.repo or not source.revision:
        raise ValueError("the source must be a Hugging Face cache snapshot, which names its repository and revision")
    inventory, layers = source.inventory(), table_layers(source.snapshot)
    tables = {layer: _table(inventory, layer, rows) for layer, rows in layers.items()}
    output.mkdir(parents=True)
    with _pool(workers) as pool:
        entries = [_write_table(source, extent, layer, output, pool, workers) for layer, extent in tables.items()]
    engram = dict(layout=mc_manifest.ENGRAM_LAYOUT, row_bytes=ROW_BYTES, code_dtype="F8_E4M3", scale_dtype="F32",
                  recipe=f"{mc_manifest.ENGRAM_RECIPE}; reference={REFERENCE_REVISION}", layers=entries)
    mc_manifest.validate_engram_fp8(engram, strict=True)
    # Last: without it the tables are not complete.
    (output / MANIFEST).write_text(json.dumps(
        dict(schema=SCHEMA, source=dict(repo=source.repo, revision=source.revision), engram_fp8=engram), indent=1) + "\n")
    return engram


def _declared(tables):
    """``(source, engram_fp8)`` of a directory `write` made, an MC package or a FITQ 2.0 package."""
    path = next((tables / name for name in (MANIFEST, mc_manifest.MANIFEST, fitq2.ADDENDUM) if (tables / name).is_file()), None)
    if path is None:
        raise ValueError(f"{tables} declares no FP8 Engram tables")
    document = json.loads(path.read_text())
    engram = document.get("engram_fp8")
    if engram is None:
        raise ValueError(f"{path} declares no FP8 Engram tables")
    if path.name == fitq2.ADDENDUM:
        if engram.get("source") != document["source"]:
            raise ValueError(f"{path}: engram_fp8 was made from {engram.get('source')}, the package from {document['source']}")
        engram = {key: value for key, value in engram.items() if key != "source"}
    return document["source"], mc_manifest.validate_engram_fp8(engram)


def attach(tables, package):
    """Add the tables `write` made to a finished FITQ 2.0 package: the files beside the base (in no index), then the
    entry in ``cuteafd.json``. Every file is read whole and must have its declared SHA256. The base, its manifest and
    its signature do not change.

    An offline step for one writer. Replacing ``cuteafd.json`` commits it: until then the package has no FP8 tables,
    even if some files are in place. Killed before that, or if the fsync after it fails: remove ``.engram-fp8.partial``
    if it is there, and run it again. Files in place with the declared SHA256 are kept."""
    tables, package = Path(tables), Path(package)
    source, engram = _declared(tables)
    document = json.loads((package / fitq2.ADDENDUM).read_text())
    meta = json.loads((package / fitq2.MANIFEST).read_text())["meta"]
    weight_map = json.loads((package / fitq2.INDEX).read_text())["weight_map"]
    entry = dict(engram, source=source)
    if document.get("engram_fp8", entry) != entry:
        raise ValueError(f"{package / fitq2.ADDENDUM} declares other FP8 Engram tables")
    data = fitq2.extend_addendum(document, engram_fp8=entry)
    check = fitq2_verify.Check()
    fitq2_verify.engram_fp8(check, tables, entry, document["source"], meta["tensor_sha256"], weight_map)
    check.done("engram_fp8")
    staged = package / ".engram-fp8.partial"
    if staged.exists():
        raise ValueError(f"{staged} is there: another attach is running or was killed. If none is running, remove it")
    staged.mkdir()
    try:
        for part in (part for layer in engram["layers"] for part in layer["parts"]):
            path = package / part["file"]
            if path.exists():
                with path.open("rb") as file:
                    if hashlib.file_digest(file, "sha256").hexdigest() != part["sha256"]:
                        raise ValueError(f"{path} is there with other content")
                continue
            with (tables / path.name).open("rb") as stored, _File(staged / path.name, part["sha256"]) as out:
                while block := stored.read(COPY_BYTES):
                    out.write(block)
            out.path.rename(path)
    finally:
        shutil.rmtree(staged)
    fitq2.fsync_directory(package)
    # Last: without it the package has no FP8 tables.
    fitq2._write(package / fitq2.ADDENDUM, data)
    fitq2.fsync_directory(package)
    return entry


def check(snapshot, tables, *, blocks=16, workers=8):
    """Compare each table's first, last and evenly spaced blocks with what `write` makes of the source."""
    if blocks < 1:
        raise ValueError(f"check needs at least one block, not {blocks}")
    source, tables = SnapshotSource(snapshot), Path(tables)
    made_from, engram = _declared(tables)
    origin = dict(repo=source.repo, revision=source.revision)
    if {key: made_from[key] for key in origin} != origin:
        raise ValueError(f"the tables were made from {made_from}, not {origin}")
    inventory, layers = source.inventory(), table_layers(source.snapshot)
    if [mc_manifest.engram_layer(entry["tensor"]) for entry in engram["layers"]] != list(layers):
        raise ValueError("the tables' layers are not the config's")
    for entry in engram["layers"]:
        if len(entry["parts"]) != 1:
            raise ValueError(f"check compares tables stored in one file each; {entry['tensor']} has {len(entry['parts'])}")
    result = {}
    for (layer, rows), entry in zip(layers.items(), engram["layers"]):
        extent, (part,) = _table(inventory, layer, rows), entry["parts"]
        head = _header({part["tensor"]: ("U8", (rows, ROW_BYTES), rows * ROW_BYTES)},
                       dict(engram_layout=mc_manifest.ENGRAM_LAYOUT, row_start="0"))
        count = min(BLOCK_ROWS, rows)
        starts = sorted({(rows - count) * i // max(blocks - 1, 1) for i in range(blocks)})
        fd = source.open_file(extent.file)
        with (tables / part["file"]).open("rb") as stored:
            def same(start):
                packed = pack_rows(_read(source, fd, extent.rows(start, start + count))[1]).numpy().tobytes()
                return os.pread(stored.fileno(), len(packed), len(head) + start * ROW_BYTES) == packed
            try:
                with _pool(workers) as pool:
                    different = [start for start, equal in zip(starts, pool.map(same, starts)) if not equal]
            finally:
                os.close(fd)
            size = os.fstat(stored.fileno()).st_size
            if stored.read(len(head)) != head or size != len(head) + rows * ROW_BYTES or different:
                raise ValueError(f"{part['file']} differs from the source: size {size}, blocks at rows {different}")
        result[layer] = dict(blocks=len(starts), rows=len(starts) * count, of=rows)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    def command(name, *paths):
        sub = commands.add_parser(name)
        for path, text in paths:
            sub.add_argument(f"--{path}", type=Path, required=True, help=text)
        return sub
    original = ("source", "the original BF16 snapshot")
    write_args = command("write", original, ("output", "the new directory"))
    command("attach", ("tables", "a directory write made"), ("package", "the FITQ 2.0 package"))
    check_args = command("check", original, ("tables", "the directory or package to compare"))
    check_args.add_argument("--blocks", type=int, default=16, help=f"blocks of {BLOCK_ROWS} rows per table")
    for sub in (write_args, check_args):
        sub.add_argument("--workers", type=int, default=8)
    args = vars(parser.parse_args(argv))
    name = args.pop("command")
    if name == "attach":
        result = attach(args["tables"], args["package"])
    elif name == "write":
        result = write(args["source"], args["output"], workers=args["workers"])
    else:
        result = check(args["source"], args["tables"], blocks=args["blocks"], workers=args["workers"])
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
