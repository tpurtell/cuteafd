"""FP8 Engram tables of a Hy4-flash checkpoint, for a repository of their own.

    python3 -m quantization.mcq.engram_fp8 write --source SNAPSHOT --output DIR
    python3 -m quantization.mcq.engram_fp8 check --source SNAPSHOT --tables DIR [--blocks N]

The engine reads Engram rows in FP8 only. A FITQ 2.0 package has its tables in BF16 and may have its vision tower
encoded, so the engine takes both from a second repository (``ENGRAM_MODEL_ID``). ``write`` makes that repository:
one ``engram-fp8-layer-*-part-00000.safetensors`` per table, ``model.safetensors`` with the lookup tables and the
unencoded vision tower, and ``engram-fp8.json``, which names the source checkpoint; the engine refuses it for a package
encoded from another one. Every row is decoded and compared with the source model's own expression.

``check`` converts blocks of each table again and compares their bytes with ``--tables``, a repository this module or
the former MC pipeline wrote with one file per table.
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

from .mc_package import mc_manifest
from .source import SnapshotSource

SCHEMA = "cuteafd-engram-fp8-v1"
MANIFEST = "engram-fp8.json"
TENSOR = "model.layers.{}.engram_layer.multi_head_embedding.embedding.weight"
LOOKUP = "model.layers.{}.engram_layer.lookup_table"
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
    """A file with its SHA256, complete only under its own name."""
    def __init__(self, path):
        self.path, self.partial, self.digest = path, path.with_name(path.name + ".partial"), hashlib.sha256()

    def __enter__(self):
        self.stream = self.partial.open("xb")
        return self

    def write(self, data):
        self.stream.write(data)
        self.digest.update(data)

    def __exit__(self, kind, *_):
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        if kind is None:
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
    kept = [inventory[LOOKUP.format(layer)] for layer in layers]
    kept += [extent for name, extent in sorted(inventory.items()) if name.startswith("vit.")]
    output.mkdir(parents=True)
    with _pool(workers) as pool:
        entries = [_write_table(source, extent, layer, output, pool, workers) for layer, extent in tables.items()]
    with _File(output / "model.safetensors") as out:
        out.write(_header({extent.name: (extent.dtype, extent.shape, extent.nbytes) for extent in kept}, {"format": "pt"}))
        for extent in kept:
            fd = source.open_file(extent.file)
            try:
                for at in range(0, extent.nbytes, COPY_BYTES):
                    out.write(source._exact(fd, min(COPY_BYTES, extent.nbytes - at), extent.offset + at, extent.file))
            finally:
                os.close(fd)
    engram = dict(layout=mc_manifest.ENGRAM_LAYOUT, row_bytes=ROW_BYTES, code_dtype="F8_E4M3", scale_dtype="F32",
                  recipe=f"{mc_manifest.ENGRAM_RECIPE}; reference={REFERENCE_REVISION}", layers=entries)
    mc_manifest.validate_engram_fp8(engram, strict=True)
    index = dict(metadata=dict(total_size=sum(extent.nbytes for extent in kept)),
                 weight_map={extent.name: "model.safetensors" for extent in kept})
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=1, sort_keys=True) + "\n")
    for name in ("config.json", "LICENSE"):
        shutil.copyfile(source.snapshot / name, output / name)
    # Last: without it the directory is no source.
    (output / MANIFEST).write_text(json.dumps(
        dict(schema=SCHEMA, source=dict(repo=source.repo, revision=source.revision), engram_fp8=engram), indent=1) + "\n")
    return engram


def check(snapshot, tables, *, blocks=16, workers=8):
    """Compare each table's first, last and evenly spaced blocks with what `write` makes of the source."""
    if blocks < 1:
        raise ValueError(f"check needs at least one block, not {blocks}")
    source, tables = SnapshotSource(snapshot), Path(tables)
    path = tables / MANIFEST
    manifest = json.loads((path if path.is_file() else tables / mc_manifest.MANIFEST).read_text())
    origin = dict(repo=source.repo, revision=source.revision)
    if manifest["source"] != origin:
        raise ValueError(f"the tables were made from {manifest['source']}, not {origin}")
    engram = mc_manifest.validate_engram_fp8(manifest["engram_fp8"])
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
    parser.add_argument("command", choices=("write", "check"))
    parser.add_argument("--source", type=Path, required=True, help="the original BF16 snapshot")
    parser.add_argument("--output", type=Path, help="write: the new directory")
    parser.add_argument("--tables", type=Path, help="check: the repository to compare")
    parser.add_argument("--blocks", type=int, default=16, help=f"check: blocks of {BLOCK_ROWS} rows per table")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)
    if args.command == "write":
        if args.output is None:
            parser.error("write needs --output")
        result = write(args.source, args.output, workers=args.workers)
    else:
        if args.tables is None:
            parser.error("check needs --tables")
        result = check(args.source, args.tables, blocks=args.blocks, workers=args.workers)
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
