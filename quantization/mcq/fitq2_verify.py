"""``mcq verify-fitq2 PACKAGE``: a FITQ 2.0 package checked from its files alone (#1030 C8).

- Structure and metadata: ``config.json``'s four-key ``quantization_config`` (and an object ``text_config``); the
  manifest's exact keys and ``meta`` rules, its digest fields typed only; every record's exact keys, codes, units,
  rotations (128 x 128), sign links and part names; every shard's size, header, alignment, padding and tensor
  extents against its records; the index.
- ``meta.required_features``: the experts' own widths (their header) and exact matrices with block scales (their records).
- The file layout rule (``file_layout``): one stack (``meta.shards[].group``) per shard, at most one shard per layer
  and stack.
- ``cuteafd.json``: schema, source, ``base.weights_sha256`` equal to the manifest's stored field (never
  recomputed); the reply-reference entry against that source and the sidecar's header (schema metadata, tensor
  geometry, extents), outside every index.
- Every row scale (``s_row``) a positive normal FP32 value (FITQ 2.0 rule 9), and every ``int8row`` scale finite
  positive FP16.
- Full streaming ``tensor_sha256`` payload verification: every manifest record's stored bytes across its shard
  extents (in sorted part-name order) are hashed in bounded chunks and checked against ``meta.tensor_sha256`` so
  bitflips in any shard (including older sealed layers after a resume) fail closed.
- A decode sample: tiles of the first records of every code decoded by MCQ's reference (``fitq_reference``, written
  from the 2.0 spec) and by the engine's independent oracle (SparkInfer ``tests/_reference/fitq2_trellis.py``, the
  code values of each tile in 2.0 order), bit for bit, codes and rotated FP32 values; and whole matrices by the
  pinned fork's 2.0 decoder (``fork_decoder``: ``fitq2.reconstruct_rotated``, C2 #1035), which ``verify-fitq2`` runs.
  The codes below 2 bits (#1051) have no engine oracle yet (``ORACLE_CODES``): MCQ's reference and the fork's decoder
  hold each other to the bit, and the row says the oracle was not run.

Metadata-only digest fields (manifest canonical bytes / ``signature``, recomputed ``weights_sha256``, shard-level
``sha256``, and sidecar digest) are not recomputed (TJ); the writer still writes them all as the format requires.
Quality is qualified only by the engine's generated-row verdict.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import struct
import subprocess

import numpy as np

from . import fitq2, fitq_reference as reference, naming

META_KEYS = {"names", "partial", "snapshot", "a8_block_size", "model", "shards", "tensor_sha256", "weights_sha256",
             "signature", "required_features", "optional_extensions", "source_files", "trim", "ragged_expert_intermediate"}
RAGGED, BLOCK_FLOAT = FEATURES = ("ragged_expert_intermediate", "exact_block_float")
ITEM_BYTES = {**fitq2.ITEM_BYTES, "F8_E8M0": 1}     # F8_E8M0 only for the scales of a block-float matrix
# ``block_float.format``: the dtypes of the stored matrix and the values in one of its bytes.
BLOCK_FORMATS = {"fp8": ({"F8_E4M3", "F8_E5M2"}, 1), "fp4": ({"I8", "U8"}, 2)}
BLOCK_SCALES = {"F8_E8M0", "U8", "F32", "F16", "BF16"}
KIND_KEYS = {"packed": {"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"},
             "plain8": {"rot_in", "rot_out", "sign_in"}, "int8row": set(), "exact": {"dtype"}, "signs": {"n", "block"}}
COMMON = {"kind", "layer", "role", "shape", "parts", "shard"}
SAMPLE_TILES = 8
PROGRESS_RECORDS = 4096   # records between progress calls in a per-record step
HASH_CHUNK = 8 << 20      # bounded 8 MiB streaming buffer for tensor_sha256 payload verification
MAX_HEADER = 100 << 20  # bytes: a safetensors header claiming more is refused before it is read
ORACLE_CODES = {"fq2": "fitq_fq2", "fq2p5": "fitq_q3k2p5", "fq3": "fitq_fq3", "fq3p5": "fitq_q2k3p5",
                "fq4": "fitq_t4", "fq4p5": "fitq_q3k4p5", "fq5": "fitq_q3k5", "fq5p5": "fitq_q3k5p5", "fq6": "fitq_q4k6"}


class Problems(ValueError):
    pass


def _unique(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate JSON keys {sorted(k for k in set(keys) if keys.count(k) > 1)[:3]}")
    return dict(pairs)


def _json(data, what):
    try:
        return json.loads(data, object_pairs_hook=_unique, parse_constant=lambda c: (_ for _ in ()).throw(
            ValueError(f"{what}: {c} is not JSON")))
    except ValueError as error:
        raise Problems(f"{what}: {error}") from error


def read_header(path):
    """``(header, raw, data_offset, size)`` of one safetensors file (a shard or a reply-ref sidecar), bounded: the
    8-byte length prefix must be whole and the header must fit inside the file and under ``MAX_HEADER`` before any
    of it is read. Every tensor entry is ``{dtype, shape, data_offsets}`` with a known dtype and integer geometry."""
    path = Path(path)
    size = path.stat().st_size
    with path.open("rb") as file:
        prefix = file.read(8)
        if len(prefix) != 8:
            raise Problems(f"{path.name}: {size} bytes, shorter than the 8-byte header length")
        length = struct.unpack("<Q", prefix)[0]
        if length < 2 or length > MAX_HEADER or 8 + length > size:
            raise Problems(f"{path.name}: header length {length} does not fit the {size}-byte file "
                           f"(limit {MAX_HEADER})")
        raw = file.read(length)
    if len(raw) != length:
        raise Problems(f"{path.name}: header truncated at {len(raw)} of {length} bytes")
    header = _json(raw, f"{path.name} header")
    if not isinstance(header, dict):
        raise Problems(f"{path.name}: the header is not a JSON object")
    for key, entry in header.items():
        if key == "__metadata__":
            continue
        if not (isinstance(entry, dict) and set(entry) == {"dtype", "shape", "data_offsets"}
                and isinstance(entry["dtype"], str) and entry["dtype"] in ITEM_BYTES
                and isinstance(entry["shape"], list)
                and all(type(d) is int and d >= 0 for d in entry["shape"])
                and isinstance(entry["data_offsets"], list) and len(entry["data_offsets"]) == 2
                and all(type(o) is int and o >= 0 for o in entry["data_offsets"])):
            raise Problems(f"{path.name}: tensor {key!r} is not {{dtype, shape, data_offsets}} with integer geometry")
    return header, raw, 8 + length, size


def extents(check, label, header, data_size):
    """The tensors' extents tile the data exactly: from 0 in offset order, each exactly its dtype x shape bytes, no
    gap, no overlap, ending at the file's end. Geometry only: no byte is read. Returns the entries in offset order
    and whether every extent held: a caller reads payload bytes only when it did."""
    rows = sorted(((k, v) for k, v in header.items() if k != "__metadata__"), key=lambda kv: kv[1]["data_offsets"])
    cursor, ok = 0, True
    for key, entry in rows:
        start, end = entry["data_offsets"]
        ok &= check(start == cursor, f"{label}: {key} leaves a gap or overlaps")
        ok &= check(end - start == math.prod(entry["shape"]) * ITEM_BYTES[entry["dtype"]],
                    f"{label}: {key} spans {end - start} bytes, not its {entry['dtype']} {entry['shape']}")
        cursor = max(cursor, end)
    ok &= check(cursor == data_size, f"{label}: tensors end at {cursor}, data is {data_size} bytes")
    return rows, bool(ok)


def _document(path):
    """A JSON object from a package file; a missing file or another JSON value is a refusal."""
    if not path.is_file():
        raise Problems(f"{path.name} is missing")
    document = _json(path.read_bytes(), path.name)
    if not isinstance(document, dict):
        raise Problems(f"{path.name} is not a JSON object")
    return document


class Check:
    def __init__(self, progress=None):
        self.errors, self.progress = [], progress

    def __call__(self, condition, message):
        if not condition:
            self.errors.append(message)
        return condition

    def done(self, what):
        if self.errors:
            shown = "; ".join(self.errors[:8]) + (f"; and {len(self.errors) - 8} more" if len(self.errors) > 8 else "")
            raise Problems(f"{what}: {shown}")
        if self.progress is not None:
            self.progress(what)


def _part_spec(name, r):
    """field -> (safetensors name, dtype, shape) the record implies."""
    kind = r["kind"]
    if kind == "exact":
        return {"data": (name, r["dtype"], list(r["shape"]))}
    if kind == "signs":
        return {"bits": (name + ".signs", "U32", [math.ceil(r["n"] / 32)])}
    if kind == "int8row":
        rows, cols = r["shape"]
        return {f: (name + suffix, dtype, shape(rows, cols))
                for f, (suffix, dtype, shape) in fitq2.TABLE_PARTS["int8row"].items()}
    n, k = r["shape"]
    words = fitq2.CODES[r["code"]]["words"] if kind == "packed" else 0
    return {f: (name + suffix, dtype, shape(n, k, words)) for f, (suffix, dtype, shape) in fitq2.PARTS[kind].items()}


def _positive(value):
    return type(value) is int and value > 0


def _shape(value):
    return isinstance(value, list) and all(map(_positive, value))


def _block_floats(check, tensors, announced):
    """Exact matrices with block scales: the key ``block_float`` names the format, the block and the exact record of the
    scales, which belongs to one matrix. ``exact_block_float`` is announced if and only if there is one. Their values
    are not read: a non-finite one is not found here."""
    owners, found = {}, False
    for name, r in sorted(tensors.items()):
        if not isinstance(r, dict) or r.get("kind") != "exact" or "block_float" not in r:
            continue
        found, form, shape = True, r["block_float"], r.get("shape")
        if not check(isinstance(form, dict) and set(form) == {"format", "block", "scale"},
                     f"{name}: block_float needs exactly format, block and scale"):
            continue
        dtypes, values = BLOCK_FORMATS.get(form["format"], ((), 0)) if isinstance(form["format"], str) else ((), 0)
        if not (check(r.get("dtype") in dtypes, f"{name}: {r.get('dtype')} is no block_float format {form['format']!r}")
                and check(_shape(form["block"]) and len(form["block"]) == 2, f"{name}: block_float.block")
                and check(_shape(shape) and len(shape) == 2, f"{name}: block_float shape {shape}")):
            continue
        link = form["scale"]
        scale = tensors.get(link) if isinstance(link, str) else None
        if not check(isinstance(scale, dict) and scale.get("kind") == "exact" and "block_float" not in scale
                     and scale.get("dtype") in BLOCK_SCALES, f"{name}: block_float.scale {link!r} is no exact scale record"):
            continue
        (rows, columns), (n, k) = form["block"], (shape[0], shape[1] * values)
        count = math.ceil(n / rows) * math.ceil(k / columns)
        check(_shape(scale.get("shape")) and math.prod(scale["shape"]) == count,
              f"{name}: {link} has shape {scale.get('shape')} for {count} blocks")
        check((scale.get("role"), scale.get("layer")) == (r.get("role"), r.get("layer")),
              f"{name}: {link} has another role or layer")
        check(owners.setdefault(link, name) == name, f"{name}: {link} belongs to {owners[link]} already")
    check(found == announced, f"meta.required_features and the records disagree about {BLOCK_FLOAT}")
    for name, r in sorted(tensors.items()):
        if isinstance(r, dict) and r.get("dtype") == "F8_E8M0":
            check(name in owners, f"{name}: F8_E8M0 is a dtype of block scales only")


def _ragged(check, meta, announced):
    """The header of experts with their own widths, present if and only if the feature is announced."""
    if not check((RAGGED in meta) == announced, f"meta.required_features and meta.{RAGGED} disagree") or not announced:
        return
    ragged = meta[RAGGED]
    layers = ragged.get("layers") if isinstance(ragged, dict) else None
    check(isinstance(layers, dict) and layers and ragged.get("block") == fitq2.ROTATION
          and _positive(ragged.get("align_blocks")) and all(
              isinstance(row, dict) and _positive(row.get("full_blocks")) and row["full_blocks"] <= 4095
              and _shape(row.get("blocks")) and row["blocks"]
              and all(b <= row["full_blocks"] and b % ragged["align_blocks"] == 0 for b in row["blocks"])
              for row in layers.values()), f"meta.{RAGGED}")


def _records(check, tensors):
    for name, r in sorted(tensors.items()):
        kind = r.get("kind") if isinstance(r, dict) else None
        if not check(isinstance(kind, str) and kind in KIND_KEYS, f"{name}: kind {kind!r} is not one this writer "
                                                                  "emits"):
            continue
        keys = COMMON | KIND_KEYS[kind] | ({"block_float"} & set(r) if kind == "exact" else set())
        if not check(set(r) == keys, f"{name}: keys {sorted(set(r) ^ keys)} "
                                                         "differ from a v2 record"):
            continue
        check(type(r["layer"]) is int and isinstance(r["role"], str), f"{name}: layer or role")
        shape = r["shape"]
        if kind in ("packed", "plain8"):
            if not check(isinstance(shape, list) and len(shape) == 2 and all(
                    type(d) is int and d > 0 and d % 128 == 0 for d in shape), f"{name}: shape {shape}"):
                continue
            check(r["rot_in"] == fitq2.ROTATION and r["rot_out"] == fitq2.ROTATION, f"{name}: rotations must be 128")
            sign = tensors.get(r["sign_in"]) if isinstance(r["sign_in"], str) else None
            check(isinstance(sign, dict) and sign.get("kind") == "signs" and sign.get("n") == shape[1]
                  and sign.get("block") == fitq2.ROTATION, f"{name}: sign_in {r['sign_in']!r} is no 128-block signs "
                                                           f"record of n = {shape[1]}")
            if kind == "packed":
                if not check(isinstance(r["code"], str) and r["code"] in fitq2.CODES,
                             f"{name}: code {r['code']!r} has no CuteAFD kernel"):
                    continue
                check(r["tile_order"] == fitq2.TILE_ORDER, f"{name}: tile_order")
                check(isinstance(r["effort"], str) and r["effort"], f"{name}: effort")
                check(type(r["unit"]) is float and struct.unpack("<I", struct.pack("<f", r["unit"]))[0]
                      == fitq2.CODES[r["code"]]["unit_bits"] and float(np.float32(r["unit"])) == r["unit"],
                      f"{name}: unit {r['unit']!r} is not the exact FP32 default of {r['code']}")
        elif kind == "signs":
            if not check(type(r["n"]) is int and r["n"] > 0 and r["n"] % 128 == 0 and isinstance(shape, list)
                         and shape == [r["n"]] and r["block"] == fitq2.ROTATION, f"{name}: signs n, block or shape"):
                continue
        elif kind == "int8row":
            if not check(isinstance(shape, list) and len(shape) == 2 and all(type(d) is int and d > 0 for d in shape),
                         f"{name}: int8row shape {shape}"):
                continue
        else:
            if not check(isinstance(r["dtype"], str) and r["dtype"] in ITEM_BYTES and isinstance(shape, list)
                         and shape and all(type(d) is int and d > 0 for d in shape), f"{name}: exact dtype or shape"):
                continue
        if check(isinstance(r["parts"], dict), f"{name}: parts"):
            want = {f: spec[0] for f, spec in _part_spec(name, r).items()}
            check(r["parts"] == want, f"{name}: parts {r['parts']} are not {want}")


def _meta(check, meta, tensors):
    check(set(meta) <= META_KEYS, f"meta has unknown keys {sorted(set(meta) - META_KEYS)}")
    names = meta.get("names")
    check(isinstance(names, dict) and set(names) == set(fitq2.NAME_KEYS)
          and all(isinstance(v, str) and v for v in names.values()), "meta.names")
    check("partial" in meta and meta["partial"] is None, "meta.partial must be null")
    check(meta.get("trim") is None, "meta.trim marks an incomplete checkpoint")
    check(isinstance(meta.get("snapshot"), str) and meta["snapshot"], "meta.snapshot")
    features = meta.get("required_features", [])
    if check(isinstance(features, list) and all(isinstance(f, str) and f in FEATURES for f in features)
             and len(set(features)) == len(features), f"meta.required_features {features!r}: this engine knows {FEATURES}"):
        _ragged(check, meta, RAGGED in features)
        _block_floats(check, tensors, BLOCK_FLOAT in features)
    check(meta.get("a8_block_size", 128) == fitq2.A8_BLOCK, "meta.a8_block_size: this writer records 128")
    model = meta.get("model")
    check(isinstance(model, dict) and set(model) == {"model_type", "config_sha256"}
          and isinstance(model.get("model_type"), str) and re.fullmatch(r"[0-9a-f]{64}", str(model.get(
              "config_sha256"))), "meta.model")
    shards = meta.get("shards")
    check(isinstance(shards, list) and shards and all(isinstance(row, dict) for row in shards),
          "meta.shards must be a nonempty list of objects")
    check(isinstance(meta.get("signature"), str) and re.fullmatch(r"[0-9a-f]{64}", meta["signature"]),
          "meta.signature must be 64 hex digits")
    check(isinstance(meta.get("weights_sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", meta["weights_sha256"]),
          "meta.weights_sha256 must be 64 hex digits")
    digests = meta.get("tensor_sha256")
    check(isinstance(digests, dict) and set(digests) == set(tensors)
          and all(re.fullmatch(r"[0-9a-f]{64}", str(v)) for v in digests.values()),
          "meta.tensor_sha256 must name every record with 64 hex digits")


def _shard(check, path, row, assigned, index, headers=None):
    """One shard's header against the parts the manifest assigns to it (``assigned``; ``index`` names every part's
    record, to report a moved one); returns the parts it holds."""
    if not check(path.is_file(), f"{path.name} is missing"):
        return set()
    header, raw, data_offset, size = read_header(path)
    check(size == row["bytes"] and size % fitq2.SHARD_ALIGN == 0, f"{path.name}: size {size}")
    check(data_offset == row["data_offset"] and data_offset % fitq2.ALIGN == 0 and data_offset < size,
          f"{path.name}: data_offset")
    text = raw.rstrip(b" ")
    check(text[:1] == b"{" and text[-1:] == b"}" and len(raw) - len(text) < fitq2.ALIGN,
          f"{path.name}: header padding")
    check(header.pop("__metadata__", None) == fitq2.SHARD_METADATA, f"{path.name}: __metadata__")
    if headers is not None:
        headers[path] = header, data_offset, size
    data_size = size - data_offset
    claimed = set()
    rows, geometry = extents(check, path.name, header, data_size)
    with path.open("rb") as file:
        for key, entry in rows:
            start, end = entry["data_offsets"]
            check(end > start, f"{path.name}: {key} is empty")
            nbytes = end - start
            if key.startswith("__fitq_"):
                ok = entry["dtype"] == "U8" and entry["shape"] == [nbytes] and 0 < nbytes
                if key == "__fitq_shard_pad":
                    ok = check(ok and end == data_size and nbytes < fitq2.SHARD_ALIGN, f"{path.name}: shard pad")
                else:
                    ok = check(ok and re.fullmatch(r"__fitq_pad_\d+", key) is not None and nbytes < fitq2.ALIGN
                               and end % fitq2.ALIGN == 0, f"{path.name}: pad {key}")
                # Read only a pad whose extent held, inside the file and under its size limit.
                if ok and geometry and end <= data_size:
                    file.seek(data_offset + start)
                    check(not any(file.read(nbytes)), f"{path.name}: pad {key} is not zero")
                continue
            owner = assigned.get(key)
            if owner is None:
                check(False, f"{path.name}: {key} belongs to {index[key][0]!r}, whose manifest shard is another file"
                      if key in index else f"{path.name}: {key} belongs to no record")
                continue
            name, field, dtype, shape = owner
            claimed.add(key)
            check(entry["dtype"] == dtype and entry["shape"] == shape
                  and nbytes == math.prod(shape) * ITEM_BYTES[dtype], f"{path.name}: {key} extent")
            if nbytes >= fitq2.ALIGN or field in ("streams", "u8", "s_row", "scale"):
                check(start % fitq2.ALIGN == 0, f"{path.name}: {key} is not 256-byte aligned")
    return claimed


def _loader_inventory(output, planner, stored_bytes):
    """Check the native loader on one local rank, independent of deployment and runtime readiness."""
    snapshot = str(output.resolve())
    command = [str(planner), "plan", snapshot, "--spark-ranks", "0", "--json"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.TimeoutExpired, UnicodeError) as error:
        raise Problems(f"FITQ 2.0 planner failed: {error}") from error
    if result.returncode:
        raise Problems(f"FITQ 2.0 planner exited {result.returncode}: {result.stderr.strip()[-2000:]}")
    plan = _json(result.stdout, "FITQ 2.0 planner output")
    if not isinstance(plan, dict) or plan.get("quantization") != "FITQ 2.0" or not isinstance(plan.get("fitq2"), dict):
        raise Problems("planner did not return a native FITQ 2.0 inventory")
    if plan.get("snapshot") != snapshot:
        raise Problems("FITQ 2.0 planner returned a different snapshot")
    if plan.get("missing_shards") != [] or plan.get("config_error", True) is not None:
        raise Problems(f"invalid FITQ 2.0 plan: missing_shards={plan.get('missing_shards')!r}, "
                       f"config_error={plan.get('config_error')!r}")
    inv = plan["fitq2"]
    buckets = ("exact_bytes", "dense_bytes", "routed_bytes", "input_sign_bytes", "inactive_bytes")
    if any(type(inv.get(key)) is not int or inv[key] < 0 for key in (*buckets, "stored_bytes")):
        raise Problems("invalid FITQ 2.0 planner inventory byte counts")
    if (inv["stored_bytes"] != stored_bytes or sum(inv[key] for key in buckets) != stored_bytes
            or inv["inactive_bytes"] == stored_bytes):
        raise Problems(f"FITQ 2.0 planner inventory disagrees with {stored_bytes} stored tensor bytes")
    return dict(check="inventory_only", stored_bytes=stored_bytes)


def _verify_tensor_sha256(check, output, shards, tensors, digests, headers, progress=None):
    """Stream every record's stored payload bytes (in sorted part-name order) through SHA-256 and
    compare against ``meta.tensor_sha256`` using a bounded ``HASH_CHUNK`` buffer."""
    by_shard = [[] for _ in shards]
    for rname, record in sorted(tensors.items()):
        by_shard[record["shard"]].append((rname, record))
    buf = bytearray(HASH_CHUNK)
    view = memoryview(buf)
    seen, total = 0, len(tensors)
    for shard_idx, (row, members) in enumerate(zip(shards, by_shard)):
        if not members:
            continue
        path = output / row["file"]
        if path not in headers:
            header, _, data_offset, size = read_header(path)
            headers[path] = header, data_offset, size
        header, data_offset, size = headers[path]
        ordered = sorted(
            members,
            key=lambda item: min(header[part]["data_offsets"][0] for part in item[1]["parts"].values()),
        )
        with path.open("rb") as file:
            for rname, record in ordered:
                h = hashlib.sha256()
                truncated = False
                for field in sorted(record["parts"]):
                    st_name = record["parts"][field]
                    entry = header.get(st_name)
                    if entry is None:
                        check(False, f"{path.name}: no part {st_name}")
                        truncated = True
                        break
                    start, end = entry["data_offsets"]
                    if not start <= end <= size - data_offset:
                        check(False, f"{path.name}: {st_name} lies outside the file")
                        truncated = True
                        break
                    file.seek(data_offset + start)
                    remaining = end - start
                    while remaining > 0:
                        want = HASH_CHUNK if remaining > HASH_CHUNK else remaining
                        got = file.readinto(view[:want])
                        if not got:
                            check(False, f"{path.name}: {st_name} is truncated")
                            truncated = True
                            break
                        h.update(view[:got])
                        remaining -= got
                    if truncated:
                        break
                if not truncated:
                    actual = h.hexdigest()
                    expected = digests[rname]
                    check(actual == expected,
                          f"{rname} ({row['file']}): tensor_sha256 mismatch (expected {expected}, got {actual})")
                seen += 1
                if progress is not None and seen % PROGRESS_RECORDS == 0:
                    progress(f"tensor_sha256 {seen}/{total}")
        if progress is not None and len(shards) > 1:
            progress(f"tensor_sha256 shard {shard_idx + 1}/{len(shards)}")


def verify(output, *, sample=2, fork_decode=None, oracle=True, name=None, planner=None, progress=None,
           verify_digests=True):
    """Check one FITQ 2.0 package directory; return the report, or raise ``Problems`` naming what fails.
    ``progress(step)`` is called as each step passes and every ``PROGRESS_RECORDS`` records of a long one."""
    output = Path(output)
    check = Check(progress)
    headers = {}          # each shard's header, parsed once: per-record reads stay linear in the records
    config = _document(output / "config.json")
    q = config.get("quantization_config")
    check(isinstance(q, dict) and set(q) == set(fitq2.QUANTIZATION_CONFIG) and q.get("quant_method") == "fitq"
          and isinstance(q.get("version"), str) and q.get("tile_order") == fitq2.TILE_ORDER
          and q.get("manifest") == fitq2.MANIFEST, "config.json quantization_config is not the four FITQ 2.0 keys")
    text_config = config.get("text_config", {})       # absent is fine; present means an object (null included)
    if check(isinstance(text_config, dict), "config.json text_config is not an object"):
        nested = text_config.get("quantization_config")
        check(nested is None or nested == q, "text_config.quantization_config differs")
    root = _document(output / fitq2.MANIFEST)
    check(set(root) == {"format", "meta", "tensors", "tile_order", "version"}, "manifest top-level keys")
    check(root.get("format") == "FITQ" and root.get("version") == 2 and root.get("tile_order") == fitq2.TILE_ORDER,
          "manifest format, version or tile_order")
    meta, tensors = root.get("meta"), root.get("tensors")
    check(isinstance(meta, dict) and isinstance(tensors, dict) and tensors, "manifest meta and tensors are objects")
    check.done("manifest")
    _meta(check, meta, tensors)
    _records(check, tensors)
    check.done("records")
    weights = meta["weights_sha256"]
    shards = meta["shards"]
    count = len(shards)
    expected = ["model.safetensors"] if count == 1 else [f"model-{i:05d}-of-{count:05d}.safetensors"
                                                         for i in range(1, count + 1)]
    check([row.get("file") for row in shards] == expected, "shard file names")
    check(all(set(row) == {"file", "bytes", "data_offset", "sha256", "group"} and type(row["bytes"]) is int
              and type(row["data_offset"]) is int and isinstance(row["sha256"], str)
              and isinstance(row["group"], str) and row["group"] in fitq2.STACKS
              for row in shards), "meta.shards rows (file, bytes, data_offset, sha256, group)")
    check.done("manifest metadata")
    # Every part once, in the shard its record names; each shard is checked against its own parts only.
    index, weight_map, assigned = {}, {}, [{} for _ in shards]
    for rname, r in sorted(tensors.items()):
        shard = r["shard"]
        if not check(type(shard) is int and 0 <= shard < count, f"{rname}: shard {shard!r} is not 0..{count - 1}"):
            continue
        for f, (st, dtype, shape) in _part_spec(rname, r).items():
            if not check(st not in index, f"part {st!r} is named by both {index.get(st, ('',))[0]!r} and {rname!r}"):
                continue
            index[st] = assigned[shard][st] = (rname, f, dtype, shape)
            weight_map[st] = shards[shard]["file"]
    check.done("record parts")
    for row, parts in zip(shards, assigned):
        claimed = _shard(check, output / row["file"], row, parts, index, headers=headers)
        check(claimed == set(parts), f"{row['file']}: parts missing: {sorted(set(parts) - claimed)[:3]}")
    document = _document(output / fitq2.INDEX)
    check(document.get("weight_map") == weight_map, "the index weight_map differs from the manifest")
    check.done("shards")
    # The layout rule (TJ, ``file_layout``): a layer's routed experts in one shard and its core (every tensor that is
    # neither a routed expert nor a table: native and encoded alike) in one shard; expert shards hold experts only.
    spans = {}
    for rname, r in tensors.items():
        group = shards[r["shard"]]["group"]
        if group in ("experts", "mtp"):
            check(r["role"] in ("expert", "signs"), f"{rname} ({r['role']}) sits in a {group} shard")
        else:
            check(r["role"] != "expert", f"{rname} is a routed expert in a {group} shard")
        stack = "core" if group in ("native", "core") else group
        key = ("table", rname) if group == "tables" else ("layer", r["layer"]) if r["layer"] >= 0 else None
        if key is not None:
            spans.setdefault((stack, key), set()).add(r["shard"])
    for (stack, key), files in sorted(spans.items(), key=str):
        check(len(files) == 1, f"{stack} {key} spans {len(files)} shards")
    check.done("file layout")
    for seen, (rname, r) in enumerate(sorted(tensors.items()), 1):
        if progress is not None and seen % PROGRESS_RECORDS == 0:
            progress(f"row scales {seen}/{len(tensors)}")
        if r["kind"] in ("packed", "plain8"):
            s_row = np.frombuffer(_read_part(output, shards[r["shard"]], r["parts"]["s_row"], headers), "<f4")
            check(bool(np.all(np.isfinite(s_row) & (s_row >= np.finfo(np.float32).tiny))),
                  f"{rname}: s_row must hold positive normal FP32 scales")
        elif r["kind"] == "int8row":
            scales = np.frombuffer(_read_part(output, shards[r["shard"]], r["parts"]["scale"], headers), "<f2")
            check(len(scales) == r["shape"][0], f"{rname}: scale length {len(scales)} != rows {r['shape'][0]}")
            check(bool(np.all(np.isfinite(scales) & (scales > np.float16(0.0)))),
                  f"{rname}: scale must hold finite positive FP16 scales (> 0)")
    check.done("row scales")
    if verify_digests:
        _verify_tensor_sha256(check, output, shards, tensors, meta["tensor_sha256"], headers, progress=progress)
        check.done("tensor_sha256")
    report = dict(status="passed", output=str(output), weights_sha256=weights, records=len(tensors), shards=count,
                  bytes=sum(row["bytes"] for row in shards), groups=sorted({row["group"] for row in shards}),
                  codes=sorted({r.get("code", "plain8") for r in tensors.values()
                                if r["kind"] in ("packed", "plain8")}))
    report["addendum"] = _addendum(check, output, weights, weight_map, meta["tensor_sha256"])
    check.done(fitq2.ADDENDUM)
    if name is not None:
        try:
            naming.fitq2_core(name, report["addendum"]["source"]["repo"], tensors)
        except ValueError as error:
            check(False, str(error))
        report["name"] = name
        check.done("package name")
    if planner is not None:
        # Use validated part extents. Shard file sizes include headers and padding.
        stored = sum(math.prod(shape) * ITEM_BYTES[dtype] for _, _, dtype, shape in index.values())
        report["loader"] = _loader_inventory(output, planner, stored)
    report["decode"] = _decode_sample(output, tensors, shards, sample=sample, fork_decode=fork_decode, oracle=oracle,
                                      headers=headers)
    return report


def _addendum(check, output, weights, weight_map, digests):
    path = output / fitq2.ADDENDUM
    if not check(path.is_file(), "cuteafd.json is missing"):
        return {}
    document = _document(path)
    allowed = {"schema", "required_features", "source", "base", "provenance", "family", "reply_ref", "engram_fp8"}
    check(set(document) <= allowed and {"schema", "source", "base", "provenance"} <= set(document),
          f"cuteafd.json keys {sorted(document)}")
    check(document.get("schema") == fitq2.ADDENDUM_SCHEMA, "cuteafd.json schema")
    check(document.get("required_features", []) == [], "cuteafd.json required_features")
    source = document.get("source")
    if not check(isinstance(source, dict) and set(source) == {"repo", "revision"}
                 and all(isinstance(v, str) and v for v in source.values()), "cuteafd.json source"):
        return {}
    check(document.get("base") == {"weights_sha256": weights}, "cuteafd.json base.weights_sha256 is not the manifest's")
    entry = document.get("reply_ref")
    reply = None
    if entry is not None:
        from .mc_package import mc_manifest
        try:
            mc_manifest.validate_reply_ref(entry, source)
        except ValueError as error:
            check(False, f"reply_ref: {error}")
            return dict(source=source)
        check(entry["file"] not in weight_map.values() and not any(mc_manifest.REPLY_REF_MARKER in n
                                                                   for n in weight_map),
              "the reply_ref sidecar is listed in the index")
        reply = _reply_ref_header(check, output / entry["file"], entry)
    engram = document.get("engram_fp8")
    if engram is not None:
        engram = engram_fp8(check, output, engram, source, digests, weight_map)
    return dict(source=source, family=document.get("family"), reply_ref=reply, engram_fp8=engram)


def engram_fp8(check, directory, entry, source, digests, weight_map):
    """FP8 Engram tables beside the package's BF16 ones, against their ``cuteafd.json`` entry: made from the package's
    source and from its own tables (``tensor_sha256``), in no index, every file in ``directory`` with the declared
    tensor and extent. No byte is hashed."""
    from .mc_package import mc_manifest
    if not check(isinstance(entry, dict) and entry.get("source") == source,
                 f"engram_fp8 was not made from the package's source {source}"):
        return None
    try:
        mc_manifest.validate_engram_fp8({key: value for key, value in entry.items() if key != "source"})
    except ValueError as error:
        check(False, f"engram_fp8: {error}")
        return None
    parts = 0
    for layer in entry["layers"]:
        check(digests.get(layer["tensor"]) == layer["sha256"],
              f"engram_fp8 was made from another {layer['tensor']} than the package's")
        row = 0
        for part in layer["parts"]:
            path = directory / part["file"]
            check(part["file"] not in weight_map.values() and part["tensor"] not in weight_map,
                  f"{part['file']} is listed in the index")
            if not check(path.is_file(), f"{part['file']} is missing"):
                continue
            header, _, data_offset, size = read_header(path)
            check(header.pop("__metadata__", None) == dict(engram_layout=entry["layout"], row_start=str(row)),
                  f"{part['file']} layout or first row")
            check({name: (value["dtype"], value["shape"]) for name, value in header.items()}
                  == {part["tensor"]: ("U8", [part["rows"], entry["row_bytes"]])}, f"{part['file']} tensors")
            extents(check, part["file"], header, size - data_offset)
            row, parts = row + part["rows"], parts + 1
    return dict(layers=len(entry["layers"]), parts=parts)


def _reply_ref_header(check, path, entry):
    """The sidecar's header against its entry: schema metadata, each tensor's geometry, and extents that cover the
    payload exactly (no gap, overlap or truncation). No byte is hashed."""
    from .mc_package import mc_manifest
    try:
        mc_manifest.validate_reply_ref(entry, entry.get("source") if isinstance(entry, dict) else None)
    except (ValueError, TypeError, KeyError) as error:
        check(False, f"reply_ref entry: {error}")
        return None
    if not check(path.is_file(), f"reply_ref sidecar {path.name} is missing"):
        return None
    header, _, data_offset, size = read_header(path)
    check(header.pop("__metadata__", None) == mc_manifest.reply_ref_metadata(entry["source"]),
          "reply_ref sidecar schema or source metadata")
    want = {}
    for layer in entry["layers"]:
        mean, rows = mc_manifest.reply_ref_tensors(layer)
        want[mean], want[rows] = ("F32", [entry["experts"], entry["intermediate"]]), ("I32", [entry["experts"]])
    check({k: (v["dtype"], v["shape"]) for k, v in header.items()} == want, "reply_ref sidecar tensors")
    extents(check, f"reply_ref sidecar {path.name}", header, size - data_offset)
    return dict(file=path.name, layers=len(entry["layers"]))


# The decode sample.
def _tiles(input_tiles, output_tiles, sample_count):
    """Spread tile indices (input-major: ``kt * output_tiles + nt``), first and last included."""
    tiles = input_tiles * output_tiles
    return sorted({0, tiles - 1, *(i * (tiles - 1) // (sample_count - 1) for i in range(sample_count))})


def _decode_sample(output, tensors, shards, *, sample, fork_decode, oracle, headers=None):
    """Per code, the first ``sample`` records: a few tiles through MCQ's reference and the engine oracle, bit for
    bit; whole matrices through the fork's 2.0 decoder when it has one."""
    chosen, rows = {}, []
    int8rows = []
    for rname in sorted(tensors):
        r = tensors[rname]
        if r["kind"] in ("packed", "plain8"):
            code = r.get("code", "plain8")
            if len(chosen.setdefault(code, [])) < sample:
                chosen[code].append(rname)
        elif r["kind"] == "int8row" and len(int8rows) < sample:
            int8rows.append(rname)
    oracle_module = _oracle() if oracle else None
    for rname in int8rows:
        r = tensors[rname]
        n_rows, cols = r["shape"]
        shard = shards[r["shard"]]
        picks = sorted({0, n_rows - 1, *(i * (n_rows - 1) // max(1, min(SAMPLE_TILES, n_rows) - 1)
                                         for i in range(min(SAMPLE_TILES, n_rows)))})
        scales_all = np.frombuffer(_read_part(output, shard, r["parts"]["scale"], headers), "<f2")
        if scales_all.shape != (n_rows,):
            raise Problems(f"decode differs: {rname} (int8row) scale shape {scales_all.shape} != {(n_rows,)}")
        picked_scales = scales_all[picks]
        if not bool(np.all(np.isfinite(picked_scales) & (picked_scales > np.float16(0.0)))):
            raise Problems(f"decode differs: {rname} (int8row) scale must be finite positive FP16 (> 0)")
        picked_u8 = _read_rows(output, shard, r["parts"]["u8"], picks, cols, headers)
        if picked_u8.shape != (len(picks), cols) or not bool(np.all(picked_u8 >= 1)):
            raise Problems(f"decode differs: {rname} (int8row) quantized u8 codes out of [1, 255] symmetric bounds")
        decoded = fitq2.decode_int8row(picked_scales, picked_u8)
        golden = (picked_scales.astype(np.float64)[:, None]
                  * (picked_u8.astype(np.int16) - 128).astype(np.float64)).astype(np.float32)
        if not bool(np.all(np.isfinite(decoded))) or not np.array_equal(decoded.view(np.uint32), golden.view(np.uint32)):
            raise Problems(f"decode differs: {rname} (int8row) decoded values disagree with FP16*int8 golden")
        rows.append(dict(record=rname, code="int8row", rows=picks, comparison="int8row-f16-scale-bounds"))
    for code, names in sorted(chosen.items()):
        for rname in names:
            r = tensors[rname]
            n, k = r["shape"]
            shard = shards[r["shard"]]
            if code == "plain8":
                rows.append(dict(record=rname, code=code, comparison="plain8 has no stream to decode"))
                continue
            s_row = np.frombuffer(_read_part(output, shard, r["parts"]["s_row"], headers), "<f4")
            words = fitq2.CODES[code]["words"]
            picks = _tiles(k // 16, n // 16, SAMPLE_TILES)
            if fork_decode is None:
                flat = _read_tiles(output, shard, r["parts"]["streams"], picks, words, headers)
            else:
                streams = np.frombuffer(_read_part(output, shard, r["parts"]["streams"], headers), "<u4").reshape(
                    k // 16, n // 16, words)
                flat = streams.reshape(-1, words)[picks]
            ours = reference.v2_values(flat, code)
            row = dict(record=rname, code=code, tiles=picks)
            comparisons = ["mcq-reference"]
            if oracle_module is not None and code not in ORACLE_CODES:
                row["note"] = f"the engine oracle has no {code}"
            elif oracle_module is not None:
                theirs = _oracle_values(oracle_module, flat, code)
                if not np.array_equal(ours, theirs):
                    raise Problems(f"decode differs: {rname} ({code}) MCQ reference vs engine oracle")
                comparisons.append("engine-oracle-exact")
            # The rotated FP32 values of the sampled tiles: ((q - centre) * unit) * s_row, by both decoders' codes.
            kt, nt = np.divmod(np.array(picks), n // 16)
            values = ours.reshape(-1, 16, 16)
            scale = s_row.reshape(n // 16, 16)[nt]
            rotated = reference.v2_rotated(values.reshape(-1, 16), code, scale.reshape(-1)).reshape(-1, 16, 16)
            if fork_decode is not None:
                full = np.asarray(fork_decode(streams, s_row, code), np.float32)
                if full.shape != (n, k):
                    raise Problems(f"{rname}: the fork decoded {full.shape}, not {(n, k)}")
                expected = np.stack([full[16 * b:16 * b + 16, 16 * a:16 * a + 16] for a, b in zip(kt, nt)])
                if not np.array_equal(expected.view(np.uint32), rotated.view(np.uint32)):
                    raise Problems(f"decode differs: {rname} ({code}) MCQ reference vs the fork's 2.0 decoder")
                comparisons.append("fork-v2-decoder-exact")
            row["comparison"] = "+".join(comparisons)
            rows.append(row)
    if fork_decode is None:
        rows.append(dict(note="the fork's 2.0 decoder was not run: reference vs engine oracle on sampled tiles"))
    return rows


def fork_decoder():
    """The pinned fork's FITQ 2.0 decoder (C2 #1035): ``(streams, s_row, code)`` -> the rotated FP32 ``[N, K]``."""
    from .fork import fork_module
    return fork_module("exllamav3.modules.quant.exl3_lib.fitq2").reconstruct_rotated


def _part_extent(output, shard, name, headers=None):
    """``(path, absolute start, end)`` of one part, from the shard's bounded header (parsed once per path when the
    caller keeps ``headers``)."""
    path = output / shard["file"]
    if headers is None:
        header, _, data_offset, size = read_header(path)
    else:
        if path not in headers:
            header, _, data_offset, size = read_header(path)
            headers[path] = header, data_offset, size
        header, data_offset, size = headers[path]
    entry = header.get(name)
    if entry is None:
        raise Problems(f"{path.name}: no part {name}")
    start, end = entry["data_offsets"]
    if not start <= end <= size - data_offset:
        raise Problems(f"{path.name}: {name} lies outside the file")
    return path, data_offset + start, data_offset + end


def _read_part(output, shard, name, headers=None):
    path, start, end = _part_extent(output, shard, name, headers)
    with path.open("rb") as file:
        file.seek(start)
        data = file.read(end - start)
    if len(data) != end - start:
        raise Problems(f"{path.name}: {name} is truncated")
    return data


def _read_rows(output, shard, name, picks, cols, headers=None):
    """Sampled rows of an ``int8row`` ``.q`` part, each read at its own offset."""
    path, start, end = _part_extent(output, shard, name, headers)
    out = np.empty((len(picks), cols), np.uint8)
    with path.open("rb") as file:
        for row_idx, row in enumerate(picks):
            offset = start + row * cols
            if offset + cols > end:
                raise Problems(f"{path.name}: row {row} of {name} lies past its extent")
            file.seek(offset)
            data = file.read(cols)
            if len(data) != cols:
                raise Problems(f"{path.name}: {name} is truncated at row {row}")
            out[row_idx] = np.frombuffer(data, np.uint8)
    return out


def _read_tiles(output, shard, name, picks, words, headers=None):
    """The sampled tiles of a streams part, each read at its own offset (``index * words * 4``): the declared
    geometry places them, so the rest of the matrix is never read."""
    path, start, end = _part_extent(output, shard, name, headers)
    size = words * 4
    out = np.empty((len(picks), words), np.uint32)
    with path.open("rb") as file:
        for row, tile in enumerate(picks):
            offset = start + tile * size
            if offset + size > end:
                raise Problems(f"{path.name}: tile {tile} of {name} lies past its extent")
            file.seek(offset)
            data = file.read(size)
            if len(data) != size:
                raise Problems(f"{path.name}: {name} is truncated at tile {tile}")
            out[row] = np.frombuffer(data, "<u4")
    return out


def load_reference_module(name, *, module_name=None):
    """Load a module from pinned SparkInfer's ``tests/_reference`` directory without colliding with ``tests``."""
    from .fork import REPOSITORY
    import importlib.util
    import sys
    import types

    ref_dir = REPOSITORY / "third_party/sparkinfer/tests/_reference"
    path = ref_dir / name
    if not path.is_file():
        return None
    full_name = module_name or f"_mcq_{path.stem}"
    spec = importlib.util.spec_from_file_location(full_name, path)
    module = importlib.util.module_from_spec(spec)
    saved = {k: sys.modules.get(k) for k in ("tests", "tests._reference")}
    saved_children = {k: v for k, v in sys.modules.items() if k.startswith("tests._reference.")}
    try:
        tests_pkg = types.ModuleType("tests")
        tests_pkg.__path__ = [str(ref_dir.parent)]
        ref_pkg = types.ModuleType("tests._reference")
        ref_pkg.__path__ = [str(ref_dir)]
        sys.modules["tests"] = tests_pkg
        sys.modules["tests._reference"] = ref_pkg
        spec.loader.exec_module(module)
    finally:
        for k in list(sys.modules):
            if k.startswith("tests._reference."):
                sys.modules.pop(k, None)
        sys.modules.update(saved_children)
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev
    return module


def _oracle():
    """The engine's oracle module (pinned SparkInfer, no kernel imports); None where the submodule is absent."""
    return load_reference_module("fitq2_trellis.py", module_name="_mcq_fitq2_oracle")


def _oracle_values(module, words, code):
    if code not in ORACLE_CODES:
        raise KeyError(code)
    values = module.decode_codes(np.ascontiguousarray(words, "<u4").tobytes(), code)
    return values.numpy().astype(np.uint8)
