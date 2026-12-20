"""``mcq verify-fitq2 PACKAGE``: a FITQ 2.0 package checked from its files alone (#1030 C8).

- Structure and metadata: ``config.json``'s four-key ``quantization_config``; the manifest's exact keys, canonical
  bytes, ``meta`` rules, ``signature`` and ``weights_sha256`` (both recomputed from metadata: the manifest bytes and
  the ``tensor_sha256`` strings); every record's exact keys, codes, units, rotations (128 x 128), sign links and part
  names; every shard's size, header, alignment, padding and tensor extents against its records; the index.
- The file layout rule (``file_layout``): one stack (``meta.shards[].group``) per shard, at most one shard per layer
  and stack.
- ``cuteafd.json``: schema, source, the base's ``weights_sha256``; the reply-reference entry against that source and
  the sidecar's header (schema metadata, tensor geometry), outside every index.
- A decode sample: tiles of the first records of every code decoded by MCQ's reference (``fitq_reference``, written
  from the 2.0 spec) and by the engine's independent oracle (SparkInfer ``tests/_reference/fitq_trellis.py``, the
  code values of each tile, placed in 2.0 order), bit for bit, codes and rotated FP32 values; and by the fork's 2.0
  decoder too when it has one (``fitq2.reconstruct_rotated``, C2 #1035).

No tensor-content hash is checked: not ``tensor_sha256`` against bytes, not the shard ``sha256``, not the sidecar's
(TJ). Quality is qualified only by the engine's generated-row verdict.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import struct

import numpy as np

from . import fitq2, fitq_reference as reference, naming

META_KEYS = {"names", "partial", "snapshot", "a8_block_size", "model", "shards", "tensor_sha256", "weights_sha256",
             "signature", "required_features", "optional_extensions", "source_files", "trim"}
KIND_KEYS = {"packed": {"code", "effort", "unit", "rot_in", "rot_out", "sign_in", "tile_order"},
             "plain8": {"rot_in", "rot_out", "sign_in"}, "exact": {"dtype"}, "signs": {"n", "block"}}
COMMON = {"kind", "layer", "role", "shape", "parts", "shard"}
SAMPLE_TILES = 8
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


class Check:
    def __init__(self):
        self.errors = []

    def __call__(self, condition, message):
        if not condition:
            self.errors.append(message)
        return condition

    def done(self, what):
        if self.errors:
            shown = "; ".join(self.errors[:8]) + (f"; and {len(self.errors) - 8} more" if len(self.errors) > 8 else "")
            raise Problems(f"{what}: {shown}")


def _part_spec(name, r):
    """field -> (safetensors name, dtype, shape) the record implies."""
    kind = r["kind"]
    if kind == "exact":
        return {"data": (name, r["dtype"], list(r["shape"]))}
    if kind == "signs":
        return {"bits": (name + ".signs", "U32", [math.ceil(r["n"] / 32)])}
    n, k = r["shape"]
    words = fitq2.CODES[r["code"]]["words"] if kind == "packed" else 0
    return {f: (name + suffix, dtype, shape(n, k, words)) for f, (suffix, dtype, shape) in fitq2.PARTS[kind].items()}


def _records(check, tensors):
    for name, r in sorted(tensors.items()):
        kind = r.get("kind") if isinstance(r, dict) else None
        if not check(kind in KIND_KEYS, f"{name}: kind {kind!r} is not one this writer emits"):
            continue
        if not check(set(r) == COMMON | KIND_KEYS[kind], f"{name}: keys {sorted(set(r) ^ (COMMON | KIND_KEYS[kind]))} "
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
                if not check(r["code"] in fitq2.CODES, f"{name}: code {r['code']!r} has no CuteAFD kernel"):
                    continue
                check(r["tile_order"] == fitq2.TILE_ORDER, f"{name}: tile_order")
                check(isinstance(r["effort"], str) and r["effort"], f"{name}: effort")
                check(type(r["unit"]) is float and struct.unpack("<I", struct.pack("<f", r["unit"]))[0]
                      == fitq2.CODES[r["code"]]["unit_bits"] and float(np.float32(r["unit"])) == r["unit"],
                      f"{name}: unit {r['unit']!r} is not the exact FP32 default of {r['code']}")
        elif kind == "signs":
            check(isinstance(shape, list) and len(shape) == 1 and shape[0] == r["n"] and r["n"] % 128 == 0
                  and r["block"] == fitq2.ROTATION, f"{name}: signs n, block or shape")
        else:
            check(r["dtype"] in fitq2.ITEM_BYTES and isinstance(shape, list) and shape
                  and all(type(d) is int and d > 0 for d in shape), f"{name}: exact dtype or shape")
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
    check(meta.get("required_features", []) == [], "meta.required_features must be empty for this engine")
    check(meta.get("a8_block_size", 128) == fitq2.A8_BLOCK, "meta.a8_block_size: this writer records 128")
    model = meta.get("model")
    check(isinstance(model, dict) and set(model) == {"model_type", "config_sha256"}
          and isinstance(model.get("model_type"), str) and re.fullmatch(r"[0-9a-f]{64}", str(model.get(
              "config_sha256"))), "meta.model")
    digests = meta.get("tensor_sha256")
    check(isinstance(digests, dict) and set(digests) == set(tensors)
          and all(re.fullmatch(r"[0-9a-f]{64}", str(v)) for v in digests.values()),
          "meta.tensor_sha256 must name every record with 64 hex digits")


def _shard(check, path, row, index):
    """One shard's header against its records; returns ``{(group, layer unit)}`` of the records it holds."""
    with path.open("rb") as file:
        size = path.stat().st_size
        check(size == row["bytes"] and size % fitq2.SHARD_ALIGN == 0, f"{path.name}: size {size}")
        length = struct.unpack("<Q", file.read(8))[0]
        check(8 + length == row["data_offset"] and row["data_offset"] % fitq2.ALIGN == 0
              and row["data_offset"] < size, f"{path.name}: data_offset")
        raw = file.read(length)
        text = raw.rstrip(b" ")
        check(text[:1] == b"{" and text[-1:] == b"}" and len(raw) - len(text) < fitq2.ALIGN,
              f"{path.name}: header padding")
        header = _json(text, f"{path.name} header")
        check(header.pop("__metadata__", None) == fitq2.SHARD_METADATA, f"{path.name}: __metadata__")
        data_size = size - row["data_offset"]
        cursor, claimed = 0, set()
        for key, entry in sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            start, end = entry["data_offsets"]
            check(start == cursor and end > start, f"{path.name}: {key} leaves a gap or overlaps")
            cursor = end
            nbytes = end - start
            if key.startswith("__fitq_"):
                ok = entry["dtype"] == "U8" and entry["shape"] == [nbytes]
                if key == "__fitq_shard_pad":
                    check(ok and end == data_size and nbytes < fitq2.SHARD_ALIGN, f"{path.name}: shard pad")
                else:
                    check(ok and re.fullmatch(r"__fitq_pad_\d+", key) and nbytes < fitq2.ALIGN
                          and end % fitq2.ALIGN == 0, f"{path.name}: pad {key}")
                file.seek(row["data_offset"] + start)
                check(not any(file.read(nbytes)), f"{path.name}: pad {key} is not zero")
                continue
            owner = index.get(key)
            if not check(owner is not None, f"{path.name}: {key} belongs to no record"):
                continue
            name, field, dtype, shape = owner
            claimed.add(key)
            check(entry["dtype"] == dtype and entry["shape"] == shape
                  and nbytes == math.prod(shape) * fitq2.ITEM_BYTES[dtype], f"{path.name}: {key} extent")
            if nbytes >= fitq2.ALIGN or field in ("streams", "u8", "s_row"):
                check(start % fitq2.ALIGN == 0, f"{path.name}: {key} is not 256-byte aligned")
        check(cursor == data_size, f"{path.name}: tensors end at {cursor}, data is {data_size}")
    return claimed


def verify(output, *, sample=2, fork_decode=None, oracle=True, name=None):
    """Check one FITQ 2.0 package directory; return the report, or raise ``Problems`` naming what fails."""
    output = Path(output)
    check = Check()
    config = _json((output / "config.json").read_bytes(), "config.json")
    q = config.get("quantization_config")
    check(isinstance(q, dict) and set(q) == set(fitq2.QUANTIZATION_CONFIG) and q.get("quant_method") == "fitq"
          and isinstance(q.get("version"), str) and q.get("tile_order") == fitq2.TILE_ORDER
          and q.get("manifest") == fitq2.MANIFEST, "config.json quantization_config is not the four FITQ 2.0 keys")
    nested = (config.get("text_config") or {}).get("quantization_config")
    check(nested is None or nested == q, "text_config.quantization_config differs")
    text = (output / fitq2.MANIFEST).read_bytes()
    root = _json(text, fitq2.MANIFEST)
    check(set(root) == {"format", "meta", "tensors", "tile_order", "version"}, "manifest top-level keys")
    check(root.get("format") == "FITQ" and root.get("version") == 2 and root.get("tile_order") == fitq2.TILE_ORDER,
          "manifest format, version or tile_order")
    check(json.dumps(root, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode() == text,
          "manifest is not canonical JSON")
    meta, tensors = root.get("meta", {}), root.get("tensors", {})
    check.done("manifest")
    _meta(check, meta, tensors)
    _records(check, tensors)
    check.done("records")
    computed, stored = fitq2.signature_of(text)
    check(computed == stored, "meta.signature does not match the manifest bytes")
    weights = fitq2.weights_sha256(meta["tensor_sha256"], tensors)
    check(weights == meta.get("weights_sha256"), "meta.weights_sha256 does not match the records")
    shards = meta.get("shards", [])
    count = len(shards)
    expected = ["model.safetensors"] if count == 1 else [f"model-{i:05d}-of-{count:05d}.safetensors"
                                                         for i in range(1, count + 1)]
    check([row.get("file") for row in shards] == expected, "shard file names")
    check(all(set(row) == {"file", "bytes", "data_offset", "sha256", "group"} and row["group"] in fitq2.STACKS
              for row in shards), "meta.shards rows (file, bytes, data_offset, sha256, group)")
    check.done("manifest metadata")
    index, weight_map = {}, {}
    for rname, r in tensors.items():
        for f, (st, dtype, shape) in _part_spec(rname, r).items():
            index[st] = (rname, f, dtype, shape)
            weight_map[st] = shards[r["shard"]]["file"]
    claimed = set()
    for row in shards:
        claimed |= _shard(check, output / row["file"], row, index)
    check(claimed == set(index), f"parts missing from their shards: {sorted(set(index) - claimed)[:3]}")
    document = _json((output / fitq2.INDEX).read_bytes(), fitq2.INDEX)
    check(document.get("weight_map") == weight_map, "the index weight_map differs from the manifest")
    check.done("shards")
    # The layout rule: whole layers per shard, one stack per shard.
    spans = {}
    for rname, r in tensors.items():
        group = shards[r["shard"]]["group"]
        key = ("table", rname) if group == "tables" else ("layer", r["layer"]) if r["layer"] >= 0 else None
        if key is not None:
            spans.setdefault((group, key), set()).add(r["shard"])
    for (group, key), files in sorted(spans.items(), key=str):
        check(len(files) == 1, f"{group} {key} spans {len(files)} shards")
    check.done("file layout")
    report = dict(status="passed", output=str(output), weights_sha256=weights, records=len(tensors), shards=count,
                  bytes=sum(row["bytes"] for row in shards), groups=sorted({row["group"] for row in shards}),
                  codes=sorted({r.get("code", "plain8") for r in tensors.values()
                                if r["kind"] in ("packed", "plain8")}))
    report["addendum"] = _addendum(check, output, weights, weight_map)
    check.done(fitq2.ADDENDUM)
    if name is not None:
        report["name"] = _name(check, name, report["addendum"]["source"]["repo"])
        check.done("package name")
    report["decode"] = _decode_sample(output, tensors, shards, sample=sample, fork_decode=fork_decode, oracle=oracle)
    return report


def _addendum(check, output, weights, weight_map):
    path = output / fitq2.ADDENDUM
    if not check(path.is_file(), "cuteafd.json is missing"):
        return {}
    document = _json(path.read_bytes(), fitq2.ADDENDUM)
    allowed = {"schema", "required_features", "source", "base", "provenance", "family", "reply_ref"}
    check(set(document) <= allowed and {"schema", "source", "base", "provenance"} <= set(document),
          f"cuteafd.json keys {sorted(document)}")
    check(document.get("schema") == fitq2.ADDENDUM_SCHEMA, "cuteafd.json schema")
    check(document.get("required_features", []) == [], "cuteafd.json required_features")
    source = document.get("source") or {}
    check(set(source) == {"repo", "revision"} and all(isinstance(v, str) and v for v in source.values()),
          "cuteafd.json source")
    check(document.get("base") == {"weights_sha256": weights}, "cuteafd.json base.weights_sha256 is not the base's")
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
    return dict(source=source, family=document.get("family"), reply_ref=reply)


def _reply_ref_header(check, path, entry):
    """The sidecar's header against its entry: schema metadata and each tensor's geometry. No byte is hashed."""
    from .mc_package import mc_manifest
    if not check(path.is_file(), f"reply_ref sidecar {path.name} is missing"):
        return None
    with path.open("rb") as file:
        length = struct.unpack("<Q", file.read(8))[0]
        header = _json(file.read(length), path.name)
    check(header.pop("__metadata__", None) == mc_manifest.reply_ref_metadata(entry["source"]),
          "reply_ref sidecar schema or source metadata")
    want = {}
    for layer in entry["layers"]:
        mean, rows = mc_manifest.reply_ref_tensors(layer)
        want[mean], want[rows] = ("F32", [entry["experts"], entry["intermediate"]]), ("I32", [entry["experts"]])
    check({k: (v["dtype"], v["shape"]) for k, v in header.items()} == want, "reply_ref sidecar tensors")
    return dict(file=path.name, layers=len(entry["layers"]))


def _name(check, name, source_repo):
    """``<Model>-FITQ-K<width>`` or a mix's ``<Model>-FITQ-K<lo>-<hi>M<mean>``; no ``-MC``, no ``-REFIT``."""
    model = naming.model_name(source_repo)
    match = re.fullmatch(re.escape(model) + r"-FITQ-K([0-9P]+(?:-[0-9P]+M[0-9P]+)?)", name)
    check(match is not None, f"package name {name!r} is not {model}-FITQ-K<width> (or a mix's -K<lo>-<hi>M<mean>)")
    return name


# The decode sample.
def _tiles(streams, sample_count):
    tiles = streams.shape[0] * streams.shape[1]
    picks = sorted({0, tiles - 1, *(i * (tiles - 1) // (sample_count - 1) for i in range(sample_count))})
    return picks


def _decode_sample(output, tensors, shards, *, sample, fork_decode, oracle):
    """Per code, the first ``sample`` records: a few tiles through MCQ's reference and the engine oracle, bit for
    bit; whole matrices through the fork's 2.0 decoder when it has one."""
    chosen, rows = {}, []
    for rname in sorted(tensors):
        r = tensors[rname]
        if r["kind"] in ("packed", "plain8"):
            code = r.get("code", "plain8")
            if len(chosen.setdefault(code, [])) < sample:
                chosen[code].append(rname)
    oracle_module = _oracle() if oracle else None
    for code, names in sorted(chosen.items()):
        for rname in names:
            r = tensors[rname]
            n, k = r["shape"]
            part = lambda field: _read_part(output, shards[r["shard"]], r["parts"][field])
            s_row = np.frombuffer(part("s_row"), "<f4")
            if code == "plain8":
                rows.append(dict(record=rname, code=code, comparison="plain8 has no stream to decode"))
                continue
            words = fitq2.CODES[code]["words"]
            streams = np.frombuffer(part("streams"), "<u4").reshape(k // 16, n // 16, words)
            picks = _tiles(streams, SAMPLE_TILES)
            flat = streams.reshape(-1, words)[picks]
            ours = reference.v2_values(flat, code)
            row = dict(record=rname, code=code, tiles=picks)
            comparisons = ["mcq-reference"]
            if oracle_module is not None:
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
        rows.append(dict(note="the pinned fork has no FITQ 2.0 decoder yet (C2 #1035): reference vs engine oracle"))
    return rows


def _read_part(output, shard, name):
    with (output / shard["file"]).open("rb") as file:
        length = struct.unpack("<Q", file.read(8))[0]
        header = json.loads(file.read(length))
        start, end = header[name]["data_offsets"]
        file.seek(shard["data_offset"] + start)
        return file.read(end - start)


def _oracle():
    """The engine's oracle module (pinned SparkInfer, no kernel imports); None where the submodule is absent."""
    from .fork import REPOSITORY
    import importlib.util
    path = REPOSITORY / "third_party/sparkinfer/tests/_reference/fitq_trellis.py"
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("_mcq_fitq2_oracle", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def mc_words(words, code):
    """2.0 planar tile words in the MC interleave the oracle reads for fq4 (C, F pairs) and fq6 (C, F, F triples);
    every other code is planar in both. Words only move: the code values are the same."""
    if code not in ("fq4", "fq6"):
        return words
    coarse, fine = words[:, :16], words[:, 16:]
    per = fine.shape[1] // 16
    return np.concatenate([coarse[:, :, None], fine.reshape(len(words), 16, per)], axis=2).reshape(len(words), -1)


def _oracle_values(module, words, code):
    name = ORACLE_CODES[code]
    values = module.decode_codes(np.ascontiguousarray(mc_words(words, code), "<u4").tobytes(), name)
    return values.numpy().astype(np.uint8)
