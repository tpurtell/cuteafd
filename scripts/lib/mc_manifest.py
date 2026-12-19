"""Versioned MC discovery metadata shared by publication and loader fixtures.

Discovery reads no tensor payload or header: only the selected three JSON files are needed.
``check_reply_ref_file`` alone reads the small reply-reference sidecar, for writers and attach.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re

SCHEMA = "cuteafd-mc-v1"
MANIFEST = "cuteafd-mc.json"
# MC-FITQ packages opt in: FITQ markers hold the width and every module stores
# a fitq_srow row scale (GPTQModel docs/exl3-fitq-layout.md).
FITQ_FEATURE = "exl3-codebook-fitq"
FITQ_CORE_FEATURE = "fitq-compact-core-v1"
SUPPORTED_FEATURES: frozenset[str] = frozenset({FITQ_FEATURE, FITQ_CORE_FEATURE})
MAX_JSON_BYTES = 512 * 1024 * 1024
ENGRAM_LAYOUT = "fp8_e4m3_f32scale_row_interleaved_v1"
ENGRAM_ROW_BYTES = 100
ENGRAM_MAX_PART_BYTES = 45_000_000_000
ENGRAM_RECIPE = ("vendor BF16 per-row E4M3 round trip, BF16 scale held in F32, "
                 "decode = BF16(F32 code*scale)")
ENGRAM_TENSOR = re.compile(r"model\.layers\.(0|[1-9][0-9]{0,3})\.engram_layer\.multi_head_embedding\.embedding\.weight")
# The optional reply-reference sidecar (#573): its own stack, listed in no view index.
REPLY_REF_SCHEMA = "cuteafd-reply-ref-v1"
REPLY_REF_FILE = "reply-ref-00001-of-00001.safetensors"
REPLY_REF_METHOD = "source-natural-down-input-mean-v1"
REPLY_REF_MARKER = ".reply_ref."
# The schema in one place (RFC #573 R2 section 4): entry fields, nested fields and file metadata.
REPLY_REF_FIELDS = ("schema", "file", "sha256", "source", "layers", "experts", "intermediate", "dtype", "min_rows",
                    "calibration")
REPLY_REF_CALIBRATION = ("dataset", "tokens", "method", "producer")
REPLY_REF_DATASET = ("repo_id", "revision", "sha256sums_sha256")
REPLY_REF_PRODUCER = ("commit",)
# Preserve K8/K6 packages byte for byte. Extra FITQ views are explicit opt-ins.
FITQ_CORE_BITS = (5.5, 5, 4.5, 4)
COMPACT_VIEWS = {bits: "k" + str(bits).replace(".", "p") + "-compact" for bits in (8, 6, *FITQ_CORE_BITS)}
FILES = {"original": ("model.safetensors.index.json", "config.json", "quantize_config.json", 16)}
for bits, view in COMPACT_VIEWS.items():
    tag = view.removesuffix("-compact")
    FILES[view] = (f"model.{tag}.safetensors.index.json", f"config.{tag}.json", f"quantize_config.{tag}.json", bits)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _text(value):
    return isinstance(value, str) and bool(value) and not any(c in value for c in "\0\n\r")


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _fields(value, expected, *, optional=(), strict=True):
    expected = set(expected)
    _require(isinstance(value, dict) and expected <= value.keys()
             and (not strict or value.keys() <= expected.union(optional)),
             f"expected fields {sorted(expected)}" + (f" with optional fields {sorted(optional)}" if optional else ""))


def engram_layer(tensor):
    match = ENGRAM_TENSOR.fullmatch(tensor) if isinstance(tensor, str) else None
    _require(match is not None, "invalid Engram BF16 tensor name")
    return int(match[1])


def engram_part_names(tensor, layer, number):
    return (tensor.removesuffix(".weight") + f".strided_{number:05d}",
            f"engram-fp8-layer-{layer:02d}-part-{number:05d}.safetensors")


def validate_engram_fp8(engram, *, strict=False):
    """Validate the optional alternate without opening tensor files."""
    _fields(engram, ("layout", "row_bytes", "code_dtype", "scale_dtype", "recipe", "layers"),
            strict=strict)
    _require(engram["layout"] == ENGRAM_LAYOUT
             and type(engram["row_bytes"]) is int and engram["row_bytes"] == ENGRAM_ROW_BYTES
             and engram["code_dtype"] == "F8_E4M3" and engram["scale_dtype"] == "F32",
             "invalid FP8 Engram layout")
    recipe = engram["recipe"]
    _require(isinstance(recipe, str)
             and re.fullmatch(re.escape(ENGRAM_RECIPE) + r"; reference=[0-9a-f]{40}", recipe),
             "invalid FP8 Engram recipe or pinned reference")
    layers = engram["layers"]
    _require(isinstance(layers, list) and bool(layers), "FP8 Engram requires layers")
    previous = -1
    for layer in layers:
        _fields(layer, ("tensor", "sha256", "parts"), strict=strict)
        number = engram_layer(layer["tensor"])
        _require(number > previous and _digest(layer["sha256"]),
                 "FP8 Engram layers must be ordered and carry BF16 tensor SHA256")
        previous = number
        parts = layer["parts"]
        _require(isinstance(parts, list) and 0 < len(parts) <= 100_000,
                 "FP8 Engram requires ordered row parts")
        for i, part in enumerate(parts):
            _fields(part, ("tensor", "file", "rows", "sha256"), strict=strict)
            _require((part["tensor"], part["file"]) == engram_part_names(layer["tensor"], number, i),
                     "invalid FP8 Engram part tensor or filename order")
            _require(type(part["rows"]) is int and 0 < part["rows"] * ENGRAM_ROW_BYTES < ENGRAM_MAX_PART_BYTES,
                     "invalid FP8 Engram part extent")
            _require(_digest(part["sha256"]), "invalid FP8 Engram part SHA256")
    return engram


def _check_engram_index(engram, weights, core):
    if engram is None:
        return
    shards = set(weights.values())
    core = set(core)
    for layer in engram["layers"]:
        name = layer["tensor"]
        engram_layer(name)
        # Found through the index under any shard name; the table owns its shard.
        filename = weights.get(name)
        _require(filename is not None and name not in core
                 and all(shard != filename for other, shard in weights.items() if other != name),
                 "BF16 Engram table missing from shared index")
        _require(all(part["tensor"] not in weights and part["file"] not in shards
                     for part in layer["parts"]), "FP8 Engram part leaked into standard index")


def reply_ref_metadata(source):
    """The sidecar file's exact ``__metadata__``: the schema and the source it was computed from."""
    return {"schema": REPLY_REF_SCHEMA, "source_repo": source["repo"], "source_revision": source["revision"]}


def reply_ref_tensors(layer):
    """The sidecar's two tensors of one routed decoder layer: F32 mean ``[E, I]`` and I32 rows ``[E]``."""
    stem = f"model.layers.{layer}.mlp.experts.reply_ref"
    return f"{stem}.down_input_mean", f"{stem}.rows"


def validate_reply_ref(entry, source):
    """Validate the optional ``reply_ref`` object strictly; ``source`` is the manifest's pinned source.

    The sidecar is computed once per family from the source checkpoint, so it binds to the
    source the quant was made from, never to one quant's inventory.
    """
    _fields(entry, REPLY_REF_FIELDS)
    _require(entry["schema"] == REPLY_REF_SCHEMA, "unsupported reply_ref schema")
    _require(entry["file"] == REPLY_REF_FILE, "noncanonical reply_ref file name")
    _require(_digest(entry["sha256"]), "invalid reply_ref SHA256")
    _fields(entry["source"], ("repo", "revision"))
    _require(entry["source"] == source, "reply_ref was computed from a different source checkpoint")
    layers = entry["layers"]
    _require(isinstance(layers, list) and bool(layers) and all(type(n) is int and 0 <= n < 10_000 for n in layers)
             and layers == sorted(set(layers)), "reply_ref layers must be sorted, unique and nonempty")
    _require(all(type(entry[key]) is int and 0 < entry[key] <= 1 << 20 for key in ("experts", "intermediate"))
             and type(entry["min_rows"]) is int and entry["min_rows"] > 0, "invalid reply_ref geometry")
    _require(entry["dtype"] == "F32", "reply_ref means are F32")
    calibration = entry["calibration"]
    _fields(calibration, REPLY_REF_CALIBRATION)
    _fields(calibration["dataset"], REPLY_REF_DATASET)
    _fields(calibration["producer"], REPLY_REF_PRODUCER)
    dataset = calibration["dataset"]
    _require(_text(dataset["repo_id"]) and _text(dataset["revision"]) and _digest(dataset["sha256sums_sha256"]),
             "reply_ref requires a pinned dataset")
    _require(type(calibration["tokens"]) is int and calibration["tokens"] > 0, "invalid reply_ref token count")
    _require(calibration["method"] == REPLY_REF_METHOD, "unknown reply_ref method")
    _require(re.fullmatch(r"[0-9a-f]{40}", str(calibration["producer"]["commit"])) is not None,
             "reply_ref producer must pin a cuteafd commit")
    return entry


def _check_reply_ref_index(entry, weights):
    if entry is None:
        return
    _require(entry["file"] not in weights.values()
             and not any(REPLY_REF_MARKER in name for name in weights), "reply_ref sidecar leaked into a view index")


def check_reply_ref_file(root, entry):
    """Bind the sidecar bytes to ``entry``: SHA256, schema metadata and every tensor's geometry.

    Reads the whole file once (about 250 MiB for Ergo); publication and attach call this,
    discovery never does.
    """
    path = Path(root) / entry["file"]
    data = path.read_bytes()
    _require(hashlib.sha256(data).hexdigest() == entry["sha256"], "reply_ref sidecar SHA256 mismatch")
    _require(len(data) >= 8, "truncated reply_ref sidecar")
    length = int.from_bytes(data[:8], "little")
    _require(8 + length <= len(data), "truncated reply_ref sidecar header")
    header = json.loads(data[8:8 + length])
    _require(header.pop("__metadata__", None) == reply_ref_metadata(entry["source"]),
             "reply_ref sidecar schema or source metadata mismatch")
    experts, intermediate = entry["experts"], entry["intermediate"]
    expected = {}
    for layer in entry["layers"]:
        mean, rows = reply_ref_tensors(layer)
        expected[mean] = ("F32", [experts, intermediate])
        expected[rows] = ("I32", [experts])
    _require(header.keys() == expected.keys()
             and all((header[n]["dtype"], header[n]["shape"]) == expected[n] for n in expected),
             "reply_ref sidecar tensors differ from the manifest geometry")
    cursor = 0
    for name, spec in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
        start, end = spec["data_offsets"]
        items = math.prod(spec["shape"])
        _require(start == cursor and end - start == 4 * items, f"invalid reply_ref extent for {name}")
        cursor = end
    _require(8 + length + cursor == len(data), "reply_ref sidecar payload length differs from its header")


def shared_inventory_digest(weight_map, core_tensors):
    """Hash sorted non-core tensor-name/NUL/shard/newline entries."""
    _require(isinstance(weight_map, dict), "weight_map must be an object")
    core = set(core_tensors)
    _require(core <= weight_map.keys(), "core tensor missing from selected index")
    h = hashlib.sha256()
    for name, shard in sorted(weight_map.items()):
        _require(_text(name) and _text(shard) and shard.endswith(".safetensors")
                 and not shard.startswith(".") and not any(c in shard for c in "/\\"), "invalid tensor or shard name")
        if name not in core:
            h.update(f"{name}\0{shard}\n".encode())
    return h.hexdigest()


def view_fingerprint(name, shared_digest, metadata_sha256):
    h = hashlib.sha256(f"cuteafd-mc-view-v1\0{name}\0{shared_digest}\0".encode())
    for filename, digest in sorted(metadata_sha256.items()):
        h.update(f"{filename}\0{digest}\n".encode())
    return h.hexdigest()


def _read(root, name):
    path = Path(root) / name
    _require(path.stat().st_size <= MAX_JSON_BYTES, f"{name} exceeds metadata limit")
    with path.open("rb") as handle:
        data = handle.read(MAX_JSON_BYTES + 1)
    _require(len(data) <= MAX_JSON_BYTES, f"{name} exceeds metadata limit")
    return data


def validate(manifest, root=None, view=None):
    """Validate schema and optionally selected (or all) view metadata on disk."""
    _fields(manifest, ("schema", "source", "original_core_dtype", "shared_inventory_sha256", "variants"),
            optional=("required_features", "engram_fp8", "exl3_codebook", "reply_ref"))
    if "exl3_codebook" in manifest:
        declaration = manifest["exl3_codebook"]
        _fields(declaration, ("name", "multiplier"))
        _require(declaration in ({"name": "mcg", "multiplier": 0xCBAC1FED},
                                 {"name": "mul1", "multiplier": 0x83DCD12D}),
                 "invalid MC EXL3 codebook declaration")
    engram = validate_engram_fp8(manifest["engram_fp8"]) if "engram_fp8" in manifest else None
    _require(manifest["schema"] == SCHEMA, "unsupported MC schema")
    features = manifest.get("required_features", [])
    _require(isinstance(features, list) and all(isinstance(f, str) for f in features),
             "MC required_features must be a list of strings")
    for feature in features:
        _require(feature in SUPPORTED_FEATURES, f"unsupported MC feature {feature!r}")
    _require(not (FITQ_FEATURE in features and "exl3_codebook" in manifest),
             "MC-FITQ declares no MCG/MUL1 exl3_codebook")
    _fields(manifest["source"], ("repo", "revision"))
    _require(all(_text(v) for v in manifest["source"].values()), "MC requires pinned source")
    reply_ref = validate_reply_ref(manifest["reply_ref"], manifest["source"]) if "reply_ref" in manifest else None
    _require(manifest["original_core_dtype"] in ("BF16", "F32"), "FP8-origin checkpoints must not be MC")
    shared = manifest["shared_inventory_sha256"]
    _require(_digest(shared), "invalid shared inventory digest")
    variants = manifest["variants"]
    _require(isinstance(variants, list) and 2 <= len(variants) <= len(FILES), "MC requires original and compact variants")
    names = set()
    for variant in variants:
        _fields(variant, ("name", "index", "config", "quantize", "core_bits", "core_tensors", "metadata_sha256", "fingerprint"))
        name = variant["name"]
        _require(name in FILES and name not in names, "unknown or duplicate MC variant")
        names.add(name)
        index, config, quantize, bits = FILES[name]
        _require((variant["index"], variant["config"], variant["quantize"]) == (index, config, quantize), "noncanonical MC filenames")
        _require(type(variant["core_bits"]) is type(bits) and variant["core_bits"] == bits, "MC core_bits mismatch")
        core = variant["core_tensors"]
        _require(isinstance(core, list) and bool(core) and all(_text(t) for t in core)
                 and core == sorted(set(core)), "core_tensors must be sorted, nonempty and unique")
        if name == "original":
            _require(not any(t.rsplit(".", 1)[-1] in ("trellis", "suh", "svh", "mcg", "mul1", "fitq", "fitq_srow", "su", "sv") for t in core),
                     "original core contains a quantized tensor")
        hashes = variant["metadata_sha256"]
        _fields(hashes, (index, config, quantize))
        _require(all(_digest(d) for d in hashes.values()), "invalid metadata digest")
        _require(_digest(variant["fingerprint"]) and variant["fingerprint"] == view_fingerprint(name, shared, hashes), "MC fingerprint mismatch")
        if root is not None and (view is None or name == ("original" if view == "fp8-compact" else view)):
            contents = {filename: _read(root, filename) for filename in hashes}
            _require(all(hashlib.sha256(contents[n]).hexdigest() == d for n, d in hashes.items()), "MC metadata digest mismatch")
            weights = json.loads(contents[index])["weight_map"]
            _require(shared_inventory_digest(weights, core) == shared, "MC shared inventory digest mismatch")
            _check_engram_index(engram, weights, core)
            _check_reply_ref_index(reply_ref, weights)
    _require("original" in names, "MC requires original view")
    extended = any(FILES[name][3] in FITQ_CORE_BITS for name in names)
    _require(extended == (FITQ_CORE_FEATURE in features) and (not extended or FITQ_FEATURE in features),
             "extended compact views require the FITQ codebook and matching compact core feature")
    if view is not None:
        _require(("original" if view == "fp8-compact" else view) in names, f"CORE_VIEW={view} is absent")
    return manifest


def build(root, *, source_repo, source_revision, core_tensors, original_core_dtype="BF16",
          required_features=None, engram_fp8=None, exl3_codebook=None, reply_ref=None):
    """Build discovery metadata from sealed view files and their core name lists.

    Does not write or publish anything. `core_tensors` maps variant names to all
    active core tensor names, including trellis rotations and markers.
    """
    variants = []
    shared = None
    for name, core in sorted(core_tensors.items()):
        _require(name in FILES, "unknown MC variant")
        index, config, quantize, bits = FILES[name]
        core = sorted(core)
        weights = json.loads(_read(root, index))["weight_map"]
        digest = shared_inventory_digest(weights, core)
        _require(shared is None or shared == digest, "MC views disagree on shared inventory")
        shared = digest
        hashes = {filename: hashlib.sha256(_read(root, filename)).hexdigest() for filename in (index, config, quantize)}
        variants.append(dict(name=name, index=index, config=config, quantize=quantize, core_bits=bits,
                             core_tensors=core, metadata_sha256=hashes,
                             fingerprint=view_fingerprint(name, digest, hashes)))
    manifest = dict(schema=SCHEMA, source=dict(repo=source_repo, revision=source_revision),
                    original_core_dtype=original_core_dtype, shared_inventory_sha256=shared, variants=variants)
    if required_features is not None:
        manifest["required_features"] = required_features
    if exl3_codebook is not None:
        manifest["exl3_codebook"] = exl3_codebook
    if engram_fp8 is not None:
        manifest["engram_fp8"] = engram_fp8
    if reply_ref is not None:
        manifest["reply_ref"] = reply_ref
    validate(manifest, root)
    if reply_ref is not None:
        check_reply_ref_file(root, reply_ref)
    _require(len(json.dumps(manifest).encode()) <= MAX_JSON_BYTES, "MC manifest exceeds metadata limit")
    return manifest
