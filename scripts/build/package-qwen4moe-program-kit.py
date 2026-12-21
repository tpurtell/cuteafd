#!/usr/bin/env python3
"""Package and verify the production union-role Qwen4 MoE ProgramKit sidecar (CPU only).

Installed beside a union PROGRAMS.json as `<manifest_dir>/qwen4moe/`, this sidecar
cryptographically binds the assembled coordinator (SM120, x86_64) and Spark
(SM121, aarch64) Qwen4-35B-A3B-FP8 program inventories to the exact union
PROGRAMS.json, libcuteafd_native.so ELF binary, and pinned SparkInfer lock.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import tempfile

KIT_SCHEMA = "qwen4moe.program-kit.v3"
ROLE_RECEIPT_SCHEMA = "qwen4moe.union-role-receipt.v3"
CORE_RECEIPT_SCHEMA = "qwen4moe.union-core-receipt.v2"
LIVE_CORE_RECEIPT_SCHEMA = "qwen4moe.union-core-receipt.v3"
PACKAGE = "qwen4moe:fp8"
ROUTED_PREFIX = "qwen4moe_fp8_"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

ROLES = {
    "coordinator": {"sm": 120, "host": "x86_64", "elf_machine": 62},
    "spark": {"sm": 121, "host": "aarch64", "elf_machine": 183},
}

# Exact 52 widened static (max_rows, units_per_expert, owned_units) geometries per role:
# 1 single-row full-unit geometry + 5 capacities (64, 128, 2048, 2752, 4096) x 10 world-1..8 rank slices
# + 1 8192-row tp6 tail geometry.
WIDENED_GEOMETRIES: tuple[tuple[int, int, int], ...] = (
    (1, 4, 1024),
    *(
        (rows, units, owned)
        for rows in (64, 128, 2048, 2752, 4096)
        for units, owned in (
            (1, 128), (1, 146), (1, 147), (1, 170), (1, 171),
            (1, 204), (1, 205), (1, 256), (2, 512), (4, 1024),
        )
    ),
    (8192, 1, 171),
)
WIDENED_GEOMETRY_SET = frozenset(WIDENED_GEOMETRIES)
EXPECTED_ROUTED_PROGRAMS = len(WIDENED_GEOMETRIES)

EXPECTED_CORE_NAMES: tuple[str, ...] = (
    "qwen4moe_add",
    "qwen4moe_add_post_norm",
    "qwen4moe_attn_o_m128",
    "qwen4moe_attn_o_m4096",
    "qwen4moe_attn_o_m64",
    "qwen4moe_attn_post_c",
    "qwen4moe_attn_post_c_kv_fp8",
    "qwen4moe_attn_post_c_kv_i4",
    "qwen4moe_attn_post_c_kv_i8",
    "qwen4moe_attn_post_c_kv_i8_i4",
    "qwen4moe_attn_projection_m128",
    "qwen4moe_attn_projection_m4096",
    "qwen4moe_attn_projection_m64",
    "qwen4moe_gdn_commit",
    "qwen4moe_gdn_commit_m128",
    "qwen4moe_gdn_m128",
    "qwen4moe_gdn_m4096",
    "qwen4moe_gdn_m64",
    "qwen4moe_hc_normed",
    "qwen4moe_hc_post",
    "qwen4moe_hc_post_pre",
    "qwen4moe_hc_pre",
    "qwen4moe_head",
    "qwen4moe_index_commit",
    "qwen4moe_index_commit_m128",
    "qwen4moe_index_expand",
    "qwen4moe_index_topk_m128",
    "qwen4moe_index_topk_m4096",
    "qwen4moe_index_topk_m64",
    "qwen4moe_mtp_feedback",
    "qwen4moe_ple_commit",
    "qwen4moe_ple_commit_m128",
    "qwen4moe_ple_fp8",
    "qwen4moe_router_partials",
    "qwen4moe_router_scores",
    "qwen4moe_shared",
    "qwen4moe_sparse_gqa_kv_fp8_m128",
    "qwen4moe_sparse_gqa_kv_fp8_m4096",
    "qwen4moe_sparse_gqa_kv_fp8_m64",
    "qwen4moe_sparse_gqa_kv_i4_m128",
    "qwen4moe_sparse_gqa_kv_i4_m4096",
    "qwen4moe_sparse_gqa_kv_i4_m64",
    "qwen4moe_sparse_gqa_kv_i8_i4_m128",
    "qwen4moe_sparse_gqa_kv_i8_i4_m4096",
    "qwen4moe_sparse_gqa_kv_i8_i4_m64",
    "qwen4moe_sparse_gqa_kv_i8_m128",
    "qwen4moe_sparse_gqa_kv_i8_m4096",
    "qwen4moe_sparse_gqa_kv_i8_m64",
    "qwen4moe_sparse_gqa_m128",
    "qwen4moe_sparse_gqa_m4096",
    "qwen4moe_sparse_gqa_m64",
)
EXPECTED_CORE_SET = frozenset(EXPECTED_CORE_NAMES)
EXPECTED_BMS_CORE_NAMES: tuple[str, ...] = (
    "qwen4moe_attn_post_c_kv_i4m",
    "qwen4moe_attn_post_c_kv_i8_i4m",
    "qwen4moe_bms_seal_from_kv_i4m",
    "qwen4moe_bms_seal_from_kv_i8_i4m",
    "qwen4moe_bms_seal_kv_i4m",
    "qwen4moe_bms_seal_kv_i8_i4m",
    "qwen4moe_sparse_gqa_kv_i4m_m4096",
    "qwen4moe_sparse_gqa_kv_i4m_m64",
    "qwen4moe_sparse_gqa_kv_i8_i4m_m4096",
    "qwen4moe_sparse_gqa_kv_i8_i4m_m64",
)
EXPECTED_BMS_CORE_SET = frozenset(EXPECTED_BMS_CORE_NAMES)
BMS_CORE_SET = EXPECTED_CORE_SET | EXPECTED_BMS_CORE_SET
EXPECTED_RHT128_CORE_NAMES: tuple[str, ...] = (
    "qwen4moe_attn_post_c_kv_i4mr",
    "qwen4moe_sparse_gqa_kv_i4mr_m4096",
    "qwen4moe_sparse_gqa_kv_i4mr_m64",
)
EXPECTED_RHT128_CORE_SET = frozenset(EXPECTED_RHT128_CORE_NAMES)
BMS_RHT128_CORE_SET = BMS_CORE_SET | EXPECTED_RHT128_CORE_SET
LIVE_KV_SUFFIXES = ("", "_kv_fp8", "_kv_i8", "_kv_i8_i4", "_kv_i4")
LIVE_CORE_BASES = frozenset(
    f"qwen4moe_{op}" for op in (
        "hc_pre", "hc_post_pre", "hc_post", "hc_normed", "ple_fp8", "index_expand",
        *(f"attn_post_c{suffix}" for suffix in LIVE_KV_SUFFIXES),
        *(f"{op}_m{cap}" for cap in (64, 128) for op in ("gdn", "attn_projection", "index_topk", "attn_o")),
        *(f"sparse_gqa{suffix}_m{cap}" for cap in (64, 128) for suffix in LIVE_KV_SUFFIXES),
    )
)
LIVE_CORE_SET = EXPECTED_CORE_SET | {f"{name}_live" for name in LIVE_CORE_BASES}
LIVE_BMS_CORE_SET = LIVE_CORE_SET | EXPECTED_BMS_CORE_SET
LIVE_BMS_RHT128_CORE_SET = LIVE_BMS_CORE_SET | EXPECTED_RHT128_CORE_SET
# Optional MC compact-core (K8/K6 trellis) projection seams: present as a whole (with their
# decode twins in a live kit) or absent. A kit without them still serves CORE_VIEW=original.
EXPECTED_COMPACT_CORE_NAMES: tuple[str, ...] = (
    "qwen4moe_attn_gate",
    "qwen4moe_attn_pack",
    "qwen4moe_gdn_projected_m128",
    "qwen4moe_gdn_projected_m4096",
    "qwen4moe_gdn_projected_m64",
    "qwen4moe_shared_act",
    "qwen4moe_shared_gate",
)
EXPECTED_COMPACT_CORE_SET = frozenset(EXPECTED_COMPACT_CORE_NAMES)
LIVE_COMPACT_CORE_BASES = EXPECTED_COMPACT_CORE_SET - {"qwen4moe_gdn_projected_m4096"}
LIVE_COMPACT_CORE_SET = EXPECTED_COMPACT_CORE_SET | {f"{name}_live" for name in LIVE_COMPACT_CORE_BASES}
_BASE_EXACT_CORE_SETS = (EXPECTED_CORE_SET, BMS_CORE_SET, BMS_RHT128_CORE_SET)
_BASE_LIVE_CORE_SETS = (LIVE_CORE_SET, LIVE_BMS_CORE_SET, LIVE_BMS_RHT128_CORE_SET)
VALID_EXACT_CORE_SETS = _BASE_EXACT_CORE_SETS + tuple(s | EXPECTED_COMPACT_CORE_SET for s in _BASE_EXACT_CORE_SETS)
VALID_LIVE_CORE_SETS = _BASE_LIVE_CORE_SETS + tuple(s | LIVE_COMPACT_CORE_SET for s in _BASE_LIVE_CORE_SETS)
# Only pins with split draft feedback export this stage. Require both
# variants in live kits and the complete compact core in either format.
MTP_NORM = "qwen4moe_mtp_norm"
VALID_EXACT_CORE_SETS += tuple(s | EXPECTED_COMPACT_CORE_SET | {MTP_NORM} for s in _BASE_EXACT_CORE_SETS)
VALID_LIVE_CORE_SETS += tuple(s | LIVE_COMPACT_CORE_SET | {MTP_NORM, f"{MTP_NORM}_live"} for s in _BASE_LIVE_CORE_SETS)
ALL_CORE_NAMES_SET = LIVE_BMS_RHT128_CORE_SET | LIVE_COMPACT_CORE_SET | {MTP_NORM, f"{MTP_NORM}_live"}
LIVE_ROWS_OPERAND = {"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}



def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_bytes(payload: object) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_json_text(payload: object) -> str:
    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write bytes via temp file + replace so hardlinked slot files are never mutated in place."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.tmp-")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def validate_sha256(value: object, label: str) -> str:
    require(isinstance(value, str) and bool(SHA256_RE.fullmatch(value)), f"{label}: expected 64-hex SHA-256")
    require(value != "0" * 64, f"{label}: all-zero SHA-256 is invalid")
    return value


def expected_table_name(receipt_sha256: str) -> str:
    validate_sha256(receipt_sha256, "receipt_sha256")
    return ROUTED_PREFIX + base64.urlsafe_b64encode(bytes.fromhex(receipt_sha256)).decode("ascii").rstrip("=")


def normalize_role(role: str) -> str:
    if role in ("spark", "expert", "spark-expert"):
        return "spark"
    if role == "coordinator":
        return "coordinator"
    raise ValueError(f"unsupported Qwen4 MoE role: {role!r}")


def expected_routed_pointers(owned_units: int) -> list[dict[str, str]]:
    weight = f"[{owned_units},128,2048]"
    scale = f"[{owned_units},1,16]"
    return [
        {"name": "x", "dtype": "bfloat16", "shape": "[rows,2048]", "role": "in"},
        {"name": "ids", "dtype": "int32", "shape": "[rows,8]", "role": "in"},
        {"name": "weights", "dtype": "bfloat16", "shape": "[rows,8]", "role": "in"},
        {"name": "first_unit", "dtype": "int16", "shape": "[256]", "role": "in"},
        {"name": "gate", "dtype": "float8_e4m3fn", "shape": weight, "role": "in"},
        {"name": "gate_scale", "dtype": "float32", "shape": scale, "role": "in"},
        {"name": "up", "dtype": "float8_e4m3fn", "shape": weight, "role": "in"},
        {"name": "up_scale", "dtype": "float32", "shape": scale, "role": "in"},
        {"name": "down", "dtype": "float8_e4m3fn", "shape": f"[{owned_units},2048,128]", "role": "in"},
        {"name": "down_scale", "dtype": "float32", "shape": f"[{owned_units},16,1]", "role": "in"},
        {"name": "out", "dtype": "bfloat16", "shape": "[rows,2048]", "role": "out"},
        {"name": "scratch", "dtype": "uint8", "shape": "[scratch_bytes]", "role": "scratch"},
    ]


def verify_elf(data: bytes, expected_type: int, expected_machine: int, label: str) -> None:
    require(len(data) >= 20, f"{label}: truncated ELF header")
    require(data[:6] == b"\x7fELF\x02\x01", f"{label}: expected 64-bit little-endian ELF")
    e_type, e_machine = struct.unpack_from("<HH", data, 16)
    require(e_type == expected_type, f"{label}: expected ELF e_type={expected_type}, got {e_type}")
    require(e_machine == expected_machine, f"{label}: expected ELF e_machine={expected_machine}, got {e_machine}")


def verify_shared_library(path: Path, expected_machine: int, label: str) -> str:
    require(path.is_file(), f"{label}: missing shared library {path}")
    data = path.read_bytes()
    verify_elf(data, expected_type=3, expected_machine=expected_machine, label=label)
    return sha256_bytes(data)


def read_sparkinfer_lock(path: Path) -> tuple[str, str]:
    require(path.is_file(), f"missing SparkInfer lock file {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    require(isinstance(doc, dict), f"invalid SparkInfer lock JSON in {path}")
    rev = doc.get("revision")
    tree = doc.get("source_tree_sha256")
    require(isinstance(rev, str) and bool(re.fullmatch(r"[0-9a-f]{40,64}", rev)),
            f"{path}: invalid SparkInfer revision {rev!r}")
    validate_sha256(tree, f"{path}: source_tree_sha256")
    return rev, tree


def validate_routed_program(program: dict, expected_sm: int) -> dict:
    require(isinstance(program, dict), "routed program entry must be a JSON object")
    name = program.get("name")
    require(isinstance(name, str) and name.startswith(ROUTED_PREFIX),
            f"invalid routed Qwen4 MoE program name {name!r}")
    require(program.get("family") == "qwen4moe", f"{name}: unexpected family {program.get('family')!r}")
    require(program.get("op") == "routed_w8a8", f"{name}: expected op='routed_w8a8', got {program.get('op')!r}")
    require("card_plans" not in program, f"{name}: unexpected card_plans in static rank geometry")

    geom = program.get("geometry")
    require(isinstance(geom, dict), f"{name}: missing geometry object")
    require(geom.get("arch") == expected_sm, f"{name}: expected arch SM{expected_sm}, got {geom.get('arch')!r}")
    receipt_sha = validate_sha256(geom.get("receipt_sha256"), f"{name}: receipt_sha256")
    object_sha = validate_sha256(geom.get("object_sha256"), f"{name}: object_sha256")
    want_name = expected_table_name(receipt_sha)
    require(name == want_name, f"{name}: table name does not match receipt_sha256 ({want_name})")
    # The union exporter uses a stable compile label independent of the
    # actual object/receipt digest-derived public table name.
    object_file = program.get("object_file")
    rank_receipt_file = program.get("rank_receipt_file")
    require(object_file is not None and rank_receipt_file is not None,
            f"{name}: incomplete union object/receipt filenames")
    require(isinstance(object_file, str) and isinstance(rank_receipt_file, str)
            and re.fullmatch(r"qwen4moe_fp8_r[0-9]+_u[0-9]+_n[0-9]+\.o", object_file)
            and rank_receipt_file == object_file.removesuffix(".o") + ".rank-receipt.json"
            and program.get("object_sha256") == object_sha,
            f"{name}: invalid union object/receipt filenames or object hash")

    rank = geom.get("rank_geometry")
    require(isinstance(rank, dict), f"{name}: missing rank_geometry")
    max_rows = rank.get("max_rows")
    units = rank.get("units_per_expert")
    owned = rank.get("owned_units")
    require(
        isinstance(max_rows, int) and not isinstance(max_rows, bool) and 1 <= max_rows <= 2**31 - 1
        and isinstance(units, int) and not isinstance(units, bool) and units in (1, 2, 4)
        and isinstance(owned, int) and not isinstance(owned, bool) and 1 <= owned <= 1024
        and owned % units == 0 and owned // units <= 256,
        f"{name}: invalid rank_geometry dimensions ({max_rows}, {units}, {owned})",
    )
    require(
        rank.get("recipe") == PACKAGE
        and rank.get("hidden") == 2048
        and rank.get("intermediate") == 512
        and rank.get("experts") == 256
        and rank.get("top_k") == 8
        and rank.get("tile_m") == 16
        and rank.get("unit_order") == "ascending_expert_then_logical_unit"
        and rank.get("activation") == "dynamic_e4m3_f32_k128"
        and rank.get("weight_scale") == "f32_128x128"
        and rank.get("wire") == "bf16",
        f"{name}: invalid Qwen4 MoE rank_geometry contract",
    )
    require(program.get("capacity_rows") == max_rows, f"{name}: capacity_rows differs from max_rows")
    require(object_file == f"qwen4moe_fp8_r{max_rows}_u{units}_n{owned}.o",
            f"{name}: union object filename disagrees with rank geometry")

    scratch_map = program.get("scratch_bytes_at_capacity")
    require(
        isinstance(scratch_map, dict) and set(scratch_map) == {"scratch"}
        and isinstance(scratch_map["scratch"], int) and not isinstance(scratch_map["scratch"], bool)
        and scratch_map["scratch"] > 0,
        f"{name}: invalid scratch_bytes_at_capacity",
    )
    scratch = scratch_map["scratch"]
    regions = rank.get("scratch_regions")
    require(isinstance(regions, dict) and bool(regions), f"{name}: missing scratch_regions")
    spans = []
    for region_name, bounds in regions.items():
        require(
            isinstance(region_name, str) and isinstance(bounds, list) and len(bounds) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in bounds),
            f"{name}: invalid scratch_region {region_name!r}",
        )
        spans.append((bounds[0], bounds[1]))
    spans.sort()
    end = 0
    for start, length in spans:
        require(length > 0 and start >= end, f"{name}: overlapping or empty scratch_region")
        end = start + length
    require(end == scratch, f"{name}: scratch_regions end {end} differs from scratch {scratch}")

    pointers = program.get("pointers")
    want_pointers = expected_routed_pointers(owned)
    require(
        isinstance(pointers, list) and len(pointers) == len(want_pointers)
        and all(
            isinstance(actual, dict)
            and all(actual.get(k) == want[k] for k in ("name", "dtype", "shape", "role"))
            for actual, want in zip(pointers, want_pointers)
        ),
        f"{name}: routed pointer ABI mismatch",
    )
    scalars = program.get("scalars")
    require(
        isinstance(scalars, list) and len(scalars) == 1
        and isinstance(scalars[0], dict)
        and scalars[0].get("name") == "rows" and scalars[0].get("type") == "int32",
        f"{name}: routed scalar ABI mismatch",
    )

    return {
        "table_name": name,
        "geometry_key": f"sm{expected_sm}-r{max_rows}-u{units}-n{owned}",
        "arch": expected_sm,
        "max_rows": max_rows,
        "units_per_expert": units,
        "owned_units": owned,
        "scratch_bytes": scratch,
        "receipt_sha256": receipt_sha,
        "object_sha256": object_sha,
        "rank_geometry": rank,
        "record_sha256": sha256_bytes(canonical_json_bytes(program)),
        "object_file": object_file,
        "rank_receipt_file": rank_receipt_file,
    }


def validate_core_program(program: dict) -> dict:
    require(isinstance(program, dict), "core program entry must be a JSON object")
    name = program.get("name")
    require(isinstance(name, str) and name in ALL_CORE_NAMES_SET,
            f"unexpected Qwen4 MoE core program {name!r}")
    require(program.get("family") == "qwen4moe", f"{name}: unexpected family {program.get('family')!r}")
    expected_op = name.removeprefix("qwen4moe_")
    require(program.get("op") == expected_op and program.get("op") != "routed_w8a8",
            f"{name}: expected op={expected_op!r}, got {program.get('op')!r}")
    capacity = program.get("capacity_rows")
    require(isinstance(capacity, int) and not isinstance(capacity, bool) and capacity > 0,
            f"{name}: invalid capacity_rows {capacity!r}")
    scratch_map = program.get("scratch_bytes_at_capacity")
    require(isinstance(scratch_map, dict), f"{name}: missing scratch_bytes_at_capacity")
    require(set(scratch_map) <= {"scratch"}, f"{name}: unknown scratch keys {sorted(scratch_map)}")
    scratch = scratch_map.get("scratch", 0)
    require(isinstance(scratch, int) and not isinstance(scratch, bool) and scratch >= 0,
            f"{name}: invalid scratch bytes {scratch!r}")
    pointers = program.get("pointers")
    scalars = program.get("scalars")
    geometry = program.get("geometry")
    require(isinstance(pointers, list) and bool(pointers), f"{name}: missing pointers")
    require(isinstance(scalars, list), f"{name}: missing scalars")
    require(isinstance(geometry, dict), f"{name}: missing geometry")
    return {
        "name": name,
        "op": expected_op,
        "capacity_rows": capacity,
        "scratch_bytes": scratch,
        "pointers": pointers,
        "scalars": scalars,
        "geometry": geometry,
        "record_sha256": sha256_bytes(canonical_json_bytes(program)),
    }


def bind_live_core(core_by_name: dict[str, dict], entries: list[dict]) -> None:
    """Verify the 29 non-BMS decode twins (plus the 6 compact-core twins when the optional compact
    set is present) against their exact programs and bind every core object."""
    records = {entry["name"]: entry for entry in entries if entry["name"] in core_by_name}
    for name, core in core_by_name.items():
        record = records[name]
        entry = record.get("entry")
        require(isinstance(entry, str) and entry.startswith(f"_mlir_cuteafd_{name}__"),
                f"{name}: wrong core object entry")
        scratch_pointers = [p for p in core["pointers"] if p["name"] == "scratch" or p["role"] == "scratch"]
        owners = record["scratch_bytes_at_capacity"]
        require((not scratch_pointers and not owners) or
                (len(scratch_pointers) == 1 and scratch_pointers[0]["name"] == scratch_pointers[0]["role"] == "scratch"
                 and core["scratch_bytes"] > 0), f"{name}: scratch bytes do not match the scratch pointer")
        core["record_json"] = canonical_json_bytes(record).decode("utf-8")
        core["entry"] = entry
        core["object_sha256"] = validate_sha256(record.get("object_sha256"), f"{name}: object_sha256")
    bases = LIVE_CORE_BASES | (LIVE_COMPACT_CORE_BASES if EXPECTED_COMPACT_CORE_SET <= core_by_name.keys()
                               else frozenset())
    if MTP_NORM in core_by_name:
        bases = bases | {MTP_NORM}
    for base_name in sorted(bases):
        name = f"{base_name}_live"
        base, live = core_by_name[base_name], core_by_name[name]
        require(live["capacity_rows"] == base["capacity_rows"]
                and "live_rows" not in base["geometry"]
                and live["geometry"] == {**base["geometry"], "live_rows": True}
                and live["geometry"]["live_rows"] is True
                and isinstance(records[base_name].get("params"), dict)
                and records[name].get("params") == {**records[base_name]["params"], "live_rows": True}
                and live["pointers"] == [*base["pointers"], LIVE_ROWS_OPERAND]
                and live["scalars"] == base["scalars"]
                and live["scratch_bytes"] <= base["scratch_bytes"],
                f"{name}: incompatible live core ABI, geometry, capacity or scratch")


def is_live_core(core: list[dict]) -> bool:
    """A live coordinator inventory carries its `*_live` decode twins (validated as a whole set)."""
    return any(row["name"].endswith("_live") for row in core)


def core_receipt_rows(core: list[dict]) -> list[dict]:
    # Preserve the exact digest preimage across JSON readers' float and key-order conventions.
    if is_live_core(core):
        return [{key: row[key] for key in ("name", "record_json", "record_sha256")} for row in core]
    return core


def extract_manifest_qwen4moe(manifest: dict, role: str) -> tuple[list[dict], list[dict]]:
    role_key = normalize_role(role)
    spec = ROLES[role_key]
    programs = manifest.get("programs")
    require(isinstance(programs, list), "PROGRAMS.json missing programs array")
    qwen_entries = [p for p in programs if isinstance(p, dict) and p.get("family") == "qwen4moe"]
    names = [p.get("name") for p in qwen_entries]
    require(len(names) == len(set(names)), "PROGRAMS.json contains duplicate qwen4moe program names")

    routed_by_geom: dict[tuple[int, int, int], dict] = {}
    core_by_name: dict[str, dict] = {}
    for entry in qwen_entries:
        name = entry.get("name")
        if isinstance(name, str) and name.startswith(ROUTED_PREFIX):
            binding = validate_routed_program(entry, spec["sm"])
            key = (binding["max_rows"], binding["units_per_expert"], binding["owned_units"])
            require(key in WIDENED_GEOMETRY_SET,
                    f"{role_key}: unexpected routed Qwen4 MoE geometry {binding['geometry_key']}")
            require(key not in routed_by_geom,
                    f"{role_key}: duplicate routed Qwen4 MoE geometry {binding['geometry_key']}")
            routed_by_geom[key] = binding
        else:
            require(role_key == "coordinator",
                    f"spark PROGRAMS.json must not contain coordinator core program {name!r}")
            binding = validate_core_program(entry)
            core_by_name[binding["name"]] = binding

    missing_routed = sorted(WIDENED_GEOMETRY_SET - set(routed_by_geom))
    if missing_routed:
        raise ValueError(
            f"{role_key}: missing {len(missing_routed)} widened SM{spec['sm']} routed geometries "
            f"(first: {missing_routed[0]})"
        )
    require(len(routed_by_geom) == EXPECTED_ROUTED_PROGRAMS,
            f"{role_key}: expected {EXPECTED_ROUTED_PROGRAMS} widened routed programs, got {len(routed_by_geom)}")

    if role_key == "coordinator":
        missing_core = sorted(EXPECTED_CORE_SET - set(core_by_name))
        if missing_core:
            raise ValueError(
                f"coordinator: missing {len(missing_core)} SM120 core templates (first: {missing_core[0]})"
            )
        keys = core_by_name.keys()
        if keys in VALID_LIVE_CORE_SETS:
            bind_live_core(core_by_name, qwen_entries)
        else:
            require(keys in VALID_EXACT_CORE_SETS, "coordinator: incomplete SM120 core inventory")
    else:
        require(not core_by_name, "spark role must carry 0 coordinator core templates")

    routed = [routed_by_geom[k] for k in WIDENED_GEOMETRIES]
    core = [core_by_name[k] for k in sorted(core_by_name)]
    return routed, core


def verify_objects_dir(objects_dir: Path, routed: list[dict], expected_machine: int) -> None:
    require(objects_dir.is_dir(), f"missing objects directory {objects_dir}")
    for row in routed:
        obj = objects_dir / row["object_file"]
        require(obj.is_file(), f"{row['table_name']}: missing union object {obj.name}")
        data = obj.read_bytes()
        verify_elf(data, expected_type=1, expected_machine=expected_machine, label=str(obj))
        actual_sha = sha256_bytes(data)
        require(actual_sha == row["object_sha256"],
                f"{obj.name}: object_sha256 mismatch ({actual_sha} != {row['object_sha256']})")
        receipt = objects_dir / row["rank_receipt_file"]
        require(receipt.is_file(), f"{row['table_name']}: missing union rank receipt")
        raw = receipt.read_bytes()
        require(sha256_bytes(raw) == row["receipt_sha256"],
                f"{receipt.name}: receipt_sha256 mismatch")
        doc = json.loads(raw)
        header_path = obj.with_suffix(".h")
        require(header_path.is_file()
                and sha256_bytes(header_path.read_bytes()) == doc.get("header_sha256")
                and doc.get("schema") == "qwen4moe.union-rank-program.v1"
                and doc.get("label") == obj.stem
                and doc.get("arch") == row["arch"]
                and doc.get("geometry") == row["rank_geometry"]
                and doc.get("scratch_bytes") == {"scratch": row["scratch_bytes"]}
                and doc.get("object_sha256") == actual_sha
                and doc.get("abi") == {
                    "pointers": [[p[k] for k in ("name", "dtype", "shape", "role")]
                                 for p in expected_routed_pointers(row["owned_units"])],
                    "scalars": [["rows", "int32"]], "stream": "stream",
                }
                and bool(doc.get("rank_bindings")),
                f"{receipt.name}: union rank receipt differs from manifest or header")


def validate_role_receipt_doc(
    receipt: dict,
    expected_role: str,
    *,
    expected_manifest_sha256: str | None = None,
    expected_library_sha256: str | None = None,
    expected_lock: tuple[str, str] | None = None,
    manifest_routed: list[dict] | None = None,
) -> dict:
    role_key = normalize_role(expected_role)
    spec = ROLES[role_key]
    require(isinstance(receipt, dict), f"{role_key}: role receipt must be a JSON object")
    require(
        receipt.get("schema") == ROLE_RECEIPT_SCHEMA,
        f"{role_key}: unsupported role receipt schema {receipt.get('schema')!r}; "
        f"expected {ROLE_RECEIPT_SCHEMA!r} ({EXPECTED_ROUTED_PROGRAMS}-program multi-wave inventory) — "
        "rebuild/repackage the union kit via ./wip.sh or scripts/build/package-qwen4moe-program-kit.py",
    )
    require(receipt.get("package") == PACKAGE, f"{role_key}: unexpected package {receipt.get('package')!r}")
    require(receipt.get("role") == role_key, f"{role_key}: role mismatch {receipt.get('role')!r}")
    require(receipt.get("host") == spec["host"], f"{role_key}: host mismatch {receipt.get('host')!r}")
    require(receipt.get("sm") == spec["sm"], f"{role_key}: SM mismatch {receipt.get('sm')!r}")
    require(receipt.get("elf_machine") == spec["elf_machine"],
            f"{role_key}: elf_machine mismatch {receipt.get('elf_machine')!r}")

    manifest_sha = validate_sha256(receipt.get("manifest_sha256"), f"{role_key}: manifest_sha256")
    library_sha = validate_sha256(receipt.get("library_sha256"), f"{role_key}: library_sha256")
    if expected_manifest_sha256 is not None:
        require(manifest_sha == expected_manifest_sha256, f"{role_key}: role receipt manifest_sha256 mismatch")
    if expected_library_sha256 is not None:
        require(library_sha == expected_library_sha256, f"{role_key}: role receipt library_sha256 mismatch")
    if expected_lock is not None:
        require(receipt.get("sparkinfer_revision") == expected_lock[0],
                f"{role_key}: role receipt sparkinfer_revision mismatch")
        require(receipt.get("sparkinfer_source_tree_sha256") == expected_lock[1],
                f"{role_key}: role receipt sparkinfer_source_tree_sha256 mismatch")

    require(receipt.get("expected_routed_programs") == EXPECTED_ROUTED_PROGRAMS,
            f"{role_key}: expected_routed_programs must be {EXPECTED_ROUTED_PROGRAMS}")
    programs = receipt.get("programs")
    require(isinstance(programs, list) and len(programs) == EXPECTED_ROUTED_PROGRAMS,
            f"{role_key}: role receipt must bind exactly {EXPECTED_ROUTED_PROGRAMS} routed programs")
    seen_geoms = set()
    seen_names = set()
    for row in programs:
        require(isinstance(row, dict), f"{role_key}: invalid routed program binding in role receipt")
        table_name = row.get("table_name")
        receipt_sha = validate_sha256(row.get("receipt_sha256"), f"{role_key}: {table_name} receipt_sha256")
        validate_sha256(row.get("object_sha256"), f"{role_key}: {table_name} object_sha256")
        validate_sha256(row.get("record_sha256"), f"{role_key}: {table_name} record_sha256")
        require(table_name == expected_table_name(receipt_sha),
                f"{role_key}: {table_name} does not match receipt_sha256")
        require(row.get("arch") == spec["sm"], f"{role_key}: {table_name} wrong SM")
        key = (row.get("max_rows"), row.get("units_per_expert"), row.get("owned_units"))
        require(key in WIDENED_GEOMETRY_SET, f"{role_key}: {table_name} unexpected geometry {key}")
        require(key not in seen_geoms and table_name not in seen_names,
                f"{role_key}: duplicate routed program {table_name}")
        seen_geoms.add(key)
        seen_names.add(table_name)
    require(seen_geoms == WIDENED_GEOMETRY_SET, f"{role_key}: role receipt geometry set incomplete")
    if manifest_routed is not None:
        require(programs == manifest_routed,
                f"{role_key}: role receipt routed records differ from sibling PROGRAMS.json")
    return receipt


def package_kit(
    *,
    role: str,
    manifest_path: Path,
    native_lib_path: Path,
    output_dir: Path,
    sparkinfer_lock_path: Path | None = None,
    objects_dir: Path | None = None,
    spark_role_receipt_path: Path | None = None,
) -> dict:
    role_key = normalize_role(role)
    spec = ROLES[role_key]
    require(manifest_path.is_file(), f"missing PROGRAMS.json at {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = sha256_bytes(manifest_bytes)
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    require(isinstance(manifest, dict), f"invalid JSON object in {manifest_path}")

    library_sha = verify_shared_library(native_lib_path, spec["elf_machine"], str(native_lib_path))
    lock_info = read_sparkinfer_lock(sparkinfer_lock_path) if sparkinfer_lock_path is not None else None

    routed, core = extract_manifest_qwen4moe(manifest, role_key)
    if objects_dir is not None:
        verify_objects_dir(objects_dir, routed, spec["elf_machine"])

    live_core = is_live_core(core)
    if live_core:
        require(lock_info is not None and objects_dir is not None,
                "live coordinator kit requires its SparkInfer lock and compiled objects")
        for row in core:
            obj = objects_dir / (row["name"] + ".o")
            data = obj.read_bytes()
            verify_elf(data, expected_type=1, expected_machine=spec["elf_machine"], label=str(obj))
            require(sha256_bytes(data) == row["object_sha256"], f"{obj.name}: core object_sha256 mismatch")
    role_receipt = {
        "schema": ROLE_RECEIPT_SCHEMA,
        "package": PACKAGE,
        "role": role_key,
        "host": spec["host"],
        "sm": spec["sm"],
        "elf_machine": spec["elf_machine"],
        "manifest_sha256": manifest_sha,
        "library_sha256": library_sha,
        "expected_routed_programs": len(routed),
        "programs": routed,
    }
    if lock_info is not None:
        role_receipt["sparkinfer_revision"] = lock_info[0]
        role_receipt["sparkinfer_source_tree_sha256"] = lock_info[1]
    role_receipt_bytes = canonical_json_text(role_receipt).encode("utf-8")
    role_receipt_sha = sha256_bytes(role_receipt_bytes)

    core_receipt_bytes: bytes | None = None
    core_meta: dict | None = None
    if role_key == "coordinator":
        core_receipt = {
            "schema": LIVE_CORE_RECEIPT_SCHEMA if live_core else CORE_RECEIPT_SCHEMA,
            "role": "coordinator",
            "sm": 120,
            "manifest_sha256": manifest_sha,
            "library_sha256": library_sha,
            "expected_core_programs": len(core),
            "programs": core_receipt_rows(core),
        }
        if lock_info is not None:
            core_receipt["sparkinfer_revision"] = lock_info[0]
            core_receipt["sparkinfer_source_tree_sha256"] = lock_info[1]
        core_receipt_bytes = canonical_json_text(core_receipt).encode("utf-8")
        core_meta = {
            "receipt": "core/core-receipt.json",
            "receipt_sha256": sha256_bytes(core_receipt_bytes),
            "program_count": len(core),
        }

    roles_entry = {
        role_key: {
            "receipt": f"roles/{role_key}/role-receipt.json",
            "receipt_sha256": role_receipt_sha,
            "host": spec["host"],
            "sm": spec["sm"],
            "elf_machine": spec["elf_machine"],
            "manifest_sha256": manifest_sha,
            "library_sha256": library_sha,
            "program_count": len(routed),
        }
    }

    spark_bytes: bytes | None = None
    if spark_role_receipt_path is not None:
        require(role_key == "coordinator", "--spark-role-receipt is only valid when packaging the coordinator kit")
        require(spark_role_receipt_path.is_file(), f"missing Spark role receipt {spark_role_receipt_path}")
        spark_bytes = spark_role_receipt_path.read_bytes()
        spark_doc = validate_role_receipt_doc(
            json.loads(spark_bytes.decode("utf-8")),
            "spark",
            expected_lock=lock_info,
        )
        roles_entry["spark"] = {
            "receipt": "roles/spark/role-receipt.json",
            "receipt_sha256": sha256_bytes(spark_bytes),
            "host": "aarch64",
            "sm": 121,
            "elf_machine": 183,
            "manifest_sha256": spark_doc["manifest_sha256"],
            "library_sha256": spark_doc["library_sha256"],
            "program_count": EXPECTED_ROUTED_PROGRAMS,
        }

    kit = {
        "schema": KIT_SCHEMA,
        "package": PACKAGE,
        "role": role_key,
        "host": spec["host"],
        "sm": spec["sm"],
        "elf_machine": spec["elf_machine"],
        "manifest_sha256": manifest_sha,
        "library_sha256": library_sha,
        "roles": roles_entry,
        "core": core_meta,
    }
    if lock_info is not None:
        kit["sparkinfer_revision"] = lock_info[0]
        kit["sparkinfer_source_tree_sha256"] = lock_info[1]
    kit_bytes = canonical_json_text(kit).encode("utf-8")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_dir.parent, prefix=".qwen4moe-kit-") as tmp:
        stage = Path(tmp) / "qwen4moe"
        (stage / "roles" / role_key).mkdir(parents=True)
        (stage / "roles" / role_key / "role-receipt.json").write_bytes(role_receipt_bytes)
        if core_receipt_bytes is not None:
            (stage / "core").mkdir(parents=True)
            (stage / "core" / "core-receipt.json").write_bytes(core_receipt_bytes)
        if spark_bytes is not None:
            (stage / "roles" / "spark").mkdir(parents=True, exist_ok=True)
            (stage / "roles" / "spark" / "role-receipt.json").write_bytes(spark_bytes)
        (stage / "kit.json").write_bytes(kit_bytes)
        if output_dir.exists():
            shutil.rmtree(output_dir)
        os.replace(stage, output_dir)
    return kit


def attach_spark_role(
    *,
    kit_dir: Path,
    spark_receipt_path: Path,
    spark_manifest_path: Path | None = None,
    spark_native_lib_path: Path | None = None,
) -> dict:
    kit_path = kit_dir / "kit.json"
    require(kit_path.is_file(), f"missing coordinator kit.json in {kit_dir}")
    kit = json.loads(kit_path.read_text(encoding="utf-8"))
    require(isinstance(kit, dict) and kit.get("schema") == KIT_SCHEMA and kit.get("role") == "coordinator",
            f"{kit_path}: attach-spark requires a coordinator {KIT_SCHEMA} kit")
    require(isinstance(kit.get("roles"), dict) and "coordinator" in kit["roles"],
            f"{kit_path}: coordinator kit missing roles.coordinator")
    require(spark_receipt_path.is_file(), f"missing Spark role receipt {spark_receipt_path}")

    expected_lock = None
    if "sparkinfer_revision" in kit or "sparkinfer_source_tree_sha256" in kit:
        expected_lock = (kit.get("sparkinfer_revision"), kit.get("sparkinfer_source_tree_sha256"))

    expected_manifest_sha = None
    manifest_routed = None
    if spark_manifest_path is not None:
        spark_manifest_bytes = spark_manifest_path.read_bytes()
        expected_manifest_sha = sha256_bytes(spark_manifest_bytes)
        manifest_routed, _ = extract_manifest_qwen4moe(json.loads(spark_manifest_bytes.decode("utf-8")), "spark")
    expected_lib_sha = None
    if spark_native_lib_path is not None:
        expected_lib_sha = verify_shared_library(spark_native_lib_path, 183, str(spark_native_lib_path))

    spark_bytes = spark_receipt_path.read_bytes()
    spark_doc = validate_role_receipt_doc(
        json.loads(spark_bytes.decode("utf-8")),
        "spark",
        expected_manifest_sha256=expected_manifest_sha,
        expected_library_sha256=expected_lib_sha,
        expected_lock=expected_lock,
        manifest_routed=manifest_routed,
    )
    spark_dest = kit_dir / "roles/spark/role-receipt.json"
    atomic_write_bytes(spark_dest, spark_bytes)
    kit["roles"]["spark"] = {
        "receipt": "roles/spark/role-receipt.json",
        "receipt_sha256": sha256_bytes(spark_bytes),
        "host": "aarch64",
        "sm": 121,
        "elf_machine": 183,
        "manifest_sha256": spark_doc["manifest_sha256"],
        "library_sha256": spark_doc["library_sha256"],
        "program_count": EXPECTED_ROUTED_PROGRAMS,
    }
    atomic_write_bytes(kit_path, canonical_json_text(kit).encode("utf-8"))
    return kit


def verify_kit(
    *,
    role: str,
    manifest_path: Path,
    kit_dir: Path,
    native_lib_path: Path | None = None,
    sparkinfer_lock_path: Path | None = None,
    require_spark: bool = False,
    require_compact_core: bool = False,
) -> dict:
    role_key = normalize_role(role)
    spec = ROLES[role_key]
    require(kit_dir.is_dir(), f"missing Qwen4 MoE ProgramKit directory {kit_dir}")
    kit_path = kit_dir / "kit.json"
    require(kit_path.is_file(), f"missing {kit_path}")
    kit = json.loads(kit_path.read_text(encoding="utf-8"))
    require(isinstance(kit, dict), f"{kit_path}: expected JSON object")
    require(
        kit.get("schema") == KIT_SCHEMA,
        f"{kit_path}: unsupported schema {kit.get('schema')!r}; "
        f"expected {KIT_SCHEMA!r} ({EXPECTED_ROUTED_PROGRAMS}-program multi-wave inventory) — "
        "rebuild/repackage the union kit via ./wip.sh or scripts/build/package-qwen4moe-program-kit.py",
    )
    require(kit.get("package") == PACKAGE, f"{kit_path}: unexpected package {kit.get('package')!r}")
    require(kit.get("role") == role_key, f"{kit_path}: role mismatch (expected {role_key}, got {kit.get('role')!r})")
    require(kit.get("host") == spec["host"], f"{kit_path}: host mismatch")
    require(kit.get("sm") == spec["sm"], f"{kit_path}: SM mismatch")
    require(kit.get("elf_machine") == spec["elf_machine"], f"{kit_path}: elf_machine mismatch")

    require(manifest_path.is_file(), f"missing PROGRAMS.json at {manifest_path}")
    manifest_bytes = manifest_path.read_bytes()
    manifest_sha = sha256_bytes(manifest_bytes)
    require(kit.get("manifest_sha256") == manifest_sha,
            f"{kit_path}: manifest_sha256 does not match {manifest_path}")
    manifest = json.loads(manifest_bytes.decode("utf-8"))
    require(isinstance(manifest, dict), f"{manifest_path}: expected JSON object")

    library_sha = validate_sha256(kit.get("library_sha256"), f"{kit_path}: library_sha256")
    if native_lib_path is not None:
        actual_lib_sha = verify_shared_library(native_lib_path, spec["elf_machine"], str(native_lib_path))
        require(actual_lib_sha == library_sha,
                f"{kit_path}: library_sha256 does not match {native_lib_path}")

    expected_lock = read_sparkinfer_lock(sparkinfer_lock_path) if sparkinfer_lock_path is not None else None
    if expected_lock is not None:
        require(kit.get("sparkinfer_revision") == expected_lock[0],
                f"{kit_path}: sparkinfer_revision differs from {sparkinfer_lock_path}")
        require(kit.get("sparkinfer_source_tree_sha256") == expected_lock[1],
                f"{kit_path}: sparkinfer_source_tree_sha256 differs from {sparkinfer_lock_path}")
    elif "sparkinfer_revision" in kit or "sparkinfer_source_tree_sha256" in kit:
        rev = kit.get("sparkinfer_revision")
        tree = kit.get("sparkinfer_source_tree_sha256")
        require(isinstance(rev, str) and bool(re.fullmatch(r"[0-9a-f]{40,64}", rev)),
                f"{kit_path}: invalid sparkinfer_revision")
        validate_sha256(tree, f"{kit_path}: sparkinfer_source_tree_sha256")
        expected_lock = (rev, tree)

    routed, core = extract_manifest_qwen4moe(manifest, role_key)
    roles_meta = kit.get("roles")
    require(isinstance(roles_meta, dict), f"{kit_path}: missing roles map")
    role_meta = roles_meta.get(role_key)
    require(isinstance(role_meta, dict), f"{kit_path}: missing roles.{role_key}")
    rel_receipt = role_meta.get("receipt")
    require(rel_receipt == f"roles/{role_key}/role-receipt.json",
            f"{kit_path}: unexpected roles.{role_key}.receipt {rel_receipt!r}")
    receipt_path = kit_dir / rel_receipt
    require(receipt_path.is_file(), f"missing {receipt_path}")
    receipt_bytes = receipt_path.read_bytes()
    require(sha256_bytes(receipt_bytes) == role_meta.get("receipt_sha256"),
            f"{receipt_path}: receipt_sha256 mismatch with kit.json")
    require(role_meta.get("manifest_sha256") == manifest_sha
            and role_meta.get("library_sha256") == library_sha
            and role_meta.get("sm") == spec["sm"]
            and role_meta.get("host") == spec["host"]
            and role_meta.get("elf_machine") == spec["elf_machine"]
            and role_meta.get("program_count") == EXPECTED_ROUTED_PROGRAMS,
            f"{kit_path}: inconsistent roles.{role_key} summary")
    validate_role_receipt_doc(
        json.loads(receipt_bytes.decode("utf-8")),
        role_key,
        expected_manifest_sha256=manifest_sha,
        expected_library_sha256=library_sha,
        expected_lock=expected_lock,
        manifest_routed=routed,
    )

    if role_key == "coordinator":
        core_meta = kit.get("core")
        require(isinstance(core_meta, dict), f"{kit_path}: coordinator kit missing core receipt metadata")
        require(core_meta.get("receipt") == "core/core-receipt.json"
                and core_meta.get("program_count") == len(core),
                f"{kit_path}: invalid coordinator core receipt summary")
        core_path = kit_dir / "core/core-receipt.json"
        require(core_path.is_file(), f"missing {core_path}")
        core_bytes = core_path.read_bytes()
        require(sha256_bytes(core_bytes) == core_meta.get("receipt_sha256"),
                f"{core_path}: core receipt_sha256 mismatch with kit.json")
        core_doc = json.loads(core_bytes.decode("utf-8"))
        live_core = is_live_core(core)
        require(not live_core or expected_lock is not None, f"{core_path}: missing live kit SparkInfer identity")
        require(isinstance(core_doc, dict)
                and core_doc.get("schema") == (LIVE_CORE_RECEIPT_SCHEMA if live_core else CORE_RECEIPT_SCHEMA)
                and core_doc.get("role") == "coordinator"
                and core_doc.get("sm") == 120
                and core_doc.get("manifest_sha256") == manifest_sha
                and core_doc.get("library_sha256") == library_sha
                and core_doc.get("expected_core_programs") == len(core)
                and core_doc.get("programs") == core_receipt_rows(core),
                f"{core_path}: core receipt does not match sibling PROGRAMS.json")
        if expected_lock is not None:
            require(core_doc.get("sparkinfer_revision") == expected_lock[0]
                    and core_doc.get("sparkinfer_source_tree_sha256") == expected_lock[1],
                    f"{core_path}: core receipt SparkInfer lock mismatch")
        if require_compact_core:
            present_core = {row["name"] for row in core}
            missing_compact = sorted(EXPECTED_COMPACT_CORE_SET - present_core)
            require(
                not missing_compact,
                f"{core_path}: Qwen4 MoE FITQ 2.0 / compact core requires all {len(EXPECTED_COMPACT_CORE_SET)} "
                f"compact-core stage programs (missing: {missing_compact})",
            )
        if require_spark or "spark" in roles_meta:
            spark_meta = roles_meta.get("spark")
            require(isinstance(spark_meta, dict), f"{kit_path}: missing attached Spark role receipt")
            require(spark_meta.get("receipt") == "roles/spark/role-receipt.json"
                    and spark_meta.get("sm") == 121
                    and spark_meta.get("host") == "aarch64"
                    and spark_meta.get("elf_machine") == 183
                    and spark_meta.get("program_count") == EXPECTED_ROUTED_PROGRAMS,
                    f"{kit_path}: invalid attached Spark role metadata")
            spark_path = kit_dir / "roles/spark/role-receipt.json"
            require(spark_path.is_file(), f"missing {spark_path}")
            spark_bytes = spark_path.read_bytes()
            require(sha256_bytes(spark_bytes) == spark_meta.get("receipt_sha256"),
                    f"{spark_path}: attached Spark receipt_sha256 mismatch with kit.json")
            validate_role_receipt_doc(
                json.loads(spark_bytes.decode("utf-8")),
                "spark",
                expected_manifest_sha256=spark_meta.get("manifest_sha256"),
                expected_library_sha256=spark_meta.get("library_sha256"),
                expected_lock=expected_lock,
            )
    else:
        require(kit.get("core") is None, f"{kit_path}: spark kit must not advertise coordinator core receipts")
        require("coordinator" not in roles_meta, f"{kit_path}: spark kit must not advertise coordinator role")

    return kit


# Qwen4 MoE native FITQ 2.0 routed pair & Spark bank contract constants (#930).
FITQ2_SPARK_WORLDS: dict[int, tuple[int, int, int, int]] = {
    # world -> (ep_world, tp_world, intermediate_width, owned_experts)
    1: (1, 1, 512, 256),
    2: (1, 2, 256, 256),
    4: (1, 4, 128, 256),
    8: (2, 4, 128, 128),
}
FITQ2_RTX_WORLDS: dict[int, tuple[int, int]] = {
    # rtx_ranks -> (intermediate_width, owned_experts)
    1: (512, 256),
    2: (256, 256),
}
FITQ2_LEGACY_SPARK_A8_PAIRS: frozenset[tuple[int, int]] = frozenset({
    (2020, 2030),  # fq2+fq3
    (4, 1046),     # t4+q4k6
})
FITQ2_DECODE_MAX_ROWS = 128


def verify_fitq2_spark_bank(
    *,
    package_dir: Path,
    bits: tuple[int, int],
    spark_world: int,
    rtx_world: int = 1,
    capacities: tuple[int, ...] = (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096),
    require_spark_a8: bool = False,
) -> dict:
    """Verify an installed Qwen4 MoE native FITQ 2.0 EXL3 package directory (CPU only).

    Enforces:
    - `fitq_srow_bytes == 4` (FP32 row scales), `codebook == "fitq"`, `hidden == 2048`, `top_k == 8`
    - `1, 2, 4, 8` Sparks (`8` Sparks = EP2xTP4 width=128, experts=128; uneven worlds refused)
    - `1, 2` RTX coordinator layouts (`rtx-tp1`, `rtx-tp2`) when `rtx_world > 0`
    - Strict batch-invariant decode (`capacity <= 128` strictly A16)
    - `#31367` Spark A16 policy: refuses forced `require_spark_a8=True` on general FITQ pairs
      outside shipped legacy `(2020, 2030)` and `(4, 1046)`.
    """
    require(spark_world in FITQ2_SPARK_WORLDS,
            f"unsupported Qwen4 MoE FITQ 2.0 Spark world {spark_world} (supported: {sorted(FITQ2_SPARK_WORLDS)})")
    require(rtx_world == 0 or rtx_world in FITQ2_RTX_WORLDS,
            f"unsupported Qwen4 MoE FITQ 2.0 RTX world {rtx_world} (supported: 0, 1, 2)")
    require(len(bits) == 2 and bits[0] != bits[1], f"FITQ 2.0 requires two distinct decoder tiers, got {bits}")
    if require_spark_a8:
        require(
            tuple(bits) in FITQ2_LEGACY_SPARK_A8_PAIRS,
            f"Spark FITQ A8 prefill is unsupported for general pair {bits} (#31367; "
            f"restricted to {sorted(FITQ2_LEGACY_SPARK_A8_PAIRS)})",
        )
    require(package_dir.is_dir(), f"missing Qwen4 MoE FITQ 2.0 package directory {package_dir}")

    checked_layouts: list[str] = []

    def _check_manifest(path: Path, *, compute: list[int], sms: int | None, width: int, experts: int,
                        output_dtype: str, cap: int, expect_a8: bool, is_spark: bool) -> None:
        require(path.is_file(), f"missing FITQ 2.0 manifest {path}")
        meta = json.loads(path.read_text(encoding="utf-8"))
        require(meta.get("codebook") == "fitq", f"{path}: expected codebook='fitq'")
        require(meta.get("fitq_srow_bytes") == 4, f"{path}: FITQ 2.0 requires fitq_srow_bytes=4")
        require(meta.get("bits") == list(bits), f"{path}: bits {meta.get('bits')} != {list(bits)}")
        require(meta.get("hidden") == 2048 and meta.get("top_k") == 8, f"{path}: Qwen4 MoE hidden/top_k mismatch")
        require(meta.get("intermediate") == width and width >= 128 and width % 128 == 0,
                f"{path}: intermediate {meta.get('intermediate')} != {width} (H128-aligned)")
        require(meta.get("experts") == experts, f"{path}: experts {meta.get('experts')} != {experts}")
        require(meta.get("output_dtype") == output_dtype, f"{path}: output_dtype != {output_dtype}")
        require(meta.get("capacity") == cap, f"{path}: capacity != {cap}")
        require(meta.get("descriptor_rows", 3) == 3, f"{path}: FITQ 2.0 forbids compact descriptor_rows")
        require(not meta.get("row_addresses", False), f"{path}: FITQ 2.0 forbids row_addresses")
        if is_spark or "compute" in meta:
            require(meta.get("compute") == compute, f"{path}: compute {meta.get('compute')} != {compute}")
        if sms is not None:
            require(meta.get("sms") == sms, f"{path}: sms {meta.get('sms')} != {sms}")
        is_a8 = meta.get("activations", "a16") == "a8"
        if cap <= FITQ2_DECODE_MAX_ROWS:
            require(not is_a8, f"{path}: decode capacity m{cap} must run A16 (batch-invariant)")
        require(is_a8 == expect_a8, f"{path}: activations a8={is_a8} != expected {expect_a8}")
        if expect_a8 and is_spark:
            ws = meta.get("fitq_ws_a8") or {}
            require(ws.get("shared_fc1_rotation") is True, f"{path}: Spark A8 requires shared_fc1_rotation=true")

    if rtx_world > 0:
        width, experts = FITQ2_RTX_WORLDS[rtx_world]
        layout = f"rtx-tp{rtx_world}"
        for cap in capacities:
            _check_manifest(
                package_dir / layout / f"m{cap}" / "v41_exl3.json",
                compute=[12, 0], sms=None, width=width, experts=experts,
                output_dtype="fp32", cap=cap, expect_a8=False, is_spark=False,
            )
        checked_layouts.append(layout)

    _ep, _tp, spark_width, spark_experts = FITQ2_SPARK_WORLDS[spark_world]
    for rank in range(spark_world):
        layout = f"tp{spark_world}-rank{rank}"
        for cap in capacities:
            _check_manifest(
                package_dir / layout / f"m{cap}" / "v41_exl3.json",
                compute=[12, 1], sms=48, width=spark_width, experts=spark_experts,
                output_dtype="bf16", cap=cap, expect_a8=False, is_spark=True,
            )
            if require_spark_a8 and cap > FITQ2_DECODE_MAX_ROWS:
                _check_manifest(
                    package_dir / layout / f"m{cap}-a8" / "v41_exl3.json",
                    compute=[12, 1], sms=48, width=spark_width, experts=spark_experts,
                    output_dtype="bf16", cap=cap, expect_a8=True, is_spark=True,
                )
        checked_layouts.append(layout)

    return {
        "bits": list(bits),
        "spark_world": spark_world,
        "spark_width": spark_width,
        "spark_experts": spark_experts,
        "rtx_world": rtx_world,
        "layouts": checked_layouts,
        "spark_a8": require_spark_a8,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)

    pkg = sub.add_parser("package", help="Generate a fail-closed union ProgramKit beside PROGRAMS.json")
    pkg.add_argument("--role", choices=("coordinator", "spark", "expert", "spark-expert"), required=True)
    pkg.add_argument("--manifest", type=Path, required=True)
    pkg.add_argument("--native-lib", type=Path, required=True)
    pkg.add_argument("--output", type=Path, required=True)
    pkg.add_argument("--sparkinfer-lock", type=Path)
    pkg.add_argument("--objects-dir", type=Path)
    pkg.add_argument("--spark-role-receipt", type=Path)

    attach = sub.add_parser("attach-spark", help="Attach a verified Spark role receipt to a coordinator ProgramKit")
    attach.add_argument("--kit", type=Path, required=True)
    attach.add_argument("--spark-receipt", type=Path, required=True)
    attach.add_argument("--spark-manifest", type=Path)
    attach.add_argument("--spark-native-lib", type=Path)

    ver = sub.add_parser("verify", help="Verify a union ProgramKit against PROGRAMS.json and native library")
    ver.add_argument("--role", choices=("coordinator", "spark", "expert", "spark-expert"), required=True)
    ver.add_argument("--manifest", type=Path, required=True)
    ver.add_argument("--kit", type=Path, required=True)
    ver.add_argument("--native-lib", type=Path)
    ver.add_argument("--sparkinfer-lock", type=Path)
    ver.add_argument("--require-spark", action="store_true")
    ver.add_argument("--require-compact-core", action="store_true")

    args = parser.parse_args(argv)
    try:
        if args.action == "package":
            package_kit(
                role=args.role,
                manifest_path=args.manifest,
                native_lib_path=args.native_lib,
                output_dir=args.output,
                sparkinfer_lock_path=args.sparkinfer_lock,
                objects_dir=args.objects_dir,
                spark_role_receipt_path=args.spark_role_receipt,
            )
        elif args.action == "attach-spark":
            attach_spark_role(
                kit_dir=args.kit,
                spark_receipt_path=args.spark_receipt,
                spark_manifest_path=args.spark_manifest,
                spark_native_lib_path=args.spark_native_lib,
            )
        else:
            verify_kit(
                role=args.role,
                manifest_path=args.manifest,
                kit_dir=args.kit,
                native_lib_path=args.native_lib,
                sparkinfer_lock_path=args.sparkinfer_lock,
                require_spark=args.require_spark,
                require_compact_core=args.require_compact_core,
            )
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"qwen4moe ProgramKit error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
