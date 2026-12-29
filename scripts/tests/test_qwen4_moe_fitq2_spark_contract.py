"""Pure-CPU contract tests for Qwen4 MoE Native FITQ 2.0 Spark & RTX packaging and exporter ABI (#930).

Covers:
1. `package_exl3_aot.py` Qwen4 MoE codebook, geometry, and even-world checks.
2. `package-qwen4moe-program-kit.py` compact-core (`fq6` core stage programs) verification.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/tools/lib"))
sys.path.insert(0, str(ROOT / "python/tools/aot"))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fitq_aot():
    return _load("qwen4_fitq2_aot_lib", ROOT / "python/tools/lib/_fitq_aot.py")


@pytest.fixture(scope="module")
def exl3_packager():
    return _load("qwen4_fitq2_exl3_packager", ROOT / "python/tools/aot/package_exl3_aot.py")


@pytest.fixture(scope="module")
def kit_packager():
    return _load("qwen4_fitq2_kit_packager", ROOT / "scripts/build/package-qwen4moe-program-kit.py")


def _fake_elf_shared(machine: int) -> bytes:
    header = bytearray(64)
    header[0:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<HH", header, 16, 3, machine)
    return bytes(header)


def _build_minimal_qwen4moe_manifest(packager, *, include_compact_core: bool) -> dict:
    programs = []
    for max_rows, units, owned in packager.WIDENED_GEOMETRIES:
        receipt_sha = hashlib.sha256(f"sm120-r{max_rows}-u{units}-n{owned}".encode()).hexdigest()
        object_sha = hashlib.sha256(f"obj-r{max_rows}-u{units}-n{owned}".encode()).hexdigest()
        table_name = packager.expected_table_name(receipt_sha)
        scratch = max_rows * 4096
        programs.append({
            "name": table_name,
            "family": "qwen4moe",
            "op": "routed_w8a8",
            "capacity_rows": max_rows,
            "object_file": f"qwen4moe_fp8_r{max_rows}_u{units}_n{owned}.o",
            "rank_receipt_file": f"qwen4moe_fp8_r{max_rows}_u{units}_n{owned}.rank-receipt.json",
            "object_sha256": object_sha,
            "geometry": {
                "arch": 120,
                "receipt_sha256": receipt_sha,
                "object_sha256": object_sha,
                "rank_geometry": {
                    "recipe": packager.PACKAGE,
                    "hidden": 2048,
                    "intermediate": 512,
                    "experts": 256,
                    "top_k": 8,
                    "tile_m": 16,
                    "unit_order": "ascending_expert_then_logical_unit",
                    "activation": "dynamic_e4m3_f32_k128",
                    "weight_scale": "f32_128x128",
                    "wire": "bf16",
                    "max_rows": max_rows,
                    "units_per_expert": units,
                    "owned_units": owned,
                    "scratch_regions": {"main": [0, scratch]},
                },
            },
            "scratch_bytes_at_capacity": {"scratch": scratch},
            "pointers": packager.expected_routed_pointers(owned),
            "scalars": [{"name": "rows", "type": "int32"}],
        })

    core_names = list(packager.EXPECTED_CORE_NAMES)
    if include_compact_core:
        core_names.extend(packager.EXPECTED_COMPACT_CORE_NAMES)
    for name in sorted(core_names):
        programs.append({
            "name": name,
            "family": "qwen4moe",
            "op": name.removeprefix("qwen4moe_"),
            "capacity_rows": 4096,
            "geometry": {},
            "pointers": [{"name": "x", "dtype": "bfloat16", "shape": "[rows,2048]", "role": "in"}],
            "scalars": [{"name": "rows", "type": "int32"}],
            "scratch_bytes_at_capacity": {},
        })
    return {"schema": 1, "programs": programs}


def test_package_exl3_aot_qwen4moe_geometry_codebooks_and_worlds(fitq_aot, exl3_packager) -> None:
    assert exl3_packager.GEOMETRIES["qwen4moe"] == (2048, 512, 256, 8)
    assert "qwen4moe" in exl3_packager.FITQ_GEOMETRIES
    for menu in fitq_aot.FITQ_SLOT_CLASSES.values():
        for role in ("coordinator", "spark"):
            exl3_packager.check_codebook("qwen4moe", "fitq", menu, role)
    for bits in ((2020, 2030), (4, 1046)):
        with pytest.raises(ValueError, match="FITQ 2.0 slot packages"):
            exl3_packager.check_codebook("qwen4moe", "fitq", bits, "spark")
    # Universal FITQ 2.0 Spark rule (#1505): every count 1..8 has ep = N / gcd(N, 4),
    # tp = gcd(N, 4), width = 512 / tp, compiled_experts = ceil(256 / ep).
    expected = {
        1: (1, 1, 512, 256), 2: (1, 2, 256, 256), 3: (3, 1, 512, 86), 4: (1, 4, 128, 256),
        5: (5, 1, 512, 52), 6: (3, 2, 256, 86), 7: (7, 1, 512, 37), 8: (2, 4, 128, 128),
    }
    for world, (ep, tp, width, compiled_experts) in expected.items():
        assert fitq_aot.fitq_spark_split(world, 512) == (ep, tp, width)
        assert fitq_aot.fitq_ep_compiled_experts(256, ep) == compiled_experts
    profiles = exl3_packager.profiles_for_role("spark", "qwen4moe", codebook="fitq")
    assert [(p, w, e) for p, w, e, *_ in profiles] == [
        (f"tp{w}-width{width}", width, compiled_experts)
        for w, (_ep, _tp, width, compiled_experts) in expected.items()
    ]


def test_program_kit_compact_core_verification_preserves_default_and_gates_fitq2(
    tmp_path: Path, kit_packager
) -> None:
    native_lib = tmp_path / "libcuteafd_native.so"
    native_lib.write_bytes(_fake_elf_shared(62))

    # 1. Base coordinator kit (no compact-core stages): passes default verify, fails require_compact_core.
    base_manifest = tmp_path / "base-PROGRAMS.json"
    base_manifest.write_text(json.dumps(_build_minimal_qwen4moe_manifest(kit_packager, include_compact_core=False)))
    base_kit = tmp_path / "base-kit"
    kit_packager.package_kit(
        role="coordinator",
        manifest_path=base_manifest,
        native_lib_path=native_lib,
        output_dir=base_kit,
    )
    kit_packager.verify_kit(
        role="coordinator",
        manifest_path=base_manifest,
        kit_dir=base_kit,
        native_lib_path=native_lib,
    )
    with pytest.raises(ValueError, match="compact-core stage programs"):
        kit_packager.verify_kit(
            role="coordinator",
            manifest_path=base_manifest,
            kit_dir=base_kit,
            native_lib_path=native_lib,
            require_compact_core=True,
        )

    # 2. Compact-core kit (all 7 stages required by Qwen4 FITQ 2.0 fq6 dense core): passes both!
    cc_manifest = tmp_path / "cc-PROGRAMS.json"
    cc_manifest.write_text(json.dumps(_build_minimal_qwen4moe_manifest(kit_packager, include_compact_core=True)))
    cc_kit = tmp_path / "cc-kit"
    kit_packager.package_kit(
        role="coordinator",
        manifest_path=cc_manifest,
        native_lib_path=native_lib,
        output_dir=cc_kit,
    )
    kit_packager.verify_kit(
        role="coordinator",
        manifest_path=cc_manifest,
        kit_dir=cc_kit,
        native_lib_path=native_lib,
        require_compact_core=True,
    )

    # 3. Partial compact-core set fails closed at packaging time.
    partial_doc = _build_minimal_qwen4moe_manifest(kit_packager, include_compact_core=True)
    partial_doc["programs"] = [p for p in partial_doc["programs"] if p["name"] != "qwen4moe_shared_gate"]
    partial_manifest = tmp_path / "partial-PROGRAMS.json"
    partial_manifest.write_text(json.dumps(partial_doc))
    with pytest.raises(ValueError, match="incomplete SM120 core inventory"):
        kit_packager.package_kit(
            role="coordinator",
            manifest_path=partial_manifest,
            native_lib_path=native_lib,
            output_dir=tmp_path / "partial-kit",
        )
