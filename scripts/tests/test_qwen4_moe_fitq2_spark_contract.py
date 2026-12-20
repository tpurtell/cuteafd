"""Pure-CPU contract tests for Qwen4 MoE Native FITQ 2.0 Spark & RTX packaging and exporter ABI (#930).

Covers:
1. `_fitq_aot.py` canonical pairs/tags and `fitq_srow_bytes=4` validation for Ask #333
   Qwen4 FITQ 2.0 mixes (`fq2p5+fq3p5` 3 bpw, `fq3p5+fq4p5` 4 bpw, `fq3+fq3p5` 3.25,
   `fq3p5+fq4` / flat `fq3p5` 3.5/3.75, legacy `fq2+fq3`, split `4+q4k6`, and all 12 pairs).
2. `export_b12x_exl3_aot.py` pre-compile argument validation for Qwen4 MoE SM120 (`rtx-tp1/2`)
   and SM121 (`1, 2, 4` Sparks pure TP and `8` Sparks EP2xTP4 `width=128, experts=128`), plus
   fail-closed rejection of naive TP8 `intermediate=64`, missing `fitq_srow_bytes`, compact
   weights, row-addressed Q forms, and A8 on decode capacities (`<= 128`).
3. `package_exl3_aot.py` Qwen4 MoE codebook, geometry, and even-world checks.
4. `package-qwen4moe-program-kit.py` compact-core (`fq6` core stage programs) verification
   and `verify_fitq2_spark_bank` across `1, 2, 4, 8` Sparks + `1, 2` RTX (including `#31367`
   forced-A8 refusal on general FITQ pairs and batch-invariant decode A16 enforcement).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import ModuleType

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


def _install_synthetic_fitq2_bank(
    root: Path,
    bits: tuple[int, int],
    *,
    spark_worlds: tuple[int, ...] = (1, 2, 4, 8),
    rtx_worlds: tuple[int, ...] = (1, 2),
    capacities: tuple[int, ...] = (1, 16, 80, 128, 256, 1024, 2048, 2752, 4096),
    spark_ship_a8: bool = False,
    srow_bytes: int = 4,
) -> Path:
    pkg_dir = root / "pkg"
    for rtx in rtx_worlds:
        width = 512 // rtx
        layout = f"rtx-tp{rtx}"
        for cap in capacities:
            d = pkg_dir / layout / f"m{cap}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "v41_exl3.json").write_text(json.dumps({
                "compute": [12, 0],
                "capacity": cap,
                "hidden": 2048,
                "intermediate": width,
                "experts": 256,
                "top_k": 8,
                "codebook": "fitq",
                "fitq_srow_bytes": srow_bytes,
                "bits": list(bits),
                "output_dtype": "fp32",
                "input_format": "bf16",
                "descriptor_rows": 3,
            }))
    world_specs = {1: (512, 256), 2: (256, 256), 4: (128, 256), 8: (128, 128)}
    for world in spark_worlds:
        width, experts = world_specs[world]
        for rank in range(world):
            layout = f"tp{world}-rank{rank}"
            for cap in capacities:
                variants = [(f"m{cap}", False)]
                if spark_ship_a8 and cap > 128:
                    variants.append((f"m{cap}-a8", True))
                for sub, is_a8 in variants:
                    d = pkg_dir / layout / sub
                    d.mkdir(parents=True, exist_ok=True)
                    meta = {
                        "compute": [12, 1],
                        "sms": 48,
                        "physical_sms": 48,
                        "capacity": cap,
                        "hidden": 2048,
                        "intermediate": width,
                        "experts": experts,
                        "top_k": 8,
                        "codebook": "fitq",
                        "fitq_srow_bytes": srow_bytes,
                        "bits": list(bits),
                        "output_dtype": "bf16",
                        "input_format": "bf16",
                        "descriptor_rows": 3,
                    }
                    if is_a8:
                        meta["activations"] = "a8"
                        meta["fitq_ws_a8"] = {
                            "shared_fc1_rotation": True,
                            "zero_initialized": True,
                            "exclusive_owner": True,
                        }
                    (d / "v41_exl3.json").write_text(json.dumps(meta))
    return pkg_dir


def test_fitq_aot_covers_all_qwen4_fitq2_pairs_and_fp32_srow(fitq_aot) -> None:
    expected = {
        (10325, 10235): "q3k2p5q2k3p5",  # 3.0 bpw (Ask #333)
        (2030, 10235): "fq3q2k3p5",      # 3.25 bpw
        (10235, 4): "q2k3p54",           # flat 3.5 / 3.75 bpw (Ask #333)
        (10235, 10345): "q2k3p5q3k4p5",  # 4.0 bpw (Ask #333)
        (2020, 2030): "fq2fq3",          # legacy 2.5 bpw
        (4, 1046): "4q4k6",              # split K4/K6
    }
    assert len(fitq_aot.FITQ_NATIVE_TAGS) == 12
    for pair, tag in expected.items():
        assert fitq_aot.FITQ_NATIVE_TAGS[pair] == tag
        fitq_aot.validate_srow("fitq", pair, 4)
        with pytest.raises(ValueError, match="fitq_srow_bytes"):
            fitq_aot.validate_srow("fitq", pair, None)
        with pytest.raises(ValueError, match="fitq_srow_bytes"):
            fitq_aot.validate_srow("fitq", pair, 8)


def test_package_exl3_aot_qwen4moe_geometry_codebooks_and_worlds(fitq_aot, exl3_packager) -> None:
    assert exl3_packager.GEOMETRIES["qwen4moe"] == (2048, 512, 256, 8)
    assert "qwen4moe" in exl3_packager.FITQ_GEOMETRIES
    for pair in fitq_aot.FITQ_NATIVE_TAGS:
        for role in ("coordinator", "spark"):
            exl3_packager.check_codebook("qwen4moe", "fitq", pair, role)
    with pytest.raises(ValueError, match="native marker pairs"):
        exl3_packager.check_codebook("qwen4moe", "fitq", (2020, 1046), "spark")
    # Pure intermediate TP over I=512 (4 H128 blocks) divides evenly only for 1, 2, 4;
    # 8 Sparks therefore MUST use EP2xTP4 (width=128, experts=128) rather than width=64.
    assert [w for w in range(1, 9) if exl3_packager.even_world("qwen4moe", w)] == [1, 2, 4]


def test_exporter_validates_qwen4_fitq2_spark_1_2_4_8_and_refuses_tp8_width64(
    monkeypatch, tmp_path: Path
) -> None:
    # Stub _pinned_sparkinfer and capabilities and halt right before CUDA/b12x compilation
    # so we exercise the real pre-compile exporter validation purely on CPU in any worktree.
    before = set(sys.modules)
    try:
        pinned = ModuleType("_pinned_sparkinfer")
        pinned.REVISION = "246f3646234f"
        pinned.SOURCE = str(ROOT / "third_party/sparkinfer")
        monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)

        stub_caps = ModuleType("_sparkinfer_capabilities")
        for fn in (
            "require_routed_fitq",
            "require_routed_fitq_q",
            "require_routed_fitq_ws_a8",
            "require_routed_fitq_q_a8",
            "require_routed_fitq_q_spark_a8",
            "require_routed_fitq_ws_a8_shared_rotation",
            "require_routed_fitq_segments",
        ):
            setattr(stub_caps, fn, lambda: None)
        monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", stub_caps)

        class _ReachedCudaBoundary(RuntimeError):
            pass

        stub_torch = ModuleType("torch")
        stub_torch.cuda = type(
            "cuda", (), {
                "is_available": staticmethod(lambda: False),
                "get_device_properties": staticmethod(lambda _idx: (_ for _ in ()).throw(_ReachedCudaBoundary())),
            }
        )
        monkeypatch.setitem(sys.modules, "torch", stub_torch)

        # Stub b12x compile imports so validation executes all the way through H128/experts checks
        # and stops cleanly at torch.cuda.get_device_properties(0) without requiring GPU/submodule.
        for name in (
            "b12x",
            "b12x.moe",
            "b12x.moe._shared",
            "b12x.moe._shared.kernels",
            "b12x.moe._shared.kernels.w4a16",
            "b12x.moe._shared.kernels.w4a16.host",
            "b12x.moe._shared.kernels.w4a16.mixed_trellis",
            "b12x.moe.fused_moe",
            "b12x.moe.fused_moe._impl",
        ):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        sys.modules["b12x.moe._shared.kernels.w4a16.host"].route_pack_capacity = lambda *a, **k: (0, 0)
        mt = sys.modules["b12x.moe._shared.kernels.w4a16.mixed_trellis"]
        mt.EXL3_AOT_MAX_SMS = 188
        mt.compile_mixed_trellis = lambda *a, **k: None
        mt.make_mixed_trellis_buffers = lambda *a, **k: None
        fm = sys.modules["b12x.moe.fused_moe._impl"]
        fm._projection_mixed_direct_topk_routes = lambda *a, **k: False
        fm._projection_mixed_tile_config = lambda *a, **k: None

        exl3_exporter = _load("qwen4_fitq2_exl3_exporter", ROOT / "python/tools/aot/export_b12x_exl3_aot.py")

        # All Qwen4 FITQ 2.0 pairs pass pre-compile validation across 1/2/4 Sparks (E=256, I=512/256/128)
        # and 8 Sparks EP2xTP4 (E=128, I=128) with fitq_srow_bytes=4!
        for bits in ((10325, 10235), (10235, 10345), (2030, 10235), (10235, 4), (2020, 2030), (4, 1046)):
            for width, experts in ((512, 256), (256, 256), (128, 256), (128, 128)):
                with pytest.raises(_ReachedCudaBoundary):
                    exl3_exporter.export(
                        tmp_path / "out",
                        intermediate=width,
                        experts=experts,
                        capacity=2752,
                        bits=bits,
                        routing="packed",
                        topk=8,
                        output_dtype="bf16",
                        blocks_per_sm=1,
                        hidden=2048,
                        codebook="fitq",
                        activations="a16",
                        fitq_srow_bytes=4,
                        warp_specialized=True,
                        route_block=64,
                    )

        # Naive TP8 (`intermediate=64`) violates rot_in=rot_out=128 and fails closed!
        with pytest.raises(ValueError, match="multiples of 128"):
            exl3_exporter.export(
                tmp_path / "out-w64",
                intermediate=64,
                experts=256,
                capacity=2752,
                bits=(10325, 10235),
                routing="packed",
                topk=8,
                output_dtype="bf16",
                blocks_per_sm=1,
                hidden=2048,
                codebook="fitq",
                activations="a16",
                fitq_srow_bytes=4,
                warp_specialized=True,
                route_block=64,
            )

        # Compact weights, wire input, row_addresses on Q pairs, and missing srow fail closed.
        with pytest.raises(ValueError, match="fitq_srow_bytes"):
            exl3_exporter.export(
                tmp_path / "out-nosrow",
                intermediate=256, experts=256, capacity=2752, bits=(10325, 10235),
                routing="packed", topk=8, output_dtype="bf16", blocks_per_sm=1, hidden=2048,
                codebook="fitq", activations="a16", fitq_srow_bytes=None,
            )
        with pytest.raises(ValueError, match="native marker pairs"):
            exl3_exporter.export(
                tmp_path / "out-compact",
                intermediate=256, experts=256, capacity=2752, bits=(10325, 10235),
                routing="packed", topk=8, output_dtype="bf16", blocks_per_sm=1, hidden=2048,
                codebook="fitq", compact_weights=True, fitq_srow_bytes=4,
            )
        with pytest.raises(ValueError, match="row-address"):
            exl3_exporter.export(
                tmp_path / "out-seg",
                intermediate=256, experts=256, capacity=8192, bits=(10325, 10235),
                routing="packed", topk=8, output_dtype="bf16", blocks_per_sm=1, hidden=2048,
                codebook="fitq", row_addresses=True, warp_specialized=True, fitq_srow_bytes=4,
            )
        # Decode capacity <= 128 refuses FITQ Q A8 (batch-invariant decode A16).
        with pytest.raises(ValueError, match="prefill"):
            exl3_exporter.export(
                tmp_path / "out-dec-a8",
                intermediate=256, experts=256, capacity=64, bits=(2020, 2030),
                routing="packed", topk=8, output_dtype="bf16", blocks_per_sm=1, hidden=2048,
                codebook="fitq", activations="a8", shared_fc1_rotation=True,
                warp_specialized=True, route_block=64, fitq_srow_bytes=4,
            )
    finally:
        for mod in set(sys.modules) - before:
            sys.modules.pop(mod, None)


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


def test_verify_fitq2_spark_bank_covers_1_2_4_8_sparks_pairs_and_refusals(
    tmp_path: Path, kit_packager
) -> None:
    # General Ask #333 & half-step pairs: Spark A16 across 1, 2, 4, 8 Sparks + 1, 2 RTX.
    for bits in ((10325, 10235), (10235, 10345), (2030, 10235), (10235, 4)):
        pkg = _install_synthetic_fitq2_bank(tmp_path / f"bank-{bits[0]}-{bits[1]}", bits, spark_ship_a8=False)
        for spark_world in (1, 2, 4, 8):
            for rtx_world in (1, 2):
                res = kit_packager.verify_fitq2_spark_bank(
                    package_dir=pkg,
                    bits=bits,
                    spark_world=spark_world,
                    rtx_world=rtx_world,
                    require_spark_a8=False,
                )
                assert res["spark_width"] == (128 if spark_world == 8 else 512 // spark_world)
                assert res["spark_experts"] == (128 if spark_world == 8 else 256)
                assert len(res["layouts"]) == 1 + spark_world
        # #31367: forced Spark A8 refused for general pairs.
        with pytest.raises(ValueError, match="#31367"):
            kit_packager.verify_fitq2_spark_bank(
                package_dir=pkg, bits=bits, spark_world=2, require_spark_a8=True
            )

    # Legacy fq2+fq3 preserves Spark A8 when shipped.
    legacy_pkg = _install_synthetic_fitq2_bank(tmp_path / "bank-legacy", (2020, 2030), spark_ship_a8=True)
    res = kit_packager.verify_fitq2_spark_bank(
        package_dir=legacy_pkg, bits=(2020, 2030), spark_world=4, require_spark_a8=True
    )
    assert res["spark_a8"] is True

    # Negative cases: uneven worlds, wrong srow=2, missing tp8-rank7, decode A8.
    for bad_world in (3, 5, 6, 7, 9):
        with pytest.raises(ValueError, match="unsupported Qwen4 MoE FITQ 2.0 Spark world"):
            kit_packager.verify_fitq2_spark_bank(
                package_dir=legacy_pkg, bits=(2020, 2030), spark_world=bad_world
            )

    srow2_pkg = _install_synthetic_fitq2_bank(tmp_path / "bank-srow2", (10325, 10235), srow_bytes=2)
    with pytest.raises(ValueError, match="fitq_srow_bytes=4"):
        kit_packager.verify_fitq2_spark_bank(
            package_dir=srow2_pkg, bits=(10325, 10235), spark_world=2
        )

    bad_dec_pkg = _install_synthetic_fitq2_bank(tmp_path / "bank-bad-dec", (10325, 10235))
    m16_path = bad_dec_pkg / "tp1-rank0/m16/v41_exl3.json"
    m16 = json.loads(m16_path.read_text())
    m16["activations"] = "a8"
    m16_path.write_text(json.dumps(m16))
    with pytest.raises(ValueError, match="batch-invariant"):
        kit_packager.verify_fitq2_spark_bank(
            package_dir=bad_dec_pkg, bits=(10325, 10235), spark_world=1
        )
