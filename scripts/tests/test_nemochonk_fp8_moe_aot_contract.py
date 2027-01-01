"""Contract tests for NemoChonk ungated MXFP4 W4A8 clamped_relu2 AOT packaging."""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import math
import runpy
import struct
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_packager():
    spec = importlib.util.spec_from_file_location(
        "nemochonk_fp8_moe_packager",
        ROOT / "python/tools/aot/package_fp8_moe_aot.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _geom(
    *,
    name: str = "nemochonk_nano",
    hidden: int = 768,
    slice_: int = 4096,
    experts: int = 512,
    top_k: int = 10,
    intermediate: int = 4096,
    tp: int = 1,
    kind: str = "mxfp4a8",
    weights: str = "mxfp4",
    activations: str = "a8",
    activation: str = "clamped_relu2",
    projection: str = "bf16",
    swiglu_limit: float = 16.0,
    swiglu_alpha=None,
    swiglu_beta=None,
):
    return types.SimpleNamespace(
        name=name,
        hidden=hidden,
        slice=slice_,
        experts=experts,
        top_k=top_k,
        intermediate=intermediate,
        tp=tp,
        kind=kind,
        weights=weights,
        activations=activations,
        activation=activation,
        projection=projection,
        swiglu_limit=swiglu_limit,
        swiglu_alpha=swiglu_alpha,
        swiglu_beta=swiglu_beta,
    )


def test_clamped_relu2_abi7_words_and_segmented_forms():
    packager = _load_packager()
    assert packager.STORAGE["mxfp4a8"] == 2
    assert packager.ACTIVATION["clamped_relu2"] == 7

    caps = [1, 16, 80, 128, 256, 1024, 4096]
    nano_coord = _geom(name="nemochonk_nano", hidden=768, slice_=4096, intermediate=4096, tp=1)
    nano_coord_tp2 = _geom(name="nemochonk_nano", hidden=768, slice_=2048, intermediate=4096, tp=2)
    flash_spark = _geom(name="nemochonk_flash", hidden=1536, slice_=1792, intermediate=7168, tp=4)

    for g, wire, expected_input in ((nano_coord, False, 1), (nano_coord_tp2, False, 1), (flash_spark, True, 7)):
        words = packager.info_words(g, caps, wire)
        assert len(words) == packager.INFO_WORDS
        assert words[0] == packager.ABI_VERSION | (2 << 8) | (7 << 16) | (1 << 24)
        assert words[1:8] == [g.hidden, g.slice, g.experts, g.top_k, g.intermediate, g.tp, expected_input]
        assert struct.unpack("<f", struct.pack("<I", words[8]))[0] == 16.0
        assert words[9:18] == [7, 1, 16, 80, 128, 256, 1024, 4096, 0]
        assert words[18] == struct.unpack("<I", struct.pack("<f", 1.0))[0]
        assert words[19] == struct.unpack("<I", struct.pack("<f", 0.0))[0]

    assert packager.segmented_forms(nano_coord, wire=True, fused=True) == ("auto",)
    assert packager.segmented_forms(nano_coord, wire=False, fused=True) == ()
    assert packager.segmented_forms(flash_spark, wire=True, fused=True) == ("auto",)
    # Existing gated MXFP4 keeps its multi-form segmented policy unchanged.
    legacy_mxfp4 = _geom(kind="mxfp4", weights="mxfp4", activations="a16", activation="silu_bf16_product", swiglu_limit=0.0)
    assert packager.segmented_forms(legacy_mxfp4, wire=True, fused=True) == packager.FORMS


def test_clamped_relu2_and_mxfp4_fail_closed_combinations():
    packager = _load_packager()
    caps = [1, 16, 128]

    for bad_limit in (0.0, -16.0, math.nan, math.inf):
        with pytest.raises(ValueError):
            packager.info_words(_geom(swiglu_limit=bad_limit), caps, True)
        with pytest.raises(ValueError):
            packager.activation_params("clamped_relu2", "mxfp4", None, None, bad_limit)

    for bad_alpha, bad_beta in ((2.0, 0.0), (1.0, 1.0)):
        with pytest.raises(ValueError):
            packager.info_words(_geom(swiglu_alpha=bad_alpha, swiglu_beta=bad_beta), caps, True)

    # clamped_relu2 requires kind="mxfp4a8" and weights="mxfp4".
    for kind, weights in (("fp8", "fp8"), ("mxfp4", "mxfp4"), ("nvfp4a4", "nvfp4"), ("bf16", "bf16"), ("mxfp8", "mxfp8")):
        with pytest.raises(ValueError):
            packager.info_words(_geom(kind=kind, weights=weights, activation="clamped_relu2"), caps, False)

    # mxfp4a8 rejects any non-clamped_relu2 activation, and mxfp4 rejects invalid activations.
    for activation in ("silu_bf16_product", "silu_post_clamp_fp32_product", "swigluoai", "situ", "silu_fp32_once"):
        with pytest.raises(ValueError):
            packager.info_words(_geom(kind="mxfp4a8", weights="mxfp4", activation=activation), caps, True)
    for activation in ("silu_post_clamp_fp32_product", "swigluoai", "situ", "silu_fp32_once"):
        with pytest.raises(ValueError):
            packager.info_words(_geom(kind="mxfp4", weights="mxfp4", activations="a16", activation=activation, swiglu_limit=0.0), caps, True)


def test_verify_accepts_and_validates_clamped_relu2_manifests(tmp_path: Path):
    packager = _load_packager()

    def write_pkg(root: Path, *, role: str, geometry: str, hidden: int, inter: int, tp: int, input_kind: str,
                  weights: str = "mxfp4", activation: str = "clamped_relu2", limit: float = 16.0,
                  segments: list[dict] | None = None):
        layout = f"tp{tp}"
        slice_ = inter // tp
        so = root / layout / packager.LIBRARY
        so.parent.mkdir(parents=True, exist_ok=True)
        so.write_bytes(b"stub-so")
        act_row_bytes = (slice_ + slice_ // 32 + 15) // 16 * 16
        if segments is None:
            segments = (
                [{"capacity": packager.SEGMENT_MAX_ROWS, "form": "auto", "minimum_rows": 1, "act_row_bytes": act_row_bytes}]
                if role == "spark" else []
            )
        manifest = {
            "schema": packager.SCHEMA,
            "role": role,
            "geometry": geometry,
            "sparkinfer_revision": "5ade42980774",
            "compute": [12, 1 if role == "spark" else 0],
            "sms": 48 if role == "spark" else 188,
            "layouts": {
                layout: {
                    "tp": tp, "hidden": hidden, "slice": slice_, "experts": 512, "top_k": 10,
                    "intermediate": inter, "swiglu_limit": limit, "input": input_kind,
                    "weights": weights, "activation": activation, "projection": "bf16",
                    "abi_version": packager.ABI_VERSION, "swiglu_alpha": 1.0, "swiglu_beta": 0.0,
                    "segments": segments, "reply_producers": [],
                    "capacities": [{"capacity": 128, "scratch_bytes": 4096}],
                    "decode_recipe": [
                        {"capacity": 128, "recipe": {"up": {"k": 1}, "down": {"k": 1}, "combine": {"slots": 8}}},
                    ],
                    "prefill_forms": {"w8a16": [], "w8a8": []},
                }
            },
            "files": {
                f"{layout}/{packager.LIBRARY}": {
                    "bytes": so.stat().st_size,
                    "sha256": hashlib.sha256(so.read_bytes()).hexdigest(),
                }
            },
        }
        (root / "manifest.json").write_text(json.dumps(manifest))

    nano_coord = tmp_path / "nano_coord"
    write_pkg(nano_coord, role="coordinator", geometry="nemochonk_nano", hidden=768, inter=4096, tp=1, input_kind="bf16")
    assert packager.verify(nano_coord, role="coordinator", input_kind="bf16", min_capacity=128)["geometry"] == "nemochonk_nano"

    flash_spark = tmp_path / "flash_spark"
    write_pkg(flash_spark, role="spark", geometry="nemochonk_flash", hidden=1536, inter=7168, tp=4, input_kind="wire")
    assert packager.verify(flash_spark, role="spark", input_kind="wire", min_capacity=128)["geometry"] == "nemochonk_flash"

    # A development package is valid for BF16, but cannot pass the release
    # inventory check without both direct and row-addressed producers.
    release = runpy.run_path(str(ROOT / "scripts/build/release-scope.py"))
    geometry = release["flash_reply_geometry"](ROOT)
    check = release["check_flash_reply_producers"]
    info = packager.verify(flash_spark)["layouts"]["tp4"]
    with pytest.raises(ValueError, match="missing Flash MXFP4 reply producers"):
        check("tp4", info, geometry)
    prefix = f"fp8moe_nemochonk_flash_w{info['slice']}_m"
    info["reply_producers"] = [prefix + "128_core", prefix + f"{packager.SEGMENT_MAX_ROWS}_segments_core"]
    check("tp4", info, geometry)
    for missing in info["reply_producers"]:
        with pytest.raises(ValueError, match=missing):
            check("tp4", dict(info, reply_producers=[s for s in info["reply_producers"] if s != missing]), geometry)
    with pytest.raises(ValueError, match="wrong Flash MXFP4 Spark geometry"):
        check("tp4", dict(info, hidden=768), geometry)

    # Reject wrong weights, nonpositive limit, invalid input, or wrong segment act_row_bytes.
    for label, kwargs in (
        ("bad_weights", dict(weights="fp8")),
        ("zero_limit", dict(limit=0.0)),
        ("nvfp4_input", dict(input_kind="nvfp4")),
        ("bad_seg_act", dict(segments=[{"capacity": packager.SEGMENT_MAX_ROWS, "form": "auto", "minimum_rows": 1, "act_row_bytes": 16}])),
        ("dup_seg_forms", dict(segments=[
            {"capacity": packager.SEGMENT_MAX_ROWS, "form": "auto", "minimum_rows": 1, "act_row_bytes": (1792 + 1792 // 32 + 15) // 16 * 16},
            {"capacity": packager.SEGMENT_MAX_ROWS, "form": "w8a16", "minimum_rows": 1, "act_row_bytes": (1792 + 1792 // 32 + 15) // 16 * 16},
        ])),
    ):
        bad = tmp_path / label
        params = dict(role="spark", geometry="nemochonk_flash", hidden=1536, inter=7168, tp=4, input_kind="wire")
        params.update(kwargs)
        write_pkg(bad, **params)
        with pytest.raises(ValueError):
            packager.verify(bad)


def test_bridge_allows_null_gate_for_ungated_clamped_relu2_and_rejects_for_gated(tmp_path: Path):
    packager = _load_packager()
    inc = tmp_path / "inc"
    inc.mkdir()
    (inc / "cuda_runtime.h").write_text("""
#pragma once
#include <cstdint>
using cudaError_t = int32_t;
using cudaLibrary_t = void*;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;
static inline cudaError_t cudaGetDevice(int* dev) { *dev = 0; return cudaSuccess; }
static inline cudaError_t cudaLibraryUnload(cudaLibrary_t) { return cudaSuccess; }
""")
    (inc / "prog_m128.h").write_text("""
#pragma once
#include <cstdint>
extern "C" {
void _mlir_cuteafd_prog_m128_cuda_init(void** args);
void _mlir_cuteafd_prog_m128_cuda_load_to_device(void** args);
void _mlir_prog_m128(void** args, int32_t num_args);
}
""")
    (inc / "prog_seg.h").write_text("""
#pragma once
#include <cstdint>
extern "C" {
void _mlir_cuteafd_prog_seg_cuda_init(void** args);
void _mlir_cuteafd_prog_seg_cuda_load_to_device(void** args);
void _mlir_prog_seg(void** args, int32_t num_args);
}
""")
    stub = tmp_path / "stub.cc"
    stub.write_text("""
#include <cstdint>
extern "C" {
void _mlir_cuteafd_prog_m128_cuda_init(void** args) {
  **static_cast<void***>(args[0]) = reinterpret_cast<void*>(0x1);
  *static_cast<int32_t*>(args[1]) = 0;
}
void _mlir_cuteafd_prog_m128_cuda_load_to_device(void** args) { *static_cast<int32_t*>(args[2]) = 0; }
void _mlir_prog_m128(void** args, int32_t num_args) {
  *static_cast<int32_t*>(args[num_args - 1]) = 0;
}
void _mlir_cuteafd_prog_seg_cuda_init(void** args) {
  **static_cast<void***>(args[0]) = reinterpret_cast<void*>(0x2);
  *static_cast<int32_t*>(args[1]) = 0;
}
void _mlir_cuteafd_prog_seg_cuda_load_to_device(void** args) { *static_cast<int32_t*>(args[2]) = 0; }
void _mlir_prog_seg(void** args, int32_t num_args) {
  *static_cast<int32_t*>(args[num_args - 1]) = 0;
}
}
""")

    programs = [
        {
            "stem": "prog_m128", "capacity": 128, "scratch": 4096, "form": "auto",
            "segmented": False, "minimum_rows": 0, "act_row_bytes": 4224, "core_only": False,
            "entry": "_mlir_prog_m128",
            "decode_recipe": {"up": {"k": 1}, "down": {"k": 1}, "combine": {"slots": 8}},
            "arithmetic_routes": [{"end_rows": 128, "route_id": 3}],
            "weight_read_grouping": {"contract": "exact_grouping", "segments": [{"end_rows": 128, "group_rows": 128}]},
        },
        {
            "stem": "prog_seg", "capacity": packager.SEGMENT_MAX_ROWS, "scratch": 8192, "form": "auto",
            "segmented": True, "minimum_rows": 1, "act_row_bytes": 4224, "core_only": False,
            "entry": "_mlir_prog_seg",
            "arithmetic_routes": [{"end_rows": packager.SEGMENT_MAX_ROWS, "route_id": 3}],
            "weight_read_grouping": {"contract": "exact_grouping", "segments": [{"end_rows": packager.SEGMENT_MAX_ROWS, "group_rows": 128}]},
        },
    ]

    for label, g, allow_null_gate in (
        ("clamped_relu2", _geom(kind="mxfp4a8", weights="mxfp4", activation="clamped_relu2", swiglu_limit=16.0), True),
        ("silu_gated", _geom(kind="mxfp4", weights="mxfp4", activations="a16", activation="silu_bf16_product", swiglu_limit=0.0), False),
    ):
        src = tmp_path / f"bridge_{label}.cc"
        so = tmp_path / f"libbridge_{label}.so"
        src.write_text(packager.bridge_source(programs, packager.info_words(g, [128], True)))
        subprocess.run(
            ["c++", "-shared", "-fPIC", "-std=c++17", f"-I{inc}", str(src), str(stub), "-o", str(so)],
            check=True,
        )
        lib = ctypes.CDLL(str(so))
        ctx = ctypes.c_void_p()
        assert lib.cuteafd_fp8moe_create(ctypes.byref(ctx)) == 0
        try:
            ptrs_type = ctypes.c_void_p * packager.POINTERS
            nonnull = ptrs_type(*[ctypes.c_void_p(0x1000 + 0x100 * i) for i in range(packager.POINTERS)])
            assert lib.cuteafd_fp8moe_launch(ctx, 128, nonnull, 1, None) == 0

            ungated = ptrs_type(*[
                ctypes.c_void_p(0) if i in (3, 4) else ctypes.c_void_p(0x1000 + 0x100 * i)
                for i in range(packager.POINTERS)
            ])
            expected = 0 if allow_null_gate else 1
            assert lib.cuteafd_fp8moe_launch(ctx, 128, ungated, 1, None) == expected
            assert lib.cuteafd_fp8moe_launch_segments(ctx, ungated, 1, None) == expected

            # Non-gate pointers (including w3/s3/w2/s2 at indices 5..8) are NEVER nullable for MXFP4.
            for idx in (0, 1, 2, 5, 6, 7, 8, 9, 10):
                bad = ptrs_type(*[
                    ctypes.c_void_p(0) if i == idx else ctypes.c_void_p(0x1000 + 0x100 * i)
                    for i in range(packager.POINTERS)
                ])
                assert lib.cuteafd_fp8moe_launch(ctx, 128, bad, 1, None) == 1
        finally:
            lib.cuteafd_fp8moe_destroy(ctx)


def test_nano_reply_wip_scope(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/aot"))
    import export_b12x_dsv4_aot as union

    package = _load_packager()
    args = package.command_line().parse_args([
        "build", "--role", "spark", "--geometry", "nemochonk_nano", "--layouts", "tp1",
        "--exact-slices", "--wip-nano-reply", "--build-dir", ".", "--output", ".",
        "--cuda-include", ".", "--cuda-libdir", ".", "--runtime", ".",
    ])
    worker = types.SimpleNamespace(major=12, minor=1)
    table = union.parse_args(["--output-dir", str(tmp_path), "--capability", "121",
                              "--geometry", "expert_reply", "--wip-nano-reply"])
    monkeypatch.setenv("CUTEAFD_BUILD_KIND", "development")
    layouts = package.package_layouts(_geom(), args)
    assert package.package_core_variants(args, _geom(), layouts, True) == (False, True)
    assert union.validated_geometries(table, worker) == ["expert_reply"]
    with pytest.raises(ValueError, match="--wip-nano-reply"):
        union.validated_geometries(table, types.SimpleNamespace(major=12, minor=0))
    for change, scope, wire in [({"role": "coordinator"}, layouts, True),
                                ({"geometry": "nemochonk_flash"}, layouts, True),
                                ({}, ["tp2"], True), ({}, layouts, False)]:
        with pytest.raises(ValueError, match="--wip-nano-reply"):
            package.package_core_variants(types.SimpleNamespace(**(vars(args) | change)), _geom(), scope, wire)
    monkeypatch.setenv("CUTEAFD_BUILD_KIND", "release")
    with pytest.raises(ValueError, match="--wip-nano-reply"):
        package.package_core_variants(args, _geom(), layouts, True)
    with pytest.raises(ValueError, match="--wip-nano-reply"):
        union.validated_geometries(table, worker)


def test_nemochonk_nano_coordinator_packages_tp1_and_tp2_bf16(tmp_path: Path):
    """#1738: coordinator fp8-nemochonk_nano uses default tp1+tp2 BF16 layouts (exact 2048-wide TP2, no -w* slices)
    and fp8_moe.cmake no longer pins coordinator nemochonk_nano to tp1-only."""
    packager = _load_packager()

    base = _geom(name="nemochonk_nano", hidden=768, slice_=4096, intermediate=4096, tp=1)
    base.with_tp = lambda tp: _geom(
        name="nemochonk_nano",
        hidden=768,
        slice_=4096 // tp,
        intermediate=4096,
        tp=tp,
    )
    args = packager.command_line().parse_args([
        "build", "--role", "coordinator", "--geometry", "nemochonk_nano", "--exact-slices",
        "--build-dir", ".", "--output", ".", "--cuda-include", ".", "--cuda-libdir", ".", "--runtime", ".",
    ])
    assert packager.package_layouts(base, args) == ["tp1", "tp2"]
    assert packager.input_kind("coordinator", base.weights, args.input) == "bf16"
    assert packager.exact_widths(4096, 2, 128) == [2048, 2048]
    tp, g = packager.layout_geometry(base, "tp2")
    assert (tp, g.slice, g.intermediate, g.hidden) == (2, 2048, 4096, 768)

    # CMake configure check: coordinator nemochonk_nano:mxfp4 must match nemochonk_flash:mxfp4
    # (no --layouts tp1 override), while Spark remains driven by CUTEAFD_GENERIC_SPARK_COUNTS.
    for role, arch, spark_counts in (("coordinator", 120, ""), ("spark", 121, "nemochonk_nano:mxfp4=2")):
        src = tmp_path / role
        (src / "native").mkdir(parents=True)
        (src / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.24)
project(nano_fp8_{role} NONE)
set(CUTEAFD_CUDA_ARCHITECTURES {arch})
set(CUTEAFD_EXPERT_FAMILIES "nemochonk_nano:mxfp4;nemochonk_flash:mxfp4")
set(CUTEAFD_GENERIC_SPARK_COUNTS "{spark_counts}")
set(CUDAToolkit_INCLUDE_DIRS "{ROOT / 'native'}")
set(Python3_EXECUTABLE "{sys.executable}")
add_library(CUDA::cudart SHARED IMPORTED)
set_target_properties(CUDA::cudart PROPERTIES IMPORTED_LOCATION /unused/libcudart.so)
set(CMAKE_CURRENT_SOURCE_DIR "{src / 'native'}")
include("{ROOT / 'native/cmake/shared/fp8_moe.cmake'}")
""")
        build = src / "build"
        subprocess.run(["cmake", "-S", str(src), "-B", str(build), "-G", "Ninja"], check=True, timeout=60)
        commands = (build / "build.ninja").read_text().splitlines()
        nano_cmd = next(c for c in commands if "--geometry nemochonk_nano " in c)
        flash_cmd = next(c for c in commands if "--geometry nemochonk_flash " in c)
        if role == "coordinator":
            assert "--layouts" not in nano_cmd
            assert "--input" not in nano_cmd
            assert "--exact-slices" in nano_cmd
            assert "--layouts" not in flash_cmd
            assert (build / "fp8_moe_nemochonk_nano.stamp").read_text() == (
                build / "fp8_moe_nemochonk_flash.stamp"
            ).read_text()
        else:
            assert "--layouts tp2 " in nano_cmd
            assert "--layouts" not in flash_cmd
