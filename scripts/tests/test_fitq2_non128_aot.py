"""Contract tests for native #1405 FITQ 2.0 non-128x128 AOT export, CMake gating, and WIP scope validation."""
from __future__ import annotations

import ctypes
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "tools" / "aot"))
sys.path.insert(0, str(ROOT / "python" / "tools" / "lib"))
sys.path.insert(0, str(ROOT / "scripts" / "lib"))

import export_b12x_dsv4_aot as dsv4_aot
import export_b12x_vision_aot as vision_aot
import wip_aot_scopes as scopes


def test_fitq2_vision_inventory_matches_cuda_headers():
    """Every Ling-3.3, GLM-5.4, and Hy4-flash vision fq6 stem in vision_{qwen,glm,hy4}.cuh matches the exporter inventory."""
    qwen_cuh = (ROOT / "native" / "shared" / "cuda" / "vision_qwen.cuh").read_text(encoding="utf-8")
    glm_cuh = (ROOT / "native" / "shared" / "cuda" / "vision_glm.cuh").read_text(encoding="utf-8")
    hy4_cuh = (ROOT / "native" / "shared" / "cuda" / "vision_hy4.cuh").read_text(encoding="utf-8")
    tower_cuh = (ROOT / "native" / "shared" / "cuda" / "vision_tower.cuh").read_text(encoding="utf-8")
    aot_h = (ROOT / "native" / "shared" / "include" / "cuteafd_vision_attention_internal.h").read_text(encoding="utf-8")
    aot_cc = (ROOT / "native" / "shared" / "src" / "vision_attention_aot.cc").read_text(encoding="utf-8")

    pixtral = (ROOT / "native/shared/cuda/vision_mistral.cuh").read_text()
    nemo_names = vision_aot.fitq2_vision_names("nemochonk")
    assert len(nemo_names) == 8
    assert set(re.findall(r'"(vision_fitq2_fq6_vision_[^"]+)"', pixtral)) == set(nemo_names)
    assert 'cuteafd_vision_attention_has_entry(128, 0, "fitq2_nemochonk")' in pixtral
    ling33_names = vision_aot.fitq2_vision_names("ling33")
    glm54_names = vision_aot.fitq2_vision_names("glm54")
    hy4f_names = vision_aot.fitq2_vision_names("hy4f")
    assert len(ling33_names) == 6
    assert len(glm54_names) == 7
    assert hy4f_names == [
        "vision_fitq2_fq6_vision_k1152_n1152_r128_a8_bias",
        "vision_fitq2_fq6_vision_k1152_n4304_r128_a8_bias",
        "vision_fitq2_fq6_vision_k4304_n1152_r16_a8_bias",
    ]

    # Exact CLI listing matches Python inventory (used by vision_attention.cmake).
    for family, expected in (("nemochonk", nemo_names), ("ling33", ling33_names), ("glm54", glm54_names), ("hy4f", hy4f_names)):
        out = subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "python" / "tools" / "aot" / "export_b12x_vision_aot.py"),
                "--list-fitq2-vision-programs",
                "--fitq2-vision",
                family,
            ],
            text=True,
        ).strip()
        assert out.split(";") == expected
        builders = vision_aot.fitq2_vision_builders(family)
        assert [f"vision_{k}" for k in builders] == expected

    # Every literal program name in vision_qwen.cuh, vision_glm.cuh, and vision_hy4.cuh is covered verbatim.
    qwen_literals = set(re.findall(r'"(vision_fitq2_fq6_vision_[^"]+)"', qwen_cuh))
    glm_literals = set(re.findall(r'"(vision_fitq2_fq6_vision_[^"]+)"', glm_cuh))
    hy4_literals = set(re.findall(r'"(vision_fitq2_fq6_vision_[^"]+)"', hy4_cuh))
    assert qwen_literals == set(ling33_names)
    assert glm_literals == set(glm54_names)
    assert hy4_literals == set(hy4f_names)
    assert "vision_fitq2_fq6_vision_k4304_n1152_r16_a8_f32_nobias" in qwen_literals
    assert "vision_fitq2_fq6_vision_k4304_n1152_r16_a8_bias" in hy4_literals

    # Hy4-flash fail-closed entry check and 6-pointer fused-bias launcher are wired consistently.
    assert 'cuteafd_vision_attention_has_entry(72, 0, "fitq2_hy4f")' in tower_cuh
    assert "cuteafd_vision_fitq2_fq6_bias_launch" in aot_h
    assert "cuteafd_vision_fitq2_fq6_bias_launch" in aot_cc
    assert "cuteafd_vision_fitq2_fq6_bias_launch" in hy4_cuh


def test_fitq2_non128_dsv4_worklist_stems_and_default_off():
    """dsv4 AOT exporter keeps --fitq2-non128 off by default and emits exact Rust-canonical stems when enabled."""
    args_default = dsv4_aot.parse_args(["--output-dir", "/tmp/out", "--geometry", "ling33,dense_trellis_k6"])
    assert args_default.fitq2_non128 is False

    args_on = dsv4_aot.parse_args(
        ["--output-dir", "/tmp/out", "--geometry", "ling33,dense_trellis_k6", "--fitq2-non128"]
    )
    assert args_on.fitq2_non128 is True

    ling_work = dsv4_aot.fitq2_non128_work(("ling33",), ("ling33", "dense_trellis_k6"))
    ling_stems = [dsv4_aot.program_stem(f, s, o) for f, s, o, *_ in ling_work]
    assert ling_stems == [
        "fitq2_plain8_rot64_decode_k4096_n576_a16",
        "fitq2_plain8_rot64_decode_k4096_n576_a16_live",
        "fitq2_plain8_rot64_prefill_k4096_n576_a8",
        "fitq2_plain8_rot64_prefill_k4096_n576_a16",
    ]

    glm_work = dsv4_aot.fitq2_non128_work(("glm54",), ("glm54", "glm54_tp2", "dense_trellis_k6"))
    glm_stems = [dsv4_aot.program_stem(f, s, o) for f, s, o, *_ in glm_work]
    assert glm_stems == [
        "fitq2_plain8_rot64_decode_k6144_n576_a16",
        "fitq2_plain8_rot64_decode_k6144_n576_a16_live",
        "fitq2_plain8_rot64_prefill_k6144_n576_a8",
        "fitq2_plain8_rot64_prefill_k6144_n576_a16",
    ]

    v41_work = dsv4_aot.fitq2_non128_work(("v41",), ("dense_trellis_k6",))
    v41_stems = [dsv4_aot.program_stem(f, s, o) for f, s, o, *_ in v41_work]
    assert v41_stems == [
        "fitq2_fq6_vision_k1024_n3072_r128_a8_bias",
        "fitq2_fq6_vision_k1024_n1024_r128_a8_bias",
        "fitq2_fq6_vision_k1024_n5632_r128_a8_nobias",
        "fitq2_fq6_vision_k2816_n1024_r128_a8_nobias",
        "fitq2_fq6_vision_k9216_n5120_r128_a8_bias",
        "fitq2_fq6_vision_k5120_n5120_r128_a8_bias",
    ]

    # The explicit V4.1 FITQ geometry and opt-in tail must never emit the same stem twice.
    geometry = "fitq2_fq6_vision"
    explicit = [(geometry, *item) for item in dsv4_aot.v41_fitq_vision_programs()]
    assert [dsv4_aot.program_stem(*item[:3]) for item in explicit] == v41_stems
    tail = dsv4_aot.fitq2_non128_work(("ling33", "v41", "v41_fitq"), ("dense_trellis_k6", geometry))
    assert [dsv4_aot.program_stem(*item[:3]) for item in tail] == ling_stems


def test_cmake_options_default_off_and_wired():
    cmakelists = (ROOT / "native" / "CMakeLists.txt").read_text(encoding="utf-8")
    vision_cmake = (ROOT / "native" / "cmake" / "shared" / "vision_attention.cmake").read_text(encoding="utf-8")
    dsv4_cmake = (ROOT / "native" / "cmake" / "shared" / "dsv4_programs.cmake").read_text(encoding="utf-8")

    assert re.search(r"option\(CUTEAFD_ENABLE_FITQ2_VISION_AOT\s+\"[^\"]+\"\s+OFF\)", cmakelists)
    assert re.search(r"option\(CUTEAFD_ENABLE_FITQ2_NON128_AOT\s+\"[^\"]+\"\s+OFF\)", cmakelists)
    assert "if(CUTEAFD_ENABLE_FITQ2_VISION_AOT AND NOT CUTEAFD_ENABLE_VISION_ATTENTION_AOT)" in cmakelists
    assert "shared/src/vision_attention_stub.cc" in cmakelists
    assert "if(CUTEAFD_ENABLE_FITQ2_VISION_AOT)" in vision_cmake
    assert "foreach(family ling33 glm54 hy4f nemochonk)" in vision_cmake
    assert "fitq2_${family}" in vision_cmake
    assert "if(CUTEAFD_ENABLE_FITQ2_NON128_AOT)" in dsv4_cmake
    assert "--fitq2-non128" in dsv4_cmake


def test_cmake_vision_aot_disabled_build_exports_false_capability_and_rejects_partial_flag(tmp_path: Path):
    """When CUTEAFD_ENABLE_VISION_ATTENTION_AOT=OFF, libcuteafd_native.so still exports
    cuteafd_vision_attention_has_entry returning 0; enabling FITQ2_VISION_AOT alone fails configure."""
    if shutil.which("cmake") is None:
        pytest.skip("cmake not available")
    generator = "Ninja" if shutil.which("ninja") else "Unix Makefiles"

    # 1. Partial flag (FITQ2_VISION_AOT=ON without VISION_ATTENTION_AOT=ON) fails fast at configure.
    bad_build = tmp_path / "bad_cfg"
    bad_res = subprocess.run(
        [
            "cmake",
            "-G",
            generator,
            "-S",
            str(ROOT / "native"),
            "-B",
            str(bad_build),
            "-DCUTEAFD_ENABLE_CUDA=OFF",
            "-DCUTEAFD_ENABLE_XGRAMMAR=OFF",
            "-DCUTEAFD_ENABLE_VISION_ATTENTION_AOT=OFF",
            "-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=ON",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert bad_res.returncode != 0
    combined = bad_res.stdout + bad_res.stderr
    assert "CUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON" in combined, combined

    # 2. AOT-disabled build compiles vision_attention_stub.cc into libcuteafd_native.so and
    #    exports cuteafd_vision_attention_has_entry returning 0 for every entry.
    off_build = tmp_path / "off_build"
    cfg_res = subprocess.run(
        [
            "cmake",
            "-G",
            generator,
            "-S",
            str(ROOT / "native"),
            "-B",
            str(off_build),
            "-DCUTEAFD_ENABLE_CUDA=OFF",
            "-DCUTEAFD_ENABLE_XGRAMMAR=OFF",
            "-DCUTEAFD_ENABLE_VISION_ATTENTION_AOT=OFF",
            "-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=OFF",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert cfg_res.returncode == 0, cfg_res.stdout + cfg_res.stderr

    build_res = subprocess.run(
        [
            "cmake",
            "--build",
            str(off_build),
            "--target",
            "cuteafd_native",
            "cuteafd_native_selftest",
            "--parallel",
        ],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert build_res.returncode == 0, build_res.stdout + build_res.stderr

    lib_path = off_build / "libcuteafd_native.so"
    assert lib_path.is_file(), f"missing {lib_path}"
    lib = ctypes.CDLL(str(lib_path))
    has_entry = lib.cuteafd_vision_attention_has_entry
    has_entry.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_char_p]
    has_entry.restype = ctypes.c_int32
    for dim, windowed, group in (
        (128, 0, b"fitq2_nemochonk"),
        (72, 0, b"fitq2_hy4f"),
        (72, 0, b"tower_hy4f"),
        (72, 0, b"fitq2_ling33"),
        (64, 0, b"fitq2_glm54"),
        (72, 0, None),
    ):
        assert has_entry(dim, windowed, group) == 0, (dim, windowed, group)

    selftest_res = subprocess.run(
        [str(off_build / "cuteafd_native_selftest")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert selftest_res.returncode == 0, selftest_res.stdout + selftest_res.stderr


def test_wip_aot_scopes_accepts_glm54_kva_and_vision_and_rejects_bad_rot_out(tmp_path: Path):
    """GLM-5.4 FITQ 2.0 scope accepts kv_a (rot_out=64), 124 vision GEMMs (rot_out=1), and rot_out=1 head."""
    def write_glm54_pkg(pkg_dir: Path, *, kva_rot_out: int = 64, vision_rot_out: int = 1, kva_kind: str = "plain8"):
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "config.json").write_text(json.dumps({
            "model_type": "glm_loop",
            "quantization_config": {
                "quant_method": "fitq",
                "version": "2.0.1",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            },
            "text_config": {"num_hidden_layers": 2},
        }), encoding="utf-8")
        kva_parts = {"u8": "kva.u8", "s_row": "kva.s", "out_signs": "kva.os"} if kva_kind == "plain8" else {
            "streams": "kva.st", "s_row": "kva.s", "out_signs": "kva.os"
        }
        kva_rec = {
            "kind": kva_kind,
            "shape": [576, 6144],
            "rot_in": 128,
            "rot_out": kva_rot_out,
            "parts": kva_parts,
        }
        if kva_kind == "packed":
            kva_rec["code"] = "fq6"
            kva_rec["tile_order"] = "input_major"
        manifest = {
            "format": "FITQ",
            "version": 2,
            "tile_order": "input_major",
            "meta": {
                "snapshot": "test-glm54",
                "partial": None,
                "names": {
                    "embedding": "model.language_model.embed_tokens.weight",
                    "head": "lm_head.weight",
                    "layers": "model.language_model.layers",
                    "experts": "mlp.experts",
                },
            },
            "tensors": {
                "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight": kva_rec,
                "model.visual.blocks.0.attn.qkv.weight": {
                    "kind": "packed",
                    "code": "fq6",
                    "tile_order": "input_major",
                    "shape": [3072, 1024],
                    "rot_in": 128,
                    "rot_out": vision_rot_out,
                    "parts": {"streams": "v.st", "s_row": "v.s"},
                },
                "model.visual.merger.down_proj.weight": {
                    "kind": "packed",
                    "code": "fq6",
                    "tile_order": "input_major",
                    "shape": [6144, 10240],
                    "rot_in": 128,
                    "rot_out": vision_rot_out,
                    "parts": {"streams": "m.st", "s_row": "m.s"},
                },
                "lm_head.weight": {
                    "kind": "packed",
                    "code": "fq6",
                    "tile_order": "input_major",
                    "shape": [154880, 6144],
                    "rot_in": 128,
                    "rot_out": 1,
                    "parts": {"streams": "h.st", "s_row": "h.s"},
                },
                "model.language_model.layers.1.mlp.experts.0.gate_proj.weight": {
                    "kind": "packed",
                    "code": "fq3",
                    "tile_order": "input_major",
                    "shape": [2048, 6144],
                    "rot_in": 128,
                    "rot_out": 128,
                    "parts": {"streams": "e.st", "s_row": "e.s", "out_signs": "e.os"},
                },
            },
        }
        (pkg_dir / "fitq_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    ok_plain8 = tmp_path / "ok_plain8"
    write_glm54_pkg(ok_plain8, kva_kind="plain8")
    assert scopes.fitq2_native_scope("glm54", {"MODEL_ID": str(ok_plain8)}).endswith("-fitq")

    ok_packed = tmp_path / "ok_packed"
    write_glm54_pkg(ok_packed, kva_kind="packed")
    assert scopes.fitq2_native_scope("glm54", {"MODEL_ID": str(ok_packed)}).endswith("-fitq")

    bad_kva = tmp_path / "bad_kva"
    write_glm54_pkg(bad_kva, kva_rot_out=32)
    with pytest.raises(ValueError, match="rot_out=64"):
        scopes.fitq2_native_scope("glm54", {"MODEL_ID": str(bad_kva)})

    bad_vis = tmp_path / "bad_vis"
    write_glm54_pkg(bad_vis, vision_rot_out=64)
    with pytest.raises(ValueError, match="rot_out=1"):
        scopes.fitq2_native_scope("glm54", {"MODEL_ID": str(bad_vis)})


def test_native_vision_required_fails_closed_when_fitq2_vision_aot_entry_absent():
    """valid_qwen and valid_glm check cuteafd_vision_attention_has_entry before returning OK from cuteafd_vision_required."""
    header = (ROOT / "native" / "shared" / "include" / "cuteafd_vision_attention_internal.h").read_text(encoding="utf-8")
    aot_cc = (ROOT / "native" / "shared" / "src" / "vision_attention_aot.cc").read_text(encoding="utf-8")
    qwen_cuh = (ROOT / "native" / "shared" / "cuda" / "vision_qwen.cuh").read_text(encoding="utf-8")
    glm_cuh = (ROOT / "native" / "shared" / "cuda" / "vision_glm.cuh").read_text(encoding="utf-8")

    assert "int32_t cuteafd_vision_attention_has_entry(" in header
    assert 'extern "C" int32_t cuteafd_vision_attention_has_entry(' in aot_cc
    assert 'cuteafd_vision_attention_has_entry(72, 0, "fitq2_ling33")' in qwen_cuh
    assert 'cuteafd_vision_attention_has_entry(64, 0, "fitq2_glm54")' in glm_cuh


def test_wip_build_wires_fitq2_non128_and_vision_aot_preserving_default_keys(tmp_path: Path):
    """CUTEAFD_WIP_FITQ2_{NON128,VISION}_AOT default OFF with zero key drift and route to exact roles."""
    sys.path.insert(0, str(ROOT / "scripts" / "tests"))
    import test_export_cache_narrowing as narrowing

    wip_sh = (ROOT / "wip.sh").read_text(encoding="utf-8")
    build_sh = (ROOT / "scripts" / "build" / "build-wip-artifacts.sh").read_text(encoding="utf-8")
    assert 'CUTEAFD_WIP_FITQ2_NON128_AOT=${CUTEAFD_WIP_FITQ2_NON128_AOT:-OFF}' in wip_sh
    assert 'CUTEAFD_WIP_FITQ2_VISION_AOT=${CUTEAFD_WIP_FITQ2_VISION_AOT:-OFF}' in wip_sh
    assert "CUTEAFD_WIP_FITQ2_NON128_AOT=OFF" in wip_sh
    assert '-DCUTEAFD_ENABLE_FITQ2_NON128_AOT=' in build_sh
    assert '-DCUTEAFD_ENABLE_FITQ2_VISION_AOT="$fitq2_vision_aot"' in build_sh

    base_env = {"CUTEAFD_WIP_LING33_AOT": "ON", "CUTEAFD_WIP_VISION_ATTENTION_AOT": "ON"}
    coord_default = narrowing._eval_wip_native_key(ROOT, "coordinator", base_env)
    expert_default = narrowing._eval_wip_native_key(ROOT, "expert", base_env)

    # Explicit OFF matches unset byte-for-byte on both roles.
    assert coord_default == narrowing._eval_wip_native_key(
        ROOT, "coordinator", {**base_env, "CUTEAFD_WIP_FITQ2_NON128_AOT": "OFF", "CUTEAFD_WIP_FITQ2_VISION_AOT": "OFF"}
    )
    assert expert_default == narrowing._eval_wip_native_key(
        ROOT, "expert", {**base_env, "CUTEAFD_WIP_FITQ2_NON128_AOT": "OFF", "CUTEAFD_WIP_FITQ2_VISION_AOT": "OFF"}
    )

    # CUTEAFD_WIP_FITQ2_NON128_AOT=ON affects coordinator only (SM120 kv_a + V4.1 vision), never Spark expert.
    assert coord_default != narrowing._eval_wip_native_key(
        ROOT, "coordinator", {**base_env, "CUTEAFD_WIP_FITQ2_NON128_AOT": "ON"}
    )
    assert expert_default == narrowing._eval_wip_native_key(
        ROOT, "expert", {**base_env, "CUTEAFD_WIP_FITQ2_NON128_AOT": "ON"}
    )

    # CUTEAFD_WIP_FITQ2_VISION_AOT=ON affects BOTH coordinator (SM120) and Spark expert (SM121).
    assert coord_default != narrowing._eval_wip_native_key(
        ROOT, "coordinator", {**base_env, "CUTEAFD_WIP_FITQ2_VISION_AOT": "ON"}
    )
    assert expert_default != narrowing._eval_wip_native_key(
        ROOT, "expert", {**base_env, "CUTEAFD_WIP_FITQ2_VISION_AOT": "ON"}
    )

    # build-wip-artifacts.sh fails closed when FITQ2_VISION_AOT=ON without VISION_ATTENTION_AOT=ON.
    bad = subprocess.run(
        ["bash", str(ROOT / "scripts/build/build-wip-artifacts.sh"), str(ROOT), "coordinator", "120", str(tmp_path / "b"), str(tmp_path / "o"), "rust"],
        env={"PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "HOME": str(tmp_path), "CUTEAFD_WIP_FITQ2_VISION_AOT": "ON", "CUTEAFD_WIP_VISION_ATTENTION_AOT": "OFF"},
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2
    assert "CUTEAFD_WIP_FITQ2_VISION_AOT=ON requires CUTEAFD_WIP_VISION_ATTENTION_AOT=ON" in bad.stderr


def test_fq6_rot64_exact_and_live_exports(tmp_path, monkeypatch):
    import _sparkinfer_capabilities as caps
    from placement_groups import catalog, compiler

    monkeypatch.setattr(caps._pinned(), "SOURCE", tmp_path)
    assert not caps.supports_fitq2_fq6_rot64()
    abi = tmp_path / "b12x/integration/cuteafd/fitq2_non128.py"
    abi.parent.mkdir(parents=True)
    abi.write_text("def compile_fitq2_fq6_vision_aot(): pass\n")
    assert not dsv4_aot.fq6_rot64_work(("hy4f",), ("dense_trellis_k6",), 2048)
    abi.write_text("def compile_fitq2_fq6_rot64_aot(**params): pass\n")
    assert caps.supports_fitq2_fq6_rot64()
    geometry = ("dense_trellis_k6", "hy4f2")
    assert not dsv4_aot.fq6_rot64_work(("ling33",), geometry, 4096)
    assert not dsv4_aot.fq6_rot64_work(("hy4f",), ("hy4f",), 4096)
    legacy = dsv4_aot.fq6_rot64_work(("hy4f",), geometry, 2048)
    assert len(legacy) == 4 and not caps.supports_fitq2_fq6_rot64_a8_decode()
    abi.write_text(abi.read_text() + "FQ6_ROT64_A8_DECODE = True\n")
    assert caps.supports_fitq2_fq6_rot64_a8_decode()
    work = dsv4_aot.fq6_rot64_work(("hy4f",), geometry, 2048)
    assert [item[:4] for item in work[:4]] == [item[:4] for item in legacy]
    assert [dsv4_aot.program_stem(*item[:3]) for item in work] == [
        "fitq2_fq6_rot64_decode_k3072_n576_a16",
        "fitq2_fq6_rot64_decode_k3072_n576_a16_live",
        "fitq2_fq6_rot64_prefill_k3072_n576_a16",
        "fitq2_fq6_rot64_prefill_k3072_n576_a8",
        "fitq2_fq6_rot64_decode_k3072_n576_a8",
        "fitq2_fq6_rot64_decode_k3072_n576_a8_live",
    ]
    assert dsv4_aot.fq6_rot64_work(("hy4f",), geometry, 2048, {work[0][:2]})[0][:2] == work[1][:2]
    assert not dsv4_aot.fq6_rot64_work(("hy4f",), geometry, 2048, {item[:2] for item in work})
    for family, suffix, op, params, build in work:
        name = dsv4_aot.program_stem(family, suffix, op)
        job = catalog._job(dict(family=family, name=name, op=op), "all")
        assert job == "all/programs/shared-core/fitq2"
        dependencies = compiler._generic_dependencies(dict(owner=catalog.local_owner(job), name=job))
        assert "b12x.integration.cuteafd.fitq2_non128" in dependencies
        assert op == "fitq2_fq6_rot64"
        assert params == build.keywords
        assert params["max_rows"] == (448 if "decode" in suffix else 2048)
        assert params.get("live_rows", False) == suffix.endswith("_live")
        assert (params["input_features"], params["output_features"]) == (3072, 576)
