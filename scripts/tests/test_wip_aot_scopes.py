"""CLI and FITQ 2.0 unit tests for scripts/lib/wip_aot_scopes.py."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/lib/wip_aot_scopes.py"
# FITQ 2.0 slot class tags (python/tools/lib/_fitq_aot.py FITQ_SLOT_TAGS).
SLOT_M = "fq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5"
SLOT_X = SLOT_M + "4q3k4p5q3k5q3k5p5q4k6"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_cli(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )


def test_cli_accepts_nemochonk_and_fails_closed_on_missing_manifest(tmp_path: Path) -> None:
    missing = tmp_path / "missing-PROGRAMS.json"
    result = _run_cli("--family", "nemochonk", "--check-programs", str(missing))
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal coordinator slot for nemochonk:" in result.stderr
    assert "CUTEAFD_WIP_NEMOCHONK_AOT=ON" in result.stderr


def test_cli_accepts_nemochonk_spark_role_and_fails_closed_on_empty_manifest(tmp_path: Path) -> None:
    empty_manifest = tmp_path / "PROGRAMS.json"
    empty_manifest.write_text(json.dumps({"programs": []}))
    result = _run_cli(
        "--family",
        "nemochonk",
        "--role",
        "spark",
        "--check-programs",
        str(empty_manifest),
    )
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal Spark expert slot for nemochonk:" in result.stderr


def test_cli_accepts_nemochonk_with_nonempty_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "PROGRAMS.json"
    manifest.write_text(json.dumps({"programs": [{"name": "nemochonk_stub"}]}))
    result = _run_cli("--family", "nemochonk", "--check-programs", str(manifest))
    assert result.returncode == 0, result.stderr


def test_nemochonk_flash_wip_requires_expert_package_in_both_roles():
    for role in ("coordinator", "expert"):
        result = subprocess.run([
            "bash", "-euc", """
            source scripts/build/wip-native-store.sh
            role=$1
            host_isas=(baseline)
            v41_coordinator_aot=OFF
            expert_families=nemochonk_flash:mxfp4
            wip_native_required_items
            """, "wip-required", role,
        ], cwd=ROOT, capture_output=True, text=True, check=True)
        assert "file fp8/fp8-nemochonk_flash/manifest.json" in result.stdout.splitlines()


def test_nemochonk_flash_wip_exports_both_coordinator_topologies(tmp_path: Path):
    shared = ROOT / "native/cmake/shared"
    (tmp_path / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(nemochonk_wip NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON)
set(CUTEAFD_EXPERT_FAMILIES nemochonk_flash:mxfp4)
set(CUTEAFD_LIVE_ROW_FAMILIES nemochonk)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{shared / 'expert_families.cmake'}")
include("{shared / 'dsv4_programs.cmake'}")
""")
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build)], check=True, timeout=60)
    argv = (build / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
    assert argv[argv.index("--geometry") + 1].split(",") == [
        "nemochonk_flash", "nemochonk_flash2", "dense_trellis_k6", "expert_reply",
    ]
    assert argv[argv.index("--live-rows") + 1] == "nemochonk"


def test_nemochonk_fitq2_wip_exports_coordinator_geometries_and_live_rows(tmp_path: Path):
    """FITQ 2.0 NemoChonk WIP builds pass :exl3-*-fitq (without :mxfp4) and must still export
    coordinator geometries, live-row twins, dense_trellis_k6, and FP32 scales (#993)."""
    shared = ROOT / "native/cmake/shared"
    cases = [
        (
            "flash_fitq",
            f"nemochonk_flash:exl3-k{SLOT_M}-fitq",
            ["nemochonk_flash", "nemochonk_flash2", "dense_trellis_k6", "expert_reply"],
        ),
        (
            "nano_fitq",
            f"nemochonk_nano:exl3-k{SLOT_M}-fitq",
            ["nemochonk_nano", "nemochonk_nano2", "dense_trellis_k6", "expert_reply"],
        ),
        (
            "nano_mxfp4",
            "nemochonk_nano:mxfp4",
            ["nemochonk_nano", "nemochonk_nano2", "dense_trellis_k6", "expert_reply"],
        ),
        (
            "nano_union",
            f"nemochonk_nano:mxfp4;nemochonk_nano:exl3-k{SLOT_M}-fitq",
            ["nemochonk_nano", "nemochonk_nano2", "dense_trellis_k6", "expert_reply"],
        ),
        (
            "flash_union",
            f"nemochonk_flash:mxfp4;nemochonk_flash:exl3-k{SLOT_M}-fitq",
            ["nemochonk_flash", "nemochonk_flash2", "dense_trellis_k6", "expert_reply"],
        ),
    ]
    for name, expert_families, expected_geom in cases:
        src = tmp_path / name
        src.mkdir()
        (src / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(nemochonk_fitq_wip NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON)
set(CUTEAFD_ENABLE_EXL3_PACKAGES ON)
set(CUTEAFD_EXPERT_FAMILIES "{expert_families}")
set(CUTEAFD_LIVE_ROW_FAMILIES nemochonk)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{shared / 'expert_families.cmake'}")
include("{shared / 'dsv4_programs.cmake'}")
""")
        build = src / "build"
        subprocess.run(["cmake", "-S", str(src), "-B", str(build)], check=True, timeout=60)
        argv = (build / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
        assert argv[argv.index("--geometry") + 1].split(",") == expected_geom, name
        assert argv[argv.index("--live-rows") + 1] == "nemochonk", name
        assert "--fitq-srow-bytes" not in argv, name
        assert argv[argv.index("--dense-trellis-families") + 1] == "nemochonk", name


def test_nemochonk_flash_configs_resolve_without_local_checkpoint(tmp_path: Path, monkeypatch):
    # Placement export reads example configs directly, without the gate matrix's family tag.
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "namespace"))
    for size in ("min", "max"):
        config = ROOT / f"examples/configs/nemochonk-flash-mxfp4-{size}.config"
        result = _run_cli("--config", str(config))
        assert result.returncode == 0, result.stderr
        scopes = dict(line.split("=", 1) for line in result.stdout.splitlines())
        assert scopes["CUTEAFD_WIP_PROGRAM_FAMILY"] == "nemochonk"
        assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == "nemochonk_flash:mxfp4"
        assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == "nemochonk_flash:mxfp4"
        assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == "nemochonk_flash=2"


_FITQ2_QUANT = {
    "quant_method": "fitq",
    "version": "2.0-dev",
    "tile_order": "input_major",
    "manifest": "fitq_manifest.json",
}


def _fitq2_packed_record(
    name: str,
    code: str,
    shape: list[int],
    layer: int,
    role: str,
    sign_in: str,
    shard: int = 0,
) -> dict:
    return {
        "kind": "packed",
        "code": code,
        "effort": "default",
        "layer": layer,
        "role": role,
        "rot_in": 128,
        "rot_out": 128,
        "shape": shape,
        "shard": shard,
        "sign_in": sign_in,
        "tile_order": "input_major",
        "unit": 0.125,
        "parts": {
            "streams": f"{name}.streams",
            "s_row": f"{name}.s_row",
            "out_signs": f"{name}.out_signs",
        },
    }


def _fitq2_plain8_record(
    name: str,
    shape: list[int],
    layer: int,
    role: str,
    sign_in: str,
    shard: int = 0,
) -> dict:
    return {
        "kind": "plain8",
        "layer": layer,
        "role": role,
        "rot_in": 128,
        "rot_out": 128,
        "shape": shape,
        "shard": shard,
        "sign_in": sign_in,
        "parts": {
            "u8": f"{name}.q",
            "s_row": f"{name}.s_row",
            "out_signs": f"{name}.out_signs",
        },
    }


def _fitq2_signs_record(name: str, n: int, layer: int, shard: int = 0) -> dict:
    return {
        "kind": "signs",
        "block": 128,
        "n": n,
        "layer": layer,
        "role": "signs",
        "shape": [n],
        "shard": shard,
        "parts": {"bits": f"{name}.signs"},
    }


def _write_fitq2_snapshot(
    root: Path,
    *,
    family: str,
    routed_codes: tuple[str, ...],
    core_code: str = "fq6",
    mtp_code: str | None = "fq6",
    variant: str = "flash",
    nested_quant: dict | None = None,
    extra_config: dict | None = None,
    meta_overrides: dict | None = None,
) -> Path:
    """Create a realistic native FITQ 2.0 snapshot (`config.json` + `fitq_manifest.json`)."""
    root.mkdir(parents=True, exist_ok=True)
    if family == "qwen4_moe":
        config = {
            "architectures": ["Qwen4MoeForConditionalGeneration"],
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 2048,
                "moe_intermediate_size": 512,
                "num_hidden_layers": 2,
                "layer_types": ["linear_attention", "full_attention"],
            },
            "quantization_config": dict(_FITQ2_QUANT),
        }
        names = {
            "embedding": "model.language_model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.language_model.layers.",
        }
        tensors = {
            "L0.in.core.k2048": _fitq2_signs_record("L0.in.core.k2048", 2048, 0),
            "L0.in.experts.k2048": _fitq2_signs_record("L0.in.experts.k2048", 2048, 0, shard=1),
            "L0.in.experts.k512": _fitq2_signs_record("L0.in.experts.k512", 512, 0, shard=1),
            "model.language_model.layers.0.self_attn.q_proj.weight": (
                _fitq2_plain8_record(
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    [2048, 2048], 0, "core", "L0.in.core.k2048",
                )
                if core_code == "plain8"
                else _fitq2_packed_record(
                    "model.language_model.layers.0.self_attn.q_proj.weight",
                    core_code, [2048, 2048], 0, "core", "L0.in.core.k2048",
                )
            ),
        }
        for e, code in enumerate(routed_codes):
            for proj, shape, sign in (
                ("gate_proj", [512, 2048], "L0.in.experts.k2048"),
                ("up_proj", [512, 2048], "L0.in.experts.k2048"),
                ("down_proj", [2048, 512], "L0.in.experts.k512"),
            ):
                tname = f"model.language_model.layers.0.mlp.experts.{e}.{proj}.weight"
                tensors[tname] = _fitq2_packed_record(tname, code, shape, 0, "expert", sign, shard=1)
        if mtp_code is not None:
            tname = "mtp.layers.0.mlp.experts.0.down_proj.weight"
            tensors[tname] = _fitq2_packed_record(tname, mtp_code, [2048, 512], 2, "expert", "L0.in.experts.k512", shard=2)
    elif family == "deepseek_v41":
        config = {"model_type": "deepseek_v41", "num_hidden_layers": 40,
                  "quantization_config": dict(_FITQ2_QUANT)}
        names = {"embedding": "embed.weight", "experts": "ffn.experts",
                 "head": "head.weight", "layers": "layers."}
        tensors = {}
        for k in (5120, 2304, 1024):
            sign = f"L0.in.k{k}"
            tensors[sign] = _fitq2_signs_record(sign, k, 0)
        for e, code in enumerate(routed_codes):
            for proj, shape in (("gate_up", [4608, 5120]), ("down", [5120, 2304])):
                name = f"layers.0.ffn.experts.{e}.{proj}.weight"
                tensors[name] = _fitq2_packed_record(name, code, shape, 0, "expert", f"L0.in.k{shape[1]}", shard=1)
        vision = "vision.blocks.0.attn.wo.weight"
        tensors[vision] = _fitq2_packed_record(vision, "fq6", [1024, 1024], 0, "vision", "L0.in.k1024")
        tensors["head.weight"] = _fitq2_plain8_record("head.weight", [129280, 5120], 0, "head", "L0.in.k5120")
        for name in (vision, "head.weight"):
            tensors[name]["rot_out"] = 1
            del tensors[name]["parts"]["out_signs"]
        tensors["mtp.0.ffn.experts.0.w1.weight"] = {"kind": "exact", "role": "mtp"}
    elif family == "nemochonk":
        dim, latent, inter = (5632, 1536, 7168) if variant == "flash" else (3072, 768, 4096)
        config = {
            "dim": dim,
            "n_layers": 6,
            "hybrid_layer_pattern": "M-M*ME",
            "gdp": {"n_heads": 24, "head_dim": 128},
            "residual": {"wide_residual": {"n_streams": 3}},
            "moe": {
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "expert_latent_dim": latent,
                "expert_hidden_dim": inter,
            },
            "quantization_config": dict(_FITQ2_QUANT),
        }
        names = {
            "embedding": "tok_embeddings.weight",
            "experts": "experts",
            "head": "output.weight",
            "layers": "layers.",
        }
        tensors = {
            "L0.in.core.k" + str(dim): _fitq2_signs_record(f"L0.in.core.k{dim}", dim, 0),
            f"L5.in.experts.k{latent}": _fitq2_signs_record(f"L5.in.experts.k{latent}", latent, 5, shard=1),
            f"L5.in.experts.k{inter}": _fitq2_signs_record(f"L5.in.experts.k{inter}", inter, 5, shard=1),
            "layers.0.attention.wq.weight": _fitq2_packed_record(
                "layers.0.attention.wq.weight", core_code, [dim, dim], 0, "core", f"L0.in.core.k{dim}",
            ),
        }
        for e, code in enumerate(routed_codes):
            for proj, shape, sign in (
                ("w1", [inter, latent], f"L5.in.experts.k{latent}"),
                ("w2", [latent, inter], f"L5.in.experts.k{inter}"),
            ):
                tname = f"layers.5.experts.{e}.{proj}.weight"
                tensors[tname] = _fitq2_packed_record(tname, code, shape, 5, "expert", sign, shard=1)
        if mtp_code is not None:
            tname = "mtp_layers.0.experts.0.w1.weight"
            tensors[tname] = _fitq2_packed_record(
                tname, mtp_code, [inter, latent], 6, "expert", f"L5.in.experts.k{latent}", shard=2,
            )
    elif family == "glm5_flash":
        config = {
            "model_type": "glm5_next",
            "text_config": {
                "model_type": "glm5_next_text",
                "hidden_size": 4096,
                "moe_intermediate_size": 2048,
                "num_hidden_layers": 2,
                "first_k_dense_replace": 1,
                "layer_types": ["linear_attention", "deepseek_sparse_attention"],
            },
            "quantization_config": dict(_FITQ2_QUANT),
        }
        names = {
            "embedding": "model.language_model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.language_model.layers.",
        }
        tensors = {
            "L0.in.core.k4096": _fitq2_signs_record("L0.in.core.k4096", 4096, 0),
            "L1.in.experts.k4096": _fitq2_signs_record("L1.in.experts.k4096", 4096, 1, shard=1),
            "L1.in.experts.k2048": _fitq2_signs_record("L1.in.experts.k2048", 2048, 1, shard=1),
            "model.language_model.layers.0.self_attn.q_proj.weight": _fitq2_packed_record(
                "model.language_model.layers.0.self_attn.q_proj.weight",
                core_code, [4096, 4096], 0, "core", "L0.in.core.k4096",
            ),
        }
        for e, code in enumerate(routed_codes):
            for proj, shape, sign in (
                ("gate_proj", [2048, 4096], "L1.in.experts.k4096"),
                ("up_proj", [2048, 4096], "L1.in.experts.k4096"),
                ("down_proj", [4096, 2048], "L1.in.experts.k2048"),
            ):
                tname = f"model.language_model.layers.1.mlp.experts.{e}.{proj}.weight"
                tensors[tname] = _fitq2_packed_record(tname, code, shape, 1, "expert", sign, shard=1)
        if mtp_code is not None:
            config["text_config"]["num_nextn_predict_layers"] = 1
            name = "model.language_model.layers.2.mlp.experts.0.down_proj.weight"
            tensors[name] = _fitq2_packed_record(name, mtp_code, [4096, 2048], 2, "expert", "L1.in.experts.k2048", shard=2)
    elif family == "hy4_flash":
        config = {
            "model_type": "hy_v4_flash",
            "text_config": {
                "hidden_size": 3072,
                "moe_intermediate_size": 1536,
                "num_hidden_layers": 2,
                "mlp_layer_types": ["dense", "sparse"],
            },
            "quantization_config": dict(_FITQ2_QUANT),
        }
        names = {
            "embedding": "model.embed_tokens.weight",
            "experts": "mlp.experts",
            "head": "lm_head.weight",
            "layers": "model.layers.",
        }
        tensors = {
            "L0.in.core.k3072": _fitq2_signs_record("L0.in.core.k3072", 3072, 0),
            "L1.in.experts.k1536": _fitq2_signs_record("L1.in.experts.k1536", 1536, 1, shard=1),
        }
        linear = _fitq2_plain8_record if core_code == "plain8" else (
            lambda name, *rest: _fitq2_packed_record(name, core_code, *rest))
        for name, shape, layer in (
            ("model.layers.0.self_attn.linear_gate.weight", [8192, 3072], 0),
            ("model.layers.0.mlp.gate_up_proj.weight", [27648, 3072], 0),
            ("lm_head.weight", [120832, 3072], -1),
        ):
            tensors[name] = linear(name, shape, layer, "core", "L0.in.core.k3072")
        # The head has no output rotation, so it has no output signs either.
        tensors["lm_head.weight"]["rot_out"] = 1
        del tensors["lm_head.weight"]["parts"]["out_signs"]
        # Vision is stored but not run from this checkpoint: its MLP is not a multiple of 128.
        name = "vit.layers.0.mlp.dense_h_to_4h.weight"
        tensors[name] = _fitq2_packed_record(name, "fq6", [4304, 1152], 0, "core", "vit.signs")
        for e, code in enumerate(routed_codes):
            for proj, shape in (("gate_up_proj", [3072, 1536]), ("down_proj", [1536, 1536])):
                tname = f"model.layers.1.mlp.experts.{e}.{proj}.weight"
                tensors[tname] = _fitq2_packed_record(tname, code, shape, 1, "expert", "L1.in.experts.k1536", shard=1)
        if mtp_code is not None:
            tname = "model.dfly_layers.0.mlp.down_proj.weight"
            tensors[tname] = _fitq2_packed_record(tname, mtp_code, [3072, 13824], 0, "core", "dfly.signs", shard=2)
    else:
        raise ValueError(f"unexpected test family {family}")

    if nested_quant is not None:
        config.setdefault("text_config", {})["quantization_config"] = nested_quant
    if extra_config:
        config.update(extra_config)
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    meta = {
        "a8_block_size": 128,
        "names": names,
        "partial": None,
        "snapshot": "2.0-dev",
        "weights_sha256": "0" * 64,
    }
    if meta_overrides:
        meta.update(meta_overrides)
    manifest = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": meta,
        "tensors": tensors,
    }
    (root / "fitq_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return root


def _install_hf_cached_snapshot(hf_home: Path, repo_id: str, rev: str) -> Path:
    model_root = hf_home / "hub" / ("models--" + repo_id.replace("/", "--"))
    (model_root / "refs").mkdir(parents=True, exist_ok=True)
    (model_root / "refs/main").write_text(rev + "\n", encoding="utf-8")
    snap = model_root / "snapshots" / rev
    snap.mkdir(parents=True, exist_ok=True)
    return snap


def test_fitq2_qwen4_moe_3bpw_4bpw_k3p5_local_and_hf_repo_ids(tmp_path: Path, monkeypatch) -> None:
    wip = _load_module("wip_aot_scopes_fitq2_qwen4", SCRIPT)
    hf_home = tmp_path / "hf"
    monkeypatch.setenv("HF_HOME", str(hf_home))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "empty-ns"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    cases = (
        ("wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw", ("fq2p5", "fq3p5"), SLOT_M, "fq6"),
        ("wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-4bpw", ("fq3p5", "fq4p5"), SLOT_X, "fq6"),
        ("wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3.5", ("fq3p5",), SLOT_M, "plain8"),
    )
    rev = "a" * 40
    for idx, (repo_id, codes, tag, core_code) in enumerate(cases):
        # 1. Cached HF repo ID resolved via refs/main (no FAMILY set, no network).
        snap = _install_hf_cached_snapshot(hf_home, repo_id, rev)
        _write_fitq2_snapshot(snap, family="qwen4_moe", routed_codes=codes, core_code=core_code, mtp_code="fq6")

        expected_pkg = f"qwen4moe:exl3-k{tag}-fitq"
        fam0, local_scopes = wip.config_scopes({"MODEL_ID": repo_id, "RTX_GPUS": "1", "SPARK_COUNT": "0"})
        assert fam0 == "qwen4_moe"
        assert local_scopes["CUTEAFD_WIP_QWEN4_MOE_AOT"] == "ON"
        assert local_scopes["CUTEAFD_WIP_VISION_ATTENTION_AOT"] == "ON"
        assert local_scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_pkg
        assert local_scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == ""
        assert local_scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == ""

        for sparks in range(1, 9):
            fam, scopes = wip.config_scopes({"MODEL_ID": repo_id, "RTX_GPUS": "1", "SPARK_COUNT": str(sparks)})
            assert fam == "qwen4_moe"
            assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_pkg
            assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == expected_pkg
            assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == f"qwen4moe:fitq={sparks}"
            assert wip.exl3_spark_layouts(expected_pkg, sparks) == [f"tp{sparks}-rank{r}/m1" for r in range(sparks)]

        for bad_sparks in (-1, 9):
            with pytest.raises(ValueError, match="invalid Spark TP"):
                wip.config_scopes({"MODEL_ID": repo_id, "RTX_GPUS": "1", "SPARK_COUNT": str(bad_sparks)})

        # 2. Local checkpoint directory with an opaque path name (no qwen4/fitq2 tokens in dir name).
        local_dir = _write_fitq2_snapshot(
            tmp_path / f"opaque-local-{idx}",
            family="qwen4_moe",
            routed_codes=codes,
            core_code=core_code,
            mtp_code="fq4",
        )
        cfg_file = tmp_path / f"run-{idx}.config"
        cfg_file.write_text(f"MODEL_ID={local_dir}\nRTX_GPUS=1\nSPARK_COUNT=2\nVISION=off\n", encoding="utf-8")
        env = {**os.environ, "HF_HOME": str(hf_home), "CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "empty-ns"), "HF_HUB_OFFLINE": "1"}
        res = _run_cli("--config", str(cfg_file), env=env)
        assert res.returncode == 0, res.stderr
        parsed = dict(line.split("=", 1) for line in res.stdout.splitlines())
        assert parsed["CUTEAFD_WIP_PROGRAM_FAMILY"] == "qwen4_moe"
        assert parsed["CUTEAFD_WIP_QWEN4_MOE_AOT"] == "ON"
        assert parsed["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_pkg
        assert parsed["CUTEAFD_WIP_EXPERT_FAMILIES"] == expected_pkg
        assert parsed["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == "qwen4moe:fitq=2"
        assert "CUTEAFD_WIP_VISION_ATTENTION_AOT" not in parsed


def test_fitq2_qwen4_moe_dense_codes_are_checked_per_checkpoint(tmp_path, monkeypatch):
    wip = _load_module("wip_aot_scopes_qwen4_dense", SCRIPT)
    key = "CUTEAFD_WIP_FITQ_DENSE_CODES"
    for code in ("fq0p5", "fq1p75", "fq2p5", "fq3", "fq4", "fq4p5", "fq5", "fq5p5"):
        snap = _write_fitq2_snapshot(tmp_path / code, family="qwen4_moe", routed_codes=("fq3p5",), core_code=code)
        card = {"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"}
        monkeypatch.setenv(key, code)
        assert wip.config_scopes(card)[0] == "qwen4_moe"
        monkeypatch.delenv(key)
        with pytest.raises(ValueError, match=f"has code '{code}', which needs {key}"):
            wip.config_scopes(card)


def test_qwen4_release_dense_codes_for_mounted_target(tmp_path, monkeypatch):
    release = _load_module("qwen4_dense_release", ROOT / "scripts/build/release-scope.py")
    snap = _write_fitq2_snapshot(tmp_path / "snap", family="qwen4_moe", routed_codes=("fq3p5",), core_code="fq4p5")
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"entries": [{"name": "qwen", "family": "qwen4_moe",
                       "set": {"MODEL_ID": str(snap), "RTX_GPUS": 1, "SPARK_COUNT": 0}}]}))
    wip = "CUTEAFD_WIP_FITQ_DENSE_CODES"
    key = "CUTEAFD_RELEASE_FITQ_DENSE_CODES"
    monkeypatch.setenv(wip, "fq5")
    assert release.derive(ROOT, matrix, "qwen", {})[0][key] == ";".join(release.FITQ_DENSE_CODES)
    assert release.derive(ROOT, matrix, "qwen", {key: "fq4"})[0][key] == ";".join(release.FITQ_DENSE_CODES)
    mixed = release.derive(ROOT, matrix, "qwen", {key: "fq4", "CUTEAFD_RELEASE_GLMF_AOT": "ON"})[0]
    assert mixed[key] == ";".join(release.FITQ_DENSE_CODES)
    assert os.environ[wip] == "fq5"


def test_fitq2_codes_pick_the_smallest_slot_class_that_holds_them(tmp_path: Path) -> None:
    wip = _load_module("wip_aot_scopes_fitq2_classes", SCRIPT)
    fitq_aot = _load_module("fitq_aot_registry_check", ROOT / "python/tools/lib/_fitq_aot.py")

    assert set(wip._FITQ2_ROUTED_MARKERS.values()) == {marker for menu in fitq_aot.FITQ_SLOT_CLASSES.values() for marker in menu}
    assert [fitq_aot.FITQ_SLOT_TAGS[fitq_aot.FITQ_SLOT_CLASSES[name]] for name in "MX"] == [SLOT_M, SLOT_X]

    for idx, (codes, tag) in enumerate((
        (("fq2", "fq2p5"), SLOT_M), (("fq2p5", "fq2"), SLOT_M), (("fq2", "fq3"), SLOT_M), (("fq3", "fq2"), SLOT_M),
        (("fq2p5", "fq3p5"), SLOT_M), (("fq3", "fq3p5"), SLOT_M), (("fq3p5", "fq4"), SLOT_X), (("fq3p5", "fq4p5"), SLOT_X),
        (("fq4", "fq6"), SLOT_X), (("fq6", "fq4"), SLOT_X),
        (("fq2",), SLOT_M), (("fq2p5",), SLOT_M), (("fq3",), SLOT_M), (("fq3p5",), SLOT_M), (("fq4",), SLOT_X),
        (("fq4p5",), SLOT_X), (("fq5",), SLOT_X), (("fq5p5",), SLOT_X), (("fq6",), SLOT_X),
    )):
        snap = _write_fitq2_snapshot(tmp_path / f"codes-{idx}", family="qwen4_moe", routed_codes=codes, mtp_code=None)
        fam, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})
        assert fam == "qwen4_moe"
        assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == f"qwen4moe:exl3-k{tag}-fitq"


def test_fitq2_v41_uses_backbone_slot_class_and_exact_rank_layouts(tmp_path: Path) -> None:
    wip = _load_module("wip_aot_scopes_fitq2_v41", SCRIPT)
    release = _load_module("release_scope_fitq2_v41", ROOT / "scripts/build/release-scope.py")
    packages = release.spark_packages_module()
    assert release.fitq_worlds(packages, "v41") == list(range(1, 9))
    assert packages.package_worlds("v41", "exl3") == list(range(2, 9))
    for version, codes, tag in (("2.0-dev", ("fq0p75", "fq2", "fq3p5"), SLOT_M),
                                ("2.0", ("fq1p5", "fq3", "fq4"), SLOT_X)):
        snap = _write_fitq2_snapshot(tmp_path / version, family="deepseek_v41", routed_codes=codes,
                                     extra_config={"quantization_config": dict(_FITQ2_QUANT, version=version)})
        family, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "2", "SPARK_COUNT": "4"})
        assert family == "deepseek_v41"
        package = f"v41:exl3-k{tag}-fitq"
        assert scopes["CUTEAFD_WIP_V41_AOT"] == "ON"
        assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == package
        assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == package
        assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == "v41:fitq=4"
        _, single = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "1"})
        assert single["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == "v41:fitq=1"
        assert wip.exl3_spark_layouts(package, 1) == ["tp1-rank0/m1"]
        assert wip.exl3_spark_layouts(package, 4) == [f"tp4-rank{rank}/m1" for rank in range(4)]
    assert wip.exl3_spark_layouts("v41:exl3-k2p53-mul1", 4)[0] == "tp4-compact-rank0/m1"


def test_fitq2_hy4_flash_picks_packages_from_manifest_codes(tmp_path: Path, monkeypatch) -> None:
    wip = _load_module("wip_aot_scopes_fitq2_hy4f", SCRIPT)
    fitq_aot = _load_module("fitq_aot_registry_hy4f", ROOT / "python/tools/lib/_fitq_aot.py")
    classes = {name: fitq_aot.FITQ_SLOT_TAGS[menu] for name, menu in fitq_aot.FITQ_SLOT_CLASSES.items()}

    for idx, (codes, tag) in enumerate((
        # The smallest class, also where a pair program would decode the codes (#1280).
        (("fq3", "fq3p5"), classes["M"]),
        (("fq4",), classes["X"]),
        (("fq6",), classes["X"]),
        (("fq0p5", "fq1", "fq1p5"), classes["M"]),
        (("fq1p5", "fq2p5", "fq3"), classes["M"]),
        (("fq1p25", "fq3", "fq4p5", "fq6"), classes["X"]),
        (("fq2", "fq5"), classes["X"]),
        (("fq5p5",), classes["X"]),
        (("fq0p5", "fq5", "fq5p5", "fq6"), classes["X"]),
    )):
        # The directory name says nothing, so only the manifest can choose.
        snap = _write_fitq2_snapshot(tmp_path / f"opaque-{idx}", family="hy4_flash", routed_codes=codes,
                                     core_code=("fq6", "plain8")[idx % 2])
        package = f"hy4f:exl3-k{tag}-fitq"
        for gpus in ("1", "2"):
            for sparks in range(0, 9):
                family, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": gpus, "SPARK_COUNT": str(sparks)})
                assert family == "hy4_flash"
                assert scopes["CUTEAFD_WIP_HY4F_AOT"] == "ON"
                assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == package, codes
                assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == (package if sparks else "")
                assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == (f"hy4f:fitq={sparks}" if sparks else "")
        for sparks in range(1, 9):
            assert wip.exl3_spark_layouts(package, sparks) == [f"tp{sparks}-rank{r}/m1" for r in range(sparks)]
        for sparks in (-1, 9):
            with pytest.raises(ValueError, match="invalid Spark TP"):
                wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": str(sparks)})

    # A core code whose dense programs the build was not asked for is refused by name.
    key = "CUTEAFD_WIP_FITQ_DENSE_CODES"
    for family, title in (("hy4_flash", "Hy4-flash"), ("glm5_flash", "GLM 5.3 Flash"),
                          ("nemochonk", "NemoChonk")):
        for code in ("fq0p5", "fq1p5", "fq1p75", "fq4", "fq4p5", "fq5", "fq5p5"):
            snap = _write_fitq2_snapshot(tmp_path / f"core-{family}-{code}", family=family, routed_codes=("fq2",), core_code=code)
            card = {"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"}
            for asked in (None, "fq6" if code == "fq4" else "fq4"):
                monkeypatch.delenv(key, raising=False) if asked is None else monkeypatch.setenv(key, asked)
                with pytest.raises(ValueError, match=f"{title} core linear .* has code '{code}', which needs {key}"):
                    wip.config_scopes(card)
            monkeypatch.setenv(key, f"fq4;{code}")
            assert wip.config_scopes(card)[0] == family
    monkeypatch.delenv(key)
    # The output rotation exception is specific to supported heads.
    for label, family, name in (
        ("core", "hy4_flash", "model.layers.0.self_attn.linear_gate.weight"),
        ("expert", "hy4_flash", "model.layers.1.mlp.experts.0.down_proj.weight"),
        ("glmf-core", "glm5_flash", "model.language_model.layers.0.self_attn.q_proj.weight"),
        ("other-family", "qwen4_moe", "lm_head.weight"),
    ):
        snap = _write_fitq2_snapshot(tmp_path / f"unrotated-{label}", family=family, routed_codes=("fq2",))
        path = snap / "fitq_manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        record = manifest["tensors"].setdefault(name, _fitq2_packed_record(name, "fq6", [2048, 2048], 0, "core", "s"))
        record["rot_out"] = 1
        del record["parts"]["out_signs"]
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with pytest.raises(ValueError, match="requires rot_in=rot_out=128"):
            wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})


def _glm54_snapshot(root: Path, routed_codes: tuple[str, ...], **changes) -> Path:
    """GLM-5.4 package: the layout of the GLM 5.3 Flash one, 6144 wide, with ``kv_a`` left in BF16."""
    snap = _write_fitq2_snapshot(root, family="glm5_flash", routed_codes=routed_codes, **changes)
    config = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    config["model_type"] = "glm_loop"
    config["text_config"].update(model_type="glm_loop_text", hidden_size=6144, num_nextn_predict_layers=1)
    (snap / "config.json").write_text(json.dumps(config), encoding="utf-8")
    path = snap / "fitq_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for record in manifest["tensors"].values():
        record["shape"] = [6144 if d == 4096 else d for d in record["shape"]]
    name = "model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight"
    manifest["tensors"][name] = {"kind": "exact", "layer": 0, "role": "core", "shape": [576, 6144], "shard": 0,
                                 "parts": {"data": name}}
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return snap


def test_fitq2_glm54_builds_glm_programs_and_slot_packages_only(tmp_path: Path, monkeypatch) -> None:
    wip = _load_module("wip_aot_scopes_fitq2_glm54", SCRIPT)
    fitq_aot = _load_module("fitq_aot_registry_glm54", ROOT / "python/tools/lib/_fitq_aot.py")

    def scopes(snap, sparks=0, **values):
        resolved = {"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": str(sparks), **values}
        return wip.family_scopes([{"family": "glm54", "resolved_values": resolved}], None)

    # A pair or a single code, which other families run on pair programs, takes the smallest slot class too. The
    # built-in drafter (layer 2 of this fixture) adds no package.
    for i, (codes, slot_class) in enumerate(((("fq2", "fq3"), "M"), (("fq2",), "M"), (("fq4", "fq6"), "X"),
                                             (("fq3", "fq4", "fq4p5", "fq6"), "X"), (("fq4", "fq5"), "X"),
                                             (("fq5p5",), "X"))):
        snap = _glm54_snapshot(tmp_path / str(i), codes, mtp_code="fq5p5")
        package = f"glm:exl3-k{fitq_aot.FITQ_SLOT_TAGS[fitq_aot.FITQ_SLOT_CLASSES[slot_class]]}-fitq"
        for sparks in range(0, 9):
            env = scopes(snap, sparks)
            assert {env[f"CUTEAFD_WIP_{key}_AOT"] for key in ("GLM54", "VISION_ATTENTION")} == {"ON"}
            assert "CUTEAFD_WIP_GLM_AOT" not in env
            assert env["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == package, codes
            assert env["CUTEAFD_WIP_EXPERT_FAMILIES"] == (package if sparks else "")
            assert env["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == (f"glm:fitq={sparks}" if sparks else "")
        for sparks in range(1, 9):
            assert wip.exl3_spark_layouts(package, sparks) == [f"tp{sparks}-rank{r}/m1" for r in range(sparks)]
        for sparks in (-1, 9):
            with pytest.raises(ValueError, match="invalid Spark TP"):
                scopes(snap, sparks)
    assert "CUTEAFD_WIP_VISION_ATTENTION_AOT" not in scopes(snap, VISION="off")

    # GLM-5.4 core codes outside fq6/plain8 require CUTEAFD_WIP_FITQ_DENSE_CODES to name them.
    for code in ("fq0p5", "fq1p5", "fq1p75", "fq2", "fq4", "fq5"):
        snap = _glm54_snapshot(tmp_path / f"core-{code}", ("fq4",), core_code=code)
        monkeypatch.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)
        with pytest.raises(ValueError, match=f"GLM-5.4 core linear .* has code '{code}', which needs CUTEAFD_WIP_FITQ_DENSE_CODES"):
            scopes(snap)
        monkeypatch.setenv("CUTEAFD_WIP_FITQ_DENSE_CODES", f"fq4;{code}")
        assert scopes(snap)["CUTEAFD_WIP_GLM54_AOT"] == "ON"
    monkeypatch.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)
    bad_core = _glm54_snapshot(tmp_path / "core-bad", ("fq4",), core_code="fq0p25")
    monkeypatch.setenv("CUTEAFD_WIP_FITQ_DENSE_CODES", "fq0p25")
    with pytest.raises(ValueError, match="unsupported FITQ 2.0 core linear code 'fq0p25'"):
        scopes(bad_core)
    # GLM-5.4 stock fitq packages also emit rot_out=1 lm_head + model.visual.* matrices,
    # rot_out=64 kv_a_proj_with_mqa, and fused gate_up/down routed expert records.
    stock = _glm54_snapshot(tmp_path / "stock-rot-out", ("fq1p5", "fq3"), core_code="fq1p5")
    stock_manifest_path = stock / "fitq_manifest.json"
    stock_manifest = json.loads(stock_manifest_path.read_text(encoding="utf-8"))
    for name, shape, rot_out in (
        ("lm_head.weight", [154880, 6144], 1),
        ("model.visual.blocks.0.attn.qkv.weight", [4608, 1536], 1),
        ("model.language_model.layers.0.self_attn.kv_a_proj_with_mqa.weight", [576, 6144], 64),
    ):
        rec = _fitq2_packed_record(name, "fq6", shape, 0, "core", "L0.in.core.k6144")
        rec["rot_out"] = rot_out
        if rot_out == 1:
            del rec["parts"]["out_signs"]
        stock_manifest["tensors"][name] = rec
    stock_manifest_path.write_text(json.dumps(stock_manifest), encoding="utf-8")
    monkeypatch.setenv("CUTEAFD_WIP_FITQ_DENSE_CODES", "fq1p5")
    stock_env = scopes(stock, sparks=2)
    assert stock_env["CUTEAFD_WIP_GLM54_AOT"] == "ON"
    assert stock_env["CUTEAFD_WIP_VISION_ATTENTION_AOT"] == "ON"
    assert stock_env["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == (
        f"glm:exl3-k{fitq_aot.FITQ_SLOT_TAGS[fitq_aot.FITQ_SLOT_CLASSES['M']]}-fitq"
    )
    monkeypatch.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)
    official = tmp_path / "official"
    official.mkdir()
    (official / "config.json").write_text(json.dumps({"model_type": "glm_loop", "text_config": {"hidden_size": 6144}}))
    with pytest.raises(ValueError, match="GLM-5.4 runs FITQ 2.0 checkpoints only"):
        scopes(official)


def test_release_requires_the_glm54_programs(tmp_path: Path, monkeypatch) -> None:
    """A release entry of GLM-5.4 names its programs, and an image without one of them is refused."""
    release = _load_module("release_scope_glm54", ROOT / "scripts/build/release-scope.py")
    load = release.scopes_module

    def with_model_type(repo):
        """The launch family table learns glm_loop with the start command (#1210)."""
        wip = load(repo)
        wip.checkpoint_family.FAMILIES.setdefault("glm_loop", "glm54")
        return wip

    monkeypatch.setattr(release, "scopes_module", with_model_type)
    snap = _glm54_snapshot(tmp_path / "snap", ("fq2", "fq3"))
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"entries": [
        {"name": f"rtx{cards}", "family": "glm54",
         "set": {"MODEL_ID": str(snap), "RTX_GPUS": cards, "SPARK_COUNT": 2 * cards}} for cards in (1, 2)]}))
    derived, _ = release.derive(ROOT, matrix, "glm54", {})
    assert {derived[f"CUTEAFD_RELEASE_{key}_AOT"] for key in ("GLM54", "CONTEXT_SPLIT")} == {"ON"}
    assert derived["CUTEAFD_RELEASE_GLM_AOT"] == "OFF"
    one, two = release.requirements(ROOT, matrix, "glm54")
    assert one["programs"] == ["dense_trellis_k6", "glm54"] and not one["context_split"]
    assert two["programs"] == ["dense_trellis_k6", "glm54", "glm54_tp2"] and two["context_split"]

    # Every matrix and stack that the family needs, as the release check reads them from the exporter's tables.
    need = release.fitq_dense_in_codes(one["fitq_dense_int8_decode"]["glm54"])
    row_policies = [
        {"shape": f"glm54_{n}", "input_features": k, "output_features": width, "sharded_side": side, "bits": bits,
         "codebook": book, "a8_decode_input": f"in_{k}_{book}", "a8_decode_program": f"trellis_glm54_{n}_a8_decode",
         "native_program": f"core_{n}", "native_input": f"in16_{k}", "a8_program": f"core_{n}_a8",
         "output_program": f"out_{width}"} for n, (k, width, side, bits, book) in enumerate(need["matrices"])]
    stacks = [
        {"input_features": k, "output_widths": widths, "bits": bits, "codebook": book, "input_program": f"in_{k}_{book}",
         "core_program": f"trellis_glm54_stack_{n}_a8_decode", "output_program": f"out_stack_{n}"}
        for n, (k, widths, bits, book) in enumerate(need["stacks"])]
    dense = {"fitq_abi": 1, "a8_decode_stacks": stacks, "row_policies": row_policies}
    exact = {row[key] for row in row_policies for key in ("a8_decode_input", "a8_decode_program")}
    exact |= {stack[key] for stack in stacks for key in ("input_program", "core_program", "output_program")}
    exact |= {row["output_program"] for row in row_policies}
    decode = sorted(exact | {name + "_live" for name in exact})
    others = {row[key] for row in row_policies for key in ("native_program", "native_input", "a8_program")}
    programs = [{"family": "dense_trellis_k6", "name": "dense_trellis_k6_" + name} for name in (*decode, *sorted(others))]
    programs += [{"family": "glm54", "name": "glm54_norm", "op": "norm"},
                 {"family": "glm54", "name": "glm54_topk", "op": "scored_index_topk"},
                 {"family": "glm54_tp2", "name": "glm54_tp2_values", "op": "attention_stage"}]
    (tmp_path / "share").mkdir()

    def check(entry, without=None):
        kept = [program for program in programs if program["name"] != without]
        assert len(kept) == len(programs) - (without is not None)
        (tmp_path / "share/PROGRAMS.json").write_text(
            json.dumps({"programs": kept, "families": {"dense_trellis_k6": dense}}))
        # The expert packages have tests of their own.
        release.check_inventory(tmp_path, "coordinator", [{**entry, "experts": []}], symbols=set())

    check(one)
    check(two)
    check(one, "glm54_tp2_values")
    with pytest.raises(ValueError, match="missing program families .'glm54_tp2'"):
        check(two, "glm54_tp2_values")
    with pytest.raises(ValueError, match="missing context-split programs"):
        check(two, "glm54_topk")
    for name in decode:
        with pytest.raises(ValueError, match=r"need: glm54 \(\d+\): "):
            check(one, "dense_trellis_k6_" + name)
    programs = [program for program in programs if program["family"] != "glm54"]
    with pytest.raises(ValueError, match="missing program families .'glm54'"):
        check(one)


def test_an_explicit_release_switch_reaches_the_native_build() -> None:
    """release-scope.py, then the container of build.sh, then CMake: no step drops a switch."""
    release = _load_module("release_scope_switches", ROOT / "scripts/build/release-scope.py")
    names = [f"CUTEAFD_RELEASE_{key}_AOT" for key in release.SWITCHES]
    assert "CUTEAFD_RELEASE_GLM54_AOT" in names
    container = (ROOT / "build.sh").read_text().split('docker run --rm --name "$coordinator_export_container"')[1]
    container = container.split("build-release-artifacts.sh")[0]
    flags = [line.strip().removesuffix("\\") for line in
             (ROOT / "scripts/build/build-release-artifacts.sh").read_text().splitlines()
             if "GLM54_AOT=" in line or "CUTEAFD_CONTEXT_SPLIT_AOT=" in line]
    for value in ("ON", "OFF"):
        derived, _ = release.derive(ROOT, ROOT / release.DEFAULT_MATRIX, "explicit", {name: value for name in names})
        assert {derived[name] for name in names} == {value}
    for name in names:
        assert f'-e "{name}=' in container, name
    for value in ("ON", "OFF"):
        line, = [line.strip().removesuffix("\\") for line in container.splitlines() if "GLM54_AOT=" in line]
        seen = subprocess.run(["bash", "-euc", f"set -- {line}; printf %s \"$2\""], text=True, capture_output=True,
                              check=True, env={"PATH": os.environ["PATH"], "CUTEAFD_RELEASE_GLM54_AOT": value}).stdout
        assert seen == f"CUTEAFD_RELEASE_GLM54_AOT={value}"
        for role, wanted in (("coordinator", value), ("expert", "OFF")):
            args = subprocess.run(["bash", "-euc", "printf '%s\n' " + " ".join(flags)], text=True, capture_output=True,
                                  check=True, env={"PATH": os.environ["PATH"], "role": role,
                                                   "CUTEAFD_RELEASE_DSV4_AOT": "OFF", **dict([seen.split("=")])}).stdout.splitlines()
            assert args == [f"-DCUTEAFD_ENABLE_GLM54_AOT={wanted}", f"-DCUTEAFD_CONTEXT_SPLIT_AOT={wanted}"]
    # The dense FITQ codes, with their semicolons.
    key, codes = "CUTEAFD_RELEASE_FITQ_DENSE_CODES", ";".join(release.FITQ_DENSE_CODES)
    line, = [line.strip().removesuffix("\\") for line in container.splitlines() if key in line]
    flag, = [line.strip().removesuffix("\\") for line in (ROOT / "scripts/build/build-release-artifacts.sh").read_text().splitlines()
             if "-DCUTEAFD_FITQ_DENSE_CODES=" in line]
    for value in (codes, ""):
        environ = {"PATH": os.environ["PATH"], key: value}
        seen = subprocess.run(["bash", "-euc", f"set -- {line}; printf %s \"$2\""], text=True, capture_output=True, check=True, env=environ)
        assert seen.stdout == f"{key}={value}"
        for role, wanted in (("coordinator", value), ("expert", "")):
            seen = subprocess.run(["bash", "-euo", "pipefail", "-c", f"printf '%s\n' {flag}"], text=True, capture_output=True,
                                  check=True, env={**environ, "role": role})
            assert seen.stdout == f"-DCUTEAFD_FITQ_DENSE_CODES={wanted}\n"


def test_fitq2_scopes_know_every_code_the_slot_kernels_decode(tmp_path: Path) -> None:
    """slots.rs lists the codes with a routed kernel body. A code added there needs its scope entry here."""
    wip = _load_module("wip_aot_scopes_fitq2_slot_codes", SCRIPT)
    fitq_aot = _load_module("fitq_aot_registry_slot_codes", ROOT / "python/tools/lib/_fitq_aot.py")
    mirror = _load_module("fitq2_slots_mirror_tables", ROOT / "scripts/tests/test_fitq2_slots_mirror.py")
    ladder, kernels = mirror._rust_tables()
    decoded = {code for classes in kernels.values() for menu in classes.values() for code in menu}
    assert {"fq1", "fq2", "fq5"} <= decoded <= set(ladder)
    for code in ladder:
        routed = tuple(dict.fromkeys((code, "fq1", "fq2", "fq1p5")))
        snap = _write_fitq2_snapshot(tmp_path / code, family="hy4_flash", routed_codes=routed)
        card = {"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"}
        if code not in decoded:
            with pytest.raises(ValueError, match=f"unsupported FITQ 2.0 routed expert code.*'{code}'"):
                wip.config_scopes(card)
            continue
        package = wip.config_scopes(card)[1]["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"]
        name = next(name for name, menu in fitq_aot.FITQ_SLOT_CLASSES.items()
                    if package == f"hy4f:exl3-k{fitq_aot.FITQ_SLOT_TAGS[menu]}-fitq")
        assert set(routed) <= set(kernels["a16_decode generic"][name]), code


def test_fitq2_nemochonk_flash_and_nano_native_scopes(tmp_path: Path, monkeypatch) -> None:
    wip = _load_module("wip_aot_scopes_fitq2_nemochonk", SCRIPT)

    for variant, geom in (("flash", "nemochonk_flash"), ("nano", "nemochonk_nano")):
        snap = _write_fitq2_snapshot(
            tmp_path / f"nemochonk-{variant}-fitq2-2.75bpw",
            family="nemochonk",
            variant=variant,
            routed_codes=("fq2p5", "fq3p5"),
            mtp_code="fq6",
        )
        expected_pkg = f"{geom}:exl3-k{SLOT_M}-fitq"
        expected_coord = f"{geom}:exl3-k{SLOT_M}-fitq;{geom}:exl3-k{SLOT_X}-fitq"

        fam0, local = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})
        assert fam0 == "nemochonk"
        assert local["CUTEAFD_WIP_NEMOCHONK_AOT"] == "ON"
        assert local["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_coord
        assert local["CUTEAFD_WIP_EXPERT_FAMILIES"] == ""
        assert local["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == ""
        _, local_off = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0", "SPECULATOR": "off"})
        assert local_off["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_pkg

        path = snap / "fitq_manifest.json"
        manifest = json.loads(path.read_text())
        dim, shared = (5632, 7168) if variant == "flash" else (3072, 4096)
        for suffix, n in (("attention.wq", 8192 if variant == "flash" else 4096), ("shared_experts.w1", shared)):
            name = f"mtp_layers.0.{suffix}.weight"
            manifest["tensors"][name] = _fitq2_packed_record(name, "fq5", [n, dim], 6, "mtp", f"L6.in.mtp.k{dim}")
            path.write_text(json.dumps(manifest))
            with monkeypatch.context() as env:
                env.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)
                with pytest.raises(ValueError, match=f"NemoChonk core linear {name} .*fq5.*CUTEAFD_WIP_FITQ_DENSE_CODES"):
                    wip.config_scopes({"MODEL_ID": str(snap)})
                env.setenv("CUTEAFD_WIP_FITQ_DENSE_CODES", "fq5")
                assert wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"}) == (fam0, local)
            del manifest["tensors"][name]
        path.write_text(json.dumps(manifest))

        # Packed Pixtral uses the shared vision AOT group, independent of dense text programs.
        names = ("vision_encoder.transformer.layers.0.feed_forward.w3.weight", "vision_language_adapter.w_out.weight")
        for name in names:
            manifest["tensors"][name] = {
                "kind": "packed", "code": "fq6", "tile_order": "input_major", "shape": [6144, 2048],
                "rot_in": 128, "rot_out": 1, "parts": {"streams": name + ".st", "s_row": name + ".s"}}
        path.write_text(json.dumps(manifest))
        card = {"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"}
        assert wip.config_scopes(card) == (fam0, {**local, "CUTEAFD_WIP_FITQ2_VISION_AOT": "ON"})
        _, disabled = wip.config_scopes({**card, "VISION": "off"})
        assert "CUTEAFD_WIP_FITQ2_VISION_AOT" not in disabled
        for field, value in (("code", "fq5"), ("rot_in", 16), ("rot_out", 128), ("kind", "plain8")):
            good = manifest["tensors"][names[0]][field]
            manifest["tensors"][names[0]][field] = value
            path.write_text(json.dumps(manifest))
            with pytest.raises(ValueError, match=f"NemoChonk vision matrix {names[0]}"):
                wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})
            manifest["tensors"][names[0]][field] = good
        for part in ("streams", "s_row"):
            good = manifest["tensors"][names[0]]["parts"].pop(part)
            path.write_text(json.dumps(manifest))
            with pytest.raises(ValueError, match=f"NemoChonk vision matrix {names[0]} .*missing required parts"):
                wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})
            manifest["tensors"][names[0]]["parts"][part] = good
        for name in names:
            del manifest["tensors"][name]
        path.write_text(json.dumps(manifest))

        for tp in range(1, 9):
            fam, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": str(tp)})
            assert fam == "nemochonk"
            assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_coord
            assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == expected_pkg
            assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == f"{geom}:fitq={tp}"
            assert wip.exl3_spark_layouts(expected_pkg, tp) == [f"tp{tp}-rank{r}/m1" for r in range(tp)]

        for bad_tp in (-1, 9):
            with pytest.raises(ValueError, match="invalid Spark TP"):
                wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": str(bad_tp)})


def test_fitq2_glmf_decoded_head_preserves_routed_scopes(tmp_path: Path) -> None:
    wip = _load_module("wip_aot_scopes_glmf_head", SCRIPT)
    snap = _write_fitq2_snapshot(
        tmp_path, family="glm5_flash", routed_codes=("fq3", "fq3p5", "fq4", "fq4p5"),
    )
    card = {"MODEL_ID": str(snap), "RTX_GPUS": "2", "SPARK_COUNT": "0"}
    expected = wip.config_scopes(card)
    path = snap / "fitq_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    name = manifest["meta"]["names"]["head"]
    head = _fitq2_packed_record(name, "fq6", [154880, 4096], -1, "head", "HEAD.in.lm_head")
    manifest["tensors"][name] = head
    head["rot_out"] = 1
    del head["parts"]["out_signs"]
    path.write_text(json.dumps(manifest), encoding="utf-8")
    assert wip.config_scopes(card) == expected

    head["rot_out"] = 128
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="out_signs"):
        wip.config_scopes(card)


def test_fitq2_glm5_flash_fq2_fq3_and_fq2p5_fq3p5_native_scopes(tmp_path: Path) -> None:
    wip = _load_module("wip_aot_scopes_fitq2_glmf", SCRIPT)

    for label, codes, tag in (
        ("fq2-fq3", ("fq2", "fq3"), SLOT_M),
        ("fq2p5-fq3p5", ("fq2p5", "fq3p5"), SLOT_M),
        ("flat-fq3", ("fq3",), SLOT_M),
        ("low", ("fq1p25", "fq1p75", "fq2"), SLOT_M),
    ):
        snap = _write_fitq2_snapshot(
            tmp_path / f"glmf-fitq2-{label}",
            family="glm5_flash",
            routed_codes=codes,
            mtp_code="fq6",
            nested_quant=dict(_FITQ2_QUANT),
        )
        expected_pkg = f"glmf:exl3-k{tag}-fitq"

        fam0, local = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})
        assert fam0 == "glm5_flash"
        assert local["CUTEAFD_WIP_GLMF_AOT"] == "ON"
        assert local["CUTEAFD_WIP_CONTEXT_SPLIT_AOT"] == "ON"
        assert local["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_pkg
        assert local["CUTEAFD_WIP_EXPERT_FAMILIES"] == ""
        assert local["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == ""

        for tp in range(1, 9):
            fam, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "2", "SPARK_COUNT": str(tp)})
            assert fam == "glm5_flash"
            assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_pkg
            assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == expected_pkg
            assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == f"glmf:fitq={tp}"
            assert wip.exl3_spark_layouts(expected_pkg, tp) == [f"tp{tp}-rank{r}/m1" for r in range(tp)]

        for bad_tp in (-1, 9):
            with pytest.raises(ValueError, match="invalid Spark TP"):
                wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": str(bad_tp)})

    # Multi-card composition: GLM-5.3-Flash FP8 at uneven TP3 + FITQ 2.0 at even TP4 stay isolated.
    glmf_fp8 = tmp_path / "glmf-fp8"
    glmf_fp8.mkdir()
    (glmf_fp8 / "config.json").write_text(json.dumps({
        "model_type": "glm5_next",
        "text_config": {
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
            "layer_types": ["linear_attention", "deepseek_sparse_attention"],
        },
        "quantization_config": {"quant_method": "fp8"},
    }), encoding="utf-8")
    glmf_fitq2 = tmp_path / "glmf-fitq2-fq2-fq3"
    combined = wip.family_scopes(
        [
            {"family": "glm5_flash", "resolved_values": {"MODEL_ID": str(glmf_fp8), "RTX_GPUS": "1", "SPARK_COUNT": "3"}},
            {"family": "glm5_flash", "resolved_values": {"MODEL_ID": str(glmf_fitq2), "RTX_GPUS": "1", "SPARK_COUNT": "4"}},
        ],
        None,
    )
    assert combined["CUTEAFD_WIP_EXPERT_FAMILIES"] == f"glmf:exl3-k{SLOT_M}-fitq;glmf:fp8"
    assert combined["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == "glmf:fitq=4;glmf=3"


def test_fitq2_wip_scopes_configure_exl3_cmake_for_coordinator_and_spark(tmp_path: Path) -> None:
    """End-to-end pure-CPU check: scopes from wip_aot_scopes configure native/cmake/shared/exl3.cmake."""
    wip = _load_module("wip_aot_scopes_fitq2_cmake", SCRIPT)
    shared = ROOT / "native/cmake/shared"

    qwen_snap = _write_fitq2_snapshot(tmp_path / "qwen-3bpw", family="qwen4_moe", routed_codes=("fq2p5", "fq3p5"))
    nemo_snap = _write_fitq2_snapshot(tmp_path / "nemo-2p75", family="nemochonk", variant="flash", routed_codes=("fq2p5", "fq3p5"))
    glmf_snap = _write_fitq2_snapshot(tmp_path / "glmf-2p5", family="glm5_flash", routed_codes=("fq2", "fq3"))
    hy4f_snap = _write_fitq2_snapshot(tmp_path / "hy4f-slots", family="hy4_flash", routed_codes=("fq1p5", "fq2p5", "fq3"))
    fitq_aot = _load_module("fitq_aot_registry_cmake", ROOT / "python/tools/lib/_fitq_aot.py")
    class_m = fitq_aot.FITQ_SLOT_CLASSES["M"]

    cases = (
        ("hy4f_slots", hy4f_snap, "4", f"exl3_hy4f_k{fitq_aot.FITQ_SLOT_TAGS[class_m]}_fitq_config.stamp",
         ";".join(map(str, class_m)), "tp4-rank0,tp4-rank1,tp4-rank2,tp4-rank3"),
        ("qwen4_3bpw", qwen_snap, "2", f"exl3_qwen4moe_k{SLOT_M}_fitq_config.stamp", ";".join(map(str, class_m)), "tp2-rank0,tp2-rank1"),
        ("nemo_flash", nemo_snap, "7", f"exl3_nemochonk_flash_k{SLOT_M}_fitq_config.stamp", ";".join(map(str, class_m)), ",".join(f"tp7-rank{r}" for r in range(7))),
        ("glmf_fq23", glmf_snap, "4", f"exl3_glmf_k{SLOT_M}_fitq_config.stamp", ";".join(map(str, class_m)), "tp4-rank0,tp4-rank1,tp4-rank2,tp4-rank3"),
    )
    for name, snap, spark_count, stamp_name, expected_tiers, expected_spark_layouts in cases:
        _, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": spark_count})
        for role, arch, families_key, expected_layouts in (
            ("coordinator", "120", "CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES", "rtx-tp1,rtx-tp2"),
            ("spark", "121", "CUTEAFD_WIP_EXPERT_FAMILIES", expected_spark_layouts),
        ):
            src = tmp_path / f"cmake-{name}-{role}"
            src.mkdir()
            nemo_on = "ON" if role == "coordinator" and scopes.get("CUTEAFD_WIP_NEMOCHONK_AOT") == "ON" else "OFF"
            (src / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(fitq2_scope_{name}_{role} NONE)
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES {arch})
set(CUTEAFD_ENABLE_NEMOCHONK_AOT {nemo_on})
set(CUTEAFD_EXPERT_FAMILIES "{scopes[families_key]}")
set(CUTEAFD_GENERIC_SPARK_COUNTS "{scopes['CUTEAFD_WIP_GENERIC_SPARK_COUNTS']}")
set(CUDAToolkit_INCLUDE_DIRS "/usr/include")
set(Python3_EXECUTABLE "{sys.executable}")
set(CUTEAFD_B12X_AOT_RUNTIME_LIBRARY "/tmp/libfake.a")
set(CUTEAFD_SPARKINFER_SOURCE_DIR "{ROOT / 'third_party/sparkinfer'}")
set(CUTEAFD_SPARKINFER_EXPORT_INPUTS "{ROOT / 'third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16/fitq2_routed.py'}")
set(CUTEAFD_SPARKINFER_PROVENANCE_INPUTS "")
set(CUTEAFD_SPARKINFER_VERIFY_COMMAND true)
set(CUTEAFD_SPARKINFER_PYTHON_ENV "")
set(CUTEAFD_EXPORT_LAUNCHER "")
add_library(CUDA::cudart UNKNOWN IMPORTED)
set_target_properties(CUDA::cudart PROPERTIES IMPORTED_LOCATION "/tmp/libcudart.so")
add_library(CUDA::cuda_driver UNKNOWN IMPORTED)
set_target_properties(CUDA::cuda_driver PROPERTIES IMPORTED_LOCATION "/tmp/libcuda.so")
add_custom_target(cuteafd_verify_sparkinfer_source)
set(CMAKE_CURRENT_SOURCE_DIR "{ROOT / 'native'}")
include("{shared / 'exl3.cmake'}")
""", encoding="utf-8")
            build = src / "build"
            res = subprocess.run(["cmake", "-S", str(src), "-B", str(build)], capture_output=True, text=True, timeout=60)
            assert res.returncode == 0, res.stdout + res.stderr
            stamp = (build / stamp_name).read_text(encoding="utf-8")
            assert f"layouts={expected_layouts}" in stamp, stamp
            assert f"tiers={expected_tiers}" in stamp, stamp
            assert "codebook=fitq" in stamp, stamp
            assert "fitq_abi=1" in stamp, stamp
            if name == "nemo_flash":
                mtp_stamp_path = build / f"exl3_nemochonk_flash_k{SLOT_X}_fitq_config.stamp"
                if role == "coordinator":
                    mtp_stamp = mtp_stamp_path.read_text(encoding="utf-8")
                    assert "layouts=rtx-tp1,rtx-tp2" in mtp_stamp, mtp_stamp
                    assert "codebook=fitq" in mtp_stamp and "fitq_abi=1" in mtp_stamp, mtp_stamp
                else:
                    assert not mtp_stamp_path.exists(), "MTP-only Class X package must never configure on Spark"

    # Combined GLM-5.3-Flash FP8 (uneven TP3) + FITQ 2.0 (even TP4) configures exl3.cmake cleanly
    # on SM121 Spark without letting glmf=3 poison the FITQ package's even-world check.
    glmf_fp8 = tmp_path / "glmf-fp8-combo"
    glmf_fp8.mkdir()
    (glmf_fp8 / "config.json").write_text(json.dumps({
        "model_type": "glm5_next",
        "text_config": {
            "num_hidden_layers": 2,
            "first_k_dense_replace": 1,
            "layer_types": ["linear_attention", "deepseek_sparse_attention"],
        },
        "quantization_config": {"quant_method": "fp8"},
    }), encoding="utf-8")
    combo = wip.family_scopes(
        [
            {"family": "glm5_flash", "resolved_values": {"MODEL_ID": str(glmf_fp8), "RTX_GPUS": "1", "SPARK_COUNT": "3"}},
            {"family": "glm5_flash", "resolved_values": {"MODEL_ID": str(glmf_snap), "RTX_GPUS": "1", "SPARK_COUNT": "4"}},
        ],
        None,
    )
    combo_src = tmp_path / "cmake-glmf-combo-spark"
    combo_src.mkdir()
    (combo_src / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(fitq2_scope_glmf_combo_spark NONE)
set(CUTEAFD_ENABLE_CUDA ON)
set(CUTEAFD_CUDA_ARCHITECTURES 121)
set(CUTEAFD_EXPERT_FAMILIES "{combo['CUTEAFD_WIP_EXPERT_FAMILIES']}")
set(CUTEAFD_GENERIC_SPARK_COUNTS "{combo['CUTEAFD_WIP_GENERIC_SPARK_COUNTS']}")
set(CUDAToolkit_INCLUDE_DIRS "/usr/include")
set(Python3_EXECUTABLE "{sys.executable}")
set(CUTEAFD_B12X_AOT_RUNTIME_LIBRARY "/tmp/libfake.a")
set(CUTEAFD_SPARKINFER_SOURCE_DIR "{ROOT / 'third_party/sparkinfer'}")
set(CUTEAFD_SPARKINFER_EXPORT_INPUTS "{ROOT / 'third_party/sparkinfer/b12x/moe/_shared/kernels/w4a16/fitq2_routed.py'}")
set(CUTEAFD_SPARKINFER_PROVENANCE_INPUTS "")
set(CUTEAFD_SPARKINFER_VERIFY_COMMAND true)
set(CUTEAFD_SPARKINFER_PYTHON_ENV "")
set(CUTEAFD_EXPORT_LAUNCHER "")
add_library(CUDA::cudart UNKNOWN IMPORTED)
set_target_properties(CUDA::cudart PROPERTIES IMPORTED_LOCATION "/tmp/libcudart.so")
add_library(CUDA::cuda_driver UNKNOWN IMPORTED)
set_target_properties(CUDA::cuda_driver PROPERTIES IMPORTED_LOCATION "/tmp/libcuda.so")
add_custom_target(cuteafd_verify_sparkinfer_source)
set(CMAKE_CURRENT_SOURCE_DIR "{ROOT / 'native'}")
include("{shared / 'exl3.cmake'}")
""", encoding="utf-8")
    combo_build = combo_src / "build"
    res = subprocess.run(["cmake", "-S", str(combo_src), "-B", str(combo_build)], capture_output=True, text=True, timeout=60)
    assert res.returncode == 0, res.stdout + res.stderr
    combo_stamp = (combo_build / f"exl3_glmf_k{SLOT_M}_fitq_config.stamp").read_text(encoding="utf-8")
    assert "layouts=tp4-rank0,tp4-rank1,tp4-rank2,tp4-rank3" in combo_stamp, combo_stamp
    assert "fitq_abi=1" in combo_stamp, combo_stamp


def test_fitq2_checked_in_writer_fixtures_contract(tmp_path: Path) -> None:
    """Verify real checked-in MCQ FITQ 2.0 writer fixtures (3-code Qwen4 & tiny NemoChonk)."""
    wip = _load_module("wip_aot_scopes_fitq2_fixtures", SCRIPT)

    # Checked-in 3-code low-bit writer fixture takes the class M slot package (#1053).
    three_code = ROOT / "rust/crates/cuteafd-loader-placement/tests/fixtures/fitq2_writer_3code"
    assert (three_code / "fitq_manifest.json").is_file()
    slots = f"qwen4moe:exl3-k{SLOT_M}-fitq"
    assert slots in str(wip.family_scopes(
        [{"family": "qwen4_moe", "resolved_values": {"MODEL_ID": str(three_code), "RTX_GPUS": "1", "SPARK_COUNT": "0"}}],
        None,
    ))

    # Checked-in NemoChonk writer fixture: its synthetic expert_hidden_dim=256 fails closed,
    # and when promoted to Flash width 7168 its real MCQ manifest resolves fq2p5+fq3p5 cleanly.
    tiny_nemo = ROOT / "rust/crates/cuteafd-loader-nemochonk/tests/fixtures/fitq2_writer_tiny"
    assert (tiny_nemo / "fitq_manifest.json").is_file()
    with pytest.raises(ValueError, match="unsupported NemoChonk moe.expert_hidden_dim=256"):
        wip.config_scopes({"MODEL_ID": str(tiny_nemo), "RTX_GPUS": "1", "SPARK_COUNT": "0"})

    promoted = tmp_path / "nemo-writer-flash"
    promoted.mkdir()
    cfg = json.loads((tiny_nemo / "config.json").read_text(encoding="utf-8"))
    cfg["moe"]["expert_hidden_dim"] = 7168
    (promoted / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    (promoted / "fitq_manifest.json").write_text(
        (tiny_nemo / "fitq_manifest.json").read_text(encoding="utf-8"), encoding="utf-8",
    )
    fam, scopes = wip.config_scopes({"MODEL_ID": str(promoted), "RTX_GPUS": "1", "SPARK_COUNT": "4"})
    assert fam == "nemochonk"
    assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == f"nemochonk_flash:exl3-k{SLOT_M}-fitq"
    assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == f"nemochonk_flash:exl3-k{SLOT_M}-fitq"
    assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == "nemochonk_flash:fitq=4"


def test_fitq2_fails_closed_on_malformed_ambiguous_missing_and_unsupported(tmp_path: Path, monkeypatch) -> None:
    wip = _load_module("wip_aot_scopes_fitq2_failclosed", SCRIPT)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf"))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "empty-ns"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    # 1. Missing fitq_manifest.json and dangling symlink.
    missing = _write_fitq2_snapshot(tmp_path / "missing-manifest", family="qwen4_moe", routed_codes=("fq2p5", "fq3p5"))
    (missing / "fitq_manifest.json").unlink()
    with pytest.raises(ValueError, match="fitq_manifest.json is missing"):
        wip.config_scopes({"MODEL_ID": str(missing), "RTX_GPUS": "1", "SPARK_COUNT": "0"})
    (missing / "fitq_manifest.json").symlink_to(tmp_path / "does-not-exist.json")
    with pytest.raises(ValueError, match="dangling symlink"):
        wip.config_scopes({"MODEL_ID": str(missing), "RTX_GPUS": "1", "SPARK_COUNT": "0"})

    # 2. Invalid JSON, non-object JSON, and duplicate JSON keys.
    for label, payload, pattern in (
        ("bad-json", "{not json", "invalid FITQ 2.0 manifest"),
        ("list-json", "[]", "expected JSON object"),
        ("dup-keys", '{"format":"FITQ","format":"FITQ","version":2}', "duplicate JSON key"),
    ):
        snap = _write_fitq2_snapshot(tmp_path / label, family="qwen4_moe", routed_codes=("fq2p5", "fq3p5"))
        (snap / "fitq_manifest.json").write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})

    # 3. Malformed config.json quantization_config declarations.
    base_cfg = json.loads((_write_fitq2_snapshot(tmp_path / "base-cfg", family="qwen4_moe", routed_codes=("fq2p5", "fq3p5")) / "config.json").read_text())
    for label, mutator, pattern in (
        ("empty-ver", lambda c: c["quantization_config"].update(version=""), "non-empty string version"),
        ("int-ver", lambda c: c["quantization_config"].update(version=2), "non-empty string version"),
        ("bad-order", lambda c: c["quantization_config"].update(tile_order="n64_major"), "tile_order"),
        ("bad-manifest", lambda c: c["quantization_config"].update(manifest="../fitq_manifest.json"), "manifest"),
        ("upper-method", lambda c: c["quantization_config"].update(quant_method="FITQ"), 'quant_method="fitq"'),
        ("nested-only", lambda c: (c.pop("quantization_config"), c["text_config"].update(quantization_config=dict(_FITQ2_QUANT))), "top-level quantization_config"),
        ("nested-conflict-order", lambda c: c["text_config"].update(quantization_config={**_FITQ2_QUANT, "tile_order": "other"}), "conflicting FITQ 2.0"),
        ("nested-conflict-ver", lambda c: c["text_config"].update(quantization_config={**_FITQ2_QUANT, "version": "9.9"}), "conflicting FITQ 2.0"),
    ):
        snap = _write_fitq2_snapshot(tmp_path / f"cfg-{label}", family="qwen4_moe", routed_codes=("fq2p5", "fq3p5"))
        cfg = json.loads(json.dumps(base_cfg))
        mutator(cfg)
        (snap / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})

    # 4. Malformed fitq_manifest.json header/meta/records.
    def _mutate_manifest(name: str, fn, pattern: str) -> None:
        snap = _write_fitq2_snapshot(tmp_path / f"mf-{name}", family="qwen4_moe", routed_codes=("fq2p5", "fq3p5"))
        doc = json.loads((snap / "fitq_manifest.json").read_text())
        fn(doc)
        (snap / "fitq_manifest.json").write_text(json.dumps(doc), encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})

    _mutate_manifest("bad-format", lambda d: d.update(format="EXL3"), "manifest header")
    _mutate_manifest("bad-version", lambda d: d.update(version=1), "manifest header")
    _mutate_manifest("bool-version", lambda d: d.update(version=True), "manifest header")
    _mutate_manifest("bad-order", lambda d: d.update(tile_order="n64_major"), "manifest header")
    _mutate_manifest("missing-snapshot", lambda d: d["meta"].pop("snapshot"), "meta.snapshot")
    _mutate_manifest("partial-true", lambda d: d["meta"].update(partial={"layers": [0]}), "partial or trimmed")
    _mutate_manifest("partial-missing", lambda d: d["meta"].pop("partial"), "partial or trimmed")
    _mutate_manifest("trimmed", lambda d: d["meta"].update(trim={"layers": 1}), "partial or trimmed")
    _mutate_manifest("sizes-forbidden", lambda d: d["meta"].update(sizes={}), "forbidden sizes/stats")
    _mutate_manifest("req-features", lambda d: d["meta"].update(required_features=["future"]), "required_features")
    _mutate_manifest("bad-a8", lambda d: d["meta"].update(a8_block_size=100), "a8_block_size")
    _mutate_manifest("bad-names", lambda d: d["meta"]["names"].pop("head"), "meta.names")
    _mutate_manifest("empty-tensors", lambda d: d.update(tensors={}), "empty tensors")
    _mutate_manifest(
        "bad-rot",
        lambda d: d["tensors"]["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"].update(rot_in=256),
        "rot_in=rot_out=128",
    )
    _mutate_manifest(
        "bad-shape",
        lambda d: d["tensors"]["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"].update(shape=[320, 2048]),
        "multiples of 128",
    )
    _mutate_manifest(
        "bad-parts",
        lambda d: d["tensors"]["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"]["parts"].pop("s_row"),
        "missing required parts",
    )
    _mutate_manifest(
        "core-missing-code",
        lambda d: d["tensors"]["model.language_model.layers.0.self_attn.q_proj.weight"].pop("code"),
        "missing code",
    )
    _mutate_manifest(
        "routed-plain8",
        lambda d: d["tensors"].update({
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": _fitq2_plain8_record(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
                [512, 2048], 0, "expert", "L0.in.experts.k2048",
            ),
        }),
        'kind="packed"',
    )
    _mutate_manifest(
        "no-backbone-routed",
        lambda d: d.update(tensors={
            k: v for k, v in d["tensors"].items() if ".mlp.experts." not in k or k.startswith("mtp.")
        }),
        "no active backbone routed experts",
    )

    # 5. Codes that no pair program decodes take the slot package of the smallest class that holds them (#1053, #1106).
    registry = wip._load_fitq_aot_registry()
    for label, codes, slot_class in (
        ("low-triple-1p5bpw", ("fq1p25", "fq1p75", "fq2"), "M"), ("low-pair-0p75bpw", ("fq0p5", "fq1"), "M"),
        ("low-flat", ("fq1p25",), "M"), ("low-pair", ("fq1p25", "fq2"), "M"), ("mid-triple", ("fq2", "fq2p5", "fq3"), "M"),
        ("std-triple", ("fq2p5", "fq3p5", "fq4p5"), "X"), ("wide-pair-2-6", ("fq2", "fq6"), "X"),
        ("wide-pair-2p5-4p5", ("fq2p5", "fq4p5"), "X"), ("fq5-triple", ("fq2", "fq3", "fq5"), "X"),
    ):
        tag = registry.FITQ_SLOT_TAGS[registry.FITQ_SLOT_CLASSES[slot_class]]
        for family, pkg_prefix in (("qwen4_moe", "qwen4moe"), ("glm5_flash", "glmf")):
            snap = _write_fitq2_snapshot(tmp_path / f"{pkg_prefix}-codes-{label}", family=family, routed_codes=codes, mtp_code=None)
            values = {"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"}
            assert f"{pkg_prefix}:exl3-k{tag}-fitq" in str(wip.config_scopes(values)), (family, label)
    # GLM Flash slot packages scope all Spark worlds (1..=8) under the universal gcd(N, U) rule and reject >8.
    glmf_slot_snap = _write_fitq2_snapshot(
        tmp_path / "glmf-slot-sparks", family="glm5_flash", routed_codes=("fq1p25", "fq1p75", "fq2", "fq3"), mtp_code=None
    )
    tag_m = registry.FITQ_SLOT_TAGS[registry.FITQ_SLOT_CLASSES["M"]]
    for sparks in range(1, 9):
        result = wip.config_scopes({"MODEL_ID": str(glmf_slot_snap), "RTX_GPUS": "1", "SPARK_COUNT": str(sparks)})
        assert f"glmf:exl3-k{tag_m}-fitq" in str(result), sparks
        assert f"glmf:fitq={sparks}" in str(result), sparks
    with pytest.raises(ValueError, match="invalid Spark TP 9"):
        wip.config_scopes({"MODEL_ID": str(glmf_slot_snap), "RTX_GPUS": "1", "SPARK_COUNT": "9"})
    for label, family, codes, pattern in (
        ("five-codes", "qwen4_moe", ("fq1", "fq1p25", "fq1p5", "fq1p75", "fq2"), "more than 4 routed codes in .*layers.0"),
        ("glmf-five-codes", "glm5_flash", ("fq1", "fq1p25", "fq1p5", "fq1p75", "fq2"), "more than 4 routed codes in .*layers.1"),
        ("hy4f-five-codes", "hy4_flash", ("fq1", "fq1p25", "fq1p5", "fq1p75", "fq2"), "more than 4 routed codes in .*layers.1"),
        ("unknown-code", "qwen4_moe", ("fq99",), "unsupported FITQ 2.0 routed expert code"),
    ):
        snap = _write_fitq2_snapshot(tmp_path / f"codes-{label}", family=family, routed_codes=codes, mtp_code=None)
        with pytest.raises(ValueError, match=pattern):
            wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0"})

    # 6. Forbidden overrides and MC conflict (EXPERT_CODEBOOK, CORE_VIEW != original, cuteafd-mc.json).
    valid = _write_fitq2_snapshot(tmp_path / "valid-qwen", family="qwen4_moe", routed_codes=("fq2p5", "fq3p5"))
    with pytest.raises(ValueError, match="EXPERT_CODEBOOK override is not supported"):
        wip.config_scopes({"MODEL_ID": str(valid), "EXPERT_CODEBOOK": "fitq", "RTX_GPUS": "1", "SPARK_COUNT": "0"})
    for bad_view in ("k6-compact", "k8-compact", "fp8-compact"):
        with pytest.raises(ValueError, match="no MC views"):
            wip.config_scopes({"MODEL_ID": str(valid), "CORE_VIEW": bad_view, "RTX_GPUS": "1", "SPARK_COUNT": "0"})
    assert wip.config_scopes({"MODEL_ID": str(valid), "CORE_VIEW": "original", "RTX_GPUS": "1", "SPARK_COUNT": "0"})[0] == "qwen4_moe"
    mc_conflict = _write_fitq2_snapshot(tmp_path / "mc-conflict", family="qwen4_moe", routed_codes=("fq2p5", "fq3p5"))
    (mc_conflict / "cuteafd-mc.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="cuteafd-mc.json"):
        wip.config_scopes({"MODEL_ID": str(mc_conflict), "RTX_GPUS": "1", "SPARK_COUNT": "0"})

    # 7. Unsupported families fail closed for FITQ 2.0 (never silently degrade to fp8/mxfp8/exl3).
    for bad_family in ("glm5", "deepseek_v4", "mimo_v2", "qwen4", "step5", "inkling2", "ergo", "ernie55_flash", "qwen3_5", "lfm3"):
        with pytest.raises(ValueError, match="GLM 5.3 Flash, GLM-5.4, Qwen4 MoE, NemoChonk, Hy4-flash, Ling-3.3-flash and Muse-Glimmer only"):
            wip.family_scopes(
                [{"family": bad_family, "resolved_values": {"MODEL_ID": str(valid), "RTX_GPUS": "1", "SPARK_COUNT": "0"}}],
                None,
            )

    # 8. Uncached offline HF repo ID with FITQ2 in slug fails closed (never degrades to FP8).
    assert wip.model_id_format("wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw") == "fitq"
    assert wip.model_id_format("wrldsuksgo2mars/Qwen4-35B-A3B-FITQp-K4-MC") == "exl3"
    assert wip.model_id_format("Qwen/Qwen4-35B-A3B-FP8") == "fp8"
    with pytest.raises(ValueError, match="checkpoint config.json is missing"):
        wip.config_scopes({"MODEL_ID": "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw", "RTX_GPUS": "1", "SPARK_COUNT": "0"})
    with pytest.raises(ValueError, match="fitq_manifest.json is missing"):
        wip.config_scopes({
            "FAMILY": "qwen4_moe",
            "MODEL_ID": "wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-3bpw",
            "RTX_GPUS": "1",
            "SPARK_COUNT": "0",
        })
    # Offline release-name derivation for official Qwen4 FP8 stays intact.
    fam_fp8, scopes_fp8 = wip.config_scopes({"MODEL_ID": "Qwen/Qwen4-35B-A3B-FP8", "RTX_GPUS": "1", "SPARK_COUNT": "0"})
    assert fam_fp8 == "qwen4_moe"
    assert scopes_fp8["CUTEAFD_WIP_QWEN4_MOE_AOT"] == "ON"
    assert scopes_fp8["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == ""

    # 9. Combining FITQ 2.0 with legacy MC FITQ fails closed.
    legacy_f2 = tmp_path / "legacy-f2"
    legacy_f2.mkdir()
    routed_stem = "model.language_model.layers.1.mlp.experts.0.gate_proj"
    (legacy_f2 / "config.json").write_text(json.dumps({
        "quantization_config": {"quant_method": "exl3", "codebook": "fitq", "bits": 4, "fitq_format": 2},
    }), encoding="utf-8")
    (legacy_f2 / "quantize_config.json").write_text(json.dumps({
        "fitq_format": 2,
        "tensor_storage": {
            routed_stem: {
                "codebook": "fitq_t4",
                "stored_tensors": {f"{routed_stem}.fitq_srow": {"torch_dtype": "float16"}},
            },
        },
    }), encoding="utf-8")
    (legacy_f2 / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {f"{routed_stem}.{s}": "s1.safetensors" for s in ("trellis", "fitq", "fitq_srow")},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported routed EXL3"):
        wip.family_scopes(
            [
                {"family": "qwen4_moe", "resolved_values": {"MODEL_ID": str(legacy_f2), "RTX_GPUS": "1", "SPARK_COUNT": "0"}},
                {"family": "qwen4_moe", "resolved_values": {"MODEL_ID": str(valid), "RTX_GPUS": "1", "SPARK_COUNT": "0"}},
            ],
            None,
        )


def test_cli_accepts_muse_glimmer_and_fails_closed_on_missing_manifest(tmp_path: Path, monkeypatch) -> None:
    missing = tmp_path / "missing-PROGRAMS.json"
    result = _run_cli("--family", "muse_glimmer", "--check-programs", str(missing))
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal coordinator slot for muse_glimmer:" in result.stderr
    assert "CUTEAFD_WIP_MUSE_GLIMMER_AOT=ON" in result.stderr

    # Dense-only Stage A manifest without Stage B glimmer/glimmer2 attention fails closed.
    incomplete = tmp_path / "incomplete-PROGRAMS.json"
    incomplete.write_text(json.dumps({"programs": [{"name": "dense_trellis_k6_trellis_glimmer_q_fitq_q4k6"}]}))
    bad = _run_cli("--family", "muse_glimmer", "--check-programs", str(incomplete))
    assert bad.returncode == 2
    assert "Stage B attention/BMS programs" in bad.stderr

    # Full Stage B exact manifest passes; adding all 68 live twins also passes; partial twins fail closed.
    import importlib.util
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/aot"))
    aot_spec = importlib.util.spec_from_file_location(
        "glimmer_aot_for_wip_test", ROOT / "python/tools/aot/export_b12x_muse_glimmer_aot.py"
    )
    glimmer_aot = importlib.util.module_from_spec(aot_spec)
    aot_spec.loader.exec_module(glimmer_aot)
    live_spec = importlib.util.spec_from_file_location(
        "glimmer_live_for_wip_test", ROOT / "python/tools/aot/live_programs/glimmer.py"
    )
    glimmer_live = importlib.util.module_from_spec(live_spec)
    live_spec.loader.exec_module(glimmer_live)

    work = []
    families = {}
    for tp, fam in ((1, "glimmer"), (2, "glimmer2")):
        families[fam] = glimmer_aot.family_metadata(tp)
        work.extend((fam, *item) for item in glimmer_aot.programs(tp))
    exact_entries = [
        {"family": fam, "name": f"{fam}_{suf}", "op": op, "params": params}
        for fam, suf, op, params, _ in work
    ]
    manifest = tmp_path / "PROGRAMS.json"
    manifest.write_text(json.dumps({"families": families, "programs": exact_entries}))
    ok = _run_cli("--family", "muse_glimmer", "--check-programs", str(manifest))
    assert ok.returncode == 0, ok.stderr

    twins = glimmer_live.glimmer_live_twins(work)
    live_entries = [
        {"family": fam, "name": f"{fam}_{suf}", "op": op, "params": params}
        for fam, suf, op, params, _ in twins
    ]
    manifest.write_text(json.dumps({"families": families, "programs": exact_entries + live_entries}))
    ok_live = _run_cli("--family", "muse_glimmer", "--check-programs", str(manifest))
    assert ok_live.returncode == 0, ok_live.stderr

    manifest.write_text(json.dumps({"families": families, "programs": exact_entries + live_entries[:-1]}))
    bad_partial = _run_cli("--family", "muse_glimmer", "--check-programs", str(manifest))
    assert bad_partial.returncode == 2


def test_muse_glimmer_wip_scopes_bf16_fitq2_vision_and_encoder_only_spark(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "namespace"))
    import importlib.util

    spec = importlib.util.spec_from_file_location("wip_aot_scopes_glimmer", SCRIPT)
    assert spec is not None and spec.loader is not None
    wip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wip)

    # 1. Local BF16 snapshot: MUSE_GLIMMER_AOT=ON, VISION_ATTENTION_AOT=ON by default, no FITQ_SROW_BYTES.
    bf16_snap = tmp_path / "glimmer-bf16"
    bf16_snap.mkdir()
    (bf16_snap / "config.json").write_text(json.dumps({"model_type": "muse_glimmer", "text_config": {"hidden_size": 6656}}))
    fam, scopes = wip.config_scopes({"MODEL_ID": str(bf16_snap), "RTX_GPUS": "1"})
    assert fam == "muse_glimmer"
    assert scopes["CUTEAFD_WIP_MUSE_GLIMMER_AOT"] == "ON"
    assert scopes["CUTEAFD_WIP_VISION_ATTENTION_AOT"] == "ON"
    assert "CUTEAFD_WIP_FITQ_SROW_BYTES" not in scopes
    assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == ""
    assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == ""

    # VISION=off drops CUTEAFD_WIP_VISION_ATTENTION_AOT.
    _, scopes_novis = wip.config_scopes({"MODEL_ID": str(bf16_snap), "RTX_GPUS": "1", "VISION": "off"})
    assert "CUTEAFD_WIP_VISION_ATTENTION_AOT" not in scopes_novis

    # 2. Local FITQ 2.0 snapshot: readers key on container version==2 + s_row dtype (not pinning "2.0-dev").
    fitq_snap = tmp_path / "glimmer-fitq2"
    fitq_snap.mkdir()
    (fitq_snap / "config.json").write_text(json.dumps({
        "model_type": "muse_glimmer",
        "quantization_config": {
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        },
    }))
    (fitq_snap / "fitq_manifest.json").write_text(json.dumps({
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {"required_features": []},
        "tensors": {
            "model.language_model.layers.0.self_attn.q_proj.weight": {
                "kind": "packed",
                "code": "fq6",
                "parts": {"streams": "a.streams", "s_row": "a.s_row", "out_signs": "a.out_signs"},
            }
        },
    }))
    fam_f, scopes_f = wip.config_scopes({"MODEL_ID": str(fitq_snap), "RTX_GPUS": "2"})
    assert fam_f == "muse_glimmer"
    assert scopes_f["CUTEAFD_WIP_MUSE_GLIMMER_AOT"] == "ON"
    assert "CUTEAFD_WIP_FITQ_SROW_BYTES" not in scopes_f
    assert scopes_f["CUTEAFD_WIP_VISION_ATTENTION_AOT"] == "ON"
    assert wip.config_quant_format(json.loads((fitq_snap / "config.json").read_text())) == "fitq"

    _, site = wip.config_scopes({"MODEL_ID": str(fitq_snap), "RTX_GPUS": "2",
                                  "SPARK_0_HOST": "moa", "SPARK_1_HOST": "rhea"})
    assert site == scopes_f
    # A standalone encoder adds no Spark expert programs.
    for extra in ({"SPARK_COUNT": "1"}, {"SPARK_HOSTS": "moa", "VISION": "spark:0"}):
        _, remote = wip.config_scopes({"MODEL_ID": str(fitq_snap), "RTX_GPUS": "2", **extra})
        assert remote == scopes_f
    for extra in ({"SPARK_COUNT": "2"}, {"SPARK_HOSTS": "moa,rhea"}, {"EXPERT_BACKEND": "spark"},
                  {"SPARK_COUNT": "1", "VISION": "off"}, {"VISION": "spark"}):
        with pytest.raises(ValueError, match="encoder-only Spark"):
            wip.config_scopes({"MODEL_ID": str(fitq_snap), "RTX_GPUS": "1", **extra})

    path = fitq_snap / "fitq_manifest.json"
    manifest = json.loads(path.read_text())
    next(iter(manifest["tensors"].values()))["code"] = "fq4p5"
    path.write_text(json.dumps(manifest))
    with monkeypatch.context() as env:
        env.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)
        with pytest.raises(ValueError, match="Muse-Glimmer core linear .*fq4p5.*CUTEAFD_WIP_FITQ_DENSE_CODES"):
            wip.config_scopes({"MODEL_ID": str(fitq_snap), "RTX_GPUS": "2"})
        env.setenv("CUTEAFD_WIP_FITQ_DENSE_CODES", "fq4p5")
        assert wip.config_scopes({"MODEL_ID": str(fitq_snap), "RTX_GPUS": "2"}) == (fam_f, scopes_f)

    # Bad container version or unknown required_features in fitq_manifest.json fails closed.
    bad_snap = tmp_path / "glimmer-fitq-bad"
    bad_snap.mkdir()
    (bad_snap / "config.json").write_text((fitq_snap / "config.json").read_text())
    (bad_snap / "fitq_manifest.json").write_text(json.dumps({"format": "FITQ", "version": 1, "meta": {}}))
    with pytest.raises(ValueError, match="unsupported FITQ manifest container"):
        wip.config_scopes({"MODEL_ID": str(bad_snap), "RTX_GPUS": "1"})
    (bad_snap / "fitq_manifest.json").write_text(
        json.dumps({"format": "FITQ", "version": 2, "meta": {"required_features": ["future-feat"]}})
    )
    with pytest.raises(ValueError, match="unsupported FITQ required_features"):
        wip.config_scopes({"MODEL_ID": str(bad_snap), "RTX_GPUS": "1"})

    # 3. Offline resolution for published/draft release IDs without local cache.
    fam_off_bf16, scopes_off_bf16 = wip.config_scopes({"MODEL_ID": "meta-models/Muse-Glimmer-1.5-30B", "RTX_GPUS": "1"})
    assert fam_off_bf16 == "muse_glimmer"
    assert scopes_off_bf16["CUTEAFD_WIP_MUSE_GLIMMER_AOT"] == "ON"
    assert "CUTEAFD_WIP_FITQ_SROW_BYTES" not in scopes_off_bf16

    fam_off_fitq, scopes_off_fitq = wip.config_scopes({"MODEL_ID": "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6", "RTX_GPUS": "1"})
    assert fam_off_fitq == "muse_glimmer"
    assert scopes_off_fitq["CUTEAFD_WIP_MUSE_GLIMMER_AOT"] == "ON"
    assert "CUTEAFD_WIP_FITQ_SROW_BYTES" not in scopes_off_fitq


def test_muse_glimmer_cmake_and_wip_store_contract(tmp_path: Path) -> None:
    shared = ROOT / "native/cmake/shared"
    src_sm120 = tmp_path / "sm120"
    src_sm120.mkdir()
    (src_sm120 / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(muse_glimmer_wip NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT ON)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{shared / 'dsv4_programs.cmake'}")
file(WRITE "${{CMAKE_BINARY_DIR}}/scope.txt" "${{CUTEAFD_PROGRAM_GEOMETRY}}|${{CUTEAFD_DENSE_TRELLIS_FAMILIES}}")
""")
    build = src_sm120 / "build"
    subprocess.run(["cmake", "-S", str(src_sm120), "-B", str(build)], check=True, timeout=60)
    assert (build / "scope.txt").read_text() == "dense_trellis_k6,nvfp4_w4a16,glimmer,glimmer2,expert_reply|glimmer"
    argv = (build / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
    assert argv[argv.index("--dense-trellis-families") + 1] == "glimmer"
    assert "--fitq-srow-bytes" not in argv
    assert "--fitq-a8-decode" not in argv
    assert "--live-rows" not in argv

    # Opt-in CUTEAFD_LIVE_ROW_FAMILIES=glimmer activates --live-rows glimmer for glimmer/glimmer2,
    # and CUTEAFD_FITQ_A8_DECODE=glimmer activates --fitq-a8-decode --fitq-a8-decode-families glimmer.
    src_live = tmp_path / "sm120_live"
    src_live.mkdir()
    (src_live / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(muse_glimmer_wip_live NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT ON)
set(CUTEAFD_LIVE_ROW_FAMILIES glimmer)
set(CUTEAFD_FITQ_A8_DECODE glimmer)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{shared / 'dsv4_programs.cmake'}")
""")
    build_live = src_live / "build"
    subprocess.run(["cmake", "-S", str(src_live), "-B", str(build_live)], check=True, timeout=60)
    argv_live = (build_live / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
    assert argv_live[argv_live.index("--live-rows") + 1] == "glimmer"
    assert "--fitq-a8-decode" in argv_live
    assert argv_live[argv_live.index("--fitq-a8-decode-families") + 1] == "glimmer"

    # SM121 and context-split ONLY fail closed when CUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON.
    for label, arch, split, extra_cmake, needle in (
        ("sm121", 121, "OFF", "", "coordinator programs require the SM120 build"),
        ("split_only", 120, "ONLY", "", "Muse-Glimmer dense core programs cannot be exported with context-split ONLY"),
    ):
        src = tmp_path / label
        src.mkdir()
        (src / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(muse_glimmer_{label} NONE)
set(CUTEAFD_CUDA_ARCHITECTURES {arch})
set(CUTEAFD_CONTEXT_SPLIT_AOT {split})
set(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT ON)
{extra_cmake}
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{shared / 'dsv4_programs.cmake'}")
""")
        bad = subprocess.run(["cmake", "-S", str(src), "-B", str(src / "build")], capture_output=True, text=True, timeout=60)
        assert bad.returncode != 0 and needle in " ".join((bad.stdout + bad.stderr).split())

    # wip-native-store requires libcuteafd_kernels.so when CUTEAFD_WIP_MUSE_GLIMMER_AOT=ON on coordinator.
    res = subprocess.run([
        "bash", "-euc", """
        source scripts/build/wip-native-store.sh
        role=coordinator
        host_isas=(baseline)
        v41_coordinator_aot=OFF
        expert_families=""
        CUTEAFD_WIP_MUSE_GLIMMER_AOT=ON
        wip_native_required_items
        """,
    ], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "file libcuteafd_kernels.so" in res.stdout.splitlines()


def _ling33_fitq2_snapshot(
    root: Path,
    routed_codes: tuple[str, ...],
    *,
    core_codes: tuple[str, ...] = ("fq6",),
    kv_a_rot_out: int = 64,
    fc2_rot_in: int = 16,
) -> Path:
    """Minimal stock fitq v2.0.1 Ling-3.3-flash snapshot matching verified T4/T9 contracts."""
    root.mkdir(parents=True, exist_ok=True)
    config = {
        "architectures": ["BailingMoeV3VLForConditionalGeneration"],
        "model_type": "bailing_moe_v3_vl",
        "quantization_config": {
            "quant_method": "fitq",
            "version": "2.0.1",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        },
        "text_config": {
            "model_type": "bailing_hybrid",
            "hidden_size": 4096,
            "num_hidden_layers": 72,
            "first_k_dense_replace": 4,
            "num_experts": 512,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 1280,
            "index_topk": 2048,
            "index_n_heads": 32,
        },
    }
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    tensors: dict[str, dict] = {
        "L0.in": {"kind": "signs", "length": 4096, "block": 128, "shard": 0, "parts": {"bits": "L0.in"}},
        "vis.in.128": {"kind": "signs", "length": 1152, "block": 128, "shard": 0, "parts": {"bits": "vis.in.128"}},
        "vis.in.16": {"kind": "signs", "length": 4304, "block": 16, "shard": 0, "parts": {"bits": "vis.in.16"}},
        "model.word_embeddings.weight": {
            "kind": "int8row", "layer": -1, "role": "embedding", "shape": [157184, 4096], "shard": 0,
            "parts": {"u8": "emb.u8", "scale": "emb.scale"},
        },
        "lm_head.weight": {
            "kind": "plain8", "layer": -1, "role": "head", "shape": [157184, 4096], "shard": 0,
            "rot_in": 128, "rot_out": 1, "in_signs": "L0.in",
            "parts": {"u8": "head.u8", "s_row": "head.s_row"},
        },
        "model.layers.7.attention.kv_a_proj_with_mqa.weight": {
            "kind": "plain8", "layer": 7, "role": "core", "shape": [576, 4096], "shard": 0,
            "rot_in": 128, "rot_out": kv_a_rot_out, "in_signs": "L0.in",
            "parts": {"u8": "kva.u8", "s_row": "kva.s_row", "out_signs": "kva.out"},
        },
        "model.layers.0.attention.f_proj.weight": {
            "kind": "exact", "dtype": "BF16", "layer": 0, "role": "exact", "shape": [8192, 4096], "shard": 0,
            "parts": {"data": "f.data"},
        },
        # Decoded stock fq6 vision matrices (including rot_in=16 linear_fc2).
        "model.visual.pos_embed.weight": {
            "kind": "packed", "code": "fq6", "tile_order": "input_major", "layer": -1, "role": "vision",
            "shape": [2304, 1152], "shard": 0, "rot_in": 128, "rot_out": 1, "in_signs": "vis.in.128",
            "parts": {"streams": "vp.s", "s_row": "vp.r"},
        },
        "model.visual.blocks.0.attn.qkv.weight": {
            "kind": "packed", "code": "fq6", "tile_order": "input_major", "layer": -1, "role": "vision",
            "shape": [3456, 1152], "shard": 0, "rot_in": 128, "rot_out": 1, "in_signs": "vis.in.128",
            "parts": {"streams": "vq.s", "s_row": "vq.r"},
        },
        "model.visual.blocks.0.mlp.linear_fc2.weight": {
            "kind": "packed", "code": "fq6", "tile_order": "input_major", "layer": -1, "role": "vision",
            "shape": [1152, 4304], "shard": 0, "rot_in": fc2_rot_in, "rot_out": 1, "in_signs": "vis.in.16",
            "parts": {"streams": "vfc2.s", "s_row": "vfc2.r"},
        },
        "linear_proj.0.weight": {
            "kind": "packed", "code": "fq6", "tile_order": "input_major", "layer": -1, "role": "vision",
            "shape": [4096, 4608], "shard": 0, "rot_in": 128, "rot_out": 1, "in_signs": "vis.in.128",
            "parts": {"streams": "lp0.s", "s_row": "lp0.r"},
        },
        "linear_proj.2.weight": {
            "kind": "packed", "code": "fq6", "tile_order": "input_major", "layer": -1, "role": "vision",
            "shape": [4096, 4096], "shard": 0, "rot_in": 128, "rot_out": 1, "in_signs": "vis.in.128",
            "parts": {"streams": "lp2.s", "s_row": "lp2.r"},
        },
    }
    for idx, code in enumerate(core_codes):
        name = f"model.layers.{idx}.attention.q_proj.weight"
        tensors[name] = {
            "kind": "packed", "code": code, "tile_order": "input_major", "layer": idx, "role": "core",
            "shape": [8192, 4096], "shard": 0, "rot_in": 128, "rot_out": 128, "in_signs": "L0.in",
            "parts": {"streams": f"q{idx}.s", "s_row": f"q{idx}.r", "out_signs": f"q{idx}.o"},
        }
    for layer in (4, 64):
        for exp, code in enumerate(routed_codes):
            for leaf, shape in (("gate_up", [2560, 4096]), ("down", [4096, 1280])):
                name = f"model.layers.{layer}.mlp.experts.{exp}.{leaf}"
                tensors[name] = {
                    "kind": "packed", "code": code, "tile_order": "input_major", "layer": layer, "role": "experts",
                    "shape": shape, "shard": 0, "rot_in": 128, "rot_out": 128, "in_signs": "L0.in",
                    "parts": {"streams": f"{layer}.{exp}.{leaf}.s", "s_row": f"{layer}.{exp}.{leaf}.r", "out_signs": f"{layer}.{exp}.{leaf}.o"},
                }
    manifest = {
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {
            "snapshot": "test-ling33",
            "partial": None,
            "a8_block_size": 128,
            "names": {
                "embedding": "model.word_embeddings.weight",
                "head": "lm_head.weight",
                "layers": "model.layers.",
                "experts": "mlp.experts",
            },
        },
        "tensors": tensors,
    }
    (root / "fitq_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def test_only_ling33_may_have_exact_matrices_with_block_scales(tmp_path: Path) -> None:
    """#1666: `exact_block_float` changes no scope of Ling-3.3. Any other feature, and the flag in another family, is refused."""
    wip = _load_module("wip_aot_scopes_block_float", SCRIPT)
    ling = _ling33_fitq2_snapshot(tmp_path / "ling33", ("fq4",))
    qwen = _write_fitq2_snapshot(tmp_path / "qwen4", family="qwen4_moe", routed_codes=("fq4",))
    nemo = _write_fitq2_snapshot(tmp_path / "nemochonk", family="nemochonk", routed_codes=("fq4",))

    def scopes(snapshot, features):
        path = snapshot / "fitq_manifest.json"
        manifest = json.loads(path.read_text())
        manifest["meta"]["required_features"] = features
        path.write_text(json.dumps(manifest))
        return wip.config_scopes({"MODEL_ID": str(snapshot), "RTX_GPUS": "1", "SPARK_COUNT": "2"})

    family, plain = scopes(ling, [])
    assert family == "ling33"
    assert scopes(ling, ["exact_block_float"]) == (family, plain)
    for snapshot, features in ((ling, ["ragged_expert_intermediate"]), (ling, ["exact_block_float", "future"]),
                               (ling, "exact_block_float"), (qwen, ["exact_block_float"]), (nemo, ["exact_block_float"])):
        with pytest.raises(ValueError, match="unsupported FITQ required_features"):
            scopes(snapshot, features)


def test_ling33_published_qualification_scopes_without_local_weights(monkeypatch) -> None:
    release = _load_module("release_ling33_fitq", ROOT / "scripts/build/release-scope.py")
    wip = release.scopes_module(ROOT)
    monkeypatch.setattr(release, "scopes_module", lambda repo: wip)
    monkeypatch.setattr(wip, "checkpoint_snapshot", lambda values: None)
    registry = wip._load_fitq_aot_registry()
    pins = {2: ("f78b2e2ac20f2be625be2769e4263cfcb3ee728c", "M"),
            4: ("d2cce50ec4e5444227e3de2d3407719bfbc4fdba", "X")}
    for bits, size, rtx, sparks in ((2, "min", 2, 0), (2, "max", 2, 2), (4, "min", 1, 4), (4, "max", 2, 4)):
        entry = {"config": f"examples/configs/ling33-fitq2-{bits}bpw-{size}.config", "set": {}}
        family, values, scopes = release.entry_scopes(ROOT, entry, {})
        revision, slot = pins[bits]
        assert values["MODEL_ID"] == f"wrldsuksgo2mars/Ling-3.3-flash-FITQ2-{bits}bpw"
        assert values["MODEL_REVISION"] == revision
        assert values["RTX_GPUS"] == str(rtx)
        assert values["COORDINATOR_GPUS"] == ("0,1" if rtx == 2 else "0")
        assert values["SPARK_COUNT"] == str(sparks)
        assert values["EXPERT_BACKEND"] == ("spark" if sparks else "local")
        assert family == "ling33"
        assert scopes["CUTEAFD_WIP_LING33_AOT"] == scopes["CUTEAFD_WIP_VISION_ATTENTION_AOT"] == "ON"
        tag = registry.FITQ_SLOT_TAGS[registry.FITQ_SLOT_CLASSES[slot]]
        packages = f"ling33_clamp10:exl3-k{tag}-fitq;ling33_unclamped:exl3-k{tag}-fitq"
        assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == packages
        assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == (packages if sparks else "")
        assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == (
            f"ling33_clamp10:fitq={sparks};ling33_unclamped:fitq={sparks}" if sparks else "")


def test_fitq2_ling33_scopes_dual_activation_ep2_tp2_and_six_spark_refusal(tmp_path: Path, monkeypatch) -> None:
    wip = _load_module("wip_aot_scopes_fitq2_ling33", SCRIPT)
    fitq_aot = _load_module("fitq_aot_registry_ling33", ROOT / "python/tools/lib/_fitq_aot.py")
    monkeypatch.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)

    def scopes(snap: Path, sparks: int = 0, **values):
        resolved = {"MODEL_ID": str(snap), "RTX_GPUS": "2", "SPARK_COUNT": str(sparks), **values}
        return wip.config_scopes(resolved)

    for i, (codes, slot_class) in enumerate((
        (("fq1p5", "fq2"), "M"),
        (("fq2", "fq3"), "M"),
        (("fq3p5", "fq4"), "X"),
        (("fq4", "fq5"), "X"),
        (("fq4", "fq5p5"), "X"),
    )):
        snap = _ling33_fitq2_snapshot(tmp_path / f"case-{i}", codes)
        tag = fitq_aot.FITQ_SLOT_TAGS[fitq_aot.FITQ_SLOT_CLASSES[slot_class]]
        expected_pkgs = f"ling33_clamp10:exl3-k{tag}-fitq;ling33_unclamped:exl3-k{tag}-fitq"
        for sparks in range(0, 9):
            family, env = scopes(snap, sparks)
            assert family == "ling33"
            assert env["CUTEAFD_WIP_LING33_AOT"] == "ON"
            assert env["CUTEAFD_WIP_VISION_ATTENTION_AOT"] == "ON"
            assert env["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_pkgs
            assert env["CUTEAFD_WIP_EXPERT_FAMILIES"] == (expected_pkgs if sparks else "")
            assert env["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == (
                f"ling33_clamp10:fitq={sparks};ling33_unclamped:fitq={sparks}" if sparks else ""
            )
        # All worlds 1..8 follow tp = gcd(N, 10), ep = N / tp with even 128-col blocks (no -compact).
        for tp in range(1, 9):
            assert wip.exl3_spark_layouts(f"ling33_unclamped:exl3-k{tag}-fitq", tp) == [
                f"tp{tp}-rank{r}/m1" for r in range(tp)
            ]
        for bad in (-1, 9):
            with pytest.raises(ValueError, match="invalid Spark TP"):
                scopes(snap, sparks=bad)
        with pytest.raises(ValueError, match="invalid Spark TP"):
            wip.exl3_spark_layouts(f"ling33_clamp10:exl3-k{tag}-fitq", 9)

    # Non-fq6 dense core codes (e.g. 2 bpw ladder fq2..fq5p5) require CUTEAFD_WIP_FITQ_DENSE_CODES.
    ladder = ("fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6")
    ladder_snap = _ling33_fitq2_snapshot(tmp_path / "dense-ladder", ("fq2",), core_codes=ladder)
    with pytest.raises(ValueError, match=r"Ling-3\.3-flash core linear .* has code 'fq0p5', which needs CUTEAFD_WIP_FITQ_DENSE_CODES"):
        scopes(ladder_snap)
    monkeypatch.setenv("CUTEAFD_WIP_FITQ_DENSE_CODES", ";".join(c for c in ladder if c != "fq6"))
    assert scopes(ladder_snap)[0] == "ling33"
    monkeypatch.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)

    # Negative checks: bad kv_a rot_out, bad linear_fc2 rot_in, a dense core code that FITQ doesn't have.
    bad_kva = _ling33_fitq2_snapshot(tmp_path / "bad-kva", ("fq4",), kv_a_rot_out=1)
    with pytest.raises(ValueError, match="decoded kv_a"):
        scopes(bad_kva)
    bad_fc2 = _ling33_fitq2_snapshot(tmp_path / "bad-fc2", ("fq4",), fc2_rot_in=128)
    with pytest.raises(ValueError, match="decoded vision matrix"):
        scopes(bad_fc2)
    bad_core = _ling33_fitq2_snapshot(tmp_path / "bad-core", ("fq4",), core_codes=("fq0p25",))
    monkeypatch.setenv("CUTEAFD_WIP_FITQ_DENSE_CODES", "fq0p25")
    with pytest.raises(ValueError, match="unsupported FITQ 2.0 core linear code 'fq0p25'"):
        scopes(bad_core)
    monkeypatch.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)


def test_ling33_manifest_ok_enforces_sm120_card_plans_and_no_m128_int8_decode(tmp_path: Path, monkeypatch, ling33_programs) -> None:
    wip = _load_module("wip_aot_scopes_ling33_manifest", SCRIPT)
    programs = ling33_programs
    programs.append({
        "family": "dense_trellis_k6",
        "name": "dense_trellis_k6_trellis_k4096_n8192_a8_decode",
        "capacity_rows": 64,
        "params": {"max_rows": 64},
    })
    manifest = {"programs": programs}
    assert wip.ling33_manifest_ok(manifest)
    path = tmp_path / "PROGRAMS.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    wip.check_programs("ling33", path)

    # A build whose scope has the official FP8 checkpoint seals only with each of its dense programs, and the
    # release check wants the same ones. A build with FITQ alone needs none of them.
    release = _load_module("ling33_fp8_inventory", ROOT / "scripts/build/release-scope.py")
    monkeypatch.setattr(release, "check_package", lambda *_, **__: None)  # the expert packages have their own check
    names = [f"native_attention_n{n}_k{k}_{stage}" for n, k, out in (
        (1536, 4096, ""), (576, 4096, ""), (12288, 1536, ""), (4096, 8192, ""), (8192, 4096, ""), (10240, 4096, ""),
        (4096, 10240, ""), (1280, 4096, ""), (4096, 1280, ""), (4096, 4096, ""), (4096, 4096, "_f32"),
        (5120, 4096, ""), (4096, 5120, "_f32"), (640, 4096, ""), (4096, 640, "_f32"),
    ) for stage in (f"m64{out}", f"m64{out}_live", f"m128{out}", f"m128{out}_live", f"m4096{out}_static")]
    fitq = "ling33_unclamped:k4fq2-fitq;ling33_post10:k4fq2-fitq"
    mixed = f"{fitq};ling33:fp8;ling33_post10:fp8"

    def both_checks(present, scope, base_programs=programs):
        path.write_text(json.dumps({"programs": [*base_programs, *({"family": "native_attention", "name": n} for n in present)]}))
        share = tmp_path / "root/share"
        share.mkdir(parents=True, exist_ok=True)
        (share / "PROGRAMS.json").write_bytes(path.read_bytes())
        experts = [item for item in scope.split(";") if item.endswith(":fp8")]
        entry = dict(name="official", family="ling33", programs=["ling33", *(["native_attention"] if experts else [])],
                     experts=experts, spark_experts=[], spark_count=0, context_split=False, audio=False, dual=True)
        with monkeypatch.context() as patch:
            patch.setenv("CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES", scope)
            yield lambda: wip.check_programs("ling33", path)
            yield lambda: release.check_inventory(tmp_path / "root", "coordinator", [entry], symbols=set())

    assert len(names) == 75
    for check in both_checks(names, mixed):
        check()
    for check in both_checks((), fitq):
        check()
    for missing in ("_n576_k4096_", "_n576_k4096_m4096_static", "_n4096_k5120_m128_f32_live"):
        for check in both_checks([n for n in names if missing not in n], mixed):
            with pytest.raises(ValueError, match=f"FP8 programs .*{missing}"):
                check()
    path.write_text(json.dumps(manifest), encoding="utf-8")

    # Sealing via check_programs refuses builds missing m128 KDA/CSA/Sparse-MLA programs (#4984).
    for missing in (
        "ling33_kda_core_m128_live",
        "ling33_kda_commit_c_m128",
        "ling332_kda_core_m128_live",
        "ling33_sparse_mla_decode_h64_fp8_m128_live",
    ):
        trimmed = {"programs": [p for p in programs if p["name"] != missing]}
        assert not wip.ling33_manifest_ok(trimmed), missing
        for scope in (fitq, mixed):
            for check in both_checks(names, scope, trimmed["programs"]):
                with pytest.raises(ValueError, match="SM120 Ling-3.3"):
                    check()

    # Explicit _sm170 + _sm188 entries also pass; dropping _sm188 fails closed.
    explicit = [
        p for p in programs
        if p["name"] not in ("ling33_sparse_mla_decode_h64_fp8_m64_live", "ling33_sparse_mla_decode_h64_fp8_m128_live")
    ]
    for cap in (64, 128):
        for sm in (170, 188):
            explicit.append({
                "family": "ling33",
                "name": f"ling33_sparse_mla_decode_h64_fp8_m{cap}_live_sm{sm}",
                "base_program": f"ling33_sparse_mla_decode_h64_fp8_m{cap}_live",
                "card_sm_count": sm,
            })
    assert wip.ling33_manifest_ok({"programs": explicit})
    for check in both_checks((), fitq, [p for p in explicit if not p["name"].endswith("_sm188")]):
        with pytest.raises(ValueError, match="SM120 Ling-3.3"):
            check()

    # Forbidden m128 INT8 dense decode entry fails closed.
    bad_m128 = [*programs, {
        "family": "dense_trellis_k6",
        "name": "dense_trellis_k6_trellis_k4096_n8192_a8_decode_m128",
        "capacity_rows": 128,
        "params": {"max_rows": 128},
    }]
    assert not wip.ling33_manifest_ok({"programs": bad_m128})
    path.write_text(json.dumps({"programs": bad_m128}), encoding="utf-8")
    with pytest.raises(ValueError, match="m128 INT8 decode"):
        wip.check_programs("ling33", path)


@pytest.mark.parametrize('arch,count', [(120, 0), (121, 4), (121, 6), (121, 8)])
def test_ling33_fp8_dual_packages(tmp_path, monkeypatch, arch, count):
    finalize = (ROOT / "wip.sh").read_text().split("/wip/source/scripts/build/finalize-wip-slot.sh")[0].rsplit("docker exec", 1)[1]
    assert '-e "CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES=$wip_coordinator_expert_families"' in finalize
    wip = _load_module("ling33_fp8_scopes", SCRIPT)
    pkg = _load_module("ling33_fp8_package", ROOT / "python/tools/aot/package_fp8_moe_aot.py")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    values = dict(FAMILY="ling33", MODEL_ID="inclusionAI/Ling-3.3-flash", SPARK_COUNT=str(count))
    _, env = wip.config_scopes(values)
    entries = "ling33:fp8;ling33_post10:fp8"
    assert env["CUTEAFD_WIP_LING33_AOT"] == "ON"
    assert env["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == entries
    assert env["CUTEAFD_WIP_EXPERT_FAMILIES"] == (entries if count else "")
    counts = env["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"]
    assert counts == (f"ling33:fp8={count};ling33_post10:fp8={count}" if count else "")
    release = _load_module("ling33_fp8_release", ROOT / "scripts/build/release-scope.py")
    config = tmp_path / "official.config"
    config.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
    matrix = tmp_path / "matrix.json"
    matrix.write_text(json.dumps({"entries": [{"name": "official", "config": str(config)}]}))
    requirement, = release.requirements(ROOT, matrix, "official")
    assert requirement["experts"] == entries.split(";")
    assert requirement["spark_experts"] == (entries.split(";") if count else [])
    assert "fitq_slot_packages" not in requirement
    assert "native_attention" in requirement["programs"] and "dense_trellis_k6" not in requirement["programs"]
    registry = tmp_path / "python/tools/lib/spark_packages.py"
    registry.parent.mkdir(parents=True)
    registry.write_text((ROOT / "python/tools/lib/spark_packages.py").read_text())
    (tmp_path / "native").mkdir()
    (tmp_path / "CMakeLists.txt").write_text(f"""
cmake_minimum_required(VERSION 3.24)
project(ling33_fp8 NONE)
set(CUTEAFD_CUDA_ARCHITECTURES {arch})
set(CUTEAFD_EXPERT_FAMILIES "{entries};glmf:fp8")
set(CUTEAFD_GENERIC_SPARK_COUNTS "{counts}")
set(CUDAToolkit_INCLUDE_DIRS "{ROOT / 'native'}")
set(Python3_EXECUTABLE "{sys.executable}")
add_library(CUDA::cudart SHARED IMPORTED)
set_target_properties(CUDA::cudart PROPERTIES IMPORTED_LOCATION /unused/libcudart.so)
set(CMAKE_CURRENT_SOURCE_DIR "{tmp_path / 'native'}")
include("{ROOT / 'native/cmake/shared/fp8_moe.cmake'}")
""")
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build), "-G", "Ninja"], check=True)
    commands = (build / "build.ninja").read_text().splitlines()
    for geometry in ("ling33", "ling33_post10", "glmf"):
        line = next(c for c in commands if f"--geometry {geometry} " in c)
        expected = "1,16,80,128,256,1024,4096" if geometry == "glmf" else "1,16,64,128,256,1024,2752,4096"
        assert f"--capacities {expected} --exact-slices" in line
        if geometry == "glmf":
            continue
        assert (f"--layouts tp{count} " in line if count else "--layouts" not in line)
        role = "spark" if count else "coordinator"
        args = pkg.command_line().parse_args(["build", "--role", role, "--geometry", geometry,
            "--exact-slices", "--build-dir", ".", "--output", ".", "--cuda-include", ".",
            "--cuda-libdir", ".", "--runtime", "."])
        if count:
            from types import SimpleNamespace

            base = SimpleNamespace(weights="fp8", intermediate=1280,
                                   with_tp=lambda tp: SimpleNamespace(slice=((10 + tp - 1) // tp) * 128))
            layouts = set(pkg.package_layouts(base, args))
            assert wip.spark_packages.geometry_worlds(geometry) == list(range(1, 9))
            for tp in range(1, 9):
                widths = pkg.exact_widths(base.intermediate, tp)
                assert len(widths) == tp and sum(widths) == base.intermediate
                assert all(w > 0 and w % 128 == 0 for w in widths)
                assert f"tp{tp}" in layouts
                if len(set(widths)) > 1:
                    assert {f"tp{tp}-w{w}" for w in widths} <= layouts
            assert pkg.segmented_forms(base, True, True) == ("auto", "w8a16", "w8a8")
    # A registry edit alone must regenerate the stamps and Ninja commands.
    before = "1,16,64,128,256,1024,2752,4096"
    after = "1,16,64,128,512,1024,2752,4096"
    registry.write_text(registry.read_text().replace(before, after))
    subprocess.run(["ninja", "-C", str(build), "build.ninja"], check=True)
    commands = (build / "build.ninja").read_text().splitlines()
    for geometry in ("ling33", "ling33_post10"):
        assert f"capacities={after}|" in (build / f"fp8_moe_{geometry}.stamp").read_text()
        assert any(f"--geometry {geometry} --capacities {after} " in line for line in commands)


def test_fitq2_config_scopes_auto_spark_count_matches_launch_table_and_explicit_override(tmp_path):
    """#1505 R4 (Claude #52554 [I2]): without explicit SPARK_COUNT, config_scopes and wip.sh
    must pick the same FITQ 2.0 default auto Spark count as launch-time plan_spark_count
    (e.g. 6 available hosts -> tp4, not tp6), while explicit SPARK_COUNT / SPARK_HOSTS still
    select the named count."""
    wip = _load_module("fitq2_auto_scopes", SCRIPT)
    registry = wip._load_fitq_aot_registry()

    # 1. Pin Python _fitq_aot.fitq_auto_spark_worlds against the Rust tp_units table.
    assert registry.fitq_auto_spark_worlds("glm5_flash", 2048) == (1, 2, 4, 8)
    assert registry.fitq_auto_spark_worlds("qwen4_moe", 512) == (1, 2, 4, 8)
    assert registry.fitq_auto_spark_worlds("hy4_flash", 1536) == (1, 2, 4)
    assert registry.fitq_auto_spark_worlds("glm54", 2048) == (2, 4)
    assert registry.fitq_auto_spark_worlds("ling33", 1280) == (1, 2, 4)
    assert registry.fitq_auto_spark_worlds("nemochonk", 4096) == (1, 2, 4, 8)
    assert registry.fitq_auto_spark_worlds("nemochonk", 7168) == (1, 2, 4, 7, 8)
    assert registry.fitq_auto_spark_worlds("nemochonk", 2688) == (1, 2, 4, 8)
    assert registry.fitq_auto_spark_worlds("nemochonk", 897) == (1, 2, 4, 8)
    assert registry.fitq_auto_spark_worlds("deepseek_v41", 2048) is None

    # 2. Verify config_scopes with unset SPARK_COUNT across all 6 FITQ 2.0 families & variants.
    def hosts(n: int) -> dict[str, str]:
        return {f"SPARK_{i}_HOST": f"spark{i}" for i in range(n)}

    cases = [
        ("glm54", "flash", "glm", [(6, 4), (5, 4), (3, 2), (8, 4), (1, 0)]),
        ("ling33", "flash", "ling33_clamp10", [(6, 4), (8, 4), (3, 2), (2, 2)]),
        ("qwen4_moe", "flash", "qwen4moe", [(6, 4), (7, 4), (8, 8), (3, 2)]),
        ("glm5_flash", "flash", "glmf", [(6, 4), (8, 8), (5, 4)]),
        ("hy4_flash", "flash", "hy4f", [(6, 4), (8, 4), (3, 2)]),
        ("nemochonk", "nano", "nemochonk_nano", [(6, 4), (7, 4), (8, 8)]),
        ("nemochonk", "flash", "nemochonk_flash", [(6, 4), (7, 7), (8, 8)]),
    ]
    for family, variant, geom_prefix, checks in cases:
        snap_dir = tmp_path / f"{family}-{variant}"
        if family == "glm54":
            snap = _glm54_snapshot(snap_dir, ("fq4",))
        elif family == "ling33":
            snap = _ling33_fitq2_snapshot(snap_dir, ("fq4",))
        else:
            snap = _write_fitq2_snapshot(
                snap_dir,
                family=family,
                routed_codes=("fq4",),
                variant=variant,
            )
        for available, want in checks:
            values = {"MODEL_ID": str(snap), "RTX_GPUS": "1", **hosts(available)}
            got_family, scopes = wip.config_scopes(values)
            assert got_family == family
            counts = set(filter(None, scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"].split(";")))
            if want == 0:
                assert counts == set(), (family, variant, available, counts)
            else:
                assert f"{geom_prefix}:fitq={want}" in counts, (family, variant, available, counts)
            # Passing available_sparks explicitly (as wip.sh does when RELEASE_SPARK_COUNT_EXPLICIT=0)
            # must produce the exact same scopes.
            _, scopes_avail = wip.config_scopes(
                {"MODEL_ID": str(snap), "RTX_GPUS": "1"},
                available_sparks=available,
            )
            assert scopes_avail == scopes, (family, variant, available)

        # Explicit SPARK_COUNT=6 or explicit SPARK_HOSTS (6 hosts) still builds tp6!
        _, explicit_count = wip.config_scopes(
            {"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "6", **hosts(6)}
        )
        assert f"{geom_prefix}:fitq=6" in explicit_count["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"]
        _, explicit_hosts = wip.config_scopes(
            {"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_HOSTS": "s0,s1,s2,s3,s4,s5"}
        )
        assert f"{geom_prefix}:fitq=6" in explicit_hosts["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"]

    # 3. Verify CLI `--available-sparks 6` and wip.sh wiring match.
    glm_snap = tmp_path / "glm54-flash"
    cfg = tmp_path / "glm54-auto6.config"
    cfg.write_text(
        f"MODEL_ID={glm_snap}\nRTX_GPUS=1\n"
        + "".join(f"SPARK_{i}_HOST=spark{i}\n" for i in range(6)),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--config", str(cfg), "--set", "RTX_GPUS=1", "--available-sparks", "6"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "CUTEAFD_WIP_GENERIC_SPARK_COUNTS=glm:fitq=4\n" in proc.stdout
    wip_sh = (ROOT / "wip.sh").read_text(encoding="utf-8")
    assert 'elif ((RELEASE_SPARK_COUNT_EXPLICIT == 0)); then' in wip_sh
    assert 'scope_sets+=(--available-sparks "$RELEASE_AVAILABLE_SPARKS")' in wip_sh


def test_ragged_nemochonk_flash_wip_scopes_and_real_sparknest_package(tmp_path, monkeypatch):
    """#1614 PR 3: wip_aot_scopes emits CUTEAFD_WIP_FITQ_RAGGED=nemochonk_flash when any
    trunk layer keeps <95% width, omits it when non-ragged or >=95% filled-only, and
    resolves real SparkNest 3.4bpw-no-zeros cleanly."""
    import pytest
    wip = _load_module("fitq2_ragged_scopes", SCRIPT)

    # 1. Synthetic non-ragged NemoChonk-Flash -> no CUTEAFD_WIP_FITQ_RAGGED.
    non_ragged = _write_fitq2_snapshot(
        tmp_path / "nc-flash-uniform",
        family="nemochonk",
        routed_codes=("fq4",),
        variant="flash",
    )
    fam, scopes = wip.config_scopes({"MODEL_ID": str(non_ragged), "RTX_GPUS": "2", "SPARK_COUNT": "0"})
    assert fam == "nemochonk"
    assert not scopes.get("CUTEAFD_WIP_FITQ_RAGGED")

    # 2. Synthetic ragged NemoChonk-Flash with only >=95% kept width -> no CUTEAFD_WIP_FITQ_RAGGED.
    filled_only = _write_fitq2_snapshot(
        tmp_path / "nc-flash-filled-only",
        family="nemochonk",
        routed_codes=("fq4",),
        variant="flash",
    )
    mf_path = filled_only / "fitq_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["meta"]["required_features"] = ["ragged_expert_intermediate"]
    mf["meta"]["ragged_expert_intermediate"] = {
        "block": 128,
        "align_blocks": 1,
        "layers": {"5": {"full_blocks": 56, "blocks": [55] + [56] * 127}},
    }
    mf_path.write_text(json.dumps(mf), encoding="utf-8")
    _, scopes_filled = wip.config_scopes({"MODEL_ID": str(filled_only), "RTX_GPUS": "2", "SPARK_COUNT": "0"})
    assert not scopes_filled.get("CUTEAFD_WIP_FITQ_RAGGED")

    # 3. Synthetic ragged NemoChonk-Flash with <95% trunk layer -> CUTEAFD_WIP_FITQ_RAGGED=nemochonk_flash.
    ragged = _write_fitq2_snapshot(
        tmp_path / "nc-flash-ragged",
        family="nemochonk",
        routed_codes=("fq4",),
        variant="flash",
    )
    mf_path = ragged / "fitq_manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    mf["meta"]["required_features"] = ["ragged_expert_intermediate"]
    mf["meta"]["ragged_expert_intermediate"] = {
        "block": 128,
        "align_blocks": 1,
        "layers": {"5": {"full_blocks": 56, "blocks": [32] * 128}},
    }
    mf_path.write_text(json.dumps(mf), encoding="utf-8")
    fam_r, scopes_r = wip.config_scopes({"MODEL_ID": str(ragged), "RTX_GPUS": "2", "SPARK_COUNT": "0"})
    assert fam_r == "nemochonk"
    assert scopes_r["CUTEAFD_WIP_FITQ_RAGGED"] == "nemochonk_flash"

    # 3b. OCR #5596 [NIT #2]: Non-NemoChonk FITQ 2.0 family (e.g. qwen4_moe) with
    # `ragged_expert_intermediate` MUST fail early at WIP scoping rather than after a full build.
    non_nemo_ragged = _write_fitq2_snapshot(
        tmp_path / "qwen4-moe-ragged",
        family="qwen4_moe",
        routed_codes=("fq4",),
    )
    q_mf_path = non_nemo_ragged / "fitq_manifest.json"
    q_mf = json.loads(q_mf_path.read_text(encoding="utf-8"))
    q_mf["meta"]["required_features"] = ["ragged_expert_intermediate"]
    q_mf["meta"]["ragged_expert_intermediate"] = {
        "block": 128,
        "align_blocks": 1,
        "layers": {"0": {"full_blocks": 4, "blocks": [2, 4]}},
    }
    q_mf_path.write_text(json.dumps(q_mf), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported FITQ required_features"):
        wip.config_scopes({"MODEL_ID": str(non_nemo_ragged), "RTX_GPUS": "1", "SPARK_COUNT": "0"})

    # 4. Real local SparkNest 3.4bpw-no-zeros snapshot (when mounted).
    real_snap = Path(
        "/mnt/sparknest/hf-home/hub/models--wrldsuksgo2mars--NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros"
        "/snapshots/a659b4786b26c18dcf028e117ac506f8d60a574d"
    )
    if (real_snap / "fitq_manifest.json").is_file():
        real_values = {
            "MODEL_ID": str(real_snap),
            "RTX_GPUS": "2",
            "SPARK_COUNT": "0",
            "VISION": "off",
        }
        # Mixed dense codes (fq4p5/fq5/fq5p5/fq6) fail closed unless CUTEAFD_WIP_FITQ_DENSE_CODES names them.
        with monkeypatch.context() as env:
            env.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)
            with pytest.raises(ValueError, match="CUTEAFD_WIP_FITQ_DENSE_CODES"):
                wip.config_scopes(real_values)
            env.setenv("CUTEAFD_WIP_FITQ_DENSE_CODES", "fq4p5;fq5;fq5p5;fq6")
            fam_real, scopes_real = wip.config_scopes(real_values)
        assert fam_real == "nemochonk"
        assert scopes_real["CUTEAFD_WIP_FITQ_RAGGED"] == "nemochonk_flash"
        assert "nemochonk_flash:exl3-" in scopes_real["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"]
        assert "-fitq" in scopes_real["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"]


def test_nemochonk_nano_1660_fitq2_wip_and_release_scope(tmp_path: Path, monkeypatch) -> None:
    """#1698 / #1660: synthetic NemoChonk-Nano-95B FITQ 2.0 (mixed core fq4..fq6 + plain8,
    fq4p5/fq4 lm_head, SlotClass::X split-group routed experts fq1p5..fq4p5 <=3 codes/layer,
    bundled --mtp fq6 + --mtp-experts fq3, VISION=off) across 1xRTX+0 Sparks, 2xRTX+0 Sparks,
    and 1xRTX+2 Sparks through wip_aot_scopes and release-scope."""
    wip = _load_module("wip_aot_scopes_nano_1660", SCRIPT)
    release = _load_module("release_scope_nano_1660", ROOT / "scripts/build/release-scope.py")
    expected_pkg = f"nemochonk_nano:exl3-k{SLOT_X}-fitq"
    expected_mtp_pkg = f"nemochonk_nano:exl3-k{SLOT_M}-fitq"
    expected_coord_pkgs = f"{expected_mtp_pkg};{expected_pkg}"

    for head_code in ("fq4p5", "fq4"):
        snap = _write_fitq2_snapshot(
            tmp_path / f"nano-1660-{head_code}",
            family="nemochonk",
            variant="nano",
            routed_codes=("fq1p5", "fq2p5", "fq4p5"),
            mtp_code="fq6",
        )
        mf_path = snap / "fitq_manifest.json"
        manifest = json.loads(mf_path.read_text(encoding="utf-8"))
        tensors = manifest["tensors"]

        # Mixed core codes: fq4, fq4p5, fq5, fq5p5, fq6, plain8 (wo), and fq4p5 / fq4 lm_head.
        tensors["layers.0.attention.wq.weight"] = _fitq2_packed_record(
            "layers.0.attention.wq.weight", "fq4", [3072, 3072], 0, "core", "L0.in.core.k3072",
        )
        tensors["layers.0.attention.wk.weight"] = _fitq2_packed_record(
            "layers.0.attention.wk.weight", "fq4p5", [9216, 3072], 0, "core", "L0.in.core.k3072",
        )
        tensors["layers.0.attention.wv.weight"] = _fitq2_packed_record(
            "layers.0.attention.wv.weight", "fq5", [4608, 3072], 0, "core", "L0.in.core.k3072",
        )
        tensors["layers.0.attention.wo_gate.weight"] = _fitq2_packed_record(
            "layers.0.attention.wo_gate.weight", "fq5p5", [1536, 3072], 0, "core", "L0.in.core.k3072",
        )
        tensors["layers.0.attention.wo.weight"] = {
            "kind": "plain8",
            "shape": [3072, 1536],
            "layer": 0,
            "role": "core",
            "rot_in": 128,
            "rot_out": 128,
            "sign_in": "L0.in.core.k1536",
            "parts": {"u8": "wo.u8", "s_row": "wo.s_row", "out_signs": "wo.out_signs"},
        }
        tensors["output.weight"] = _fitq2_packed_record(
            "output.weight", head_code, [262144, 3072], -1, "head", "outer.in.core.k3072",
        )

        # Split-group routed experts (down != up) spanning all 8 #1660 codes with <= 3 codes per layer.
        for sub, codes in ((0, ("fq1p5", "fq1p75", "fq2")), (2, ("fq2p5", "fq3", "fq3p5")), (4, ("fq4", "fq4p5"))):
            for e, up_code in enumerate(codes):
                down_code = codes[(e + 1) % len(codes)]
                tensors[f"layers.{sub}.experts.{e}.w1.weight"] = _fitq2_packed_record(
                    f"layers.{sub}.experts.{e}.w1.weight", up_code, [4096, 768], sub, "expert", f"L{sub}.in.experts.k768",
                )
                tensors[f"layers.{sub}.experts.{e}.w2.weight"] = _fitq2_packed_record(
                    f"layers.{sub}.experts.{e}.w2.weight", down_code, [768, 4096], sub, "expert", f"L{sub}.in.experts.k4096",
                )

        # Bundled --mtp fq6 (envelope + DSA + shared + indexer + LatentMoE) and --mtp-experts fq3.
        tensors["mtp_linear.weight"] = _fitq2_packed_record(
            "mtp_linear.weight", "fq6", [3072, 6144], 6, "mtp", "L6.in.mtp.k6144",
        )
        for mtp_name, shape in (
            ("mtp_layers.0.attention.wq.weight", [4096, 3072]),
            ("mtp_layers.0.attention.wk.weight", [256, 3072]),
            ("mtp_layers.0.attention.wv.weight", [256, 3072]),
            ("mtp_layers.0.attention.wo.weight", [3072, 4096]),
            ("mtp_layers.0.attention.indexer.wk.weight", [128, 3072]),
            ("mtp_layers.0.attention.indexer.wq_b.weight", [512, 3072]),
            ("mtp_layers.0.shared_experts.w1.weight", [4096, 3072]),
            ("mtp_layers.0.shared_experts.w2.weight", [3072, 4096]),
            ("mtp_layers.0.routed_expert_down_proj.weight", [768, 3072]),
            ("mtp_layers.0.routed_expert_up_proj.weight", [3072, 768]),
        ):
            tensors[mtp_name] = _fitq2_packed_record(
                mtp_name, "fq6", shape, 6, "mtp", f"L6.in.mtp.k{shape[1]}",
            )
        tensors["mtp_layers.0.experts.0.w1.weight"] = _fitq2_packed_record(
            "mtp_layers.0.experts.0.w1.weight", "fq3", [4096, 768], 6, "mtp", "L6.in.mtp.k768",
        )
        tensors["mtp_layers.0.experts.0.w2.weight"] = _fitq2_packed_record(
            "mtp_layers.0.experts.0.w2.weight", "fq3", [768, 4096], 6, "mtp", "L6.in.mtp.k4096",
        )
        mf_path.write_text(json.dumps(manifest), encoding="utf-8")

        # 1. Fail closed when CUTEAFD_WIP_FITQ_DENSE_CODES omits the mixed core ladder.
        with monkeypatch.context() as env:
            env.delenv("CUTEAFD_WIP_FITQ_DENSE_CODES", raising=False)
            with pytest.raises(ValueError, match="CUTEAFD_WIP_FITQ_DENSE_CODES"):
                wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "0", "VISION": "off"})

            env.setenv("CUTEAFD_WIP_FITQ_DENSE_CODES", "fq4;fq4p5;fq5;fq5p5")
            for rtx_gpus, sparks in (("1", "0"), ("2", "0"), ("1", "2")):
                fam, scopes = wip.config_scopes({
                    "MODEL_ID": str(snap),
                    "RTX_GPUS": rtx_gpus,
                    "SPARK_COUNT": sparks,
                    "VISION": "off",
                })
                assert fam == "nemochonk"
                assert scopes["CUTEAFD_WIP_NEMOCHONK_AOT"] == "ON"
                assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_coord_pkgs
                assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == (expected_pkg if sparks != "0" else "")
                assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == (f"nemochonk_nano:fitq={sparks}" if sparks != "0" else "")
                assert not scopes.get("CUTEAFD_WIP_FITQ_RAGGED")

            _, off_scopes = wip.config_scopes({
                "MODEL_ID": str(snap),
                "RTX_GPUS": "1",
                "SPARK_COUNT": "0",
                "VISION": "off",
                "SPECULATOR": "off",
            })
            assert off_scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == expected_pkg

        # 2. release-scope.py derives requirements cleanly for 1xRTX (TP1), 2xRTX (TP2), and 1xRTX+2 Sparks.
        cfg_dir = tmp_path / f"cfgs-{head_code}"
        cfg_dir.mkdir()
        matrix_entries = []
        for name, rtx_gpus, sparks in (
            ("nano-1rtx", "1", "0"),
            ("nano-2rtx", "2", "0"),
            ("nano-1rtx-2spark", "1", "2"),
        ):
            cfg_path = cfg_dir / f"{name}.config"
            cfg_path.write_text(
                f"FAMILY=nemochonk\nMODEL_ID={snap}\nRTX_GPUS={rtx_gpus}\nSPARK_COUNT={sparks}\nVISION=off\n",
                encoding="utf-8",
            )
            matrix_entries.append({"name": name, "config": str(cfg_path), "set": {}})
        matrix_path = cfg_dir / "matrix.json"
        matrix_path.write_text(json.dumps({"entries": matrix_entries}), encoding="utf-8")

        reqs = {entry["name"]: entry for entry in release.requirements(ROOT, matrix_path, "all")}
        assert reqs["nano-1rtx"]["dual"] is False and reqs["nano-1rtx"]["spark_count"] == 0
        assert reqs["nano-2rtx"]["dual"] is True and reqs["nano-2rtx"]["spark_count"] == 0
        assert reqs["nano-1rtx-2spark"]["dual"] is False and reqs["nano-1rtx-2spark"]["spark_count"] == 2
        for name in ("nano-1rtx", "nano-2rtx", "nano-1rtx-2spark"):
            entry = reqs[name]
            assert entry["family"] == "nemochonk"
            assert entry["experts"] == [expected_mtp_pkg, expected_pkg]
            assert entry["spark_experts"] == ([expected_pkg] if name == "nano-1rtx-2spark" else [])
            assert set(entry["programs"]) == {"nemochonk", "dense_trellis_k6"}
            assert len(entry["fitq_dense_int8_decode"]["nemochonk"]["matrices"]) == 90
            assert len(entry["fitq_dense_int8_decode"]["nemochonk"]["stacks"]) == 8

        # Verify release-scope check_inventory enforces Nano narrow decode h4_m64/h4_m128 for Nano FITQ2 too!
        if head_code == "fq4p5":
            image = tmp_path / "nano-image"
            (image / "share").mkdir(parents=True)
            (image / "share/PROGRAMS.json").write_text(json.dumps({
                "families": {"dense_trellis_k6": {"fitq_abi": 1, "row_policies": []}},
                "programs": [
                    {"family": "nemochonk", "name": "nemochonk_stub", "geometry": {}},
                    {"family": "dense_trellis_k6", "name": "dense_trellis_k6_stub", "geometry": {}},
                ],
            }), encoding="utf-8")
            with monkeypatch.context() as patch:
                patch.setattr(release, "check_default_fitq_dense_a8_decode", lambda *a, **k: None)
                with pytest.raises(ValueError, match="NemoChonk Nano narrow decode at m64 or m128"):
                    release.check_inventory(image, "coordinator", [reqs["nano-2rtx"]], symbols=set())
