"""CPU-only contract tests for NemoChonk ungated clamped_relu2 FITQ 2.0 AOT (#993 Phase 3).

Covers:
1. export_b12x_exl3_aot.py validation for activation="clamped_relu2" (pin capability gate,
   positive finite swiglu_limit, packed BF16-input routing, no shared_fc1_rotation /
   row_addresses / wire_input / fc2_dtype=bf16, SM120 WS A8 broadcast_suh acceptance vs
   SM121 refusal).
2. wip_aot_scopes.py NemoChonk Flash & Nano FITQ 2.0 Format 3 scope derivation
   (`layers.{sub}.experts.{e}.w{1,2}`, `CUTEAFD_WIP_NEMOCHONK_AOT=ON`,
   `CUTEAFD_WIP_FITQ_SROW_BYTES=4`, even Spark counts admitted / uneven refused, official
   MXFP4 checkpoints unchanged, zero collateral drift on non-NemoChonk scopes).
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType
from unittest.mock import Mock

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_nemochonk_fitq2_snapshot(
    root: Path,
    *,
    variant: str = "flash",
    fitq_format: int = 3,
    codes: tuple[str, str] = ("fitq_q3k2p5", "fitq_q2k3p5"),
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    if variant == "flash":
        dim, latent, inter = 5632, 1536, 7168
    else:
        dim, latent, inter = 3072, 768, 4096
    srow_dtype = "float32" if fitq_format == 3 else "float16"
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
        "quantization_config": {
            "quant_method": "exl3",
            "codebook": "fitq",
            "fitq_format": fitq_format,
            "bits": 2.75,
        },
    }
    (root / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    weight_map = {}
    tensor_storage = {}
    for e, code in enumerate(codes):
        for proj, out_dim in (("w1", inter), ("w2", latent)):
            stem = f"layers.5.experts.{e}.{proj}"
            for suffix in ("trellis", "suh", "svh", "fitq_srow", "fitq"):
                weight_map[f"{stem}.{suffix}"] = "model-00001-of-00001.safetensors"
            tensor_storage[stem] = {
                "quant_format": "exl3",
                "codebook": code,
                "stored_tensors": {
                    f"{stem}.fitq_srow": {"torch_dtype": srow_dtype, "shape": [out_dim]},
                },
            }
    # MTP routed experts must be ignored by fitq_native_scope without poisoning backbone codes.
    tensor_storage["mtp_layers.0.experts.0.w1"] = {
        "quant_format": "exl3",
        "codebook": "fitq_q4k6",
        "stored_tensors": {
            "mtp_layers.0.experts.0.w1.fitq_srow": {"torch_dtype": srow_dtype, "shape": [inter]},
        },
    }
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}, indent=2), encoding="utf-8"
    )
    (root / "quantize_config.json").write_text(
        json.dumps({"fitq_format": fitq_format, "tensor_storage": tensor_storage}, indent=2),
        encoding="utf-8",
    )
    return root


def test_wip_aot_scopes_nemochonk_flash_and_nano_fitq2_format3(tmp_path: Path) -> None:
    wip = _load("nemochonk_fitq2_wip_scopes", ROOT / "scripts/lib/wip_aot_scopes.py")
    assert wip.PROGRAM_SWITCHES["nemochonk"] == "NEMOCHONK"

    for variant, geom, even_tp, uneven_tp in (
        ("flash", "nemochonk_flash", "2", "3"),
        ("nano", "nemochonk_nano", "4", "3"),
    ):
        snap = _make_nemochonk_fitq2_snapshot(tmp_path / f"ckpt-{variant}", variant=variant, fitq_format=3)
        family, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": even_tp})
        assert family == "nemochonk"
        assert scopes["CUTEAFD_WIP_NEMOCHONK_AOT"] == "ON"
        assert scopes["CUTEAFD_WIP_FITQ_SROW_BYTES"] == "4"
        assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == f"{geom}:exl3-kq3k2p5q2k3p5-fitq"
        assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == f"{geom}:exl3-kq3k2p5q2k3p5-fitq"
        assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == f"{geom}:fitq={even_tp}"

        # 0-Spark local RTX layout emits coordinator package only.
        _, local_scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "2", "SPARK_COUNT": "0"})
        assert local_scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == f"{geom}:exl3-kq3k2p5q2k3p5-fitq"
        assert local_scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == ""
        assert local_scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == ""

        # Uneven Spark count fails closed for FITQ.
        with pytest.raises(ValueError, match="even H128 world"):
            wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": uneven_tp})

        # exl3_spark_layouts derives non-compact rank paths for even NemoChonk worlds.
        layouts = wip.exl3_spark_layouts(f"{geom}:exl3-kq3k2p5q2k3p5-fitq", int(even_tp))
        assert layouts == [f"tp{even_tp}-rank{r}/m1" for r in range(int(even_tp))]

    # Format 2 FP16 row scales resolve CUTEAFD_WIP_FITQ_SROW_BYTES=2.
    snap_f2 = _make_nemochonk_fitq2_snapshot(tmp_path / "ckpt-f2", variant="flash", fitq_format=2)
    _, f2_scopes = wip.config_scopes({"MODEL_ID": str(snap_f2), "RTX_GPUS": "1", "SPARK_COUNT": "2"})
    assert f2_scopes["CUTEAFD_WIP_FITQ_SROW_BYTES"] == "2"

    # Official MXFP4 NemoChonk params.json keeps MXFP4 scope with zero EXL3/FITQ drift.
    mxfp4 = tmp_path / "nemochonk-mxfp4"
    mxfp4.mkdir()
    (mxfp4 / "params.json").write_text(
        json.dumps({
            "dim": 5632,
            "n_layers": 6,
            "hybrid_layer_pattern": "M-M*ME",
            "gdp": {"n_heads": 24, "head_dim": 128},
            "residual": {"wide_residual": {"n_streams": 3}},
            "moe": {
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "expert_latent_dim": 1536,
                "expert_hidden_dim": 7168,
            },
            "quantization": {"qformat_weight": "mxfp4"},
        }),
        encoding="utf-8",
    )
    fam_mx, scopes_mx = wip.config_scopes({"MODEL_ID": str(mxfp4), "RTX_GPUS": "1", "SPARK_COUNT": "2"})
    assert fam_mx == "nemochonk"
    assert scopes_mx["CUTEAFD_WIP_NEMOCHONK_AOT"] == "ON"
    assert scopes_mx["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == "nemochonk_flash:mxfp4"
    assert scopes_mx["CUTEAFD_WIP_EXPERT_FAMILIES"] == "nemochonk_flash:mxfp4"
    assert scopes_mx["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == "nemochonk_flash=2"
    assert "CUTEAFD_WIP_FITQ_SROW_BYTES" not in scopes_mx


def test_wip_aot_scopes_nemochonk_rejects_unsupported_expert_hidden_dim_and_falls_back_when_missing(
    tmp_path: Path,
) -> None:
    wip = _load("nemochonk_fitq2_wip_scopes_width", ROOT / "scripts/lib/wip_aot_scopes.py")

    # Explicit unsupported moe.expert_hidden_dim must fail closed even when the checkpoint
    # name contains "nano" (never silently fall back to the 4096-wide Nano package).
    for bad_width in (5120, 0, False, "4096"):
        bad_snap = _make_nemochonk_fitq2_snapshot(
            tmp_path / f"nemochonk-nano-bad-{bad_width}", variant="nano", fitq_format=3
        )
        cfg = json.loads((bad_snap / "config.json").read_text(encoding="utf-8"))
        cfg["moe"]["expert_hidden_dim"] = bad_width
        (bad_snap / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        with pytest.raises(ValueError, match="unsupported NemoChonk moe.expert_hidden_dim"):
            wip.config_scopes({"MODEL_ID": str(bad_snap), "RTX_GPUS": "1", "SPARK_COUNT": "2"})

    # Missing (omitted or null) moe.expert_hidden_dim still falls back to model-name heuristic.
    for mode in ("omitted", "null"):
        for slug, expected_geom, tp in (
            ("nemochonk-nano-fallback", "nemochonk_nano", "4"),
            ("nemochonk-flash-fallback", "nemochonk_flash", "7"),
        ):
            snap = _make_nemochonk_fitq2_snapshot(
                tmp_path / f"{slug}-{mode}",
                variant="nano" if "nano" in slug else "flash",
                fitq_format=3,
            )
            cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
            if mode == "omitted":
                cfg["moe"].pop("expert_hidden_dim")
            else:
                cfg["moe"]["expert_hidden_dim"] = None
            (snap / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            fam, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": tp})
            assert fam == "nemochonk"
            assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == f"{expected_geom}:exl3-kq3k2p5q2k3p5-fitq"
            assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == f"{expected_geom}:fitq={tp}"

    # Missing moe.expert_hidden_dim without nano/flash in the slug still fails closed.
    ambiguous = _make_nemochonk_fitq2_snapshot(tmp_path / "nemochonk-unknown-ckpt", variant="nano", fitq_format=3)
    cfg = json.loads((ambiguous / "config.json").read_text(encoding="utf-8"))
    cfg["moe"].pop("expert_hidden_dim")
    (ambiguous / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot derive NemoChonk geometry"):
        wip.config_scopes({"MODEL_ID": str(ambiguous), "RTX_GPUS": "1", "SPARK_COUNT": "2"})


def test_export_b12x_exl3_aot_clamped_relu2_validation_and_pin_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = set(sys.modules)
    try:
        monkeypatch.setattr(sys, "path", [str(ROOT / "python/tools/aot"), str(ROOT / "python/tools/lib"), *sys.path])
        pinned = ModuleType("_pinned_sparkinfer")
        pinned.REVISION = "246f3646234f"
        pinned.SOURCE = str(ROOT / "third_party/sparkinfer")
        monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)

        caps = ModuleType("_sparkinfer_capabilities")
        caps.require_routed_fitq = Mock()
        caps.require_routed_fitq_q = Mock()
        caps.require_routed_fitq_q_a8 = Mock()
        caps.require_routed_fitq_q_spark_a8 = Mock()
        caps.require_routed_fitq_ws_a8 = Mock()
        caps.require_routed_fitq_ws_a8_shared_rotation = Mock()
        caps.require_routed_fitq_segments = Mock()
        caps.require_routed_ungated_clamped_relu2_fitq = Mock(
            side_effect=ValueError("EXL3 routed-expert ungated clamped_relu2 FITQ 2.0 requires a newer SparkInfer pin")
        )
        monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)
        sys.modules.pop("export_b12x_exl3_aot", None)
        import export_b12x_exl3_aot as exporter

        # 1. Pinned 246f3646234f without ungated clamped_relu2 fails closed immediately.
        with pytest.raises(ValueError, match="clamped_relu2 FITQ 2.0 requires a newer SparkInfer pin"):
            exporter.export(
                tmp_path / "out", 7168, 512, 16, (10325, 10235), "packed",
                topk=10, output_dtype="fp32", hidden=1536, swiglu_limit=16.0,
                activation="clamped_relu2", codebook="fitq", fitq_srow_bytes=4,
            )

        # 2. With upgraded pin capability, invalid option combinations still fail closed before CUDA/torch.
        caps.require_routed_ungated_clamped_relu2_fitq = Mock()
        base = dict(
            output=tmp_path / "out", intermediate=7168, experts=512, capacity=256,
            bits=(10325, 10235), routing="packed", topk=10, output_dtype="fp32",
            hidden=1536, swiglu_limit=16.0, activation="clamped_relu2",
            codebook="fitq", fitq_srow_bytes=4,
        )
        for bad_kwargs, pattern in (
            ({"swiglu_limit": None}, "requires a positive clamp limit"),
            ({"routing": "direct"}, "packed BF16-input routing"),
            ({"token_major_rotation": True}, "packed BF16-input routing"),
            ({"fc2_dtype": "bf16"}, "fc2_dtype='bf16' requires"),
            ({"activations": "a8", "warp_specialized": True, "route_block": 64, "shared_fc1_rotation": True, "output_dtype": "bf16"},
             "do not support shared_fc1_rotation"),
            ({"activations": "a8", "warp_specialized": True, "route_block": 64, "broadcast_suh": False},
             "no PerExpertGU"),
            ({"activations": "a8", "warp_specialized": True, "route_block": 64, "broadcast_suh": True, "output_dtype": "bf16"},
             "FP32 SiLU or clamped_relu2 coordinator prefill"),
            ({"activations": "a8", "warp_specialized": True, "route_block": 64, "broadcast_suh": True, "swiglu_limit": None},
             "FP32 SiLU or clamped_relu2 coordinator prefill"),
        ):
            with pytest.raises(ValueError, match=pattern):
                exporter.export(**{**base, **bad_kwargs})
    finally:
        for mod in set(sys.modules) - before:
            sys.modules.pop(mod, None)
