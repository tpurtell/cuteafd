"""CPU-only contract tests for NemoChonk ungated clamped_relu2 FITQ 2.0 AOT (#993 Phase 3).

Covers wip_aot_scopes.py NemoChonk Flash & Nano FITQ 2.0 Format 3 scope derivation
(`layers.{sub}.experts.{e}.w{1,2}`, `CUTEAFD_WIP_NEMOCHONK_AOT=ON`,
even Spark counts admitted / uneven refused, official
MXFP4 checkpoints unchanged, zero collateral drift on non-NemoChonk scopes), and the MCQ FITQ 2.0 shapes.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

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
) -> Path:
    fixtures = _load("fitq_wip_fixtures", ROOT / "scripts/tests/test_wip_aot_scopes.py")
    return fixtures._write_fitq2_snapshot(
        root, family="nemochonk", variant=variant, routed_codes=("fq2p5", "fq3p5"),
    )


def test_wip_aot_scopes_nemochonk_flash_and_nano_fitq2_format3(tmp_path: Path) -> None:
    wip = _load("nemochonk_fitq2_wip_scopes", ROOT / "scripts/lib/wip_aot_scopes.py")
    assert wip.PROGRAM_SWITCHES["nemochonk"] == "NEMOCHONK"

    for variant, geom, sample_tps in (
        ("flash", "nemochonk_flash", ("2", "3", "5", "6", "7")),
        ("nano", "nemochonk_nano", ("4", "3", "5", "6", "7")),
    ):
        snap = _make_nemochonk_fitq2_snapshot(tmp_path / f"ckpt-{variant}", variant=variant)
        for tp in sample_tps:
            family, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": tp})
            assert family == "nemochonk"
            assert scopes["CUTEAFD_WIP_NEMOCHONK_AOT"] == "ON"
            assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == f"{geom}:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"
            assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == f"{geom}:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"
            assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == f"{geom}:fitq={tp}"
            layouts = wip.exl3_spark_layouts(f"{geom}:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq", int(tp))
            assert layouts == [f"tp{tp}-rank{r}/m1" for r in range(int(tp))]

        # 0-Spark local RTX layout emits coordinator package only.
        _, local_scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "2", "SPARK_COUNT": "0"})
        assert local_scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == f"{geom}:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"
        assert local_scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == ""
        assert local_scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == ""

        # Out-of-range Spark counts fail closed.
        with pytest.raises(ValueError, match="invalid Spark TP"):
            wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": "9"})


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


def test_wip_aot_scopes_nemochonk_rejects_unsupported_expert_hidden_dim_and_falls_back_when_missing(
    tmp_path: Path,
) -> None:
    wip = _load("nemochonk_fitq2_wip_scopes_width", ROOT / "scripts/lib/wip_aot_scopes.py")

    # Explicit unsupported moe.expert_hidden_dim must fail closed even when the checkpoint
    # name contains "nano" (never silently fall back to the 4096-wide Nano package).
    for bad_width in (5120, 0, False, "4096"):
        bad_snap = _make_nemochonk_fitq2_snapshot(
            tmp_path / f"nemochonk-nano-bad-{bad_width}", variant="nano"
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
            )
            cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
            if mode == "omitted":
                cfg["moe"].pop("expert_hidden_dim")
            else:
                cfg["moe"]["expert_hidden_dim"] = None
            (snap / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
            fam, scopes = wip.config_scopes({"MODEL_ID": str(snap), "RTX_GPUS": "1", "SPARK_COUNT": tp})
            assert fam == "nemochonk"
            assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == f"{expected_geom}:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"
            assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == f"{expected_geom}:fitq={tp}"

    # Missing moe.expert_hidden_dim without nano/flash in the slug still fails closed.
    ambiguous = _make_nemochonk_fitq2_snapshot(tmp_path / "nemochonk-unknown-ckpt", variant="nano")
    cfg = json.loads((ambiguous / "config.json").read_text(encoding="utf-8"))
    cfg["moe"].pop("expert_hidden_dim")
    (ambiguous / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot derive NemoChonk geometry"):
        wip.config_scopes({"MODEL_ID": str(ambiguous), "RTX_GPUS": "1", "SPARK_COUNT": "2"})


def _import_mcq_fitq2(monkeypatch: pytest.MonkeyPatch):
    """Import ``quantization.mcq.fitq2`` on pure CPU even without optional container-only xxhash."""
    if "xxhash" not in sys.modules:
        try:
            import xxhash  # noqa: F401
        except ModuleNotFoundError:
            monkeypatch.setitem(sys.modules, "xxhash", ModuleType("xxhash"))
    monkeypatch.syspath_prepend(str(ROOT))
    import importlib
    return importlib.import_module("quantization.mcq.fitq2")


def test_nemochonk_fitq2_native_dense_core_shapes_and_rotation_128(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Lockstep verification between MCQ FITQ 2.0 constants and dense-trellis AOT shapes (#993 / #1030).

    Covers single `fq6`/`plain8` core (no MC views), `rot_in = rot_out = 128`, normative
    `fq2p5`/`fq3p5`/`fq6` code constants, and full Nano + Flash TP1 & TP2 keep-list shape coverage.
    """
    mcq_fitq2 = _import_mcq_fitq2(monkeypatch)

    assert mcq_fitq2.ROTATION == 128
    assert mcq_fitq2.A8_BLOCK == 128
    assert mcq_fitq2.DEFAULT_CORE_CODE == "fq6"
    # The shared MCQ table is broader than NemoChonk's fq6/plain8 export bank.
    assert mcq_fitq2.CORE_CODES == {
        "fq4p5": 4.5,
        "fq5": 5,
        "fq5p5": 5.5,
        "fq6": 6,
        "plain8": 8,
    }
    assert mcq_fitq2.TILE_ORDER == "input_major"
    assert mcq_fitq2.ADDENDUM_SCHEMA == "cuteafd-fitq-v1"
    assert mcq_fitq2.QUANTIZATION_CONFIG == {
        "quant_method": "fitq",
        "version": "2.0-dev",
        "tile_order": "input_major",
        "manifest": "fitq_manifest.json",
    }
    # Bit-exact lockstep with rust/crates/cuteafd-loader-io/src/formats/fitq2/mod.rs::code().
    assert (mcq_fitq2.CODES["fq2p5"]["words"], mcq_fitq2.CODES["fq2p5"]["unit_bits"]) == (20, 0x3E05617A)
    assert (mcq_fitq2.CODES["fq3p5"]["words"], mcq_fitq2.CODES["fq3p5"]["unit_bits"]) == (28, 0x3E14F4B8)
    assert (mcq_fitq2.CODES["fq6"]["words"], mcq_fitq2.CODES["fq6"]["unit_bits"]) == (48, 0x3D116618)

    pinned = ModuleType("_pinned_sparkinfer")
    pinned.REVISION = "246f3646234f"
    pinned.SOURCE = str(ROOT / "third_party/sparkinfer")
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)
    dense_aot = _load(
        "nemochonk_fitq2_dense_trellis_aot",
        ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py",
    )
    shapes = dense_aot.shapes_for(("nemochonk",))
    keys = {(item[1], item[2], item[3], item[4] if len(item) > 4 else 6) for item in shapes}

    # Every NemoChonk shape must satisfy FITQ 2.0 128x128 rotation alignment (no wide 256/512 rotation).
    for item in dense_aot.NEMOCHONK_SHAPES:
        name, k, n, side = item[:4]
        assert k % 128 == 0 and n % 128 == 0, f"{name}: ({k}, {n}) breaks FITQ 2.0 rot_in=rot_out=128"
        expected_out = "f32" if "lm_head" in name else "bf16"
        assert dense_aot.output_dtype(k, n, side) == expected_out, name

    # Every Nano & Flash TP1/TP2 compact core keep-list projection must be covered at both
    # fq6 (bits=6) and plain8 (bits=8).
    required_geoms = {
        # Flash TP1 & TP2 (dim=5632, dense=22528, shared=7168, dsa_q=8192, dsa_kv=256,
        # gdp q=5120 k=15360 v=7680 out=2560, vocab=262144)
        (5632, 5120, 1), (5632, 2560, 1), (5632, 15360, 1), (5632, 7680, 1),
        (5632, 3840, 1), (5632, 1280, 1), (2560, 5632, 1), (1280, 5632, 2),
        (5632, 8192, 1), (5632, 256, 1), (8192, 5632, 1),
        (11264, 5632, 1),  # whole MTP envelope, independent of TP2 dense down
        (5632, 128, 1), (5632, 1024, 1), (5632, 1536, 1), (1536, 5632, 1),  # MTP indexer & LatentMoE (#1629)
        (5632, 22528, 1), (5632, 11264, 1), (22528, 5632, 1), (11264, 5632, 2),
        (5632, 7168, 1), (5632, 3584, 1), (7168, 5632, 1), (3584, 5632, 2),
        (5632, 262144, 1), (5632, 131072, 1),
        # Nano TP1 & TP2 (dim=3072, dense=12288, shared=4096, dsa_q=4096, dsa_kv=256,
        # gdp q=3072 k=9216 v=4608 out=1536, vocab=262144)
        (3072, 3072, 1), (3072, 1536, 1), (3072, 9216, 1), (3072, 4608, 1),
        (3072, 2304, 1), (3072, 768, 1), (1536, 3072, 1), (768, 3072, 2),
        (3072, 4096, 1), (3072, 256, 1), (4096, 3072, 1),
        (6144, 3072, 1),  # whole MTP envelope
        (3072, 128, 1), (3072, 512, 1), (3072, 768, 1), (768, 3072, 1),  # MTP indexer & LatentMoE (#1698)
        (3072, 12288, 1), (3072, 6144, 1), (12288, 3072, 1), (6144, 3072, 2),
        (3072, 2048, 1), (2048, 3072, 2), (3072, 262144, 1), (3072, 131072, 1),
    }
    for bits in (6, 8):
        missing = {(k, n, s, bits) for (k, n, s) in required_geoms} - keys
        assert not missing, f"missing NemoChonk FITQ 2.0 core shapes for bits={bits}: {sorted(missing)}"


def test_nemochonk_fitq2_native_plan_128_rotation_and_ungated_routed_pairs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify MCQ FITQ 2.0 Plan enforces 128-wide rotation, single fq6/plain8 core, and ungated w1/w2."""
    mcq_fitq2 = _import_mcq_fitq2(monkeypatch)

    names = {"embedding": "tok_embeddings", "experts": "experts", "head": "output", "layers": "layers"}
    items = [
        mcq_fitq2.Exact("tok_embeddings.weight", "BF16", (256, 256), unit="embed", layer=-1),
        mcq_fitq2.Linear("layers.0.attention.wq.weight", "fq6", (256, 256), unit="layer-00", layer=0, stack="core", role="wq"),
        mcq_fitq2.Linear("layers.0.shared_experts.w1.weight", "fq6", (512, 256), unit="layer-00", layer=0, stack="core", role="shared_w1"),
        mcq_fitq2.Linear("layers.0.shared_experts.w2.weight", "fq6", (256, 512), unit="layer-00", layer=0, stack="core", role="shared_w2"),
        mcq_fitq2.Linear("layers.0.experts.0.w1.weight", "fq2p5", (512, 256), unit="layer-00", layer=0, stack="experts", role="expert_w1"),
        mcq_fitq2.Linear("layers.0.experts.0.w2.weight", "fq2p5", (256, 512), unit="layer-00", layer=0, stack="experts", role="expert_w2"),
        mcq_fitq2.Linear("layers.0.experts.1.w1.weight", "fq3p5", (512, 256), unit="layer-00", layer=0, stack="experts", role="expert_w1"),
        mcq_fitq2.Linear("layers.0.experts.1.w2.weight", "fq3p5", (256, 512), unit="layer-00", layer=0, stack="experts", role="expert_w2"),
        mcq_fitq2.Linear("output.weight", "fq6", (256, 256), unit="head", layer=-1, stack="core", role="head"),
    ]
    plan = mcq_fitq2.Plan(items, names=names, model_type="nemochonk")

    sign_records = [r for r in plan.records.values() if r["kind"] == "signs"]
    assert sign_records and all(r["block"] == 128 for r in sign_records)

    for rec_name, rec in plan.records.items():
        if rec["kind"] in ("packed", "plain8"):
            sign_rec = plan.records[rec["sign_in"]]
            assert sign_rec["kind"] == "signs" and sign_rec["block"] == 128
            assert sign_rec["n"] == rec["shape"][1], rec_name

    # FP32 s_row (4 bytes) and input-major U32 streams layout for every packed matrix.
    for field, (suffix, dtype, _shape_fn) in mcq_fitq2.PARTS["packed"].items():
        if field == "s_row":
            assert dtype == "F32" and suffix == ".s_row"
        elif field == "streams":
            assert dtype == "U32" and suffix == ".streams"
        elif field == "out_signs":
            assert dtype == "U32" and suffix == ".out_signs"

    # Non-128-aligned matrix shapes fail closed immediately.
    with pytest.raises(ValueError, match="multiples of 128"):
        mcq_fitq2.check_matrix("layers.0.experts.0.w1.weight", (320, 256))


def test_nemochonk_nano_and_flash_tp1_tp2_dense_and_mtp_shapes_lockstep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1698: exhaustive contract checking EVERY Nano & Flash TP1 and TP2 trunk + quantized MTP
    projection geometry against NEMOCHONK_SHAPES, #1660 dense codes (fq4..fq6 + plain8), and a8_decode."""
    from unittest.mock import MagicMock

    pinned = ModuleType("_pinned_sparkinfer")
    pinned.REVISION = "246f3646234f"
    pinned.SOURCE = str(ROOT / "third_party/sparkinfer")
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)
    sys.path.insert(0, str(ROOT / "scripts/lib"))
    from capability_stub import capability_stub
    caps = capability_stub(
        supports_dense_fitq=True,
        supports_dense_fitq_q4k6=True,
        supports_fused_fitq=True,
        supports_fitq_a8=True,
        supports_fitq_a8_decode=True,
    )
    caps.require_fitq_a8_decode = lambda: None
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)
    for mod_name in ("trellis_linear", "trellis_transform"):
        monkeypatch.setitem(sys.modules, f"b12x.integration.cuteafd.{mod_name}", MagicMock())

    dense_aot = _load(
        "nemochonk_1698_dense_lockstep",
        ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py",
    )

    variants = (
        # (name, dim, gdp_heads, dsa_q_heads, idx_heads, latent, dense_inter, shared_inter, vocab)
        ("nano", 3072, 24, 16, 4, 768, 12288, 4096, 262144),
        ("flash", 5632, 40, 32, 8, 1536, 22528, 7168, 262144),
    )
    required_body: set[tuple[int, int, int]] = set()
    required_heads: set[tuple[int, int, int]] = set()
    for _, dim, gdp_heads, dsa_q_heads, idx_heads, latent, dense_inter, shared_inter, vocab in variants:
        gdp_q = gdp_heads * 128
        gdp_k = gdp_heads * 3 * 128
        gdp_v = gdp_heads * 3 * 64
        gdp_o = gdp_heads * 64
        dsa_q = dsa_q_heads * 256
        dsa_kv = 256
        idx_k = 128
        idx_q = idx_heads * 128
        for ranks in (1, 2):
            # GDP: output-split wq/wk/wv/wo_gate, input-split wo.
            required_body.update({
                (dim, gdp_q // ranks, 1),
                (dim, gdp_k // ranks, 1),
                (dim, gdp_v // ranks, 1),
                (dim, gdp_o // ranks, 1),
                (gdp_o // ranks, dim, ranks),
            })
            # DSA: whole on owning GPU even on TP2.
            required_body.update({(dim, dsa_q, 1), (dim, dsa_kv, 1), (dsa_q, dim, 1)})
            # Dense FFN & Shared Experts: output-split w1, input-split w2.
            required_body.update({
                (dim, dense_inter // ranks, 1),
                (dense_inter // ranks, dim, ranks),
                (dim, shared_inter // ranks, 1),
                (shared_inter // ranks, dim, ranks),
            })
            # LM Head: output-split on TP2, F32 output.
            required_heads.add((dim, vocab // ranks, 1))
            # Bundled quantized MTP: always whole (side=1) on head_rank, including indexer + LatentMoE.
            required_body.update({
                (2 * dim, dim, 1),      # mtp_linear
                (dim, dsa_q, 1),        # mtp_layers.0.attention.wq
                (dim, dsa_kv, 1),       # mtp_layers.0.attention.{wk,wv}
                (dsa_q, dim, 1),        # mtp_layers.0.attention.wo
                (dim, shared_inter, 1), # mtp_layers.0.shared_experts.w1
                (shared_inter, dim, 1), # mtp_layers.0.shared_experts.w2
                (dim, idx_k, 1),        # mtp_layers.0.attention.indexer.wk
                (dim, idx_q, 1),        # mtp_layers.0.attention.indexer.wq_b
                (dim, latent, 1),       # mtp_layers.0.routed_expert_down_proj
                (latent, dim, 1),       # mtp_layers.0.routed_expert_up_proj
            })

    header = {"row_policies": dense_aot.row_policies(("nemochonk",))}
    work = []
    # #1660 dense core & LM-head code ladder: fq4, fq4p5, fq5, fq5p5 plus built-in fq6 & plain8.
    extra_codes = ("fq4", "fq4p5", "fq5", "fq5p5")
    dense_aot.add_fitq_extra_codes(work, header, ("nemochonk",), extra_codes)
    dense_aot.add_fitq_a8_decode(work, header, ("nemochonk",), a8_families=("nemochonk",), live_families=())

    expected_books = {
        "fitq_q4k6",
        "fitq_plain8",
        *(dense_aot.FITQ_EXTRA_CODES[c][0] for c in extra_codes),
    }
    by_geom_book = {
        (row["input_features"], row["output_features"], row["sharded_side"], row["codebook"]): row
        for row in header["row_policies"]
        if row["codebook"] in expected_books
    }
    for book in expected_books:
        for geom in required_body:
            row = by_geom_book.get((*geom, book))
            assert row is not None, f"missing NemoChonk body row_policy for {geom} {book}"
            assert row["output_program"].endswith("_bf16"), (geom, book, row)
            assert "a8_program" in row, (geom, book, row)
            assert "a8_decode_program" in row and "a8_decode_input" in row, (geom, book, row)
        for geom in required_heads:
            row = by_geom_book.get((*geom, book))
            assert row is not None, f"missing NemoChonk head row_policy for {geom} {book}"
            assert row["output_program"].endswith("_f32"), (geom, book, row)
            assert "a8_program" not in row and "a8_decode_program" not in row, (geom, book, row)
