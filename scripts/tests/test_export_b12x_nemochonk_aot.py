"""CPU-only + live SparkInfer offline AOT contract tests for Mistral 5 NemoChonk (#972).

Covers:
1. Pure-Python Nano/Flash TP1/TP2 program inventories, determinism, m64/m128 + ``_live``
   twins, Ask #301 Nano-only ``fp8-compact`` gating, and fail-closed validation.
2. ``python/tools/aot/live_programs/nemochonk.py`` namespace discovery, exact twin parity
   (including ``max_rows=128`` on live ``router``/``dense_mxfp8``/``dense_mxfp8_quant``),
   SM120-only scoping, idempotence, and opt-in non-regression on other families.
3. Stubbed factory dispatch across all 21 ``op`` builders (zero torch/CUDA required).
4. Cross-language lockstep verification against ``rust/crates/cuteafd-ffi/src/nemochonk.rs``.
5. Live offline SparkInfer SM120 AOT compile + C-header + operand/scalar/scratch/geometry
   parity test across all 22 unique ``compile_*_aot`` builders (cleanly skipped when the
   pinned SparkInfer checkout does not yet ship ``nemochonk_{gdp,router,attn}``).
"""

from __future__ import annotations

from functools import partial
import json
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT_DIR = ROOT / "python" / "tools" / "aot"
EXPORTER_PATH = AOT_DIR / "export_b12x_nemochonk_aot.py"
RUST_FFI_PATH = ROOT / "rust" / "crates" / "cuteafd-ffi" / "src" / "nemochonk.rs"

if str(AOT_DIR) not in sys.path:
    sys.path.insert(0, str(AOT_DIR))

import export_b12x_nemochonk_aot as exporter  # noqa: E402
import live_programs  # noqa: E402
import live_programs.nemochonk as live_nemochonk  # noqa: E402


def _context(geometries: tuple[str, ...], *, minor: int = 0) -> live_programs.LiveExportContext:
    return live_programs.LiveExportContext(
        geometries=geometries,
        decode_rows=64,
        prefill_rows=4096,
        max_context=1_048_576,
        context_split="off",
        kv_caches={},
        dense_families=(),
        glmf_wide_decode_rows=128,
        geometry_context=lambda _name, context: context,
        page_rows=64,
        args=None,
        props=SimpleNamespace(major=12, minor=minor),
    )


# ---------------------------------------------------------------------------
# 1. Pure-Python inventory, determinism, Ask #301 gating, and CLI contracts
# ---------------------------------------------------------------------------


def test_nemochonk_inventory_counts_dedup_and_name_bounds():
    expected_counts = [
        (("nano",), "original", 104),
        (("nano",), "all", 146),
        (("nano2",), "original", 122),
        (("nano2",), "all", 168),
        (("flash",), "original", 108),
        (("flash",), "all", 108),
        (("flash2",), "original", 134),
        (("flash2",), "all", 134),
        (exporter.SUPPORTED_GEOMETRIES, "all", 328),
    ]
    for geoms, view, want in expected_counts:
        plan = exporter.plan_programs(geometries=geoms, core_view=view)
        names = [d.name for d in plan]
        assert len(names) == want, (geoms, view, len(names))
        assert names == sorted(set(names)), "inventory must be sorted and unique"
        for name in names:
            assert re.fullmatch(r"[a-z0-9_]+", name), name
            assert len(name) < exporter.PROGRAM_NAME_MAX, name
            assert name.startswith("nemochonk_"), name
            assert "moe_expert" not in name and "mxfp4" not in name, (
                "routed MXFP4 MoE experts belong to package_fp8_moe_aot.py (#965)"
            )


def test_nemochonk_inventory_is_order_independent_and_deterministic():
    a = [
        d.name
        for d in exporter.plan_programs(
            geometries=("nano", "flash", "nano2", "flash2"),
            kv_formats=("bf16", "fp8"),
            core_view="all",
            decode_rows=(64, 128),
        )
    ]
    b = [
        d.name
        for d in exporter.plan_programs(
            geometries=("flash2", "nano", "flash", "nano2"),
            kv_formats=("fp8", "bf16"),
            core_view="all",
            decode_rows=(128, 64),
        )
    ]
    c = [
        d.name
        for d in exporter.plan_programs(
            geometries="all",
            kv_formats="all",
            core_view="all",
            decode_rows="128,64",
        )
    ]
    assert a == b == c


def test_nemochonk_covers_all_required_subsystems_capacities_and_exact_only_rules():
    plan = exporter.plan_programs(
        geometries=exporter.SUPPORTED_GEOMETRIES,
        kv_formats=("bf16", "fp8"),
        core_view="all",
        decode_rows=(64, 128),
        include_live=True,
        include_projections=True,
        include_gdp_full=True,
        include_dense_mqa=True,
    )
    by_name = {d.name: d for d in plan}
    names = set(by_name)

    # All 21 ops are represented.
    expected_ops = {
        "gdp_core",
        "gdp_full",
        "gdp_commit",
        "wide_residual_write",
        "wide_residual_read_norm",
        "wide_residual_write_read_norm",
        "add_rmsnorm",
        "layernorm_bf16",
        "index_q_quant",
        "index_k_write",
        "index_topk",
        "kv_cache_write",
        "sparse_mqa",
        "router",
        "rmsnorm",
        "expert_input_quant",
        "clamped_relu2",
        "bf16_projection",
        "bf16_pair",
        "dense_mxfp8",
        "dense_mxfp8_quant",
        "f32_narrow_pack",
    }
    assert {d.op for d in plan} == expected_ops

    # Spot-check critical symbols across Nano/Flash TP1/TP2.
    required = {
        # GDP core + commit + full (Nano H=24/12, Flash H=40/20)
        "nemochonk_nano_gdp_core_h24_m64",
        "nemochonk_nano_gdp_core_h24_m64_live",
        "nemochonk_nano_gdp_core_h24_m128",
        "nemochonk_nano_gdp_core_h24_m128_live",
        "nemochonk_nano_gdp_core_h24_m4096",
        "nemochonk_nano_gdp_commit_h24_m64",
        "nemochonk_nano_gdp_commit_h24_m128",
        "nemochonk_nano_gdp_core_h12_m128_live",
        "nemochonk_flash_gdp_core_h40_m128_live",
        "nemochonk_flash_gdp_core_h20_m64_live",
        "nemochonk_flash_gdp_commit_h40_m128",
        "nemochonk_flash_gdp_full_h40_m128_live",
        # Wide residual (including Nano quantize=True) + MTP add_rmsnorm
        "nemochonk_wide_residual_write_s3_h3072_extra_live",
        "nemochonk_wide_residual_read_norm_s3_h3072_dual_mxfp8_live",
        "nemochonk_wide_residual_write_read_norm_s3_h3072_extra_dual_mxfp8_live",
        "nemochonk_wide_residual_write_read_norm_s3_h5632_extra_dual_live",
        "nemochonk_add_rmsnorm_h3072_extra_live",
        "nemochonk_add_rmsnorm_h5632_extra_live",
        # DSA FP8 Indexer (int32 + int64 slot_dtype, logical index space)
        "nemochonk_layernorm_bf16_h3072_live",
        "nemochonk_layernorm_bf16_h5632_live",
        "nemochonk_index_q_quant_h4_live",
        "nemochonk_index_q_quant_h8_live",
        "nemochonk_index_k_write_p64_live",
        "nemochonk_index_k_write_p64_i64_live",
        "nemochonk_index_topk_decode_h4_m64_live",
        "nemochonk_index_topk_decode_h4_m128_live",
        "nemochonk_index_topk_prefill_h4_m4096",
        "nemochonk_index_topk_decode_h8_m128_live",
        "nemochonk_index_topk_prefill_h8_m4096",
        # NoPE Sparse/Dense MQA & KV cache write
        "nemochonk_kv_cache_write_bf16_p64_live",
        "nemochonk_kv_cache_write_bf16_p64_i64_live",
        "nemochonk_kv_cache_write_fp8_p64_live",
        "nemochonk_kv_cache_write_fp8_p64_i64_live",
        "nemochonk_sparse_mqa_bf16_decode_h16_m64_live",
        "nemochonk_sparse_mqa_fp8_decode_h16_m128_live",
        "nemochonk_sparse_mqa_fp8_decode_h8_m128_live",
        "nemochonk_sparse_mqa_fp8_decode_h32_m128_live",
        "nemochonk_sparse_mqa_bf16_prefill_h32_m4096",
        "nemochonk_dense_mqa_fp8_decode_h16_m64_live",
        # Router, Latent/Plain RMSNorm, Expert input wire quant
        "nemochonk_router_score_live",
        "nemochonk_router_logit_live",
        "nemochonk_rmsnorm_h768_live",
        "nemochonk_rmsnorm_h1536_live",
        "nemochonk_rmsnorm_h3072_live",
        "nemochonk_rmsnorm_h5632_live",
        "nemochonk_expert_input_quant_h768_live",
        "nemochonk_expert_input_quant_h1536_live",
        # Clamped ReLU^2 across Nano/Flash TP1/TP2 widths
        "nemochonk_clamped_relu2_w12288_live",
        "nemochonk_clamped_relu2_w6144_live",
        "nemochonk_clamped_relu2_w4096_live",
        "nemochonk_clamped_relu2_w2048_live",
        "nemochonk_clamped_relu2_w22528_live",
        "nemochonk_clamped_relu2_w11264_live",
        "nemochonk_clamped_relu2_w7168_live",
        "nemochonk_clamped_relu2_w3584_live",
        # Critical BF16 projections: indexer wk N=128, standalone weights_proj / router gate (#1629), lm_head F32, MTP linear
        "nemochonk_bf16_projection_k3072_n128_live",
        "nemochonk_bf16_projection_k5632_n128_live",
        "nemochonk_bf16_projection_k3072_n4",
        "nemochonk_bf16_projection_k3072_n4_live",
        "nemochonk_bf16_projection_k5632_n8",
        "nemochonk_bf16_projection_k5632_n8_live",
        "nemochonk_bf16_projection_k3072_n512_f32",
        "nemochonk_bf16_projection_k3072_n512_f32_live",
        "nemochonk_bf16_projection_k5632_n512_f32",
        "nemochonk_bf16_projection_k5632_n512_f32_live",
        # Projections of the same rows as one launch: GDP decay + beta, indexer key + weights, gate + latent down
        "nemochonk_bf16_pair_k3072_n24_n72",
        "nemochonk_bf16_pair_k3072_n12_n36",
        "nemochonk_bf16_pair_k5632_n40_n120",
        "nemochonk_bf16_pair_k5632_n20_n60",
        "nemochonk_bf16_pair_k3072_n128_n4",
        "nemochonk_bf16_pair_k5632_n128_n8",
        "nemochonk_bf16_pair_k3072_n512_f32_n768",
        "nemochonk_bf16_pair_k5632_n512_f32_n1536",
        "nemochonk_bf16_projection_k3072_n262144_f32",
        "nemochonk_bf16_projection_k5632_n262144_f32",
        "nemochonk_bf16_projection_k6144_n3072_live",
        "nemochonk_bf16_projection_k11264_n5632_live",
        # Nano-only MXFP8 fp8-compact projections + quantizer + f32_narrow_pack
        "nemochonk_mxfp8_k3072_n4096_live",
        "nemochonk_mxfp8_k12288_n3072_live",
        "nemochonk_mxfp8_quant_k3072_live",
        "nemochonk_mxfp8_quant_k6144_live",
        "nemochonk_f32_narrow_pack_w3072_live",
        "nemochonk_f32_narrow_pack_w5632_live",
    }
    missing = required - names
    assert not missing, f"missing required programs: {sorted(missing)}"

    # Prefill launches the pairs as well. Only indexer (wk for KV-only catchup + weights_proj for
    # quantized MTP wk) and nano2 route_down (where TP2 gdp_value_width=768 coincides with latent_dim=768
    # alongside standalone router gate) have both halves in `singles`; GDP decay/beta stays paired.
    for geometry in exporter.SUPPORTED_GEOMETRIES:
        singles = set(exporter.bf16_projection_shapes(geometry))
        spec = exporter.GEOMETRY_SPECS[geometry]
        for k, widths, outputs, _ in exporter.bf16_pairs(geometry):
            assert by_name[f"nemochonk_{exporter.bf16_pair_suffix(k, widths, outputs)}"].max_rows == exporter.PREFILL_ROWS
            both_single = all((k, n, output) in singles for n, output in zip(widths, outputs))
            expected_both = (
                widths == (exporter.INDEX_HEAD_DIM, spec.index_heads)
                or (geometry == "nano2" and widths == (exporter.NUM_EXPERTS, spec.latent_dim))
            )
            assert both_single == expected_both, (geometry, k, widths)

    # Exact-only invariants: never emit _live twins for prefill, gdp_commit, or lm_head.
    forbidden = {
        "nemochonk_nano_gdp_core_h24_m4096_live",
        "nemochonk_flash_gdp_core_h40_m4096_live",
        "nemochonk_nano_gdp_commit_h24_m64_live",
        "nemochonk_nano_gdp_commit_h24_m128_live",
        "nemochonk_flash_gdp_commit_h40_m128_live",
        "nemochonk_index_topk_prefill_h4_m4096_live",
        "nemochonk_index_topk_prefill_h8_m4096_live",
        "nemochonk_sparse_mqa_bf16_prefill_h16_m4096_live",
        "nemochonk_sparse_mqa_fp8_prefill_h32_m4096_live",
        "nemochonk_bf16_projection_k3072_n262144_f32_live",
        "nemochonk_bf16_projection_k5632_n262144_f32_live",
    }
    assert not (forbidden & names), f"forbidden live twins emitted: {sorted(forbidden & names)}"

    # Verify Flash never gets any MXFP8 or wide-residual quantize=True programs even under --all.
    assert not any("h5632" in n and "_mxfp8" in n for n in names)
    assert not any(n.startswith("nemochonk_mxfp8") and ("5632" in n or "22528" in n or "7168" in n) for n in names)

    # Check exact logical index space on every index_topk descriptor.
    for desc in plan:
        if desc.op == "index_topk":
            assert desc.params["output_index_space"] == "logical"
            assert desc.params["topk"] == 2048


def test_ask301_fp8_compact_is_nano_only_and_fails_closed_on_flash():
    # Nano and Nano2 accept fp8-compact.
    for g in ("nano", "nano2"):
        assert exporter.resolve_core_views(g, "fp8-compact") == ("fp8-compact",)
        assert exporter.resolve_core_views(g, "all") == ("original", "fp8-compact")
        fp8_plan = exporter.plan_programs(geometries=(g,), core_view="fp8-compact")
        assert any(d.op == "dense_mxfp8" for d in fp8_plan)
        assert any(d.op == "dense_mxfp8_quant" for d in fp8_plan)
        assert any(d.op == "wide_residual_read_norm" and d.params["quantize"] for d in fp8_plan)

    # Flash and Flash2 refuse fp8-compact fail-closed (including mixed nano,flash).
    for g in ("flash", "flash2"):
        with pytest.raises(ValueError, match="Nano only"):
            exporter.resolve_core_views(g, "fp8-compact")
        with pytest.raises(ValueError, match="Nano only"):
            exporter.plan_programs(geometries=(g,), core_view="fp8-compact")
        with pytest.raises(ValueError, match="Nano only"):
            exporter.mxfp8_projection_shapes(g)
        assert exporter.resolve_core_views(g, "all") == ("original",)
        flash_all = exporter.plan_programs(geometries=(g,), core_view="all")
        flash_orig = exporter.plan_programs(geometries=(g,), core_view="original")
        assert [d.name for d in flash_all] == [d.name for d in flash_orig]
        assert not any(d.op in ("dense_mxfp8", "dense_mxfp8_quant") for d in flash_all)

    with pytest.raises(ValueError, match="Nano only"):
        exporter.plan_programs(geometries=("nano", "flash"), core_view="fp8-compact")


def test_fail_closed_validation_on_invalid_arguments():
    for bad_geom in ("", "pro", "nano3", "ling3", "nano,unknown"):
        with pytest.raises(ValueError):
            exporter.normalize_geometries(bad_geom)
    for bad_kv in ("", "i4", "i8", "bf16,nvfp4"):
        with pytest.raises(ValueError):
            exporter.normalize_kv_formats(bad_kv)
    for bad_rows in ("", "0", "32", "96", "256", "abc", [True], [64, 96]):
        with pytest.raises(ValueError):
            exporter.normalize_decode_rows(bad_rows)
    for bad_view in ("", "k6-compact", "mxfp4"):
        with pytest.raises(ValueError):
            exporter.resolve_core_views("nano", bad_view)
    with pytest.raises(ValueError):
        exporter.validate_export_capacities(prefill_rows=0)
    with pytest.raises(ValueError):
        exporter.validate_export_capacities(prefill_rows=8192)
    with pytest.raises(ValueError):
        exporter.validate_export_capacities(prefill_rows=True)
    with pytest.raises(ValueError):
        exporter.validate_export_capacities(max_context=0)
    with pytest.raises(ValueError):
        exporter.validate_export_capacities(max_context=exporter.MAX_SUPPORTED_CONTEXT + 1)


def test_cli_list_dry_run_manifest_and_fail_closed_without_torch(tmp_path: Path):
    manifest_path = tmp_path / "nemochonk_dry_run.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(EXPORTER_PATH),
            "--geometry",
            "nano",
            "--core-view",
            "all",
            "--dry-run",
            "--manifest",
            str(manifest_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.stdout == ""
    data = json.loads(manifest_path.read_text())
    assert data["dry_run"] is True
    assert data["capability"] == [12, 0]
    assert data["program_count"] == 146
    assert data["families"]["nano"]["core_views"] == ["original", "fp8-compact"]
    assert data["families"]["nano"]["router_bias_space"] == "score"
    assert data["families"]["nano"]["mtp_shortcut_moe"] is True

    # --only filters cleanly and refuses unknown names.
    only_proc = subprocess.run(
        [
            sys.executable,
            str(EXPORTER_PATH),
            "--geometry",
            "nano",
            "--only",
            "nemochonk_router_score,nemochonk_router_score_live",
            "--list",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert only_proc.stdout.splitlines() == ["nemochonk_router_score", "nemochonk_router_score_live"]

    # Fail-closed CLI rejections.
    for bad_args in (
        ["--all", "--geometry", "nano", "--list"],
        ["--geometry", "flash", "--core-view", "fp8-compact", "--list"],
        ["--geometry", "nano", "--only", "nemochonk_does_not_exist", "--list"],
        ["--geometry", "nano"],  # missing --output-dir without --list / --dry-run
    ):
        bad = subprocess.run(
            [sys.executable, str(EXPORTER_PATH), *bad_args],
            capture_output=True,
            text=True,
        )
        assert bad.returncode != 0, bad_args


# ---------------------------------------------------------------------------
# 2. Stubbed factory dispatch across all 22 ops + live_programs/nemochonk.py
# ---------------------------------------------------------------------------


@pytest.fixture()
def stubbed_sparkinfer(monkeypatch):
    """Stub every SparkInfer module consumed by export_b12x_nemochonk_aot without torch/CUDA."""

    def stub_mod(name: str, **attrs) -> ModuleType:
        mod = ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    def rec(symbol: str):
        def _fn(*args, **kwargs):
            return (symbol, args, kwargs)

        return _fn

    class FakeNemoChonkGeometry:
        def __init__(self, *, name, hidden, gdp_heads, decay_lower_bound=None):
            self.name = name
            self.hidden = hidden
            self.gdp_heads = gdp_heads
            self.decay_lower_bound = decay_lower_bound

        def __eq__(self, other):
            return isinstance(other, FakeNemoChonkGeometry) and self.__dict__ == other.__dict__

    if "torch" not in sys.modules:
        stub_mod(
            "torch",
            bfloat16="torch.bfloat16",
            float32="torch.float32",
            int32="torch.int32",
            int64="torch.int64",
        )

    gdp_mod = stub_mod(
        "b12x.integration.cuteafd.nemochonk_gdp",
        compile_nemochonk_gdp_core_aot=rec("compile_nemochonk_gdp_core_aot"),
        compile_nemochonk_gdp_aot=rec("compile_nemochonk_gdp_aot"),
        compile_nemochonk_gdp_commit_aot=rec("compile_nemochonk_gdp_commit_aot"),
    )
    router_mod = stub_mod(
        "b12x.integration.cuteafd.nemochonk_router",
        compile_nemochonk_router_aot=rec("compile_nemochonk_router_aot"),
        compile_nemochonk_latent_rmsnorm_aot=rec("compile_nemochonk_latent_rmsnorm_aot"),
        compile_nemochonk_expert_input_quant_aot=rec("compile_nemochonk_expert_input_quant_aot"),
    )
    k1_mod = stub_mod("b12x.integration.cuteafd._nemochonk_k1", _compile_rows=rec("_compile_rows"))
    bms_mod = stub_mod(
        "b12x.integration.cuteafd.gqa_bms_seal",
        compile_gqa_bms_open_pack_aot=rec("compile_gqa_bms_open_pack_aot"),
        compile_gqa_bms_seal_aot=rec("compile_gqa_bms_seal_aot"),
        compile_gqa_bms_seal_from_launch_rows_aot=rec("compile_gqa_bms_seal_from_launch_rows_aot"),
    )
    attn_mod = stub_mod(
        "b12x.integration.cuteafd.nemochonk_attn",
        _compile_sparse_mqa=rec("_compile_sparse_mqa"),
        compile_nemochonk_wide_residual_write_aot=rec("compile_nemochonk_wide_residual_write_aot"),
        compile_nemochonk_wide_residual_read_norm_aot=rec("compile_nemochonk_wide_residual_read_norm_aot"),
        compile_nemochonk_wide_residual_write_read_norm_aot=rec(
            "compile_nemochonk_wide_residual_write_read_norm_aot"
        ),
        compile_nemochonk_add_rmsnorm_aot=rec("compile_nemochonk_add_rmsnorm_aot"),
        compile_nemochonk_layernorm_bf16_aot=rec("compile_nemochonk_layernorm_bf16_aot"),
        compile_nemochonk_index_q_quant_aot=rec("compile_nemochonk_index_q_quant_aot"),
        compile_nemochonk_index_k_write_aot=rec("compile_nemochonk_index_k_write_aot"),
        compile_nemochonk_index_topk_aot=rec("compile_nemochonk_index_topk_aot"),
        compile_nemochonk_kv_cache_write_aot=rec("compile_nemochonk_kv_cache_write_aot"),
        compile_nemochonk_sparse_mqa_aot=rec("compile_nemochonk_sparse_mqa_aot"),
        compile_nemochonk_clamped_relu2_aot=rec("compile_nemochonk_clamped_relu2_aot"),
    )
    proj_mod = stub_mod(
        "b12x.integration.cuteafd.native_projection",
        compile_bf16_projection_aot=rec("compile_bf16_projection_aot"),
        compile_bf16_joined_projection_aot=rec("compile_bf16_joined_projection_aot"),
    )
    mxfp8_mod = stub_mod(
        "b12x.integration.cuteafd.dense_mxfp8",
        compile_dense_mxfp8_aot=rec("compile_dense_mxfp8_aot"),
        compile_dense_mxfp8_quant_aot=rec("compile_dense_mxfp8_quant_aot"),
    )
    dense_mod = stub_mod(
        "b12x.integration.cuteafd.native_dense",
        compile_f32_narrow_pack_aot=rec("compile_f32_narrow_pack_aot"),
    )
    stub_mod("b12x")
    stub_mod("b12x.integration")
    stub_mod(
        "b12x.integration.cuteafd",
        NemoChonkGeometry=FakeNemoChonkGeometry,
        nemochonk_gdp=gdp_mod,
        nemochonk_router=router_mod,
        nemochonk_attn=attn_mod,
        _nemochonk_k1=k1_mod,
        gqa_bms_seal=bms_mod,
        native_projection=proj_mod,
        dense_mxfp8=mxfp8_mod,
        native_dense=dense_mod,
    )
    return FakeNemoChonkGeometry


def test_factory_dispatch_and_live_programs_exact_parity(stubbed_sparkinfer):
    exact_work = exporter.programs(
        geometries=exporter.SUPPORTED_GEOMETRIES,
        core_view="all",
        include_live=False,
        include_gdp_full=True,
        include_dense_mqa=True,
    )
    direct_full = exporter.programs(
        geometries=exporter.SUPPORTED_GEOMETRIES,
        core_view="all",
        include_live=True,
        include_gdp_full=True,
        include_dense_mqa=True,
    )

    twins = live_nemochonk.nemochonk_live_twins(exact_work)
    combined = exact_work + twins
    combined_by_name = {f"{f}_{s}": (op, params, fn) for f, s, op, params, fn in combined}
    direct_by_name = {f"{f}_{s}": (op, params, fn) for f, s, op, params, fn in direct_full}

    assert set(combined_by_name) == set(direct_by_name)
    assert len(combined_by_name) == len(combined), "twins must be deduplicated"

    # Every single entry (exact + live) must have identical op, params, AND compiled call args/kwargs!
    exact_by_name = {f"{f}_{s}": (op, params, fn) for f, s, op, params, fn in exact_work}
    seen_symbols = set()
    for name, (op, params, fn) in direct_by_name.items():
        c_op, c_params, c_fn = combined_by_name[name]
        assert c_op == op, name
        assert c_params == params, (name, c_params, params)
        assert isinstance(fn, partial) and isinstance(c_fn, partial)
        direct_call = fn()
        twin_call = c_fn()
        assert twin_call == direct_call, (name, twin_call, direct_call)
        seen_symbols.add(direct_call[0])

        if op in live_nemochonk.CAPACITY_BOUND_LIVE_OPS:
            assert direct_call[2]["max_rows"] == params["max_rows"], (name, direct_call, params)
            assert twin_call[2]["max_rows"] == params["max_rows"], (name, twin_call, params)
            if params.get("live_rows") and op in live_nemochonk.WIDE_CAPACITY_BOUND_LIVE_OPS:
                assert params["max_rows"] == 128, (name, params)
        elif op in live_nemochonk.CAPACITY_INDEPENDENT_LIVE_OPS:
            assert "max_rows" not in direct_call[2], (name, direct_call)
            assert "max_rows" not in twin_call[2], (name, twin_call)
            if params.get("live_rows"):
                base_name = name.removesuffix("_live")
                _, base_params, _ = exact_by_name[base_name]
                assert params["max_rows"] == base_params["max_rows"] == exporter.PREFILL_ROWS, (
                    name,
                    params,
                    base_params,
                )

    # All 22 distinct SparkInfer compile_*_aot symbols must be exercised.
    assert len(seen_symbols) == 22
    assert (
        live_nemochonk.CAPACITY_BOUND_LIVE_OPS
        | live_nemochonk.CAPACITY_INDEPENDENT_LIVE_OPS
        | live_nemochonk.EXACT_ONLY_OPS
    ) == set(exporter.OP_BUILDER_SYMBOLS)
    assert not (live_nemochonk.CAPACITY_BOUND_LIVE_OPS & live_nemochonk.CAPACITY_INDEPENDENT_LIVE_OPS)


def test_live_programs_capacity_contract_fails_closed():
    def cap_bound_builder(*, experts: int, max_rows: int = 4096, live_rows: bool = False):
        return (experts, max_rows, live_rows)

    def no_max_rows_builder(*, hidden: int, live_rows: bool = False):
        return (hidden, live_rows)

    def no_live_rows_builder(*, hidden: int):
        return hidden

    def unexpected_max_rows_builder(*, hidden: int, max_rows: int = 4096, live_rows: bool = False):
        return (hidden, max_rows, live_rows)

    # Capacity-bound op with missing max_rows in exact partial MUST fail closed.
    for op, suffix, params in (
        ("router", "router_score", {"max_rows": 4096, "bias_space": "score"}),
        ("dense_mxfp8", "mxfp8_k3072_n4096", {"max_rows": 4096}),
        ("dense_mxfp8_quant", "mxfp8_quant_k3072", {"max_rows": 4096}),
        ("gdp_core", "nano_gdp_core_h24_m64", {"max_rows": 64, "decode": True}),
        ("index_topk", "index_topk_decode_h4_m64", {"max_rows": 64, "mode": "decode"}),
        ("sparse_mqa", "sparse_mqa_fp8_decode_h16_m64", {"max_rows": 64, "mode": "decode"}),
    ):
        missing_kw = [("nemochonk", suffix, op, params, partial(cap_bound_builder, experts=512, live_rows=False))]
        with pytest.raises(ValueError, match="must bind max_rows"):
            live_nemochonk.nemochonk_live_twins(missing_kw)

        wrong_sig = [
            ("nemochonk", suffix, op, params, partial(no_max_rows_builder, hidden=3072, max_rows=4096, live_rows=False))
        ]
        with pytest.raises(ValueError, match="does not accept max_rows"):
            live_nemochonk.nemochonk_live_twins(wrong_sig)

    # Capacity-bound op properly narrows max_rows to wide_decode_rows when bound.
    good_router = [
        (
            "nemochonk",
            "router_score",
            "router",
            {"max_rows": 4096, "bias_space": "score"},
            partial(cap_bound_builder, experts=512, max_rows=4096, live_rows=False),
        )
    ]
    [(_f, suffix, _op, live_params, live_fn)] = live_nemochonk.nemochonk_live_twins(good_router, wide_decode_rows=64)
    assert suffix == "router_score_live"
    assert live_params["max_rows"] == 64 and live_params["live_rows"] is True
    assert live_fn() == (512, 64, True)

    # Capacity-independent ops preserve exact params without fabricating max_rows=128 and reject max_rows kwargs/sigs.
    for op, suffix in (
        ("wide_residual_write", "wide_residual_write_s3_h3072"),
        ("bf16_projection", "bf16_projection_k3072_n128"),
        ("f32_narrow_pack", "f32_narrow_pack_w3072"),
        ("rmsnorm", "rmsnorm_h3072"),
    ):
        good_entry = [
            (
                "nemochonk",
                suffix,
                op,
                {"max_rows": 4096, "hidden": 3072, "output_features": 4},
                partial(no_max_rows_builder, hidden=3072, live_rows=False),
            )
        ]
        [(_f, live_suffix, _op, live_params, live_fn)] = live_nemochonk.nemochonk_live_twins(good_entry)
        assert live_suffix == f"{suffix}_live"
        assert live_params["max_rows"] == 4096 and live_params["live_rows"] is True
        assert live_fn() == (3072, True)

        bad_kw = [
            (
                "nemochonk",
                suffix,
                op,
                {"max_rows": 4096, "hidden": 3072, "output_features": 4},
                partial(no_max_rows_builder, hidden=3072, max_rows=4096, live_rows=False),
            )
        ]
        with pytest.raises(ValueError, match="unexpectedly binds or accepts max_rows"):
            live_nemochonk.nemochonk_live_twins(bad_kw)

        bad_sig = [
            (
                "nemochonk",
                suffix,
                op,
                {"max_rows": 4096, "hidden": 3072, "output_features": 4},
                partial(unexpected_max_rows_builder, hidden=3072, live_rows=False),
            )
        ]
        with pytest.raises(ValueError, match="unexpectedly binds or accepts max_rows"):
            live_nemochonk.nemochonk_live_twins(bad_sig)

    # Non-partial, already-live, or builder without live_rows fail closed.
    with pytest.raises(ValueError, match="functools.partial"):
        live_nemochonk.nemochonk_live_twins([("nemochonk", "rmsnorm_h3072", "rmsnorm", {"max_rows": 4096}, no_max_rows_builder)])
    with pytest.raises(ValueError, match="already enables live_rows"):
        live_nemochonk.nemochonk_live_twins(
            [("nemochonk", "rmsnorm_h3072", "rmsnorm", {"max_rows": 4096}, partial(no_max_rows_builder, hidden=3072, live_rows=True))]
        )
    with pytest.raises(ValueError, match="does not accept live_rows"):
        live_nemochonk.nemochonk_live_twins(
            [("nemochonk", "rmsnorm_h3072", "rmsnorm", {"max_rows": 4096}, partial(no_live_rows_builder, hidden=3072))]
        )

    # Uninspectable callables must fail closed rather than pretending to accept **kwargs.
    class _UninspectableCallable:
        @property
        def __signature__(self):
            raise ValueError("signature unavailable")

        def __call__(self, *args, **kwargs):
            return (args, kwargs)

    with pytest.raises(ValueError, match="does not accept live_rows"):
        live_nemochonk.nemochonk_live_twins(
            [
                (
                    "nemochonk",
                    "rmsnorm_h3072",
                    "rmsnorm",
                    {"max_rows": 4096},
                    partial(_UninspectableCallable(), hidden=3072, live_rows=False),
                )
            ]
        )

    # Exporter CAPACITY_BOUND_OPS matches live_programs and is actively enforced by _add_with_live.
    assert exporter.CAPACITY_BOUND_OPS == (
        live_nemochonk.DECODE_CAPACITY_BOUND_LIVE_OPS | live_nemochonk.WIDE_CAPACITY_BOUND_LIVE_OPS
    )
    with pytest.raises(ValueError, match="capacity-independent.*must not override live_max_rows"):
        exporter._add_with_live(
            {},
            "rmsnorm_h3072",
            "rmsnorm",
            {"max_rows": 4096, "hidden": 3072},
            include_live=True,
            live_max_rows=128,
        )
    with pytest.raises(ValueError, match="capacity-bound.*missing params"):
        exporter._add_with_live(
            {},
            "router_score",
            "router",
            {"hidden": 3072},
            include_live=True,
            live_max_rows=128,
        )


def test_preflight_verifies_every_selected_builder_and_fails_fast(stubbed_sparkinfer, monkeypatch, tmp_path: Path):
    full_plan = exporter.plan_programs(
        geometries=exporter.SUPPORTED_GEOMETRIES,
        core_view="all",
        include_live=True,
        include_projections=True,
        include_gdp_full=True,
        include_dense_mqa=True,
    )
    assert len(exporter.OP_BUILDER_SYMBOLS) == 22
    assert exporter.supports_nemochonk_kernels()
    assert exporter.missing_nemochonk_builders(full_plan) == []
    exporter.require_nemochonk_kernels(full_plan)

    # Removing ANY single one of the 22 builders (or NemoChonkGeometry) must fail preflight for a plan using it.
    by_op: dict[str, exporter.ProgramDescriptor] = {}
    for desc in full_plan:
        by_op.setdefault(desc.op, desc)
    assert set(by_op) == set(exporter.OP_BUILDER_SYMBOLS)

    for op, (mod_name, attr_name) in exporter.OP_BUILDER_SYMBOLS.items():
        single_plan = [by_op[op]]
        with monkeypatch.context() as mp:
            mp.delattr(sys.modules[mod_name], attr_name)
            assert not exporter.supports_nemochonk_kernels(single_plan)
            assert not exporter.supports_nemochonk_kernels()
            assert exporter.missing_nemochonk_builders(single_plan) == [f"{mod_name}.{attr_name}"]
            with pytest.raises(RuntimeError, match=re.escape(f"{mod_name}.{attr_name}")):
                exporter.require_nemochonk_kernels(single_plan)

    # Missing NemoChonkGeometry fails preflight for GDP plans, not unrelated plans.
    with monkeypatch.context() as mp:
        mp.delattr(sys.modules["b12x.integration.cuteafd"], "NemoChonkGeometry")
        assert exporter.supports_nemochonk_kernels([by_op["router"]])
        assert not exporter.supports_nemochonk_kernels([by_op["gdp_core"]])
        with pytest.raises(RuntimeError, match=r"b12x\.integration\.cuteafd\.NemoChonkGeometry"):
            exporter.require_nemochonk_kernels([by_op["gdp_core"]])

    # Plan-scoped preflight: missing unrelated builder doesn't break a router-only plan,
    # while missing the selected builder fails fast BEFORE creating --output-dir.
    out_dir = tmp_path / "should_not_be_created"
    with monkeypatch.context() as mp:
        mp.setattr(exporter, "_bootstrap_pinned_sparkinfer", lambda: SimpleNamespace(REVISION="stub", LOCK_DATA={"source_tree_sha256": "0" * 64}))
        mp.delattr(sys.modules["b12x.integration.cuteafd.dense_mxfp8"], "compile_dense_mxfp8_aot")
        assert exporter.supports_nemochonk_kernels([by_op["router"]])
        mp.delattr(sys.modules["b12x.integration.cuteafd.nemochonk_router"], "compile_nemochonk_router_aot")
        with pytest.raises(RuntimeError, match="compile_nemochonk_router_aot"):
            exporter.main(
                [
                    "--geometry",
                    "nano",
                    "--only",
                    "nemochonk_router_score",
                    "--output-dir",
                    str(out_dir),
                ]
            )
    assert not out_dir.exists(), "preflight failure must not create output directory or write artifacts"


def test_live_programs_namespace_scoping_idempotence_and_opt_in_zero_regression(stubbed_sparkinfer):
    assert "nemochonk" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("glmf,nemochonk") == ("glmf", "nemochonk")
    assert "nemochonk" in live_programs.parse_live_rows_namespaces("all")

    # Zero mutation to other families or SM121 Spark exports.
    other_work = [
        ("glmf", "kda_m64", "kda", {"max_rows": 64}, partial(lambda **kw: kw, live_rows=False)),
        ("ling3", "kda_core_m64", "kda_core", {"max_rows": 64}, partial(lambda **kw: kw, live_rows=False)),
    ]
    before = list(other_work)
    live_nemochonk.append_live_work(
        other_work, _context(("glmf", "kimik3", "ling3", "ergo", "qwen4"), minor=0)
    )
    assert other_work == before
    live_nemochonk.append_live_work(other_work, _context(("nemochonk_nano",), minor=1))
    assert other_work == before, "SM121 Spark exports must remain untouched"

    # SM120 NemoChonk append is idempotent.
    work = exporter.programs(geometries=("nano",), core_view="all", include_live=False)
    n_exact = len(work)
    live_nemochonk.append_live_work(work, _context(("nemochonk_nano",), minor=0))
    n_after = len(work)
    assert n_after == 146 and n_after > n_exact
    live_nemochonk.append_live_work(work, _context(("nemochonk_nano",), minor=0))
    assert len(work) == n_after

    # Opt-in only: WIP and CMake defaults stay untouched by this PR.
    wip = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    default_wip = re.search(r"CUTEAFD_WIP_LIVE_ROW_FAMILIES-([a-z0-9_,]+)\}", wip)
    assert default_wip and "nemochonk" not in default_wip.group(1).split(",")
    cmake_defaults = (
        (ROOT / "native/CMakeLists.txt")
        .read_text()
        .split('set(CUTEAFD_LIVE_ROW_FAMILIES "', 1)[1]
        .split('"', 1)[0]
        .split(";")
    )
    assert "nemochonk" not in cmake_defaults


# ---------------------------------------------------------------------------
# 3. Cross-language Python <-> Rust FFI (cuteafd-ffi/src/nemochonk.rs) lockstep
# ---------------------------------------------------------------------------


def test_python_and_rust_ffi_constants_and_abi_tables_are_in_lockstep():
    rust_src = RUST_FFI_PATH.read_text()

    const_checks = {
        "PAGE_SIZE": exporter.PAGE_SIZE,
        "WIDE_STREAMS": exporter.WIDE_STREAMS,
        "GDP_K_DIM": exporter.GDP_K_DIM,
        "GDP_V_DIM": exporter.GDP_V_DIM,
        "GDP_HOUSEHOLDER": exporter.GDP_HOUSEHOLDER,
        "GDP_CONV_KERNEL": exporter.GDP_CONV_KERNEL,
        "MQA_HEAD_DIM": exporter.MQA_HEAD_DIM,
        "MQA_KV_HEADS": exporter.MQA_KV_HEADS,
        "FP8_KV_ROW_BYTES": 528,
        "BF16_KV_ROW_BYTES": 1024,
        "MQA_DECODE_SPLITS": exporter.MQA_DECODE_SPLITS,
        "MQA_PREFILL_SPLITS": exporter.MQA_PREFILL_SPLITS,
        "INDEX_HEAD_DIM": exporter.INDEX_HEAD_DIM,
        "INDEX_TOPK": exporter.INDEX_TOPK,
        "NUM_EXPERTS": exporter.NUM_EXPERTS,
        "EXPERT_TOPK": exporter.EXPERT_TOPK,
        "VOCAB_SIZE": exporter.VOCAB_SIZE,
        "DECODE_ROWS": exporter.DECODE_ROWS,
        "WIDE_DECODE_ROWS": exporter.WIDE_DECODE_ROWS,
        "PREFILL_ROWS": exporter.PREFILL_ROWS,
        "HEAD_MAX_ROWS": exporter.HEAD_MAX_ROWS,
    }
    for name, expected in const_checks.items():
        m = re.search(rf"pub const {name}:\s*usize\s*=\s*([0-9_]+);", rust_src)
        assert m, f"missing Rust constant {name} in nemochonk.rs"
        actual = int(m.group(1).replace("_", ""))
        assert actual == expected, (name, actual, expected)

    # Derived GDP constants and float constants.
    assert "pub const GDP_CONV_PER_HEAD: usize =" in rust_src
    assert "pub const GDP_IN_PER_HEAD: usize =" in rust_src
    assert exporter.GDP_CONV_PER_HEAD == 704 and exporter.GDP_IN_PER_HEAD == 772
    for fname, expected_f in (
        ("ROUTED_SCALE", exporter.ROUTED_SCALE),
        ("CLAMP_SCALE", exporter.CLAMP_SCALE),
        ("MAX_FORGET", exporter.MAX_FORGET),
    ):
        m = re.search(rf"pub const {fname}:\s*f64\s*=\s*([0-9.eE+-]+);", rust_src)
        assert m, f"missing Rust float constant {fname} in nemochonk.rs"
        assert float(m.group(1)) == pytest.approx(expected_f), (fname, m.group(1), expected_f)

    # Confirm lib.rs exports pub mod nemochonk;
    lib_rs = (ROOT / "rust" / "crates" / "cuteafd-ffi" / "src" / "lib.rs").read_text()
    assert "pub mod nemochonk;" in lib_rs

    # Confirm Rust FFI declares all 21 binder structs.
    for binder in (
        "NemoChonkGdpCore",
        "NemoChonkGdpFull",
        "NemoChonkGdpCommit",
        "NemoChonkWideResidualWrite",
        "NemoChonkWideResidualReadNorm",
        "NemoChonkWideResidualWriteReadNorm",
        "NemoChonkAddRmsNorm",
        "NemoChonkLayerNormBf16",
        "NemoChonkIndexQQuant",
        "NemoChonkIndexKWrite",
        "NemoChonkIndexTopK",
        "NemoChonkKvCacheWrite",
        "NemoChonkSparseMqa",
        "NemoChonkRouter",
        "NemoChonkRmsNorm",
        "NemoChonkExpertInputQuant",
        "NemoChonkClampedRelu2",
        "NemoChonkBf16Projection",
        "NemoChonkMxfp8Quant",
        "NemoChonkMxfp8Projection",
        "NemoChonkF32NarrowPack",
    ):
        assert f"pub struct {binder}<'a>" in rust_src, binder


# ---------------------------------------------------------------------------
# 4. Live offline SparkInfer SM120 AOT compile + ABI parity test
#    (Cleanly skipped when SparkInfer checkout predates nemochonk_{gdp,router,attn})
# ---------------------------------------------------------------------------


_EXPECTED_RUST_ABI = {
    # Maps (op, selector) -> (expected_pointers, expected_scalar_kinds)
    ("gdp_core", "decode_live"): (
        [
            "mixed_qkv",
            "gate",
            "decay",
            "beta_logits",
            "conv_w",
            "a_log",
            "dt_bias",
            "norm_w",
            "conv_state",
            "state",
            "slots",
            "seq_first",
            "out",
            "replay",
            "scratch",
            "live_rows_ptr",
        ],
        "ii",
    ),
    ("gdp_core", "prefill"): (
        [
            "mixed_qkv",
            "gate",
            "decay",
            "beta_logits",
            "conv_w",
            "a_log",
            "dt_bias",
            "norm_w",
            "conv_state",
            "state",
            "slots",
            "seq_first",
            "out",
            "scratch",
        ],
        "i",
    ),
    ("gdp_full", "decode_live"): (
        [
            "x",
            "w_in",
            "conv_w",
            "a_log",
            "dt_bias",
            "norm_w",
            "w_out",
            "conv_state",
            "state",
            "slots",
            "seq_first",
            "out",
            "replay",
            "scratch",
            "live_rows_ptr",
        ],
        "ii",
    ),
    ("gdp_commit", "exact"): (["state", "conv_state", "replay", "tables"], "iii"),
    ("wide_residual_write", "extra_live"): (
        ["streams", "update", "extra_update", "write_logit", "retention_logit", "new_streams", "live_rows_ptr"],
        "if",
    ),
    ("wide_residual_read_norm", "dual_mxfp8_live"): (
        [
            "streams",
            "read_logit",
            "weight",
            "out",
            "q_out",
            "scale_rows",
            "scale_mma",
            "read_logit2",
            "weight2",
            "out2",
            "live_rows_ptr",
        ],
        "iff",
    ),
    ("wide_residual_write_read_norm", "extra_dual_mxfp8_live"): (
        [
            "streams",
            "update",
            "extra_update",
            "write_logit",
            "retention_logit",
            "new_streams",
            "read_logit",
            "weight",
            "out",
            "q_out",
            "scale_rows",
            "scale_mma",
            "read_logit2",
            "weight2",
            "out2",
            "live_rows_ptr",
        ],
        "ifff",
    ),
    ("add_rmsnorm", "extra_live"): (
        ["residual", "delta", "extra_delta", "weight", "normed", "live_rows_ptr"],
        "if",
    ),
    ("layernorm_bf16", "live"): (["x", "weight", "bias", "out", "live_rows_ptr"], "if"),
    ("index_q_quant", "live"): (["query", "weights", "q_fp8", "weights_out", "live_rows_ptr"], "iff"),
    ("index_k_write", "i64_live"): (
        ["keys", "norm_weight", "norm_bias", "index_k_cache", "slot_mapping", "live_rows_ptr"],
        "iff",
    ),
    ("index_topk", "decode_live"): (
        ["q_fp8", "weights", "index_k_cache", "page_table", "cache_lengths", "output_indices", "scratch", "live_rows_ptr"],
        "iii",
    ),
    ("index_topk", "prefill"): (
        ["q_fp8", "weights", "index_k_cache", "page_table", "cache_lengths", "output_indices", "scratch"],
        "iii",
    ),
    ("kv_cache_write", "bf16_exact"): (["key", "value", "kv_cache", "slot_mapping"], "i"),
    ("kv_cache_write", "fp8_i64_live"): (
        ["key", "value", "kv_cache", "slot_mapping", "live_rows_ptr"],
        "if",
    ),
    ("sparse_mqa", "sparse_fp8_decode_live"): (
        [
            "query",
            "kv_cache",
            "block_table",
            "request_ids",
            "topk_indices",
            "cache_seqlens",
            "output",
            "scratch",
            "live_rows_ptr",
        ],
        "iliiif",
    ),
    ("sparse_mqa", "dense_fp8_decode_live"): (
        [
            "query",
            "kv_cache",
            "block_table",
            "request_ids",
            "cache_seqlens",
            "output",
            "scratch",
            "live_rows_ptr",
        ],
        "iliif",
    ),
    ("router", "logit_live"): (["logits", "bias", "ids", "weights", "live_rows_ptr"], "i"),
    ("rmsnorm", "live"): (["x", "weight", "out", "live_rows_ptr"], "if"),
    ("expert_input_quant", "live"): (
        ["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr", "live_rows_ptr"],
        "ii",
    ),
    ("clamped_relu2", "live"): (["x", "out", "live_rows_ptr"], "i"),
    ("bf16_projection", "n128_live"): (["x", "w", "out", "live_rows_ptr"], "i"),
    ("bf16_projection", "lm_head"): (["x", "w", "out"], "i"),
    ("bf16_pair", "exact"): (["x", "w0", "w1", "out0", "out1"], "i"),
    ("dense_mxfp8", "live"): (
        ["rotated_inputs", "payload", "scales", "records", "output", "live_rows_ptr"],
        "iii",
    ),
    ("dense_mxfp8_quant", "live"): (["rotated_inputs", "records", "live_rows_ptr"], "iii"),
    ("f32_narrow_pack", "live"): (["input", "output", "live_rows_ptr"], "ii"),
}


@pytest.mark.skipif(
    not exporter.supports_nemochonk_kernels(),
    reason="SparkInfer NemoChonk AOT modules not present in this checkout (set PYTHONPATH to SparkInfer Part A)",
)
def test_live_sparkinfer_offline_aot_compile_and_rust_abi_parity(tmp_path: Path):
    """Compile all 22 unique NemoChonk AOT builders offline for SM120, validate C headers,
    assert zero CUDA init, and verify 1:1 ABI/scratch parity with ``cuteafd-ffi/src/nemochonk.rs``."""
    import torch
    from b12x._lib.aot_target import describe_target
    from b12x.integration.cuteafd import exportable_compilation, validate_exported_header

    describe_target(120)
    plan = exporter.plan_programs(
        geometries=("nano", "flash"),
        kv_formats=("bf16", "fp8"),
        core_view="all",
        decode_rows=(64, 128),
        include_live=True,
        include_projections=True,
        include_gdp_full=True,
        include_dense_mqa=True,
    )
    by_name = {d.name: d for d in plan}

    representative = [
        ("nemochonk_flash_gdp_core_h40_m128_live", ("gdp_core", "decode_live"), {"scratch": 7_864_320}),
        ("nemochonk_nano_gdp_core_h24_m4096", ("gdp_core", "prefill"), {"scratch": 150_994_944}),
        ("nemochonk_flash_gdp_full_h40_m128_live", ("gdp_full", "decode_live"), {"scratch": 16_424_960}),
        ("nemochonk_flash_gdp_commit_h40_m128", ("gdp_commit", "exact"), {}),
        ("nemochonk_wide_residual_write_s3_h3072_extra_live", ("wide_residual_write", "extra_live"), {}),
        (
            "nemochonk_wide_residual_read_norm_s3_h3072_dual_mxfp8_live",
            ("wide_residual_read_norm", "dual_mxfp8_live"),
            {},
        ),
        (
            "nemochonk_wide_residual_write_read_norm_s3_h3072_extra_dual_mxfp8_live",
            ("wide_residual_write_read_norm", "extra_dual_mxfp8_live"),
            {},
        ),
        ("nemochonk_add_rmsnorm_h3072_extra_live", ("add_rmsnorm", "extra_live"), {}),
        ("nemochonk_layernorm_bf16_h3072_live", ("layernorm_bf16", "live"), {}),
        ("nemochonk_index_q_quant_h4_live", ("index_q_quant", "live"), {}),
        ("nemochonk_index_k_write_p64_i64_live", ("index_k_write", "i64_live"), {}),
        ("nemochonk_index_topk_decode_h4_m128_live", ("index_topk", "decode_live"), {"scratch": 4_198_400}),
        ("nemochonk_index_topk_decode_h8_m64_live", ("index_topk", "decode_live"), {"scratch": 4_196_352}),
        ("nemochonk_index_topk_prefill_h4_m4096", ("index_topk", "prefill"), {"scratch": 742_556_672}),
        ("nemochonk_kv_cache_write_bf16_p64", ("kv_cache_write", "bf16_exact"), {}),
        ("nemochonk_kv_cache_write_fp8_p64_i64_live", ("kv_cache_write", "fp8_i64_live"), {}),
        (
            "nemochonk_sparse_mqa_fp8_decode_h16_m128_live",
            ("sparse_mqa", "sparse_fp8_decode_live"),
            {"scratch": 16_842_752},
        ),
        (
            "nemochonk_dense_mqa_fp8_decode_h16_m64_live",
            ("sparse_mqa", "dense_fp8_decode_live"),
            {"scratch": 8_421_376},
        ),
        ("nemochonk_router_logit_live", ("router", "logit_live"), {}),
        ("nemochonk_rmsnorm_h1536_live", ("rmsnorm", "live"), {}),
        ("nemochonk_expert_input_quant_h1536_live", ("expert_input_quant", "live"), {}),
        ("nemochonk_clamped_relu2_w12288_live", ("clamped_relu2", "live"), {}),
        ("nemochonk_bf16_projection_k3072_n128_live", ("bf16_projection", "n128_live"), {}),
        ("nemochonk_bf16_projection_k5632_n8", ("bf16_projection", "lm_head"), {}),
        ("nemochonk_bf16_projection_k5632_n512_f32", ("bf16_projection", "lm_head"), {}),
        ("nemochonk_bf16_projection_k3072_n262144_f32", ("bf16_projection", "lm_head"), {}),
        ("nemochonk_bf16_pair_k3072_n24_n72", ("bf16_pair", "exact"), {}),
        ("nemochonk_bf16_pair_k5632_n512_f32_n1536", ("bf16_pair", "exact"), {}),
        ("nemochonk_mxfp8_k3072_n4096_live", ("dense_mxfp8", "live"), {}),
        ("nemochonk_mxfp8_quant_k3072_live", ("dense_mxfp8_quant", "live"), {}),
        ("nemochonk_f32_narrow_pack_w3072_live", ("f32_narrow_pack", "live"), {}),
    ]

    # Ensure all 22 ops are covered in live compilation!
    assert {by_name[name].op for name, _, _ in representative} == {d.op for d in plan}

    scalar_map = {"int32": "i", "int64": "l", "float32": "f"}
    for name, abi_key, expected_scratch in representative:
        desc = by_name[name]
        factory = exporter.factory_for_descriptor(desc)
        with exportable_compilation():
            prog = factory()
        prefix = "cuteafd_" + name
        prog.export_to_c(str(tmp_path), name, prefix)
        checked = validate_exported_header(prog, tmp_path / f"{name}.h", prefix)
        abi = prog.abi
        ptrs = [p[0] for p in abi["pointers"]]
        kinds = "".join(scalar_map[kind] for _, kind in abi["scalars"])

        want_ptrs, want_kinds = _EXPECTED_RUST_ABI[abi_key]
        assert ptrs == want_ptrs, (name, ptrs, want_ptrs)
        assert kinds == want_kinds, (name, kinds, want_kinds)
        assert checked["argument_count"] == len(ptrs) + len(kinds) + 1, name
        assert prog.scratch_bytes(desc.max_rows) == expected_scratch, (
            name,
            prog.scratch_bytes(desc.max_rows),
            expected_scratch,
        )
        assert bool(prog.geometry.get("live_rows", False)) == desc.live_rows, name
        if desc.op in live_nemochonk.CAPACITY_BOUND_LIVE_OPS:
            assert prog.geometry["max_rows"] == desc.max_rows, (name, prog.geometry, desc.params)
        elif desc.op in live_nemochonk.CAPACITY_INDEPENDENT_LIVE_OPS:
            assert "max_rows" not in prog.geometry, (name, prog.geometry)
        if desc.op == "bf16_pair":
            for key, want in (("outputs", "output_features"), ("reduction", "reduction")):
                assert prog.geometry[key] == desc.params[want], (name, prog.geometry)
            assert prog.geometry["decode_rows"] == 128, (name, prog.geometry)
            assert prog.geometry["x_tile_rows"] == {"split_k": 1, "ordered_k16": 32}[desc.params["reduction"]]
        if desc.op == "index_topk":
            assert prog.geometry["deterministic"] is True, (name, prog.geometry)
            assert prog.geometry["runtime_sm_count"] is False, (name, prog.geometry)
            if desc.params["mode"] == "decode":
                assert prog.geometry["route"] == "paged_fused", (name, prog.geometry)
                assert prog.geometry["supertile_tokens"] == 0, (name, prog.geometry)
            else:
                assert prog.geometry["route"] == "packed_contiguous", (name, prog.geometry)
                assert prog.geometry["supertile_tokens"] == 32768, (name, prog.geometry)
        assert (tmp_path / f"{name}.o").stat().st_size > 0

    # Verify live_programs.nemochonk signature checks accept all real SparkInfer builders!
    exact_real = exporter.programs(
        geometries=("nano", "flash"),
        core_view="all",
        include_live=False,
        include_gdp_full=True,
        include_dense_mqa=True,
    )
    twins_real = live_nemochonk.nemochonk_live_twins(exact_real)
    assert len(twins_real) > 0

    assert not torch.cuda.is_initialized(), "offline SM120 AOT export must never initialize CUDA"


@pytest.mark.parametrize("geometries,heads", [
    (("nano",), {4}), (("nano2",), {4}), (("nano", "nano2"), {4}),
    (("flash2",), {8}), (("flash", "flash2"), {8}), (("nano", "nano2", "flash", "flash2"), {4, 8}),
])
def test_serving_identifies_only_deterministic_narrow_decode(stubbed_sparkinfer, monkeypatch, geometries, heads):
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Program:
        name: str
        geometry: dict

    changes = {}

    def compile_topk(**kwargs):
        return Program(f"nemochonk_index_topk_decode_h{kwargs['num_heads']}_logical", {
            **kwargs, "route": "paged_fused", "deterministic": True,
            "runtime_sm_count": False, "supertile_tokens": 0, **changes,
        })

    module = sys.modules["b12x.integration.cuteafd.nemochonk_attn"]
    monkeypatch.setattr(module, "compile_nemochonk_index_topk_aot", compile_topk)
    work = list(exporter.serving_programs(geometries))

    def expected_names(include_live):
        plan = exporter.plan_programs(geometries=geometries, include_live=include_live)
        k1 = exporter.plan_programs(geometries=geometries, include_live=include_live, k1_only=True)
        plan.extend(d for d in k1 if d.params["kv_format"] in ("i8", "i8:i4"))
        return sorted(d.name for d in plan)

    assert [f"{family}_{suffix}" for family, suffix, *_ in work] == expected_names(False)
    work += live_nemochonk.nemochonk_live_twins(work)
    if geometries == ("nano2",):
        names = [f"{family}_{suffix}" for family, suffix, *_ in work]
        assert len(names) == len(set(names))
        assert sorted(names) == expected_names(True)
        assert "nemochonk_nano_gdp_core_h12_m128_live" in names
        assert not any("_gdp_core_h24_" in name for name in names)
        assert {params["num_q_heads"] for _, _, op, params, _ in work if op == "sparse_mqa"} == {8, 16}
    if geometries == ("flash2",):
        names = [f"{family}_{suffix}" for family, suffix, *_ in work]
        assert len(names) == len(set(names))
        assert sorted(names) == expected_names(True)
        assert "nemochonk_flash_gdp_core_h20_m128_live" in names
        assert not any("_gdp_core_h40_" in name for name in names)
        assert {params["num_q_heads"] for _, _, op, params, _ in work if op == "sparse_mqa"} == {16, 32}
    seen = set()
    for _, _, op, params, factory in work:
        if op != "index_topk":
            continue
        if params["mode"] == "prefill":
            assert factory.func is compile_topk
            continue
        g = factory().geometry
        assert g["route"] == "narrow_fused"
        with pytest.raises(ValueError, match="NemoChonk indexer requires"):
            factory(num_heads=8 if g["num_heads"] == 4 else 4)
        seen.add((g["num_heads"], g["max_rows"], g["live_rows"]))
        for override in ({"num_heads": 64}, {"minimum_sms": 48}, {"deterministic": False},
                         {"runtime_sm_count": True}, {"max_rows": 256}, {"supertile_tokens": 128}):
            changes = override
            with pytest.raises(ValueError, match="unexpected NemoChonk narrow indexer"):
                factory()
        changes = {}
    assert seen == {(h, cap, live) for h in heads for cap in (64, 128) for live in (False, True)}


@pytest.mark.parametrize("geometry,heads", [
    ("nano", {16}), ("nano2", {8, 16}), ("flash", {32}), ("flash2", {16, 32}), ("all", {8, 16, 32}),
])
def test_plain_k1_inventory(geometry, heads):
    plan = exporter.plan_programs(geometries=geometry, k1_only=True)
    names = [d.name for d in plan]
    assert names == sorted(set(names))
    assert len(plan) == 3 * (4 + 5 * len(heads))
    assert all(":" not in name for name in names)
    for fmt in ("i8", "i8:i4", "i4"):
        with pytest.raises(ValueError, match="unsupported NemoChonk kv_format"):
            exporter.plan_programs(geometries=geometry, kv_formats=fmt)
        programs = [d for d in plan if d.params["kv_format"] == fmt]
        assert all(d.params["page_size"] == 64 and fmt.replace(":", "_") in d.name for d in programs)
        assert {(d.params["slot_dtype"], d.live_rows) for d in programs if d.op == "kv_cache_write"} == {
            (slot, live) for slot in ("int32", "int64") for live in (False, True)
        }
        assert {
            (d.params["num_q_heads"], d.params["mode"], d.max_rows, d.params["num_splits"], d.live_rows)
            for d in programs if d.op == "sparse_mqa" and d.params["selection_mode"] == "sparse"
        } == {
            (h, "decode", cap, 8, live) for h in heads for cap in (64, 128) for live in (False, True)
        } | {(h, "prefill", 4096, 1, False) for h in heads}


@pytest.mark.parametrize("geometries", [
    ("nano",), ("nano2",), ("nano", "nano2"), ("flash",), ("flash2",), ("nano", "nano2", "flash", "flash2"),
])
def test_serving_union_adds_sparse_k1_targets_and_i8_mtp(stubbed_sparkinfer, geometries):
    work = list(exporter.serving_programs(geometries))
    live_nemochonk.append_live_work(work, _context(tuple(f"nemochonk_{g}" for g in geometries)))
    expected = {
        d.name: d for d in exporter.plan_programs(geometries=geometries, k1_only=True)
        if d.params["kv_format"] in ("i8", "i8:i4")
    }
    assert {params["kv_format"] for _, _, _, params, _ in work if "kv_format" in params} == set(
        exporter.SERVING_KV_FORMATS
    ) == {"bf16", "fp8", "i8", "i8:i4"}
    for family, suffix, op, params, factory in work:
        if params.get("kv_format") not in ("i8", "i8:i4"):
            continue
        desc = expected.pop(f"{family}_{suffix}")
        assert (op, params) == (desc.op, desc.params)
        assert factory.keywords["live_rows"] == desc.live_rows
        if op == "kv_cache_write":
            assert factory.func is exporter._compile_plain_k1_write
            assert factory.args == (sys.modules["b12x.integration.cuteafd._nemochonk_k1"]._compile_rows,)
            assert factory.keywords["slot_dtype"] == params["slot_dtype"]
        else:
            assert factory.func is sys.modules["b12x.integration.cuteafd.nemochonk_attn"]._compile_sparse_mqa
            assert factory.keywords == {**params, "live_rows": desc.live_rows}
    assert not expected


def test_standalone_builder_preflight_covers_private_targets_only_when_requested_or_unfiltered():
    serving = set(exporter.required_builder_symbols(exporter.plan_programs(geometries="all")))
    private = set(exporter.required_builder_symbols(exporter.plan_programs(k1_only=True)))
    private.update(exporter.required_builder_symbols(exporter.plan_programs(bms_only=True)))
    assert len(private) == 5
    assert serving.isdisjoint(private)
    assert serving | private <= set(exporter.required_builder_symbols())


def test_k1_export_cli_is_separate_from_serving(tmp_path):
    path = tmp_path / "k1.json"
    args = ["--k1-only", "--dry-run", "--manifest", str(path)]
    exporter.main([*args, "--geometry", "flash2", "--decode-rows", "128", "--no-live"])
    manifest = json.loads(path.read_text())
    assert manifest["families"]["flash2"]["kv_formats"] == ["i8", "i8:i4", "i4"]
    assert all(
        not entry["name"].endswith("_live") and "_m64" not in entry["name"]
        for entry in manifest["programs"]
    )
    assert set(exporter.required_builder_symbols(exporter.plan_programs(k1_only=True))) == {
        ("b12x.integration.cuteafd._nemochonk_k1", "_compile_rows"),
        ("b12x.integration.cuteafd.nemochonk_attn", "_compile_sparse_mqa"),
    }
    for incompatible in (
        ["--kv-format", "fp8"], ["--include-dense-mqa"], ["--include-gdp-full"],
        ["--prefill-rows", "2048"], ["--core-view", "fp8-compact"],
    ):
        with pytest.raises(SystemExit):
            exporter.main([*args, *incompatible])


def test_target_bms_writer_export_matches_compiled_contract(tmp_path):
    path = tmp_path / "writers.json"
    args = ["--all", "--bms-writers-only", "--dry-run", "--manifest", str(path)]
    exporter.main(args)
    manifest = json.loads(path.read_text())
    assert manifest["capacities"]["decode_rows"] == 64
    assert all(f["kv_formats"] == ["i8:i4m", "i4m"] for f in manifest["families"].values())
    fixture = ROOT / "rust/crates/cuteafd-family-nemochonk/src/families/nemochonk/bms/writers.json"
    fields = ("name", "op", "params", "capacity_rows")
    expected = json.loads(fixture.read_text())
    assert len(expected) == 6
    assert [[p[k] for k in fields] for p in manifest["programs"]] == [[p[k] for k in fields] for p in expected]
    assert not any(p.op in exporter.BMS_WRITERS for p in exporter.plan_programs())
    for incompatible in (["--k1-only"], ["--kv-format", "i4"], ["--decode-rows", "128"], ["--include-dense-mqa"]):
        with pytest.raises(SystemExit):
            exporter.main([*args, *incompatible])


def test_target_bms_sparse_export(tmp_path):
    path = tmp_path / "bms.json"
    args = ["--all", "--bms-only", "--dry-run", "--manifest", str(path)]
    exporter.main(args)
    manifest = json.loads(path.read_text())
    assert manifest["capacities"]["decode_rows"] == 64
    plan = exporter.plan_programs(geometries="all", bms_only=True)
    assert [p["name"] for p in manifest["programs"]] == [d.name for d in plan]
    assert len(plan) == 24
    readers = [d for d in plan if d.op == "sparse_mqa"]
    assert {(d.params["kv_format"], d.params["num_q_heads"], d.max_rows, d.live_rows)
            for d in readers} == {
        (fmt, h, rows, live) for fmt in ("i4m", "i8:i4m") for h in (8, 16, 32)
        for rows, live in ((64, False), (64, True), (4096, False))
    }
    assert all(d.op in exporter.BMS_WRITERS or d.op == "sparse_mqa" for d in plan)
    assert set(exporter.required_builder_symbols(readers)) == {
        ("b12x.integration.cuteafd.nemochonk_attn", "_compile_sparse_mqa")
    }
    for incompatible in (["--bms-writers-only"], ["--decode-rows", "128"], ["--include-dense-mqa"]):
        with pytest.raises(SystemExit):
            exporter.main([*args, *incompatible])


def test_nemochonk_nano2_registered_in_dsv4_exporter_and_kernel_input_rules():
    """#1698: nemochonk_nano2 is wired alongside nemochonk_nano/flash/flash2 in export_b12x_dsv4_aot.py
    and kernel-input-rules.json so 2xRTX Nano coordinator builds export TP2 programs under the DSA guard."""
    import runpy

    dsv4 = runpy.run_path(str(ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"))
    assert dsv4["NEMOCHONK_GEOMETRIES"] == (
        "nemochonk_nano",
        "nemochonk_nano2",
        "nemochonk_flash",
        "nemochonk_flash2",
    )
    assert "nemochonk_nano2" in dsv4["VALID_GEOMETRIES"]

    rules = json.loads((ROOT / "scripts/build/kernel-input-rules.json").read_text(encoding="utf-8"))
    dsv4_dsa_rule = next(
        rule for rule in rules["scoped"]
        if "export_b12x_dsv4_aot.py" in rule.get("exporters", ())
        and "python/tools/lib/_dsa_topk_guard.py" in rule.get("patterns", ())
    )
    assert {"nemochonk_nano", "nemochonk_nano2", "nemochonk_flash", "nemochonk_flash2"} <= set(
        dsv4_dsa_rule["geometries"]
    )
