"""GLM 5.3 and Mistral Large 4 zero-waste ``*_live`` AOT export tests (#300 / #315).

Verifies ``python/tools/aot/live_programs/{glm,ml4}.py`` offline without SparkInfer or a GPU:
- ``live_programs.available_namespaces()`` discovers ``glm`` and ``ml4`` alongside ``glmf``;
- every emitted stem ends in ``_live`` with ``live_rows=True`` in both params and compiler kwargs;
- K2 MLA KV record variants place ``_kv{tag}`` before ``_m64_live`` (matching ``mla_record.rs``);
- FP8-base ``sparse_mla`` and ``sparse_mla_partial`` emit paired ``_m64_bf16_live`` alternates
  (matching ``attention.rs``), while K2 non-FP8 records emit a single reader;
- ModelOpt static W8A8 ``ffn_i*_pt_m64`` is never emitted as ``_live`` (fails closed in #343);
- ``ml4`` appends both ``ml4`` and ``ml42`` live programs plus context-split extras when enabled;
- ``glm`` deduplicates fused K8 live trellis programs against existing ``work`` entries.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path
import sys
import types

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT_DIR = ROOT / "python" / "tools" / "aot"


@dataclasses.dataclass(frozen=True)
class _Glm53Geom:
    name: str = "glm53"
    hidden: int = 6144
    heads: int = 64
    q_lora_rank: int = 2048
    kv_lora_rank: int = 512
    qk_nope_dim: int = 192
    qk_rope_dim: int = 64
    v_head_dim: int = 256
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    dense_inter: int = 12288
    moe_inter: int = 2048
    page_rows: int = 64

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_dim


@dataclasses.dataclass(frozen=True)
class _Ml4Geom:
    name: str = "mistral_large4"
    hidden: int = 6144
    heads: int = 64
    kv_lora_rank: int = 512
    qk_nope_dim: int = 64
    qk_rope_dim: int = 64
    v_head_dim: int = 128
    index_heads: int = 32
    index_head_dim: int = 128
    index_topk: int = 2048
    dense_inter: int = 24576
    moe_inter: int = 6144
    routed_experts: int = 128
    top_k: int = 4
    norm_eps: float = 1.0e-5
    index_norm_eps: float = 1.0e-6
    page_rows: int = 64


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("compile_"):
            return lambda *args, **kwargs: (self.__name__.rsplit(".", 1)[-1], name, args, kwargs)
        raise AttributeError(name)


@pytest.fixture()
def stub_b12x(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(AOT_DIR), *sys.path])
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", types.SimpleNamespace(REVISION="test"))
    pkg = types.ModuleType("b12x.integration.cuteafd")
    glm53 = _Glm53Geom()
    ml4_geom = _Ml4Geom()
    ml4_tp2 = dataclasses.replace(
        ml4_geom,
        name="mistral_large4_tp2",
        heads=ml4_geom.heads // 2,
        dense_inter=ml4_geom.dense_inter // 2,
        moe_inter=ml4_geom.moe_inter // 2,
    )
    pkg.GLM53 = glm53
    for name in (
        "glm_attention",
        "glm_ffn",
        "glm_indexer",
        "glm_sparse_mla",
        "mistral_large4",
        "context_split",
        "native_dense",
        "native_projection",
        "pointwise",
        "trellis_linear",
        "trellis_transform",
    ):
        mod = _StubModule(f"b12x.integration.cuteafd.{name}")
        setattr(pkg, name, mod)
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    pkg.mistral_large4.ML4 = ml4_geom
    pkg.mistral_large4.ML4_TP2 = ml4_tp2
    pkg.mistral_large4.rope_attention = lambda g: dataclasses.replace(g, name=f"{g.name}_rope")
    pkg.mistral_large4.nope_attention = lambda g: dataclasses.replace(g, name=f"{g.name}_nope")
    pkg.context_split.sparse_mla_partial_split_plan = lambda g, **kw: {
        (170, 1): 32,
        (170, 8): 8,
        (170, 64): 1,
        (188, 1): 32,
        (188, 8): 11,
        (188, 64): 4,
    }[(kw["sm_count"], kw["max_rows"])]

    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.integration", types.ModuleType("b12x.integration"))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", pkg)
    # Clear cached imports so fresh stub modules are used.
    for key in list(sys.modules):
        if key == "live_programs" or key.startswith("live_programs."):
            monkeypatch.delitem(sys.modules, key, raising=False)
    return types.SimpleNamespace(glm53=glm53, ml4=ml4_geom, ml4_tp2=ml4_tp2, pkg=pkg)


def test_live_programs_registry_discovers_glm_and_ml4(stub_b12x):
    import live_programs

    avail = live_programs.available_namespaces()
    assert {"glm", "glmf", "ml4"} <= set(avail)
    assert live_programs.parse_live_rows_namespaces("glm,ml4") == ("glm", "ml4")
    assert live_programs.parse_live_rows_namespaces("glm,ml4,glm") == ("glm", "ml4")
    assert set(live_programs.parse_live_rows_namespaces("all")) == set(avail)


def test_glm_live_programs_cover_all_decode_stages_k2_and_context_split(stub_b12x):
    import live_programs
    import live_programs.glm as glm_live

    kv = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")
    body = glm_live.glm_live_decode_programs(stub_b12x.glm53, 64, 1048576, kv, page_rows=64)
    stems = {stem: (op, params, thunk) for stem, op, params, thunk in body}
    assert len(stems) == len(body)
    expected_core = {
        "norm_live",
        "norm_head_split_live",
        "router_scores_live",
        "expert_input_quant_live",
        "producer_m64_live",
        "producer_bf16_m64_live",
        "index_producer_m64_live",
        "index_producer_bf16_m64_live",
        "o_m64_live",
        "o_bf16_m64_live",
        "ffn_i2048_m64_live",
        "ffn_i12288_m64_live",
        "ffn_i2048_bf16_m64_live",
        "ffn_i12288_bf16_m64_live",
        "index_topk_decode_m64_live",
        "sparse_mla_decode_m64_live",
        "sparse_mla_decode_m64_bf16_live",
    }
    assert expected_core <= set(stems)
    # Static per-tensor W8A8 dense FFN fails closed in #343 and must not be exported.
    assert not any("_pt_" in stem for stem in stems)
    # K2 record variants preserve `_kv{tag}_m64_live` naming and never emit `_bf16_live`.
    for tag in ("kvbf16", "kvi8", "kvi8_i8", "kvi4", "kvi4_i8"):
        assert f"producer_{tag}_m64_live" in stems
        assert f"producer_bf16_{tag}_m64_live" in stems
        assert f"sparse_mla_decode_{tag}_m64_live" in stems
        assert f"sparse_mla_decode_{tag}_m64_bf16_live" not in stems
    for stem, (op, params, thunk) in stems.items():
        assert stem.endswith("_live")
        assert params.get("live_rows") is True, stem
        _, _, _, kwargs = thunk(sm_count=188) if op == "sparse_mla" else thunk()
        assert kwargs.get("live_rows") is True, stem

    # Head-split subset (`glm2`).
    glm2 = dataclasses.replace(stub_b12x.glm53, heads=32, dense_inter=6144, moe_inter=1024)
    split = glm_live.glm_head_split_live_programs(glm2, 64, 1048576, kv, page_rows=64)
    split_stems = {stem for stem, *_ in split}
    assert {
        "producer_m64_live",
        "producer_bf16_m64_live",
        "producer_kvi8_m64_live",
        "o_m64_live",
        "o_bf16_m64_live",
        "ffn_i1024_m64_live",
        "ffn_i6144_m64_live",
        "sparse_mla_decode_m64_live",
        "sparse_mla_decode_m64_bf16_live",
        "sparse_mla_decode_kvbf16_m64_live",
    } <= split_stems
    assert "norm_live" not in split_stems
    assert "index_topk_decode_m64_live" not in split_stems

    # Stage programs (`glm_stage` & `glm2_stage`).
    stage_whole = dict((s, (o, p, t)) for s, o, p, t in glm_live.glm_stage_live_programs(stub_b12x.glm53, 64, kv))
    assert {
        "rank_pack_m64_live",
        "rank_pack_kvbf16_m64_live",
        "rank_pack_kvi8_i8_m64_live",
        "query_rope_m64_live",
        "index_post_m64_live",
        "absorb_m64_live",
        "absorb_bf16_m64_live",
        "values_m64_live",
        "values_bf16_m64_live",
        "swiglu_i2048_live",
        "swiglu_i12288_live",
    } <= set(stage_whole)
    stage_tp2 = {s for s, *_ in glm_live.glm_stage_live_programs(glm2, 64, kv)}
    assert {
        "query_rope_context_m64_live",
        "absorb_context_m64_live",
        "absorb_bf16_context_m64_live",
        "swiglu_i1024_live",
        "swiglu_i6144_live",
    } <= stage_tp2

    # Context-split decode extras (`scored_index_topk`, `dsa_candidate_merge`, `lse_combine2`, `sparse_mla_partial`).
    ctx_progs = glm_live.glm_context_split_live_programs(stub_b12x.glm53, 64, 1048576, kv, page_rows=64)
    ctx_map = {stem: (op, params, thunk) for stem, op, params, thunk in ctx_progs}
    assert {
        "scored_index_topk_decode_m64_live",
        "dsa_candidate_merge_live",
        "lse_combine2_live",
        "sparse_mla_partial_h0_s1_m64_live",
        "sparse_mla_partial_h0_s1_m64_bf16_live",
        "sparse_mla_partial_h32_s32_m64_live",
        "sparse_mla_partial_h32_s32_m64_bf16_live",
        "sparse_mla_partial_h0_s4_kvi8_m64_live",
    } <= set(ctx_map)
    for stem, (_, params, thunk) in ctx_map.items():
        assert params.get("live_rows") is True, stem
        _, _, _, kwargs = thunk()
        assert kwargs.get("live_rows") is True, stem

    # End-to-end append_live_work deduplicates fused K8 trellis entries cleanly.
    work = []
    ctx = live_programs.LiveExportContext(
        geometries=("glm", "glm2", "glm_stage", "glm2_stage", "dense_trellis_k6"),
        decode_rows=64,
        prefill_rows=4096,
        max_context=1048576,
        context_split="on",
        kv_caches={g: kv for g in ("glm", "glm2", "glm_stage", "glm2_stage")},
        dense_families=("glm",),
        glmf_wide_decode_rows=0,
        geometry_context=lambda _g, cap: cap,
        page_rows=64,
        args=None,
        props=None,
    )
    live_programs.append_live_programs(work, ("glm",), ctx)
    pairs = [(fam, stem) for fam, stem, *_ in work]
    assert len(pairs) == len(set(pairs)), "duplicate (family, stem) emitted"
    assert ("dense_trellis_k6", "trellis_glm_o_mcg_k8_fused_live") in pairs
    assert ("dense_trellis_k6", "trellis_glm_lm_head_mcg_k8_fused_live") not in pairs
    # Re-appending fused K8 must not duplicate existing entries.
    before = len(work)
    live_programs.append_live_programs(work, ("glm",), dataclasses.replace(ctx, geometries=("dense_trellis_k6",)))
    assert len(work) == before


def test_ml4_live_programs_cover_rope_nope_head_split_and_context_split(stub_b12x):
    import live_programs
    import live_programs.ml4 as ml4_live

    kv = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")
    body = ml4_live.ml4_live_decode_programs(stub_b12x.ml4, 64, 1048576, kv, page_rows=64)
    stems = {stem: (op, params, thunk) for stem, op, params, thunk in body}
    assert len(stems) == len(body)
    expected = {
        "norm_live",
        "index_kw_live",
        "router_scores_live",
        "expert_input_quant_live",
        "swiglu_i3072_live",
        "swiglu_i6144_live",
        "swiglu_i12288_live",
        "swiglu_i24576_live",
        "query_scale_m64_live",
        "query_scale_nope_m64_live",
        "rank_pack_m64_live",
        "rank_pack_nope_m64_live",
        "absorb_m64_live",
        "absorb_nope_m64_live",
        "index_post_m64_live",
        "index_post_nope_m64_live",
        "sparse_mla_decode_m64_live",
        "sparse_mla_decode_m64_bf16_live",
        "sparse_mla_nope_decode_m64_live",
        "sparse_mla_nope_decode_m64_bf16_live",
        "values_m64_live",
        "index_query_scale_m64_live",
        "index_q_m64_live",
        "index_layer_norm_m64_live",
        "index_topk_decode_m64_live",
    }
    assert expected <= set(stems)
    # RoPE keeps i8:bf16 / i8:i8 / i4:bf16 / i4:i8 distinct; NoPE collapses them onto i8 / i4.
    assert stems["rank_pack_kvi8_m64_live"][1]["kv_cache"] == "i8:bf16"
    assert stems["rank_pack_kvi4_m64_live"][1]["kv_cache"] == "i4:bf16"
    assert stems["rank_pack_kvi8_i8_m64_live"][1]["kv_cache"] == "i8:i8"
    assert stems["rank_pack_nope_kvi8_m64_live"][1]["kv_cache"] == "i8"
    assert stems["rank_pack_nope_kvi4_m64_live"][1]["kv_cache"] == "i4"
    assert "rank_pack_nope_kvi8_i8_m64_live" not in stems
    assert "sparse_mla_decode_kvi4_i8_m64_live" in stems
    assert "sparse_mla_nope_decode_kvi4_m64_live" in stems
    assert "sparse_mla_nope_decode_kvi4_i8_m64_live" not in stems
    # Drafter stays outside target bucketed graphs (ExactRowOutsideGraph).
    assert not any(stem.startswith("draft") for stem in stems)
    for stem, (op, params, thunk) in stems.items():
        assert stem.endswith("_live")
        assert params.get("live_rows") is True, stem
        _, _, _, kwargs = thunk(sm_count=188) if op == "sparse_mla" else thunk()
        assert kwargs.get("live_rows") is True, stem

    # End-to-end append_live_work emits ml4, ml42, and ml4 context-split entries.
    work = []
    ctx = live_programs.LiveExportContext(
        geometries=("ml4",),
        decode_rows=64,
        prefill_rows=4096,
        max_context=1048576,
        context_split="on",
        kv_caches={"ml4": kv},
        dense_families=("ml4",),
        glmf_wide_decode_rows=0,
        geometry_context=lambda _g, cap: cap,
        page_rows=64,
        args=None,
        props=None,
    )
    live_programs.append_live_programs(work, ("ml4",), ctx)
    pairs = [(fam, stem) for fam, stem, *_ in work]
    assert len(pairs) == len(set(pairs)), "duplicate (family, stem) emitted"
    assert ("ml42", "query_scale_context_m64_live") in pairs
    assert ("ml42", "absorb_nope_context_m64_live") in pairs
    assert ("ml42", "sparse_mla_nope_decode_m64_bf16_live") in pairs
    assert ("ml4", "scored_index_topk_decode_m64_live") in pairs
    assert ("ml4", "dsa_candidate_merge_live") in pairs
    assert ("ml4", "lse_combine2_live") in pairs
    assert ("ml4", "sparse_mla_partial_h0_s4_m64_live") in pairs
    assert ("ml4", "sparse_mla_partial_h0_s4_m64_bf16_live") in pairs
    assert ("ml4", "sparse_mla_nope_partial_h32_s4_m64_live") in pairs
    assert ("ml4", "sparse_mla_nope_partial_h32_s4_m64_bf16_live") in pairs
    assert ("ml4", "sparse_mla_nope_partial_h0_s4_kvi8_m64_live") in pairs


def test_glm_and_ml4_shared_live_twins_cover_fp8_bf16_k6_and_fused_k8_output(stub_b12x):
    """#309 + #315: glm/ml4 live namespaces wire `_shared.append_live_twins` over exact-row
    `native_attention`, `draft_bf16`, and `dense_trellis_k6` worklists (including canonicalized
    multi-family shared geometries) while keeping LM heads and prefill `m4096`/`_a8` out."""
    import export_b12x_dense_trellis_k6_aot as dense_aot
    import export_b12x_dsv4_aot as exporter
    import live_programs

    exact_work = []
    exact_work += [("native_attention", *item) for item in exporter.native_attention_programs()]
    exact_work += [("native_attention", *item) for item in exporter.native_attention_prefill_programs()]
    exact_work += [
        ("draft_bf16", f"k{k}_n{n}", "bf16_projection", {"max_rows": 4096},
         lambda k=k, n=n: exporter.compile_draft_bf16_projection(k, n))
        for k, n in sorted(exporter.draft_bf16_shapes())
    ]
    exact_work += [
        ("draft_bf16", f"k{k}_n{n}_f32", "bf16_projection", {"max_rows": 4096},
         lambda k=k, n=n: exporter.compile_draft_bf16_projection(k, n, "f32"))
        for n, k in sorted(exporter.native_attention_bf16_f32_shapes())
    ]
    # Multi-family trellis worklist: GLM precedes ML4 so shared shapes like (6144, 640, 1),
    # (6144, 6144, 1), and (6144, 12288, 1) carry canonical `glm_*` stems.
    exact_work += [
        ("dense_trellis_k6", *item)
        for item in dense_aot.programs(families=("kimik3", "glm", "ml4"), input_dtype="bf16")
    ]

    # 1. ML4-only live export over the multi-family worklist must still pick up canonicalized
    # `glm_*` shared K6 geometries, ML4 FP8 m64 (bf16 + f32), and ML4 BF16 kv_a (576 + 512).
    ml4_work = list(exact_work)
    ml4_ctx = live_programs.LiveExportContext(
        geometries=("ml4", "dense_trellis_k6"),
        decode_rows=64,
        prefill_rows=4096,
        max_context=1048576,
        context_split="on",
        kv_caches={"ml4": ("fp8",)},
        dense_families=("kimik3", "glm", "ml4"),
        glmf_wide_decode_rows=0,
        geometry_context=lambda _g, cap: cap,
        page_rows=64,
        args=None,
        props=None,
    )
    live_programs.append_live_programs(ml4_work, ("ml4",), ml4_ctx)
    ml4_added = ml4_work[len(exact_work):]
    ml4_names = {f"{fam}_{stem}": (op, params, thunk) for fam, stem, op, params, thunk in ml4_added}
    assert len(ml4_names) == len(ml4_added), "duplicate ML4 live entries"
    # Every ML4 native_attention shape (decode m64 only; never m4096 or _a8 or heads).
    ml4_fp8_expected = exporter.native_attention_shapes()["ml4"]
    ml4_fp8_live = {n for n in ml4_names if n.startswith("native_attention_")}
    for n, k in ml4_fp8_expected:
        assert f"native_attention_n{n}_k{k}_m64_live" in ml4_fp8_live
    assert "native_attention_n6144_k4096_m64_f32_live" in ml4_fp8_live
    assert "native_attention_n6144_k12288_m64_f32_live" in ml4_fp8_live
    assert not any("_m4096" in n or "_a8" in n or "n204800_" in n or "n154880_" in n for n in ml4_fp8_live)
    # ML4 BF16 RoPE + NoPE kv_a projections (no drafter-only k30720_n6144).
    assert "draft_bf16_k6144_n576_live" in ml4_names
    assert "draft_bf16_k6144_n512_live" in ml4_names
    assert "draft_bf16_k30720_n6144_live" not in ml4_names
    # ML4 K6 trellis cores (including canonicalized glm_* shared shapes!), inputs, and outputs.
    assert "dense_trellis_k6_trellis_ml4_q_mcg_live" in ml4_names
    assert "dense_trellis_k6_trellis_ml4_o_tp2_mul1_live" in ml4_names
    assert "dense_trellis_k6_trellis_glm_kv_a_padded_mcg_live" in ml4_names
    assert "dense_trellis_k6_trellis_glm_dense_gate_up_tp2_mcg_live" in ml4_names
    assert "dense_trellis_k6_trellis_input_k6144_bf16_live" in ml4_names
    assert "dense_trellis_k6_trellis_output_n6144_bf16_live" in ml4_names
    assert not any("lm_head" in n or "_k8_" in n for n in ml4_names if n.startswith("dense_trellis_k6_"))

    # 2. Combined GLM + ML4 live export over the multi-family worklist: deduplicated, covers
    # GLM FP8 + MC FP8 core m64, GLM BF16 + _f32, GLM fused K8 + K6 + output egress, and ML4.
    both_work = list(exact_work)
    both_ctx = live_programs.LiveExportContext(
        geometries=("glm", "glm2", "glm_stage", "glm2_stage", "ml4", "dense_trellis_k6"),
        decode_rows=64,
        prefill_rows=4096,
        max_context=1048576,
        context_split="on",
        kv_caches={g: ("fp8",) for g in ("glm", "glm2", "glm_stage", "glm2_stage", "ml4")},
        dense_families=("kimik3", "glm", "ml4"),
        glmf_wide_decode_rows=0,
        geometry_context=lambda _g, cap: cap,
        page_rows=64,
        args=None,
        props=None,
    )
    live_programs.append_live_programs(both_work, ("glm", "ml4"), both_ctx)
    both_added = both_work[len(exact_work):]
    both_names = {f"{fam}_{stem}": (op, params, thunk) for fam, stem, op, params, thunk in both_added}
    assert len(both_names) == len(both_added), "duplicate combined GLM+ML4 live entries"
    glm_fp8_expected = exporter.native_attention_shapes()["glm"] | exporter.mc_fp8_core_shapes()["glm"]
    for n, k in glm_fp8_expected | ml4_fp8_expected:
        assert f"native_attention_n{n}_k{k}_m64_live" in both_names
    assert "native_attention_n6144_k8192_m64_f32_live" in both_names
    assert "native_attention_n6144_k1024_m64_f32_live" in both_names
    assert "draft_bf16_k8192_n6144_f32_live" in both_names
    assert "draft_bf16_k6144_n576_live" in both_names
    assert "draft_bf16_k6144_n512_live" in both_names
    # Fused K8 gets fused live twin + shared output egress, NEVER non-fused K8 core twin.
    assert "dense_trellis_k6_trellis_glm_o_tp2_mcg_k8_fused_live" in both_names
    assert "dense_trellis_k6_trellis_glm_o_tp2_mcg_k8_live" not in both_names
    assert "dense_trellis_k6_trellis_glm_o_tp2_mcg_live" in both_names
    assert "dense_trellis_k6_trellis_output_n6144_bf16_live" in both_names
    assert not any("lm_head" in n or "kimi" in n for n in both_names if n.startswith("dense_trellis_k6_"))
    # Every shared twin's thunk invokes the live compiler with live_rows=True.
    for name, (op, params, thunk) in both_names.items():
        if name.startswith(("native_attention_", "draft_bf16_", "dense_trellis_k6_")):
            assert name.endswith("_live") and params.get("live_rows") is True, name
            _, _, _, kwargs = thunk()
            assert kwargs.get("live_rows") is True, name
            if op == "trellis_linear":
                assert params["max_rows"] == 64, name


@pytest.mark.parametrize("bad_rows", [0, 32, 128, True])
def test_glm_and_ml4_live_exports_reject_non_64_decode_rows(stub_b12x, bad_rows):
    """GLM 5.3 and ML4 runtime preflight require fixed ``*_m64_live`` names across
    body, TP2 head-split, stages, and context-split paths; non-64 ``--decode-rows``
    must fail fast with ``ValueError`` before mutating ``work``."""
    import live_programs
    import live_programs.glm as glm_live
    import live_programs.ml4 as ml4_live

    glm2 = dataclasses.replace(stub_b12x.glm53, heads=32, dense_inter=6144, moe_inter=1024)
    for fn in (
        lambda: glm_live.glm_live_decode_programs(stub_b12x.glm53, bad_rows, 1048576, ("fp8",), page_rows=64),
        lambda: glm_live.glm_head_split_live_programs(glm2, bad_rows, 1048576, ("fp8",), page_rows=64),
        lambda: glm_live.glm_stage_live_programs(stub_b12x.glm53, bad_rows, ("fp8",)),
        lambda: glm_live.glm_stage_live_programs(glm2, bad_rows, ("fp8",)),
        lambda: glm_live.glm_context_split_live_programs(stub_b12x.glm53, bad_rows, 1048576, ("fp8",), page_rows=64),
    ):
        with pytest.raises(ValueError, match="--decode-rows 64"):
            fn()

    for fn in (
        lambda: ml4_live.ml4_live_decode_programs(stub_b12x.ml4, bad_rows, 1048576, ("fp8",), page_rows=64),
        lambda: ml4_live.ml4_head_split_live_programs(stub_b12x.ml4_tp2, bad_rows, ("fp8",)),
        lambda: ml4_live.ml4_context_split_live_programs(stub_b12x.ml4, bad_rows, 1048576, ("fp8",), page_rows=64),
    ):
        with pytest.raises(ValueError, match="--decode-rows 64"):
            fn()

    glm_work = []
    glm_ctx = live_programs.LiveExportContext(
        geometries=("glm", "glm2", "glm_stage", "glm2_stage", "dense_trellis_k6"),
        decode_rows=bad_rows,
        prefill_rows=4096,
        max_context=1048576,
        context_split="on",
        kv_caches={g: ("fp8",) for g in ("glm", "glm2", "glm_stage", "glm2_stage")},
        dense_families=("glm",),
        glmf_wide_decode_rows=0,
        geometry_context=lambda _g, cap: cap,
        page_rows=64,
        args=None,
        props=None,
    )
    with pytest.raises(ValueError, match="--decode-rows 64"):
        live_programs.append_live_programs(glm_work, ("glm",), glm_ctx)
    assert glm_work == []

    ml4_work = []
    ml4_ctx = live_programs.LiveExportContext(
        geometries=("ml4", "dense_trellis_k6"),
        decode_rows=bad_rows,
        prefill_rows=4096,
        max_context=1048576,
        context_split="on",
        kv_caches={"ml4": ("fp8",)},
        dense_families=("ml4",),
        glmf_wide_decode_rows=0,
        geometry_context=lambda _g, cap: cap,
        page_rows=64,
        args=None,
        props=None,
    )
    with pytest.raises(ValueError, match="--decode-rows 64"):
        live_programs.append_live_programs(ml4_work, ("ml4",), ml4_ctx)
    assert ml4_work == []


def test_glm_and_ml4_share_shared_mla_kv_helper_and_bootstrap_pinned_sparkinfer(stub_b12x):
    import live_programs._shared as shared
    import live_programs.glm as glm_live
    import live_programs.ml4 as ml4_live

    assert callable(glm_live._bootstrap_pinned_sparkinfer)
    assert callable(ml4_live._bootstrap_pinned_sparkinfer)
    assert glm_live.mla_kv_live_variants is shared.mla_kv_live_variants
    assert ml4_live.mla_kv_live_variants is shared.mla_kv_live_variants
    assert not hasattr(glm_live, "_MLA_KV_FORMATS")
    assert not hasattr(ml4_live, "_MLA_KV_FORMATS")
    with pytest.raises(ValueError, match="expected \\*_live stem"):
        shared.mla_kv_live_variants([("producer_m64", "producer", {}, lambda **kw: kw)], ("bf16",), rope=True)


def test_glm_and_ml4_wide_decode_m128_live_twins_and_native_attention(stub_b12x):
    """#436 Track A: GLM 5.3 and Mistral Large 4 export complete *_m128_live twins for
    body, TP2 head split, stages, context split, router scores, ml4 index_q, and
    native_attention FP8 decode projections."""
    import export_b12x_dsv4_aot as exporter
    import live_programs
    import live_programs.glm as glm_live
    import live_programs.ml4 as ml4_live

    kv = ("fp8", "bf16", "i8")
    glm_body = {s: (o, p, t) for s, o, p, t in glm_live.glm_wide_live_decode_programs(
        stub_b12x.glm53, 64, 128, 1048576, kv, page_rows=64)}
    assert {
        "router_scores_m128_live", "producer_m128_live", "producer_bf16_m128_live",
        "producer_kvbf16_m128_live", "producer_kvi8_m128_live",
        "index_producer_m128_live", "index_producer_bf16_m128_live",
        "o_m128_live", "o_bf16_m128_live",
        "ffn_i2048_m128_live", "ffn_i12288_m128_live",
        "ffn_i2048_bf16_m128_live", "ffn_i12288_bf16_m128_live",
        "index_topk_decode_m128_live", "sparse_mla_decode_m128_live",
        "sparse_mla_decode_m128_bf16_live", "sparse_mla_decode_kvi8_m128_live",
    } <= set(glm_body)
    assert glm_body["sparse_mla_decode_m128_live"][1]["plan_capacity_rows"] == 64

    glm2 = dataclasses.replace(stub_b12x.glm53, heads=32, dense_inter=6144, moe_inter=1024)
    glm2_stems = {s for s, *_ in glm_live.glm_head_split_wide_live_programs(glm2, 64, 128, 1048576, kv, page_rows=64)}
    assert {"producer_m128_live", "o_m128_live", "ffn_i1024_m128_live", "ffn_i6144_m128_live",
            "sparse_mla_decode_m128_live", "sparse_mla_decode_m128_bf16_live"} <= glm2_stems

    glm_stage = {s for s, *_ in glm_live.glm_stage_wide_live_programs(stub_b12x.glm53, 64, 128, kv)}
    assert {"rank_pack_m128_live", "query_rope_m128_live", "index_post_m128_live",
            "absorb_m128_live", "values_m128_live"} <= glm_stage

    glm_ctx = {s: p for s, _, p, _ in glm_live.glm_context_split_wide_live_programs(
        stub_b12x.glm53, 64, 128, 1048576, kv, page_rows=64)}
    assert {"scored_index_topk_decode_m128_live", "sparse_mla_partial_h0_s4_m128_live",
            "sparse_mla_partial_h0_s4_m128_bf16_live", "sparse_mla_partial_h0_s4_kvi8_m128_live"} <= set(glm_ctx)
    assert glm_ctx["sparse_mla_partial_h0_s4_m128_live"]["row_caps"] == {"188": [64, 128]}

    ml4_body = {s: (o, p, t) for s, o, p, t in ml4_live.ml4_wide_live_decode_programs(
        stub_b12x.ml4, 64, 128, 1048576, kv, page_rows=64)}
    assert {
        "router_scores_m128_live", "index_q_m128_live", "index_query_scale_m128_live",
        "index_layer_norm_m128_live", "index_topk_decode_m128_live",
        "query_scale_m128_live", "query_scale_nope_m128_live",
        "rank_pack_m128_live", "rank_pack_nope_m128_live",
        "absorb_m128_live", "absorb_nope_m128_live",
        "index_post_m128_live", "index_post_nope_m128_live",
        "sparse_mla_decode_m128_live", "sparse_mla_decode_m128_bf16_live",
        "sparse_mla_nope_decode_m128_live", "sparse_mla_nope_decode_m128_bf16_live",
        "values_m128_live",
    } <= set(ml4_body)
    assert ml4_body["sparse_mla_decode_m128_live"][1]["plan_capacity_rows"] == 64

    ml42_stems = {s for s, *_ in ml4_live.ml4_head_split_wide_live_programs(stub_b12x.ml4_tp2, 64, 128, kv)}
    assert {"query_scale_context_m128_live", "absorb_nope_context_m128_live",
            "sparse_mla_nope_decode_m128_bf16_live", "values_m128_live"} <= ml42_stems

    ml4_ctx = {s for s, *_ in ml4_live.ml4_context_split_wide_live_programs(
        stub_b12x.ml4, 64, 128, 1048576, kv, page_rows=64)}
    assert {"scored_index_topk_decode_m128_live", "sparse_mla_partial_h0_s4_m128_live",
            "sparse_mla_nope_partial_h32_s4_m128_bf16_live"} <= ml4_ctx

    # Shared native_attention FP8 decode m128 (+ _f32) exact & live twins for both GLM and ML4.
    exact_work = [("native_attention", *item) for item in exporter.native_attention_programs()]
    exact_work += [("native_attention", *item) for item in exporter.native_attention_wide_decode_programs()]
    exact_names = {f"{fam}_{stem}" for fam, stem, *_ in exact_work}
    assert "native_attention_n2048_k6144_m128" in exact_names
    assert "native_attention_n6144_k4096_m128_f32" in exact_names
    work = list(exact_work)
    ctx = live_programs.LiveExportContext(
        geometries=("glm", "ml4"),
        decode_rows=64,
        prefill_rows=4096,
        max_context=1048576,
        context_split="on",
        kv_caches={"glm": ("fp8",), "ml4": ("fp8",)},
        dense_families=("glm", "ml4"),
        glmf_wide_decode_rows=0,
        geometry_context=lambda _g, cap: cap,
        page_rows=64,
        args=None,
        props=None,
    )
    live_programs.append_live_programs(work, ("glm", "ml4"), ctx)
    live_names = {f"{fam}_{stem}" for fam, stem, *_ in work[len(exact_work):]}
    assert "native_attention_n2048_k6144_m128_live" in live_names
    assert "native_attention_n6144_k4096_m128_f32_live" in live_names

