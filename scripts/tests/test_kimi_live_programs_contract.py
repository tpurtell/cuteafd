"""CPU-only contract tests for Kimi K3 / K3.1 zero-waste ``*_live`` AOT export catalog (#316)."""

from __future__ import annotations

import ast
import dataclasses
import importlib
from pathlib import Path
import sys
import types

import pytest
from capability_stub import capability_stub  # scripts/lib, on the path by conftest

ROOT = Path(__file__).resolve().parents[2]
AOT_DIR = ROOT / "python" / "tools" / "aot"
if str(AOT_DIR) not in sys.path:
    sys.path.insert(0, str(AOT_DIR))

import live_programs
from live_programs import LiveExportContext


class _Compilers(types.ModuleType):
    """Stub SparkInfer module whose ``compile_*`` functions record their call."""

    def __getattr__(self, name: str):
        if name.startswith("compile_"):
            return lambda *args, **kwargs: (self.__name__.rsplit(".", 1)[-1], name, args, kwargs)
        raise AttributeError(name)


@dataclasses.dataclass(frozen=True)
class _StubProgram:
    call: tuple
    geometry: dict
    operands: tuple = ()


@pytest.fixture()
def kimi_env(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(AOT_DIR), *sys.path])
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", types.SimpleNamespace(REVISION="test"))
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub())
    torch_stub = types.SimpleNamespace(uint8="uint8", bfloat16="bf16", float32="f32", int32="i32")
    monkeypatch.setitem(sys.modules, "torch", torch_stub)
    package = types.ModuleType("b12x.integration.cuteafd")
    for name in (
        "_kda_contract",
        "context_split",
        "glmf",
        "kimi_dsa",
        "kimi_mla",
        "kimi_residual",
        "kimi_split",
        "native_projection",
        "pointwise",
        "trellis_linear",
        "trellis_transform",
    ):
        mod = _Compilers(f"b12x.integration.cuteafd.{name}")
        setattr(package, name, mod)
        monkeypatch.setitem(sys.modules, mod.__name__, mod)

    class KimiGeometry(types.SimpleNamespace):
        @property
        def record_bytes(self):
            kv = getattr(self, "kv_cache", "bf16")
            if kv == "bf16":
                return 1152
            if kv == "fp8":
                return 656
            return 640

    package._kda_contract.KDAGeometry = lambda **kw: types.SimpleNamespace(**kw)
    package.kimi_dsa.KimiDsaGeometry = lambda: types.SimpleNamespace(
        index_heads=32,
        index_head_dim=128,
        index_topk=2048,
        index_norm_eps=1e-5,
        hidden=7168,
        q_lora_rank=1536,
        page_rows=64,
        sparse_mla_row_chunk_size=64,
    )
    package.kimi_mla.KimiMlaGeometry = lambda **kw: KimiGeometry(**kw)
    package.kimi_mla.kimi_context_heads_per_tile = lambda *, rows: 8
    for fn in ("compile_kimi_index_topk_aot", "compile_kimi_context_index_topk_aot"):
        setattr(
            package.kimi_dsa,
            fn,
            lambda *args, _fn=fn, **kw: _StubProgram(("kimi_dsa", _fn, args, kw), {}),
        )
    package.kimi_mla.compile_kimi_mla_partial_aot = lambda *args, **kw: _StubProgram(
        ("kimi_mla", "compile_kimi_mla_partial_aot", args, kw), dict(kw)
    )
    package.kimi_mla.compile_kimi_mla_packed_rank_norm_aot = lambda g, *args, **kw: _StubProgram(
        ("kimi_mla", "compile_kimi_mla_packed_rank_norm_aot", (g, *args), kw),
        dict(kw),
        operands=(
            types.SimpleNamespace(
                name="cache",
                dtype=torch_stub.uint8,
                role="inout",
                shape=f"[pages,64,{g.record_bytes}]",
            ),
        ),
    )

    monkeypatch.setitem(sys.modules, "b12x", types.ModuleType("b12x"))
    monkeypatch.setitem(sys.modules, "b12x.integration", types.ModuleType("b12x.integration"))
    monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd", package)
    import export_b12x_dsv4_aot as exporter

    return exporter


def _ctx(
    geometries: tuple[str, ...],
    *,
    decode_rows: int = 64,
    max_context: int = 1048576,
    kv_caches: dict[str, tuple[str, ...]] | None = None,
    dense_families: tuple[str, ...] = ("kimik3",),
    context_split_only: bool = False,
) -> LiveExportContext:
    kv = kv_caches if kv_caches is not None else {g: ("fp8",) for g in geometries}
    return LiveExportContext(
        geometries=geometries,
        decode_rows=decode_rows,
        prefill_rows=4096,
        max_context=max_context,
        context_split="on",
        kv_caches=kv,
        dense_families=dense_families,
        glmf_wide_decode_rows=128,
        geometry_context=lambda _name, default: default,
        page_rows=64,
        args=types.SimpleNamespace(context_split_only=context_split_only),
        props=types.SimpleNamespace(major=12, minor=0),
    )


def _stems(exporter, work: list) -> list[str]:
    return [exporter.program_stem(family, suffix, op) for family, suffix, op, *_ in work]


def test_kimik3_namespace_discovered_and_parsed():
    assert "kimik3" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("kimik3") == ("kimik3",)
    assert "kimik3" in live_programs.parse_live_rows_namespaces("all")
    mod = live_programs.load_namespace("kimik3")
    assert callable(mod.append_live_work)


def test_kimik3_full_catalog_stems_unique_decode_only_and_every_thunk_passes_live_rows(kimi_env):
    work: list = []
    ctx = _ctx(("kimik3", "kimik31", "kimi_split", "dense_trellis_k6"))
    live_programs.append_live_programs(work, ("kimik3",), ctx)
    stems = _stems(kimi_env, work)
    assert stems, "expected Kimi live programs"
    assert len(stems) == len(set(stems)), "duplicate live program stems"
    assert all(stem.endswith("_live") for stem in stems)

    for (family, suffix, op, params, thunk), stem in zip(work, stems):
        assert "kda_commit" not in stem
        assert "paged_staging_gather" not in stem
        assert "mla_draft" not in stem
        assert "dense_mla_extend" not in stem
        assert "index_topk_prefill" not in stem
        assert "router_scores" not in stem
        assert "expert_input_quant" not in stem
        if "_m4096_" in stem:
            assert "rank_norm" in stem, f"unexpected m4096 live program: {stem}"
        assert params.get("live_rows") is True, f"{stem} missing live_rows param"
        result = thunk()
        if isinstance(result, _StubProgram):
            _mod, _fn, _args, kw = result.call
            assert kw.get("live_rows") is True, f"{stem} compiler missing live_rows=True"
            if op == "mla_partial":
                assert kw.get("device_splits") is True
                assert kw.get("per_row_splits") is True
                assert params["per_row_splits"] is True
                assert result.geometry["per_row_splits"] is True
                assert result.geometry["context_heads_per_tile"] == [8] * kw["max_rows"]
            if op in ("index_topk", "scored_index_topk"):
                assert result.geometry["max_rows"] == kw["max_rows"]
                assert result.geometry["max_pages"] == kw["max_pages"]
                assert result.geometry["mode"] == "decode"
        else:
            _mod, _fn, _args, kw = result
            assert kw.get("live_rows") is True, f"{stem} compiler missing live_rows=True"

    expected_samples = {
        # Shared residual / Situ / BF16 FFN / RMSNorm / latent
        "kimik3_attn_res_c1_keep_append_live",
        "kimik3_attn_res_c9_add_live",
        "kimik3_attn_res_c8_add_append_live",
        "kimik3_attn_res_stream_c9_live",
        "kimik3_situ_i3072_live",
        "kimik3_situ_i6144_live",
        "kimik3_situ_i16896_live",
        "kimik3_situ_i33792_live",
        "kimik3_ffn_gate_up_i3072_live",
        "kimik3_ffn_gate_up_i3072_comp_live",
        "kimik3_ffn_down_i3072_live",
        "kimik3_rmsnorm_h3584_live",
        "kimik3_rmsnorm_h7168_live",
        "kimik3_latent_down_live",
        "kimik3_latent_up_live",
        # Stock MLA projections & packed rank norm
        "kimik3_mla_stock_qkv_m64_live",
        "kimik3_mla_stock_qkv_m128_live",
        "kimik3_mla_stock_query_h48_m64_live",
        "kimik3_mla_stock_query_h96_m128_live",
        "kimik3_mla_packed_rank_norm_m4096_live",
        "kimik3_mla_packed_rank_norm_fp8_m4096_live",
        "kimik31_mla_packed_rank_norm_m4096_live",
        "kimik31_mla_packed_rank_norm_fp8_m4096_live",
        # K3 decode/verify + context
        "kimik3_kda_m64_live",
        "kimik3_kda_m128_live",
        "kimik3_mla_output_m64_live",
        "kimik3_mla_output_h96_m128_live",
        "kimik3_dense_mla_decode_fp8_m64_live",
        "kimik3_dense_mla_verify_h96_m128_live",
        "kimik3_lse_combine2_live",
        "kimik3_mla_partial_fp8_h0_t8_m64_live",
        "kimik3_mla_partial_h48_t16_m128_live",
        # K3.1 decode/verify + DSA + context
        "kimik31_kda_m64_live",
        "kimik31_lse_combine2_live",
        "kimik31_dsa_candidate_merge_live",
        "kimik31_index_producer_m64_live",
        "kimik31_index_topk_decode_m64_live",
        "kimik31_scored_index_topk_decode_m128_live",
        "kimik31_sparse_mla_fp8_m64_live",
        "kimik31_sparse_mla_partial_fp8_h48_m128_live",
        # Unprefixed kimi_split
        "kda_output_h96_live",
        "kda_fused_h96_m64_live",
        "kda_fused_h96_m128_live",
        "kda_core_h48_m64_live",
        "kda_core_h96_m128_live",
        "mla_query_h48_m64_live",
        "mla_gate_output_h96_m128_live",
        "kimik31_mla_query_h48_m64_live",
        "kimik31_mla_gate_output_h96_m128_live",
        "mla_rank_norm_kv640_fp8_m4096_live",
        "kimik31_mla_rank_norm_kv576_m4096_live",
        # Fused K8 trellis live twins for kimik3 body shapes (excluding lm_head)
        "dense_trellis_k6_trellis_kda_qkvg_tp2_mcg_k8_fused_live",
        "dense_trellis_k6_trellis_mla_o_owned_mul1_k8_fused_live",
        "dense_trellis_k6_trellis_shared_down_tp2_mcg_k8_fused_live",
    }
    missing = expected_samples - set(stems)
    assert not missing, f"missing expected live stems: {sorted(missing)}"
    assert not any("lm_head" in s for s in stems), "lm_head runs eager outside bucketed graphs"


def test_kimik3_appends_shared_309_live_twins_from_exact_worklist(kimi_env):
    """#309 integration: Kimi exports shared native FP8, native BF16, and non-fused K6 trellis twins."""
    from functools import partial
    import export_b12x_dense_trellis_k6_aot as dense_aot

    work: list = []
    work += [("native_attention", *item) for item in kimi_env.native_attention_programs()]
    work += [("native_attention", *item) for item in kimi_env.native_attention_prefill_programs()]
    work.append((
        "native_attention",
        "n7168_k6144_m4096_static",
        "attention_projection",
        {"max_rows": 4096},
        partial(kimi_env.compile_native_attention_projection, 7168, 6144, 4096, "bf16", static=True),
    ))
    work += [
        (
            "draft_bf16",
            f"k{k}_n{n}",
            "bf16_projection",
            {"max_rows": 4096},
            partial(kimi_env.compile_draft_bf16_projection, k, n),
        )
        for k, n in sorted(kimi_env.draft_bf16_shapes())
    ]
    work += [
        (
            "draft_bf16",
            f"k{k}_n{n}_f32",
            "bf16_projection",
            {"max_rows": 4096},
            partial(kimi_env.compile_draft_bf16_projection, k, n, "f32"),
        )
        for n, k in sorted(kimi_env.native_attention_bf16_f32_shapes())
    ]
    work.append((
        "draft_bf16",
        "k6144_n7168_static",
        "bf16_projection",
        {"max_rows": 4096},
        partial(kimi_env.compile_draft_bf16_projection, 6144, 7168, static=True),
    ))
    work += [
        ("dense_trellis_k6", *item)
        for item in dense_aot.programs(families=("kimik3", "glmf"), input_dtype="bf16")
    ]
    exact_count = len(work)
    ctx = _ctx(("kimik3", "kimik31", "kimi_split", "dense_trellis_k6", "native_attention"),
               dense_families=("kimik3", "glmf"))
    live_programs.append_live_programs(work, ("kimik3",), ctx)
    added = work[exact_count:]
    stems = _stems(kimi_env, added)
    assert len(stems) == len(set(stems)), "duplicate stems after appending #309 twins"
    stem_set = set(stems)

    # 1. Native FP8 body shapes (both m64 and m4096, BF16 and F32 where present), no lm_head/_a8/_static.
    kimi_fp8 = kimi_env.native_attention_shapes()["kimik3"] | kimi_env.mc_fp8_core_shapes()["kimik3"]
    f32_fp8 = kimi_env.native_attention_f32_shapes() | kimi_env.mc_fp8_f32_shapes()
    expected_fp8 = {
        f"native_attention_n{n}_k{k}_m{rows}{'_f32' if out == 'f32' else ''}_live"
        for n, k in kimi_fp8
        for rows in (64, 4096)
        for out in (("bf16", "f32") if (n, k) in f32_fp8 else ("bf16",))
    }
    actual_fp8 = {s for s in stem_set if s.startswith("native_attention_")}
    assert actual_fp8 == expected_fp8
    assert not any("_a8" in s or "_static" in s or "163840" in s for s in actual_fp8)

    # 2. Native BF16 body shapes (q_b_proj and o_proj only), no unrelated drafter or _static entries.
    expected_bf16 = {
        "draft_bf16_k1536_n9216_live",
        "draft_bf16_k1536_n18432_live",
        "draft_bf16_k12288_n7168_live",
        "draft_bf16_k6144_n7168_live",
        "draft_bf16_k6144_n7168_f32_live",
    }
    actual_bf16 = {s for s in stem_set if s.startswith("draft_bf16_")}
    assert actual_bf16 == expected_bf16

    # 3. Non-fused K6 trellis cores + grouped KDA _g4_live (K6 & K8, at 64-row limit), inputs, and
    # body outputs; no lm_head or ungrouped non-fused K8 cores.
    live_cores = {
        kimi_env.program_stem(fam, suf, op): params
        for fam, suf, op, params, _ in added
        if fam == "dense_trellis_k6" and op == "trellis_linear"
    }
    assert live_cores
    ungrouped_cores = {s: p for s, p in live_cores.items() if p.get("groups", 1) == 1}
    grouped_cores = {s: p for s, p in live_cores.items() if p.get("groups", 1) == 4}
    assert ungrouped_cores
    assert all(p["bits"] == 6 and p["max_rows"] == 64 for p in ungrouped_cores.values())
    assert set(grouped_cores) == {
        "dense_trellis_k6_trellis_kda_qkvg_tp2_mcg_g4_live",
        "dense_trellis_k6_trellis_kda_qkvg_tp2_mul1_g4_live",
        "dense_trellis_k6_trellis_kda_qkvg_tp2_mcg_k8_g4_live",
        "dense_trellis_k6_trellis_kda_qkvg_tp2_mul1_k8_g4_live",
    }
    assert all(
        p["groups"] == 4 and p["max_rows"] == 64 and p["live_rows"] is True
        and p["input_features"] == 7168 and p["output_features"] == 6144 and p["sharded_side"] == 1
        for p in grouped_cores.values()
    )
    assert "dense_trellis_k6_trellis_kda_o_tp2_mcg_live" in ungrouped_cores
    assert "dense_trellis_k6_trellis_shared_down_owned_mul1_live" in ungrouped_cores
    assert not any("lm_head" in s for s in stem_set)
    # Every Kimi K6 input width + grouped _g4_live input/output transform has a live twin.
    for width in (1536, 3072, 3584, 6144, 7168, 12288):
        assert f"dense_trellis_k6_trellis_input_k{width}_bf16_live" in stem_set
    assert "dense_trellis_k6_trellis_input_k7168_bf16_g4_live" in stem_set
    for width in (640, 1536, 3072, 3584, 6144, 7168, 9216, 12288, 18432):
        assert f"dense_trellis_k6_trellis_output_n{width}_bf16_live" in stem_set
    assert "dense_trellis_k6_trellis_output_n6144_bf16_g4_live" in stem_set
    assert "dense_trellis_k6_trellis_output_n163840_f32_live" not in stem_set

    # Every newly added #309 twin thunk compiles with live_rows=True against stub b12x compilers.
    for fam, suf, op, params, thunk in added:
        if fam in ("native_attention", "draft_bf16") or op in ("trellis_linear", "trellis_input", "trellis_output"):
            assert params.get("live_rows") is True, f"{fam}_{suf}"
            res = thunk()
            assert res[3].get("live_rows") is True, f"{fam}_{suf} thunk missing live_rows=True"

    # Idempotence: a second append adds nothing.
    count_after = len(work)
    live_programs.append_live_programs(work, ("kimik3",), ctx)
    assert len(work) == count_after


def test_kimik31_only_package_includes_shared_kimik3_and_stock_projections(kimi_env):
    work: list = []
    ctx = _ctx(("kimik31",), dense_families=())
    live_programs.append_live_programs(work, ("kimik3",), ctx)
    stems = set(_stems(kimi_env, work))
    assert "kimik31_sparse_mla_fp8_m64_live" in stems
    assert "kimik3_attn_res_c1_keep_append_live" in stems
    assert "kimik3_mla_stock_qkv_m64_live" in stems
    assert "kimik3_mla_stock_query_h96_m128_live" in stems
    assert "kimik3_dense_mla_decode_fp8_m64_live" not in stems
    assert "kimik3_mla_packed_rank_norm_fp8_m4096_live" not in stems


def test_kimik3_context_split_only_emits_only_context_live(kimi_env):
    work: list = []
    ctx = _ctx(("kimik3",), dense_families=(), context_split_only=True)
    live_programs.append_live_programs(work, ("kimik3",), ctx)
    stems = set(_stems(kimi_env, work))
    assert "kimik3_lse_combine2_live" in stems
    assert "kimik3_mla_partial_fp8_h0_t8_m64_live" in stems
    assert "kimik3_mla_partial_h48_t16_m128_live" in stems
    assert all(s == "kimik3_lse_combine2_live" or s.startswith("kimik3_mla_partial") for s in stems)


@pytest.mark.parametrize("policy", [lambda *, rows: 8 if rows < 4 else 16, lambda *, rows: 16])
def test_kimik3_context_live_rejects_nonconstant_t8(kimi_env, monkeypatch, policy):
    package = sys.modules["b12x.integration.cuteafd"]
    monkeypatch.setattr(package.kimi_mla, "kimi_context_heads_per_tile", policy)
    ctx = _ctx(("kimik3",), dense_families=(), context_split_only=True)
    with pytest.raises(ValueError, match="constant t8"):
        live_programs.append_live_programs([], ("kimik3",), ctx)


def test_kimik3_integer_kv_variants_follow_k2_naming(kimi_env):
    kv = ("fp8", "i8", "i8:i8", "i4", "i4:i8")
    work: list = []
    ctx = _ctx(
        ("kimik3", "kimik31", "kimi_split"),
        kv_caches={"kimik3": kv, "kimik31": kv, "kimi_split": kv},
        dense_families=(),
    )
    live_programs.append_live_programs(work, ("kimik3",), ctx)
    stems = set(_stems(kimi_env, work))
    for tag in ("i8", "i8_i8", "i4", "i4_i8"):
        assert f"kimik3_dense_mla_decode_{tag}_m64_live" in stems
        assert f"kimik3_dense_mla_verify_h96_{tag}_m128_live" in stems
        assert f"kimik3_mla_partial_{tag}_h0_t8_m64_live" in stems
        assert f"kimik3_mla_packed_rank_norm_{tag}_m4096_live" in stems
        assert f"kimik31_mla_packed_rank_norm_{tag}_m4096_live" in stems
        assert f"kimik31_sparse_mla_{tag}_m64_live" in stems
        assert f"kimik31_sparse_mla_partial_{tag}_h48_m128_live" in stems
        assert f"mla_rank_norm_kv640_{tag}_m4096_live" in stems
        assert f"kimik31_mla_rank_norm_kv576_{tag}_m4096_live" in stems
    # Invoke integer packed rank norm thunks to verify cache ABI check executes cleanly.
    for family, suffix, op, _params, thunk in work:
        if op == "mla_packed_rank_norm" and "_i" in suffix:
            prog = thunk()
            assert prog.call[3]["live_rows"] is True


def test_kimik3_wide_bf16_shapes_match_non_live_exporter(kimi_env):
    kimik3_mod = importlib.import_module("live_programs.kimik3")
    work = kimik3_mod.kimik3_shared_live_programs()
    by_stem = {stem: params for stem, _op, params, _thunk in work}
    assert by_stem["ffn_gate_up_i3072_live"].get("wide") is True
    assert by_stem["ffn_down_i3072_live"].get("wide") is True
    assert by_stem["ffn_down_i6144_live"].get("wide") is True
    assert "wide" not in by_stem["ffn_gate_up_i6144_live"]
    assert by_stem["ffn_gate_up_i3072_comp_live"].get("compensated") is True
    assert by_stem["latent_down_live"].get("wide") is True
    assert by_stem["latent_up_live"].get("wide") is True


def test_kimik3_deduplicates_against_preexisting_fused_k8_work(kimi_env):
    work = [
        (
            "dense_trellis_k6",
            "trellis_kda_qkvg_tp2_mcg_k8_fused_live",
            "trellis_linear_fused",
            {"live_rows": True},
            lambda: None,
        )
    ]
    ctx = _ctx(("dense_trellis_k6",), dense_families=("kimik3",))
    live_programs.append_live_programs(work, ("kimik3",), ctx)
    stems = _stems(kimi_env, work)
    assert stems.count("dense_trellis_k6_trellis_kda_qkvg_tp2_mcg_k8_fused_live") == 1


def test_kimik3_live_compilers_accept_live_rows_in_pinned_sparkinfer():
    """Static AST signature check against the pinned third_party/sparkinfer submodule."""
    pinned = ROOT / "third_party" / "sparkinfer" / "b12x" / "integration" / "cuteafd"
    assert pinned.is_dir(), (
        "initialize the pinned third_party/sparkinfer submodule before running Kimi live contract tests"
    )
    expected = {
        "kimi_residual.py": [
            "compile_kimi_attn_res_rmsnorm_aot",
            "compile_kimi_attn_res_stream_aot",
            "compile_kimi_situ_aot",
            "compile_kimi_rmsnorm_aot",
        ],
        "kimi_mla.py": [
            "compile_kimi_mla_stock_qkv_aot",
            "compile_kimi_mla_stock_query_aot",
            "compile_kimi_mla_packed_rank_norm_aot",
            "compile_kimi_mla_output_aot",
            "compile_kimi_dense_mla_aot",
            "compile_kimi_mla_partial_aot",
        ],
        "kimi_dsa.py": [
            "compile_kimi_index_producer_aot",
            "compile_kimi_index_topk_aot",
            "compile_kimi_context_index_topk_aot",
            "compile_kimi_sparse_mla_aot",
            "compile_kimi_sparse_mla_partial_aot",
        ],
        "kimi_split.py": [
            "compile_kimi_kda_core_aot",
            "compile_kimi_mla_rank_norm_aot",
            "compile_kimi_mla_query_aot",
            "compile_kimi_mla_gate_output_aot",
        ],
        "context_split.py": [
            "compile_lse_combine2_aot",
            "compile_dsa_candidate_merge_aot",
        ],
        "pointwise.py": [
            "compile_bf16_projection_aot",
        ],
        "glmf.py": [
            "compile_glmf_kda_aot",
        ],
        "native_projection.py": [
            "compile_native_fp8_projection_aot",
            "compile_bf16_projection_aot",
        ],
        "trellis_linear.py": [
            "compile_trellis_linear_aot",
            "compile_trellis_linear_fused_aot",
        ],
        "trellis_transform.py": [
            "compile_trellis_input_aot",
            "compile_trellis_output_aot",
        ],
    }
    for rel, funcs in expected.items():
        tree = ast.parse((pinned / rel).read_text())
        by_name = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        for fn in funcs:
            assert fn in by_name, f"{rel} missing {fn}"
            arg_names = [a.arg for a in by_name[fn].args.args + by_name[fn].args.kwonlyargs]
            assert "live_rows" in arg_names, f"{rel}:{fn} missing live_rows kwarg"


def _exec_ast_symbols(source: Path, *, names: set[str], extra_scope: dict | None = None) -> dict:
    """Evaluate pure-Python top-level assignments and functions without importing CUDA/CuTe."""
    tree = ast.parse(source.read_text())
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in names for t in targets):
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
    scope = dict(extra_scope or {})
    exec(compile(ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[])), str(source), "exec"), scope)
    return scope


def test_kimik3_k8_shared_down_owned_unfused_edges_vs_fused_live_invariance(kimi_env, monkeypatch):
    """Pin Kimi K8 shared_down_owned (8, 7168, 6144) unfused 8/32/48 route edges vs fused K8 invariance.

    Unfused K8 ``shared_down_owned`` crosses decode route edges at 8, 32, and 48 rows in
    SparkInfer ``_native.py``, whereas fused K8 (``_fused_k8.py``) uses a single row-invariant
    reduction across ``1..=129`` (``decode_route_thresholds == []``) and is the sole K8 live
    program emitted for ``shared_down_owned``. Both ``off`` and ``on`` therefore route 1-RTX
    whole-FFN ``down`` through ``Projection::local`` / ``local_live`` (fused K8 <= 129 rows).
    """
    import export_b12x_dense_trellis_k6_aot as dense_aot

    b12x_root = ROOT / "third_party" / "sparkinfer" / "b12x"
    native_py = b12x_root / "gemm" / "trellis_linear" / "_native.py"
    glmf_k8_py = b12x_root / "gemm" / "trellis_linear" / "_glmf_k8.py"
    fused_k8_py = b12x_root / "gemm" / "trellis_linear" / "_fused_k8.py"
    trellis_aot_py = b12x_root / "integration" / "cuteafd" / "trellis_linear.py"

    fitq_py = b12x_root / "gemm" / "trellis_linear" / "_fitq.py"
    fitq_scope = _exec_ast_symbols(
        fitq_py,
        names={"FITQ_T4", "FITQ_T6", "FITQ_PLAIN8", "FITQ_Q4K6", "FITQ_BITS", "FITQ_CODEBOOKS", "is_fitq"},
    )
    glmf_scope = _exec_ast_symbols(
        glmf_k8_py,
        names={"_GLMF_K8_SHAPES", "is_glmf_k8_mcg", "glmf_k8_route_thresholds"},
        extra_scope=fitq_scope,
    )
    glmf_pkg = types.ModuleType("_kimi_contract_trellis")
    glmf_pkg.__path__ = []
    glmf_mod = types.ModuleType("_kimi_contract_trellis._glmf_k8")
    glmf_mod.is_glmf_k8_mcg = glmf_scope["is_glmf_k8_mcg"]
    glmf_mod.glmf_k8_route_thresholds = glmf_scope["glmf_k8_route_thresholds"]
    monkeypatch.setitem(sys.modules, "_kimi_contract_trellis", glmf_pkg)
    monkeypatch.setitem(sys.modules, "_kimi_contract_trellis._glmf_k8", glmf_mod)

    native_scope = _exec_ast_symbols(
        native_py,
        names={
            "_FOLDED_DECODE_ROWS",
            "_GEMINI_NARROW_ROWS",
            "_K6_NARROW_ROWS",
            "_K6_DECODE_ROWS",
            "_K6_WIDE2_ROWS",
            "_K6_WIDE3_ROWS",
            "_GROUPED_DECODE_ROWS",
            "_GROUPED_WIDE2_ROWS",
            "DECODE_ROWS_BY_SHAPE",
            "_K6_VERIFY_WIDE1",
            "_k6_selective_routes",
            "decode_rows",
            "decode_route_thresholds",
        },
        extra_scope={"__package__": "_kimi_contract_trellis", **fitq_scope},
    )
    trellis_scope = _exec_ast_symbols(
        trellis_aot_py,
        names={"ABI_VERSION", "CTAS_PER_SM", "geometry"},
        extra_scope=fitq_scope,
    )
    fused_scope = _exec_ast_symbols(fused_k8_py, names={"FUSED_DECODE_MAX_ROWS"})

    # 1. Unfused K8 shared_down_owned (bits=8, N=7168, K=6144, side=1) has route edges [8, 32, 48].
    assert ("shared_down_owned", 6144, 7168, 1) in dense_aot.KIMI_SHAPES
    assert native_scope["DECODE_ROWS_BY_SHAPE"][(8, 7168, 6144)] == (8, (1, 2))
    for codebook in ("mcg", "mul1"):
        g = trellis_scope["geometry"](
            6144,
            7168,
            bits=8,
            codebook=codebook,
            sharded_side=1,
            rotation_count=1,
            max_rows=4096,
            groups=1,
            input_dtype="bf16",
        )
        assert list(native_scope["decode_route_thresholds"](g)) == [8, 32, 48], (
            f"unfused K8 shared_down_owned ({codebook}) decode_route_thresholds drifted"
        )

    # 2. Fused K8 covers 1..=129 rows with a single route (decode_route_thresholds == []).
    assert fused_scope["FUSED_DECODE_MAX_ROWS"] == 129
    assert dense_aot.FUSED_K8_MAX_ROWS == 129
    assert (6144, 7168, 1) not in dense_aot.FUSED_K8_EXCLUDED

    fused_tree = ast.parse(fused_k8_py.read_text())
    fused_cls = next(
        n for n in fused_tree.body if isinstance(n, ast.ClassDef) and n.name == "FusedK8TrellisDecode"
    )
    exact_cap_fn = next(
        n for n in fused_cls.body if isinstance(n, ast.FunctionDef) and n.name == "exact_row_cap"
    )
    exact_cap_fn.decorator_list = []
    cap_scope: dict = {}
    exec(
        compile(ast.fix_missing_locations(ast.Module(body=[exact_cap_fn], type_ignores=[])), str(fused_k8_py), "exec"),
        cap_scope,
    )
    assert cap_scope["exact_row_cap"](types.SimpleNamespace(max_rows=129)) == 129

    aot_tree = ast.parse(trellis_aot_py.read_text())
    fused_aot_fn = next(
        n for n in aot_tree.body if isinstance(n, ast.FunctionDef) and n.name == "compile_trellis_linear_fused_aot"
    )
    compile_calls = [
        n for n in ast.walk(fused_aot_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "compile_program"
    ]
    assert len(compile_calls) == 1
    geom_kw = next(kw.value for kw in compile_calls[0].keywords if kw.arg == "geometry")
    assert isinstance(geom_kw, ast.Dict)
    thresholds_val = next(
        v for k, v in zip(geom_kw.keys, geom_kw.values)
        if isinstance(k, ast.Constant) and k.value == "decode_route_thresholds"
    )
    assert ast.literal_eval(thresholds_val) == [], "fused K8 must publish empty decode_route_thresholds"

    # 3. Export policy and live catalog emit fused_live at max_rows=129 and omit non-fused K8 live.
    policies = {
        p["codebook"]: p
        for p in dense_aot.row_policies(families=("kimik3",))
        if p["shape"] == "shared_down_owned" and p.get("bits", 6) == 8
    }
    assert set(policies) == {"mcg", "mul1"}
    for codebook, policy in policies.items():
        assert policy["fused_program"] == f"trellis_shared_down_owned_{codebook}_k8_fused"

    work: list = [
        ("dense_trellis_k6", *item)
        for item in dense_aot.programs(families=("kimik3",), input_dtype="bf16")
    ]
    exact_count = len(work)
    live_programs.append_live_programs(work, ("kimik3",), _ctx(("dense_trellis_k6",), dense_families=("kimik3",)))
    added_by_stem = {
        kimi_env.program_stem(fam, suf, op): (op, params, thunk)
        for fam, suf, op, params, thunk in work[exact_count:]
    }
    for codebook in ("mcg", "mul1"):
        fused_live_stem = f"dense_trellis_k6_trellis_shared_down_owned_{codebook}_k8_fused_live"
        assert fused_live_stem in added_by_stem, f"missing {fused_live_stem}"
        op, params, thunk = added_by_stem[fused_live_stem]
        assert op == "trellis_linear_fused"
        assert params == {
            "input_features": 6144,
            "output_features": 7168,
            "bits": 8,
            "codebook": codebook,
            "sharded_side": 1,
            "max_rows": 129,
            "input_dtype": "bf16",
            "output_dtype": "bf16",
            "live_rows": True,
        }
        _mod, fn, _args, kw = thunk()
        assert fn == "compile_trellis_linear_fused_aot"
        assert kw == params
        assert f"dense_trellis_k6_trellis_shared_down_owned_{codebook}_k8_live" not in added_by_stem


def test_kimik3_grouped_trellis_g4_live_contract_matches_pinned_sparkinfer(kimi_env, monkeypatch):
    """Pin Fix 1 (#316) _g4_live contracts against third_party/sparkinfer:
    - groups=4, live_rows=True admitted for K6 & K8 (mcg/mul1), max_rows=64, sharded_side=1
    - sharded_side=2 and max_rows > 64 rejected fail-closed
    - decode_route_thresholds == [16, 32, 48] (every rung aligned with [1,4,8,16,32,48,64])
    - C wrapper ABI arg counts: trellis_input=17, trellis_linear=19, trellis_output=16
    """
    b12x_root = ROOT / "third_party" / "sparkinfer" / "b12x"
    native_py = b12x_root / "gemm" / "trellis_linear" / "_native.py"
    glmf_k8_py = b12x_root / "gemm" / "trellis_linear" / "_glmf_k8.py"
    trellis_aot_py = b12x_root / "integration" / "cuteafd" / "trellis_linear.py"
    transform_aot_py = b12x_root / "integration" / "cuteafd" / "trellis_transform.py"

    fitq_py = b12x_root / "gemm" / "trellis_linear" / "_fitq.py"
    fitq_scope = _exec_ast_symbols(
        fitq_py,
        names={"FITQ_T4", "FITQ_T6", "FITQ_PLAIN8", "FITQ_Q4K6", "FITQ_BITS", "FITQ_CODEBOOKS", "is_fitq"},
    )
    glmf_scope = _exec_ast_symbols(
        glmf_k8_py,
        names={"_GLMF_K8_SHAPES", "is_glmf_k8_mcg", "glmf_k8_route_thresholds"},
        extra_scope=fitq_scope,
    )
    glmf_pkg = types.ModuleType("_kimi_g4_contract_trellis")
    glmf_pkg.__path__ = []
    glmf_mod = types.ModuleType("_kimi_g4_contract_trellis._glmf_k8")
    glmf_mod.is_glmf_k8_mcg = glmf_scope["is_glmf_k8_mcg"]
    glmf_mod.glmf_k8_route_thresholds = glmf_scope["glmf_k8_route_thresholds"]
    monkeypatch.setitem(sys.modules, "_kimi_g4_contract_trellis", glmf_pkg)
    monkeypatch.setitem(sys.modules, "_kimi_g4_contract_trellis._glmf_k8", glmf_mod)

    native_scope = _exec_ast_symbols(
        native_py,
        names={
            "LIVE_DECODE_MAX_ROWS",
            "_FOLDED_DECODE_ROWS",
            "_GEMINI_NARROW_ROWS",
            "_K6_NARROW_ROWS",
            "_K6_DECODE_ROWS",
            "_K6_WIDE2_ROWS",
            "_K6_WIDE3_ROWS",
            "_GROUPED_DECODE_ROWS",
            "_GROUPED_WIDE2_ROWS",
            "DECODE_ROWS_BY_SHAPE",
            "_K6_VERIFY_WIDE1",
            "_k6_selective_routes",
            "decode_rows",
            "decode_route_thresholds",
            "live_rows_unsupported",
        },
        extra_scope={"__package__": "_kimi_g4_contract_trellis", **fitq_scope},
    )
    trellis_scope = _exec_ast_symbols(
        trellis_aot_py,
        names={"ABI_VERSION", "CTAS_PER_SM", "geometry"},
        extra_scope=fitq_scope,
    )

    assert native_scope["LIVE_DECODE_MAX_ROWS"] == 64
    for bits in (6, 8):
        for codebook in ("mcg", "mul1"):
            g = trellis_scope["geometry"](
                7168,
                6144,
                bits=bits,
                codebook=codebook,
                sharded_side=1,
                rotation_count=4,
                max_rows=64,
                groups=4,
                input_dtype="bf16",
            )
            assert native_scope["live_rows_unsupported"](g) is None, (bits, codebook)
            assert list(native_scope["decode_route_thresholds"](g)) == [16, 32, 48], (bits, codebook)
            # Reject > 64 rows and sharded_side != 1 fail-closed.
            g_wide = {**g, "max_rows": 128}
            assert native_scope["live_rows_unsupported"](g_wide) is not None
            g_side2 = {**g, "sharded_side": 2}
            assert native_scope["live_rows_unsupported"](g_side2) is not None

    # AST-verify exact C wrapper arg counts (excluding self/module) on _Grouped*Live classes:
    # _GroupedInputLive: 14 ptrs + 2 scalars + 1 stream = 17
    # _GroupedPointersLive: 15 ptrs + 3 scalars + 1 stream = 19
    # _GroupedOutputLive: 13 ptrs + 2 scalars + 1 stream = 16
    def call_arg_names(source: Path, class_name: str) -> list[str]:
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
        call = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
        return [a.arg for a in call.args.args if a.arg != "self"]

    in_args = call_arg_names(transform_aot_py, "_GroupedInputLive")
    core_args = call_arg_names(trellis_aot_py, "_GroupedPointersLive")
    out_args = call_arg_names(transform_aot_py, "_GroupedOutputLive")
    assert len(in_args) == 17 and in_args[-4:] == ["live_rows_ptr", "rows", "cta_limit", "stream"]
    assert len(core_args) == 19 and core_args[-5:] == ["live_rows_ptr", "rows", "rotation_id", "cta_limit", "stream"]
    assert len(out_args) == 16 and out_args[-4:] == ["live_rows_ptr", "rows", "cta_limit", "stream"]
