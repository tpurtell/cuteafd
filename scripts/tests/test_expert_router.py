"""CPU contracts for the ungrouped Kimi gate and native wide dispatch."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("router_selftest", ROOT / "native/tests/expert_router_selftest.py")
ROUTER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ROUTER)


def test_kimi_gate_normalizes_uncorrected_scores_and_orders_ties():
    logits = np.zeros((2, 896), dtype=np.float32)
    logits[1] = np.linspace(-4, 4, 896, dtype=np.float32)
    correction = np.zeros(896, dtype=np.float32)
    correction[880:] = 3
    ids, weights = ROUTER.oracle(logits, correction)
    np.testing.assert_array_equal(ids[0], np.arange(880, 896))
    np.testing.assert_array_equal(ids[1], np.arange(895, 879, -1))
    np.testing.assert_array_equal(weights[0], np.full(16, 1 / 16, dtype=np.float32))
    scores = 1 / (1 + np.exp(-logits[1, ids[1]]))
    np.testing.assert_allclose(weights[1], scores / scores.sum(), rtol=2e-7)
    np.testing.assert_allclose(weights.sum(-1), 1, rtol=2e-7)


def test_kimi_gate_zero_scores_and_low_id_ties():
    ids, weights = ROUTER.oracle(np.full((1, 896), -1000, dtype=np.float32),
                                 np.zeros(896, dtype=np.float32))
    np.testing.assert_array_equal(ids[0], np.arange(16))
    np.testing.assert_array_equal(weights, 0)


def test_existing_selector_definitions_are_unchanged():
    # Pin retained selectors; V4.1 score projection now belongs to the AOT router.
    source = (ROOT / "native/shared/cuda/expert_router.cu").read_text()
    existing = source[source.index("// Top-k with warp-shuffle argmax rounds."):
                      source.index("// Wide sigmoid/sqrtsoftplus routing")]
    assert hashlib.sha256(existing.encode()).hexdigest() == (
        "14669d34f6d106950fe3f16036faee295e7f33b23c2ad49d138f888e2e1d3a74")


def test_ergo_ordered_route_slots_are_a_separate_native_selector():
    source = (ROOT / "native/shared/cuda/expert_router.cu").read_text()
    # Ergo has a fixed 256-expert/top-8 ordered-slot ABI; its BF16 rounding
    # must never affect V4/GLM/etc. Keep the unmodified selectors' SHA guard
    # above, and ensure there is exactly one launch of this separate kernel.
    ergo = source[source.index("void __launch_bounds__(512) select_ergo_kernel"):
                  source.index("bool span(")]
    assert "constexpr int experts=256,topk=8;" in ergo
    assert "constexpr float scale=2.8284271247461903f;" in ergo
    assert "routing[row*8+slot] = __bfloat162float(__float2bfloat16_rn(weight));" in ergo
    wrapper = source[source.index('extern "C" int32_t cuteafd_ergo_router_select('):
                     source.index('extern "C" int32_t cuteafd_router_select_softmax(')]
    assert "select_ergo_kernel<<<rows,512,0," in wrapper
    assert "select_fast_kernel" not in wrapper
    assert source.count("select_ergo_kernel<<<") == 1

def test_ergo_live_selector_is_the_exact_selector_behind_a_live_row_guard():
    import re
    source = (ROOT / "native/shared/cuda/expert_router.cu").read_text()
    def body(start):
        text = source[source.index(start):]
        text = text[text.index("{") + 1:text.index("\n}\n")]
        # The live kernel spells the warp argmax through the shared helper.
        loop = re.compile(r"for\(int offset=16;offset;offset>>=1\) \{\s*const float ov=__shfl_down_sync"
                          r"\(0xffffffffu,v,offset\);\s*const uint32_t oi=__shfl_down_sync\(0xffffffffu,i,offset\);"
                          r"\s*if\(ov>v \|\| \(ov==v && oi<i\)\) \{v=ov;i=oi;\}\s*\}")
        text = loop.sub("warp_argmax_reduce(v,i);", text)
        text = re.sub(r"//[^\n]*", "", text)
        return [line.strip() for line in text.splitlines() if line.strip()]
    exact = body("void __launch_bounds__(512) select_ergo_kernel(")
    live = body("void __launch_bounds__(512) select_ergo_live_kernel(")
    guard = "if(inactive_live_row(row,tid,topk,live_rows_ptr,ids,routing)) return;"
    assert live.count(guard) == 1 and live.index(guard) == 3, "padded rows exit before any read"
    live.remove(guard)
    assert live == exact, "a live row runs the exact selector's arithmetic"
    wrapper = source[source.index('extern "C" int32_t cuteafd_ergo_router_select_live('):]
    wrapper = wrapper[:wrapper.index("\n}\n")]
    assert "if(!live_rows_ptr) return cuteafd_ergo_router_select(logits,bias,ids,weights,rows,stream);" in wrapper
    assert "valid_live_router_buffers(logits,ids,weights,rows,256,8,live_rows_ptr)" in wrapper
    assert source.count("select_ergo_live_kernel<<<") == 1
    header = (ROOT / "native/shared/include/cuteafd_router.h").read_text()
    assert "cuteafd_ergo_router_select_live(" in header


def test_v41_projection_uses_aot_without_native_score_fallback():
    source = (ROOT / "native/shared/cuda/expert_router.cu").read_text()
    router = source[source.index('extern "C" int32_t cuteafd_v41_router('):
                    source.index('extern "C" int32_t cuteafd_v41_router_select_logits(')]
    assert "cuteafd_v41_router_scores_aot(hidden,weight,scores,rows,experts,stream)" in router
    assert "return cudaErrorNotSupported;" in router
    for obsolete in ("score_kernel", "score_rows_kernel", "kScoreRowsMax", "MIN_ROWS"):
        assert obsolete not in source


def _parse_fork_v41_router_skinny_max_rows() -> int:
    import ast

    path = ROOT / "third_party/sparkinfer/b12x/moe/_shared/v41_router.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "V41_ROUTER_SKINNY_MAX_ROWS":
                    value = ast.literal_eval(node.value)
                    assert isinstance(value, int)
                    return value
    raise AssertionError(f"V41_ROUTER_SKINNY_MAX_ROWS not found in {path}")


def _parse_engine_v41_router_skinny_cap(source: str) -> int:
    import re

    router = source[source.index('extern "C" int32_t cuteafd_v41_router('):
                    source.index('extern "C" int32_t cuteafd_v41_router_select_logits(')]
    matches = re.findall(r"if\s*\(\s*rows\s*<=\s*(\d+)\s*\)", router)
    assert len(matches) == 1, f"expected one skinny threshold in cuteafd_v41_router, found {matches}"
    return int(matches[0])


def test_v41_skinny_activation_is_fused_before_selection():
    source = (ROOT / "native/shared/cuda/expert_router.cu").read_text()
    router = source[source.index('extern "C" int32_t cuteafd_v41_router('):
                    source.index('extern "C" int32_t cuteafd_v41_router_select_logits(')]
    assert "if(rows<=256)" in router
    assert "select_fast_kernel<false>" in router
    assert "select_fast_kernel<true>" in router
    exporter = (ROOT / "python/tools/aot/export_b12x_v41_router_aot.py").read_text()
    assert "compile_v41_router_scores_aot(experts=experts, activated=True)" in exporter
    assert "V41_ROUTER_SKINNY_MAX_ROWS" in exporter


def test_v41_router_skinny_cap_matches_fork_constant():
    """Drift guard: engine activation threshold in native/shared/cuda/expert_router.cu
    must match V41_ROUTER_SKINNY_MAX_ROWS in third_party/sparkinfer/b12x/moe/_shared/v41_router.py.
    If they diverge while export_b12x_v41_router_aot.py exports activated=True, rows between
    the two caps either double-apply sqrtsoftplus or skip activation entirely."""
    fork_cap = _parse_fork_v41_router_skinny_max_rows()
    engine_source = (ROOT / "native/shared/cuda/expert_router.cu").read_text()
    engine_cap = _parse_engine_v41_router_skinny_cap(engine_source)
    assert engine_cap == fork_cap == 256, (
        f"V4.1 router skinny cap drift: native/shared/cuda/expert_router.cu has rows<={engine_cap}, "
        f"but third_party/sparkinfer/b12x/moe/_shared/v41_router.py defines V41_ROUTER_SKINNY_MAX_ROWS={fork_cap}"
    )


def test_v41_hc_lagged_cap_matches_decode_ceiling():
    """Drift guard: hc_lagged max rows in v41_fp8.cc, v41_hc.rs and export_b12x_v41_fp8_aot.py
    must cover the full V4.1 decode/verify ceiling (256) so verify waves 81..256 never fall
    back to non-row-invariant hc_mixes_workspace."""
    fp8_cc = (ROOT / "native/families/deepseek_v41/src/v41_fp8.cc").read_text()
    hc_rs = (ROOT / "rust/crates/cuteafd-ffi/src/families/deepseek_v41/v41_hc.rs").read_text()
    exporter = (ROOT / "python/tools/aot/export_b12x_v41_fp8_aot.py").read_text()
    assert "if(rows<1 || rows>256 || scratch_bytes<uint64_t(rows)*8000)" in fp8_cc
    assert "if rows > 256 {" in hc_rs
    assert "'max_rows': 256" in exporter


def test_native_wide_dispatch_and_reducer_width():
    source = (ROOT / "native/shared/cuda/expert_router.cu").read_text()
    assert "experts>1024 || topk<1 || topk>16" in source
    assert "tid2eid && (sigmoid || experts>512 || topk>8)" in source
    assert "else if(experts>512 || topk>8)" in source
    assert "select_wide_kernel<true><<<rows,1024,0,s>>>" in source
    assert "select_wide_kernel<false><<<rows,1024,0,s>>>" in source
    hidden = (ROOT / "native/shared/cuda/expert_hidden.cuh").read_text()
    for width in (3584, 4608):
        assert f"CUTEAFD_HIDDEN_CASE({width}, __VA_ARGS__)" in hidden


def test_v41_reference_qualifier_parses_optional_library():
    path = ROOT / "python/tools/qualify/deepseek_v41/qualify_v41_router_native_abi.py"
    spec = importlib.util.spec_from_file_location("v41_native_abi", path)
    qualifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qualifier)
    base = ["--native-lib", "/candidate.so", "--output", "/result.json"]
    assert qualifier.parse_args(base).reference_native_lib is None
    args = qualifier.parse_args(base + ["--reference-native-lib", "/reference.so"])
    assert args.native_lib == Path("/candidate.so")
    assert args.reference_native_lib == Path("/reference.so")


def test_v41_reference_qualifier_compares_all_fields_bitwise(monkeypatch):
    import sys
    from types import SimpleNamespace
    import pytest

    path = ROOT / "python/tools/qualify/deepseek_v41/qualify_v41_router_native_abi.py"
    spec = importlib.util.spec_from_file_location("v41_native_abi_compare", path)
    qualifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(qualifier)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(int32=np.int32, equal=np.array_equal))
    reference = [np.zeros((2, 4), dtype=np.float32), np.zeros((2, 3), dtype=np.int32),
                 np.ones((2, 3), dtype=np.float32)]
    actual = [value[:1].copy() for value in reference]
    qualifier.assert_outputs_bitwise(actual, reference, 128, 1)
    for index, name in enumerate(("scores", "ids", "routing")):
        changed = [value.copy() for value in actual]
        changed[index].view(np.int32)[0, 0] ^= 1
        with pytest.raises(AssertionError) as error:
            qualifier.assert_outputs_bitwise(changed, reference, 128, 1)
        assert error.value.args[0] == (128, 1, name)
    signed_zero = [value.copy() for value in actual]
    signed_zero[0][0, 0] = -0.0
    with pytest.raises(AssertionError):
        qualifier.assert_outputs_bitwise(signed_zero, reference, 128, 1)


def test_grouped_router_ling_shape_and_general_shapes():
    rng = np.random.default_rng(504)
    for experts, n_group, topk_group, topk, scale in (
        (512, 8, 4, 8, 2.5),
        (256, 8, 4, 8, 2.5),
        (128, 4, 2, 4, 1.5),
        (64, 4, 2, 2, 2.0),
        (160, 8, 3, 6, 1.0),
    ):
        logits = rng.standard_normal((16, experts), dtype=np.float32) * 2.0
        bias = rng.standard_normal(experts, dtype=np.float32) * 0.25
        ids, weights = ROUTER.oracle_grouped(
            logits, bias, topk=topk, n_group=n_group, topk_group=topk_group, scale=scale, sigmoid=True
        )
        assert ids.shape == (16, topk)
        assert weights.shape == (16, topk)
        group_size = experts // n_group
        for r in range(16):
            # At most topk_group distinct groups may appear in any row's selected experts.
            assert len(set((ids[r] // group_size).tolist())) <= topk_group
            assert len(set(ids[r].tolist())) == topk
        np.testing.assert_allclose(weights.sum(axis=-1), scale, rtol=3e-6, atol=2e-7)


def test_grouped_router_ties_negative_biases_and_top2_vs_top1():
    # Group 1 & Group 2 tie at top-2 sum = -3.0 (Group 1 wins lower index).
    # Group 3 has single highest expert (+0.25), but top-2 sum = -9.25 (excluded!).
    logits = np.zeros((1, 16), dtype=np.float32)
    bias = np.array(
        [-5, -5, -5, -5, -2, -2, -10, -10, -2, -2, -3, -3, -0.25, -10, -10, -10],
        dtype=np.float32,
    )
    ids, weights = ROUTER.oracle_grouped(logits, bias, topk=4, n_group=4, topk_group=1, scale=2.5)
    np.testing.assert_array_equal(ids[0], np.array([4, 5, 6, 7]))
    np.testing.assert_allclose(weights[0], np.full(4, 2.5 / 4, dtype=np.float32), rtol=2e-7)

    # Zero-sum underflow (-1000 logits -> scores 0 -> weights 0 without NaN).
    ids_z, weights_z = ROUTER.oracle_grouped(
        np.full((2, 512), -1000.0, dtype=np.float32),
        np.zeros(512, dtype=np.float32),
        topk=8, n_group=8, topk_group=4, scale=2.5,
    )
    np.testing.assert_array_equal(ids_z[0], np.arange(8))
    np.testing.assert_array_equal(weights_z, 0.0)


def test_grouped_router_n_group_1_parity_and_batch_bitwise_invariance():
    rng = np.random.default_rng(5041)
    logits = rng.standard_normal((128, 512), dtype=np.float32) * 2.5
    bias = rng.standard_normal(512, dtype=np.float32) * 0.2

    # n_group=1 matches existing ungrouped oracle bitwise.
    ref_ids, ref_w = ROUTER.oracle(logits, bias, topk=8, scale=2.5, sigmoid=True)
    grp_ids, grp_w = ROUTER.oracle_grouped(logits, bias, topk=8, n_group=1, topk_group=1, scale=2.5)
    np.testing.assert_array_equal(grp_ids, ref_ids)
    np.testing.assert_array_equal(grp_w.view(np.uint32), ref_w.view(np.uint32))

    # Batch-size bitwise invariance across M=1 vs M=64 vs M=128 on Ling 512/8/4/8.
    b128_ids, b128_w = ROUTER.oracle_grouped(logits, bias, topk=8, n_group=8, topk_group=4, scale=2.5)
    b64_ids, b64_w = ROUTER.oracle_grouped(logits[:64], bias, topk=8, n_group=8, topk_group=4, scale=2.5)
    for row in (0, 1, 7, 63):
        s_ids, s_w = ROUTER.oracle_grouped(logits[row:row + 1], bias, topk=8, n_group=8, topk_group=4, scale=2.5)
        np.testing.assert_array_equal(b64_ids[row], s_ids[0])
        np.testing.assert_array_equal(b128_ids[row], s_ids[0])
        np.testing.assert_array_equal(b64_w[row].view(np.uint32), s_w[0].view(np.uint32))
        np.testing.assert_array_equal(b128_w[row].view(np.uint32), s_w[0].view(np.uint32))


def test_grouped_router_rejects_invalid_params():
    import pytest

    logits = np.zeros((1, 16), dtype=np.float32)
    bias = np.zeros(16, dtype=np.float32)
    for kwargs in (
        dict(topk=2, n_group=0, topk_group=1),
        dict(topk=2, n_group=3, topk_group=1),
        dict(topk=2, n_group=4, topk_group=0),
        dict(topk=2, n_group=4, topk_group=5),
        dict(topk=2, n_group=16, topk_group=4),  # group_size == 1 < 2
        dict(topk=5, n_group=8, topk_group=2),   # topk > 2 * 2
        dict(topk=2, n_group=4, topk_group=2, scale=float("nan")),
    ):
        with pytest.raises(ValueError):
            ROUTER.oracle_grouped(logits, bias, **kwargs)


def test_grouped_router_is_separate_tu_and_row_invariant():
    header = (ROOT / "native/shared/include/cuteafd_router.h").read_text()
    assert "cuteafd_router_select_grouped(" in header
    assert "cuteafd_router_select_grouped_live(" in header

    cmake = (ROOT / "native/CMakeLists.txt").read_text()
    assert "shared/cuda/expert_router_grouped.cu" in cmake

    grouped = (ROOT / "native/shared/cuda/expert_router_grouped.cu").read_text()
    assert 'extern "C" int32_t cuteafd_router_select_grouped(' in grouped
    assert 'extern "C" int32_t cuteafd_router_select_grouped_live(' in grouped
    # Null live_rows_ptr must dispatch to the exact-row entry point.
    live_fn = grouped[grouped.index('extern "C" int32_t cuteafd_router_select_grouped_live('):]
    assert "if (!live_rows_ptr)" in live_fn
    assert "return cuteafd_router_select_grouped(" in live_fn
    # Padded rows must exit before reading logits or bias.
    kernel = grouped[grouped.index("select_grouped_kernel("):grouped.index("bool span(")]
    assert kernel.index("inactive_live_row(") < kernel.index("scores[row * experts + tid]")
    # Kernel launch template must depend only on static geometry, never on rows.
    launcher = grouped[grouped.index("int32_t launch_grouped("):grouped.index("}  // namespace")]
    assert "rows <=" not in launcher and "rows >" not in launcher and "rows<" not in launcher and "rows>" not in launcher


def test_grouped_router_cross_language_golden_digest():
    """Bit-exact FNV-1a digest matching Rust cuteafd_core::router and C++/CUDA selftest."""
    rows, experts = 4, 512
    logits = np.zeros((rows, experts), dtype=np.float32)
    bias = np.array(
        [((e // 64) * 3 + ((e % 64) % 7) - 12) * 0.0625 for e in range(experts)],
        dtype=np.float32,
    )
    logits[1, :] = -1000.0
    logits[1, 0] = 1000.0
    for g in (2, 3, 5, 7):
        logits[1, g * 64 + 5] = 1000.0
        logits[1, g * 64 + 37] = 1000.0
    logits[2, :] = -1000.0
    logits[3, ::16] = 1000.0

    with np.errstate(over="ignore"):
        scores = (np.float32(1) / (np.float32(1) + np.exp(-logits))).astype(np.float32)
    ids, weights = ROUTER.oracle_grouped(logits, bias, topk=8, n_group=8, topk_group=4, scale=2.5, sigmoid=True)

    h = 0xcbf29ce484222325
    mask = 0xffffffffffffffff
    for arr in (scores.view(np.uint32).ravel(), ids.astype(np.uint32).ravel(), weights.view(np.uint32).ravel()):
        for word in arr.tolist():
            for shift in (0, 8, 16, 24):
                h ^= (word >> shift) & 0xff
                h = (h * 0x100000001b3) & mask
    assert h == 0x07c9a224040682e3, f"expected 0x07c9a224040682e3, got 0x{h:016x}"


def test_grouped_router_non_finite_total_ordering_and_eligible_group_isolation():
    # Case A (Review #1449 I4): 64 experts, 2 surviving groups, top_k=1, zero logits,
    # NaN bias at expert 0, positive bias at expert 32 -> must select expert 32.
    logits_a = np.zeros((1, 64), dtype=np.float32)
    bias_a = np.zeros(64, dtype=np.float32)
    bias_a[0] = np.nan
    bias_a[32] = 1.0
    for n_group, topk_group in ((2, 2), (4, 2)):
        ids_a, w_a = ROUTER.oracle_grouped(
            logits_a, bias_a, topk=1, n_group=n_group, topk_group=topk_group, scale=2.5
        )
        np.testing.assert_array_equal(ids_a[0], np.array([32]))
        np.testing.assert_allclose(w_a[0], np.array([2.5], dtype=np.float32), rtol=2e-7)

    # Case B (Review #1449 I7): active row with all-NaN logits deterministically picks lowest
    # eligible indices 0..top_k without error across both n_group<=32 and many-group shapes.
    for experts, n_group, topk_group, topk in (
        (512, 8, 4, 8),
        (512, 64, 16, 8),
        (64, 4, 2, 2),
        (1024, 512, 16, 16),
    ):
        ids_b, w_b = ROUTER.oracle_grouped(
            np.full((1, experts), np.nan, dtype=np.float32),
            np.zeros(experts, dtype=np.float32),
            topk=topk, n_group=n_group, topk_group=topk_group, scale=2.5,
        )
        np.testing.assert_array_equal(ids_b[0], np.arange(topk))
        assert np.isnan(w_b).all()

    # Case C (Review #1449 I6): eligible Group 2 has -inf scores while excluded Groups 0 & 1
    # have lower-index -inf scores -> only Group 2 experts {8, 9, 10, 11} may be selected.
    logits_c = np.zeros((1, 16), dtype=np.float32)
    bias_c = np.full(16, -np.inf, dtype=np.float32)
    bias_c[8] = 1.0
    bias_c[9] = 2.0
    ids_c, w_c = ROUTER.oracle_grouped(logits_c, bias_c, topk=4, n_group=4, topk_group=1, scale=2.5)
    np.testing.assert_array_equal(ids_c[0], np.array([9, 8, 10, 11]))
    np.testing.assert_allclose(w_c[0], np.full(4, 2.5 / 4, dtype=np.float32), rtol=2e-7)

    # Also verify -inf beats NaN within surviving Group 2, while excluded Group 0's single +100
    # expert (group top-2 sum = -inf) cannot leak into top-k.
    bias_c[0] = 100.0
    bias_c[10] = np.nan
    ids_c2, w_c2 = ROUTER.oracle_grouped(logits_c, bias_c, topk=4, n_group=4, topk_group=1, scale=2.5)
    np.testing.assert_array_equal(ids_c2[0], np.array([9, 8, 11, 10]))
    np.testing.assert_allclose(w_c2[0], np.full(4, 2.5 / 4, dtype=np.float32), rtol=2e-7)
