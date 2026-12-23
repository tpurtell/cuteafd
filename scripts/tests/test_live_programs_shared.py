"""Shared zero-waste ``*_live`` twins (python/tools/aot/live_programs/_shared.py, #309) of the
coordinator's native FP8 projections, BF16 projections and non-fused trellis chain, listed from the
real exporter worklists without SparkInfer or a GPU, and the FP8 projection scale operand (#345)."""
from __future__ import annotations

from functools import partial
import json
import sys
import types

import pytest
from capability_stub import capability_stub  # scripts/lib, on the path by conftest

from test_glmf_wide_decode_export import EXPORTER, ROOT, _Compilers, exporter  # noqa: F401 (fixture)

AOT = ROOT / "python" / "tools" / "aot"


@pytest.fixture()
def shared(monkeypatch):
    monkeypatch.setattr(sys, "path", [str(AOT), *sys.path])
    import live_programs._shared as module
    return module


@pytest.fixture()
def trellis(monkeypatch):
    """The dense trellis exporter with stub SparkInfer compilers."""
    monkeypatch.setattr(sys, "path", [str(AOT), *sys.path])
    for name in ("trellis_linear", "trellis_transform"):
        monkeypatch.setitem(sys.modules, f"b12x.integration.cuteafd.{name}",
                            _Compilers(f"b12x.integration.cuteafd.{name}"))
    import export_b12x_dense_trellis_k6_aot as module
    return module


def _worklist(exporter, trellis):  # noqa: F811
    work = [("native_attention", *item) for item in exporter.native_attention_programs()]
    work += [("native_attention", *item) for item in exporter.native_attention_prefill_programs()]
    work.append(("native_attention", "n4096_k8192_m4096_static", "attention_projection", {"max_rows": 4096},
                 partial(exporter.compile_native_attention_projection, 4096, 8192, 4096, "bf16", static=True)))
    work += [("draft_bf16", f"k{k}_n{n}", "bf16_projection", {"max_rows": 4096},
              partial(exporter.compile_draft_bf16_projection, k, n)) for k, n in sorted(exporter.draft_bf16_shapes())]
    work.append(("draft_bf16", "k4096_n4096_f32", "bf16_projection", {"max_rows": 4096},
                 partial(exporter.compile_draft_bf16_projection, 4096, 4096, "f32")))
    work.append(("draft_bf16", "k4096_n4096_static", "bf16_projection", {"max_rows": 4096},
                 partial(exporter.compile_draft_bf16_projection, 4096, 4096, static=True)))
    work += [("dense_trellis_k6", *item) for item in trellis.programs(
        families=("kimik3", "glmf", "hy4", "inkling2"), input_dtype="bf16")]
    return work


def test_shared_live_twins_cover_projections_and_trellis_chain(exporter, trellis, shared):  # noqa: F811
    work = _worklist(exporter, trellis)
    twins = shared.live_twins(work, lambda entry: True)
    by_name = {f"{family}_{suffix}": (op, params, factory) for family, suffix, op, params, factory in twins}
    exact = {f"{family}_{suffix}": (op, params) for family, suffix, op, params, _ in work}
    assert len(by_name) == len(twins) and all(name.endswith("_live") for name in by_name)
    assert all(params["live_rows"] is True for _, params, _ in by_name.values())
    assert not set(by_name) & set(exact)

    # Native FP8: every decode/prefill capacity of every row-tiled projection, never _a8 or _static.
    fp8 = {name for name, (op, _) in exact.items()
           if op == "attention_projection" and shared.NATIVE_FP8_SUFFIX.fullmatch(name.removeprefix("native_attention_"))}
    assert fp8 and {f"{name}_live" for name in fp8} == {n for n in by_name if n.startswith("native_attention_")}
    assert not any("_a8" in name or "_static" in name for name in by_name)
    _, params, factory = by_name["native_attention_n7168_k6144_m64_f32_live"]
    assert params == {"max_rows": 64, "live_rows": True}
    assert factory.func is shared.compile_native_fp8_projection_live and factory.args == (7168, 6144, 64, "f32")
    _, params, factory = by_name["native_attention_n16384_k2048_m4096_live"]
    assert params["max_rows"] == 4096 and factory.args == (16384, 2048, 4096, "bf16")

    # BF16: every row-tiled projection, never _static.
    _, params, factory = by_name["draft_bf16_k4096_n4096_f32_live"]
    assert factory.func is shared.compile_bf16_projection_live and factory.args == (4096, 4096, "f32")
    assert params["max_rows"] == 4096
    assert "draft_bf16_k4096_n4096_static_live" not in by_name
    assert sum(n.startswith("draft_bf16_") for n in by_name) == sum(
        op == "bf16_projection" and not n.endswith("_static") for n, (op, _) in exact.items())

    # Non-fused trellis: ungrouped MCG/MUL1 cores + grouped 4-way KDA cores at 64 rows;
    # compact heads and ungrouped fused-K8 shapes get none.
    cores = {n: p for n, (op, p, _) in by_name.items() if op == "trellis_linear"}
    assert cores and all(p["max_rows"] == 64 and p.get("groups", 1) in (1, 4) for p in cores.values())
    kimi_core = "dense_trellis_k6_trellis_kda_o_tp2_mcg_live"
    assert kimi_core in cores, sorted(cores)[:8]
    assert by_name[kimi_core][2].keywords == {**exact[kimi_core.removesuffix("_live")][1], "max_rows": 64,
                                               "live_rows": True}
    grouped_cores = {n: p for n, p in cores.items() if p.get("groups", 1) == 4}
    assert set(grouped_cores) == {
        "dense_trellis_k6_trellis_kda_qkvg_tp2_mcg_g4_live",
        "dense_trellis_k6_trellis_kda_qkvg_tp2_mul1_g4_live",
        "dense_trellis_k6_trellis_kda_qkvg_tp2_mcg_k8_g4_live",
        "dense_trellis_k6_trellis_kda_qkvg_tp2_mul1_k8_g4_live",
    }
    assert all(p["max_rows"] == 64 and p["live_rows"] is True for p in grouped_cores.values())
    assert not any(p.get("compact_head_shard") for p in cores.values())
    fused = {n.removesuffix("_fused") for n, (op, _) in exact.items() if op == "trellis_linear_fused"}
    assert fused and not any(n.removesuffix("_live") in fused for n in cores)
    # K8 shapes excluded from the fused program (Hy4's heads) keep a non-fused live core.
    hy4_head = [n for n, p in cores.items() if p["bits"] == 8 and (p["input_features"], p["output_features"]) == (6144, 120832)]
    assert hy4_head
    grouped_out_widths = {(p["output_features"], p.get("groups", 1)) for p in grouped_cores.values()}
    live_out = {n for n, (o, *_) in by_name.items() if o == "trellis_output"}
    assert live_out == {
        f"{n}_live" for n, (o, p) in exact.items()
        if o == "trellis_output" and (
            p.get("groups", 1) == 1
            or (p["features"], p.get("groups", 1)) in grouped_out_widths
        )
    }
    assert "dense_trellis_k6_trellis_output_n6144_bf16_g4_live" in live_out
    core_widths = {
        (p["input_features"], p.get("groups", 1), str(p.get("codebook", "")).startswith("fitq_"))
        for p in cores.values()
    }
    live_in = {n for n, (o, *_) in by_name.items() if o == "trellis_input"}
    assert live_in == {
        f"{n}_live" for n, (o, p) in exact.items()
        if o == "trellis_input" and (p["features"], p.get("groups", 1), bool(p.get("fitq2_order"))) in core_widths
    }
    assert "dense_trellis_k6_trellis_input_k7168_bf16_g4_live" in live_in

    # Selecting only non-grouped shapes (even when sharing K=7168 or N=6144) emits zero _g4_live transforms.
    ungrouped_only = shared.live_twins(
        work, lambda entry: entry[0] == "dense_trellis_k6" and entry[3].get("groups", 1) == 1
    )
    assert not any("_g4" in f"{f}_{s}" for f, s, *_ in ungrouped_only)

    # Appending is idempotent and only ever adds after every exact program.
    appended = list(work)
    names = shared.append_live_twins(appended, lambda entry: True)
    assert appended[:len(work)] == work and len(names) == len(twins)
    assert shared.append_live_twins(appended, lambda entry: True) == []


def test_shared_live_twins_follow_the_family_selection(exporter, trellis, shared):  # noqa: F811
    work = _worklist(exporter, trellis)
    step5 = {(4096, 12288), (4096, 6144)}

    def select(entry):
        match = shared.NATIVE_FP8_SUFFIX.fullmatch(entry[1])
        return entry[0] == "native_attention" and match is not None and (
            int(match.group(1)), int(match.group(2))) in step5

    names = shared.append_live_twins(work, select)
    # Step-5's o-projection (N4096, K6144) also exports the F32 split-output variant.
    assert sorted(names) == sorted(f"native_attention_n{n}_k{k}_m{rows}{out}_live"
                                   for n, k in step5 for rows in (64, 4096)
                                   for out in (("", "_f32") if k == 6144 else ("",)))
    assert shared.live_twins(work, lambda entry: False) == []


def test_shared_live_twins_cover_fitq_a16_and_fitq2_input(monkeypatch, shared):
    """Exact FITQ `trellis_linear` receives a `_live` twin capped at 64 rows and triggers its
    matching `fitq2_order` `trellis_input_*_fitq2_live` transform while `#1111` prequant A8
    decode entries stay untwinned."""
    a16_params = {
        "input_features": 6656,
        "output_features": 4096,
        "bits": 6,
        "codebook": "fitq_q4k6",
        "sharded_side": 1,
        "rotation_count": 1,
        "max_rows": 4096,
        "input_dtype": "bf16",
    }
    a8d_params = {**a16_params, "max_rows": 64, "counter_owner": False}
    work = [
        ("dense_trellis_k6", "trellis_glimmer_q_fitq_q4k6", "trellis_linear", a16_params, lambda: None),
        ("dense_trellis_k6", "trellis_glimmer_q_fitq_q4k6_a8_decode", "trellis_linear_fitq_a8_decode_prequant", a8d_params, lambda: None),
        ("dense_trellis_k6", "trellis_input_k6656_bf16_fitq2", "trellis_input",
         {"features": 6656, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "fitq2_order": True}, lambda: None),
        ("dense_trellis_k6", "trellis_input_k6656_bf16", "trellis_input",
         {"features": 6656, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}, lambda: None),
        ("dense_trellis_k6", "trellis_output_n4096_bf16", "trellis_output",
         {"features": 4096, "output_dtype": "bf16", "max_rows": 4096}, lambda: None),
    ]
    twins = shared.live_twins(work, lambda entry: True)
    by_name = {f"{fam}_{suf}": (op, params, factory) for fam, suf, op, params, factory in twins}
    assert set(by_name) == {
        "dense_trellis_k6_trellis_glimmer_q_fitq_q4k6_live",
        "dense_trellis_k6_trellis_input_k6656_bf16_fitq2_live",
        "dense_trellis_k6_trellis_output_n4096_bf16_live",
    }
    op, params, factory = by_name["dense_trellis_k6_trellis_glimmer_q_fitq_q4k6_live"]
    assert op == "trellis_linear" and params == {**a16_params, "max_rows": 64, "live_rows": True}
    assert factory.func is shared.compile_trellis_linear_live and factory.keywords == params


def test_shared_live_helpers_are_private_and_hashed_for_placement(shared):
    import live_programs

    assert "_shared" not in live_programs.available_namespaces()
    with pytest.raises(ValueError):
        live_programs.parse_live_rows_namespaces("_shared")
    sources = json.loads((ROOT / "scripts/build/placement-sources.json").read_text())
    text = json.dumps(sources)
    assert text.count("python/tools/aot/live_programs/_shared.py") == text.count(
        "python/tools/aot/live_programs/__init__.py") >= 2


def test_native_fp8_projection_scale_operand_reads_ceil_rows(exporter, monkeypatch):  # noqa: F811
    """#345: the scales operand declares ceil(N/128) rows like the kernels and fp8_scale_shape."""
    calls = {}

    class Fp8Projection:
        def __init__(self, n, k, **kwargs):
            calls["projection"] = (n, k, kwargs)

        def key(self):
            return ("fp8", "key")

        def prefill_scratch_bytes(self, rows):
            return 1024

    def fp8_scale_shape(n, k):
        return (int(n) + 127) // 128, (int(k) + 127) // 128

    weights = types.ModuleType("b12x.integration.cuteafd._fp8_weights")
    weights.Fp8Projection, weights.fp8_scale_shape = Fp8Projection, fp8_scale_shape
    common = types.ModuleType("b12x.integration.cuteafd._common")
    common.Operand = lambda name, dtype, shape, *rest, **kw: (name, shape)
    common.Scalar = lambda name: name
    common.compile_program = lambda launch, **kw: kw
    cute = types.ModuleType("cutlass.cute")
    cute.jit = lambda fn: fn
    cute.Pointer = object
    cutlass = types.ModuleType("cutlass")
    cutlass.cute, cutlass.BFloat16, cutlass.Float32, cutlass.Int32, cutlass.Int64 = cute, "bf16", "f32", int, int
    torch = types.ModuleType("torch")
    torch.bfloat16, torch.float32, torch.uint8 = "torch.bfloat16", "torch.float32", "torch.uint8"
    driver = types.ModuleType("cuda.bindings.driver")
    driver.CUstream = object
    bindings = types.ModuleType("cuda.bindings")
    bindings.driver = driver
    for name, module in {"b12x.integration.cuteafd._fp8_weights": weights, "b12x.integration.cuteafd._common": common,
                         "cutlass": cutlass, "cutlass.cute": cute, "torch": torch, "cuda": types.ModuleType("cuda"),
                         "cuda.bindings": bindings, "cuda.bindings.driver": driver}.items():
        monkeypatch.setitem(sys.modules, name, module)

    for n, k, rows in ((2112, 4096, 64), (8192, 4096, 4096), (6144, 7168, 64)):
        program = exporter.compile_native_attention_projection(n, k, rows)
        operands = dict(program["operands"])
        assert operands["scales"] == f"[{-(-n // 128)},{k // 128}]", (n, k)
        assert operands["weight"] == f"[{n},{k}]"
    # Masked today: every exported shape has N % 128 == 0, so ceil equals the old floor.
    shapes = set().union(*exporter.native_attention_shapes().values(), *exporter.mc_fp8_core_shapes().values(),
                         exporter.native_fp8_head_shapes())
    assert all(n % 128 == 0 and k % 128 == 0 for n, k in shapes)


def test_fused_k8_shapes_export_output_only_live_egress(trellis, shared):
    """A fused K8 shape (here an ERNIE-like K-split) keeps its fused live route: no non-fused core
    or input twin, but the output twin is exported for the live egress after the F32 meet."""
    fused_only = [("dense_trellis_k6", *item) for item in trellis.programs_for_shapes(
        (("ksplit", 4096, 8192, 2, 8),), input_dtype="bf16")]
    assert any(op == "trellis_linear_fused" for _, _, op, *_ in fused_only)
    names = {f"{f}_{s}" for f, s, *_ in shared.live_twins(fused_only, lambda entry: True)}
    assert names == {f"dense_trellis_k6_{s}_live" for _, s, op, p, _ in fused_only if op == "trellis_output"}
    assert names and all("trellis_output_" in n for n in names)

    # A K6 shape of the same input width brings its core and the shared input twin, never the K8 core.
    mixed = [("dense_trellis_k6", *item) for item in trellis.programs_for_shapes(
        (("ksplit", 4096, 8192, 2, 8), ("dense", 4096, 1024, 1, 6)), input_dtype="bf16")]
    names = {f"{f}_{s}" for f, s, *_ in shared.live_twins(mixed, lambda entry: True)}
    assert "dense_trellis_k6_trellis_input_k4096_bf16_live" in names
    assert {n for n in names if "_ksplit_" in n} == set()
    assert {"dense_trellis_k6_trellis_dense_mcg_live", "dense_trellis_k6_trellis_dense_mul1_live"} <= names


def test_fitq_trellis_cores_get_live_twins_unless_a_fused_k8_program_decodes_them(trellis, shared, monkeypatch):
    """Mirror of SparkInfer's live_rows_unsupported: FITQ codes have unfused live twins; a K8
    plain8 shape whose fused K8 program is exported decodes through the fused live program."""
    for fused in (False, True):
        caps = capability_stub(supports_dense_fitq=True, supports_dense_fitq_q4k6=True, supports_fused_fitq=fused)
        monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)
        work = [("dense_trellis_k6", *item) for item in trellis.programs(families=("glmf",), input_dtype="bf16")]
        fitq = [entry for entry in work if entry[2] == "trellis_linear" and entry[3]["codebook"].startswith("fitq")]
        assert {entry[3]["codebook"] for entry in fitq} == {"fitq_q4k6", "fitq_plain8"}
        fused_stems = {suffix for _, suffix, op, *_ in work if op == "trellis_linear_fused"}
        names = {s for _, s, *_ in shared.live_twins(work, lambda entry: True)}
        for _, suffix, _, params, _ in fitq:
            decoded_fused = f"{suffix}_fused" in fused_stems
            assert decoded_fused == (fused and params["codebook"] == "fitq_plain8"), suffix
            assert (f"{suffix}_live" in names) == (not decoded_fused), suffix
        # Both natural and _fitq2 input twins exist without colliding, with fitq2_order forwarded.
        by_suffix = {s: (op, p, fn) for _, s, op, p, fn in shared.live_twins(work, lambda entry: True)}
        assert "trellis_input_k4096_bf16_live" in by_suffix
        assert "trellis_input_k4096_bf16_fitq2_live" in by_suffix
        assert "fitq2_order" not in by_suffix["trellis_input_k4096_bf16_live"][1]
        assert by_suffix["trellis_input_k4096_bf16_fitq2_live"][1]["fitq2_order"] is True
        assert by_suffix["trellis_input_k4096_bf16_fitq2_live"][2].keywords["fitq2_order"] is True
        assert by_suffix["trellis_input_k4096_bf16_fitq2_live"][2].keywords["live_rows"] is True
        # Selecting only non-FITQ cores emits only natural _live input twins (never _fitq2_live).
        non_fitq_names = {
            s for _, s, *_ in shared.live_twins(
                work,
                lambda e: e[2] != "trellis_linear" or not e[3]["codebook"].startswith("fitq_"),
            )
        }
        assert "trellis_input_k4096_bf16_live" in non_fitq_names
        assert not any(s.endswith("_fitq2_live") for s in non_fitq_names)
        # Selecting only FITQ cores emits only _fitq2_live input twins (never natural _live).
        fitq_only_names = {
            s for _, s, *_ in shared.live_twins(
                work,
                lambda e: e[2] != "trellis_linear" or e[3]["codebook"].startswith("fitq_"),
            )
        }
        assert "trellis_input_k4096_bf16_fitq2_live" in fitq_only_names
        assert "trellis_input_k4096_bf16_live" not in fitq_only_names
