"""The GLM 5.4 program list of python/tools/aot/export_b12x_dsv4_aot.py (geometries ``glm54`` and
``glm54_tp2``): listed against the pinned SparkInfer, never compiled."""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"
KV = ("", "_kvbf16", "_kvi8", "_kvi8_i8", "_kvi4", "_kvi4_i8", "_kvi4m", "_kvi4m_i8")


@pytest.fixture(scope="module")
def exporter():
    pytest.importorskip("cutlass")
    patch = pytest.MonkeyPatch()
    for name in ("B12X_COMPILE_DISK_CACHE", "B12X_COMPILE_MEMORY_CACHE"):
        patch.setenv(name, "1")
    patch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("export_b12x_dsv4_aot_glm54_under_test", EXPORTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    patch.undo()


def worklist(exporter, geometry, *extra, live="", split="on", decode_rows=64):
    argv = ["export", "--output-dir", "/nonexistent", "--geometry", geometry, "--context-split", split,
            "--decode-rows", str(decode_rows), "--prefill-rows", "4096", *(["--live-rows", live] if live else []), *extra]
    patch = pytest.MonkeyPatch()
    patch.setattr(sys, "argv", argv)
    try:
        args = exporter.parse_args()
    finally:
        patch.undo()
    props = types.SimpleNamespace(major=12, minor=0, multi_processor_count=188)
    return exporter.build_worklist(args, props)


def names(work, *families):
    return [f"{family}_{suffix}" for family, suffix, *_ in work if family in families]


def required(gpus, decode_rows, kv):
    """What a launch binds (``required`` in cuteafd-loader-glm54's programs.rs), written out here."""
    share = "glm54_tp2" if gpus == 2 else "glm54"
    out = {f"glm54_{n}" for n in ("mrope_rows", "loop_boundary", "loop_indices", "norm", "router_scores",
                                   "expert_input_quant")}
    out |= {f"{share}_stage_swiglu_i{12288 // gpus}", f"{share}_stage_swiglu_i{2048 // gpus}"}
    if decode_rows == 128:
        out.add("glm54_router_scores_m128")
    for mode, rows in (("decode", decode_rows), ("prefill", 4096)):
        context = "_context" if gpus == 2 and mode == "decode" else ""
        out |= {f"{share}_stage_rank_pack{kv}_m{rows}", f"{share}_stage_query_rope{context}_m{rows}",
                f"{share}_stage_absorb_bf16{context}_m{rows}", f"{share}_stage_values_bf16_m{rows}",
                f"glm54_stage_index_post_m{rows}"}
        if gpus == 1 or mode == "prefill":
            out |= {f"glm54_index_topk_{mode}_m{rows}", f"{share}_sparse_mla_{mode}{kv}_m{rows}",
                    f"{share}_loop_sparse_mla_{mode}{kv}_m{rows}"}
        else:
            out.add(f"glm54_scored_index_topk_decode_m{rows}")
    if "i4m" in kv:
        tag = kv.removeprefix("_kv")
        out |= {f"glm54_mla_bms_{n}_kv{tag}" for n in ("open_write", "seal", "seal_from")}
    if gpus == 2:
        out |= {f"glm54_{n}" for n in ("norm_head_split", "loop_boundary_head_split", "dsa_candidate_merge",
                                       "lse_combine2", "paged_staging_gather_index", f"paged_staging_gather_kv{kv}")}
        out |= {f"glm54{bank}_sparse_mla_partial_h{head}_s12{kv}_m{decode_rows}"
                for bank in ("", "_loop") for head in (0, 32)}
    return out


def test_the_list_is_exactly_what_launches_bind(exporter):
    manifest, work = worklist(exporter, "glm54,glm54_tp2")
    found = names(work, "glm54", "glm54_tp2")
    assert len(found) == len(set(found))
    wanted = set()
    for kv in KV:
        for gpus in (1, 2):
            for rows in (64,) if "i4m" in kv else (64, 128):
                wanted |= required(gpus, rows, kv)
    assert set(found) - wanted == set() and wanted - set(found) == set()
    assert {"glm54", "glm54_tp2"} <= set(manifest["families"])
    assert manifest["families"]["glm54_tp2"]["heads"] == 32
    assert manifest["family_capacities"]["glm54"] == {"max_context": 1048576}


def test_the_loop_attention_takes_both_banks_and_one_split_count(exporter):
    from b12x.integration.cuteafd.glm_sparse_mla import _topk

    _, work = worklist(exporter, "glm54,glm54_tp2", live="glm54")
    splits = set()
    for family, suffix, op, params, thunk in work:
        if op in ("sparse_mla", "sparse_mla_partial"):
            geometry = thunk.args[0]
            assert _topk(geometry) == (2176 if suffix.startswith("loop_") else 2048), suffix
            assert geometry.heads == (32 if family == "glm54_tp2" else 64) and geometry.index_hadamard
        if op == "sparse_mla_partial":
            splits.add(params["num_splits"])
        if op == "sparse_mla" and params["max_rows"] == 128:
            assert params["plan_capacity_rows"] == 64, "wide decode keeps the numbers of 64 rows"
    assert len(splits) == 1


def test_every_decode_program_has_a_live_twin(exporter):
    _, work = worklist(exporter, "glm54,glm54_tp2", live="glm54")
    entries = {f"{family}_{suffix}": params for family, suffix, _, params, _ in work}
    live = {name for name in entries if name.endswith("_live") and name.startswith("glm54")}
    graphless = re.compile(r"_m4096$|_kvi4m|_paged_staging_gather_")
    assert live == {f"{name}_live" for name in entries
                    if name.startswith("glm54") and not name.endswith("_live") and not graphless.search(name)}
    for name in live:
        assert entries[name] == {**entries[name.removesuffix("_live")], "live_rows": True}
    for shape in ("k6144_n576", "k2048_n4096", "k6144_n160", "k6144_n32", "k6144_n2048",
                  "k2048_n6144", "k6144_n1024", "k1024_n6144", "k12288_n6144", "k6144_n6144",
                  "k8192_n6144", "k8192_n6144_f32"):
        assert f"draft_bf16_{shape}" in entries and f"draft_bf16_{shape}_live" in entries, shape
        assert entries[f"draft_bf16_{shape}"]["max_rows"] == 4096, shape
        assert entries[f"draft_bf16_{shape}_live"]["max_rows"] == 4096, shape


def test_the_build_has_every_core_program_without_glm53(exporter):
    """The arguments of a build with CUTEAFD_ENABLE_GLM54_AOT alone (native/cmake/shared/dsv4_programs.cmake)."""
    _, work = worklist(exporter, "glm54,glm54_tp2,dense_trellis_k6,expert_reply", "--dense-trellis-families", "glm54",
                       "--fitq-a8-decode", "--fitq-a8-decode-families", "glm54", live="glm54")
    entries = [f"{family}_{suffix}" for family, suffix, *_ in work]
    assert len(entries) == len(set(entries))
    core = {name.removeprefix("dense_trellis_k6_trellis_") for name in entries if name.startswith("dense_trellis_k6_trellis_glm")}
    assert core and all(name.startswith("glm54_") for name in core)
    assert not [name for name in entries if re.match(r"glm_|glm2_|glmf", name)]
    # Whole, a shared gate or up has the shape of q_a and runs its programs.
    halves = {"q_b", "o", "dense_gate_up", "dense_down", "shared_down"}
    for shape in {"q_a", "shared_gate_up_tp2", "index_q", "index_k"} | halves | {f"{shape}_tp2" for shape in halves}:
        for code in ("fitq_q4k6", "fitq_plain8_k8"):
            assert {f"glm54_{shape}_{code}{form}" for form in ("", "_a8", "_a8_decode", "_a8_decode_live")} <= core, shape
    for code in ("fitq_q4k6", "fitq_plain8_k8"):
        assert f"glm54_lm_head_{code}" in core
        for stack in ("dense_gate_up_stack", "shared_gate_up_stack"):
            for cards in ("", "_tp2"):
                assert {f"glm54_{stack}{cards}_{code}_a8_decode{live}" for live in ("", "_live")} <= core
    # A live INT8 chain ends in the output step's twin. Only the LM head, which runs outside the graphs, has none.
    params = {f"{family}_{suffix}": values for family, suffix, _, values, _ in work}
    outputs = {name for name in params if re.fullmatch(r"dense_trellis_k6_trellis_output_n\d+_(bf16|f32)", name)}
    assert {name for name in outputs if f"{name}_live" not in params} == {"dense_trellis_k6_trellis_output_n154880_f32"}
    assert {int(re.search(r"_n(\d+)_bf16", name)[1]) for name in outputs if name.endswith("bf16")} == {
        128, 1024, 2048, 4096, 6144, 8192, 12288, 16384}
    for name in outputs - {"dense_trellis_k6_trellis_output_n154880_f32"}:
        assert params[f"{name}_live"] == {**params[name], "live_rows": True}


def test_one_card_builds_leave_out_the_two_card_programs(exporter):
    _, work = worklist(exporter, "glm54", split="off")
    found = names(work, "glm54", "glm54_tp2")
    assert not [name for name in found if "tp2" in name or "partial" in name or "gather" in name or "scored" in name]
    assert required(1, 64, "") <= set(found)


def test_other_families_neither_gain_nor_lose_programs(exporter):
    others = "glm,glm2,glm_stage,glm2_stage,glmf,glmf2,ml4"
    _, alone = worklist(exporter, others, live="glm,glmf,ml4")
    _, both = worklist(exporter, f"{others},glm54,glm54_tp2", live="glm,glmf,ml4")
    describe = lambda work: [(family, suffix, op, params) for family, suffix, op, params, _ in work
                             if not family.startswith("glm54")]
    assert not names(alone, "glm54", "glm54_tp2")
    before, after = describe(alone), describe(both)
    # GLM 5.4 keeps every other family's table order and program set, raising draft-only
    # max_rows=2048 ceilings to 4096 on the shared BF16 core shapes it runs in prefill and
    # appending only the BF16 projections the shared list lacks (including [wk|weights_proj] and weights_proj).
    before_keys = [(f, s, op) for f, s, op, _ in before]
    after_by_key = {(f, s, op): params for f, s, op, params in after}
    assert [(f, s, op) for f, s, op, _ in after if (f, s, op) in set(before_keys)] == before_keys
    raised = set()
    for f, s, op, b_params in before:
        a_params = after_by_key[(f, s, op)]
        if a_params != b_params:
            assert f == "draft_bf16" and b_params.get("max_rows") == 2048 and a_params == {**b_params, "max_rows": 4096}, (f, s)
            raised.add(s)
    assert raised == {f"{s}{t}" for s in ("k6144_n2048", "k2048_n6144", "k6144_n1024", "k12288_n6144") for t in ("", "_live")}
    added = [item for item in after if item[:3] not in set(before_keys)]
    assert {suffix: params["max_rows"] for family, suffix, _, params in added if family == "draft_bf16"} == {
        "k6144_n160": 4096,
        "k6144_n32": 4096,
        "k6144_n7680": 2048,
    }
    assert all(family == "draft_bf16" for family, *_ in added)


def test_other_decode_capacities_are_refused_by_name(exporter):
    with pytest.raises(ValueError, match="--decode-rows must be 64, not 32"):
        worklist(exporter, "glm54", decode_rows=32)
