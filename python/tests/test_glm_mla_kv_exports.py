"""K2 MLA record exports (``--mla-kv-caches``) for GLM 5.3, GLM 5.3 Flash and Mistral Large 4
in python/tools/aot/export_b12x_dsv4_aot.py: listed against the pinned SparkInfer, never compiled
(CPU dev container: scripts/build/cuteafd-dev.sh cpu -- python3 -m pytest <this file>)."""
from __future__ import annotations

import dataclasses
import functools
import importlib.util
import inspect
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
EXPORTER = ROOT / "python/tools/aot/export_b12x_dsv4_aot.py"
DECODE, PREFILL, WIDE, CONTEXT = 64, 256, 128, 1 << 20
ALL = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")
NOPE_ALL = ("fp8", "bf16", "i8", "i4")
# The Rust contract (MlaKvLayout::fp8_base_program_suffix / kernel_kv_cache), written out here.
ROPE = {"bf16": ("bf16", "bf16"), "i8": ("i8", "i8:bf16"), "i8:i8": ("i8_i8", "i8:i8"),
        "i4": ("i4", "i4:bf16"), "i4:i8": ("i4_i8", "i4:i8")}
NOPE = {"bf16": ("bf16", "bf16"), "i8": ("i8", "i8"), "i8:i8": ("i8", "i8"), "i4": ("i4", "i4"),
        "i4:i8": ("i4", "i4")}


@pytest.fixture()
def exporter(monkeypatch):
    for name in ("B12X_COMPILE_DISK_CACHE", "B12X_COMPILE_MEMORY_CACHE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("export_b12x_dsv4_aot_kv_under_test", EXPORTER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def sparkinfer():
    pytest.importorskip("cutlass")
    from b12x.integration.cuteafd import GLM53, GLM53_FLASH
    from b12x.integration.cuteafd import context_split, glm_attention, glm_sparse_mla, glmf, glmf_split
    from b12x.integration.cuteafd import mistral_large4 as ml4
    glmf2 = dataclasses.replace(GLM53_FLASH, name="glm53_flash_tp2", heads=GLM53_FLASH.heads // 2,
                                kda_heads=GLM53_FLASH.kda_heads // 2, dense_inter=GLM53_FLASH.dense_inter // 2,
                                moe_inter=GLM53_FLASH.moe_inter // 2)
    return types.SimpleNamespace(GLM53=GLM53, GLMF=GLM53_FLASH, GLMF2=glmf2, ml4=ml4, split=context_split,
                                 attn=glm_attention, mla=glm_sparse_mla, glmf=glmf, glmf_split=glmf_split)


def listings(exporter, si):
    """name -> (list function of kv_caches, KV-dependent FP8 stems, RoPE records)."""
    e, glm2 = exporter, exporter.glm_stage_geometry(si.GLM53, True)
    rope_ml4 = [f"{s}{t}_{m}" for t in ("", "_nope") for s, m in
                (("rank_pack", f"m{DECODE}"), ("rank_pack", f"m{PREFILL}"),
                 ("sparse_mla", f"decode_m{DECODE}"), ("sparse_mla", f"prefill_m{PREFILL}"))]
    glm = [f"producer_m{DECODE}", f"producer_m{PREFILL}", f"producer_bf16_m{DECODE}", f"producer_bf16_m{PREFILL}",
           f"sparse_mla_decode_m{DECODE}", f"sparse_mla_prefill_m{PREFILL}"]
    glmf = [f"mla_producer_m{DECODE}", f"mla_producer_m{PREFILL}", f"sparse_mla_decode_m{DECODE}",
            f"sparse_mla_prefill_m{PREFILL}"]
    partials = lambda fn, g: [s for s, op, *_ in fn(g, DECODE, CONTEXT) if op == "sparse_mla_partial"]
    # build_worklist appends the GLM-family token-split records after the unchanged FP8 list.
    context = lambda g, kv: (e.context_split_programs(g, DECODE, CONTEXT)
                             + e.context_split_kv_variants(g, DECODE, CONTEXT, kv))
    return {
        "glm": (lambda kv: e.glm_programs(si.GLM53, DECODE, PREFILL, CONTEXT, kv), glm, True),
        "glm2": (lambda kv: e.glm_head_split_programs(glm2, DECODE, PREFILL, CONTEXT, kv), glm, True),
        "glm_stage": (lambda kv: e.glm_stage_programs(si.GLM53, DECODE, PREFILL, kv),
                      [f"rank_pack_m{DECODE}", f"rank_pack_m{PREFILL}"], True),
        "glm_context": (lambda kv: context(si.GLM53, kv),
                        partials(e.context_split_programs, si.GLM53) + ["paged_staging_gather_kv"], True),
        "glmf": (lambda kv: e.glmf_programs(si.GLMF, DECODE, PREFILL, CONTEXT, kv), glmf, False),
        "glmf2": (lambda kv: e.glmf_head_split_programs(si.GLMF2, DECODE, PREFILL, CONTEXT, kv), glmf, False),
        "glmf_wide": (lambda kv: e.glmf_wide_decode_programs(si.GLMF, DECODE, WIDE, CONTEXT, kv),
                      [f"mla_producer_m{WIDE}", f"sparse_mla_decode_m{WIDE}"], False),
        "glmf_stage": (lambda kv: e.glmf_stage_programs(si.GLMF, DECODE, PREFILL, kv),
                       [f"rank_norm_m{DECODE}", f"rank_norm_m{PREFILL}"], False),
        "glmf_context": (lambda kv: context(si.GLMF, kv),
                         partials(e.context_split_programs, si.GLMF) + ["paged_staging_gather_kv"], False),
        "ml42": (lambda kv: e.ml4_head_split_programs(si.ml4.ML4_TP2, DECODE, PREFILL, CONTEXT, kv),
                 [s for s in rope_ml4 if s.startswith("sparse_mla")], None),
        "ml4_context": (lambda kv: e.ml4_context_split_programs(si.ml4.ML4, DECODE, CONTEXT, kv),
                        partials(e.ml4_context_split_programs, si.ml4.ML4)
                        + ["paged_staging_gather_kv", "paged_staging_gather_kv_nope"], None),
        "ml4": (lambda kv: e.ml4_programs(si.ml4.ML4, DECODE, PREFILL, CONTEXT, kv), rope_ml4, None),
    }


def is_rope(stem, rope):
    """ML4 mixes both contracts: its NoPE programs carry ``_nope``."""
    return rope if rope is not None else "_nope" not in stem


def tagged(stem, tag):
    base, sep, rows = stem.rpartition("_m")
    return f"{base}_kv{tag}_m{rows}" if sep and rows.isdigit() else f"{stem}_kv{tag}"


def expected_stems(stems, kv_caches, rope):
    return {tagged(stem, (ROPE if is_rope(stem, rope) else NOPE)[kv][0])
            for kv in kv_caches if kv != "fp8" for stem in stems}


def fp8_entries(entries):
    return [item for item in entries if item[2].get("kv_cache", "fp8") == "fp8"]


def test_fp8_entries_unchanged_and_variants_exact(exporter, sparkinfer):
    import _export_cache

    def identity(thunk):
        try:
            return _export_cache.recipe_identity(thunk)
        except _export_cache.Unidentifiable as error:
            return str(error)
    for family, (programs, dependent, rope) in listings(exporter, sparkinfer).items():
        default = programs(("fp8",))
        kv_caches = NOPE_ALL if family.startswith("glmf") else ALL
        full = programs(kv_caches)
        assert len({stem for stem, *_ in full}) == len(full), family
        # FP8 stems, params and recipes (the export cache's identity) exactly as before.
        assert [(s, op, p) for s, op, p, _ in fp8_entries(full)] == [(s, op, p) for s, op, p, _ in default], family
        assert [identity(t) for *_, t in fp8_entries(full)] == [identity(t) for *_, t in default], family
        added = {stem for stem, *_ in full} - {stem for stem, *_ in default}
        draft = {tagged(f"{p}_{k}_m64", t) for p in ("draft", "draft2") for k in ("producer", "attention")
                 for t in ("bf16", "i8")} if family == "ml4" else set()
        assert added == expected_stems(dependent, kv_caches, rope) | draft, family
        # NoPE: i8 and i8:i8 are one program, listed once; i8:i8 adds only RoPE programs.
        extra = {s for s, *_ in programs(("fp8", "i8", "i8:i8"))} - {s for s, *_ in programs(("fp8", "i8"))}
        assert extra == expected_stems([s for s in dependent if is_rope(s, rope)], ("i8:i8",), rope), family


def test_named_examples_and_canonical_kernels(exporter, sparkinfer):
    si, e = sparkinfer, exporter
    by_stem = lambda entries: {stem: (op, params, thunk) for stem, op, params, thunk in entries}
    glm = by_stem(e.glm_programs(si.GLM53, DECODE, PREFILL, CONTEXT, ALL))
    op, params, thunk = glm[f"producer_kvi8_m{DECODE}"]
    assert params == {"max_rows": DECODE, "fp8_only": "decode", "kv_cache": "i8:bf16"}
    assert (thunk.func, thunk.args, thunk.keywords) == (
        si.attn.compile_glm_producer_aot, (si.GLM53,), {"max_rows": DECODE, "fp8_only": "decode", "kv_cache": "i8:bf16"})
    op, params, thunk = glm[f"producer_bf16_kvi8_m{DECODE}"]
    assert params == {"max_rows": DECODE, "weights": "bf16", "kv_cache": "i8:bf16"}
    assert thunk.keywords == {"max_rows": DECODE, "kv_cache": "i8:bf16"}
    op, params, thunk = glm[f"sparse_mla_decode_kvi8_i8_m{DECODE}"]
    assert params["kv_cache"] == thunk.keywords["kv_cache"] == "i8:i8"
    assert thunk.func is si.mla.compile_glm_sparse_mla_aot and thunk.keywords["route"] == "decode"
    assert "sm_count" in inspect.signature(thunk.func).parameters  # card plans pass it
    for tag, kernel in ROPE.values():
        assert glm[f"sparse_mla_prefill_kv{tag}_m{PREFILL}"][1]["kv_cache"] == kernel

    glmf = by_stem(e.glmf_programs(si.GLMF, DECODE, PREFILL, CONTEXT, NOPE_ALL))
    for kv in NOPE_ALL[1:]:
        op, params, thunk = glmf[f"sparse_mla_decode_kv{kv}_m{DECODE}"]
        assert params["kv_cache"] == thunk.keywords["kv_cache"] == kv
        assert thunk.keywords["name"] == "glmf_sparse_mla" and thunk.keywords["fp32_partials"] is True
        assert glmf[f"mla_producer_kv{kv}_m{PREFILL}"][2].func is si.glmf.compile_glmf_mla_producer_aot
    wide = by_stem(e.glmf_wide_decode_programs(si.GLMF, DECODE, WIDE, CONTEXT, ("fp8", "i4")))
    assert wide[f"sparse_mla_decode_kvi4_m{WIDE}"][2].keywords["plan_capacity_rows"] == 64
    stage = by_stem(e.glmf_stage_programs(si.GLMF, DECODE, PREFILL, ("fp8", "i8")))
    assert stage[f"rank_norm_kvi8_m{DECODE}"][2].keywords == {"stage": "rank_norm", "max_rows": DECODE, "kv_cache": "i8"}
    stage = by_stem(e.glm_stage_programs(si.GLM53, DECODE, PREFILL, ("fp8", "i4:i8")))
    assert stage[f"rank_pack_kvi4_i8_m{DECODE}"][2].keywords["kv_cache"] == "i4:i8"
    # glmf2_stage keeps the head-independent writer (and its records) under the whole geometry.
    work = e.glmf_stage_worklist("glmf2_stage", si.GLMF2, si.GLMF, DECODE, PREFILL, False, ("fp8", "bf16"))
    assert {(family, stem) for family, stem, *_ in work if stem.startswith("rank_norm_")} == {
        ("glmf_stage", f"rank_norm{t}_m{r}") for t in ("", "_kvbf16") for r in (DECODE, PREFILL)}

    ml4 = by_stem(e.ml4_programs(si.ml4.ML4, DECODE, PREFILL, CONTEXT, ALL))
    op, params, thunk = ml4[f"rank_pack_nope_kvi8_m{DECODE}"]
    assert params == {"rope": False, "max_rows": DECODE, "kv_cache": "i8"} and thunk.keywords["kv_cache"] == "i8"
    assert f"rank_pack_nope_kvi8_i8_m{DECODE}" not in ml4
    assert ml4[f"rank_pack_kvi8_i8_m{DECODE}"][1]["kv_cache"] == "i8:i8"
    assert ml4[f"sparse_mla_nope_decode_kvi4_m{DECODE}"][2].keywords["kv_cache"] == "i4"
    # The windowed drafter rings: bf16 and i8 only, geometry built at compile time.
    drafts = {stem for stem in ml4 if stem.startswith("draft") and "_kv" in stem}
    assert drafts == {f"{p}_{k}_kv{t}_m64" for p in ("draft", "draft2") for k in ("producer", "attention")
                      for t in ("bf16", "i8")}
    op, params, thunk = ml4["draft2_attention_kvi8_m64"]
    assert params == {**ml4["draft2_attention_m64"][1], "kv_cache": "i8:bf16"}
    assert (thunk.func, thunk.args) == (e.compile_ml4_draft, (si.ml4.compile_draft_attention_aot, si.ml4.ML4_DRAFT_TP2))
    assert thunk.keywords == {"max_rows": 64, "max_context": CONTEXT, "kv_cache": "i8:bf16"}

    context = by_stem(e.ml4_context_split_programs(si.ml4.ML4, DECODE, CONTEXT, ("fp8", "i8:i8")))
    for stem, rope_dim, kernel in (("paged_staging_gather_kv_kvi8_i8", 64, "i8:i8"),
                                   ("paged_staging_gather_kv_nope_kvi8", 0, "i8")):
        op, params, thunk = context[stem]
        assert (op, params, thunk.keywords, thunk.func.__defaults__) == (
            "paged_staging_gather", {"page_rows": 64, "kv_cache": kernel}, {"kv_cache": kernel}, (rope_dim,))
    assert "paged_staging_gather_index_kvi8" not in context
    partial = next(t for s, (_, p, t) in context.items() if s.startswith("sparse_mla_nope_partial") and "_kv" in s)
    assert partial.func is si.split.compile_sparse_mla_partial_aot and partial.keywords["kv_cache"] == "i8"
    glm_context = by_stem(e.context_split_kv_variants(si.GLM53, DECODE, CONTEXT, ("fp8", "bf16")))
    assert glm_context["paged_staging_gather_kv_kvbf16"][2].func.__defaults__ == (64,)
    glmf_context = by_stem(e.context_split_kv_variants(si.GLMF, DECODE, CONTEXT, ("fp8", "i4")))
    assert glmf_context["paged_staging_gather_kv_kvi4"][2].func.__defaults__ == (0,)


def test_worklist_adds_only_variants_without_precision_alternates(exporter, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("cutlass")
    monkeypatch.setattr(exporter, "mla_kv_kernels", lambda context_split: True)
    props = types.SimpleNamespace(major=12, minor=0)
    argv = ["--output-dir", str(tmp_path), "--geometry", "glm,glm2,glmf,glmf2,ml4", "--context-split", "on"]
    _, default = exporter.build_worklist(exporter.parse_args(argv + ["--mla-kv-caches", "fp8"]), props)
    manifest, work = exporter.build_worklist(exporter.parse_args(argv + ["--mla-kv-caches", "i8,bf16"]), props)
    names = lambda items: [(family, stem, op, params) for family, stem, op, params, _ in items]
    assert names(item for item in work if item[3].get("kv_cache", "fp8") == "fp8") == names(default)
    added = {(family, stem): params for family, stem, _, params, _ in work if params.get("kv_cache", "fp8") != "fp8"}
    assert {("glmf", f"sparse_mla_decode_kvi8_m{WIDE}"), ("glmf2", "mla_producer_kvbf16_m4096"),
            ("glm2", "producer_kvbf16_m64"), ("ml4", "paged_staging_gather_kv_nope_kvbf16"),
            ("ml42", "sparse_mla_nope_prefill_kvi8_m4096"), ("ml4", "draft_producer_kvi8_m64"),
            ("glm", "paged_staging_gather_kv_kvi8"), ("glmf", "paged_staging_gather_kv_kvbf16")} <= added.keys()
    assert {family for family, stem in added if stem.startswith("sparse_mla_partial_")} == {"glm", "glmf", "ml4"}
    # BF16 / integer records have one reader: no attention-precision alternates of them.
    assert not [stem for stem, params in added.items() if "attention_precision" in params]


def test_each_geometry_exports_its_own_records_by_default(exporter, monkeypatch, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("cutlass")
    monkeypatch.setattr(exporter, "mla_kv_kernels", lambda context_split: True)
    monkeypatch.setattr(exporter, "mla_bms_kernels", lambda: True)
    glm, flash = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"), ("fp8", "bf16", "i8", "i4", "i4m")
    int_only = ("fp8", "i8", "i8:i8", "i4", "i4:i8")
    expected = {**dict.fromkeys(("glm", "glm2", "glm_stage", "glm2_stage", "ml4"), glm),
                **dict.fromkeys(("glmf", "glmf2", "glmf_stage", "glmf2_stage"), flash),
                **dict.fromkeys(("kimik3", "kimik31", "kimi_split", "hy4f", "hy4f2", "hy4", "hy42"), int_only),
                "flash": ("fp8",), "qwen4": ("fp8",)}
    assert exporter.geometry_kv_caches("families", list(expected), True) == expected
    assert exporter.geometry_kv_caches("i8", ["glm", "qwen4"], False) == dict.fromkeys(("glm", "qwen4"), ("fp8", "i8"))
    props = types.SimpleNamespace(major=12, minor=0)
    argv = ["--output-dir", str(tmp_path), "--geometry", "glm,glm2,glmf,glmf2,glm_stage,glmf_stage,ml4",
            "--context-split", "on"]
    _, fp8 = exporter.build_worklist(exporter.parse_args(argv + ["--mla-kv-caches", "fp8"]), props)
    _, work = exporter.build_worklist(exporter.parse_args(argv), props)
    names = lambda items: [(family, stem, op, params) for family, stem, op, params, _ in items]
    # FP8's programs are the same, in the same order. The rest are only other records' programs.
    added = [item for item in work if item[3].get("kv_cache", "fp8") != "fp8"]
    assert names(item for item in work if item[3].get("kv_cache", "fp8") == "fp8") == names(fp8)
    assert len({item[:2] for item in work}) == len(work) == len(fp8) + len(added)
    flash_records = {params["kv_cache"] for family, _, _, params, _ in added if family.startswith("glmf")}
    assert flash_records == {"bf16", "i8", "i4", "i4m"}
    assert {params["kv_cache"] for family, _, _, params, _ in added if family == "glm"} == {
        "bf16", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8", "i4m:bf16", "i4m:i8"}
    # A pin without the MLA BMS kernels exports none of the BMS records by default.
    monkeypatch.setattr(exporter, "mla_bms_kernels", lambda: False)
    without = exporter.geometry_kv_caches("families", list(expected), True)
    assert without == {name: tuple(kv for kv in caches if not kv.startswith("i4m")) for name, caches in expected.items()}


def test_both_builds_use_the_default_records():
    """The native build and the placement inputs take each geometry's list from the exporter itself."""
    for path in ("native/cmake/shared/dsv4_programs.cmake", "scripts/build/export-placement-inputs.py",
                 "scripts/build/placement-jobs.json"):
        assert "mla-kv-caches" not in (ROOT / path).read_text(), path


def test_spellings_and_refusals(exporter, monkeypatch):
    monkeypatch.setattr(exporter, "mla_kv_kernels", lambda context_split: True)
    assert exporter.mla_kv_caches("i4:bf16, i8:bf16,i8,fp8", ["glm"], False) == ("fp8", "i4", "i8")
    assert exporter.mla_kv_caches("i8:i8,i4:i8", ["ml4"], True) == ("fp8", "i8:i8", "i4:i8")
    for geometry in ("glmf", "glmf2", "glmf_stage", "glmf2_stage"):
        with pytest.raises(SystemExit, match="NoPE"):
            exporter.mla_kv_caches("i8,i8:i8", ["glm", geometry], False)
    with pytest.raises(SystemExit, match="takes fp8"):
        exporter.mla_kv_caches("fp16", ["glm"], False)
    monkeypatch.setattr(exporter, "mla_bms_kernels", lambda: True)
    assert exporter.mla_kv_caches("i4m:bf16,i4m:i8", ["glm"], False) == ("fp8", "i4m", "i4m:i8")
    with pytest.raises(SystemExit, match="NoPE"):
        exporter.mla_kv_caches("i4m:i8", ["glmf"], False)
    monkeypatch.setattr(exporter, "mla_bms_kernels", lambda: False)
    with pytest.raises(SystemExit, match="MLA BMS kernels"):
        exporter.mla_kv_caches("i4m", ["glm"], False)


# The BMS pages (#419): per record the K2 writers and readers at the BMS tag (NoPE ``_kvi4m`` in
# both launches), and the shared open-page writer and two seals per page geometry under the
# family's own prefix, exactly the names ``glm5/bms.rs`` ``page_programs`` binds.
BMS_ROPE = {"i4m": ("i4m", "i4m:bf16"), "i4m:i8": ("i4m_i8", "i4m:i8")}
BMS = ("fp8", "i4m", "i4m:i8")


def bms_stems(stems, kv_caches, rope):
    return {tagged(stem, BMS_ROPE[kv][0] if is_rope(stem, rope) else "i4m")
            for kv in kv_caches if kv != "fp8" for stem in stems}


def seal_stems(tags, nope=False):
    stems = {f"mla_bms_{s}_kv{t}" for s in ("open_write", "seal", "seal_from") for t in tags}
    return stems | ({f"mla_bms_{s}_nope_kvi4m" for s in ("open_write", "seal", "seal_from")} if nope else set())


def test_bms_records_export_writers_readers_and_seals(exporter, sparkinfer):
    seals = {"glm": seal_stems(("i4m", "i4m_i8")), "ml4": seal_stems(("i4m", "i4m_i8"), nope=True),
             "glmf": seal_stems(("i4m",))}
    for family, (programs, dependent, rope) in listings(exporter, sparkinfer).items():
        kv_caches = ("fp8", "i4m") if family.startswith("glmf") else BMS
        default, full = programs(("fp8",)), programs(kv_caches)
        assert [(s, op, p) for s, op, p, _ in fp8_entries(full)] == [(s, op, p) for s, op, p, _ in default], family
        added = {stem for stem, *_ in full} - {stem for stem, *_ in default}
        # GLM Flash's wide (128-row) decode never takes BMS pages: a BMS step verifies at most 64.
        expected = set() if family == "glmf_wide" else bms_stems(dependent, kv_caches, rope)
        assert added == expected | seals.get(family, set()), family
    by_stem = lambda entries: {stem: (op, params, thunk) for stem, op, params, thunk in entries}
    ml4 = by_stem(exporter.ml4_programs(sparkinfer.ml4.ML4, DECODE, PREFILL, CONTEXT, BMS))
    assert ml4[f"rank_pack_nope_kvi4m_m{DECODE}"][1]["kv_cache"] == "i4m"
    assert ml4[f"rank_pack_kvi4m_i8_m{DECODE}"][1]["kv_cache"] == "i4m:i8"
    assert ml4["mla_bms_seal_nope_kvi4m"][1] == {"kv_cache": "i4m", "rope": False}
    assert ml4["mla_bms_seal_from_kvi4m_i8"][2].keywords == {"rope_fmt": "i8", "name": "ml4_mla_bms_seal_from_kvi4m_i8"}
    glmf = by_stem(exporter.glmf_programs(sparkinfer.GLMF, DECODE, PREFILL, CONTEXT, ("fp8", "i4m")))
    assert glmf["mla_bms_open_write_kvi4m"][2].keywords == {"rope_fmt": None, "name": "glmf_mla_bms_open_write_kvi4m"}
    glm = by_stem(exporter.glm_programs(sparkinfer.GLM53, DECODE, PREFILL, CONTEXT, BMS))
    assert glm[f"sparse_mla_decode_kvi4m_m{DECODE}"][1]["kv_cache"] == "i4m:bf16"
    # No BMS record, no seal.
    assert not any(stem.startswith("mla_bms") for stem in by_stem(exporter.glm_programs(
        sparkinfer.GLM53, DECODE, PREFILL, CONTEXT, ALL)))



def test_k2_probe_fails_closed(exporter, monkeypatch, sparkinfer):
    """The probe itself, against entry points with and without the K2/K4 contract."""
    def pre_k2(g=None, *, route="prefill", max_rows=1, sm_count=None, precision="fp8"):
        raise AssertionError("never compiled")
    def k2(g=None, *, route="prefill", max_rows=1, sm_count=None, precision="fp8", kv_cache="fp8"):
        raise AssertionError("never compiled")
    monkeypatch.setattr(sparkinfer.mla, "compile_glm_sparse_mla_aot", pre_k2)
    assert exporter.mla_kv_caches("fp8", ["glm"], True) == ("fp8",)  # FP8 alone never needs K2
    with pytest.raises(SystemExit, match=r"needs the K2 kernels \(#2942 Pin Bump #2\)"):
        exporter.mla_kv_caches("i8", ["glm"], False)
    monkeypatch.setattr(sparkinfer.mla, "compile_glm_sparse_mla_aot", k2)
    monkeypatch.delattr(sparkinfer.split, "compile_mla_paged_staging_gather_aot", raising=False)
    assert exporter.mla_kv_caches("i8", ["glm"], False) == ("fp8", "i8")
    with pytest.raises(SystemExit, match="K2 kernels.*K4"):
        exporter.mla_kv_caches("i8", ["glm"], True)
    monkeypatch.setattr(sparkinfer.split, "compile_mla_paged_staging_gather_aot", k2, raising=False)
    assert exporter.mla_kv_caches("bf16", ["ml4"], True) == ("fp8", "bf16")


def test_bms_records_have_no_live_programs(exporter):
    """#419 stage 1 decodes BMS pages without CUDA graphs: the live export context drops the GLM
    5.3 / ML4 / GLM Flash BMS records (GLM Flash's live writer table has no `i4m` tag), keeps
    their other records in order, and leaves every other geometry's records alone."""
    kv_caches = {
        "glm": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"),
        "ml4": ("fp8", "i4", "i4m", "i4m:i8"),
        "glmf": ("fp8", "bf16", "i8", "i4", "i4m"),
        "glmf_stage": ("fp8", "i4m"),
        "hy4f": ("fp8", "i8", "i4m"),
        "ling3": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"),
    }
    live = exporter.live_kv_caches(kv_caches)
    assert live == {
        "glm": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"),
        "ml4": ("fp8", "i4"),
        "glmf": ("fp8", "bf16", "i8", "i4"),
        "glmf_stage": ("fp8",),
        "hy4f": ("fp8", "i8", "i4m"),
        "ling3": ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"),
    }
    families = exporter.MLA_KV_FAMILY_CACHES
    bms_families = {name for name, records in families.items()
                    if set(records) & set(exporter.MLA_BMS_KV_CACHES)}
    # GLM/ML4/GLM-Flash BMS records decode graphless; Ling-3.2-flash ships native *_live BMS twins.
    assert {name for name in bms_families if name.startswith(("glm", "ml4"))} <= exporter.GLM_BMS_GRAPHLESS
    assert bms_families - exporter.GLM_BMS_GRAPHLESS == {"ling3", "ling32"}
