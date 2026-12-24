"""K2 integer MLA record exports (``--mla-kv-caches``) for Kimi K3 / K3.1 (and its split
writers) and Hy4 / Hy4-flash in python/tools/aot/export_b12x_dsv4_aot.py and
export_b12x_hy4_aot.py: listed against the pinned SparkInfer, never compiled (CPU dev container:
scripts/build/cuteafd-dev.sh cpu -- python3 -m pytest <this file>)."""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("cutlass")

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python/tools/aot"
DECODE, PREFILL, WIDE, CONTEXT = 64, 256, 128, 1 << 20
ALL = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")
# The Rust contract written out: MlaKvLayout::program_tag (Kimi's program_suffix is "_" + tag)
# and kernel_kv_cache of each integer record. BF16 and FP8 ship already for these families.
INT = {"i8": ("i8", "i8:bf16"), "i8:i8": ("i8_i8", "i8:i8"), "i4": ("i4", "i4:bf16"), "i4:i8": ("i4_i8", "i4:i8")}


@pytest.fixture()
def exporter(monkeypatch):
    for name in ("B12X_COMPILE_DISK_CACHE", "B12X_COMPILE_MEMORY_CACHE"):
        monkeypatch.setenv(name, "1")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("export_b12x_dsv4_aot_kimi_hy4_kv_under_test",
                                                  AOT / "export_b12x_dsv4_aot.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def hy4(exporter):
    import export_b12x_hy4_aot
    return export_b12x_hy4_aot


@pytest.fixture()
def kimi_split(exporter):
    import export_b12x_kimi_split_aot
    return export_b12x_kimi_split_aot


def rope_records(kv_caches):
    return [INT[kv] for kv in kv_caches if kv in INT]


def kimi_stems(kv_caches):
    """K3: dense readers (decode/verify at 64 and 128 rows, extend at 256), owned-page context
    partials at both decode capacities, the record gather, and the windowed DFlash2 i8 ring."""
    out = set()
    for tag, _ in rope_records(kv_caches):
        for h in ("", "_h96"):
            out |= {f"dense_mla_{m}{h}_{tag}_m{r}" for m in ("decode", "verify") for r in (DECODE, WIDE)}
            out.add(f"dense_mla_extend{h}_{tag}_m{PREFILL}")
        out |= {f"mla_partial_{tag}_h{b}_t{t}_m{r}" for b in (0, 48) for t in (8, 16) for r in (DECODE, WIDE)}
        out.add(f"paged_staging_gather_{tag}")
        out.add(f"mla_packed_rank_norm_{tag}_m4096")
    if "i8" in kv_caches:
        out |= {f"mla_draft_producer_i8_m{DECODE}", f"mla_draft_producer_fp8_weights_i8_m{DECODE}"}
        out |= {f"mla_draft_{op}_{w}_i8_m{DECODE}" for op in ("attention", "partial") for w in ("full", "w4096")}
    return out


def k31_stems(kv_caches):
    out = set()
    for tag, _ in rope_records(kv_caches):
        for r in (DECODE, PREFILL, WIDE):
            out |= {f"sparse_mla{h}_{tag}_m{r}" for h in ("", "_h96")}
            out |= {f"sparse_mla_partial_{tag}_h{b}_m{r}" for b in (0, 48)}
        out.add(f"paged_staging_gather_{tag}")
        out.add(f"mla_packed_rank_norm_{tag}_m4096")
    if "i8" in kv_caches:
        out |= {"mla_draft_producer_causal_h96_i8_m64", "mla_draft_attention_causal_w1024_i8_m64",
                "mla_draft_producer_fp8_weights_causal_h96_i8_m64"}
    return out


def hy4_stems(family, tp, kv_caches):
    half = 16 if family == "hy4f" else 32
    out = set()
    for tag, _ in rope_records(kv_caches):
        out |= {f"mla_rank_norm_pack_{tag}", f"mla_dsa_decode_{tag}", f"draft_attention_{tag}"}
        out |= {f"draft_gather_{tag}"} if tp == 1 else {
            f"mla_dsa_partial_{tag}_h0", f"mla_dsa_partial_{tag}_h{half}", f"paged_staging_gather_kv_{tag}"}
    if family == "hy4f":
        # The SWA-512 ring: the i8 latent with each record's RoPE key.
        for tag in dict.fromkeys("i8_i8" if kv.endswith(":i8") else "i8" for kv in kv_caches if kv in INT):
            out |= {f"mla_swa_decode_{tag}", f"mla_swa_extend_{tag}"}
    return out


def listings(e, hy4, kimi_split):
    """name -> (list of (stem, op, params, thunk) for kv_caches, expected integer stems)."""
    from b12x.integration.cuteafd import KDAGeometry
    g = KDAGeometry(hidden=7168, kda_heads=96).head_split(2)
    records = e.mla_int_records
    split = lambda kv: [(stem, "kimi_split", {"max_rows": cap}, thunk)
                        for stem, thunk, cap in kimi_split.programs(records(kv))]
    split_stems = lambda kv: {f"{p}mla_rank_norm_kv{s}_{tag}_m4096" for p in ("", "kimik31_") for s in (576, 640)
                              for tag, _ in rope_records(kv)}
    out = {"kimik3": (lambda kv: e.kimi_kda_programs(g, DECODE, PREFILL, CONTEXT, kv), kimi_stems),
           "kimik31": (lambda kv: e.kimi_k31_programs(g, DECODE, PREFILL, CONTEXT, kv), k31_stems),
           "kimi_split": (split, split_stems)}
    for family, make in (("hy4f", hy4.programs), ("hy4", hy4.hy4_programs)):
        for tp in (1, 2):
            out[f"{family}{tp}"] = (lambda kv, make=make, tp=tp: make(tp, DECODE, 4096, CONTEXT, records(kv)),
                                    lambda kv, family=family, tp=tp: hy4_stems(family, tp, kv))
    return out


def test_existing_entries_unchanged_and_records_appended_last(exporter, hy4, kimi_split):
    for family, (programs, expected) in listings(exporter, hy4, kimi_split).items():
        default, full = programs(("fp8",)), programs(ALL)
        # Every existing program first, in order, with its params; the records follow.
        assert [(s, op, p) for s, op, p, _ in full[:len(default)]] == [(s, op, p) for s, op, p, _ in default], family
        added = full[len(default):]
        assert len({stem for stem, *_ in full}) == len(full), family
        assert {stem for stem, *_ in added} == expected(ALL), family
        # BF16 alone adds nothing: it ships already.
        assert [s for s, *_ in programs(("fp8", "bf16"))] == [s for s, *_ in default], family
        if family != "kimi_split":
            kernels = {kernel for _, kernel in INT.values()}
            assert all(params["kv_cache"] in kernels for _, _, params, _ in added), family
        # Windowed drafter rings and SWA rings take i8 only: i4 alone adds no ring programs.
        i4 = {s for s, *_ in programs(("fp8", "i4"))} - {s for s, *_ in default}
        assert i4 == expected(("fp8", "i4")), family
        assert not [s for s in i4 if "mla_draft" in s or s.endswith("_i8_m64")], family


def test_records_bind_the_canonical_kernel_kv_cache(exporter, hy4, kimi_split):
    by_stem = lambda entries: {stem: (op, params, thunk) for stem, op, params, thunk in entries}
    lists = listings(exporter, hy4, kimi_split)
    k3 = by_stem(lists["kimik3"][0](ALL))
    for tag, kernel in INT.values():
        op, params, thunk = k3[f"dense_mla_extend_h96_{tag}_m{PREFILL}"]
        assert (op, params) == ("dense_mla", {"mode": "extend", "max_rows": PREFILL, "heads": 96, "kv_cache": kernel})
        assert thunk.__defaults__ == ("extend", PREFILL, 96, kernel)
        op, params, thunk = k3[f"paged_staging_gather_{tag}"]
        assert params == {"page_rows": 64, "kv_cache": kernel}
        assert k3[f"mla_partial_{tag}_h48_t8_m{WIDE}"][2].__defaults__ == (kernel, 48, 8)
    for tag, kernel in INT.values():
        op, params, thunk = k3[f"mla_packed_rank_norm_{tag}_m4096"]
        assert (op, params) == ("mla_packed_rank_norm", {"max_rows": 4096, "kv_cache": kernel, "norm_eps": 1e-6})
        assert thunk.args == (kernel, 1e-6)
    assert k3[f"mla_draft_partial_w4096_i8_m{DECODE}"][1]["kv_cache"] == "i8:bf16"
    k31 = by_stem(lists["kimik31"][0](ALL))
    for tag, kernel in INT.values():
        op, params, thunk = k31[f"mla_packed_rank_norm_{tag}_m4096"]
        assert (op, params) == ("mla_packed_rank_norm", {"max_rows": 4096, "kv_cache": kernel, "norm_eps": 1e-5})
        assert thunk.args == (kernel, 1e-5)
    assert k31[f"sparse_mla_partial_i4_i8_h0_m{PREFILL}"][2].__defaults__ == (PREFILL, "i4:i8", 0)
    assert k31["mla_draft_attention_causal_w1024_i8_m64"][1]["window_size"] == 1024
    split = {stem: thunk for stem, thunk, _ in kimi_split.programs(exporter.mla_int_records(ALL))}
    assert split["kimik31_mla_rank_norm_kv640_i8_m4096"].args == ("i8:bf16", 1e-5, 640)
    assert split["mla_rank_norm_kv576_i4_i8_m4096"].args == ("i4:i8", 1e-6, 576)
    hy4f2 = by_stem(lists["hy4f2"][0](ALL))
    assert hy4f2["mla_dsa_partial_i8_i8_h16"][2].args == ("i8:i8", 16)
    assert hy4f2["mla_swa_extend_i8_i8"][1]["kv_cache"] == "i8:i8"
    assert hy4f2["mla_swa_decode_i8"][1] == {"max_rows": DECODE, "kv_cache": "i8:bf16"}
    hy42 = by_stem(lists["hy42"][0](ALL))
    assert hy42["mla_dsa_partial_i4_h32"][2].args == ("i4:bf16", 32)
    assert hy42["paged_staging_gather_kv_i4"][2].args == ("i4:bf16",)
    assert hy42["draft_attention_i8"][1]["max_rows"] == 7 * 64


def test_worklist_appends_kimi_and_hy4_records(exporter, monkeypatch, tmp_path):
    monkeypatch.setattr(exporter, "mla_kv_kernels", lambda context_split: True)
    monkeypatch.setattr(exporter, "kimi_hy4_kv_kernels", lambda: True)
    props = types.SimpleNamespace(major=12, minor=0)
    argv = ["--output-dir", str(tmp_path), "--geometry", "kimik3,kimik31,kimi_split,hy4f,hy4f2,hy4,hy42"]
    _, default = exporter.build_worklist(exporter.parse_args(argv + ["--mla-kv-caches", "fp8"]), props)
    _, work = exporter.build_worklist(exporter.parse_args(argv + ["--mla-kv-caches", "i8,i4:i8"]), props)
    names = lambda items: [(family, stem) for family, stem, *_ in items]
    assert set(names(default)) <= set(names(work))
    added = set(names(work)) - set(names(default))
    assert {("kimik3", f"dense_mla_decode_i8_m{DECODE}"), ("kimik3", "paged_staging_gather_i4_i8"),
            ("kimik3", "mla_packed_rank_norm_i8_m4096"), ("kimik31", "mla_packed_rank_norm_i4_i8_m4096"),
            ("kimik3", f"mla_draft_producer_i8_m{DECODE}"), ("kimik31", "sparse_mla_h96_i4_i8_m4096"),
            ("kimik31", "paged_staging_gather_i8"), ("kimi_split", "kimik31_mla_rank_norm_kv576_i8_m4096"),
            ("hy4f", "mla_swa_extend_i8_i8"), ("hy4f2", "mla_dsa_partial_i4_i8_h16"),
            ("hy4", "draft_gather_i8"), ("hy42", "paged_staging_gather_kv_i8")} <= added
    assert not [stem for _, stem in added if "_i4" in stem and ("mla_draft" in stem or "swa" in stem)]


def test_default_families_mode_exports_hy4_and_hy4f_integer_records(exporter, monkeypatch, tmp_path):
    monkeypatch.setattr(exporter, "mla_kv_kernels", lambda context_split: True)
    monkeypatch.setattr(exporter, "kimi_hy4_kv_kernels", lambda: True)
    props = types.SimpleNamespace(major=12, minor=0)
    geometries = ("hy4f", "hy4f2", "hy4", "hy42")
    assert exporter.geometry_kv_caches("families", list(geometries), True) == dict.fromkeys(
        geometries, ("fp8", "i8", "i8:i8", "i4", "i4:i8"))
    argv = ["--output-dir", str(tmp_path), "--geometry", ",".join(geometries)]
    _, fp8 = exporter.build_worklist(exporter.parse_args(argv + ["--mla-kv-caches", "fp8"]), props)
    _, default = exporter.build_worklist(exporter.parse_args(argv), props)
    names = lambda items: [(family, stem) for family, stem, *_ in items]
    assert set(names(fp8)) <= set(names(default))
    added = set(names(default)) - set(names(fp8))
    expected_by_family = {
        "hy4f": hy4_stems("hy4f", 1, ALL) | {"mla_swa_decode_i8_m128", "mla_swa_decode_i8_i8_m128"},
        "hy4f2": hy4_stems("hy4f", 2, ALL) | {"mla_swa_decode_i8_m128", "mla_swa_decode_i8_i8_m128"},
        "hy4": hy4_stems("hy4", 1, ALL),
        "hy42": hy4_stems("hy4", 2, ALL),
    }
    assert {family: len(stems) for family, stems in expected_by_family.items()} == {
        "hy4f": 22, "hy4f2": 30, "hy4": 16, "hy42": 24}
    assert added == {(family, stem) for family, stems in expected_by_family.items() for stem in stems}
    assert len(added) == 92
    for tp1, tp2 in (("hy4f", "hy4f2"), ("hy4", "hy42")):
        _, solo = exporter.build_worklist(exporter.parse_args(["--output-dir", str(tmp_path), "--geometry", tp2]), props)
        assert {(tp1, f"{prefix}_{tag}") for tag, _ in INT.values()
                for prefix in ("mla_rank_norm_pack", "draft_attention", "draft_gather")} <= set(names(solo))


def test_hy41_flash_logit_correction_ships_once_with_either_layout(exporter, monkeypatch, tmp_path):
    monkeypatch.setattr(exporter, "mla_kv_kernels", lambda context_split: True)
    monkeypatch.setattr(exporter, "kimi_hy4_kv_kernels", lambda: True)
    props = types.SimpleNamespace(major=12, minor=0)
    for geometry in ("hy4f", "hy4f2", "hy4f,hy4f2"):
        _, work = exporter.build_worklist(exporter.parse_args(["--output-dir", str(tmp_path), "--geometry", geometry]), props)
        named = [(family, stem) for family, stem, *_ in work]
        assert named.count(("hy4f", "draft_slot_scale")) == named.count(("draft_bf16", "k128_n120832_f32")) == 1, geometry


def test_draft_attention_layout_follows_the_launched_rows():
    """Hy4.1-flash drafts seven rows a request with Hy4-flash's attention, exported for six: the splits do not depend
    on the exported limits, and the scratch is a fixed size per launched row."""
    from b12x.integration.cuteafd.hy4_mla import Hy4MlaGeometry, hy4_attention_layout
    for heads in (32, 16):
        for _, kv_cache in [("", "bf16"), ("", "fp8"), ("", "i4m:bf16"), ("", "i4m:i8"), *INT.values()]:
            g = Hy4MlaGeometry(heads=heads, window_size=None, kv_cache=kv_cache)
            six, seven = (hy4_attention_layout(g, rows * 64, max_context=2048 + rows, mode="decode") for rows in (6, 7))
            assert [six[key] for key in ("num_splits", "chunks_per_split")] == [seven[key] for key in ("num_splits", "chunks_per_split")]
            assert (six["scratch_bytes"], seven["scratch_bytes"]) == tuple(rows * 64 * heads * 16 * 1028 for rows in (6, 7))


def test_kimi_hy4_records_fail_closed_without_the_k2_kernels(exporter, monkeypatch, tmp_path):
    monkeypatch.setattr(exporter, "mla_kv_kernels", lambda context_split: True)
    monkeypatch.setattr(exporter, "kimi_hy4_kv_kernels", lambda: False)
    props = types.SimpleNamespace(major=12, minor=0)
    for geometry in ("kimik3", "kimik31", "kimi_split", "hy4f", "hy42"):
        argv = ["--output-dir", str(tmp_path), "--geometry", geometry]
        with pytest.raises(SystemExit, match=r"Kimi / Hy4 needs the K2 kernels \(#2942 Pin Bump #2\)"):
            exporter.build_worklist(exporter.parse_args(argv + ["--mla-kv-caches", "i8"]), props)
        # BF16 and FP8 ship already: no K2 kernels needed for these families.
        exporter.check_kimi_hy4_kv_caches(("fp8", "bf16"), [geometry])


def test_k2_probe_reads_the_geometries_and_k4_gather(exporter, monkeypatch):
    from b12x.integration.cuteafd import context_split, hy4_mla, kimi_mla

    def refuses(**kwargs):
        if kwargs.get("kv_cache", "bf16") not in ("bf16", "fp8"):
            raise ValueError("pre-K2 geometry")

    monkeypatch.setattr(kimi_mla, "KimiMlaGeometry", refuses)
    monkeypatch.setattr(hy4_mla, "Hy4MlaGeometry", lambda **kwargs: None)
    monkeypatch.setattr(context_split, "compile_mla_paged_staging_gather_aot", lambda **kwargs: None, raising=False)
    assert exporter.kimi_hy4_kv_kernels() is False
    monkeypatch.setattr(kimi_mla, "KimiMlaGeometry", lambda **kwargs: None)
    assert exporter.kimi_hy4_kv_kernels() is True
    monkeypatch.delattr(context_split, "compile_mla_paged_staging_gather_aot")
    assert exporter.kimi_hy4_kv_kernels() is False


def test_packed_integer_rank_norm_fails_closed_on_old_cache_abi(exporter, kimi_split, monkeypatch):
    import torch
    from b12x.integration.cuteafd import kimi_mla
    from b12x.integration.cuteafd._common import Operand
    entries = kimi_split.stock_integer_rank_norm_programs(True, exporter.mla_int_records(("i8",)))
    assert len(entries) == 1
    build = entries[0][-1]
    old = types.SimpleNamespace(operands=(Operand("cache", torch.bfloat16, "[pages,64,576]", "inout"),))
    monkeypatch.setattr(kimi_mla, "compile_kimi_mla_packed_rank_norm_aot", lambda g, *, max_rows=4096: old)
    with pytest.raises(RuntimeError, match="format-aware cache ABI"):
        build()
    good = types.SimpleNamespace(operands=(Operand("cache", torch.uint8, "[pages,64,672]", "inout"),))
    monkeypatch.setattr(kimi_mla, "compile_kimi_mla_packed_rank_norm_aot", lambda g, *, max_rows=4096: good)
    assert build() is good


def test_packed_integer_rank_norm_pre_catalog_guard_is_scoped(exporter, monkeypatch, tmp_path):
    import torch
    from b12x.integration.cuteafd import kimi_mla
    from b12x.integration.cuteafd._common import Operand
    monkeypatch.setattr(exporter, "mla_kv_kernels", lambda context_split: True)
    monkeypatch.setattr(exporter, "kimi_hy4_kv_kernels", lambda: True)
    props = types.SimpleNamespace(major=12, minor=0)
    argv = ["--output-dir", str(tmp_path), "--mla-kv-caches", "i8,i4:i8"]
    # Pre-#2b source has valid K2 geometry and K4 gather but no static packed ABI.
    describe = kimi_mla.kimi_mla_packed_rank_norm_cache_operand
    monkeypatch.delattr(kimi_mla, "kimi_mla_packed_rank_norm_cache_operand")
    for family in ("kimik3", "kimik31"):
        with pytest.raises(SystemExit, match="format-aware cache ABI"):
            exporter.build_worklist(exporter.parse_args(argv + ["--geometry", family]), props)
    assert not (tmp_path / "program-catalog.json").exists()
    for family in ("kimi_split", "hy4f", "hy42"):
        exporter.build_worklist(exporter.parse_args(argv + ["--geometry", family]), props)
    exporter.build_worklist(exporter.parse_args(argv + ["--geometry", "kimik3", "--only", "dense_mla_decode_i8_m64"]), props)
    # Even if a static descriptor exists, it must match the actual requested width.
    monkeypatch.setattr(kimi_mla, "kimi_mla_packed_rank_norm_cache_operand",
                        lambda g: Operand("cache", torch.bfloat16, "[pages,64,576]", "inout"), raising=False)
    with pytest.raises(SystemExit, match="format-aware cache ABI"):
        exporter.build_worklist(exporter.parse_args(argv + ["--geometry", "kimik3"]), props)
    monkeypatch.setattr(kimi_mla, "kimi_mla_packed_rank_norm_cache_operand", describe)
    _, work = exporter.build_worklist(exporter.parse_args(argv + ["--geometry", "kimik3,kimik31"]), props)
    assert ("kimik3", "mla_packed_rank_norm_i8_m4096") in {(family, stem) for family, stem, *_ in work}
    assert ("kimik31", "mla_packed_rank_norm_i4_i8_m4096") in {(family, stem) for family, stem, *_ in work}


# The SparkInfer Wave E BMS exports the daemon's Rust tests check its bindings against.
WAVE_E = ROOT / "rust/crates/cuteafd-daemon/tests/fixtures/ernie_hy4_bms_programs_32c99937.json"


def test_hy4_bms_pages_export_exactly_the_launched_programs(exporter, hy4, monkeypatch):
    """#421, #483: on the pinned SparkInfer (Wave E), one-GPU Hy4 and Hy4-flash export, per BMS record,
    the shared open-page writer and seals, the paged DSA reader and DFly2's pack, attention and
    recall gather, plus the record-independent pre-pass: the Wave E names (no ``*_live`` twin, no
    TP2 partial or page gather), each at the inventory's capacity and record. They follow every
    existing program and precede the K2 records; two-GPU exports add the TP2 set with ContextSplit's
    partials and page gather, and a pin without the inventory adds none."""
    import json
    wave_e = {entry["name"]: entry for entry in json.loads(WAVE_E.read_text())["programs"]}
    for family, make in (("hy4f", hy4.programs), ("hy4", hy4.hy4_programs)):
        bms = hy4.bms_programs(family, 1, DECODE, 4096)
        names = {f"{family}_{stem}" for stem, *_ in bms}
        expected = {name for name in wave_e if name.startswith(f"{family}_") and not name.endswith("_live")}
        assert names == expected and len(names) == 15, family
        for stem, op, params, _ in bms:
            entry = wave_e[f"{family}_{stem}"]
            assert op == stem and params["max_rows"] == entry["capacity_rows"], stem
            assert params.get("kv_cache") == entry["geometry"].get("kv_cache"), stem
        # Two GPUs (#483): ContextSplit's TP2 set, its partial readers and page gather included
        # and its recall gather the TP1 one; every Wave E TP2 export, none twice.
        tp2 = {"hy4": "hy42", "hy4f": "hy4f2"}[family]
        bms2 = hy4.bms_programs(family, 2, DECODE, 4096)
        names2 = [f"{tp2}_{stem}" for stem, *_ in bms2]
        expected2 = {name for name in wave_e if name.startswith(f"{tp2}_") and not name.endswith("_live")}
        assert set(names2) == expected2 and len(names2) == len(expected2) == 19, family
        assert any("_mla_dsa_partial_" in name for name in names2) and not any("draft_gather" in name for name in names2)
        for stem, op, params, _ in bms2:
            entry = wave_e[f"{tp2}_{stem}"]
            assert op == stem and params["max_rows"] == entry["capacity_rows"], stem
            assert params.get("kv_cache") == entry["geometry"].get("kv_cache"), stem
        listed = [stem for stem, *_ in make(1, DECODE, 4096, CONTEXT, rope_records(ALL))]
        existing = [stem for stem, *_ in make(1, DECODE, 4096, CONTEXT, ())]
        assert listed[:len(existing)] == existing and set(listed[len(existing) - len(bms):len(existing)]) == {s for s, *_ in bms}
    from b12x.integration.cuteafd import hy4_mla
    monkeypatch.delattr(hy4_mla, "hy4_bms_program_inventory")
    assert all(hy4.bms_programs(family, tp, DECODE, 4096) == [] for family in ("hy4", "hy4f") for tp in (1, 2))
