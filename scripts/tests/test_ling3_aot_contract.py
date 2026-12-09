"""CPU-only AOT exporter, live-program registry, and zero-regression contracts for Ling-3.2-flash (#503)."""

from __future__ import annotations

from functools import partial
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"


def _stub_kda_inventory(*, tp=1, include_bf16_state=True, include_live=True, seq_ctas=1, prefill_rows=4096):
    if tp not in (1, 2):
        raise ValueError(f"Ling KDA tp must be 1 or 2, got {tp!r}")
    prefix = "ling3" if tp == 1 else "ling32"
    state_dtypes = ("float32", "bfloat16") if include_bf16_state else ("float32",)

    def fake_core(g, **kw):
        return ("compile_ling3_kda_core_aot", g, kw)

    def fake_commit(g, **kw):
        return ("compile_ling3_kda_commit_aot", g, kw)

    g = f"LING3_KDA_TP{tp}"
    items = {}
    for sd in state_dtypes:
        s_tag = "" if sd == "float32" else "_bf16"
        for cap in (64, 128):
            base = f"{prefix}_kda_core_m{cap}{s_tag}"
            items[base] = (
                cap,
                partial(fake_core, g, max_rows=cap, decode=True, state_dtype=sd, seq_ctas=seq_ctas, live_rows=False),
            )
            if include_live:
                items[f"{base}_live"] = (
                    cap,
                    partial(fake_core, g, max_rows=cap, decode=True, state_dtype=sd, seq_ctas=seq_ctas, live_rows=True),
                )
            commit_name = f"{prefix}_kda_commit_m{cap}{s_tag}"
            items[commit_name] = (
                cap,
                partial(fake_commit, g, state_dtype=sd, replay_rows=cap),
            )
        pre_name = f"{prefix}_kda_core_m{prefill_rows}{s_tag}"
        items[pre_name] = (
            prefill_rows,
            partial(fake_core, g, max_rows=prefill_rows, decode=False, state_dtype=sd, live_rows=False),
        )
    return items


def _stub_mla_inventory(*, heads=64, include_bms=False, include_live=True, max_context=1048576, prefill_rows=4096):
    if heads not in (32, 64):
        raise ValueError(f"Ling MLA heads must be 32 or 64, got {heads!r}")
    base_fmts = (
        ("bf16", "bf16", False),
        ("fp8", "fp8", False),
        ("i8:bf16", "i8", False),
        ("i8:i8", "i8_i8", False),
        ("i4:bf16", "i4", False),
        ("i4:i8", "i4_i8", False),
    )
    bms_fmts = (
        ("i4m:bf16", "i4m", True),
        ("i4m:i8", "i4m_i8", True),
    )
    fmts = base_fmts + bms_fmts if include_bms else base_fmts

    def make_fn(symbol):
        def _fn(g, **kw):
            return (symbol, g, kw)
        return _fn

    f_q = make_fn("compile_ling3_mla_q_absorb_fp8_aot")
    f_uv = make_fn("compile_ling3_mla_uv_fp8_aot")
    f_guv = make_fn("compile_ling3_mla_gate_uv_fp8_aot")
    f_pack = make_fn("compile_ling3_mla_rank_norm_pack_aot")
    f_dense = make_fn("compile_ling3_dense_mla_aot")
    f_bms_lat = make_fn("compile_ling3_mla_bms_latent_aot")
    f_bms_open = make_fn("compile_ling3_mla_bms_open_write_aot")
    f_bms_seal = make_fn("compile_ling3_mla_bms_seal_aot")
    f_bms_sf = make_fn("compile_ling3_mla_bms_seal_from_launch_rows_aot")

    g_base = f"LingMlaGeometry(heads={heads},kv=fp8)"
    items = {}
    for mode in ("decode", "prefill"):
        cap = 128 if mode == "decode" else prefill_rows
        for stem, fn in (
            (f"ling3_mla_q_absorb_fp8_h{heads}_{mode}", f_q),
            (f"ling3_mla_uv_fp8_h{heads}_{mode}", f_uv),
            (f"ling3_mla_gate_uv_fp8_h{heads}_{mode}", f_guv),
        ):
            items[stem] = (cap, partial(fn, g_base, mode=mode, live_rows=False, name=stem))
            if include_live and mode == "decode":
                live_stem = f"{stem}_live"
                items[live_stem] = (cap, partial(fn, g_base, mode=mode, live_rows=True, name=live_stem))

    for fmt, tag, is_bms in fmts:
        g = f"LingMlaGeometry(heads={heads},kv={fmt})"
        pack_stem = f"ling3_mla_rank_norm_pack_{tag}"
        items[pack_stem] = (prefill_rows, partial(f_pack, g, live_rows=False, name=pack_stem))
        if include_live:
            live_pack = f"{pack_stem}_live"
            items[live_pack] = (64 if is_bms else 128, partial(f_pack, g, live_rows=True, name=live_pack))
        for cap in ((64,) if is_bms else (64, 128)):
            dec_stem = f"ling3_dense_mla_decode_h{heads}_{tag}_m{cap}"
            items[dec_stem] = (
                cap,
                partial(f_dense, g, max_rows=cap, max_context=max_context, mode="decode", live_rows=False, name=dec_stem),
            )
            if include_live:
                live_dec = f"{dec_stem}_live"
                items[live_dec] = (
                    cap,
                    partial(f_dense, g, max_rows=cap, max_context=max_context, mode="decode", live_rows=True, name=live_dec),
                )
        ext_stem = f"ling3_dense_mla_extend_h{heads}_{tag}_m{prefill_rows}"
        items[ext_stem] = (
            prefill_rows,
            partial(f_dense, g, max_rows=prefill_rows, max_context=max_context, mode="extend", live_rows=False, name=ext_stem),
        )
        if is_bms:
            for bms_stem, bms_fn, bms_cap in (
                (f"ling3_mla_bms_open_write_{tag}", f_bms_open, prefill_rows),
                (f"ling3_mla_bms_seal_{tag}", f_bms_seal, 64),
                (f"ling3_mla_bms_seal_from_{tag}", f_bms_sf, prefill_rows),
            ):
                items[bms_stem] = (bms_cap, partial(bms_fn, g, name=bms_stem))

    if include_bms:
        items["ling3_mla_bms_latent"] = (
            prefill_rows,
            partial(f_bms_lat, g_base, live_rows=False, name="ling3_mla_bms_latent"),
        )
        if include_live:
            items["ling3_mla_bms_latent_live"] = (
                64,
                partial(f_bms_lat, g_base, live_rows=True, name="ling3_mla_bms_latent_live"),
            )
    return items


@pytest.fixture()
def ling3_env(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))

    def stub(name, **attrs):
        mod = ModuleType(name)
        for k, v in attrs.items():
            setattr(mod, k, v)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    kda_mod = stub("b12x.integration.cuteafd.ling3_kda", ling3_kda_program_inventory=_stub_kda_inventory)
    mla_mod = stub("b12x.integration.cuteafd.ling3_mla", ling3_mla_program_inventory=_stub_mla_inventory)
    pw_mod = stub(
        "b12x.integration.cuteafd.pointwise",
        compile_bf16_projection_aot=lambda **kw: ("compile_bf16_projection_aot", kw),
    )
    stub("b12x")
    stub("b12x.integration")
    stub("b12x.integration.cuteafd", ling3_kda=kda_mod, ling3_mla=mla_mod, pointwise=pw_mod)
    if "torch" not in sys.modules:
        stub("torch", bfloat16="torch.bfloat16", float32="torch.float32")
    monkeypatch.delitem(sys.modules, "export_b12x_ling3_aot", raising=False)
    monkeypatch.delitem(sys.modules, "live_programs.ling3", raising=False)

    import export_b12x_ling3_aot as exporter
    import live_programs._shared as shared
    import live_programs.ling3 as live

    monkeypatch.setattr(shared, "_bootstrap_pinned_sparkinfer", lambda: None)
    return exporter, live, shared


def _context(geometries, minor=0):
    import live_programs

    return live_programs.LiveExportContext(
        geometries=tuple(geometries),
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


def test_ling3_kv_validation_refuses_i4mr_and_bms_m128(ling3_env):
    exporter, _, _ = ling3_env
    assert exporter.normalize_kv_formats(None, include_bms=True) == exporter.ALL_KV_FORMATS
    assert len(exporter.ALL_KV_FORMATS) == 8
    assert exporter.normalize_kv_formats(["i8", "i4", "i4m"], include_bms=True) == ("i8:bf16", "i4:bf16", "i4m:bf16")

    for bad in ("i4mr", "i4mr:bf16", "i4mr:i8", "I4MR", "i8:i4mr"):
        with pytest.raises(ValueError, match="rotated BMS"):
            exporter.canonical_kv_format(bad)
        with pytest.raises(ValueError, match="rotated BMS"):
            exporter.normalize_kv_formats(["fp8", bad])

    for non_bms in exporter.BASE_KV_FORMATS:
        exporter.validate_decode_capacity(non_bms, 64)
        exporter.validate_decode_capacity(non_bms, 128)
    for bms in exporter.BMS_KV_FORMATS:
        exporter.validate_decode_capacity(bms, 64)
        with pytest.raises(ValueError, match="max_rows <= 64"):
            exporter.validate_decode_capacity(bms, 128)
    with pytest.raises(ValueError, match="64 or 128"):
        exporter.validate_decode_capacity("fp8", 96)


def test_ling3_inventory_covers_tp1_tp2_all_8_kv_modes_and_milestone1_census(ling3_env):
    exporter, live, _ = ling3_env

    # Exact worklists for TP1 (ling3) and TP2 (ling32, sharing head-agnostic MLA writers).
    tp1_exact = exporter.programs(tp=1, include_bms=True, include_bf16_state=True, include_live=False)
    tp2_exact = exporter.programs(
        tp=2, include_bms=True, include_bf16_state=True, include_live=False, include_shared_mla=False
    )
    combined_exact = tp1_exact + tp2_exact
    exact_names = [f"{f}_{s}" for f, s, *_ in combined_exact]
    assert len(exact_names) == len(set(exact_names)), "exact names must be unique across TP1 + TP2"

    # KDA: 10 exact TP1 + 10 exact TP2 (m64/m128/m4096 x fp32/bf16 + commit m64/m128 x fp32/bf16).
    kda_exact = [n for n in exact_names if "_kda_" in n]
    assert len(kda_exact) == 20
    for prefix in ("ling3", "ling32"):
        for state_suffix in ("", "_bf16"):
            for cap in (64, 128, 4096):
                assert f"{prefix}_kda_core_m{cap}{state_suffix}" in exact_names
            for cap in (64, 128):
                assert f"{prefix}_kda_commit_m{cap}{state_suffix}" in exact_names

    # MLA: 43 exact 64H + 28 exact 32H head-specific = 71 exact MLA programs across all 8 KV modes.
    mla_exact = [n for n in exact_names if "_mla_" in n]
    assert len(mla_exact) == 71
    for heads in (64, 32):
        for tag in ("bf16", "fp8", "i8", "i8_i8", "i4", "i4_i8"):
            assert f"ling3_dense_mla_decode_h{heads}_{tag}_m64" in exact_names
            assert f"ling3_dense_mla_decode_h{heads}_{tag}_m128" in exact_names
            assert f"ling3_dense_mla_extend_h{heads}_{tag}_m4096" in exact_names
        for tag in ("i4m", "i4m_i8"):
            assert f"ling3_dense_mla_decode_h{heads}_{tag}_m64" in exact_names
            assert f"ling3_dense_mla_decode_h{heads}_{tag}_m128" not in exact_names, "BMS m128 forbidden"
            assert f"ling3_dense_mla_extend_h{heads}_{tag}_m4096" in exact_names
            assert f"ling3_mla_bms_open_write_{tag}" in exact_names
            assert f"ling3_mla_bms_seal_{tag}" in exact_names
            assert f"ling3_mla_bms_seal_from_{tag}" in exact_names
    assert "ling3_mla_bms_latent" in exact_names

    # Live twins derived by live_programs/ling3.py match direct include_live=True inventory 1:1.
    twins = live.ling3_live_twins(combined_exact)
    twin_names = {f"{f}_{s}" for f, s, *_ in twins}
    assert len(twin_names) == len(twins), "live twins must be deduplicated"
    direct_full = exporter.programs(tp=1, include_bms=True, include_bf16_state=True, include_live=True) + exporter.programs(
        tp=2, include_bms=True, include_bf16_state=True, include_live=True, include_shared_mla=False
    )
    direct_names = {f"{f}_{s}" for f, s, *_ in direct_full}
    assert set(exact_names) | twin_names == direct_names

    # Every one of the 64 Milestone 1 verified census programs is in the exported union.
    assert len(exporter.MILESTONE1_CENSUS_PROGRAMS) == 64
    assert set(exporter.MILESTONE1_CENSUS_PROGRAMS) < direct_names

    # Verify twin factories pass live_rows=True and append _live to explicit symbol names.
    exact_by_name = {f"{f}_{s}": (op, params, fn) for f, s, op, params, fn in combined_exact}
    for family, suffix, op, params, fn in twins:
        full_name = f"{family}_{suffix}"
        base_op, base_params, base_fn = exact_by_name[full_name.removesuffix("_live")]
        assert op == base_op and params["live_rows"] is True
        if op == "mla_bms_latent" or (op == "mla_rank_norm_pack" and base_params["bms"]):
            assert params["max_rows"] == 64
        elif op in ("mla_rank_norm_pack", "bf16_projection"):
            assert params["max_rows"] == 128
        else:
            assert params["max_rows"] == base_params["max_rows"]
        res = fn()
        base_res = base_fn()
        assert res[0] == base_res[0]
        assert res[-1]["live_rows"] is True
        assert base_res[-1]["live_rows"] is False
        if "name" in base_res[-1]:
            assert res[-1]["name"] == f"{base_res[-1]['name']}_live"

    # Never twin commit, prefill, extend, or BMS open_write/seal/seal_from.
    for forbidden in (
        "ling3_kda_core_m4096_live",
        "ling32_kda_core_m4096_live",
        "ling3_kda_commit_m64_live",
        "ling3_kda_commit_m128_live",
        "ling3_mla_q_absorb_fp8_h64_prefill_live",
        "ling3_mla_gate_uv_fp8_h64_prefill_live",
        "ling3_dense_mla_extend_h64_fp8_m4096_live",
        "ling3_mla_bms_open_write_i4m_live",
        "ling3_mla_bms_seal_i4m_live",
        "ling3_mla_bms_seal_from_i4m_live",
    ):
        assert forbidden not in twin_names


def test_ling3_live_namespace_scoping_bms_guard_and_zero_regression(ling3_env):
    exporter, live, _ = ling3_env
    import live_programs

    assert "ling3" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("glmf,ling3") == ("glmf", "ling3")
    assert "ling3" in live_programs.parse_live_rows_namespaces("all")

    # Zero mutation to existing families or SM121 Spark exports.
    other_work = [
        ("glmf", "kda_m64", "kda", {"max_rows": 64}, lambda: None),
        ("native_attention", "n2176_k4096_m64", "attention_projection", {"max_rows": 64}, lambda: None),
    ]
    before = list(other_work)
    live.append_live_work(other_work, _context(("glmf", "kimik3", "hy4f", "ernie55f", "ergo", "lfm3"), minor=0))
    assert other_work == before, "ling3 live namespace must be a strict no-op on other families"
    live.append_live_work(other_work, _context(("ling3",), minor=1))
    assert other_work == before, "ling3 live namespace is SM120 coordinator only"

    # Idempotence and native FP8 decode-only twinning (m64 + m128 twinned, m4096 NOT twinned).
    work = exporter.programs(tp=1, include_bms=True, include_bf16_state=True, include_live=False)
    exporter.append_ling3_native_fp8_projections(
        work, tps=(1,), compile_fp8=lambda n, k, cap, out: ("fp8", n, k, cap, out)
    )
    count_before = len(work)
    live.append_live_work(work, _context(("ling3",), minor=0))
    after_first = len(work)
    assert after_first > count_before
    names = {f"{f}_{s}" for f, s, *_ in work}
    assert "native_attention_n2176_k4096_m64_live" in names
    assert "native_attention_n2176_k4096_m128_live" in names
    assert "native_attention_n2176_k4096_m4096_live" not in names
    live.append_live_work(work, _context(("ling3",), minor=0))
    assert len(work) == after_first, "append_live_work must be idempotent"

    # BMS dense MLA > 64 rows fails closed inside live_programs/ling3.py too.
    bad_bms = [(
        "ling3",
        "dense_mla_decode_h64_i4m_m128",
        "dense_mla_decode",
        {"max_rows": 128, "bms": True},
        partial(lambda **kw: kw, live_rows=False),
    )]
    with pytest.raises(ValueError, match="cannot exceed 64"):
        live.ling3_live_twins(bad_bms)

    # placement-sources.json lists both new files in compiled.all and compiled.v4.
    sources = json.loads((ROOT / "scripts/build/placement-sources.json").read_text())
    for tier in ("all", "v4"):
        assert "python/tools/aot/export_b12x_ling3_aot.py" in sources["compiled"][tier]
        assert "python/tools/aot/live_programs/ling3.py" in sources["compiled"][tier]

    # Opt-in only: WIP and CMake defaults stay untouched.
    wip = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    default_wip = re.search(r"CUTEAFD_WIP_LIVE_ROW_FAMILIES-([a-z0-9_,]+)\}", wip)
    assert default_wip and "ling3" not in default_wip.group(1).split(",")
    cmake_defaults = (ROOT / "native/CMakeLists.txt").read_text().split('set(CUTEAFD_LIVE_ROW_FAMILIES "', 1)[1].split('"', 1)[0].split(";")
    assert "ling3" not in cmake_defaults


def test_compare_sm_exports_registers_ling3_opt_in_without_altering_default_jobs():
    spec = importlib.util.spec_from_file_location("compare_sm_ling3_test", ROOT / "scripts/build/compare-sm-exports.py")
    compare_sm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(compare_sm)

    default_all = {name for name, _, _ in compare_sm.jobs("all")}
    default_suspects = {name for name, _, _ in compare_sm.jobs("suspects")}
    assert not any(name.startswith("ling3") for name in default_all | default_suspects)

    opt_in = {name: (exporter, args) for name, exporter, args in compare_sm.opt_in_jobs("all")}
    assert opt_in["ling3"] == (
        "export_b12x_dsv4_aot.py",
        ["--geometry", "ling3", "--decode-rows", "64", "--prefill-rows", "4096",
         "--max-context", "1048576", "--live-rows", "ling3"],
    )
    assert opt_in["ling32"] == (
        "export_b12x_dsv4_aot.py",
        ["--geometry", "ling32", "--decode-rows", "64", "--prefill-rows", "4096",
         "--max-context", "1048576", "--live-rows", "ling3"],
    )
    assert opt_in["ling3-census"] == (
        "export_b12x_ling3_aot.py",
        ["--tp", "1,2", "--census-profile"],
    )


def test_exported_ling3_manifest_contract():
    """Validate an actual offline CPU-exported Ling manifest when LING3_AOT_MANIFEST is set."""
    manifest_path = os.environ.get("LING3_AOT_MANIFEST")
    if not manifest_path:
        pytest.skip("set LING3_AOT_MANIFEST to an offline CPU-exported Ling manifest")
    manifest = json.loads(Path(manifest_path).read_text())
    assert manifest["capability"] == [12, 0]
    by_name = {entry["name"]: entry for entry in manifest["programs"]}
    assert by_name, "manifest must contain exported Ling programs"
    for name, entry in by_name.items():
        if name.startswith(("ling3_dense_mla_decode_", "ling3_dense_mla_extend_")):
            g = entry["geometry"]
            assert g["family"] == "ling3"
            assert g["mrope_section"] == [8, 12, 12]
            if g["kv_cache"] in ("i4m:bf16", "i4m:i8") and g["mode"] == "decode":
                assert entry["capacity_rows"] <= 64
        if name.startswith(("ling3_kda_core_", "ling32_kda_core_")):
            g = entry["geometry"]
            assert g["family"] == "ling3"
            assert g["output_gate"] == "full_rank"
            assert g["round_qk"] is True
            assert g["kda_qk_round"] == "bf16"
            assert g["norm_eps"] == pytest.approx(1e-6)
