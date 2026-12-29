"""CPU-only AOT exporter, live-program registry, and zero-regression contracts for Ling-3.2-flash (#503)."""

from __future__ import annotations

import ast
import dataclasses
from functools import partial
import importlib.util
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"


def _stub_kda_inventory(*, tp=1, include_bf16_state=True, include_live=True, seq_ctas=1, prefill_rows=4096,
                        prefill_chunked_all_rows=False):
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
            partial(fake_core, g, max_rows=prefill_rows, decode=False, state_dtype=sd, live_rows=False,
                    chunked_all_rows=prefill_chunked_all_rows),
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
        compile_post_silu_split_aot=lambda **kw: ("compile_post_silu_split_aot", kw),
        compile_affine_norm_aot=lambda **kw: ("compile_affine_norm_aot", kw),
    )
    dense_mod = stub(
        "b12x.integration.cuteafd.native_dense",
        compile_swiglu_split_aot=lambda **kw: ("compile_swiglu_split_aot", kw),
    )
    stub("b12x")
    stub("b12x.integration")
    stub(
        "b12x.integration.cuteafd",
        ling3_kda=kda_mod,
        ling3_mla=mla_mod,
        pointwise=pw_mod,
        native_dense=dense_mod,
    )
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
    # #1023: the prefill cores run the chunked recurrence at every unit size; decode cores do not.
    for family, suffix, op, _params, factory in combined_exact:
        if op == "kda_core":
            assert factory.keywords.get("chunked_all_rows", False) is suffix.startswith("kda_core_m4096"), suffix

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
        elif op in ("mla_rank_norm_pack", "bf16_projection", "swiglu_split", "post_silu_split", "rmsnorm"):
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
        work, tps=(1,), compile_fp8=lambda n, k, cap, out, static=False: ("fp8", n, k, cap, out)
    )
    count_before = len(work)
    live.append_live_work(work, _context(("ling3",), minor=0))
    after_first = len(work)
    assert after_first > count_before
    names = {f"{f}_{s}" for f, s, *_ in work}
    assert "native_attention_n2176_k4096_m64_live" in names
    assert "native_attention_n2176_k4096_m128_live" in names
    assert "native_attention_n2176_k4096_m4096_live" not in names
    assert "native_attention_n2176_k4096_m4096_static_live" not in names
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


COORDINATOR_FFN_EXPECTED = {
    1: {
        "ling3_swiglu_split_i10240": ("swiglu_split", "compile_swiglu_split_aot", {"inter": 10240}),
        "ling3_swiglu_split_i1280": ("swiglu_split", "compile_swiglu_split_aot", {"inter": 1280}),
        "ling3_post_silu_split_w1280_c10": (
            "post_silu_split", "compile_post_silu_split_aot", {"width": 1280, "limit": 10.0},
        ),
        "ling3_rmsnorm_h4096": (
            "rmsnorm",
            "compile_affine_norm_aot",
            {"width": 4096, "eps": 1e-6, "round_normalized_before_weight": True},
        ),
        "ling3_bf16_projection_k4096_n512_f32": (
            "bf16_projection", "compile_bf16_projection_aot", {"width": 4096, "outputs": 512, "compensated": False},
        ),
        "ling3_bf16_projection_k4096_n512_f32_comp": (
            "bf16_projection", "compile_bf16_projection_aot", {"width": 4096, "outputs": 512, "compensated": True},
        ),
    },
    2: {
        "ling32_swiglu_split_i5120": ("swiglu_split", "compile_swiglu_split_aot", {"inter": 5120}),
        "ling32_swiglu_split_i640": ("swiglu_split", "compile_swiglu_split_aot", {"inter": 640}),
        "ling32_post_silu_split_w640_c10": (
            "post_silu_split", "compile_post_silu_split_aot", {"width": 640, "limit": 10.0},
        ),
        "ling32_rmsnorm_h4096": (
            "rmsnorm",
            "compile_affine_norm_aot",
            {"width": 4096, "eps": 1e-6, "round_normalized_before_weight": True},
        ),
        "ling32_bf16_projection_k4096_n512_f32": (
            "bf16_projection", "compile_bf16_projection_aot", {"width": 4096, "outputs": 512, "compensated": False},
        ),
        "ling32_bf16_projection_k4096_n512_f32_comp": (
            "bf16_projection", "compile_bf16_projection_aot", {"width": 4096, "outputs": 512, "compensated": True},
        ),
    },
}


def test_ling33_shared_projection_union(ling3_env, monkeypatch):
    from live_programs import ling33

    exporter, live, _ = ling3_env
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
    monkeypatch.setattr(ling33, "programs", lambda **kw: ())
    def fp8(n, k, rows, output, static=False):
        return (n, k, rows, output, static)

    work = []
    ling33.append_projections(work, lambda k, n: (k, n), fp8)
    ctx = _context(("ling33",))
    ling33.append_live_work(work, ctx)
    # The official checkpoint's dense FP8 matrices: q_a and kv_a apart, whole MLA on either card, and the
    # KDA and FFN halves with F32 partials. Prefill is the static route only.
    dense = {(1536, 4096, ""), (576, 4096, ""), (12288, 1536, ""), (4096, 8192, ""), (8192, 4096, ""),
             (10240, 4096, ""), (4096, 10240, ""), (1280, 4096, ""), (4096, 1280, ""),
             (4096, 4096, ""), (4096, 4096, "_f32"), (5120, 4096, ""), (4096, 5120, "_f32"),
             (640, 4096, ""), (4096, 640, "_f32")}
    native = {f"native_attention_n{n}_k{k}_{stage}" for n, k, out in dense for stage in (
        f"m64{out}", f"m64{out}_live", f"m128{out}", f"m128{out}_live", f"m4096{out}_static")}
    entries = [e for e in work if e[0] == "native_attention"]
    assert {f"{f}_{s}" for f, s, *_ in entries} == native and len(entries) == len(native) == 75
    assert {fn()[:2] for f, s, _, _, fn in entries if not s.endswith("_live")} == {(n, k) for n, k, _ in dense}
    work = [e for e in work if e[0] != "native_attention"]
    expected = set()
    for family, dense, shared in (("ling3", 10240, 1280), ("ling32", 5120, 640)):
        expected.add(f"{family}_expert_input_quant")
        for stem in ("bf16_projection_k4096_n512_f32_comp", f"post_silu_split_w{shared}_c10",
                     f"swiglu_split_i{dense}", f"swiglu_split_i{shared}"):
            expected.update((f"{family}_{stem}", f"{family}_{stem}_live"))
    assert {f"{f}_{s}" for f, s, *_ in work if f != "draft_bf16"} == expected
    exact = {fn() for f, s, _, _, fn in work if f == "draft_bf16" and not s.endswith("_live")}
    assert {(4096, 32), (4096, 64), (4096, 576), (4096, 288), (1536, 4096), (1536, 12288)} <= exact
    assert len(exact) == 18 and (4096, 157184) not in exact
    expected.update(f"draft_bf16_k{k}_n{n}{suffix}" for k, n in exact for suffix in ("", "_live"))
    assert {f"{f}_{s}" for f, s, *_ in work} == expected
    assert len(work) == len(expected)
    # Ling-3.2 has already supplied every shared FFN name in a combined export.
    mixed = [item for tp in (1, 2) for item in (
        *exporter.coordinator_ffn_programs(tp=tp), *exporter.expert_wire_programs(tp=tp))]
    mixed += live.ling3_live_twins(mixed)
    exporter.append_ling3_native_fp8_projections(mixed, tps=(1, 2), compile_fp8=fp8)
    ling33.append_projections(mixed, lambda k, n: (k, n), fp8)
    ling33.append_live_work(mixed, ctx)
    names = [f"{f}_{s}" for f, s, *_ in mixed]
    assert expected | native <= set(names) and len(set(names)) == len(names)


@pytest.mark.parametrize("prefill_rows", (2048, 4096))
def test_ling33_fp8_prefill_is_m4096_static_at_every_prefill_rows(ling3_env, monkeypatch, tmp_path, prefill_rows):
    from live_programs import ling33

    pinned = ModuleType("_pinned_sparkinfer")
    pinned.REVISION, pinned.LOCK_DATA = "test", {"revision": "test", "source_tree_sha256": "0" * 64}
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)
    monkeypatch.delitem(sys.modules, "export_b12x_dsv4_aot", raising=False)
    import export_b12x_dsv4_aot as union

    monkeypatch.setattr(ling33, "programs", lambda **kw: ())
    # The worklist names the other families' geometries, but builds nothing of them here.
    kernels = ModuleType("b12x.integration.cuteafd")
    kernels.__getattr__ = lambda name: SimpleNamespace(name=name)
    monkeypatch.setitem(sys.modules, kernels.__name__, kernels)
    args = union.parse_args(["--output-dir", str(tmp_path), "--geometry", "ling33", "--prefill-rows", str(prefill_rows)])
    _, work = union.build_worklist(args, SimpleNamespace(major=12, minor=0, multi_processor_count=188))
    fp8 = {suffix: factory for family, suffix, _, _, factory in work if family == "native_attention"}
    static = {suffix for suffix in fp8 if suffix.endswith("_static")}
    assert static == {f"n{n}_k{k}_m4096{'_f32' if output == 'f32' else ''}_static" for n, k, output in ling33.fp8_shapes()}
    # The rows that compile_native_attention_projection takes.
    assert {fp8[suffix].args[2] for suffix in static} == {4096}
    assert {factory.args[2] for suffix, factory in fp8.items() if suffix not in static} == {64, 128}


def _ling33_step_programs():
    """The names in `required` of the Ling-3.3 loader (`programs.rs`), at every KV format, KDA state, number of cards
    and decode width it takes. The planner asks for them without the live twins (`Twins::Planned`)."""
    source = (ROOT / "rust/crates/cuteafd-loader-ling33/src/families/ling33/programs.rs").read_text()
    shared = (ROOT / "rust/crates/cuteafd-loader-placement/src/plan/fitq_programs.rs").read_text()
    constants = {"LIVE": "", "PREFILL_CAPACITY": re.search(r"PREFILL_CAPACITY: usize = (\d+);", source)[1]}
    assert "pub use cuteafd_loader_placement::plan::fitq_programs::{Purpose, Twins, LIVE};" in source
    assert 'LIVE: &str = "_live"' in shared
    tags = re.findall(r'MlaKvLayout::\w+ => "(\w+)"', source)
    assert len(tags) == 8
    body = re.search(r"pub fn required\(.*?\n}\n", source, re.S)[0]
    either = re.compile(r"\n    if kv_cache\.is_bms\(\) \{(.*?)\n    \} else \{(.*?)\n    \}", re.S)
    loop = re.compile(r"\n    for stem in \[(.*?)\] \{(.*?)\n    \}", re.S)
    literal = re.compile(r'add\((?:format!\()?"([^"]+)"(?:\.into\(\)|, ([^()]+)\)|\))\);')
    config = {"cfg.hidden": 4096, "cfg.experts": 512}
    found = set()
    for tag, state, gpus, rows in itertools.product(tags, ("", "_bf16"), (1, 2), (64, 128)):
        if tag.startswith("i4m") and rows > 64:
            continue  # `check_record`: BMS decodes at most 64 rows.
        values = dict(constants, tag=tag, s_tag=state, decode=rows, heads=64, dense_w=10240 // gpus, shared_w=1280 // gpus,
                      kda_prefix="ling332" if gpus == 2 else "ling33", ling_prefix="ling32" if gpus == 2 else "ling3")
        text = either.sub(lambda m: m[1] if tag.startswith("i4m") else m[2], body)
        text = loop.sub(lambda m: "".join(m[2].replace("{stem}", stem) for stem in re.findall(r'format!\("([^"]+)"\)', m[1])), text)
        names = literal.findall(text)
        assert len(names) == text.count("add(") and len(names) > 20, "a name in `required` that this test cannot read"
        found |= {name.format(*(config[arg] for arg in filter(None, args.split(", "))), **values) for name, args in names}
    return found


# The exporter's shape of each kind of core matrix, whole and on one of two cards; MLA stays whole.
LING33_MATRICES = {
    **{f"attention.{name}_proj": ("kda_qkv", "kda_qkv_tp2") for name in "qkv"},
    "attention.o_proj": ("o", "kda_o_tp2"), "attention.dense": ("o",), "attention.q_a_proj": ("q_a",), "attention.q_b_proj": ("q_b",),
    **{f"mlp.{name}_proj": ("dense_gate_up", "dense_gate_up_tp2") for name in ("gate", "up")},
    "mlp.down_proj": ("dense_down", "dense_down_tp2"),
    **{f"mlp.shared_experts.{name}_proj": ("shared_gate_up", "shared_gate_up_tp2") for name in ("gate", "up")},
    "mlp.shared_experts.down_proj": ("shared_down", "shared_down_tp2"), "lm_head": ("lm_head",),
}
GLM54_MATRICES = {
    "self_attn.q_a_proj": ("q_a",), "self_attn.q_b_proj": ("q_b", "q_b_tp2"), "self_attn.o_proj": ("o", "o_tp2"),
    **{kind: shapes for kind, shapes in LING33_MATRICES.items() if kind.startswith("mlp.") or kind == "lm_head"},
}
# Decoded to BF16 when the weights load, so without a FITQ program.
DECODED_MATRICES = {"attention.kv_a_proj_with_mqa", "self_attn.kv_a_proj_with_mqa", "self_attn.kv_b_proj"}


def _ling33_inventories(monkeypatch):
    """Ling-3.3's two inventories out of the pinned SparkInfer: their lists, without the CuTe kernels they compile."""
    kernels = ROOT / "third_party/sparkinfer/b12x/integration/cuteafd"
    record = {"i8:bf16": "i8", "i4:bf16": "i4", "i4m:bf16": "i4m"}

    @dataclasses.dataclass(frozen=True)
    class Csa:
        kv_cache: str = "fp8"
        kv_cache_tag = property(lambda self: record.get(self.kv_cache, self.kv_cache.replace(":", "_")))
        is_bms = property(lambda self: self.kv_cache.startswith("i4m"))

    @dataclasses.dataclass(frozen=True)
    class Dspark(Csa):
        name: str = "ling33_dspark"
        heads: int = 64

    formats = ("bf16", "fp8", "i8:bf16", "i8:i8", "i4:bf16", "i4:i8", "i4m:bf16", "i4m:i8")
    known = dict(replace=dataclasses.replace, partial=partial, LING33_CSA=Csa(), LING33_CSA_TP2=Csa(), LING3_KDA=1, LING3_KDA_TP2=2,
                 LING33_MLA_ALL_KV_FORMATS=formats, LING33_MLA_BASE_KV_FORMATS=formats[:6], KV_BMS_SEAL_ROWS=64,
                 LING33_DSPARK=Dspark(), LING33_DSPARK_KV_FORMATS=formats[:4], _check_geom=lambda geometry: None)
    for module, inventory in (("ling33_csa", "ling33_core_program_inventory"), ("ling33_dspark", "ling33_dspark_program_inventory")):
        tree = ast.parse((kernels / f"{module}.py").read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == inventory)
        future = ast.parse("from __future__ import annotations").body
        compilers = {node.id: (lambda *args, **kwargs: None) for node in ast.walk(function)
                     if isinstance(node, ast.Name) and node.id.startswith("compile_")}
        stub = ModuleType(f"b12x.integration.cuteafd.{module}")
        vars(stub).update(known, **compilers)
        exec(compile(ast.Module([*future, function], []), str(kernels / f"{module}.py"), "exec"), vars(stub))
        monkeypatch.setitem(sys.modules, stub.__name__, stub)


@pytest.fixture
def dense_union(ling3_env, monkeypatch):
    pinned = ModuleType("_pinned_sparkinfer")
    pinned.REVISION, pinned.LOCK_DATA = "test", {"revision": "test", "source_tree_sha256": "0" * 64}
    pinned.SOURCE = ROOT / "third_party/sparkinfer"
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", pinned)
    monkeypatch.delitem(sys.modules, "export_b12x_dsv4_aot", raising=False)
    import export_b12x_dense_trellis_k6_aot as dense
    import export_b12x_dsv4_aot as union

    # Nothing here calls a compiler.
    kernels = ModuleType("b12x.integration.cuteafd")
    kernels.__getattr__ = lambda name: (lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, kernels.__name__, kernels)
    for name in ("trellis_linear", "trellis_transform", "qwen4moe_split", "v41_mul1_decode"):
        monkeypatch.setitem(sys.modules, f"{kernels.__name__}.{name}", MagicMock())
    monkeypatch.setattr(dense, "v41_programs", lambda families, arch: [])  # V4.1's own programs, no matrix of Ling-3.3
    _ling33_inventories(monkeypatch)

    return dense, union


@pytest.mark.parametrize("explicit", [(), ("fq3",)])
@pytest.mark.parametrize("include_v41", [False, True])
def test_v41_implicit_codes_stay_local(dense_union, ling_release, monkeypatch, tmp_path, explicit, include_v41):
    dense, union = dense_union
    # Exercise the actual union selection and dense live twins without unrelated live kernels.
    monkeypatch.setattr(union.live_programs, "append_live_programs", lambda *_: None)
    args = union.parse_args(["--output-dir", str(tmp_path), "--geometry", "dense_trellis_k6",
                             "--dense-trellis-families", "glmf,ling33,v41_fitq",
                             "--fitq-a8-decode", "--live-rows", "ling33"])
    args.fitq_dense_codes = ",".join(explicit)
    if not include_v41:
        args.fitq_a8_decode_families = "glmf,ling33"
    header, work = union.build_worklist(args, SimpleNamespace(major=12, minor=0, multi_processor_count=188))
    table = header["families"]["dense_trellis_k6"]
    release, _ = ling_release
    needs = dense.fitq_a8_decode_needs(("glmf",))
    needs["glmf"]["codes"] = [list(dense.FITQ_EXTRA_CODES[code][::-1]) for code in explicit]
    listed = [{"family": family, "name": union.program_stem(family, stem, op)} for family, stem, op, *_ in work]
    release.check_default_fitq_dense_a8_decode("glm5_flash", needs, table, listed)
    for code in dense.V41_FITQ_CODES:
        book, _ = dense.FITQ_EXTRA_CODES[code]
        shared = code in explicit
        programs = {stem: params for _, stem, _, params, _ in work if params.get("codebook") == book}
        assert any(stack["codebook"] == book for stack in table["a8_decode_stacks"]) == shared
        assert any(stem.endswith("_a8_decode_live") for stem in programs) == shared
        if shared:
            continue
        rows = [row for row in table["row_policies"] if row["codebook"] == book]
        assert len(rows) == len(dense.V41_FITQ_SHAPES)
        assert all(("a8_decode_program" in row) == include_v41 for row in rows)
        if include_v41:
            assert programs[f"trellis_input_k1280_{book}_a8_decode"]["output_features"] == 32768
        else:
            assert not any(stem.endswith("_a8_decode") for stem in programs)


def test_placement_export_has_every_program_that_the_ling33_loader_looks_up(dense_union, monkeypatch, tmp_path):
    """The programs that the placement export lists, against what a plan of Ling-3.3 asks for on one and two cards:
    both FITQ 2.0 checkpoints in INT8 and in 16 bits, in the codes of their width maps, and the official FP8 checkpoint."""
    dense, union = dense_union
    from live_programs import ling33

    jobs = {name: args for name, _, args in json.loads((ROOT / "scripts/build/placement-jobs.json").read_text())["all"]}
    option = lambda args, flag: args[args.index(flag) + 1]
    args = union.parse_args(["--output-dir", str(tmp_path), *jobs["programs"]])
    # The job's other geometries are other families' programs and need more of SparkInfer than its lists.
    args.geometry = ",".join(name for name in args.geometry.split(",") if name in ("dense_trellis_k6", "ling33"))
    args.p3c_k3_kv = False
    header, work = union.build_worklist(args, SimpleNamespace(major=12, minor=0, multi_processor_count=188))
    listed = {union.program_stem(family, suffix, op) for family, suffix, op, *_ in work}
    assert len(listed) == len(work)
    assert not {name for name in listed if name.endswith("_live")}, "the planner stands in for live twins only if there are none"

    steps = _ling33_step_programs()
    assert {"ling332_kda_commit_c_m64", "ling33_sparse_mla_decode_h64_i4m_i8_m64", "ling32_swiglu_split_i5120"} <= steps
    assert steps - listed == set()
    bf16 = {f"draft_bf16_k{k}_n{n}" for k, n in ling33.bf16_shapes()}
    fp8 = {name for name in ling33.fp8_program_names() if not name.endswith("_live")}
    assert len(bf16) == 18 and len(fp8) == 45 and (bf16 | fp8) - listed == set()

    # The loader finds a dense matrix by its size and code: core, input and output in 16 bits, and INT8 for both phases.
    table = header["families"]["dense_trellis_k6"]
    rows = {(row["input_features"], row["output_features"], row["sharded_side"], row.get("bits", 6), row["codebook"]): row
            for row in table["row_policies"]}
    stacks = {(stack["input_features"], tuple(stack["output_widths"]), stack["codebook"]): stack for stack in table["a8_decode_stacks"]}
    codes = {"fq6": ("fitq_q4k6", 6), "plain8": ("fitq_plain8", 8), **dense.FITQ_EXTRA_CODES}

    def check_matrix(name, k, n, side, code, *, int8):
        book, bits = codes[code]
        row = rows.get((k, n, side, bits, book))
        assert row, f"no programs for {name} ({k} x {n}, side {side}) in {code}"
        keys = ["native_program", "native_input", "output_program"]
        if int8:
            keys += ["a8_program", "a8_decode_input", "a8_decode_program"]
        assert {f"dense_trellis_k6_{row[key]}" for key in keys} <= listed, (name, code)

    def check_stacks(family, code):
        for name, k, widths, _ in dense.A8_DECODE_STACKS.get(family, ()):
            stack = stacks.get((k, widths, codes[code][0]))
            assert stack, f"no {name} of {family} in {code}"
            assert {f"dense_trellis_k6_{stack[key]}" for key in ("input_program", "core_program", "output_program")} <= listed

    maps = json.loads((ROOT / "scripts/tests/fixtures/fitq2-core-codes.json").read_text())
    checkpoints = {name: entry["codes"] for name, entry in maps.items() if name != "note"}
    assert set(checkpoints) == {"ling33-4bpw", "ling33-2bpw", "glm54-3p25bpw", "glm54-2p0bpw"}
    used = set()
    for checkpoint, stored in checkpoints.items():
        family = checkpoint.split("-")[0]
        matrices, table_of = {"ling33": (LING33_MATRICES, dense.LING33_SHAPES), "glm54": (GLM54_MATRICES, dense.GLM54_SHAPES)}[family]
        shapes = {name: shape for name, *shape in table_of}
        assert set(stored) - DECODED_MATRICES - {"experts"} == set(matrices)
        for kind, names in matrices.items():
            for shape, code in itertools.product(names, stored[kind]):
                # The head runs in 16 bits.
                check_matrix(f"{checkpoint} {kind}", *shapes[f"{family}_{shape}"], code, int8=kind != "lm_head")
            used |= set(stored[kind])
    # Another family's matrix of a size that Ling-3.3 has too, and the launches of several matrices: every code of the job.
    extra = option(jobs["programs"], "--fitq-dense-codes").split(",")
    families = option(jobs["programs"], "--dense-trellis-families").split(",")
    assert used - {"fq6", "plain8"} <= set(extra) == set(dense.FITQ_EXTRA_CODES)
    # Glimmer has release programs but is outside the grouped placement export.
    placement_fitq = set(dense.FITQ_EXTRA_FAMILIES) - {"glimmer"}
    assert placement_fitq <= set(families)
    assert placement_fitq == set(option(jobs["programs"], "--fitq-a8-decode-families").split(","))
    for family in sorted(placement_fitq):
        for code in (*dense.fitq_extra_codes(family), "fq6", "plain8"):
            check_stacks(family, code)
        for name, k, n, side, *bits in dense.shapes_for((family,)):
            if not bits and any(map(dense._is_fitq_codebook, dense._codebooks(name))):
                for code in dense.fitq_extra_codes(family):
                    check_matrix(name, k, n, side, code, int8=dense._runs_a8(name))
    spec = importlib.util.spec_from_file_location("ling33_placement_scope", ROOT / "scripts/build/release-scope.py")
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    monkeypatch.setattr(release, "FITQ_DENSE_A8_DECODE_LIVE_ONLY", ())
    programs = [{"family": "dense_trellis_k6", "name": name} for name in listed]
    # The matrices and the stacks, and every family that shares a size with Ling-3.3 keeps all of its own.
    families = option(jobs["programs"], "--fitq-a8-decode-families").split(",")
    needs = {family: need for family, need in release.fitq_dense_int8_decode(ROOT).items() if family in families}
    assert "ling33" in needs
    release.check_fitq_dense_int8_decode(needs, table, programs, list(needs))

    # The experts: a package for each activation class, of the slot class of each checkpoint, INT8 decode included.
    source = (ROOT / "rust/crates/cuteafd-loader-ling33/src/families/ling33/routed.rs").read_text()
    classes = re.findall(r'Self::\w+ => "(ling33_\w+)"', source)
    spec = importlib.util.spec_from_file_location("ling33_placement_fitq", ROOT / "python/tools/lib/_fitq_aot.py")
    registry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(registry)
    assert len(classes) == 2
    for checkpoint, slot_class in (("ling33-4bpw", "X"), ("ling33-2bpw", "M")):
        stored = {dense.FITQ_EXTRA_CODES[code][1] for code in checkpoints[checkpoint]["experts"]}
        assert next(name for name, menu in registry.FITQ_SLOT_CLASSES.items() if stored <= set(menu)) == slot_class
        menu = registry.FITQ_SLOT_CLASSES[slot_class]
        for geometry in classes:
            package = jobs[f"exl3/exl3-{geometry}-k{registry.FITQ_SLOT_TAGS[menu]}-fitq"]
            assert option(package, "--geometry") == geometry and option(package, "--bits") == ",".join(map(str, menu))
            assert "--fitq-a8-decode" in package and "--layouts" not in package  # both layouts, rtx-tp1 and rtx-tp2
    for geometry in ("ling33", "ling33_post10"):
        assert option(jobs[f"fp8/fp8-{geometry}"], "--layouts") == "tp1,tp2"


def test_ling3_coordinator_ffn_inventory_names_params_and_live_twins(ling3_env):
    exporter, live, _ = ling3_env
    torch = sys.modules["torch"]
    for tp, expected in COORDINATOR_FFN_EXPECTED.items():
        exact = exporter.coordinator_ffn_programs(tp=tp, include_live=False)
        by_name = {f"{f}_{s}": (op, params, fn) for f, s, op, params, fn in exact}
        assert list(by_name) == list(expected), "coordinator FFN order and names are fixed"
        for name, (op, symbol, keywords) in expected.items():
            got_op, params, fn = by_name[name]
            assert got_op == op
            assert params["max_rows"] == 4096 and params["tp"] == tp
            assert "live_rows" not in params
            res_symbol, kw = fn()
            assert res_symbol == symbol
            assert kw["live_rows"] is False
            for key, value in keywords.items():
                assert kw[key] == value, (name, key)
            if op == "rmsnorm":
                assert kw["input_dtype"] is torch.bfloat16 and kw["parameter_dtype"] is torch.bfloat16
                assert params["eps"] == 1e-6 and params["hidden"] == 4096
            if op == "bf16_projection":
                assert kw["output_dtype"] is torch.float32
                assert params["output_dtype"] == "float32"
            if op == "post_silu_split":
                assert params["limit"] == 10.0

        # Direct include_live twins: 128-row live_rows factories with otherwise identical keywords.
        direct = exporter.coordinator_ffn_programs(tp=tp, include_live=True)
        direct_names = [f"{f}_{s}" for f, s, *_ in direct]
        assert direct_names == [n for name in expected for n in (name, f"{name}_live")]
        for family, suffix, op, params, fn in direct:
            if not suffix.endswith("_live"):
                continue
            assert params["live_rows"] is True and params["max_rows"] == 128
            _, kw = fn()
            _, base_kw = by_name[f"{family}_{suffix}".removesuffix("_live")][2]()
            assert kw == {**base_kw, "live_rows": True}

        # live_programs/ling3.py derives the same twins from the exact entries.
        twins = live.ling3_live_twins(exact)
        assert [f"{f}_{s}" for f, s, *_ in twins] == [f"{name}_live" for name in expected]
        for _family, _suffix, _op, params, fn in twins:
            assert params["max_rows"] == 128 and params["live_rows"] is True
            assert fn()[1]["live_rows"] is True

    # programs() carries the FFN glue by default; include_ffn=False restores the attention-only list.
    full = {f"{f}_{s}" for f, s, *_ in exporter.programs(tp=1, include_live=False)}
    attention_only = {f"{f}_{s}" for f, s, *_ in exporter.programs(tp=1, include_live=False, include_ffn=False)}
    assert full - attention_only == set(COORDINATOR_FFN_EXPECTED[1]) | {"ling3_expert_input_quant"}
    assert not set(exporter.MILESTONE1_CENSUS_PROGRAMS) & (full - attention_only), "census profile unchanged"
    with pytest.raises(ValueError, match="tp must be 1 or 2"):
        exporter.coordinator_ffn_programs(tp=4)


def test_ling3_expert_wire_quantizer_is_exact_hidden_k32_without_twin(ling3_env):
    exporter, live, _ = ling3_env
    for tp, family in ((1, "ling3"), (2, "ling32")):
        entries = exporter.expert_wire_programs(tp=tp)
        assert [(f, s, op) for f, s, op, *_ in entries] == [(family, "expert_input_quant", "expert_input_quant")]
        params = entries[0][3]
        assert params == {"max_rows": 4096, "hidden": 4096, "row_bytes": 4096 + 128, "tp": tp}
        assert live.ling3_live_twins(entries) == [], "the wire send runs outside graphs at the host row count"
        names = {f"{f}_{s}" for f, s, *_ in exporter.programs(tp=tp, include_live=True)}
        assert f"{family}_expert_input_quant" in names and f"{family}_expert_input_quant_live" not in names
    with pytest.raises(ValueError, match="tp must be 1 or 2"):
        exporter.expert_wire_programs(tp=3)


FFN_FP8_SHAPES = {
    1: ((10240, 4096, ""), (4096, 10240, ""), (1280, 4096, ""), (4096, 1280, "")),
    2: ((5120, 4096, ""), (4096, 5120, "_f32"), (640, 4096, ""), (4096, 640, "_f32")),
}


def test_ling3_native_fp8_ffn_projections_tp1_tp2_dedup_and_live(ling3_env):
    exporter, live, _ = ling3_env

    # Attention shapes keep their positions; FFN shapes are appended after them.
    # KDA projects each member separately: the core reads q, k, v, f and g as [rows, width].
    assert exporter.FP8_ATTENTION_SHAPES_BY_TP[1][:4] == (
        (2176, 4096, "bf16"), (4096, 8192, "bf16"), (12288, 1536, "bf16"), (8192, 4096, "bf16"),
    )
    assert exporter.FP8_ATTENTION_SHAPES_BY_TP[2][:4] == (
        (2176, 4096, "bf16"), (4096, 4096, "bf16"), (4096, 4096, "f32"), (6144, 1536, "bf16"),
    )
    for tp in (1, 2):
        shapes = exporter.FP8_ATTENTION_SHAPES_BY_TP[tp]
        assert len(shapes) == len(set(shapes)), "no duplicate shape rows"
    for tp, shapes in FFN_FP8_SHAPES.items():
        assert exporter.FP8_ATTENTION_SHAPES_BY_TP[tp][-4:] == tuple(
            (n, k, "f32" if out else "bf16") for n, k, out in shapes
        )

    for tps in ((1,), (2,), (1, 2)):
        work = []
        calls = []

        def compile_fp8(n, k, cap, out, static=False):
            calls.append((n, k, cap, out, static))
            return ("fp8", n, k, cap, out)

        added = exporter.append_ling3_native_fp8_projections(work, tps=tps, compile_fp8=compile_fp8)
        assert len(added) == len(set(added)) == len(work)
        for tp in tps:
            for n, k, out in FFN_FP8_SHAPES[tp]:
                for cap in (64, 128):
                    name = f"native_attention_n{n}_k{k}_m{cap}{out}"
                    assert added.count(name) == 1, name
                # #1023: prefill is the static W8A16 route only, never the row-tiled m4096.
                assert added.count(f"native_attention_n{n}_k{k}_m4096{out}_static") == 1
                assert f"native_attention_n{n}_k{k}_m4096{out}" not in added
        # Only the prefill stage compiles static; the NextN gate has no prefill program.
        assert all(static == (cap == 4096) for _, _, cap, _, static in calls)
        assert (64, 4096, 4096, "bf16", True) not in calls
        for tp in {1, 2} - set(tps):
            for n, k, out in FFN_FP8_SHAPES[tp]:
                assert f"native_attention_n{n}_k{k}_m64{out}" not in added
        for family, suffix, op, params, fn in work:
            assert family == "native_attention" and op == "attention_projection"
            assert fn()[0] == "fp8"
            if suffix.split("_m")[1].startswith("128"):
                assert params == {"max_rows": 128, "decode_rows": 128}
        # Re-running against a populated worklist adds nothing (dedup).
        assert exporter.append_ling3_native_fp8_projections(work, tps=tps, compile_fp8=compile_fp8) == []

    # Live twins: FFN m64/m128 twinned, m4096 not.
    work = exporter.programs(tp=1, include_live=False) + exporter.programs(
        tp=2, include_live=False, include_shared_mla=False
    )
    exporter.append_ling3_native_fp8_projections(
        work, tps=(1, 2), compile_fp8=lambda n, k, cap, out, static=False: ("fp8", n, k, cap, out)
    )
    live.append_live_work(work, _context(("ling3", "ling32"), minor=0))
    names = {f"{f}_{s}" for f, s, *_ in work}
    for tp, shapes in FFN_FP8_SHAPES.items():
        for n, k, out in shapes:
            assert f"native_attention_n{n}_k{k}_m64{out}_live" in names
            assert f"native_attention_n{n}_k{k}_m128{out}_live" in names
            assert f"native_attention_n{n}_k{k}_m4096{out}_live" not in names
            assert f"native_attention_n{n}_k{k}_m4096{out}_static_live" not in names
        for name in COORDINATOR_FFN_EXPECTED[tp]:
            assert f"{name}_live" in names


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


def test_pinned_sparkinfer_ling3_mla_rope_mscale_abi_24_rope_vs_non_rope():
    """CPU-only verification against the real pinned ``third_party/sparkinfer`` checkout (#566):
    assert trailing ``Scalar('rope_mscale', 'float32')`` and ``geometry['rope_mscale'] == 'runtime_float32'``
    on all 24 RoPE-computing Ling3 MLA programs (including ``*_live`` twins) and their absence on
    every non-RoPE Ling3 program."""
    sparkinfer_root = ROOT / "third_party" / "sparkinfer"
    if not (sparkinfer_root / "b12x" / "integration" / "cuteafd" / "ling3_mla.py").is_file():
        pytest.skip("third_party/sparkinfer checkout unavailable")
    script = r"""
import importlib.abc, importlib.machinery, importlib.util, math, sys, types
from pathlib import Path
from types import SimpleNamespace

# CPU-only gate-venv has no GPU wheels (`cutlass`, `cuda`, `triton`, `torch`); stub only those
# external packages so the real pinned `third_party/sparkinfer` Python modules execute unmodified.
class _AnyMeta(type):
    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name in ("jit", "kernel", "constexpr", "disable", "no_grad", "inference_mode"):
            return lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)
        if name == "struct":
            return _Struct
        return _Any
    def __call__(cls, *a, **kw):
        if len(a) == 1 and callable(a[0]) and not kw:
            return a[0]
        return super().__call__()
    def __getitem__(cls, item): return _Any
    def __or__(cls, other): return _Any
    def __ror__(cls, other): return _Any

class _Any(metaclass=_AnyMeta):
    def __init__(self, *a, **kw): pass
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _Any
    def __call__(self, *a, **kw): return _Any
    def __getitem__(self, item): return _Any

class _StructMeta(_AnyMeta):
    def __call__(cls, target=None, *a, **kw):
        if isinstance(target, type) and not a and not kw:
            target.size_in_bytes = classmethod(lambda _c: 0)
            return target
        return super().__call__(*( (target,) + a if target is not None else a ), **kw)

class _Struct(_Any, metaclass=_StructMeta):
    pass

class _FakeMod(types.ModuleType):
    def __init__(self, name):
        super().__init__(name)
        self.__path__ = []
    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        if name in ("jit", "kernel", "constexpr", "disable", "no_grad", "inference_mode"):
            return lambda fn=None, *a, **kw: fn if fn is not None else (lambda f: f)
        if name == "struct":
            return _Struct
        if name == "HostTarget":
            return type("HostTarget", (), {
                "_parse_target": staticmethod(lambda t: ("x86_64-unknown-linux-gnu", "x86-64", "")),
                "from_target": classmethod(lambda cls, t: cls()),
            })
        return _Any

class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in ("cutlass", "cuda", "triton", "torch"):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None
    def create_module(self, spec): return _FakeMod(spec.name)
    def exec_module(self, module): pass

if importlib.util.find_spec("cutlass") is None or importlib.util.find_spec("torch") is None:
    sys.meta_path.insert(0, _StubFinder())
    import cutlass, cutlass.utils as cutlass_utils, torch
    cutlass.Float32 = float
    cutlass.Int32 = int
    cutlass.Int64 = int
    cutlass.BFloat16 = object()
    cutlass.Uint32 = int
    cutlass.Uint8 = int
    cutlass_utils.get_smem_capacity_in_bytes = staticmethod(lambda _arch="sm_120": 99 * 1024)
    class _FakeDtype(str):
        def __new__(cls, name, itemsize):
            obj = super().__new__(cls, name)
            obj.itemsize = itemsize
            return obj
    torch.bfloat16 = _FakeDtype("torch.bfloat16", 2)
    torch.float32 = _FakeDtype("torch.float32", 4)
    torch.float16 = _FakeDtype("torch.float16", 2)
    torch.uint8 = _FakeDtype("torch.uint8", 1)
    torch.int8 = _FakeDtype("torch.int8", 1)
    torch.int32 = _FakeDtype("torch.int32", 4)
    torch.int64 = _FakeDtype("torch.int64", 8)
    class _FakeDevice:
        def __init__(self, kind="cuda", index=0):
            if isinstance(kind, _FakeDevice):
                self.type, self.index = kind.type, kind.index
            else:
                self.type, self.index = str(kind), index
    torch.device = _FakeDevice
    torch.cuda.is_initialized = staticmethod(lambda: False)
    torch.cuda.current_device = staticmethod(lambda: 0)
    torch.finfo = staticmethod(lambda dtype: SimpleNamespace(max=448.0, min=-448.0, eps=0.0625))
    rp = types.ModuleType("b12x._lib.runtime_patches")
    rp.apply_cutlass_runtime_patches = lambda: None
    sys.modules["b12x._lib.runtime_patches"] = rp

root = Path(sys.argv[1])
sys.path.insert(0, str(root / "python" / "tools" / "aot"))
sys.path.insert(0, str(root / "python" / "tools" / "lib"))
sys.path.insert(0, str(root / "third_party" / "sparkinfer"))

import export_b12x_dsv4_aot as dsv4_exporter
import export_b12x_ling3_aot as ling3_exporter
import live_programs.ling3 as ling3_live
from b12x._lib.quant import mxfp8_rows
from b12x.integration.cuteafd import _common, glmf, kimi_split, ling3_mla, mla_bms, native_dense, pointwise

def _record_program(launch, *, name, operands, scalars, key, geometry=None, scratch=None,
                    doc="", version=1, validate_scalars=None):
    return _common.AotProgram(
        name=name,
        compiled=launch,
        operands=tuple(operands),
        scalars=tuple(scalars),
        geometry=dict(geometry or {}),
        scratch=dict(scratch or {}),
        doc=doc,
        validate_scalars=validate_scalars,
    )

for mod in (ling3_mla, mla_bms, kimi_split, glmf, native_dense, pointwise):
    mod.compile_program = _record_program
mxfp8_rows.compile_mxfp8_rows_quant_aot = lambda *a, **kw: None

# Build full TP1 + TP2 Ling3 worklists (exact + direct live) and live-twinned worklist.
exact_work = (
    ling3_exporter.programs(tp=1, include_bms=True, include_bf16_state=True, include_live=False)
    + ling3_exporter.programs(tp=2, include_bms=True, include_bf16_state=True, include_live=False, include_shared_mla=False)
)
twin_work = ling3_live.ling3_live_twins(exact_work)
direct_full = (
    ling3_exporter.programs(tp=1, include_bms=True, include_bf16_state=True, include_live=True)
    + ling3_exporter.programs(tp=2, include_bms=True, include_bf16_state=True, include_live=True, include_shared_mla=False)
)

expected_rope_24 = {
    # 16 rank_norm_pack_* (8 KV formats x {exact, _live})
    *(f"ling3_mla_rank_norm_pack_{tag}{suf}"
      for tag in ("bf16", "fp8", "i8", "i8_i8", "i4", "i4_i8", "i4m", "i4m_i8")
      for suf in ("", "_live")),
    # 2 bms_latent ({exact, _live})
    "ling3_mla_bms_latent",
    "ling3_mla_bms_latent_live",
    # 6 q_absorb_fp8 (h{64,32} x {decode, decode_live, prefill})
    *(f"ling3_mla_q_absorb_fp8_h{h}_{mode}"
      for h in (64, 32)
      for mode in ("decode", "decode_live", "prefill")),
}
assert len(expected_rope_24) == 24

yarn_1m_mscale = 0.1 * math.log(4.0) + 1.0

def _check_worklist(entries, *, label):
    rope_seen = set()
    non_rope_mla_seen = set()
    non_mla_seen = set()
    for family, suffix, op, params, factory in entries:
        full_name = f"{family}_{suffix}"
        prog = factory()
        scalars = list(prog.abi["scalars"])
        kinds, public = dsv4_exporter.native_scalar_abi(full_name, dict(prog.geometry), scalars)
        assert public == scalars, f"{label}:{full_name}: unexpected runtime_sm_count strip"
        scalar_names = [n for n, _ in scalars]

        if full_name in expected_rope_24:
            rope_seen.add(full_name)
            assert prog.geometry.get("rope_mscale") == "runtime_float32", f"{label}:{full_name}"
            if op == "mla_rank_norm_pack" and params.get("bms"):
                assert scalars == [
                    ("rows", "int32"),
                    ("staging_slot_stride", "int64"),
                    ("launch_rows_stride", "int64"),
                    ("rope_mscale", "float32"),
                ], f"{label}:{full_name}: {scalars}"
                assert kinds == "illf", f"{label}:{full_name}: {kinds}"
                assert prog.validate_scalars is not None
                prog.validate_scalars((8, 0, 0, 1.0))
                prog.validate_scalars((8, 64 * 512, 512, yarn_1m_mscale))
                for bad in (0.0, -1.0, float("nan"), float("inf")):
                    try:
                        prog.validate_scalars((8, 0, 0, bad))
                    except ValueError:
                        pass
                    else:
                        raise AssertionError(f"{label}:{full_name} accepted bad rope_mscale={bad!r}")
            else:
                assert scalars == [("rows", "int32"), ("rope_mscale", "float32")], f"{label}:{full_name}: {scalars}"
                assert kinds == "if", f"{label}:{full_name}: {kinds}"
                assert prog.validate_scalars is not None
                prog.validate_scalars((8, 1.0))
                prog.validate_scalars((8, yarn_1m_mscale))
                for bad in (0.0, -1.0, float("nan"), float("inf")):
                    try:
                        prog.validate_scalars((8, bad))
                    except ValueError:
                        pass
                    else:
                        raise AssertionError(f"{label}:{full_name} accepted bad rope_mscale={bad!r}")
        else:
            assert "rope_mscale" not in scalar_names, f"{label}:{full_name}: unexpected rope_mscale scalar {scalars}"
            assert "rope_mscale" not in prog.geometry, f"{label}:{full_name}: unexpected rope_mscale geometry"
            if "_mla_" in full_name:
                non_rope_mla_seen.add(full_name)
                if op in ("dense_mla_decode", "dense_mla_extend"):
                    assert scalars == [
                        ("rows", "int32"),
                        ("batch", "int32"),
                        ("page_table_width", "int64"),
                        ("active_splits", "int32"),
                    ], f"{label}:{full_name}: {scalars}"
                    assert kinds == "iili"
                    assert prog.geometry["mla_softmax_scale"] == "qk_head_dim"
                elif op in ("mla_uv_fp8", "mla_gate_uv_fp8"):
                    assert scalars == [("rows", "int32")], f"{label}:{full_name}: {scalars}"
                    assert kinds == "i"
                elif op == "mla_bms_open_write":
                    assert scalars == [("staging_slot_stride", "int64"), ("num_pages", "int64"), ("rows", "int32")]
                    assert kinds == "lli"
                elif op == "mla_bms_seal":
                    assert scalars == [("staging_slot_stride", "int64"), ("num_pages", "int64"), ("count", "int32")]
                    assert kinds == "lli"
                elif op == "mla_bms_seal_from":
                    assert scalars == [("num_pages", "int64"), ("count", "int32")]
                    assert kinds == "li"
                else:
                    raise AssertionError(f"unclassified non-RoPE MLA op {op} for {full_name}")
            else:
                non_mla_seen.add(full_name)
    return rope_seen, non_rope_mla_seen, non_mla_seen

rope_direct, non_rope_mla_direct, non_mla_direct = _check_worklist(direct_full, label="direct")
assert rope_direct == expected_rope_24, f"mismatch: {rope_direct ^ expected_rope_24}"
assert len(non_rope_mla_direct) == 90, f"expected 90 non-RoPE MLA programs, got {len(non_rope_mla_direct)}"
assert len(non_mla_direct) >= 32, f"expected >= 32 non-MLA Ling3 programs, got {len(non_mla_direct)}"

rope_twinned, non_rope_mla_twinned, non_mla_twinned = _check_worklist(exact_work + twin_work, label="twinned")
assert rope_twinned == expected_rope_24
assert non_rope_mla_twinned == non_rope_mla_direct
assert non_mla_twinned == non_mla_direct

# Verify live_programs/ling3.py preserves rope_mscale on all 11 RoPE live twins.
rope_live_twins = {f"{f}_{s}" for f, s, *_ in twin_work if f"{f}_{s}" in expected_rope_24}
assert len(rope_live_twins) == 11
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", script, str(ROOT)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"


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
        scalars = [(s["name"], s["type"]) for s in entry["scalars"]]
        is_rope = (
            name.startswith("ling3_mla_rank_norm_pack_")
            or name in ("ling3_mla_bms_latent", "ling3_mla_bms_latent_live")
            or name.startswith("ling3_mla_q_absorb_fp8_")
        )
        if is_rope:
            assert scalars[-1] == ("rope_mscale", "float32"), f"{name}: {scalars}"
            assert entry["geometry"].get("rope_mscale") == "runtime_float32", name
        else:
            assert all(s_name != "rope_mscale" for s_name, _ in scalars), f"{name}: {scalars}"
            assert "rope_mscale" not in entry["geometry"], name
        if name.startswith(("ling3_dense_mla_decode_", "ling3_dense_mla_extend_")):
            g = entry["geometry"]
            assert g["family"] == "ling3"
            assert g["mrope_section"] == [8, 12, 12]
            assert g["mla_softmax_scale"] == "qk_head_dim"
            if g["kv_cache"] in ("i4m:bf16", "i4m:i8") and g["mode"] == "decode":
                assert entry["capacity_rows"] <= 64
        if name.startswith(("ling3_kda_core_", "ling32_kda_core_")):
            g = entry["geometry"]
            assert g["family"] == "ling3"
            assert g["output_gate"] == "full_rank"
            assert g["round_qk"] is True
            assert g["kda_qk_round"] == "bf16"
            assert g["norm_eps"] == pytest.approx(1e-6)


@pytest.fixture()
def ling_release(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    spec = importlib.util.spec_from_file_location("ling_release", ROOT / "scripts/build/release-scope.py")
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)
    matrix = ROOT / "scripts/bench/release-smoke-ling3.json"
    return release, matrix


def test_ling_release_scope_and_placement(ling_release, tmp_path):
    release, matrix = ling_release
    key = "CUTEAFD_RELEASE_LING3_AOT"
    assert release.derive(ROOT, matrix, "explicit", {})[0][key] == "OFF"
    assert release.derive(ROOT, matrix, "explicit", {key: "ON"})[0][key] == "ON"
    assert release.derive(ROOT, matrix, "ling3", {key: "OFF"})[0][key] == "ON"
    jobs = json.loads((ROOT / "scripts/build/placement-jobs.json").read_text())
    _, _, args = jobs["all"][0]
    geometries = args[args.index("--geometry") + 1].split(",")
    assert geometries.count("ling3") == geometries.count("ling32") == 1
    assert "ling3" not in json.dumps(jobs["v4"])
    single, dual = release.requirements(ROOT, matrix, "ling3")
    assert [single] == release.requirements(ROOT, matrix, "ling3-export")
    assert [dual] == release.requirements(ROOT, matrix, "ling3-fp8-2x-export")
    assert (single["dual"], single["spark_tp"]) == (False, 4)
    assert (dual["dual"], dual["spark_tp"]) == (True, 6)
    assert dual["programs"] == ["ling3", "ling32", "native_attention"]
    assert single["ling_spark_contract"] == dual["ling_spark_contract"]
    payload = json.loads(matrix.read_text())
    payload.pop("export_only_entries")
    candidate = tmp_path / "matrix.json"
    for world in (0, 2, 3, 4, 6, 5):
        payload["entries"][0]["set"]["SPARK_COUNT"] = str(world)
        candidate.write_text(json.dumps(payload))
        if world == 5:
            with pytest.raises(ValueError, match="Spark TP"):
                release.requirements(ROOT, candidate, "ling3")
            continue
        entry, = release.requirements(ROOT, candidate, "ling3")
        assert entry["spark_tp"] == (world or 1)
        assert entry["programs"] == ["ling3", "native_attention"]
        assert entry["ling_spark_contract"] == release.ling_spark_contract(ROOT)


@pytest.fixture
def ling_bank_symbols():
    return {
        "libcuteafd_exl3.so": {"cuteafd_exl3_" + op for op in (
            "class_info_v1", "info", "create", "core", "sum", "destroy")},
        "libv41_exl3_routes.so": {"cuteafd_exl3_routes_" + op for op in ("create", "launch", "destroy")},
        "libcuteafd_fp8moe.so": {"cuteafd_fp8moe_" + op for op in (
            "info", "scratch_bytes", "decode_recipe", "segment_info", "segment_scratch_bytes",
            "create", "launch", "launch_segments", "launch_core", "launch_segments_core", "reply_layout", "destroy")},
    }


def test_ling_release_installed_coordinator(ling_release, ling3_env, ling_bank_symbols, tmp_path, monkeypatch):
    release, matrix = ling_release
    exporter, _, _ = ling3_env
    work_tp1 = exporter.programs(tp=1)
    exporter.append_ling3_native_fp8_projections(work_tp1, tps=(1,), compile_fp8=lambda: None)
    assert {f"{family}_{suffix}" for family, suffix, *_ in work_tp1} == release.ling_coordinator_names()

    work = exporter.programs(tp=1) + exporter.programs(tp=2, include_shared_mla=False)
    exporter.append_ling3_native_fp8_projections(work, tps=(1, 2), compile_fp8=lambda: None)
    symbols, programs = set(), []
    for family, suffix, op, _, factory in work:
        name = f"{family}_{suffix}"
        prefix = f"_mlir_cuteafd_{name}_"
        entry = prefix + "_mlir_ciface_cutlass"
        symbols.update((entry, prefix + "cuda_init", prefix + "cuda_load_to_device"))
        program = dict(family=family, name=name, entry=entry)
        if op == "kda_core" and not factory.keywords["decode"]:
            program["geometry"] = dict(chunked_all_rows=factory.keywords["chunked_all_rows"],
                                       exact_row_cap=factory.keywords["max_rows"])
        programs.append(program)
    assert {p["name"] for p in programs} == release.ling_coordinator_names(dual=True)
    from test_ling3_routed_decode_worklist import REV, _script, ling, sealed_banks

    manifest = tmp_path / "share/PROGRAMS.json"
    manifest.parent.mkdir()
    coordinator = dict(schema=1, capability=[12, 0], sparkinfer_revision=REV, programs=programs)
    manifest.write_text(json.dumps(coordinator))
    spark = _script("scripts/build/package-ling3-spark.py", "_ling_rtx_release")
    rtx = spark.rtx_banks()
    ling.publish_kit("rtx", sealed_banks(manifest.parent, rtx), rtx)
    kernels = str(tmp_path / "lib/libcuteafd_kernels.so")
    api = {f"cuteafd_kernels_program_{op}" for op in ("count", "info", "load", "launch")}

    def nm(command, **kwargs):
        if command == ["nm", "-D", "--defined-only", str(tmp_path / "lib/libcuteafd_native.so")]:
            return SimpleNamespace(stdout="")
        if command == ["nm", "-D", "--defined-only", kernels]:
            return SimpleNamespace(stdout="".join(f"0 T {name}\n" for name in api))
        if command[:3] == ["nm", "-D", "--defined-only"]:
            exports = ling_bank_symbols[Path(command[3]).name]
            return SimpleNamespace(stdout="".join(f"0 T {name}\n" for name in exports))
        assert command == ["nm", "--defined-only", kernels]
        return SimpleNamespace(stdout="".join(f"0 t {name}\n" for name in symbols))

    monkeypatch.setattr(release, "subprocess", SimpleNamespace(run=nm))
    wanted = release.requirements(ROOT, matrix, "ling3")
    release.check_inventory(tmp_path, "coordinator", wanted)
    for library, symbol in (("libcuteafd_exl3.so", "cuteafd_exl3_class_info_v1"),
                            ("libv41_exl3_routes.so", "cuteafd_exl3_routes_launch"),
                            ("libcuteafd_fp8moe.so", "cuteafd_fp8moe_segment_info")):
        ling_bank_symbols[library].remove(symbol)
        with pytest.raises(ValueError, match="missing Ling RTX symbols.*" + symbol):
            release.check_inventory(tmp_path, "coordinator", wanted)
        ling_bank_symbols[library].add(symbol)
    wanted_2x = release.requirements(ROOT, matrix, "ling3-fp8-2x-export")
    release.check_inventory(tmp_path, "coordinator", wanted_2x)
    for name in ("ling3_kda_core_m4096", "ling32_kda_core_m4096_bf16"):
        core = next(p for p in programs if p["name"] == name)
        geometry = core["geometry"]
        for bad in ({}, dict(geometry, chunked_all_rows=False), dict(geometry, chunked_all_rows=1),
                    dict(geometry, exact_row_cap=64)):
            core["geometry"] = bad
            with pytest.raises(ValueError, match=name + " requires chunked_all_rows"):
                release.check_ling_coordinator(coordinator, symbols, dual=True)
        core["geometry"] = geometry
    manifest.write_text(json.dumps(dict(coordinator, sparkinfer_revision="1" * 40)))
    with pytest.raises(ValueError, match="pinned SparkInfer revision"):
        release.check_inventory(tmp_path, "coordinator", wanted)
    manifest.write_text(json.dumps(coordinator))
    api.remove("cuteafd_kernels_program_launch")
    with pytest.raises(ValueError, match="kernels program API"):
        release.check_inventory(tmp_path, "coordinator", wanted)
    api.add("cuteafd_kernels_program_launch")
    unstripped = symbols
    symbols = set()
    with pytest.raises(ValueError, match=r"libcuteafd_kernels\.so is stripped.*\.symtab"):
        release.check_inventory(tmp_path, "coordinator", wanted)
    symbols = unstripped
    symbols.remove(programs[0]["entry"])
    with pytest.raises(ValueError, match="installed Ling symbols"):
        release.check_inventory(tmp_path, "coordinator", wanted)
    symbols.add(programs[0]["entry"])
    tp1_names = release.ling_coordinator_names()
    tp1 = [program for program in programs if program["name"] in tp1_names]
    manifest.write_text(json.dumps(dict(coordinator, programs=tp1)))
    release.check_inventory(tmp_path, "coordinator", release.requirements(ROOT, matrix, "ling3-export"))
    with pytest.raises(ValueError, match="missing program families .*ling32"):
        release.check_inventory(tmp_path, "coordinator", wanted)
    manifest.write_text(json.dumps(dict(coordinator, programs=programs[:-1])))
    with pytest.raises(ValueError, match="missing Ling programs"):
        release.check_inventory(tmp_path, "coordinator", wanted_2x)
    manifest.write_text(json.dumps(coordinator))
    (manifest.parent / "ling3/rtx/kit.json").write_text("{}")
    with pytest.raises(ValueError, match="RTX kit"):
        release.check_inventory(tmp_path, "coordinator", wanted)


def test_ling_release_installed_spark(ling_release, ling_bank_symbols, tmp_path, monkeypatch):
    from test_ling3_routed_decode_worklist import REV, TREE, _script, sealed_banks

    release, matrix = ling_release
    wanted = release.requirements(ROOT, matrix, "ling3")
    spark = _script("scripts/build/package-ling3-spark.py", "_ling_spark_release")
    worlds = [2, 3, 4, 6]
    manifest = tmp_path / "share/PROGRAMS.json"
    banks = spark.spark_banks(worlds)
    root = sealed_banks(manifest.parent, banks)
    kit = spark.bank_index(root, banks, REV, TREE)
    entries = kit["banks"]
    assert len(entries) == 42
    union = dict(schema=1, programs=[], capability=[12, 1], sparkinfer_revision=REV, ling3_spark=kit)
    manifest.write_text(json.dumps(union))
    assert spark.verify(manifest, worlds) == kit
    exl3_symbols = ling_bank_symbols["libcuteafd_exl3.so"]
    fp8_symbols = ling_bank_symbols["libcuteafd_fp8moe.so"]
    monkeypatch.setattr(release, "library_symbols", lambda path: ling_bank_symbols[path.name])
    release.check_inventory(tmp_path, "expert", wanted, set())
    for world in (2, 3, 4, 6):
        kit["banks"] = [entry for entry in entries if entry["key"]["world"] != world]
        manifest.write_text(json.dumps(union))
        with pytest.raises(ValueError, match="bank inventory"):
            release.check_inventory(tmp_path, "expert", wanted, set())
    kit["banks"] = entries
    first, second = kit["banks"][:2]
    first["files"], second["files"] = second["files"], first["files"]
    manifest.write_text(json.dumps(union))
    with pytest.raises(ValueError, match="missing or corrupt"):
        release.check_inventory(tmp_path, "expert", wanted, set())
    first["files"], second["files"] = second["files"], first["files"]
    manifest.write_text(json.dumps(union))
    exl3_symbols.remove("cuteafd_exl3_class_info_v1")
    with pytest.raises(ValueError, match="missing Ling Spark symbols"):
        release.check_inventory(tmp_path, "expert", wanted, set())
    exl3_symbols.add("cuteafd_exl3_class_info_v1")
    for symbol in ("cuteafd_fp8moe_launch", "cuteafd_fp8moe_launch_segments_core"):
        fp8_symbols.remove(symbol)
        with pytest.raises(ValueError, match="missing Ling Spark symbols.*" + symbol):
            release.check_inventory(tmp_path, "expert", wanted, set())
        fp8_symbols.add(symbol)
    (root / entries[0]["directory"] / "libcuteafd_exl3.so").unlink()
    with pytest.raises(ValueError, match="missing or corrupt"):
        release.check_inventory(tmp_path, "expert", wanted, set())
