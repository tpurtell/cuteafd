"""ERNIE 5.5 Flash zero-waste ``*_live`` twins (python/tools/aot/live_programs/ernie55f.py, #314),
listed from the real ERNIE coordinator worklist without SparkInfer or a GPU."""
from __future__ import annotations

import ast
from functools import partial
import inspect
import json
import re
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
from capability_stub import capability_stub  # scripts/lib, on the path by conftest

ROOT = Path(__file__).resolve().parents[2]
AOT = ROOT / "python" / "tools" / "aot"
MLA_KV_CACHES = ("fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8")


class _Compilers(ModuleType):
    """A SparkInfer module whose ``compile_*`` functions return (symbol, kwargs)."""

    def __getattr__(self, name):
        if name.startswith("compile_"):
            return lambda *args, _name=name, **kwargs: (_name, args, kwargs)
        raise AttributeError(name)


@pytest.fixture()
def ernie(monkeypatch):
    monkeypatch.syspath_prepend(str(AOT))
    monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", SimpleNamespace(REVISION="test"))
    monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", capability_stub())
    package = ModuleType("b12x.integration.cuteafd")
    for name in ("dsv4_mhc", "ernie55_compressor", "ernie55_hca", "ernie55_mhc", "ernie55_output",
                 "ernie55_router", "ernie55_context", "trellis_linear", "trellis_transform"):
        module = _Compilers(f"b12x.integration.cuteafd.{name}")
        setattr(package, name, module)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    mla = _Compilers("b12x.integration.cuteafd.ernie55_mla_dsa")
    mla.MLA_KV_CACHES = MLA_KV_CACHES
    mla.mla_kv_cache_tag = lambda kind: kind.replace(":", "_")
    package.ernie55_mla_dsa = mla
    monkeypatch.setitem(sys.modules, mla.__name__, mla)
    common = ModuleType("b12x.integration.cuteafd._common")
    common.FLASH = "flash-geometry"
    monkeypatch.setitem(sys.modules, common.__name__, common)
    for name in ("b12x", "b12x.integration"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    monkeypatch.setitem(sys.modules, package.__name__, package)
    for name in ("export_b12x_ernie55_aot", "export_b12x_dense_trellis_k6_aot", "live_programs.ernie55f"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    import export_b12x_dense_trellis_k6_aot as dense
    import export_b12x_ernie55_aot as exporter
    import live_programs.ernie55f as live
    return exporter, dense, live


def _worklist(exporter, dense, families=("ernie55f",)):
    """The coordinator worklist ``export_b12x_dsv4_aot.build_worklist`` builds for ERNIE (SM120)."""
    work = [("dense_trellis_k6", *item) for item in dense.programs(families=families, input_dtype="bf16")]
    work += [("ernie55f", *item) for item in exporter.programs(4096, 1 << 20)]
    work += exporter.mla_programs(4096, 1 << 20)
    work += [("ernie55f", *item) for item in exporter.wide_decode_programs(exporter.WIDE_DECODE_ROWS, 1 << 20)]
    work += exporter.mla_wide_decode_programs(exporter.WIDE_DECODE_ROWS, 1 << 20)
    for _name, k, n, side in dense.ERNIE55F_TARGET_SHAPES:
        logical = 576 if n == 640 else n
        suffix = "_f32" if side == 2 else ""
        work.append(("draft_bf16", f"k{k}_n{logical}{suffix}", "bf16_projection", {"max_rows": 4096},
                     lambda: None))
        for capacity in (64, 4096):
            work.append(("native_attention", f"n{n}_k{k}_m{capacity}{suffix}", "attention_projection",
                         {"max_rows": capacity}, lambda: None))
    deduped, seen = [], set()
    for entry in work:
        if entry[:2] not in seen:
            seen.add(entry[:2])
            deduped.append(entry)
    return deduped


def _context(geometries, minor=0, dense_families=("ernie55f",)):
    import live_programs
    return live_programs.LiveExportContext(
        geometries=tuple(geometries), decode_rows=64, prefill_rows=4096, max_context=1 << 20,
        context_split="off", kv_caches={}, dense_families=tuple(dense_families), glmf_wide_decode_rows=128,
        geometry_context=lambda _name, context: context, page_rows=64, args=None,
        props=SimpleNamespace(major=12, minor=minor))


def _native_twins(work):
    return {(f, s): (op, params, factory) for f, s, op, params, factory in work
            if f in ("ernie55f", "ernie55") and s.endswith("_live")}


def test_ernie_native_twins_cover_every_program_a_bucketed_step_launches(ernie):
    exporter, dense, live = ernie
    work = _worklist(exporter, dense)
    exact = {(f, s): (op, params, factory) for f, s, op, params, factory in work if f in ("ernie55f", "ernie55")}
    # 23 target + 2 #437 wide HCA; 38 MLA/DSA and HCA query + 17 #437 wide MLA/DSA and ContextSplit.
    assert sum(f == "ernie55f" for f, _ in exact) == 25 and sum(f == "ernie55" for f, _ in exact) == 55
    live.append_live_work(work, _context(("ernie55f", "dense_trellis_k6")))
    twins = _native_twins(work)
    expected = {(f, f"{s}_live") for f, s in exact
                if (f, s) not in {("ernie55f", "phase_target"), ("ernie55", "mla_phase")}
                and not s.startswith("context_") and not s.endswith("_m128")}
    assert set(twins) == expected and len(twins) == 47, "22 target + 25 MLA/DSA and HCA query twins"
    for key in (("ernie55f", "router_live"), ("ernie55f", "hca64_live"), ("ernie55f", "mhc_post_live"),
                ("ernie55", "hca_query_h32_live"), ("ernie55", "mla_attention_i4_i8_live"),
                ("ernie55", "index_select_live")):
        assert key in twins, key
    for (family, suffix), (op, params, factory) in twins.items():
        base_op, base_params, base_factory = exact[(family, suffix.removesuffix("_live"))]
        assert op == base_op and params == {**base_params, "live_rows": True}, suffix
        # The exact SparkInfer compile with live_rows=True and nothing else changed.
        symbol, args, kwargs = factory()
        base_symbol, base_args, base_kwargs = base_factory()
        assert (symbol, args) == (base_symbol, base_args), suffix
        assert kwargs == {**base_kwargs, "live_rows": True} and "live_rows" not in base_kwargs, suffix


def test_ernie_projection_twins_follow_the_exact_routes_and_union_aliases(ernie):
    exporter, dense, live = ernie
    shapes = live.target_shapes()
    for families in (("ernie55f",), ("glmf", "ernie55f"), ("step5", "ernie55f", "glmf")):
        work = _worklist(exporter, dense, families)
        before = list(work)
        live.append_live_work(work, _context(("ernie55f", "dense_trellis_k6"), dense_families=families))
        added = work[len(before):]
        assert work[:len(before)] == before
        assert len({entry[:2] for entry in work}) == len(work), "every twin exported once"
        fused = {suffix: params for family, suffix, op, params, _ in added if op == "trellis_linear_fused"}
        expected = {f"{suffix}_live": {**params, "live_rows": True}
                    for _, suffix, op, params, _ in before
                    if op == "trellis_linear_fused" and live._shape(params) in shapes
                    and params["codebook"] == "mul1"}
        assert fused and fused == expected, families
        assert any(params["output_dtype"] == "raw_f32" for params in fused.values()), "K-split rank cores"
        for family, suffix, op, params, factory in added:
            if op != "trellis_linear_fused":
                continue
            symbol, _args, kwargs = factory()
            assert symbol == "compile_trellis_linear_fused_aot" and kwargs == params, suffix
        projections = {(f, s) for f, s, op, *_ in added if f in ("draft_bf16", "native_attention")}
        assert projections == {(f, f"{s}_live") for f, s in live.projection_suffixes(shapes)}
        cores = {s for f, s, op, *_ in added if op == "trellis_linear"}
        assert cores and all(s.startswith("trellis_") and "_mul1" in s for s in cores)
        assert not any(f in ("ernie55f", "ernie55") and s.startswith(("phase", "mla_phase", "context_"))
                       for f, s, *_ in added)


def test_ernie_twins_are_sm120_only_idempotent_and_default(ernie):
    exporter, dense, live = ernie
    work = _worklist(exporter, dense)
    before = list(work)
    live.append_live_work(work, _context(("glmf",)))
    assert work == before, "no ERNIE geometry, no twins"
    live.append_live_work(work, _context(("ernie55f",), minor=1))
    assert work == before, "ERNIE live decode is an SM120 coordinator only"
    live.append_live_work(work, _context(("ernie55f", "dense_trellis_k6")))
    grown = len(work)
    live.append_live_work(work, _context(("ernie55f", "dense_trellis_k6")))
    assert len(work) == grown > len(before), "re-appending adds nothing"
    import live_programs
    assert "ernie55f" in live_programs.available_namespaces()
    assert live_programs.parse_live_rows_namespaces("glmf,ernie55f") == ("glmf", "ernie55f")
    text = json.dumps(json.loads((ROOT / "scripts/build/placement-sources.json").read_text()))
    assert text.count("python/tools/aot/live_programs/ernie55f.py") == text.count(
        "python/tools/aot/live_programs/glmf.py") >= 2
    # Qualified (#314): the CMake and WIP defaults export ernie55f; placement inputs export no twins.
    wip = re.search(r'CUTEAFD_WIP_LIVE_ROW_FAMILIES-([a-z0-9_,]+)\}',
                    (ROOT / "scripts/build/build-wip-artifacts.sh").read_text())
    cmake = re.search(r'set\(CUTEAFD_LIVE_ROW_FAMILIES "([a-z0-9_;]+)" CACHE STRING',
                      (ROOT / "native/CMakeLists.txt").read_text())
    assert wip and "glmf" in wip[1].split(",") and "ernie55f" in wip[1].split(","), wip
    assert cmake and "glmf" in cmake[1].split(";") and "ernie55f" in cmake[1].split(";"), cmake
    assert "--live-rows" not in (ROOT / "scripts/build/placement-jobs.json").read_text()
    # The namespace module never imports SparkInfer itself (live_programs._shared bootstraps the pin).
    tree = ast.parse((AOT / "live_programs/ernie55f.py").read_text())
    imported = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
    imported |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
    assert not any(name.split(".")[0] in ("b12x", "export_b12x_ernie55_aot") for name in imported), imported


def test_ernie_twin_factories_accept_live_rows_and_wide_decode_stays_exact(ernie):
    """Every ERNIE live twin binds against its exact builder's real signature (SparkInfer
    compilers are stubs that take any keyword; the exporter's own m128 wrappers are real), so a
    twin of a builder without ``live_rows`` fails here, not in a WIP export (#437 x #314)."""
    exporter, dense, live = ernie
    assert live.WIDE_SUFFIX == f"_m{exporter.WIDE_DECODE_ROWS}"
    work = _worklist(exporter, dense)
    wide = {(f, s): factory for f, s, _op, _params, factory in work
            if f in ("ernie55f", "ernie55") and s.endswith(live.WIDE_SUFFIX)}
    assert len(wide) == 19 and ("ernie55f", "hca64_m128") in wide and ("ernie55", "index_select_m128") in wide
    assert not any(live.native_live(f, s) for f, s in wide), "m128 runs only above the 64-row live cap"
    unbound = []
    for (family, suffix), factory in wide.items():
        if family == "ernie55f" or not suffix.startswith("context_"):
            try:
                inspect.signature(factory.func).bind(*factory.args, **factory.keywords, live_rows=True)
            except TypeError:
                unbound.append(suffix)
    assert {"hca64_m128", "hca32_m128", "index_select_m128"} <= set(unbound), unbound
    live.append_live_work(work, _context(("ernie55f", "dense_trellis_k6")))
    twins = [entry for entry in work if entry[3].get("live_rows")]
    assert len(twins) > 47
    for family, suffix, _op, _params, factory in twins:
        assert isinstance(factory, partial), suffix
        # Native twins forward the exact factory plus live_rows; shared twins have own builders.
        assert family not in ("ernie55f", "ernie55") or factory.keywords.get("live_rows") is True, suffix
        inspect.signature(factory.func).bind(*factory.args, **factory.keywords)
        assert (family, suffix.removesuffix("_live")) not in wide, suffix


def test_glmf_fused_twins_skip_stems_ernie_already_exported(ernie, monkeypatch):
    """`--live-rows all` runs ernie55f before glmf: a shared geometry's fused twin exports once."""
    exporter, dense, live = ernie
    import live_programs.glmf as glmf
    monkeypatch.setattr(glmf, "_bootstrap_pinned_sparkinfer", lambda: None)
    work = _worklist(exporter, dense, ("glmf", "ernie55f"))
    ctx = _context(("ernie55f", "dense_trellis_k6"), dense_families=("glmf", "ernie55f"))
    live.append_live_work(work, ctx)
    glmf.append_live_work(work, ctx)
    assert len({entry[:2] for entry in work}) == len(work)


def test_ernie_seal_accepts_exactly_the_exported_twins(ernie):
    """wip_aot_scopes.ernie55_target_manifest_ok seals the 23 exact target programs plus either
    no ERNIE twins or exactly the twins this exporter appends."""
    exporter, dense, live = ernie
    sys.path.insert(0, str(ROOT / "scripts" / "lib"))
    try:
        import wip_aot_scopes
    finally:
        sys.path.remove(str(ROOT / "scripts" / "lib"))
    work = _worklist(exporter, dense)
    exact_programs = [{"family": f, "name": f"{f}_{s}", "op": op, "params": params}
                      for f, s, op, params, _ in work]
    live.append_live_work(work, _context(("ernie55f", "dense_trellis_k6")))
    twins = [{"family": f, "name": f"{f}_{s}", "op": op, "params": params}
             for f, s, op, params, _ in work if f in ("ernie55f", "ernie55") and params.get("live_rows")]
    assert len(twins) == 47
    shared = [{"family": f, "name": f"{f}_{s}", "op": op, "params": params}
              for f, s, op, params, _ in work if f not in ("ernie55f", "ernie55") and params.get("live_rows")]
    policies = [dict(input_features=k, output_features=n, sharded_side=side, codebook="mul1",
                     **({} if bits == 6 else {"bits": bits}),
                     native_program=f"p{k}_{n}_{side}_{bits}", native_input=f"i{k}", output_program=f"o{n}")
                for k, n, side in live.target_shapes() for bits in (6, 8)]
    dense_names = [{"family": "dense_trellis_k6", "name": f"dense_trellis_k6_{p[m]}", "params": {}}
                   for p in policies for m in ("native_program", "native_input", "output_program")]
    manifest = lambda programs: {
        "families": {"ernie55f": {"target_only": True},
                     "dense_trellis_k6": {"architectures": ["ernie55f"], "row_policies": policies}},
        "programs": dense_names + programs}
    seal = wip_aot_scopes.ernie55_target_manifest_ok
    assert seal(manifest(exact_programs))
    assert seal(manifest(exact_programs + twins + shared))
    for i in range(len(twins)):
        assert not seal(manifest(exact_programs + twins[:i] + twins[i + 1:])), twins[i]["name"]
    for name, family in (("ernie55f_phase_target_live", "ernie55f"), ("ernie55_context_fold_live", "ernie55"),
                         ("ernie55_mla_phase_live", "ernie55")):
        extra = {"family": family, "name": name, "params": {"live_rows": True}}
        assert not seal(manifest(exact_programs + twins + [extra])), name
    assert not seal(manifest(exact_programs + twins + [twins[0]])), "a duplicate twin"
    router = next(p for p in exact_programs if p["name"] == "ernie55f_router")
    assert not seal(manifest([p for p in exact_programs if p is not router] + twins))


def test_ernie_bms_programs_get_zero_live_twins_and_seal_cleanly(ernie, monkeypatch):
    """#314 x #418: when SparkInfer exposes ERNIE BMS exports (`mla_bms_*` and `*_i4m`/`*_i4m_i8`),
    `live_programs/ernie55f.py` emits zero BMS `*_live` twins (preserving the 47 exact live twins)
    and `ernie55_target_manifest_ok` seals that manifest while refusing any spurious BMS live twin."""
    exporter, dense, live = ernie
    mla = sys.modules["b12x.integration.cuteafd.ernie55_mla_dsa"]
    bms_inventory = {
        "ernie55_mla_bms_latent": (4096, lambda: ("bms_latent",)),
        "ernie55_mla_bms_latent_s640": (4096, lambda: ("bms_latent_s640",)),
        "ernie55_mla_bms_open_write_i4m": (4096, lambda: ("bms_open_write_i4m",)),
        "ernie55_mla_bms_seal_i4m": (64, lambda: ("bms_seal_i4m",)),
        "ernie55_mla_bms_seal_from_i4m": (4096, lambda: ("bms_seal_from_i4m",)),
        "ernie55_mla_attention_i4m": (4096, lambda: ("bms_attn_i4m",)),
        "ernie55_mla_bms_open_write_i4m_i8": (4096, lambda: ("bms_open_write_i4m_i8",)),
        "ernie55_mla_bms_seal_i4m_i8": (64, lambda: ("bms_seal_i4m_i8",)),
        "ernie55_mla_bms_seal_from_i4m_i8": (4096, lambda: ("bms_seal_from_i4m_i8",)),
        "ernie55_mla_attention_i4m_i8": (4096, lambda: ("bms_attn_i4m_i8",)),
    }
    monkeypatch.setattr(mla, "ernie55_bms_program_inventory",
                        lambda **kwargs: bms_inventory, raising=False)
    work = _worklist(exporter, dense)
    assert sum(f == "ernie55" for f, *_ in work) == 65  # 38 base + 17 wide + 10 BMS
    live.append_live_work(work, _context(("ernie55f", "dense_trellis_k6")))
    twins = _native_twins(work)
    assert len(twins) == 47
    assert not any("mla_bms_" in s or s.endswith(("_i4m_live", "_i4m_i8_live")) for _, s in twins)
    sys.path.insert(0, str(ROOT / "scripts" / "lib"))
    try:
        import wip_aot_scopes
    finally:
        sys.path.remove(str(ROOT / "scripts" / "lib"))
    exact_programs = [{"family": f, "name": f"{f}_{s}", "op": op, "params": params}
                      for f, s, op, params, _ in work if not params.get("live_rows")]
    live_programs_list = [{"family": f, "name": f"{f}_{s}", "op": op, "params": params}
                          for f, s, op, params, _ in work if params.get("live_rows")]
    policies = [dict(input_features=k, output_features=n, sharded_side=side, codebook="mul1",
                     **({} if bits == 6 else {"bits": bits}),
                     native_program=f"p{k}_{n}_{side}_{bits}", native_input=f"i{k}", output_program=f"o{n}")
                for k, n, side in live.target_shapes() for bits in (6, 8)]
    dense_names = [{"family": "dense_trellis_k6", "name": f"dense_trellis_k6_{p[m]}", "params": {}}
                   for p in policies for m in ("native_program", "native_input", "output_program")]
    manifest = lambda programs: {
        "families": {"ernie55f": {"target_only": True},
                     "dense_trellis_k6": {"architectures": ["ernie55f"], "row_policies": policies}},
        "programs": dense_names + programs}
    assert wip_aot_scopes.ernie55_target_manifest_ok(manifest(exact_programs))
    assert wip_aot_scopes.ernie55_target_manifest_ok(manifest(exact_programs + live_programs_list))
    for bad in ("ernie55_mla_bms_latent_live", "ernie55_mla_attention_i4m_live"):
        extra = {"family": "ernie55", "name": bad, "params": {"live_rows": True}}
        assert not wip_aot_scopes.ernie55_target_manifest_ok(manifest(exact_programs + live_programs_list + [extra]))
