"""Hy4 / Hy4-flash zero-waste ``*_live`` twins (python/tools/aot/live_programs/{hy4,hy4f,_hy4}.py, #648):
namespace selection, no direct b12x import, the default-export gate and the WIP AOT seal
(scripts/lib/wip_aot_scopes.py)."""
from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
LIVE = ROOT / "python" / "tools" / "aot" / "live_programs"


def _module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def scopes():
    return _module(ROOT / "scripts" / "lib" / "wip_aot_scopes.py", "_wip_aot_scopes_hy4")


@pytest.fixture(scope="module")
def hy4():
    return _module(LIVE / "_hy4.py", "_live_programs_hy4_mirror")


def _imports(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(("." * node.level) + (node.module or ""))
    return names


def test_hy4_namespaces_never_import_b12x_directly():
    """Shared compilers come from live_programs._shared; family modules import no b12x code."""
    for name in ("_hy4.py", "hy4.py", "hy4f.py"):
        imports = _imports(LIVE / name)
        assert not any(i.split(".")[0] in ("b12x", "_pinned_sparkinfer") for i in imports), (name, imports)
    assert "._shared" in _imports(LIVE / "_hy4.py")


def test_default_exports_and_qualification_follow_the_launcher():
    """Release and WIP builds export the Hy4 and Hy4-flash twins by default (wired families
    export, #651); `auto` buckets exactly the families the launcher lists as qualified, and
    each family's `BUCKETS_QUALIFIED` sits beside its graph census; placement inputs list
    the modules."""
    cmake = re.search(r'set\(CUTEAFD_LIVE_ROW_FAMILIES "([^"]*)" CACHE STRING',
                      (ROOT / "native" / "CMakeLists.txt").read_text()).group(1).split(";")
    wip = re.search(r'live_row_families="\$\{CUTEAFD_WIP_LIVE_ROW_FAMILIES-([^}]*)\}"',
                    (ROOT / "scripts" / "build" / "build-wip-artifacts.sh").read_text()).group(1).split(",")
    for families in (cmake, wip):
        assert "hy4" in families and "hy4f" in families, families
    keys = (ROOT / "scripts" / "lib" / "family-keys.sh").read_text()
    launcher = {name: re.search(rf"^{name}=\(([^)]*)\)", keys, re.M).group(1).split()
                for name in ("DECODE_GRAPH_BUCKET_QUALIFIED_FAMILIES", "DECODE_GRAPH_BUCKET_WIRED_FAMILIES")}
    loader = ROOT / "rust" / "crates" / "cuteafd-loader-hy4" / "src"
    for family, census in (("hy4", loader / "families" / "hy4" / "graph_reserve.rs"),
                           ("hy4_flash", loader / "serving_capacity" / "hy4_graphs.rs")):
        constant = re.search(r"pub const BUCKETS_QUALIFIED: bool = (true|false);", census.read_text())
        assert constant, census
        qualified = constant.group(1) == "true"
        assert (family in launcher["DECODE_GRAPH_BUCKET_QUALIFIED_FAMILIES"]) == qualified, family
        assert (family in launcher["DECODE_GRAPH_BUCKET_WIRED_FAMILIES"]) == (not qualified), family
    sources = json.dumps(json.loads((ROOT / "scripts" / "build" / "placement-sources.json").read_text()))
    for name in ("_hy4.py", "hy4.py", "hy4f.py"):
        assert f"python/tools/aot/live_programs/{name}" in sources

def test_loader_twin_proof_mirrors_the_seal_selection(scopes):
    """The loader proves an installed twin set from the same op lists the seal checks (#648)."""
    text = (ROOT / "rust" / "crates" / "cuteafd-loader-hy4" / "src" / "families" / "hy4_common.rs").read_text()
    def rust_list(name):
        body = re.search(rf"pub const {name}: &\[&str\] = &\[(.*?)\];", text, re.S).group(1)
        return re.findall(r'"([^"]+)"', body)
    assert frozenset(rust_list("LIVE_OPS")) == scopes.HY4_LIVE_OPS
    assert tuple(rust_list("LIVE_RECORD_OPS")) == tuple(scopes.HY4_LIVE_RECORD_OPS)


def test_seal_mirrors_the_namespace_selection(scopes, hy4):
    assert scopes.HY4_LIVE_OPS == hy4._OPS
    assert scopes.HY4_LIVE_RECORD_OPS == hy4._RECORD_OPS
    for name, params in [("ihc_pre", {}), ("router", {}), ("expert_input_quant", {}),
                         ("mla_dsa_decode_i8", {"kv_cache": "i8:bf16"}), ("mla_dsa_decode_i4m", {"kv_cache": "i4m:bf16"}),
                         ("mla_bms_latent", {}), ("mla_swa_decode_fp8_m128", {}), ("mla_sink_gate_uv_dsa_m128", {}),
                         ("hc_head", {}), ("draft_attention_fp8", {}), ("ihc_pre_live", {})]:
        assert scopes.hy4_live_twinned(name, params) == hy4._twinned(name, params), name


def _entry(family, name, params=None):
    return (family, name, name, dict(params or {"max_rows": 64}), lambda **options: ("compile", name, options))


@pytest.mark.parametrize("namespace,geometry", [("hy4", "hy4"), ("hy4", "hy42"), ("hy4f", "hy4f"), ("hy4f", "hy4f2")])
def test_twins_cover_the_selected_geometry_only(monkeypatch, namespace, geometry):
    monkeypatch.syspath_prepend(str(LIVE.parent))
    registry = __import__("live_programs." + namespace, fromlist=["append_live_work"])
    other = "hy4f" if namespace == "hy4" else "hy4"
    work = [_entry(geometry, "ihc_pre"), _entry(geometry, "router"), _entry(geometry, "hc_head"),
            _entry(geometry, "mla_dsa_decode_i8", {"max_rows": 4096, "kv_cache": "i8:bf16"}),
            _entry(geometry, "mla_dsa_decode_i4m", {"max_rows": 4096, "kv_cache": "i4m:bf16"}),
            _entry(geometry, "mla_bms_latent"), _entry(geometry, "router_m128", {"max_rows": 128}),
            _entry(geometry, "draft_attention_fp8"), _entry(other, "ihc_pre")]
    ctx = types.SimpleNamespace(geometries=(geometry,), dense_families=())
    registry.append_live_work(work, ctx)
    live = {(family, name): (params, build) for family, name, _op, params, build in work if name.endswith("_live")}
    assert set(live) == {(geometry, "ihc_pre_live"), (geometry, "router_live"), (geometry, "mla_dsa_decode_i8_live")}
    params, build = live[(geometry, "mla_dsa_decode_i8_live")]
    assert params == {"max_rows": 4096, "kv_cache": "i8:bf16", "live_rows": True}
    assert build() == ("compile", "mla_dsa_decode_i8", {"live_rows": True})


def test_only_hy4f_twins_fitq_cores(monkeypatch):
    monkeypatch.syspath_prepend(str(LIVE.parent))
    dense = __import__("export_b12x_dense_trellis_k6_aot")
    for namespace, shapes, stem, expected in (("hy4f", dense.HY4F_SHAPES, "hy4f_o_swa", {"mul1", "fitq_plain8", "fitq_q3k5p5"}),
                                              ("hy4", dense.HY4_SHAPES, "hy4_q_a", {"mul1"})):
        _, k, n, side = next(row for row in shapes if row[0] == stem)
        registry = __import__("live_programs." + namespace, fromlist=["append_live_work"])
        work = [("dense_trellis_k6", f"trellis_x_{codebook}", "trellis_linear", dict(
            input_features=k, output_features=n, sharded_side=side, codebook=codebook, bits=8, max_rows=4096),
            lambda **options: options) for codebook in ("mul1", "mcg", "fitq_plain8", "fitq_q3k5p5")]
        registry.append_live_work(work, types.SimpleNamespace(geometries=("dense_trellis_k6",), dense_families=(namespace,)))
        assert {name for _, name, *_ in work if name.endswith("_live")} == {f"trellis_x_{c}_live" for c in expected}


LIVE_PTR = {"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}


def _program(family, suffix, live=False, params=None):
    name = f"{family}_{suffix}" + ("_live" if live else "")
    pointers = [{"name": "x", "dtype": "bfloat16", "shape": "[rows, 4096]", "role": "in"}] + ([LIVE_PTR] if live else [])
    return {"name": name, "family": family, "op": suffix, "capacity_rows": 64,
            "scalars": [{"name": "rows", "dtype": "int32"}], "pointers": pointers,
            "params": {**(params or {}), **({"live_rows": True} if live else {})}}


def _twin(family, suffix, **change):
    twin = _program(family, suffix, live=True)
    for key, value in change.items():
        twin[key] = value(twin) if callable(value) else value
    return twin


EXACT = [("hy4", "ihc_pre"), ("hy4", "mla_dsa_decode_i8"), ("hy4", "hc_head"), ("hy4", "router"),
         ("hy42", "lse_combine2"), ("hy42", "dense_down"), ("hy4f", "mla_swa_decode_fp8"),
         ("hy4f", "engram_gate_add"), ("hy4f2", "indexer_scored_topk"), ("hy4f2", "draft_silu")]


def _manifest(live=(), extra=()):
    programs = [_program(f, s) for f, s in EXACT]
    programs.append(_program("hy4", "mla_dsa_decode_i4m", params={"kv_cache": "i4m:bf16"}))
    programs.append(_program("hy4", "router_m128"))
    programs += [_program(f, s, live=True) for f, s in live]
    programs += list(extra)
    programs.append({"name": "native_attention_n2048_k6144_m64_live", "family": "native_attention",
                     "params": {"live_rows": True}})
    return {"programs": programs}


HY4 = [("hy4", "ihc_pre"), ("hy4", "mla_dsa_decode_i8"), ("hy4", "router")]
HY42 = [("hy42", "lse_combine2"), ("hy42", "dense_down")]
HY4F = [("hy4f", "mla_swa_decode_fp8"), ("hy4f", "engram_gate_add")]
HY4F2 = [("hy4f2", "indexer_scored_topk")]


@pytest.mark.parametrize("family", ["hy4", "hy4_flash"])
def test_seal_accepts_no_twins_or_exactly_the_namespace_twins(scopes, family):
    assert scopes.hy4_live_manifest_ok(_manifest(), family)
    assert scopes.hy4_live_manifest_ok(_manifest(HY4 + HY42 + HY4F + HY4F2), family)
    # A TP2 build carries the TP1 drafter programs without twins.
    assert scopes.hy4_live_manifest_ok(_manifest(HY42), "hy4")
    assert scopes.hy4_live_manifest_ok(_manifest(HY4F2), "hy4_flash")


@pytest.mark.parametrize("family,twins,extra", [
    ("hy4", HY4[:-1], ()),                                                  # one twin missing
    ("hy4", HY4 + [("hy4", "hc_head")], ()),                                # head projection is exact-row
    ("hy4", HY4 + [("hy4", "router_m128")], ()),                            # wide decode has no twin
    ("hy4", HY4 + [("hy4", "mla_dsa_decode_i4m")], ()),                     # BMS pages have no twin
    ("hy4", HY4, [_program("hy4", "ihc_pre", live=True)]),                  # duplicate
    ("hy4", HY4, [_program("hy4", "ihc_post", live=True)]),                 # orphan (no exact program)
    ("hy4_flash", HY4F + HY4F2 + [("hy4f2", "draft_silu")], ()),            # drafter is exact-row
    ("hy4_flash", HY4F[1:], ()),
])
def test_seal_refuses_any_other_twin_set(scopes, family, twins, extra):
    assert not scopes.hy4_live_manifest_ok(_manifest(twins, extra), family)


@pytest.mark.parametrize("change", [
    {"capacity_rows": 128},                                                 # stale capacity
    {"op": "ihc_post"},                                                     # different operation
    {"scalars": []},                                                        # different scalars
    {"params": {"kv_cache": "fp8:bf16", "live_rows": True}},                # different params
    {"pointers": lambda t: t["pointers"][:-1]},                             # no live-rows pointer
    {"pointers": lambda t: t["pointers"][:-1] + [{**LIVE_PTR, "dtype": "int64"}]},
])
def test_seal_refuses_a_twin_whose_payload_is_not_the_exact_abi_plus_live_rows(scopes, change):
    good = _manifest(HY4)
    assert scopes.hy4_live_manifest_ok(good, "hy4")
    bad = _manifest(HY4[1:], [_twin("hy4", "ihc_pre", **change)])
    assert not scopes.hy4_live_manifest_ok(bad, "hy4")


def test_check_programs_refuses_a_partial_hy4_twin_build(scopes, tmp_path):
    path = tmp_path / "PROGRAMS.json"
    path.write_text(json.dumps(_manifest(HY4[:-1])))
    with pytest.raises(ValueError, match="hy4/hy4f live-rows namespace"):
        scopes.check_programs("hy4", path)
    path.write_text(json.dumps(_manifest(HY4 + HY42 + HY4F + HY4F2)))
    scopes.check_programs("hy4", path)
    scopes.check_programs("hy4_flash", path)
