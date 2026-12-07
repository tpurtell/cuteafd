"""HY4 / HY4-Flash zero-waste ``*_live`` twins (python/tools/aot/live_programs/{hy4,hy4f,_hy4}.py, #318):
opt-in exports, no direct b12x import, and the WIP AOT seal (scripts/lib/wip_aot_scopes.py)."""
from __future__ import annotations

import ast
import importlib.util
import json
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


def test_hy4_twins_are_opt_in():
    """CMake, the WIP build default and the placement-input jobs keep glmf only."""
    cmake = (ROOT / "native" / "CMakeLists.txt").read_text()
    assert 'set(CUTEAFD_LIVE_ROW_FAMILIES "glmf" CACHE STRING' in cmake
    assert 'live_row_families="${CUTEAFD_WIP_LIVE_ROW_FAMILIES-glmf}"' in (
        ROOT / "scripts" / "build" / "build-wip-artifacts.sh").read_text()
    jobs = json.loads((ROOT / "scripts" / "build" / "placement-jobs.json").read_text())
    args = [arg for job in jobs.values() for _kind, _tool, argv in job for arg in argv]
    assert "--live-rows" not in args
    exporter = (ROOT / "scripts" / "build" / "export-placement-inputs.py").read_text()
    assert '"--live-rows"' not in exporter
    sources = json.loads((ROOT / "scripts" / "build" / "placement-sources.json").read_text())
    text = json.dumps(sources)
    for name in ("_hy4.py", "hy4.py", "hy4f.py"):
        assert f"python/tools/aot/live_programs/{name}" in text


def test_seal_mirrors_the_namespace_selection(scopes):
    hy4 = _module(LIVE / "_hy4.py", "_live_programs_hy4_mirror")
    assert scopes.HY4_LIVE_OPS == hy4._OPS
    assert scopes.HY4_LIVE_RECORD_OPS == hy4._RECORD_OPS


LIVE_PTR = {"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}


def _program(family, suffix, live=False):
    """An exact-row program, or its well-formed ``*_live`` twin."""
    program = {"name": f"{family}_{suffix}", "family": family, "op": suffix, "params": {"max_rows": 4096},
               "geometry": {"heads": 8}, "pointers": [{"name": "x", "dtype": "bfloat16", "shape": "[rows,8]",
                                                       "role": "in"}],
               "scalars": [{"name": "rows", "type": "int32"}], "capacity_rows": 4096,
               "scratch_bytes_at_capacity": {}}
    if live:
        program["name"] += "_live"
        program["params"] = {**program["params"], "live_rows": True}
        program["geometry"] = {**program["geometry"], "live_rows": True}
        program["pointers"] = [*program["pointers"], LIVE_PTR]
    return program


def _manifest(live=(), extra=()):
    exact = [("hy4", "ihc_pre"), ("hy4", "mla_dsa_decode_i8"), ("hy4", "hc_head"), ("hy4", "router"),
             ("hy42", "lse_combine2"), ("hy42", "dense_down"), ("hy4f", "mla_swa_decode_fp8"),
             ("hy4f", "engram_gate_add"), ("hy4f2", "indexer_scored_topk"), ("hy4f2", "draft_silu")]
    programs = [_program(f, s) for f, s in exact]
    programs += [_program(f, s, live=True) for f, s in live]
    programs += list(extra)
    programs += [_program("native_attention", "n2048_k6144_m64"),
                 _program("native_attention", "n2048_k6144_m64", live=True)]
    return {"programs": programs}


HY4_TWINS = [("hy4", "ihc_pre"), ("hy4", "mla_dsa_decode_i8"), ("hy42", "lse_combine2"), ("hy42", "dense_down")]
HY4F_TWINS = [("hy4f", "mla_swa_decode_fp8"), ("hy4f", "engram_gate_add"), ("hy4f2", "indexer_scored_topk")]


@pytest.mark.parametrize("family", ["hy4", "hy4_flash"])
def test_seal_accepts_no_twins_or_exactly_the_namespace_twins(scopes, family):
    assert scopes.hy4_live_manifest_ok(_manifest(), family)
    assert scopes.hy4_live_manifest_ok(_manifest(HY4_TWINS + HY4F_TWINS), family)
    # Each family is sealed on its own TP1/TP2 programs.
    assert scopes.hy4_live_manifest_ok(_manifest(HY4_TWINS), "hy4")
    assert scopes.hy4_live_manifest_ok(_manifest(HY4F_TWINS), "hy4_flash")


@pytest.mark.parametrize("family,twins,extra", [
    ("hy4", HY4_TWINS[:-1], ()),                                           # one twin missing
    ("hy4", HY4_TWINS + [("hy4", "hc_head")], ()),                         # head projection is exact-row
    ("hy4", HY4_TWINS + [("hy4", "router")], ()),                          # router is exact-row
    ("hy4", HY4_TWINS, [_program("hy4", "ihc_pre", live=True)]),           # duplicate
    ("hy4", HY4_TWINS, [_program("hy4", "ihc_post", live=True)]),          # orphan (no exact program)
    ("hy4_flash", HY4F_TWINS + [("hy4f2", "draft_silu")], ()),             # drafter is exact-row
    ("hy4_flash", HY4F_TWINS[1:], ()),
])
def test_seal_refuses_any_other_twin_set(scopes, family, twins, extra):
    assert not scopes.hy4_live_manifest_ok(_manifest(twins, extra), family)


def test_check_programs_refuses_a_partial_hy4_twin_build(scopes, tmp_path):
    path = tmp_path / "PROGRAMS.json"
    path.write_text(json.dumps(_manifest(HY4_TWINS[:-1])))
    with pytest.raises(ValueError, match="hy4/hy4f live-rows namespace"):
        scopes.check_programs("hy4", path)
    path.write_text(json.dumps(_manifest(HY4_TWINS + HY4F_TWINS)))
    scopes.check_programs("hy4", path)
    scopes.check_programs("hy4_flash", path)
