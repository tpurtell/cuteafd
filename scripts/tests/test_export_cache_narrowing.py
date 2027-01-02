"""Narrowing, isolation, miss-reason logging, and mutation soundness tests (#747, #2711)."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]


def _copy_cache_plumbing(source: Path) -> None:
    for rel in (
        "scripts/build/export-cache.py",
        "python/tools/lib/_export_cache.py",
        "python/tools/lib/export_cache_site/sitecustomize.py",
    ):
        dst = source / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)


def _run_cached(source: Path, build: Path, store: Path, stats: Path, script: str, *args: str,
                env: dict[str, str] | None = None, write_bytecode: bool = False):
    environment = {
        key: value
        for key, value in minimal_env().items()
        if not key.startswith(("CUTEAFD_", "B12X_", "TRITON_", "CUTE_", "CUTLASS_", "NVCC_", "PTXAS_"))
    }
    # Inherited import roots outside the fixture make its exports uncacheable.
    environment.pop("PYTHONPATH", None)
    environment.update({
        "CUTEAFD_EXPORT_CACHE": str(store),
        "CUTEAFD_EXPORT_IMAGE_ID": "sha256:" + "0" * 64,
        "CUTEAFD_EXPORT_CACHE_STATS": str(stats),
        **(env or {}),
    })
    if write_bytecode:
        environment.pop("PYTHONDONTWRITEBYTECODE", None)
    else:
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
    result = subprocess.run(
        [
            sys.executable,
            str(source / "scripts/build/export-cache.py"),
            "run",
            "--build-dir",
            str(build),
            "--",
            sys.executable,
            str(source / script),
            *args,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    inv_events = re.findall(r"^export cache ([a-z-]+): layer=invocation (.*)$", result.stdout, re.M)
    prog_events = re.findall(r"^export cache programs: layer=program (.*)$", result.stdout, re.M)
    return result, (inv_events[-1] if inv_events else ("none", "")), (prog_events[-1] if prog_events else "")


def _parse_kv(detail: str) -> dict[str, str]:
    out = {}
    for token in detail.split():
        if "=" in token:
            k, v = token.split("=", 1)
            out[k] = v
    return out


def _tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _make_multi_program_tree(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    source = tmp_path / "source"
    _copy_cache_plumbing(source)

    # Compiler-runtime prelude under b12x/_lib/
    lib_dir = source / "third_party/sparkinfer/b12x/_lib"
    lib_dir.mkdir(parents=True)
    (source / "third_party/sparkinfer/b12x/__init__.py").write_text("B12X_INIT = 1\n")
    (lib_dir / "__init__.py").write_text("")
    (lib_dir / "compiler_cfg.py").write_text("COMPILER_ABI = 'v1'\n")

    # Kernel A: source + import-time LUT file + pre-instantiated dataclass (constructor runs before start())
    kern_dir = source / "third_party/sparkinfer/b12x/kernels"
    kern_dir.mkdir(parents=True)
    (kern_dir / "__init__.py").write_text("")
    (kern_dir / "unused.py").write_text("UNUSED = 0\n")

    shared_dir = source / "third_party/sparkinfer/b12x/shared"
    shared_dir.mkdir(parents=True)
    (shared_dir / "__init__.py").write_text("")
    (shared_dir / "lut.json").write_text(json.dumps({"scale": 10}))
    (shared_dir / "lut_helper.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "LUT = json.loads((Path(__file__).with_name('lut.json')).read_text())\n"
    )
    (shared_dir / "geom_a.py").write_text(
        "from dataclasses import dataclass\n"
        "@dataclass(frozen=True)\n"
        "class GeomA:\n"
        "    width: int\n"
        "    bias: int = 7\n"
        "GEOM_TAG = 'ga1'\n"
    )
    (kern_dir / "kern_a.py").write_text(
        "import os\n"
        "from b12x._lib import compiler_cfg\n"
        "from b12x.shared import lut_helper\n"
        "def compile_a(geom, tag):\n"
        "    flag = os.environ.get('B12X_FLAG_A', '0')\n"
        "    return f'A:{compiler_cfg.COMPILER_ABI}:{geom.width}:{geom.bias}:{lut_helper.LUT[\"scale\"]}:{tag}:{flag}'\n"
    )

    # Kernel B: source + shadow-importable lib helper + separate live_programs module
    (source / "python/tools/lib/shadow_target.py").write_text("SHADOW_VAL = 'lib'\n")
    (kern_dir / "kern_b.py").write_text(
        "from b12x._lib import compiler_cfg\n"
        "import shadow_target\n"
        "def compile_b(width):\n"
        "    return f'B:{compiler_cfg.COMPILER_ABI}:{width}:{shadow_target.SHADOW_VAL}'\n"
    )

    aot_dir = source / "python/tools/aot"
    aot_dir.mkdir(parents=True, exist_ok=True)
    (aot_dir / "fam_b_helper.py").write_text(
        "from b12x.kernels import kern_b\n"
        "def make_b_thunk(width):\n"
        "    return lambda w=width: kern_b.compile_b(w)\n"
    )

    # Monolithic multi-family exporter mirroring export_b12x_dsv4_aot.py structure
    (aot_dir / "export_multi.py").write_text('''
import argparse
import contextlib
import importlib.metadata
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT / "third_party/sparkinfer"),
    str(ROOT / "python/tools/aot"),
    str(ROOT / "python/tools/lib"),
]

# Trigger importlib.metadata sys.path scanning like torch/cutlass startup.
list(importlib.metadata.distributions())

import b12x._lib.compiler_cfg  # noqa: F401
from b12x.shared.geom_a import GeomA
from b12x.kernels import kern_a
import fam_b_helper

_ec = sys.modules.get("_export_cache")
TAG_A = "t1"


def unrelated_family_block():
    return "unrelated-v1"


def helper_a(geom):
    return kern_a.compile_a(geom, TAG_A)


def build_worklist(selected):
    # Pre-instantiated cached dataclass created before ProgramCache.start()
    geom_a = GeomA(width=64)
    # Force an os.environ.copy() like multiprocessing/subprocess startup
    _ = dict(os.environ)
    all_work = {
        "a": ("a", lambda g=geom_a: helper_a(g)),
        "b": ("b", fam_b_helper.make_b_thunk(128)),
    }
    return [all_work[name] for name in selected]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scope", default="a,b")
    args = parser.parse_args()
    selected = [s.strip() for s in args.scope.split(",") if s.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    _ = (ROOT / "third_party/sparkinfer/pyproject.toml").read_text()

    work = build_worklist(selected)
    pc = _ec.ProgramCache(args.output_dir) if _ec else None
    if pc is not None:
        pc.start()

    manifest = {"revision": lock["revision"], "programs": []}
    for name, thunk in work:
        recipe = _ec.recipe_identity(thunk) if pc is not None else None
        identity = {"label": name, "recipe": recipe}
        reused = pc.lookup(identity) if pc is not None else None
        if reused is not None:
            meta = reused
        else:
            with (pc.scope(recipe=thunk) if pc is not None else contextlib.nullcontext()) as scope:
                payload = thunk()
                (args.output_dir / f"{name}.o").write_text(payload)
                (args.output_dir / f"{name}.h").write_text(f"// {name}: {payload}\\n")
            meta = {"name": name, "len": len(payload)}
            if pc is not None:
                pc.store_program(identity, scope, [f"{name}.o", f"{name}.h"], meta)
        manifest["programs"].append(meta)
    if pc is not None:
        pc.report()
        pc.close()
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\\n")


if __name__ == "__main__":
    main()
''')
    (source / "third_party/sparkinfer.lock.json").write_text(
        json.dumps({"revision": "1" * 40, "source_tree_sha256": "a" * 64})
    )
    (source / "third_party/sparkinfer/pyproject.toml").write_text('[project]\nversion = "0.1.0"\n')

    build = tmp_path / "build"
    build.mkdir()
    store = tmp_path / "store"
    stats = tmp_path / "stats.jsonl"
    return source, build, store, stats


def test_pycache_env_and_metadata_isolation_with_miss_reasons(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "python/reference"))
    source, build, store, stats = _make_multi_program_tree(tmp_path)
    out = build / "out"

    # Run 1 (cold) with bytecode writing enabled so __pycache__/*.pyc files are generated.
    _, (ev1, det1), prog1 = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(out), "--scope", "a,b", write_bytecode=True,
    )
    assert ev1 == "miss"
    assert _parse_kv(det1)["miss_reason"] == "no-entry"
    assert _parse_kv(prog1)["hits"] == "0" and _parse_kv(prog1)["misses"] == "2"
    baseline = _tree_hashes(out)

    # Create extra foreign-version .pyc debris in __pycache__ and flip non-codegen CUTEAFD_* env vars.
    for pycache in source.rglob("__pycache__"):
        (pycache / "extra.cpython-315.pyc").write_bytes(b"bytecode-debris")
    shutil.rmtree(out)
    _, (ev2, _), _ = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(out), "--scope", "a,b",
        env={
            "CUTEAFD_BUILD_COMMIT": "deadbeef" * 5,
            "CUTEAFD_BUILD_DIRTY": "1",
            "CUTEAFD_DEV_ARTIFACTS": "/tmp/other-artifacts",
            "CUTEAFD_ROLE_IMAGE": "img-99",
            "CUTEAFD_MODEL_ID": "some/model",
            "CUTEAFD_MODEL_REVISION": "rev123",
            "CUTEAFD_CACHE_ROOT": "/tmp/other-cache",
            "CUTEAFD_BUILD_ROOT": "/tmp/other-build",
        },
        write_bytecode=False,
    )
    assert ev2 == "hit"
    assert _tree_hashes(out) == baseline

    # Adding an unrelated file to python/tools/aot/ must NOT invalidate importlib.metadata dist| checks.
    (source / "python/tools/aot/unrelated_new_exporter.py").write_text("X = 1\n")
    shutil.rmtree(out)
    _, (ev3, _), _ = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(out), "--scope", "a,b",
    )
    assert ev3 == "hit"

    # Mutating a real kernel records miss_reason=check-changed and first_diff pointing to that file.
    (source / "third_party/sparkinfer/b12x/kernels/kern_a.py").write_text(
        (source / "third_party/sparkinfer/b12x/kernels/kern_a.py").read_text().replace("A:", "A2:")
    )
    shutil.rmtree(out)
    _, (ev4, det4), prog4 = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(out), "--scope", "a,b",
    )
    assert ev4 == "miss"
    inv_kv = _parse_kv(det4)
    assert inv_kv["miss_reason"] == "check-changed"
    assert inv_kv["first_diff"] == "file|src:third_party/sparkinfer/b12x/kernels/kern_a.py"
    prog_kv = _parse_kv(prog4)
    assert prog_kv["hits"] == "1" and prog_kv["misses"] == "1"
    assert "kern_a.py" in prog_kv["top_diff"]

    # stats CLI summarizes hits, misses, and miss_diff cleanly.
    res = subprocess.run(
        [sys.executable, str(source / "scripts/build/export-cache.py"), "stats", str(stats)],
        capture_output=True, text=True, check=True,
    )
    assert "miss_diff\t" in res.stdout and "kern_a.py" in res.stdout


def test_unrelated_edits_pin_bump_and_scope_switch_reuse_100pct(tmp_path):
    source, build, store, stats = _make_multi_program_tree(tmp_path)
    out = build / "out"

    # 1. Small scope [a] cold
    _, (ev, _), prog = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(out), "--scope", "a",
    )
    assert ev == "miss" and _parse_kv(prog)["hits"] == "0" and _parse_kv(prog)["misses"] == "1"
    small_clean = _tree_hashes(out)

    # 2. Scope switch small -> full [a, b]: a hits, ONLY b exports (0 redundant exports!)
    shutil.rmtree(out)
    _, (ev, _), prog = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(out), "--scope", "a,b",
    )
    assert ev == "miss" and _parse_kv(prog)["hits"] == "1" and _parse_kv(prog)["misses"] == "1"

    # 3. Scope switch full -> small [a]: 100% invocation hit, exact byte-identical to clean small!
    shutil.rmtree(out)
    _, (ev, _), _ = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(out), "--scope", "a",
    )
    assert ev == "hit"
    assert _tree_hashes(out) == small_clean

    # 4. Unrelated edit inside monolithic export_multi.py (shifting line numbers by +20 lines!),
    #    unused fork file edit, AND SparkInfer pin bump + pyproject.toml bump -> 100% program hits (2/2)!
    exporter = source / "python/tools/aot/export_multi.py"
    exporter.write_text(
        exporter.read_text().replace(
            'def unrelated_family_block():\n    return "unrelated-v1"',
            'def unrelated_family_block():\n' + ('    # padding line\n' * 20) + '    return "unrelated-v2"',
        )
    )
    (source / "third_party/sparkinfer/b12x/kernels/unused.py").write_text("UNUSED = 99\n")
    (source / "third_party/sparkinfer.lock.json").write_text(
        json.dumps({"revision": "2" * 40, "source_tree_sha256": "b" * 64})
    )
    (source / "third_party/sparkinfer/pyproject.toml").write_text('[project]\nversion = "0.2.0"\n')

    shutil.rmtree(out)
    _, (ev, _), prog = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(out), "--scope", "a,b",
    )
    assert ev == "miss"  # invocation misses because manifest embeds new sparkinfer revision
    assert _parse_kv(prog)["hits"] == "2" and _parse_kv(prog)["misses"] == "0"
    assert json.loads((out / "manifest.json").read_text())["revision"] == "2" * 40


@pytest.mark.parametrize("order", ["a,b", "b,a"])
@pytest.mark.parametrize("mutation", [
    "single_kernel_a",
    "import_time_lut_a",
    "preinstantiated_dataclass_a",
    "monolith_helper_a",
    "monolith_global_const_a",
    "monolith_lambda_body_a",
    "flag_a",
    "shadow_import_b",
    "compiler_prelude_both",
])
def test_real_mutations_zero_false_hits_and_cold_parity(tmp_path, order, mutation):
    source, build, store, stats = _make_multi_program_tree(tmp_path)
    warm_out = build / "warm"
    cold_out = build / "cold"

    # Seed cache cleanly
    _, (ev0, _), prog0 = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(warm_out), "--scope", order,
    )
    assert ev0 == "miss" and _parse_kv(prog0)["misses"] == "2"

    env_override: dict[str, str] = {}
    if mutation == "single_kernel_a":
        p = source / "third_party/sparkinfer/b12x/kernels/kern_a.py"
        p.write_text(p.read_text().replace("A:", "A_MUT:"))
        expected_hits, expected_misses = 1, 1
    elif mutation == "import_time_lut_a":
        (source / "third_party/sparkinfer/b12x/shared/lut.json").write_text(json.dumps({"scale": 99}))
        expected_hits, expected_misses = 1, 1
    elif mutation == "preinstantiated_dataclass_a":
        p = source / "third_party/sparkinfer/b12x/shared/geom_a.py"
        p.write_text(p.read_text().replace("bias: int = 7", "bias: int = 13"))
        expected_hits, expected_misses = 1, 1
    elif mutation == "monolith_helper_a":
        p = source / "python/tools/aot/export_multi.py"
        p.write_text(p.read_text().replace("return kern_a.compile_a(geom, TAG_A)", "return kern_a.compile_a(geom, TAG_A) + '!'"))
        expected_hits, expected_misses = 1, 1
    elif mutation == "monolith_global_const_a":
        p = source / "python/tools/aot/export_multi.py"
        p.write_text(p.read_text().replace('TAG_A = "t1"', 'TAG_A = "t2"'))
        expected_hits, expected_misses = 1, 1
    elif mutation == "monolith_lambda_body_a":
        p = source / "python/tools/aot/export_multi.py"
        p.write_text(p.read_text().replace('lambda g=geom_a: helper_a(g)', 'lambda g=geom_a: helper_a(g) + "_lam"'))
        expected_hits, expected_misses = 1, 1
    elif mutation == "flag_a":
        env_override = {"B12X_FLAG_A": "1"}
        expected_hits, expected_misses = 1, 1
    elif mutation == "shadow_import_b":
        # Higher-precedence shadow on sys.path (third_party/sparkinfer precedes python/tools/lib)
        (source / "third_party/sparkinfer/shadow_target.py").write_text("SHADOW_VAL = 'shadowed'\n")
        expected_hits, expected_misses = 1, 1
    elif mutation == "compiler_prelude_both":
        p = source / "third_party/sparkinfer/b12x/_lib/compiler_cfg.py"
        p.write_text("COMPILER_ABI = 'v2'\n")
        expected_hits, expected_misses = 0, 2
    else:
        raise AssertionError(mutation)

    # Warm run against existing cache
    shutil.rmtree(warm_out)
    _, (ev_warm, _), prog_warm = _run_cached(
        source, build, store, stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(warm_out), "--scope", order, env=env_override,
    )
    assert ev_warm == "miss"
    kv = _parse_kv(prog_warm)
    assert int(kv["hits"]) == expected_hits and int(kv["misses"]) == expected_misses, (mutation, order, kv)

    # Cold run against a completely fresh store must match warm output byte-for-byte!
    cold_store = tmp_path / "cold-store"
    cold_stats = tmp_path / "cold-stats.jsonl"
    _, (ev_cold, _), _ = _run_cached(
        source, build, cold_store, cold_stats, "python/tools/aot/export_multi.py",
        "--output-dir", str(cold_out), "--scope", order, env=env_override,
    )
    assert ev_cold == "miss"
    assert _tree_hashes(warm_out) == _tree_hashes(cold_out)


def test_live_programs_explicit_namespace_does_not_list_directory(tmp_path):
    source = tmp_path / "source"
    _copy_cache_plumbing(source)
    lp_dir = source / "python/tools/aot/live_programs"
    lp_dir.mkdir(parents=True)
    shutil.copy2(ROOT / "python/tools/aot/live_programs/__init__.py", lp_dir / "__init__.py")
    (lp_dir / "glmf.py").write_text("def append_live_work(work, ctx):\n    work.append('glmf')\n")
    (source / "python/tools/aot/run_lp.py").write_text('''
import argparse, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import live_programs
p = argparse.ArgumentParser()
p.add_argument("--output-dir", type=Path, required=True)
p.add_argument("--live-rows", required=True)
a = p.parse_args()
a.output_dir.mkdir(parents=True, exist_ok=True)
nss = live_programs.parse_live_rows_namespaces(a.live_rows)
for ns in nss:
    live_programs.load_namespace(ns)
(a.output_dir / "out.txt").write_text(",".join(nss))
''')
    build = tmp_path / "build"
    build.mkdir()
    store = tmp_path / "store"
    stats = tmp_path / "stats.jsonl"
    out = build / "out"

    _, (ev1, _), _ = _run_cached(
        source, build, store, stats, "python/tools/aot/run_lp.py",
        "--output-dir", str(out), "--live-rows", "glmf",
    )
    assert ev1 == "miss"

    # Adding a brand-new sibling namespace must NOT bust an explicit --live-rows glmf invocation!
    (lp_dir / "brand_new_fam.py").write_text("def append_live_work(work, ctx):\n    work.append('new')\n")
    shutil.rmtree(out)
    _, (ev2, _), _ = _run_cached(
        source, build, store, stats, "python/tools/aot/run_lp.py",
        "--output-dir", str(out), "--live-rows", "glmf",
    )
    assert ev2 == "hit"

    # While --live-rows all DOES discover brand_new_fam!
    shutil.rmtree(out)
    _, (ev3, _), _ = _run_cached(
        source, build, store, stats, "python/tools/aot/run_lp.py",
        "--output-dir", str(out), "--live-rows", "all",
    )
    assert ev3 == "miss"
    assert (out / "out.txt").read_text() == "brand_new_fam,glmf"


def test_native_key_files_excludes_non_native_trees_and_scripts():
    spec = importlib.util.spec_from_file_location("native_key_files", ROOT / "scripts/build/native-key-files.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    keyed = set(mod.keyed_files(ROOT))
    # True native build inputs are present.
    for required in (
        "native/CMakeLists.txt",
        "native/cmake/families/deepseek_v41/v41_selection.cmake",
        "native/families/deepseek_v41/src/v41_selection.cc",
        "python/tools/aot/export_b12x_v41_selection_aot.py",
        "python/tools/aot/export_b12x_dsv4_aot.py",
        "python/tools/lib/_pinned_sparkinfer.py",
        "python/tools/lib/mxfp4_layouts.py",
        "scripts/build/build-wip-artifacts.sh",
        "scripts/build/mxfp4-layouts.json",
        "rust/crates/cuteafd-core/src/concurrency.rs",
    ):
        assert required in keyed, required
    # Unrelated python trees, release/placement/install scripts, and cache plumbing are absent.
    for excluded in (
        "scripts/build/stage-release-source.sh",
        "scripts/build/placement-jobs.json",
        "scripts/build/placement-sources.json",
        "scripts/build/install-nsys.sh",
        "scripts/build/export-cache.py",
        "python/tools/lib/_export_cache.py",
        "python/tools/lib/allocatable_memory.py",
        "python/tools/lib/deepseek_v4_benchmark.py",
    ):
        assert excluded not in keyed, excluded
    assert not any(p.startswith(("python/reference/", "python/tools/qualify/", "python/tools/hf/")) for p in keyed)


def _eval_wip_native_key(source_dir: Path, role: str, env_overrides: dict[str, str]) -> str:
    """Invoke the real wip_native_key() function from scripts/build/build-wip-artifacts.sh."""
    script_text = (source_dir / "scripts/build/build-wip-artifacts.sh").read_text()
    m = re.search(r"(_wip_sorted_tokens\(\) \{.*?\n\})\nif \[\[ \"\$phase\" == export \]\]; then", script_text, re.S)
    assert m is not None, "could not extract wip_native_key() from build-wip-artifacts.sh"
    fn_block = m.group(1)
    harness = f"""
set -euo pipefail
source_dir={json.dumps(str(source_dir))}
role={json.dumps(role)}
cuda_arch=$([[ "$role" == coordinator ]] && echo 120 || echo 121)
coordinator_aot=$([[ "$role" == coordinator ]] && echo ON || echo OFF)
xgrammar=$([[ "$role" == coordinator ]] && echo ON || echo OFF)
spark_tp_roles="${{CUTEAFD_WIP_SPARK_TP_ROLES:-}}"
expert_families="${{CUTEAFD_WIP_EXPERT_FAMILIES:-}}"
v41_aot="${{CUTEAFD_WIP_V41_AOT:-OFF}}"
v41_expert_aot=OFF
if [[ "$v41_aot" == ON || -n "${{spark_tp_roles:-}}" || ";$expert_families;" =~ \\;dsv4[fp]:(spark|spark_tp[2-8]|rtx_backbone|rtx_tp2)\\; ]]; then
  v41_expert_aot=ON
fi
v41_coordinator_aot=OFF
[[ "$role" != coordinator || "$v41_aot" != ON ]] || v41_coordinator_aot=ON
vision_attention_aot="${{CUTEAFD_WIP_VISION_ATTENTION_AOT:-OFF}}"
bf16_families="${{CUTEAFD_WIP_FP8_MOE_BF16_FAMILIES:-}}"
exl3_aot="${{CUTEAFD_WIP_EXL3_AOT:-ON}}"
nvfp4_aot="${{CUTEAFD_WIP_NVFP4_AOT:-ON}}"
audio_aot="${{CUTEAFD_WIP_AUDIO_AOT:-OFF}}"
v41_nvfp4_aot=OFF
[[ "$nvfp4_aot" != ON || "$v41_aot" != ON ]] || v41_nvfp4_aot=ON
live_row_families="${{CUTEAFD_WIP_LIVE_ROW_FAMILIES-glmf,minimax,dsv4,glm,glm54,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo}}"
live_row_families="${{live_row_families//,/;}}"
lfm3_aot="${{CUTEAFD_WIP_LFM3_AOT:-OFF}}"
ergo_aot="${{CUTEAFD_WIP_ERGO_AOT:-OFF}}"
qwen4_moe_aot="${{CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}}"
qwen4_moe_head_split_aot="${{CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT:-OFF}}"
fitq_dense_codes="${{CUTEAFD_WIP_FITQ_DENSE_CODES:-}}"
fitq_ragged="${{CUTEAFD_WIP_FITQ_RAGGED:-}}"
fitq_ragged="${{fitq_ragged//,/;}}"
fitq_a8_decode="${{CUTEAFD_WIP_FITQ_A8_DECODE-qwen4moe}}"
host_isas=(x86-64-v4)
source "$source_dir/scripts/build/wip-native-store.sh"
{fn_block}
wip_native_key
"""
    # Only what the harness reads (#846): bash, sha256sum and python3 on PATH, a HOME, a fixed
    # locale and the fake dev image ID; every key input beyond that comes from env_overrides.
    env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "LANG": "C.UTF-8",
           "CUTEAFD_WIP_DEV_IMAGE_ID": "sha256:" + "a" * 64, **env_overrides}
    res = subprocess.run(["bash", "-c", harness], env=env, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def test_wip_native_key_narrowing_and_scope_bundle_soundness(tmp_path):
    # Minimal synthetic checkout mirroring the real repo layout for wip_native_key()
    src = tmp_path / "repo"
    for rel in (
        "scripts/build/build-wip-artifacts.sh",
        "scripts/build/wip-native-store.sh",
        "scripts/build/native-key-files.py",
        "scripts/build/kernel-input-rules.json",
        "scripts/build/host-isa.sh",
        "scripts/build/mxfp4-layouts.json",
        "scripts/build/package-qwen4moe-program-kit.py",
        "scripts/build/prepare-xgrammar-unicode.py",
        "scripts/build/spark-package-ranges.json",
        "scripts/build/vision-owner-registry.py",
        "scripts/build/write-v41-expert-tp-manifest.py",
        "rust/crates/cuteafd-core/src/concurrency.rs",
        "rust/crates/cuteafd-core/src/dspark_verify.rs",
        "rust/crates/cuteafd-core/src/serving_capacity.rs",
        "third_party/sparkinfer.lock.json",
        "third_party/xgrammar.lock.json",
        "third_party/transformers.lock.json",
        "third_party/gptqmodel.lock.json",
    ):
        dst = src / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    (src / "native").mkdir()
    (src / "native/CMakeLists.txt").write_text("# native\n")
    (src / "python/tools/aot").mkdir(parents=True)
    (src / "python/tools/aot/exporter.py").write_text("X = 1\n")
    (src / "python/tools/lib").mkdir(parents=True)
    (src / "python/tools/lib/helper.py").write_text("H = 1\n")
    (src / "python/reference").mkdir(parents=True)
    (src / "python/reference/ref.py").write_text("R = 1\n")
    (src / "python/tools/qualify").mkdir(parents=True)
    (src / "python/tools/qualify/q.py").write_text("Q = 1\n")
    (src / "scripts/build/stage-release-source.sh").write_text("echo 1\n")

    small_env = {"CUTEAFD_WIP_GLMF_AOT": "ON", "CUTEAFD_WIP_EXPERT_FAMILIES": "glmf:fp8"}
    full_env = {
        "CUTEAFD_WIP_GLMF_AOT": "ON",
        "CUTEAFD_WIP_MIMO_AOT": "ON",
        "CUTEAFD_WIP_EXPERT_FAMILIES": "glmf:fp8;mimo:fp8",
    }
    v41 = {"CUTEAFD_WIP_V41_AOT": "ON", "CUTEAFD_WIP_EXPERT_FAMILIES": "v41:exl3-k2p53-mul1"}
    mul1 = "CUTEAFD_WIP_V41_MUL1_A8_DECODE"
    for role in ("coordinator", "expert"):
        default = _eval_wip_native_key(src, role, v41)
        assert default == _eval_wip_native_key(src, role, {**v41, mul1: "OFF"})
        enabled = _eval_wip_native_key(src, role, {**v41, mul1: "ON"})
        fitq_only = _eval_wip_native_key(src, role, {**v41, "CUTEAFD_WIP_FITQ_A8_DECODE": "v41_fitq"})
        assert len({default, enabled, fitq_only}) == 3

    ernie = {"CUTEAFD_WIP_EXPERT_FAMILIES": "ernie55f:exl3-k45-mul1"}
    persistent = "CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE"
    for role in ("coordinator", "expert"):
        default = _eval_wip_native_key(src, role, ernie)
        assert default == _eval_wip_native_key(src, role, {**ernie, persistent: "OFF"})
        enabled = _eval_wip_native_key(src, role, {**ernie, persistent: "ON"})
        assert (enabled != default) == (role == "coordinator")

    moe = {"CUTEAFD_WIP_QWEN4_MOE_AOT": "ON"}
    heads = "CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT"
    for role in ("coordinator", "expert"):
        default = _eval_wip_native_key(src, role, moe)
        assert default == _eval_wip_native_key(src, role, {**moe, heads: "OFF"})
        enabled = _eval_wip_native_key(src, role, {**moe, heads: "ON"})
        assert (enabled != default) == (role == "coordinator")

    nano = {"CUTEAFD_WIP_EXPERT_FAMILIES": "nemochonk_nano:mxfp4"}
    normal = _eval_wip_native_key(src, "expert", nano)
    assert normal == _eval_wip_native_key(src, "expert", {**nano, "CUTEAFD_WIP_NANO_REPLY": "OFF"})
    assert normal != _eval_wip_native_key(src, "expert", {**nano, "CUTEAFD_WIP_NANO_REPLY": "ON"})
    ergo = {"CUTEAFD_WIP_ERGO_AOT": "ON"}
    normal = _eval_wip_native_key(src, "coordinator", ergo)
    assert normal == _eval_wip_native_key(src, "coordinator", {**ergo, "CUTEAFD_WIP_ERGO_BMS": "OFF"})
    assert normal != _eval_wip_native_key(src, "coordinator", {**ergo, "CUTEAFD_WIP_ERGO_BMS": "ON"})

    glmf_codes = lambda role, codes: _eval_wip_native_key(src, role, {**small_env, "CUTEAFD_WIP_FITQ_DENSE_CODES": codes})
    assert glmf_codes("coordinator", "") == _eval_wip_native_key(src, "coordinator", small_env)
    assert glmf_codes("coordinator", "fq5p5;fq4") == glmf_codes("coordinator", "fq4;fq5p5")
    assert len({glmf_codes("coordinator", codes) for codes in ("", "fq4", "fq5p5", "fq4;fq5p5")}) == 4
    assert glmf_codes("expert", "fq5p5") == glmf_codes("expert", "")

    spark = {"CUTEAFD_WIP_EXPERT_FAMILIES": "qwen4moe:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"}
    default = _eval_wip_native_key(src, "expert", spark)
    assert default == _eval_wip_native_key(src, "expert", {**spark, "CUTEAFD_WIP_FITQ_A8_DECODE": "qwen4moe"})
    assert default != _eval_wip_native_key(src, "expert", {**spark, "CUTEAFD_WIP_FITQ_A8_DECODE": ""})

    nc_coord = {"CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES": "nemochonk_flash:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"}
    nc_base = _eval_wip_native_key(src, "coordinator", nc_coord)
    assert nc_base == _eval_wip_native_key(src, "coordinator", {**nc_coord, "CUTEAFD_WIP_FITQ_RAGGED": ""})
    assert nc_base != _eval_wip_native_key(src, "coordinator", {**nc_coord, "CUTEAFD_WIP_FITQ_RAGGED": "nemochonk_flash"})

    key_small_1 = _eval_wip_native_key(src, "coordinator", small_env)
    key_full_1 = _eval_wip_native_key(src, "coordinator", full_env)
    assert key_small_1 != key_full_1

    # Non-native env vars, explicit =OFF vs unset, and inactive family knobs must NOT change key!
    key_small_noisy = _eval_wip_native_key(src, "coordinator", {
        **small_env,
        "CUTEAFD_WIP_COORDINATOR_MEMORY_LIMIT": "34g",
        "CUTEAFD_WIP_PAIR_FROM_SLOT": "1",
        "CUTEAFD_WIP_PHASE_APPEND": "1",
        "CUTEAFD_WIP_NATIVE_KEEP": "32",
        "CUTEAFD_WIP_GLM_AOT": "OFF",
        "CUTEAFD_WIP_MIMO_AOT": "OFF",
        "CUTEAFD_WIP_MIMO_GEOMETRIES": "mimop,mimof",  # MIMO is OFF -> ignored
        "CUTEAFD_WIP_LIVE_ROW_FAMILIES": "glmf",       # only glmf is active -> same effective live_rows
    })
    assert key_small_noisy == key_small_1

    # Reordered expert_families gives the exact same bundle key!
    key_full_reordered = _eval_wip_native_key(src, "coordinator", {
        **full_env,
        "CUTEAFD_WIP_EXPERT_FAMILIES": "mimo:fp8;glmf:fp8",
    })
    assert key_full_reordered == key_full_1

    # Unrelated files and locks (reference, qualify, release script, transformers/gptqmodel locks) must NOT change key!
    (src / "python/reference/ref.py").write_text("R = 2\n")
    (src / "python/tools/qualify/q.py").write_text("Q = 2\n")
    (src / "scripts/build/stage-release-source.sh").write_text("echo 2\n")
    (src / "third_party/transformers.lock.json").write_text('{"rev": "changed"}\n')
    (src / "third_party/gptqmodel.lock.json").write_text('{"rev": "changed"}\n')
    assert _eval_wip_native_key(src, "coordinator", small_env) == key_small_1

    # On expert role: xgrammar.lock.json and coordinator-only flags must NOT change key!
    key_exp_1 = _eval_wip_native_key(src, "expert", {"CUTEAFD_WIP_EXPERT_FAMILIES": "glmf:fp8"})
    (src / "third_party/xgrammar.lock.json").write_text('{"rev": "xgrammar-changed"}\n')
    key_exp_2 = _eval_wip_native_key(src, "expert", {
        "CUTEAFD_WIP_EXPERT_FAMILIES": "glmf:fp8",
        "CUTEAFD_WIP_GLMF_AOT": "ON",
        "CUTEAFD_WIP_LIVE_ROW_FAMILIES": "off",
    })
    assert key_exp_2 == key_exp_1
    # Whereas on coordinator role (xgrammar=ON), changing xgrammar.lock.json MUST change key!
    assert _eval_wip_native_key(src, "coordinator", small_env) != key_small_1

    # Real codegen env override MUST change key!
    key_exp_override = _eval_wip_native_key(src, "expert", {
        "CUTEAFD_WIP_EXPERT_FAMILIES": "glmf:fp8",
        "CUTEAFD_EXL3_ROUTE_BLOCKS": "16=64",
    })
    assert key_exp_override != key_exp_1

    # End-to-end bundle switch small -> full -> small using wip-native-store.sh:
    # restoring small after full deletes full-only files and yields byte-identical output!
    store = tmp_path / "native-store"
    out = tmp_path / "slot-out"
    restore_script = f"""
set -euo pipefail
source {json.dumps(str(src / "scripts/build/wip-native-store.sh"))}
store={json.dumps(str(store))}
out={json.dumps(str(out))}
role=coordinator
host_isas=(x86-64-v4)
v41_coordinator_aot=OFF
v41_nvfp4_aot=OFF
exl3_aot=OFF
bf16_families=""
qwen4_moe_aot=OFF
native_items=(libcuteafd_native.so libcuteafd_kernels.so lib-variants PROGRAMS.json V41_EXPERT_AOT.json V41_EXPERT_TP_AOT.json V41_FP8_AOT.json V41_EXPERT_WORKSPACES exl3 fp8)

publish() {{
  local key="$1"
  local entry="$store/coordinator-120/$key"
  mkdir -p "$entry/output"
  for item in "${{native_items[@]}}"; do
    [[ ! -e "$out/$item" ]] || cp -a "$out/$item" "$entry/output/"
  done
  (cd "$entry/output" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >../NATIVE_SHA256SUMS)
  printf '%s\\n' "$key" >"$entry/COMPLETE"
}}

restore() {{
  local key="$1" req="$2"
  local entry="$store/coordinator-120/$key"
  wip_native_store_valid "$entry" "$req"
  for item in "${{native_items[@]}}"; do rm -rf "${{out:?}}/$item"; done
  cp -a "$entry/output/." "$out/"
}}

# 1. Build & publish small (only fp8-glmf)
expert_families="glmf:fp8"
mkdir -p "$out/lib-variants" "$out/V41_EXPERT_WORKSPACES" "$out/fp8/fp8-glmf"
printf 'small-lib' >"$out/libcuteafd_native.so"
printf 'small-kernels' >"$out/libcuteafd_kernels.so"
printf '{{"programs":["glmf"]}}' >"$out/PROGRAMS.json"
printf '{{}}' >"$out/V41_EXPERT_AOT.json"
printf '{{}}' >"$out/V41_EXPERT_TP_AOT.json"
printf '{{}}' >"$out/V41_FP8_AOT.json"
printf '{{"pkg":"glmf"}}' >"$out/fp8/fp8-glmf/manifest.json"
wip_native_required_items >"$tmp_req_small"
publish {json.dumps(key_small_1)}
cp -a "$out" "$out.small.expected"

# 2. Switch to full (adds fp8-mimo + changes PROGRAMS.json)
expert_families="glmf:fp8;mimo:fp8"
mkdir -p "$out/fp8/fp8-mimo"
printf '{{"programs":["glmf","mimo"]}}' >"$out/PROGRAMS.json"
printf '{{"pkg":"mimo"}}' >"$out/fp8/fp8-mimo/manifest.json"
wip_native_required_items >"$tmp_req_full"
publish {json.dumps(key_full_1)}

# 3. Switch back to small: must restore small cleanly and delete fp8-mimo!
expert_families="glmf:fp8"
restore {json.dumps(key_small_1)} "$tmp_req_small"
"""
    req_env = dict(minimal_env(), tmp_req_small=str(tmp_path / "req.small"), tmp_req_full=str(tmp_path / "req.full"))
    subprocess.run(["bash", "-c", restore_script], env=req_env, check=True)
    assert not (out / "fp8/fp8-mimo").exists()
    assert _tree_hashes(out) == _tree_hashes(tmp_path / "slot-out.small.expected")


def test_live_config_edit_without_and_with_new_expert_preserves_unchanged_jobs(tmp_path, monkeypatch):
    # Verify two-tier live_configs contract:
    # (1) config edit selecting no new expert keeps compiled_hashes identical;
    # (2) adding a new expert updates placement-jobs.json while leaving stage0_inputs
    #     of every existing unchanged job identical (0 redundant re-exports).
    spec = importlib.util.spec_from_file_location("kr_check", ROOT / "scripts/build/kernel-records.py")
    kr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kr)

    src = tmp_path / "repo"
    (src / "scripts/build").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/build/kernel-input-rules.json", src / "scripts/build/kernel-input-rules.json")
    (src / "scripts/build/placement-jobs.json").write_text(
        json.dumps({"all": [["fp8/fp8-glmf", "package_fp8_moe_aot.py", ["--geometry", "glmf"]]]})
    )
    (src / "python/tools/aot").mkdir(parents=True)
    exp = src / "python/tools/aot/package_fp8_moe_aot.py"
    exp.write_text("# fp8 exporter\n")
    (src / "examples/configs").mkdir(parents=True)
    cfg = src / "examples/configs/glmf.config"
    cfg.write_text("MODEL_ID=zai-org/GLM-5.3-Flash\nMAX_CONTEXT=65536\n")

    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "1" * 64)
    monkeypatch.setattr(kr.shutil, "which", lambda name: str(exp) if name == "ptxas" else None)
    monkeypatch.setattr(kr.subprocess, "check_output", lambda *a, **k: "ptxas 13.2\n")
    fake_compiler = type("C", (), {
        "_runtime_toolchain_key": staticmethod(lambda: ("rt",)),
        "_compile_environment_key": staticmethod(lambda: ()),
    })()
    monkeypatch.setitem(sys.modules, "b12x", type("M", (), {})())
    monkeypatch.setitem(sys.modules, "b12x._lib", type("M", (), {"compiler": fake_compiler})())
    monkeypatch.setitem(sys.modules, "b12x._lib.compiler", fake_compiler)

    existing_job = {"exporter": "package_fp8_moe_aot.py", "args": ["--geometry", "glmf"], "sms": 188}
    prior = {
        "stage0_inputs": kr.stage0_inputs(src, existing_job, (12, 0)),
        "source_reads_sha256": {"python/tools/aot/package_fp8_moe_aot.py": kr.digest(exp.read_bytes())},
    }
    assert kr.job_candidates(src, prior, kr.stage0_inputs(src, existing_job, (12, 0))) == []

    # (1) Edit config without adding a new expert
    cfg.write_text("MODEL_ID=zai-org/GLM-5.3-Flash\nMAX_CONTEXT=131072\n")
    assert kr.job_candidates(src, prior, kr.stage0_inputs(src, existing_job, (12, 0))) == []

    # (2) Add a new expert package -> placement-jobs.json updates; existing job STILL replays 100%!
    (src / "scripts/build/placement-jobs.json").write_text(
        json.dumps({"all": [
            ["fp8/fp8-glmf", "package_fp8_moe_aot.py", ["--geometry", "glmf"]],
            ["fp8/fp8-mimo", "package_fp8_moe_aot.py", ["--geometry", "mimo"]],
        ]})
    )
    assert kr.job_candidates(src, prior, kr.stage0_inputs(src, existing_job, (12, 0))) == []


def _load_export_cache_module():
    lib_dir = str(ROOT / "python/tools/lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    import _export_cache as ec
    return ec


def test_r2_finding1_lexical_scope_outer_global_vs_inner_local(tmp_path):
    """Review #2724 Finding 1: inner-scope local bindings must never mask outer-scope global reads."""
    import ast
    ec = _load_export_cache_module()

    # Unit checks across Python lexical scoping rules.
    cases = [
        ("def outer():\n    x = TILE\n    def inner():\n        TILE = 32\n        return TILE\n    return x + inner()\n", True),
        ("def outer():\n    TILE = 32\n    def inner():\n        return TILE\n    return inner()\n", False),
        ("def outer():\n    return [TILE for TILE in TILE]\n", True),
        ("def outer():\n    return [TILE for TILE in range(3)]\n", False),
        ("class C:\n    TILE = 32\n    def m(self):\n        return TILE\n", True),
        ("class C:\n    TILE = TILE + 1\n", True),
        ("def outer(TILE=TILE):\n    return TILE\n", True),
        ("def outer():\n    TILE = 1\n    def inner():\n        global TILE\n        return TILE\n    return inner()\n", True),
    ]
    for code, expect_tile in cases:
        node = ast.parse(code).body[0]
        free_names, dynamic = ec._node_free_globals(node)
        assert not dynamic, code
        assert ("TILE" in free_names) is expect_tile, (code, free_names, expect_tile)

    # End-to-end cached subprocess proof: changing outer TILE invalidates even when inner binds local TILE.
    source = tmp_path / "source"
    _copy_cache_plumbing(source)
    (source / "third_party/sparkinfer/b12x/_lib").mkdir(parents=True)
    (source / "third_party/sparkinfer/b12x/__init__.py").write_text("")
    (source / "third_party/sparkinfer/b12x/_lib/__init__.py").write_text("")
    aot = source / "python/tools/aot"
    aot.mkdir(parents=True)
    driver = aot / "export_scope.py"
    driver.write_text('''
import argparse, contextlib, sys
from pathlib import Path
_ec = sys.modules.get("_export_cache")
TILE = 16

def unrelated():
    return "v1"

def build_kernel():
    outer_tile = TILE
    def inner():
        TILE = 32
        return TILE
    return f"outer={outer_tile}:inner={inner()}"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    pc = _ec.standalone_program_cache(a.output_dir) if _ec else None
    identity = {"exporter": "scope_test", "stem": "k0"}
    reused = pc.lookup(identity) if pc is not None else None
    if reused is None:
        with (pc.scope(recipe=build_kernel) if pc is not None else contextlib.nullcontext()) as scope:
            payload = build_kernel()
            (a.output_dir / "k0.o").write_text(payload)
        if pc is not None:
            pc.store_program(identity, scope, ["k0.o"], {"len": len(payload)})
    if pc is not None:
        pc.report()
        pc.close()

if __name__ == "__main__":
    main()
''')
    build, store, stats = tmp_path / "build", tmp_path / "store", tmp_path / "stats.jsonl"
    build.mkdir()
    out = build / "out"

    _, (ev0, _), prog0 = _run_cached(source, build, store, stats, "python/tools/aot/export_scope.py", "--output-dir", str(out))
    assert ev0 == "miss" and _parse_kv(prog0)["misses"] == "1"
    assert (out / "k0.o").read_text() == "outer=16:inner=32"

    # Unrelated edit still gets 100% program hit.
    driver.write_text(driver.read_text().replace('return "v1"', 'return "v2"'))
    shutil.rmtree(out)
    _, (ev1, _), prog1 = _run_cached(source, build, store, stats, "python/tools/aot/export_scope.py", "--output-dir", str(out))
    assert ev1 == "miss" and _parse_kv(prog1)["hits"] == "1" and _parse_kv(prog1)["misses"] == "0"

    # Editing module-level TILE MUST invalidate and match fresh cold output!
    driver.write_text(driver.read_text().replace("TILE = 16", "TILE = 64"))
    shutil.rmtree(out)
    _, (ev2, _), prog2 = _run_cached(source, build, store, stats, "python/tools/aot/export_scope.py", "--output-dir", str(out))
    assert ev2 == "miss" and _parse_kv(prog2)["hits"] == "0" and _parse_kv(prog2)["misses"] == "1"
    assert (out / "k0.o").read_text() == "outer=64:inner=32"


@pytest.mark.parametrize("mutation", [
    "class_attr",
    "base_class_attr",
    "base_class_swap",
    "class_decorator",
    "post_class_attr_assign",
    "imported_base_file",
])
def test_r2_finding2_driver_class_mro_attributes_bases_decorators(tmp_path, mutation):
    """Review #2724 Finding 2: AOT-driver classes & MRO attributes/bases/decorators invalidate cleanly."""
    source = tmp_path / "source"
    _copy_cache_plumbing(source)
    (source / "third_party/sparkinfer/b12x/_lib").mkdir(parents=True)
    (source / "third_party/sparkinfer/b12x/__init__.py").write_text("")
    (source / "third_party/sparkinfer/b12x/_lib/__init__.py").write_text("")
    aot = source / "python/tools/aot"
    aot.mkdir(parents=True)
    ext_base = aot / "ext_base.py"
    ext_base.write_text("class ImportedBase:\n    IMP = 100\n")
    driver = aot / "export_cls.py"
    driver.write_text('''
import argparse, contextlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ext_base import ImportedBase
_ec = sys.modules.get("_export_cache")

def unrelated():
    return "u1"

def attach_tag(cls):
    cls.TAG = "dec_v1"
    return cls

class BaseLauncher(ImportedBase):
    BASE_SCALE = 2

class AltBaseLauncher(ImportedBase):
    BASE_SCALE = 99

@attach_tag
class MyLauncher(BaseLauncher):
    TILE = 16
    def run(self):
        return f"tile={self.TILE}:base={self.BASE_SCALE}:tag={self.TAG}:extra={self.EXTRA}:imp={self.IMP}"

MyLauncher.EXTRA = 7

def launch_recipe():
    return MyLauncher().run()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    pc = _ec.standalone_program_cache(a.output_dir) if _ec else None
    # Program 1: method invoked inside helper; Program 2: pre-instantiated object passed in recipe.
    inst = MyLauncher()
    for name, rec, fn in (("m", launch_recipe, launch_recipe), ("inst", (inst, inst.run), inst.run)):
        identity = {"exporter": "cls_test", "stem": name}
        reused = pc.lookup(identity) if pc is not None else None
        if reused is None:
            with (pc.scope(recipe=rec) if pc is not None else contextlib.nullcontext()) as scope:
                payload = fn()
                (a.output_dir / f"{name}.o").write_text(payload)
            if pc is not None:
                pc.store_program(identity, scope, [f"{name}.o"], {"len": len(payload)})
    if pc is not None:
        pc.report()
        pc.close()

if __name__ == "__main__":
    main()
''')
    build, store, stats = tmp_path / "build", tmp_path / "store", tmp_path / "stats.jsonl"
    build.mkdir()
    warm_out, cold_out = build / "warm", build / "cold"

    _, (ev0, _), prog0 = _run_cached(source, build, store, stats, "python/tools/aot/export_cls.py", "--output-dir", str(warm_out))
    assert ev0 == "miss" and _parse_kv(prog0)["misses"] == "2"

    # Unrelated edit -> 2/2 program hits.
    driver.write_text(driver.read_text().replace('return "u1"', 'return "u2"'))
    shutil.rmtree(warm_out)
    _, (_, _), prog_hit = _run_cached(source, build, store, stats, "python/tools/aot/export_cls.py", "--output-dir", str(warm_out))
    assert _parse_kv(prog_hit)["hits"] == "2" and _parse_kv(prog_hit)["misses"] == "0"

    # Apply the target class/MRO/decorator mutation.
    if mutation == "class_attr":
        driver.write_text(driver.read_text().replace("TILE = 16", "TILE = 32"))
    elif mutation == "base_class_attr":
        driver.write_text(driver.read_text().replace("BASE_SCALE = 2", "BASE_SCALE = 5"))
    elif mutation == "base_class_swap":
        driver.write_text(driver.read_text().replace("class MyLauncher(BaseLauncher):", "class MyLauncher(AltBaseLauncher):"))
    elif mutation == "class_decorator":
        driver.write_text(driver.read_text().replace('cls.TAG = "dec_v1"', 'cls.TAG = "dec_v2"'))
    elif mutation == "post_class_attr_assign":
        driver.write_text(driver.read_text().replace("MyLauncher.EXTRA = 7", "MyLauncher.EXTRA = 42"))
    elif mutation == "imported_base_file":
        ext_base.write_text("class ImportedBase:\n    IMP = 200\n")
    else:
        raise AssertionError(mutation)

    shutil.rmtree(warm_out)
    _, (ev_warm, _), prog_warm = _run_cached(source, build, store, stats, "python/tools/aot/export_cls.py", "--output-dir", str(warm_out))
    assert ev_warm == "miss"
    kv = _parse_kv(prog_warm)
    assert kv["hits"] == "0" and kv["misses"] == "2", (mutation, kv)

    _, _, _ = _run_cached(source, build, tmp_path / "cold-store", tmp_path / "cold.jsonl",
                          "python/tools/aot/export_cls.py", "--output-dir", str(cold_out))
    assert _tree_hashes(warm_out) == _tree_hashes(cold_out)


@pytest.mark.parametrize("exporter_case", [
    "audio_eps",
    "audio_align",
    "vision_scale",
    "vision_align",
    "v41_fp8_amax_floor",
    "v41_fp8_hc_project_split_k",
    "v41_fp8_hc_lagged_max_rows",
    "fp8_moe_route_and_abi",
    "exl3_compile_body",
    "inline_scope_no_recipe_caller_capture",
    "inline_scope_class_recipe_caller_capture",
])
def test_r2_finding3_inline_compile_literals_all_exporters_and_caller_frame(tmp_path, exporter_case):
    """Review #2724 Finding 3: inline compile literals in audio/vision/v41_fp8/fp8_moe/exl3 and caller-frame fallback."""
    ec = _load_export_cache_module()

    if exporter_case in ("inline_scope_no_recipe_caller_capture", "inline_scope_class_recipe_caller_capture"):
        source = tmp_path / "source"
        _copy_cache_plumbing(source)
        (source / "third_party/sparkinfer/b12x/_lib").mkdir(parents=True)
        (source / "third_party/sparkinfer/b12x/__init__.py").write_text("")
        (source / "third_party/sparkinfer/b12x/_lib/__init__.py").write_text("")
        aot = source / "python/tools/aot"
        aot.mkdir(parents=True)
        recipe_arg = "" if exporter_case == "inline_scope_no_recipe_caller_capture" else "recipe=DummyLaunch"
        driver = aot / "export_inline.py"
        driver.write_text(f'''
import argparse, contextlib, sys
from pathlib import Path
_ec = sys.modules.get("_export_cache")

class DummyLaunch:
    def run(self, eps):
        return f"eps={{eps}}"

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    pc = _ec.standalone_program_cache(a.output_dir) if _ec else None
    identity = {{"exporter": "inline_test", "stem": "k0"}}
    reused = pc.lookup(identity) if pc is not None else None
    if reused is None:
        with (pc.scope({recipe_arg}) if pc is not None else contextlib.nullcontext()) as scope:
            payload = DummyLaunch().run(1e-5)
            (a.output_dir / "k0.o").write_text(payload)
        if pc is not None:
            pc.store_program(identity, scope, ["k0.o"], {{"len": len(payload)}})
    if pc is not None:
        pc.report()
        pc.close()

if __name__ == "__main__":
    main()
''')
        build, store, stats = tmp_path / "build", tmp_path / "store", tmp_path / "stats.jsonl"
        build.mkdir()
        out = build / "out"
        _, _, prog0 = _run_cached(source, build, store, stats, "python/tools/aot/export_inline.py", "--output-dir", str(out))
        assert _parse_kv(prog0)["misses"] == "1" and (out / "k0.o").read_text() == "eps=1e-05"

        # Editing inline literal inside already-running main() MUST miss & recompile!
        driver.write_text(driver.read_text().replace("1e-5", "1e-6"))
        shutil.rmtree(out)
        _, _, prog1 = _run_cached(source, build, store, stats, "python/tools/aot/export_inline.py", "--output-dir", str(out))
        assert _parse_kv(prog1)["hits"] == "0" and _parse_kv(prog1)["misses"] == "1"
        assert (out / "k0.o").read_text() == "eps=1e-06"
        return

    # Real exporter source-level + ProgramCache pydef invalidation checks for all 5 exporters.
    case_map = {
        "audio_eps": (
            "python/tools/aot/export_b12x_audio_aot.py",
            "_compile_legacy_audio_program",
            "cutlass.Float32(1e-5)",
            "cutlass.Float32(1e-6)",
            "audio_identity.h",
            "audio_identity_alt.h",
        ),
        "audio_align": (
            "python/tools/aot/export_b12x_audio_aot.py",
            "_compile_legacy_audio_program",
            "assumed_align=4",
            "assumed_align=16",
            "audio_identity.h",
            "audio_identity_alt.h",
        ),
        "vision_scale": (
            "python/tools/aot/export_b12x_vision_aot.py",
            "_compile_legacy_vision_attention",
            "cutlass.Float32(1.0)",
            "cutlass.Float32(2.0)",
            "vision_attention_d",
            "vision_attention_alt_d",
        ),
        "vision_align": (
            "python/tools/aot/export_b12x_vision_aot.py",
            "_compile_legacy_vision_attention",
            "assumed_align=16",
            "assumed_align=8",
            "vision_attention_d",
            "vision_attention_alt_d",
        ),
        "v41_fp8_amax_floor": (
            "python/tools/aot/export_b12x_v41_fp8_aot.py",
            "_compile_v41_fp8_variant",
            "amax_floor=1e-4",
            "amax_floor=1e-3",
            "v41_fp8_variants.h",
            "v41_fp8_variants_alt.h",
        ),
        "v41_fp8_hc_project_split_k": (
            "python/tools/aot/export_b12x_v41_fp8_aot.py",
            "_compile_v41_hc_project",
            "'split_k': 8",
            "'split_k': 4",
            "v41_fp8_variants.h",
            "v41_fp8_variants_alt.h",
        ),
        "v41_fp8_hc_lagged_max_rows": (
            "python/tools/aot/export_b12x_v41_fp8_aot.py",
            "_compile_v41_hc_lagged",
            "'max_rows': 256",
            "'max_rows': 512",
            "v41_fp8_variants.h",
            "v41_fp8_variants_alt.h",
        ),
        "fp8_moe_route_and_abi": (
            "python/tools/aot/package_fp8_moe_aot.py",
            "_compile_fp8_moe_program",
            'route="stream" if segmented else "auto"',
            'route="decode" if segmented else "auto"',
            "offline FP8 MoE packaging initialized CUDA",
            "offline FP8 MoE packaging initialized CUDA!",
        ),
        "exl3_compile_body": (
            "python/tools/aot/package_exl3_aot.py",
            "_compile_exl3_variant",
            "unexpected optional EXL3 header sum",
            "unexpected optional EXL3 header sum!",
            "EXL3 worker initialized CUDA during CPU export",
            "EXL3 worker initialized CUDA during CPU export!",
        ),
    }
    rel, sym, old_lit, new_lit, unr_old, unr_new = case_map[exporter_case]

    source = tmp_path / "source"
    _copy_cache_plumbing(source)
    (source / "third_party/sparkinfer/b12x/_lib").mkdir(parents=True)
    (source / "third_party/sparkinfer/b12x/__init__.py").write_text("")
    (source / "third_party/sparkinfer/b12x/_lib/__init__.py").write_text("")
    dst = source / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    src_text = (ROOT / rel).read_text()
    assert f"recipe={sym}" in src_text or f", {sym})" in src_text, (rel, sym)
    assert old_lit in src_text, (rel, old_lit)
    dst.write_text(src_text)

    # Verify the tracked recipe symbol resolves cleanly (not falling back to whole-file) AND
    # that editing an unrelated function keeps pydef identical while editing the inline literal invalidates!
    roots = ec.Roots(source, tmp_path / "build")
    ex = ec.Executed(roots)
    try:
        resolved_defs, _ = ex._resolve_driver_defs(str(dst.resolve()), {(sym, sym)}, {})
        assert resolved_defs is not None and sym in resolved_defs, (rel, sym, resolved_defs)
    finally:
        ex.close()

    check_key = f"pydef|src:{rel}|{sym}"
    d_base = ec.evaluate(roots, check_key)
    assert d_base is not None

    # Unrelated edit in the same exporter file leaves the tracked recipe pydef unchanged.
    assert unr_old in src_text
    dst.write_text(src_text.replace(unr_old, unr_new, 1))
    assert ec.evaluate(roots, check_key) == d_base

    if exporter_case == "exl3_compile_body":
        # The compute-target check moved to a separately tracked helper.
        helper_key = f"pydef|src:{rel}|_export_variant"
        helper_base = ec.evaluate(roots, helper_key)
        assert helper_base is not None
        literal = "EXL3 worker exported the wrong compute target"
        assert src_text.count(literal) == 1
        dst.write_text(src_text.replace(literal, literal + "!"))
        assert ec.evaluate(roots, check_key) == d_base
        helper_mut = ec.evaluate(roots, helper_key)
        assert helper_mut is not None and helper_mut != helper_base

    # Editing the inline compile literal MUST change the tracked recipe pydef!
    dst.write_text(src_text.replace(old_lit, new_lit, 1))
    d_mut = ec.evaluate(roots, check_key)
    assert d_mut is not None and d_mut != d_base


def test_r2_finding4_exl3_linker_inputs_invalidate_cache_and_scan_temp(tmp_path, monkeypatch, export_source_root):
    """Review #2724 Finding 4: EXL3 .so cache identity keys cuda_include/cuda_libdir/cuda_driver/cxx/runtime."""
    ec = _load_export_cache_module()
    aot_dir = str(ROOT / "python/tools/aot")
    if aot_dir not in sys.path:
        sys.path.insert(0, aot_dir)
    import package_exl3_aot as exl3

    # Create isolated fake linker inputs (two CUDA include dirs, two libdirs, two drivers, symlinks).
    inc_a = tmp_path / "cuda_a/include"
    inc_b = tmp_path / "cuda_b/include"
    lib_a = tmp_path / "cuda_a/lib64"
    lib_b = tmp_path / "cuda_b/lib64"
    for d in (inc_a, inc_b, lib_a, lib_b):
        d.mkdir(parents=True)
    cudart_a = lib_a / "libcudart.so"
    cudart_a.write_bytes(b"cudart-a-v1")
    cuda_rt_h = inc_a / "cuda_runtime.h"
    cuda_rt_h.write_text("#define CUDART_VER 1\n")
    inc_link = tmp_path / "cuda_inc_link"
    inc_link.symlink_to(inc_a)
    drv_a = tmp_path / "cuda_a/libcuda.so"
    drv_b = tmp_path / "cuda_b/libcuda.so"
    drv_a.write_bytes(b"driver-a")
    drv_b.write_bytes(b"driver-b")
    rt_a = tmp_path / "rt_a/libcute_dsl_runtime.so"
    rt_a.parent.mkdir(parents=True)
    rt_a.write_bytes(b"runtime-a")
    cxx_a = tmp_path / "bin/c++"
    cxx_a.parent.mkdir(parents=True)
    cxx_a.write_bytes(b"#!/bin/sh\n")

    class Args:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    base_args = Args(
        bits=[4, 5], cxx=cxx_a, runtime=rt_a,
        cuda_include=inc_link, cuda_libdir=lib_a, cuda_driver=drv_a,
    )

    build = tmp_path / "build"
    store_dir = tmp_path / "store"
    seed_out = build / "seed"
    target_out = build / "target"
    seed_out.mkdir(parents=True)
    target_out.mkdir(parents=True)

    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(store_dir))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    recorder = ec.Recorder(ec.Roots(export_source_root, build))
    recorder.active = True
    monkeypatch.setattr(ec, "ACTIVE", recorder)

    seed_pc = ec.ProgramCache(seed_out)
    look_pc = ec.ProgramCache(target_out)
    try:
        seed_pc.start()
        look_pc.start()
        (seed_out / "libcuteafd_exl3.so").write_bytes(b"linked-so-a")
        (seed_out / "trellis_lut.bin").write_bytes(b"lut-a")

        def make_id(a):
            return exl3._exl3_variant_cache_identity(a, (12, 0), 256, 64, 1, 8, "bf16", {}, ec)

        id0 = make_id(base_args)
        assert id0["cuda_include"] == str(inc_a.resolve())
        assert id0["cuda_libdir"] == str(lib_a.resolve())
        assert id0["cuda_driver"] == str(drv_a.resolve())
        assert id0["cuda_driver_sha256"] == ec.file_digest(drv_a)

        seed_pc.store_program(id0, ec.Scope(), ["libcuteafd_exl3.so", "trellis_lut.bin"], {"ok": True})
        assert look_pc.lookup(make_id(base_args)) == {"ok": True}

        # Changing cuda_include path -> MISS.
        assert look_pc.lookup(make_id(Args(**{**base_args.__dict__, "cuda_include": inc_b}))) is None
        # Repointing cuda_include symlink -> MISS.
        inc_link.unlink()
        inc_link.symlink_to(inc_b)
        assert look_pc.lookup(make_id(base_args)) is None
        inc_link.unlink()
        inc_link.symlink_to(inc_a)
        assert look_pc.lookup(make_id(base_args)) == {"ok": True}

        # Changing cuda_libdir -> MISS.
        assert look_pc.lookup(make_id(Args(**{**base_args.__dict__, "cuda_libdir": lib_b}))) is None
        # Changing cuda_driver path -> MISS.
        assert look_pc.lookup(make_id(Args(**{**base_args.__dict__, "cuda_driver": drv_b}))) is None
        # In-place mutation of cuda_driver content -> MISS!
        drv_a.write_bytes(b"driver-a-mutated-contents")
        assert look_pc.lookup(make_id(base_args)) is None
        drv_a.write_bytes(b"driver-a")
        assert look_pc.lookup(make_id(base_args)) == {"ok": True}

        # In-place mutation of libcudart.so in cuda_libdir -> MISS! (Review #2726 F1)
        cudart_a.write_bytes(b"cudart-a-v2-replaced-in-place")
        assert look_pc.lookup(make_id(base_args)) is None
        cudart_a.write_bytes(b"cudart-a-v1")
        assert look_pc.lookup(make_id(base_args)) == {"ok": True}

        # In-place mutation of cuda_runtime.h and transitive crt/ header in cuda_include -> MISS! (Review #2727 F1)
        cuda_rt_h.write_text("#define CUDART_VER 2\n")
        assert look_pc.lookup(make_id(base_args)) is None
        cuda_rt_h.write_text("#define CUDART_VER 1\n")
        assert look_pc.lookup(make_id(base_args)) == {"ok": True}
        crt_h = inc_a / "crt/host_defines.h"
        crt_h.parent.mkdir(parents=True, exist_ok=True)
        crt_h.write_text("#define HOST_DEF 1\n")
        assert look_pc.lookup(make_id(base_args)) is None
        crt_h.unlink()
        assert look_pc.lookup(make_id(base_args)) == {"ok": True}
        # Unrelated non-header file under cuda_include must not bust the cache (Review #2728 F1).
        readme = inc_a / "README.txt"
        readme.write_text("docs\n")
        assert look_pc.lookup(make_id(base_args)) == {"ok": True}
        readme.unlink()

        # In-place mutation of runtime library content -> MISS!
        rt_a.write_bytes(b"runtime-a-mutated-contents")
        assert look_pc.lookup(make_id(base_args)) is None
        rt_a.write_bytes(b"runtime-a")
        assert look_pc.lookup(make_id(base_args)) == {"ok": True}

        # Review #2726 F2: destructuring attribute/subscript writes under control flow fail closed.
        import ast
        for snippet in (
            "CONFIG = Obj()\nif flag:\n    (CONFIG.field, _) = values\n",
            "CONFIG = {}\nif flag:\n    [_, CONFIG['k']] = values\n",
            "CONFIG = Obj()\nfor CONFIG.field, _ in items:\n    pass\n",
            "CONFIG = Obj()\nwith ctx() as (CONFIG.field, _):\n    pass\n",
        ):
            assert ec._top_level_symbol_nodes(ast.parse(snippet), "CONFIG") is None, snippet
        top_destr = "CONFIG = Obj()\n(CONFIG.field, _) = (1, 2)\n"
        nodes = ec._top_level_symbol_nodes(ast.parse(top_destr), "CONFIG")
        assert nodes is not None and len(nodes) == 2

        # _scan_compiler also fails closed on unowned temp -I/-L search paths.
        rec = ec.Recorder(ec.Roots(export_source_root, build))
        rec._scan_compiler("c++", ["-shared", f"-I{inc_a}", f"-L{lib_a}"])
        assert any("c++-search-path:" in u for u in rec.unknown), rec.unknown
    finally:
        seed_pc.close()
        look_pc.close()


def test_r2_finding5_realiased_import_binding_invalidates_both_paths(tmp_path):
    """Review #2724 Finding 5: re-aliasing imports invalidates both regular and recipe-lambda paths."""
    source = tmp_path / "source"
    _copy_cache_plumbing(source)
    (source / "third_party/sparkinfer/b12x/_lib").mkdir(parents=True)
    (source / "third_party/sparkinfer/b12x/__init__.py").write_text("")
    (source / "third_party/sparkinfer/b12x/_lib/__init__.py").write_text("")
    aot = source / "python/tools/aot"
    aot.mkdir(parents=True)
    (aot / "recipes.py").write_text(
        "def build_a():\n    return 'FROM_A'\n"
        "def build_b():\n    return 'FROM_B'\n"
        "def other_helper():\n    return 'OTHER'\n"
        "def extra_unused():\n    return 'EXTRA'\n"
    )
    driver = aot / "export_alias.py"
    driver.write_text('''
import argparse, contextlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import recipes
from recipes import build_a as build_fn, build_a as build_lam, other_helper
_ec = sys.modules.get("_export_cache")
alias_ref = recipes.build_a

def run_fn():
    return build_fn()

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    pc = _ec.standalone_program_cache(a.output_dir) if _ec else None
    work = [
        ("fn", run_fn),
        ("lam", lambda: build_lam()),
        ("assign", lambda: alias_ref()),
    ]
    for name, thunk in work:
        rec_id = _ec.recipe_identity(thunk) if pc is not None else None
        identity = {"exporter": "alias_test", "stem": name, "recipe": rec_id}
        reused = pc.lookup(identity) if pc is not None else None
        if reused is None:
            with (pc.scope(recipe=thunk) if pc is not None else contextlib.nullcontext()) as scope:
                payload = thunk()
                (a.output_dir / f"{name}.o").write_text(payload)
            if pc is not None:
                pc.store_program(identity, scope, [f"{name}.o"], {"len": len(payload)})
    if pc is not None:
        pc.report()
        pc.close()

if __name__ == "__main__":
    main()
''')
    build, store, stats = tmp_path / "build", tmp_path / "store", tmp_path / "stats.jsonl"
    build.mkdir()
    warm_out, cold_out = build / "warm", build / "cold"

    # Seed cache
    _, _, prog0 = _run_cached(source, build, store, stats, "python/tools/aot/export_alias.py", "--output-dir", str(warm_out))
    assert _parse_kv(prog0)["misses"] == "3"
    assert all((warm_out / f"{k}.o").read_text() == "FROM_A" for k in ("fn", "lam", "assign"))

    # Adding an unrelated name to the same `from recipes import ...` line still gets 3/3 program hits!
    driver.write_text(driver.read_text().replace(
        "from recipes import build_a as build_fn, build_a as build_lam, other_helper",
        "from recipes import build_a as build_fn, build_a as build_lam, other_helper, extra_unused",
    ))
    shutil.rmtree(warm_out)
    _, _, prog_hit = _run_cached(source, build, store, stats, "python/tools/aot/export_alias.py", "--output-dir", str(warm_out))
    assert _parse_kv(prog_hit)["hits"] == "3" and _parse_kv(prog_hit)["misses"] == "0"

    # 1. Re-alias normal function import: build_a as build_fn -> build_b as build_fn (recipes.py untouched!).
    driver.write_text(driver.read_text().replace("build_a as build_fn", "build_b as build_fn"))
    shutil.rmtree(warm_out)
    _, _, prog_fn = _run_cached(source, build, store, stats, "python/tools/aot/export_alias.py", "--output-dir", str(warm_out))
    assert _parse_kv(prog_fn)["hits"] == "2" and _parse_kv(prog_fn)["misses"] == "1"
    assert (warm_out / "fn.o").read_text() == "FROM_B"
    assert (warm_out / "lam.o").read_text() == "FROM_A"
    assert (warm_out / "assign.o").read_text() == "FROM_A"

    # 2. Re-alias recipe-lambda import: build_a as build_lam -> build_b as build_lam (recipes.py untouched!).
    driver.write_text(driver.read_text().replace("build_a as build_lam", "build_b as build_lam"))
    shutil.rmtree(warm_out)
    _, _, prog_lam = _run_cached(source, build, store, stats, "python/tools/aot/export_alias.py", "--output-dir", str(warm_out))
    assert _parse_kv(prog_lam)["hits"] == "2" and _parse_kv(prog_lam)["misses"] == "1"
    assert (warm_out / "lam.o").read_text() == "FROM_B"

    # 3. Re-bind module-level alias assignment used by recipe-lambda: recipes.build_a -> recipes.build_b.
    driver.write_text(driver.read_text().replace("alias_ref = recipes.build_a", "alias_ref = recipes.build_b"))
    shutil.rmtree(warm_out)
    _, _, prog_asgn = _run_cached(source, build, store, stats, "python/tools/aot/export_alias.py", "--output-dir", str(warm_out))
    assert _parse_kv(prog_asgn)["hits"] == "2" and _parse_kv(prog_asgn)["misses"] == "1"
    assert (warm_out / "assign.o").read_text() == "FROM_B"

    # Cold parity check
    _, _, _ = _run_cached(source, build, tmp_path / "cold-store", tmp_path / "cold.jsonl",
                          "python/tools/aot/export_alias.py", "--output-dir", str(cold_out))
    assert _tree_hashes(warm_out) == _tree_hashes(cold_out)


def test_standalone_program_cache_suppressed_across_runpy_and_spawn_children_without_key_pollution(tmp_path):
    """#803: standalone_program_cache_disabled() blocks ProgramCache across runpy (with or without
    init_globals) and spawned multiprocessing children, keeps export-cache.py invocations cacheable
    with zero env-check pollution, and preserves standalone ProgramCache hits."""
    source = tmp_path / "source"
    _copy_cache_plumbing(source)
    (source / "third_party/sparkinfer/b12x/_lib").mkdir(parents=True)
    (source / "third_party/sparkinfer/b12x/__init__.py").write_text("")
    (source / "third_party/sparkinfer/b12x/_lib/__init__.py").write_text("")
    aot = source / "python/tools/aot"
    aot.mkdir(parents=True)

    exporter = aot / "export_standalone_probe.py"
    exporter.write_text('''
import argparse, contextlib, json, sys
from pathlib import Path

_ec = sys.modules.get("_export_cache")

def unrelated():
    return "v1"

def build_kernel():
    return "compiled-payload"

def spawn_probe(output_dir: str) -> dict:
    ec = sys.modules.get("_export_cache")
    pc = ec.standalone_program_cache(Path(output_dir)) if ec else None
    is_none = pc is None
    if pc is not None:
        pc.close()
    return {"ec_loaded": ec is not None, "pc_is_none": is_none}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    pc = _ec.standalone_program_cache(a.output_dir) if _ec else None
    identity = {"exporter": "standalone_probe", "stem": "k0"}
    reused = pc.lookup(identity) if pc is not None else None
    compiled = False
    if reused is None:
        with (pc.scope(recipe=build_kernel) if pc is not None else contextlib.nullcontext()) as scope:
            payload = build_kernel()
            (a.output_dir / "k0.o").write_text(payload)
            compiled = True
        if pc is not None:
            pc.store_program(identity, scope, ["k0.o"], {"len": len(payload)})
    hits = pc.hits if pc is not None else 0
    if pc is not None:
        pc.report()
        pc.close()
    (a.output_dir / "probe.json").write_text(json.dumps({
        "pc_is_none": pc is None, "compiled": compiled, "hits": hits,
    }))

if __name__ == "__main__":
    main()
''')

    launcher = aot / "run_like_placement.py"
    launcher.write_text('''
import argparse, json, multiprocessing, os, runpy, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--exporter", type=Path, required=True)
    a = p.parse_args()
    a.output_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(a.exporter.parents[3])
    sys.path.insert(0, str(a.exporter.parent))
    import export_standalone_probe as probe_mod
    ec = sys.modules.get("_export_cache")
    assert ec is not None
    results = {}
    with ec.standalone_program_cache_disabled():
        # 1. runpy with init_globals (like v41_fp8 / slices)
        out_with = a.output_dir / "with_globals"
        sys.argv = [str(a.exporter), "--output-dir", str(out_with)]
        runpy.run_path(str(a.exporter), run_name="__main__", init_globals={"_program_records": object()})
        results["with_globals"] = json.loads((out_with / "probe.json").read_text())

        # 2. runpy WITHOUT init_globals (like audio / vision)
        out_without = a.output_dir / "without_globals"
        sys.argv = [str(a.exporter), "--output-dir", str(out_without)]
        runpy.run_path(str(a.exporter), run_name="__main__")
        results["without_globals"] = json.loads((out_without / "probe.json").read_text())

        # 3. Spawned multiprocessing child (like package_exl3_aot.compile_variant)
        out_spawn = a.output_dir / "spawn_child"
        out_spawn.mkdir(parents=True, exist_ok=True)
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
            results["spawn_child"] = pool.submit(probe_mod.spawn_probe, str(out_spawn)).result()

    (a.output_dir / "summary.json").write_text(json.dumps(results, sort_keys=True))

if __name__ == "__main__":
    main()
''')

    build, store, stats = tmp_path / "build", tmp_path / "store", tmp_path / "stats.jsonl"
    build.mkdir()
    standalone_out = build / "standalone"
    placement_out = build / "placement"

    # 1. Seed warm ProgramCache via standalone invocation.
    _, (ev0, _), prog0 = _run_cached(
        source, build, store, stats, "python/tools/aot/export_standalone_probe.py", "--output-dir", str(standalone_out),
    )
    assert ev0 == "miss" and _parse_kv(prog0)["misses"] == "1"
    assert json.loads((standalone_out / "probe.json").read_text()) == {
        "pc_is_none": False, "compiled": True, "hits": 0,
    }

    # 2. Run placement-style launcher through export-cache.py with warm ProgramCache present.
    _, (ev_place, detail_place), prog_place = _run_cached(
        source, build, store, stats,
        "python/tools/aot/run_like_placement.py",
        "--output-dir", str(placement_out),
        "--exporter", str(exporter),
    )
    assert ev_place == "miss", detail_place
    assert prog_place == "", f"unexpected ProgramCache report inside placement wrapper: {prog_place}"
    summary = json.loads((placement_out / "summary.json").read_text())
    assert summary["with_globals"] == {"pc_is_none": True, "compiled": True, "hits": 0}
    assert summary["without_globals"] == {"pc_is_none": True, "compiled": True, "hits": 0}
    assert summary["spawn_child"] == {"ec_loaded": True, "pc_is_none": True}

    # Verify DISABLE_STANDALONE_PROGRAM_CACHE_ENV never enters any recorded check set.
    ec = _load_export_cache_module()
    for candidate in (store / "identities").rglob("*.json"):
        recorded = json.loads(candidate.read_text())
        assert f"env|{ec.DISABLE_STANDALONE_PROGRAM_CACHE_ENV}" not in recorded.get("checks", {}), candidate

    # 3. Standalone run after an unrelated edit STILL hits ProgramCache (1/1 hit)!
    exporter.write_text(exporter.read_text().replace('return "v1"', 'return "v2"'))
    shutil.rmtree(standalone_out)
    _, (ev1, _), prog1 = _run_cached(
        source, build, store, stats, "python/tools/aot/export_standalone_probe.py", "--output-dir", str(standalone_out),
    )
    assert ev1 == "miss"
    assert _parse_kv(prog1)["hits"] == "1" and _parse_kv(prog1)["misses"] == "0"
    assert json.loads((standalone_out / "probe.json").read_text()) == {
        "pc_is_none": False, "compiled": False, "hits": 1,
    }


def test_standalone_program_cache_skips_pep562_module_getattr(tmp_path, monkeypatch, export_source_root):
    """standalone_program_cache() reads no module attributes, so PEP 562 __getattr__ never runs."""
    import types

    ec = _load_export_cache_module()
    build = tmp_path / "build"
    out = build / "out"
    out.mkdir(parents=True)
    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(tmp_path / "store"))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    recorder = ec.Recorder(ec.Roots(export_source_root, build))
    recorder.active = True
    monkeypatch.setattr(ec, "ACTIVE", recorder)

    lazy_mod = types.ModuleType("_test_pep562_lazy_module")
    lazy_mod.__file__ = None
    def _boom(name):
        raise AssertionError(f"unexpected PEP 562 __getattr__({name!r})")
    lazy_mod.__getattr__ = _boom
    monkeypatch.setitem(sys.modules, "_test_pep562_lazy_module", lazy_mod)

    pc = ec.standalone_program_cache(out)
    assert pc is not None and pc.enabled
    pc.close()


def test_exl3_compiler_cache_shim_cacheable_and_sound_across_parent_and_spawn_workers(tmp_path):
    """#862: package_exl3_aot._exl3_link_identity + spawn workers with compiler-cache/bin shims.

    Proves:
    1. A kache compiler shim outside build_dir (wip/compiler-cache/bin/<hash>/c++ vs wip/native)
       is cacheable (populates + hits) and shares entries with plain --cxx and other shim dirs.
    2. A shim placed inside build_dir does not leak stat|build: checks into the cache key.
    3. Pin-bump runs that hit 100% in ProgramCache (0 workers spawned) remain invocation-cacheable
       and preserve compiler-binary checks inherited from ProgramCache.
    4. In-place mutation of the wrapped compiler, repointing the shim, or tampering with the shim
       (extra flags / preamble) invalidates cleanly or fails closed (never serves a stale hit).
    """
    import shlex

    source = tmp_path / "source"
    _copy_cache_plumbing(source)
    (source / "third_party/sparkinfer/b12x/_lib").mkdir(parents=True)
    (source / "third_party/sparkinfer/b12x/__init__.py").write_text("")
    (source / "third_party/sparkinfer/b12x/_lib/__init__.py").write_text("")
    (source / "third_party/sparkinfer.lock.json").write_text(
        json.dumps({"revision": "1" * 40, "source_tree_sha256": "a" * 64})
    )
    (source / "python/tools/aot").mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / "python/tools/aot/package_exl3_aot.py", source / "python/tools/aot/package_exl3_aot.py")
    shutil.copy2(ROOT / "python/tools/lib/_fitq_aot.py", source / "python/tools/lib/_fitq_aot.py")

    def write_exec(path: Path, text: str) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        path.chmod(0o755)
        return path

    launcher = write_exec(source / "scripts/build/compiler-cache.sh", "#!/bin/sh\nexec \"$@\"\n")
    fake_cxx_body = (
        "#!/bin/sh\n"
        "tag={tag}\n"
        "out=\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = \"-o\" ]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        "printf 'linked:%s' \"$tag\" > \"$out\"\n"
    )
    cxx_v1 = write_exec(source / "tools/cxx_v1/g++", fake_cxx_body.format(tag="v1"))
    cxx_v2 = write_exec(source / "tools/cxx_v2/g++", fake_cxx_body.format(tag="v2"))

    def make_shim(shim_dir: Path, compiler: Path) -> Path:
        return write_exec(
            shim_dir / "c++",
            f"#!/bin/sh\nexec {shlex.quote(str(launcher))} {shlex.quote(str(compiler))} \"$@\"\n",
        )

    # Fake toolchain files in /usr-like dir inside source so _exl3_link_identity exercises real hashing
    # while staying within recorded roots.
    rt_dir = source / "tools/fake_cuda"
    rt_dir.mkdir(parents=True, exist_ok=True)
    fake_rt = rt_dir / "libcute_dsl_runtime.so"
    fake_rt.write_bytes(b"rt-v1")
    fake_drv = rt_dir / "libcuda.so"
    fake_drv.write_bytes(b"drv-v1")
    fake_inc = rt_dir / "include"
    fake_inc.mkdir()
    (fake_inc / "cuda_runtime.h").write_text("#define CUDART 1\n")

    exporter = source / "python/tools/aot/export_exl3_shim_probe.py"
    exporter.write_text('''
import argparse, contextlib, json, multiprocessing, os, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import package_exl3_aot as exl3


def _compile_and_link(cxx: str, raw: Path) -> None:
    (raw / "bridge.cc").write_text("int x = 1;\\n")
    subprocess.run([cxx, "-shared", "-fPIC", str(raw / "bridge.cc"), "-o", str(raw / "libcuteafd_exl3.so")], check=True)


def _worker_compile(payload):
    args, raw_str = payload
    raw = Path(raw_str)
    raw.mkdir(parents=True, exist_ok=True)
    ec = sys.modules.get("_export_cache")
    wcache = ec.standalone_program_cache(args.build_dir) if ec else None
    try:
        with (wcache.scope(recipe=_compile_and_link) if wcache is not None else contextlib.nullcontext()) as scope:
            _compile_and_link(args.cxx, raw)
        if wcache is not None:
            cache_id = exl3._exl3_variant_cache_identity(args, (12, 0), 256, 64, 1, 8, "bf16", {}, ec)
            wcache.store_program(cache_id, scope, ["libcuteafd_exl3.so"], {"ok": True}, output_dir=raw)
            worker_uncacheable = wcache.uncacheable
        else:
            worker_uncacheable = 0
    finally:
        if wcache is not None:
            wcache.close()
    return (raw / "libcuteafd_exl3.so").read_text(), worker_uncacheable


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--build-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--cxx", required=True)
    p.add_argument("--runtime", type=Path, required=True)
    p.add_argument("--cuda-include", type=Path, required=True)
    p.add_argument("--cuda-libdir", type=Path, required=True)
    p.add_argument("--cuda-driver", type=Path, required=True)
    p.add_argument("--bits", type=int, nargs="+", default=[4, 5])
    args = p.parse_args()
    args.build_dir.mkdir(parents=True, exist_ok=True)
    args.output.mkdir(parents=True, exist_ok=True)

    lock = json.loads((ROOT / "third_party/sparkinfer.lock.json").read_text())
    ec = sys.modules.get("_export_cache")
    pc = ec.standalone_program_cache(args.build_dir) if ec else None
    link_id = exl3._exl3_link_identity(args, ec) if pc is not None else None
    raw = args.build_dir / "variant"
    raw.mkdir(parents=True, exist_ok=True)
    try:
        cache_id = (
            exl3._exl3_variant_cache_identity(args, (12, 0), 256, 64, 1, 8, "bf16", {}, ec, link_identity=link_id)
            if pc is not None else None
        )
        reused = pc.lookup(cache_id, output_dir=raw) if pc is not None else None
        spawned = False
        worker_uncacheable = 0
        if reused is None:
            spawned = True
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=1, mp_context=ctx) as pool:
                payload, worker_uncacheable = pool.submit(_worker_compile, (args, str(raw))).result()
            if pc is not None:
                pc.misses += 1
        else:
            payload = (raw / "libcuteafd_exl3.so").read_text()
    finally:
        if pc is not None:
            pc.report()
            pc.close()

    (args.output / "libcuteafd_exl3.so").write_text(payload)
    (args.output / "manifest.json").write_text(json.dumps({
        "rev": lock["revision"], "spawned": spawned, "payload": payload, "worker_uncacheable": worker_uncacheable,
    }))


if __name__ == "__main__":
    main()
''')

    wip = tmp_path / "wip"
    build = wip / "native"
    build.mkdir(parents=True)
    store = tmp_path / "store"
    stats = tmp_path / "stats.jsonl"

    def run_exl3(cxx_arg: str, shim_dir: Path | None):
        out = build / "pkg"
        work_build = build / "exl3_exports"
        for d in (out, work_build):
            if d.exists():
                shutil.rmtree(d)
        env = {"CUTEAFD_KACHE_SHIM_DIR": str(shim_dir)} if shim_dir is not None else {}
        res, (ev, detail), prog = _run_cached(
            source, build, store, stats,
            "python/tools/aot/export_exl3_shim_probe.py",
            "--build-dir", str(work_build),
            "--output", str(out),
            "--cxx", cxx_arg,
            "--runtime", str(fake_rt),
            "--cuda-include", str(fake_inc),
            "--cuda-libdir", str(rt_dir),
            "--cuda-driver", str(fake_drv),
            env=env,
        )
        return ev, detail, prog, json.loads((out / "manifest.json").read_text())

    # 1. Cold run with sibling compiler-cache/bin/<hash>/c++ (production WIP layout) -> cacheable!
    shim_coord_dir = wip / "compiler-cache/bin/c593622f25622ecc"
    shim_coord = make_shim(shim_coord_dir, cxx_v1)
    ev, det, prog, manifest = run_exl3(str(shim_coord), shim_coord_dir)
    assert ev == "miss", det
    assert _parse_kv(prog)["misses"] == "1" and _parse_kv(prog)["uncacheable"] == "0"
    assert manifest == {"rev": "1" * 40, "spawned": True, "payload": "linked:v1", "worker_uncacheable": 0}

    # 2. Repeat with same shim -> invocation HIT!
    ev, det, prog, manifest = run_exl3(str(shim_coord), shim_coord_dir)
    assert ev == "hit", det
    assert prog == ""
    assert manifest["payload"] == "linked:v1"

    # 3. Different shim dir, shim inside build_dir, and plain --cxx ALL share the invocation entry!
    shim_expert_dir = wip / "compiler-cache/bin/ec23928a1d9017d3"
    shim_expert = make_shim(shim_expert_dir, cxx_v1)
    ev, det, _, _ = run_exl3(str(shim_expert), shim_expert_dir)
    assert ev == "hit", det

    shim_in_build_dir = build / "compiler-cache/bin/aaaa111122223333"
    shim_in_build = make_shim(shim_in_build_dir, cxx_v1)
    ev, det, _, _ = run_exl3(str(shim_in_build), shim_in_build_dir)
    assert ev == "hit", det

    ev, det, _, _ = run_exl3(str(cxx_v1), None)
    assert ev == "hit", det

    # 4. Pin bump: invocation misses, parent hits 100% in ProgramCache (0 workers) with kache shim,
    #    and STILL produces a cacheable invocation entry (no read:/.../compiler-cache/bin/.../c++)!
    (source / "third_party/sparkinfer.lock.json").write_text(
        json.dumps({"revision": "2" * 40, "source_tree_sha256": "b" * 64})
    )
    ev, det, prog, manifest = run_exl3(str(shim_in_build), shim_in_build_dir)
    assert ev == "miss", det
    assert _parse_kv(prog)["hits"] == "1" and _parse_kv(prog)["misses"] == "0"
    assert manifest == {"rev": "2" * 40, "spawned": False, "payload": "linked:v1", "worker_uncacheable": 0}

    # Even after removing the in-build shim, plain --cxx hits the entry recorded under shim_in_build!
    shutil.rmtree(build / "compiler-cache")
    ev, det, _, manifest = run_exl3(str(cxx_v1), None)
    assert ev == "hit" and manifest["rev"] == "2" * 40, det

    # 5. Soundness: in-place compiler mutation invalidates BOTH invocation (even after 0-worker hit!) and ProgramCache!
    write_exec(cxx_v1, fake_cxx_body.format(tag="v1-mut"))
    ev, det, prog, manifest = run_exl3(str(shim_coord), shim_coord_dir)
    assert ev == "miss" and "file|src:tools/cxx_v1/g++" in det, det
    assert _parse_kv(prog)["hits"] == "0" and _parse_kv(prog)["misses"] == "1"
    assert manifest == {"rev": "2" * 40, "spawned": True, "payload": "linked:v1-mut", "worker_uncacheable": 0}

    # 6. Soundness: repointing shim to a different compiler invalidates both layers!
    shim_v2_dir = wip / "compiler-cache/bin/5555666677778888"
    shim_v2 = make_shim(shim_v2_dir, cxx_v2)
    ev, det, prog, manifest = run_exl3(str(shim_v2), shim_v2_dir)
    assert ev == "miss", det
    assert _parse_kv(prog)["hits"] == "0" and _parse_kv(prog)["misses"] == "1"
    assert manifest == {"rev": "2" * 40, "spawned": True, "payload": "linked:v2", "worker_uncacheable": 0}

    # 7. Soundness: tampered shim (extra flag or preamble) never hits clean v2 entry and fails closed at both layers!
    for tampered in (
        f"#!/bin/sh\nexec {shlex.quote(str(launcher))} {shlex.quote(str(cxx_v2))} -O0 \"$@\"\n",
        f"#!/bin/sh\nexport POISON=1\nexec {shlex.quote(str(launcher))} {shlex.quote(str(cxx_v2))} \"$@\"\n",
    ):
        write_exec(shim_v2, tampered)
        ev, det, prog, manifest = run_exl3(str(shim_v2), shim_v2_dir)
        assert ev == "uncacheable", det
        assert _parse_kv(prog)["hits"] == "0", prog
        assert manifest["spawned"] is True and manifest["worker_uncacheable"] == 1, manifest


def test_qwen4_moe_heads_slot_and_coordinator_forwarding():
    wip = (ROOT / "wip.sh").read_text()
    flag = "CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT"
    coordinator = wip.split("local -a coordinator_build=(docker exec", 1)[1].split('"$coordinator_container"', 1)[0]
    assert f'-e "{flag}=${{{flag}:-OFF}}"' in coordinator
    assert flag not in wip.split('build_command="docker exec', 1)[1].splitlines()[0]
    inputs = wip.split("wip_print_build_key_inputs() {", 1)[1].split("\n}", 1)[0]
    key_line, = (line for line in inputs.splitlines() if flag in line)
    for value in (None, "OFF", "ON"):
        env = minimal_env()
        env.pop(flag, None)
        if value is not None:
            env[flag] = value
        output = subprocess.check_output(["bash", "-eu", "-c", key_line], env=env, text=True)
        assert output == (f"{flag}=ON\n" if value == "ON" else "")


@pytest.mark.parametrize("value,role,moe_aot,reason", [
    ("on", "coordinator", "ON", "must be ON or OFF"),
    ("ON", "expert", "ON", "requires a coordinator build"),
    ("ON", "coordinator", "OFF", "requires"),
])
def test_wip_qwen4_moe_heads_validation(value, role, moe_aot, reason):
    # Run the refusal guards in isolation, before any build, cache lookup or SSH.
    flag = "CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT"
    env = minimal_env({flag: value, "CUTEAFD_WIP_QWEN4_MOE_AOT": moe_aot})
    wip = (ROOT / "wip.sh").read_text()
    start = wip.index('case "${CUTEAFD_WIP_QWEN4_MOE_HEAD_SPLIT_AOT:-OFF}"')
    guard = wip[start:wip.index("\nesac", start) + 5]
    result = subprocess.run(
        ["bash", "-eu", "-c", 'release_die() { echo "$1" >&2; exit 2; }\nrole="$1"\n' + guard, "_", role],
        env=env, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert flag in result.stderr and reason in result.stderr
    if role == "expert":
        return
    builder = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    start = builder.index('qwen4_moe_aot="${CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}"')
    end = builder.index("\nfi\n", builder.index("qwen4_moe_head_split_aot", start)) + 4
    result = subprocess.run(
        ["bash", "-eu", "-c", 'role="$1"\n' + builder[start:end], "_", role],
        env=env, capture_output=True, text=True,
    )
    assert result.returncode == 2
    assert flag in result.stderr and reason in result.stderr


def test_wip_ernie_persistent_decode_slot_and_forwarding():
    wip = (ROOT / "wip.sh").read_text()
    builder = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    flag = "CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE"
    arg = flag + "=${" + flag + "-OFF}"
    assert f'-e "{arg}"' in wip.split('build_coordinator() {', 1)[1].split("\n}", 1)[0]
    spark = wip.split('build_command="docker exec', 1)[1].splitlines()[0]
    assert f"-e '{flag}=OFF'" in spark and arg not in spark
    assert 'ernie_persistent="${CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE-OFF}"' in builder
    assert '-DCUTEAFD_ERNIE_PERSISTENT_DECODE="$ernie_persistent"' in builder
    inputs = wip.split("wip_print_build_key_inputs() {", 1)[1].split("\n}", 1)[0]
    key_line, = (line for line in inputs.splitlines() if flag in line)
    for value in (None, "OFF", "ON"):
        env = minimal_env()
        env.pop(flag, None)
        if value is not None:
            env[flag] = value
        output = subprocess.check_output(["bash", "-eu", "-c", key_line], env=env, text=True)
        assert output == (f"{flag}=ON\n" if value == "ON" else "")


@pytest.mark.parametrize("value,role,exl3,family,valid", [
    ("ON", "coordinator", "ON", "ernie55f:exl3-k45-mul1", True),
    ("OFF", "expert", "OFF", "", True),
    ("", "coordinator", "ON", "ernie55f:exl3-k45-mul1", False),
    ("on", "coordinator", "ON", "ernie55f:exl3-k45-mul1", False),
    ("ON", "coordinator", "OFF", "ernie55f:exl3-k45-mul1", False),
    ("ON", "expert", "ON", "ernie55f:exl3-k45-mul1", False),
    ("ON", "coordinator", "ON", "hy4:exl3-k45-mul1", False),
])
def test_wip_ernie_persistent_decode_validation(value, role, exl3, family, valid):
    flag = "CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE"
    for file, marker in (("wip.sh", 'case "${CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE-OFF}"'),
                         ("scripts/build/build-wip-artifacts.sh", 'ernie_persistent="${CUTEAFD_WIP_ERNIE_PERSISTENT_DECODE-OFF}"')):
        source = (ROOT / file).read_text()
        start = source.index(marker)
        guard = source[start:source.index("\nesac", start) + 5]
        env = minimal_env({flag: value, "role": role, "CUTEAFD_WIP_EXL3_AOT": exl3, "exl3_aot": exl3,
                           "expert_families": family, "wip_coordinator_expert_families": family})
        result = subprocess.run(["bash", "-eu", "-c", 'release_die() { echo "$1" >&2; exit 2; }\n' + guard],
                                env=env, capture_output=True, text=True)
        assert result.returncode == (0 if valid else 2), result.stderr


def test_wip_v41_mul1_decode_slot_and_docker_forwarding():
    wip = (ROOT / "wip.sh").read_text()
    builder = (ROOT / "scripts/build/build-wip-artifacts.sh").read_text()
    flag = "CUTEAFD_WIP_V41_MUL1_A8_DECODE"
    arg = flag + "=${" + flag + "-OFF}"
    assert f'-e "{arg}"' in wip
    assert f"-e '{arg}'" in wip.split('build_command="docker exec', 1)[1].splitlines()[0]
    assert 'v41_mul1_a8_decode="${CUTEAFD_WIP_V41_MUL1_A8_DECODE-OFF}"' in builder
    assert '-DCUTEAFD_V41_MUL1_A8_DECODE="$v41_mul1_a8_decode"' in builder
    inputs = wip.split("wip_print_build_key_inputs() {", 1)[1].split("\n}", 1)[0]
    key_line, = (line for line in inputs.splitlines() if flag in line)
    for value in (None, "OFF", "ON"):
        env = minimal_env()
        env.pop(flag, None)
        if value is not None:
            env[flag] = value
        output = subprocess.check_output(["bash", "-eu", "-c", key_line], env=env, text=True)
        assert output == (f"{flag}=ON\n" if value == "ON" else "")


@pytest.mark.parametrize("value,exl3,reason", [
    ("", "ON", "must be ON or OFF"),
    ("on", "ON", "must be ON or OFF"),
    ("ON", "OFF", "requires EXL3 AOT"),
])
def test_wip_v41_mul1_decode_validation(value, exl3, reason):
    # Run both guards in isolation, before any build, cache lookup or SSH.
    flag = "CUTEAFD_WIP_V41_MUL1_A8_DECODE"
    for file, marker in (("wip.sh", 'case "${CUTEAFD_WIP_V41_MUL1_A8_DECODE-OFF}"'),
                         ("scripts/build/build-wip-artifacts.sh", 'exl3_aot="${CUTEAFD_WIP_EXL3_AOT:-ON}"')):
        source = (ROOT / file).read_text()
        start = source.index(marker)
        guard = source[start:source.index("\nesac", start) + 5]
        result = subprocess.run(
            ["bash", "-eu", "-c", 'release_die() { echo "$1" >&2; exit 2; }\n' + guard],
            env=minimal_env({flag: value, "CUTEAFD_WIP_EXL3_AOT": exl3}), capture_output=True, text=True,
        )
        assert result.returncode == 2
        assert flag in result.stderr and reason in result.stderr


def test_single_program_recording_without_build_cache(tmp_path):
    import ast
    source, build, store, _ = _make_multi_program_tree(tmp_path)
    # Run the actual table emitters through the recipe tracker without importing CUDA.
    emitters = {"native_table_header", "native_table_entry", "native_module",
                "program_minimum_sms", "native_scalar_abi"}
    module = ast.parse((ROOT / "python/tools/aot/export_b12x_dsv4_aot.py").read_text())
    table = source / "python/tools/aot/table.py"
    original = "\n".join(ast.unparse(node) for node in module.body
                         if (isinstance(node, ast.FunctionDef)
                             and node.name in emitters | {"_dense_recording_recipe"})
                         or (isinstance(node, ast.Assign) and ast.unparse(node).startswith("SCALAR_KINDS =")))
    table.write_text(original)
    alias = tmp_path / "opt/site-packages/cuteafd"
    alias.parent.mkdir(parents=True)
    alias.symlink_to(source, target_is_directory=True)
    # The lazy worker is a fresh interpreter with no legacy sitecustomize.
    driver = source / "python/tools/aot/record.py"
    driver.write_text('''
import json
from pathlib import Path
import sys
root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root / "python/tools/lib"))
import _export_cache as cache
roots = cache.Roots(root, sys.argv[1])
# Like /opt/cuteafd under /opt in the installed image.
roots.toolchain += (str(root.parent),)
assert not roots.external_module(str(root.parent / "opt/site-packages/cuteafd/python/tools/aot/table.py"))
recorder = cache.SingleProcessRecorder(roots).install()
cache.install_dynamic_import_record()
cache.install_bookkeeping_pauses()
import export_multi, table
(name, thunk), = export_multi.build_worklist(["a"])
program = cache.ProgramCache(sys.argv[1], record_only=True)
program.start()
identity = {"label": name, "recipe": cache.recipe_identity(thunk)}
with program.scope(recipe=table._dense_recording_recipe(thunk)) as scope:
    result = thunk()
digest = cache.digest(result.encode())
receipt = program.input_receipt(identity, scope, digest)
print(json.dumps(receipt))
try:
    program.input_receipt(identity, scope, "x" * 64)
except RuntimeError as exc:
    assert "invalid recorded object digest" in str(exc)
else:
    raise AssertionError("accepted a malformed digest")
scope.checks.add("env|CUTEAFD_NOT_RECORDED")
try:
    program.input_receipt(identity, scope, digest)
except RuntimeError as exc:
    assert "missing AOT dependency value" in str(exc)
else:
    raise AssertionError("accepted a missing check")
scope.checks.remove("env|CUTEAFD_NOT_RECORDED")
recorder.hook("os.fork", ())
assert "unrecorded fork" in recorder.unknown
recorder.note_child("python3", ["python3", "child.py"])
try:
    program.input_receipt(identity, scope, digest)
except RuntimeError as exc:
    assert "unrecorded Python child" in str(exc)
else:
    raise AssertionError("accepted an incomplete recording")
program.close()
''')
    env = minimal_env()
    env.pop("PYTHONPATH", None)
    env.update(CUTEAFD_EXPORT_CACHE=str(store), CUTEAFD_EXPORT_IMAGE_ID="sha256:" + "0" * 64,
               PYTHONDONTWRITEBYTECODE="1", CUDA_TEST_RECORD="1", CUTE_DSL_LINEINFO="1")

    def run():
        process = subprocess.run([sys.executable, driver, build], env=env, capture_output=True, text=True)
        assert process.returncode == 0, process.stderr
        return json.loads(process.stdout)

    receipt = run()
    assert receipt["identity"]["static_environment"]["CUDA_TEST_RECORD"] == "1"
    assert receipt["identity"]["static_environment"]["CUTE_DSL_LINEINFO"] == "1"
    assert receipt["identity"]["label"] == "a"
    checks = receipt["checks"]
    assert "file|src:third_party/sparkinfer/b12x/_lib/compiler_cfg.py" in checks
    assert "file|src:third_party/sparkinfer/b12x/kernels/kern_a.py" in checks
    assert "file|src:third_party/sparkinfer/b12x/shared/lut.json" in checks
    assert "env|B12X_FLAG_A" in checks
    assert any(key.startswith("pydef|src:python/tools/aot/export_multi.py|") for key in checks)
    assert not any("kern_b.py" in key or "unrelated_family_block" in key for key in checks)
    assert not store.exists()
    prefix = "pydef|src:python/tools/aot/table.py|"
    assert all(prefix + symbol in checks for symbol in emitters | {"SCALAR_KINDS"})
    for symbol in ("program_minimum_sms", "native_table_header", "native_scalar_abi"):
        mutated = ast.parse(original)
        function = next(node for node in mutated.body if getattr(node, "name", None) == symbol)
        function.body.insert(0, ast.Pass())
        table.write_text(ast.unparse(mutated))
        assert run()["checks"][prefix + symbol] != checks[prefix + symbol]
