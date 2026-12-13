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
        for key, value in os.environ.items()
        if not key.startswith(("CUTEAFD_", "B12X_", "TRITON_", "CUTE_", "CUTLASS_", "NVCC_", "PTXAS_"))
    }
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


def test_pycache_env_and_metadata_isolation_with_miss_reasons(tmp_path):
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
            "CUTEAFD_PMUL_AOT_DIR": "/tmp/pmul",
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
exlr8_aot="${{CUTEAFD_WIP_EXLR8_AOT:-OFF}}"
live_row_families="${{CUTEAFD_WIP_LIVE_ROW_FAMILIES-glmf,minimax,dsv4,glm,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo}}"
live_row_families="${{live_row_families//,/;}}"
lfm3_aot="${{CUTEAFD_WIP_LFM3_AOT:-OFF}}"
ergo_aot="${{CUTEAFD_WIP_ERGO_AOT:-OFF}}"
qwen4_moe_aot="${{CUTEAFD_WIP_QWEN4_MOE_AOT:-OFF}}"
host_isas=(x86-64-v4)
source "$source_dir/scripts/build/wip-native-store.sh"
{fn_block}
wip_native_key
"""
    env = {
        k: v for k, v in os.environ.items()
        if not k.startswith(("CUTEAFD_", "B12X_", "CUTE_DSL_", "CUTLASS_", "NVCC_", "PTXAS_", "TRITON_"))
    }
    env["CUTEAFD_WIP_DEV_IMAGE_ID"] = "sha256:" + "a" * 64
    env.update(env_overrides)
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
        "scripts/build/import-pmul-aot.py",
        "scripts/build/mxfp4-layouts.json",
        "scripts/build/package-pmul-programs.py",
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
native_items=(libcuteafd_native.so lib-variants PROGRAMS.json V41_EXPERT_AOT.json V41_EXPERT_TP_AOT.json V41_FP8_AOT.json V41_EXPERT_WORKSPACES exl3 fp8)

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
    req_env = dict(os.environ, tmp_req_small=str(tmp_path / "req.small"), tmp_req_full=str(tmp_path / "req.full"))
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

