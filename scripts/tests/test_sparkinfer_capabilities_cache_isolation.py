"""Regression tests for splitting SparkInfer capability probes out of _pinned_sparkinfer.py (#865).

Proves:
1. Importing ``_pinned_sparkinfer`` never imports ``_sparkinfer_capabilities`` and exposes no
   family-specific ``supports_*`` / ``require_*`` probes.
2. Editing ``_sparkinfer_capabilities.py`` yields an invocation-cache HIT for non-EXL3 exporters
   that import ``_pinned_sparkinfer.py`` solely for pinned-tree bootstrap and provenance.
3. Editing ``_sparkinfer_capabilities.py`` yields a sound invocation-cache MISS
   (``miss_reason=check-changed``, ``first_diff=file|src:python/tools/lib/_sparkinfer_capabilities.py``)
   for EXL3/FITQ exporters that import ``_sparkinfer_capabilities.py``.
4. Non-FITQ dense-trellis families skip importing ``_sparkinfer_capabilities``, while FITQ families
   consult it.
5. Placement-source, native-key, cache-plumbing, and kernel-input-rule contracts stay sound.
6. All 24 moved capability probes behave identically against synthetic trees and the pinned tree.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import ModuleType

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]

MOVED_PROBES = (
    "supports_routed_mul1",
    "require_routed_mul1",
    "supports_dense_fitq",
    "supports_fused_fitq",
    "supports_fitq_a8",
    "supports_routed_fitq",
    "require_routed_fitq",
    "supports_routed_fitq_ws_a8",
    "require_routed_fitq_ws_a8",
    "supports_routed_fitq_ws_a8_shared_rotation",
    "require_routed_fitq_ws_a8_shared_rotation",
    "supports_routed_fitq_segments",
    "require_routed_fitq_segments",
    "supports_routed_fitq_q",
    "require_routed_fitq_q",
    "require_routed_fitq_q_a8",
    "supports_routed_fitq_q_spark_a8",
    "require_routed_fitq_q_spark_a8",
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_verified_repo(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    """Create a minimal synthetic repo using the real export-cache, verifier, and bootstrap files."""
    source = tmp_path / "source"
    for rel in (
        "scripts/build/export-cache.py",
        "scripts/build/verify-sparkinfer-source.py",
        "scripts/build/kernel-records.py",
        "python/tools/lib/_export_cache.py",
        "python/tools/lib/export_cache_site/sitecustomize.py",
        "python/tools/lib/_pinned_sparkinfer.py",
        "python/tools/lib/_sparkinfer_capabilities.py",
    ):
        dst = source / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)

    spark = source / "third_party/sparkinfer"
    (spark / "b12x/_lib").mkdir(parents=True)
    (spark / "LICENSE").write_text("Apache-2.0 fixture\n", encoding="utf-8")
    (spark / "pyproject.toml").write_text(
        '[project]\nname = "b12x"\nversion = "1.1.0"\n',
        encoding="utf-8",
    )
    (spark / "b12x/__init__.py").write_text('__version__ = "1.1.0"\n', encoding="utf-8")
    (spark / "b12x/_lib/__init__.py").write_text("", encoding="utf-8")
    (spark / "b12x/_lib/aot_host.py").write_text(
        "def pin_aot_host_target():\n    return None\n",
        encoding="utf-8",
    )
    # Provide minimal files probed by routed/dense FITQ capabilities.
    fitq_dir = spark / "b12x/gemm/trellis_linear"
    fitq_dir.mkdir(parents=True)
    (fitq_dir / "_fitq.py").write_text(
        'FITQ_Q4K6 = "fitq_q4k6"\n',
        encoding="utf-8",
    )
    mixed_dir = spark / "b12x/moe/_shared/kernels/w4a16"
    mixed_dir.mkdir(parents=True)
    (spark / "b12x/moe/_shared/trellis_codebooks.py").write_text(
        'MUL1 = "mul1"\nCODEBOOKS = ("mcg", "mul1", "fitq")\nFITQ_Q_WIDTHS = {10325: "fitq_q3k2p5"}\n',
        encoding="utf-8",
    )
    (mixed_dir / "mixed_trellis.py").write_text(
        "MUL1 = 'mul1'\n"
        "def fitq_row_scale_table():\n    pass\n"
        "class FitqWsA8ScratchContract:\n    pass\n"
        "ws_shared_fc1_rotation: bool = False\n"
        "fitq_ws_a8_fc2_split_rows: int = 0\n",
        encoding="utf-8",
    )
    (mixed_dir / "fitq_ws_a8.py").write_text(
        "def fitq_ws_a8_fused_eligibility(*, native_pair=False):\n    pass\n",
        encoding="utf-8",
    )
    cuteafd_dir = spark / "b12x/integration/cuteafd"
    cuteafd_dir.mkdir(parents=True)
    (cuteafd_dir / "trellis_linear.py").write_text(
        'FITQ_PLAIN8 = "fitq_plain8"\ndef compile_trellis_linear_h128_a8_aot():\n    pass\n',
        encoding="utf-8",
    )

    verifier = _load_module("verify_sparkinfer_865", source / "scripts/build/verify-sparkinfer-source.py")
    (source / "third_party/sparkinfer.lock.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/tpurtell/sparkinfer-cuteafd",
                "revision": "1" * 40,
                "source_tree_sha256": verifier.source_tree_sha256(spark),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    build = tmp_path / "build"
    build.mkdir()
    store = tmp_path / "store"
    stats = tmp_path / "stats.jsonl"
    return source, build, store, stats


def _run_cached(source: Path, build: Path, store: Path, stats: Path, script: str, *args: str):
    env = {
        key: value
        for key, value in minimal_env().items()
        if not key.startswith(("CUTEAFD_", "B12X_", "TRITON_", "CUTE_", "CUTLASS_", "NVCC_", "PTXAS_"))
    }
    env.pop("PYTHONPATH", None)
    env.update({
        "CUTEAFD_EXPORT_CACHE": str(store),
        "CUTEAFD_EXPORT_IMAGE_ID": "sha256:" + "0" * 64,
        "CUTEAFD_EXPORT_CACHE_STATS": str(stats),
        "PYTHONDONTWRITEBYTECODE": "1",
    })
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
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    events = re.findall(r"^export cache ([a-z-]+): layer=invocation (.*)$", result.stdout, re.M)
    assert events, result.stdout + result.stderr
    kind, detail = events[-1]
    fields = dict(tok.split("=", 1) for tok in detail.split() if "=" in tok)
    return result, kind, fields


def _program_fields(stdout: str) -> dict[str, str]:
    events = re.findall(r"^export cache programs: layer=program (.*)$", stdout, re.M)
    if not events:
        return {}
    return dict(tok.split("=", 1) for tok in events[-1].split() if "=" in tok)


def _stored_checks(store: Path) -> set[str]:
    checks: set[str] = set()
    for path in (store / "identities").rglob("*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        checks.update(data.get("checks", {}).keys())
    return checks


def test_pinned_sparkinfer_does_not_import_or_export_capability_probes(tmp_path: Path) -> None:
    source, _, _, _ = _make_verified_repo(tmp_path)
    pinned_src = (ROOT / "python/tools/lib/_pinned_sparkinfer.py").read_text(encoding="utf-8")
    tree = ast.parse(pinned_src, filename="_pinned_sparkinfer.py")
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    } | {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "_sparkinfer_capabilities" not in imported

    env = minimal_env()
    env["PYTHONPATH"] = os.fspath(source / "python/tools/lib")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import json, sys, _pinned_sparkinfer as p; "
                "bad = sorted(k for k in dir(p) if k.startswith(('supports_', 'require_'))); "
                "print(json.dumps({'caps_loaded': '_sparkinfer_capabilities' in sys.modules, "
                "'bad_attrs': bad, 'revision': p.REVISION}))"
            ),
        ],
        cwd=source,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert probe.returncode == 0, probe.stderr
    payload = json.loads(probe.stdout)
    assert payload["caps_loaded"] is False
    assert payload["bad_attrs"] == []
    assert payload["revision"] == "1" * 40


def test_non_exl3_exporter_invocation_cache_hits_across_capability_probe_edits(tmp_path: Path) -> None:
    source, build, store, stats = _make_verified_repo(tmp_path)
    exporter = source / "python/tools/aot/export_vision_fixture.py"
    exporter.parent.mkdir(parents=True, exist_ok=True)
    exporter.write_text(
        "import argparse, json, sys\n"
        "from pathlib import Path\n"
        "from types import SimpleNamespace\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))\n"
        "import _pinned_sparkinfer\n"
        "assert '_sparkinfer_capabilities' not in sys.modules\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--output-dir', type=Path, required=True)\n"
        "args = p.parse_args()\n"
        "args.output_dir.mkdir(parents=True, exist_ok=True)\n"
        "manifest = {\n"
        "    'revision': _pinned_sparkinfer.REVISION,\n"
        "    'version': _pinned_sparkinfer.VERSION,\n"
        "    'target': _pinned_sparkinfer.export_target(SimpleNamespace(major=12, minor=0)),\n"
        "}\n"
        "(args.output_dir / 'vision.json').write_text(json.dumps(manifest))\n",
        encoding="utf-8",
    )
    out = build / "vision_out"

    _, ev1, _ = _run_cached(source, build, store, stats, "python/tools/aot/export_vision_fixture.py", "--output-dir", str(out))
    assert ev1 == "miss"
    checks = _stored_checks(store)
    assert "file|src:python/tools/lib/_pinned_sparkinfer.py" in checks
    assert "file|src:python/tools/lib/_sparkinfer_capabilities.py" not in checks
    original = (out / "vision.json").read_text(encoding="utf-8")

    # Simulate an EXL3/FITQ PR adding a brand-new capability probe to _sparkinfer_capabilities.py.
    caps_file = source / "python/tools/lib/_sparkinfer_capabilities.py"
    caps_file.write_text(
        caps_file.read_text(encoding="utf-8")
        + "\ndef supports_future_exl3_probe(source=None) -> bool:\n    return True\n",
        encoding="utf-8",
    )

    shutil.rmtree(out)
    _, ev2, _ = _run_cached(source, build, store, stats, "python/tools/aot/export_vision_fixture.py", "--output-dir", str(out))
    assert ev2 == "hit", "non-EXL3 exporter must hit invocation cache when _sparkinfer_capabilities.py changes"
    assert (out / "vision.json").read_text(encoding="utf-8") == original


def test_exl3_fitq_exporter_invocation_cache_misses_when_capability_probe_changes(tmp_path: Path) -> None:
    source, build, store, stats = _make_verified_repo(tmp_path)
    exporter = source / "python/tools/aot/export_fitq_fixture.py"
    exporter.parent.mkdir(parents=True, exist_ok=True)
    exporter.write_text(
        "import argparse, json, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))\n"
        "import _pinned_sparkinfer\n"
        "import _sparkinfer_capabilities\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--output-dir', type=Path, required=True)\n"
        "args = p.parse_args()\n"
        "args.output_dir.mkdir(parents=True, exist_ok=True)\n"
        "payload = {\n"
        "    'revision': _pinned_sparkinfer.REVISION,\n"
        "    'routed_fitq': _sparkinfer_capabilities.supports_routed_fitq(),\n"
        "    'dense_fitq': _sparkinfer_capabilities.supports_dense_fitq(),\n"
        "}\n"
        "(args.output_dir / 'fitq.json').write_text(json.dumps(payload))\n",
        encoding="utf-8",
    )
    out = build / "fitq_out"

    _, ev1, _ = _run_cached(source, build, store, stats, "python/tools/aot/export_fitq_fixture.py", "--output-dir", str(out))
    assert ev1 == "miss"
    checks = _stored_checks(store)
    assert "file|src:python/tools/lib/_sparkinfer_capabilities.py" in checks

    # Unchanged tree hits cleanly.
    shutil.rmtree(out)
    _, ev2, _ = _run_cached(source, build, store, stats, "python/tools/aot/export_fitq_fixture.py", "--output-dir", str(out))
    assert ev2 == "hit"

    # Mutating _sparkinfer_capabilities.py MUST invalidate the EXL3/FITQ exporter's invocation cache.
    caps_file = source / "python/tools/lib/_sparkinfer_capabilities.py"
    caps_file.write_text(
        caps_file.read_text(encoding="utf-8") + "\n# capability probe edit\n",
        encoding="utf-8",
    )
    shutil.rmtree(out)
    _, ev3, fields3 = _run_cached(source, build, store, stats, "python/tools/aot/export_fitq_fixture.py", "--output-dir", str(out))
    assert ev3 == "miss"
    assert fields3.get("miss_reason") == "check-changed", fields3
    assert fields3.get("first_diff") == "file|src:python/tools/lib/_sparkinfer_capabilities.py", fields3


def test_dense_trellis_non_fitq_families_do_not_import_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    before = set(sys.modules)
    try:
        monkeypatch.setattr(sys, "path", [str(ROOT / "python/tools/aot"), str(ROOT / "python/tools/lib"), *sys.path])
        monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", ModuleType("_pinned_sparkinfer"))
        sys.modules.pop("_sparkinfer_capabilities", None)
        sys.modules.pop("export_b12x_dense_trellis_k6_aot", None)

        fake_lin = ModuleType("b12x.integration.cuteafd.trellis_linear")
        fake_lin.compile_trellis_linear_aot = lambda **params: params
        fake_lin.compile_trellis_linear_fused_aot = lambda **params: params
        fake_lin.compile_trellis_linear_static_aot = lambda **params: params
        fake_lin.compile_trellis_linear_h128_a8_aot = lambda **params: params
        monkeypatch.setitem(sys.modules, fake_lin.__name__, fake_lin)
        fake_xf = ModuleType("b12x.integration.cuteafd.trellis_transform")
        fake_xf.compile_trellis_input_aot = lambda **params: params
        fake_xf.compile_trellis_output_aot = lambda **params: params
        monkeypatch.setitem(sys.modules, fake_xf.__name__, fake_xf)

        import export_b12x_dense_trellis_k6_aot as dense

        non_fitq = ("hy4", "ernie55f", "kimik3", "glm", "muse", "step5", "ml4", "inkling2", "ergo", "v41")
        assert dense.row_policies(non_fitq)
        assert dense.programs(families=non_fitq, input_dtype="bf16")
        assert "_sparkinfer_capabilities" not in sys.modules

        # FITQ families DO consult _sparkinfer_capabilities.
        seen: list[str] = []
        caps = ModuleType("_sparkinfer_capabilities")
        caps.supports_dense_fitq = lambda: (seen.append("dense") or True)
        caps.supports_dense_fitq_q4k6 = lambda: (seen.append("q4k6") or True)
        caps.supports_fused_fitq = lambda: (seen.append("fused") or True)
        caps.supports_fitq_a8 = lambda: (seen.append("a8") or True)
        monkeypatch.setitem(sys.modules, "_sparkinfer_capabilities", caps)
        for family in ("glmf", "hy4f"):
            seen.clear()
            assert dense.row_policies((family,))
            assert {"dense", "q4k6", "fused", "a8"} <= set(seen), family
    finally:
        for mod in set(sys.modules) - before:
            sys.modules.pop(mod, None)


def test_capabilities_soundness_across_cache_plumbing_placement_and_native_keys() -> None:
    export_cache = _load_module("export_cache_check_865", ROOT / "python/tools/lib/_export_cache.py")
    assert "src:python/tools/lib/_pinned_sparkinfer.py" in export_cache.CACHE_PLUMBING
    # Program-layer scopes (e.g. export_b12x_exl3_aot.export) statically reference
    # _sparkinfer_capabilities inside lazy branches; probes only gate/refuse while the
    # selected options live in the program identity, so _sparkinfer_capabilities belongs
    # in CACHE_PLUMBING alongside _pinned_sparkinfer (command-layer caches still check it).
    assert "src:python/tools/lib/_sparkinfer_capabilities.py" in export_cache.CACHE_PLUMBING

    placement = json.loads((ROOT / "scripts/build/placement-sources.json").read_text(encoding="utf-8"))
    for kind in ("all", "v4"):
        assert "python/tools/lib/_sparkinfer_capabilities.py" in placement["compiled"][kind], kind

    native_keys = _load_module("native_key_files_check_865", ROOT / "scripts/build/native-key-files.py")
    keyed = set(native_keys.keyed_files(ROOT))
    assert "python/tools/lib/_sparkinfer_capabilities.py" in keyed

    rules = json.loads((ROOT / "scripts/build/kernel-input-rules.json").read_text(encoding="utf-8"))
    assert "python/tools/lib/_sparkinfer_capabilities.py" not in rules["global"]


def test_lazy_capability_import_inside_program_scope_preserves_mcg_hit_and_fitq_program_hit(tmp_path: Path) -> None:
    """Review #3114: lazy `import _sparkinfer_capabilities` inside a tracked program scope
    must not invalidate MCG command caches OR FITQ program-layer entries on a probe edit."""
    source, build, store, stats = _make_verified_repo(tmp_path)
    aot = source / "python/tools/aot"
    aot.mkdir(parents=True, exist_ok=True)
    core = aot / "export_exl3_core_fixture.py"
    core.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))\n"
        "import _pinned_sparkinfer\n"
        "\n"
        "def export(output_dir: Path, codebook: str) -> list[str]:\n"
        "    if codebook in ('mul1', 'fitq'):\n"
        "        import _sparkinfer_capabilities as caps\n"
        "        caps.require_routed_fitq()\n"
        "    output_dir.mkdir(parents=True, exist_ok=True)\n"
        "    (output_dir / 'kernel.so').write_text(f'compiled:{codebook}:v1\\n', encoding='utf-8')\n"
        "    return ['kernel.so']\n",
        encoding="utf-8",
    )
    packager = aot / "package_exl3_fixture.py"
    packager.write_text(
        "import argparse, json, sys\n"
        "from pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent))\n"
        "\n"
        "def main() -> None:\n"
        "    p = argparse.ArgumentParser()\n"
        "    p.add_argument('--codebook', required=True)\n"
        "    p.add_argument('--output-dir', type=Path, required=True)\n"
        "    args = p.parse_args()\n"
        "    import _pinned_sparkinfer\n"
        "    if args.codebook == 'fitq':\n"
        "        import _sparkinfer_capabilities as caps\n"
        "        caps.require_routed_fitq()\n"
        "    ec = sys.modules.get('_export_cache')\n"
        "    prog_cache = ec.standalone_program_cache(args.output_dir) if ec else None\n"
        "    cache_id = {'exporter': 'exl3_fixture', 'codebook': args.codebook}\n"
        "    args.output_dir.mkdir(parents=True, exist_ok=True)\n"
        "    try:\n"
        "        cached = prog_cache.lookup(cache_id, output_dir=args.output_dir) if prog_cache else None\n"
        "        if cached is None:\n"
        "            from export_exl3_core_fixture import export\n"
        "            if prog_cache is not None:\n"
        "                with prog_cache.scope(recipe=export) as scope:\n"
        "                    files = export(args.output_dir, args.codebook)\n"
        "                prog_cache.store_program(cache_id, scope, files, {'codebook': args.codebook}, output_dir=args.output_dir)\n"
        "            else:\n"
        "                export(args.output_dir, args.codebook)\n"
        "        (args.output_dir / 'manifest.json').write_text(\n"
        "            json.dumps({'codebook': args.codebook, 'revision': _pinned_sparkinfer.REVISION}),\n"
        "            encoding='utf-8',\n"
        "        )\n"
        "    finally:\n"
        "        if prog_cache is not None:\n"
        "            prog_cache.report()\n"
        "            prog_cache.close()\n"
        "\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )

    mcg_out = build / "mcg_out"
    fitq_out = build / "fitq_out"

    res_mcg1, inv_mcg1, _ = _run_cached(
        source, build, store, stats, "python/tools/aot/package_exl3_fixture.py",
        "--codebook", "mcg", "--output-dir", str(mcg_out),
    )
    assert inv_mcg1 == "miss"
    assert _program_fields(res_mcg1.stdout).get("misses") == "1"

    res_fitq1, inv_fitq1, _ = _run_cached(
        source, build, store, stats, "python/tools/aot/package_exl3_fixture.py",
        "--codebook", "fitq", "--output-dir", str(fitq_out),
    )
    assert inv_fitq1 == "miss"
    assert _program_fields(res_fitq1.stdout).get("misses") == "1"

    # Edit _sparkinfer_capabilities.py (e.g., adding a new FITQ capability probe).
    caps_file = source / "python/tools/lib/_sparkinfer_capabilities.py"
    caps_file.write_text(
        caps_file.read_text(encoding="utf-8") + "\ndef supports_future_probe(source=None) -> bool:\n    return True\n",
        encoding="utf-8",
    )

    # MCG: command-layer HIT (program layer not even reached).
    shutil.rmtree(mcg_out)
    res_mcg2, inv_mcg2, _ = _run_cached(
        source, build, store, stats, "python/tools/aot/package_exl3_fixture.py",
        "--codebook", "mcg", "--output-dir", str(mcg_out),
    )
    assert inv_mcg2 == "hit", res_mcg2.stdout + res_mcg2.stderr
    assert _program_fields(res_mcg2.stdout) == {}
    assert (mcg_out / "kernel.so").read_text(encoding="utf-8") == "compiled:mcg:v1\n"

    # FITQ: command-layer MISS (soundness), but program-layer HIT (no recompilation).
    shutil.rmtree(fitq_out)
    res_fitq2, inv_fitq2, fields_fitq2 = _run_cached(
        source, build, store, stats, "python/tools/aot/package_exl3_fixture.py",
        "--codebook", "fitq", "--output-dir", str(fitq_out),
    )
    assert inv_fitq2 == "miss"
    assert fields_fitq2.get("miss_reason") == "check-changed", fields_fitq2
    assert fields_fitq2.get("first_diff") == "file|src:python/tools/lib/_sparkinfer_capabilities.py", fields_fitq2
    prog_fitq2 = _program_fields(res_fitq2.stdout)
    assert prog_fitq2.get("hits") == "1" and prog_fitq2.get("misses") == "0", prog_fitq2
    assert (fitq_out / "kernel.so").read_text(encoding="utf-8") == "compiled:fitq:v1\n"

    # Real kernel code edit inside the recipe still invalidates the program layer cleanly.
    core.write_text(
        core.read_text(encoding="utf-8").replace("compiled:{codebook}:v1", "compiled:{codebook}:v2"),
        encoding="utf-8",
    )
    shutil.rmtree(fitq_out)
    res_fitq3, inv_fitq3, _ = _run_cached(
        source, build, store, stats, "python/tools/aot/package_exl3_fixture.py",
        "--codebook", "fitq", "--output-dir", str(fitq_out),
    )
    assert inv_fitq3 == "miss"
    prog_fitq3 = _program_fields(res_fitq3.stdout)
    assert prog_fitq3.get("hits") == "0" and prog_fitq3.get("misses") == "1", prog_fitq3
    assert (fitq_out / "kernel.so").read_text(encoding="utf-8") == "compiled:fitq:v2\n"


def test_capability_probes_fail_loudly_when_pinned_sparkinfer_lacks_source(monkeypatch: pytest.MonkeyPatch) -> None:
    """A broken `_pinned_sparkinfer` stub without `SOURCE` must fail loudly instead of silently returning False."""
    before = set(sys.modules)
    try:
        monkeypatch.setattr(sys, "path", [str(ROOT / "python/tools/lib"), *sys.path])
        broken = ModuleType("_pinned_sparkinfer")
        broken.REVISION = "broken-stub"
        monkeypatch.setitem(sys.modules, "_pinned_sparkinfer", broken)
        sys.modules.pop("_sparkinfer_capabilities", None)
        import _sparkinfer_capabilities as caps

        with pytest.raises(AttributeError, match="SOURCE"):
            caps.supports_dense_fitq()
        with pytest.raises(AttributeError, match="SOURCE"):
            caps.supports_routed_fitq()
    finally:
        for mod in set(sys.modules) - before:
            sys.modules.pop(mod, None)


def test_moved_capability_probes_parity_and_missing_tree_refusal(tmp_path: Path) -> None:
    source, _, _, _ = _make_verified_repo(tmp_path)
    env = minimal_env()
    env["PYTHONPATH"] = os.fspath(source / "python/tools/lib")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    missing = tmp_path / "empty_sparkinfer"
    missing.mkdir()
    script = (
        "import json, pathlib, _sparkinfer_capabilities as caps\n"
        f"expected = {MOVED_PROBES!r}\n"
        "missing_names = [n for n in expected if not callable(getattr(caps, n, None))]\n"
        "pos = {n: getattr(caps, n)() for n in expected if n.startswith('supports_')}\n"
        "for n in expected:\n"
        "    if n.startswith('require_'):\n"
        "        getattr(caps, n)()\n"
        f"empty = pathlib.Path({str(missing)!r})\n"
        "neg = {n: getattr(caps, n)(empty) for n in expected if n.startswith('supports_')}\n"
        "req_errors = {}\n"
        "for n in expected:\n"
        "    if n.startswith('require_'):\n"
        "        try:\n"
        "            getattr(caps, n)(empty, 'fixture-rev')\n"
        "        except ValueError as exc:\n"
        "            req_errors[n] = str(exc)\n"
        "print(json.dumps({'missing_names': missing_names, 'pos': pos, 'neg': neg, 'req_errors': req_errors}))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=source,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    out = json.loads(res.stdout)
    assert out["missing_names"] == []
    assert all(out["pos"].values()), out["pos"]
    assert not any(out["neg"].values()), out["neg"]
    expected_reqs = {n for n in MOVED_PROBES if n.startswith("require_")}
    assert set(out["req_errors"]) == expected_reqs
    for name, msg in out["req_errors"].items():
        assert "fixture-rev" in msg, (name, msg)


def test_routed_ungated_clamped_relu2_fitq_capability_probe_distinguishes_pins(tmp_path: Path) -> None:
    """#993 Phase 3: supports/require_routed_ungated_clamped_relu2_fitq returns False on
    pre-#993 trees (without clamped_relu2 FITQ 2.0), and True on upgraded trees and the
    pinned SparkInfer revision (ea3258c57e90) with all ungated clamped_relu2 FITQ 2.0
    markers plus 2787cc171ee3 physical fc2_counts validation."""
    source, _, _, _ = _make_verified_repo(tmp_path)
    env = minimal_env()
    env["PYTHONPATH"] = os.fspath(source / "python/tools/lib")
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    # Synthetic upgraded tree matching 2787cc171ee3 markers.
    upgraded = tmp_path / "upgraded_sparkinfer"
    shutil.copytree(source / "third_party/sparkinfer", upgraded)
    w4a16 = upgraded / "b12x/moe/_shared/kernels/w4a16"
    (w4a16 / "mixed_trellis.py").write_text(
        (w4a16 / "mixed_trellis.py").read_text(encoding="utf-8")
        + 'CLAMPED_RELU2 = "clamped_relu2"\n'
        + 'ALLOWED = ("relu2", CLAMPED_RELU2)\n'
        + "tier0_fc1_e = 0\n"
        + "fc2_counts_list = []\n",
        encoding="utf-8",
    )
    (w4a16 / "kernel.py").write_text(
        'CLAMPED_RELU2 = "clamped_relu2"\nactivation_is_clamped_relu2 = True\n',
        encoding="utf-8",
    )
    (w4a16 / "fitq_ws_a8.py").write_text(
        (w4a16 / "fitq_ws_a8.py").read_text(encoding="utf-8")
        + 'CLAMPED_RELU2 = "clamped_relu2"\ndef is_gated_moe_activation(x): return False\n',
        encoding="utf-8",
    )

    pinned_real = ROOT / "third_party/sparkinfer"
    script = (
        "import json, pathlib, _sparkinfer_capabilities as caps\n"
        f"old_tree = pathlib.Path({str(source / 'third_party/sparkinfer')!r})\n"
        f"new_tree = pathlib.Path({str(upgraded)!r})\n"
        f"real_pin = pathlib.Path({str(pinned_real)!r})\n"
        "old_err = ''\n"
        "try:\n"
        "    caps.require_routed_ungated_clamped_relu2_fitq(old_tree, 'old-rev')\n"
        "except ValueError as exc:\n"
        "    old_err = str(exc)\n"
        "caps.require_routed_ungated_clamped_relu2_fitq(new_tree, 'new-rev')\n"
        "print(json.dumps({\n"
        "    'old': caps.supports_routed_ungated_clamped_relu2_fitq(old_tree),\n"
        "    'new': caps.supports_routed_ungated_clamped_relu2_fitq(new_tree),\n"
        "    'real_pin': caps.supports_routed_ungated_clamped_relu2_fitq(real_pin),\n"
        "    'old_err': old_err,\n"
        "}))\n"
    )
    res = subprocess.run(
        [sys.executable, "-c", script],
        cwd=source,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr
    payload = json.loads(res.stdout)
    assert payload["old"] is False
    assert payload["new"] is True
    assert payload["real_pin"] is True
    assert "old-rev" in payload["old_err"] and "clamped_relu2" in payload["old_err"]
