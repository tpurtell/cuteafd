"""#1716: build.sh auto-inits, verifies, and syncs third_party/transformers and third_party/tool-eval-bench."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = ROOT / "build.sh"
BUILD_RELEASE_ARTIFACTS = ROOT / "scripts/build/build-release-artifacts.sh"
RUN_RELEASE_BUILD = ROOT / "scripts/build/release/run-release-build.sh"
PLACEMENT_SOURCES = ROOT / "scripts/build/placement-sources.json"

GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "cuteafd tests",
    "GIT_AUTHOR_EMAIL": "tests@example.invalid",
    "GIT_COMMITTER_NAME": "cuteafd tests",
    "GIT_COMMITTER_EMAIL": "tests@example.invalid",
}
HERMETIC_LOCAL_GIT = {
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_SYSTEM": os.devnull,
    # Forbid all remote/network transports while allowing local temp bare repos.
    "GIT_CONFIG_COUNT": "2",
    "GIT_CONFIG_KEY_0": "protocol.allow",
    "GIT_CONFIG_VALUE_0": "never",
    "GIT_CONFIG_KEY_1": "protocol.file.allow",
    "GIT_CONFIG_VALUE_1": "always",
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", *args],
        cwd=cwd,
        text=True,
        capture_output=True,
        env={**minimal_env(), **GIT_IDENTITY, **HERMETIC_LOCAL_GIT},
    )
    if check and result.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed:\n{result.stderr}")
    return result


def _seed_bare_repo(root: Path, name: str, files: dict[str, str]) -> tuple[Path, str]:
    bare = root / f"{name}.git"
    _git(root, "init", "-q", "--bare", "-b", "main", str(bare))
    work = root / f"{name}.work"
    _git(root, "clone", "-q", str(bare), str(work))
    for rel, text in files.items():
        target = work / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    _git(work, "add", ".")
    _git(work, "commit", "-qm", f"seed {name}")
    _git(work, "push", "-q", "origin", "main")
    rev = _git(work, "rev-parse", "HEAD").stdout.strip()
    return bare, rev


def _extract_prepare_fn() -> str:
    text = BUILD_SH.read_text(encoding="utf-8")
    start = text.index("prepare_pinned_source_dependencies() {")
    end = text.index("\n}\n", start) + 3
    return text[start:end]


def _make_verified_source_tree(root: Path) -> dict[str, Path]:
    """Build minimal valid metadata-free trees + locks for all 4 pinned submodules."""
    sb = root / "scripts/build"
    sb.mkdir(parents=True, exist_ok=True)
    for script_name in (
        "verify-sparkinfer-source.py",
        "verify-xgrammar-source.py",
        "verify-transformers-source.py",
        "verify-tool-eval-source.py",
        "verify-release-source-manifest.py",
    ):
        shutil.copy2(ROOT / "scripts/build" / script_name, sb / script_name)

    v_spark = _load_module("v_spark_1716", sb / "verify-sparkinfer-source.py")
    v_xgram = _load_module("v_xgram_1716", sb / "verify-xgrammar-source.py")
    v_trans = _load_module("v_trans_1716", sb / "verify-transformers-source.py")
    v_teval = _load_module("v_teval_1716", sb / "verify-tool-eval-source.py")

    tp = root / "third_party"

    spark = tp / "sparkinfer"
    (spark / "b12x").mkdir(parents=True)
    (spark / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (spark / "pyproject.toml").write_text('[project]\nname = "b12x"\nversion = "1.0.0"\n', encoding="utf-8")
    (spark / "b12x/__init__.py").write_text('__version__ = "1.0.0"\n', encoding="utf-8")
    (tp / "sparkinfer.lock.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/tpurtell/sparkinfer-glmrt.git",
                "revision": "1" * 40,
                "source_tree_sha256": v_spark.source_tree_sha256(spark),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    xgram = tp / "xgrammar"
    (xgram / "include/xgrammar").mkdir(parents=True)
    (xgram / "cpp").mkdir(parents=True)
    (xgram / "3rdparty/picojson").mkdir(parents=True)
    (xgram / "3rdparty/dlpack/include/dlpack").mkdir(parents=True)
    (xgram / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (xgram / "include/xgrammar/compiler.h").write_text("// compiler\n", encoding="utf-8")
    (xgram / "cpp/grammar_compiler.cc").write_text("// cc\n", encoding="utf-8")
    (xgram / "3rdparty/picojson/picojson.h").write_text("// picojson\n", encoding="utf-8")
    (xgram / "3rdparty/dlpack/include/dlpack/dlpack.h").write_text("// dlpack\n", encoding="utf-8")
    (tp / "xgrammar.lock.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/mlc-ai/xgrammar.git",
                "revision": "2" * 40,
                "dlpack_revision": "3" * 40,
                "source_tree_sha256": v_xgram.source_tree_sha256(xgram),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    trans = tp / "transformers"
    (trans / "src/transformers/models/glm5_next").mkdir(parents=True)
    (trans / ".ai").mkdir(parents=True)
    (trans / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (trans / "pyproject.toml").write_text('[project]\nname = "transformers"\n', encoding="utf-8")
    (trans / "src/transformers/__init__.py").write_text('__version__ = "5.0.0"\n', encoding="utf-8")
    (trans / "src/transformers/models/glm5_next/modeling_glm5_next.py").write_text("M = 1\n", encoding="utf-8")
    (trans / "src/transformers/models/glm5_next/image_processing_pil_glm5_next.py").write_text(
        "P = 1\n", encoding="utf-8"
    )
    (trans / ".ai/AGENTS.md").write_text("agents\n", encoding="utf-8")
    # Exercise in-tree symlink preservation across release_sync and manifest verification.
    (trans / "AGENTS.md").symlink_to(".ai/AGENTS.md")
    (tp / "transformers.lock.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/malaiwah/transformers.git",
                "revision": "4" * 40,
                "source_tree_sha256": v_trans.source_tree_sha256(trans),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    teval = tp / "tool-eval-bench"
    (teval / "src/tool_eval_bench").mkdir(parents=True)
    (teval / "LICENSE").write_text("MIT\n", encoding="utf-8")
    (teval / "pyproject.toml").write_text(
        '[project]\nname = "tool-eval-bench"\nversion = "2.3.1"\n', encoding="utf-8"
    )
    (teval / "src/tool_eval_bench/__init__.py").write_text('__version__ = "2.3.1"\n', encoding="utf-8")
    (tp / "tool-eval-bench.lock.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/SeraphimSerapis/tool-eval-bench.git",
                "revision": "5" * 40,
                "source_tree_sha256": v_teval.source_tree_sha256(teval),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return {
        "sparkinfer": spark,
        "xgrammar": xgram,
        "transformers": trans,
        "tool-eval-bench": teval,
    }


def test_prepare_pinned_source_dependencies_auto_inits_all_four_submodules_in_fresh_worktree(
    tmp_path: Path,
) -> None:
    """Reproduces #43895: a fresh git worktree gets all 4 release submodules + dlpack initialized."""
    dlpack_bare, dlpack_rev = _seed_bare_repo(
        tmp_path, "dlpack", {"include/dlpack/dlpack.h": "// dlpack\n"}
    )
    spark_bare, spark_rev = _seed_bare_repo(
        tmp_path, "sparkinfer", {"b12x/__init__.py": "__version__ = '1.0'\n"}
    )
    trans_bare, trans_rev = _seed_bare_repo(
        tmp_path,
        "transformers",
        {
            "src/transformers/__init__.py": "__version__ = '5.0'\n",
            "src/transformers/models/glm5_next/modeling_glm5_next.py": "M = 1\n",
            "src/transformers/models/glm5_next/image_processing_pil_glm5_next.py": "P = 1\n",
        },
    )
    teval_bare, teval_rev = _seed_bare_repo(
        tmp_path,
        "tool-eval-bench",
        {
            "pyproject.toml": '[project]\nname = "tool-eval-bench"\n',
            "src/tool_eval_bench/__init__.py": "__version__ = '2.3.1'\n",
        },
    )

    # Seed xgrammar with nested 3rdparty/dlpack submodule.
    xgram_work = tmp_path / "xgrammar.work"
    _git(tmp_path, "init", "-q", "-b", "main", str(xgram_work))
    (xgram_work / "include/xgrammar").mkdir(parents=True)
    (xgram_work / "include/xgrammar/compiler.h").write_text("// xgrammar\n", encoding="utf-8")
    _git(xgram_work, "add", ".")
    _git(xgram_work, "commit", "-qm", "base xgrammar")
    _git(xgram_work, "submodule", "add", "-q", str(dlpack_bare), "3rdparty/dlpack")
    _git(xgram_work, "commit", "-qm", "add dlpack")
    xgram_bare = tmp_path / "xgrammar.git"
    _git(tmp_path, "init", "-q", "--bare", "-b", "main", str(xgram_bare))
    _git(xgram_work, "push", "-q", str(xgram_bare), "main")
    xgram_rev = _git(xgram_work, "rev-parse", "HEAD").stdout.strip()

    # Seed superproject with all four release submodules.
    super_repo = tmp_path / "super"
    _git(tmp_path, "init", "-q", "-b", "main", str(super_repo))
    for path, url in (
        ("third_party/sparkinfer", spark_bare),
        ("third_party/xgrammar", xgram_bare),
        ("third_party/transformers", trans_bare),
        ("third_party/tool-eval-bench", teval_bare),
    ):
        _git(super_repo, "submodule", "add", "-q", str(url), path)
    _git(super_repo, "commit", "-qm", "pin release submodules")

    # Create a fresh linked worktree (none of the submodules are initialized yet).
    wt = tmp_path / "work/v10-rc1-build"
    _git(super_repo, "worktree", "add", "-q", "--detach", str(wt), "HEAD")
    assert not (wt / "third_party/transformers/src/transformers/__init__.py").exists()
    assert not (wt / "third_party/tool-eval-bench/src/tool_eval_bench/__init__.py").exists()

    script = (
        "set -euo pipefail\n"
        'release_die() { echo "cuteafd release: $*" >&2; exit 2; }\n'
        + _extract_prepare_fn()
        + "\nprepare_pinned_source_dependencies\n"
    )
    res = subprocess.run(
        ["bash", "-c", script],
        env={**minimal_env(), **GIT_IDENTITY, **HERMETIC_LOCAL_GIT, "repo_root": str(wt)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr

    assert _git(wt / "third_party/sparkinfer", "rev-parse", "HEAD").stdout.strip() == spark_rev
    assert _git(wt / "third_party/xgrammar", "rev-parse", "HEAD").stdout.strip() == xgram_rev
    assert _git(wt / "third_party/xgrammar/3rdparty/dlpack", "rev-parse", "HEAD").stdout.strip() == dlpack_rev
    assert _git(wt / "third_party/transformers", "rev-parse", "HEAD").stdout.strip() == trans_rev
    assert _git(wt / "third_party/tool-eval-bench", "rev-parse", "HEAD").stdout.strip() == teval_rev
    assert (wt / "third_party/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py").is_file()
    assert (wt / "third_party/transformers/src/transformers/models/glm5_next/image_processing_pil_glm5_next.py").is_file()
    assert (wt / "third_party/tool-eval-bench/pyproject.toml").is_file()
    assert (wt / "third_party/tool-eval-bench/src/tool_eval_bench/__init__.py").is_file()

    # Also verify a drifted transformers / tool-eval-bench checkout is snapped back to the pin.
    for sub_name, extra_file in (
        ("transformers", "src/transformers/drift.py"),
        ("tool-eval-bench", "src/tool_eval_bench/drift.py"),
    ):
        sub_dir = wt / "third_party" / sub_name
        (sub_dir / extra_file).write_text("DRIFT = 1\n", encoding="utf-8")
        _git(sub_dir, "add", extra_file)
        _git(sub_dir, "commit", "-qm", "drift off pin")
    res_snap = subprocess.run(
        ["bash", "-c", script],
        env={**minimal_env(), **GIT_IDENTITY, **HERMETIC_LOCAL_GIT, "repo_root": str(wt)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res_snap.returncode == 0, res_snap.stdout + res_snap.stderr
    assert _git(wt / "third_party/transformers", "rev-parse", "HEAD").stdout.strip() == trans_rev
    assert _git(wt / "third_party/tool-eval-bench", "rev-parse", "HEAD").stdout.strip() == teval_rev


@pytest.mark.parametrize(
    "missing_rel,expected_msg",
    [
        ("third_party/sparkinfer/b12x/__init__.py", "SparkInfer source is missing"),
        ("third_party/xgrammar/include/xgrammar/compiler.h", "XGrammar source is missing"),
        ("third_party/xgrammar/3rdparty/dlpack/include/dlpack/dlpack.h", "XGrammar DLPack source is missing"),
        ("third_party/transformers/src/transformers/__init__.py", "Transformers source is missing"),
        (
            "third_party/transformers/src/transformers/models/glm5_next/modeling_glm5_next.py",
            "Transformers source is missing",
        ),
        (
            "third_party/transformers/src/transformers/models/glm5_next/image_processing_pil_glm5_next.py",
            "Transformers source is missing",
        ),
        ("third_party/tool-eval-bench/pyproject.toml", "tool-eval-bench source is missing"),
        ("third_party/tool-eval-bench/src/tool_eval_bench/__init__.py", "tool-eval-bench source is missing"),
    ],
)
def test_prepare_pinned_source_dependencies_fails_closed_when_required_files_missing(
    tmp_path: Path, missing_rel: str, expected_msg: str
) -> None:
    """Metadata-free snapshot (no .git) fails closed if any required submodule file is absent."""
    snap = tmp_path / "snapshot"
    _make_verified_source_tree(snap)

    script = (
        "set -euo pipefail\n"
        'release_die() { echo "cuteafd release: $*" >&2; exit 2; }\n'
        + _extract_prepare_fn()
        + "\nprepare_pinned_source_dependencies\n"
    )
    ok = subprocess.run(
        ["bash", "-c", script],
        env={**minimal_env(), "repo_root": str(snap)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ok.returncode == 0, ok.stderr

    (snap / missing_rel).unlink()
    bad = subprocess.run(
        ["bash", "-c", script],
        env={**minimal_env(), "repo_root": str(snap)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad.returncode == 2, (bad.returncode, bad.stdout, bad.stderr)
    assert expected_msg in bad.stderr


def test_build_sh_host_and_spark_dev_phase_verify_transformers_and_tool_eval_locks(
    tmp_path: Path,
) -> None:
    """Both build.sh host verification and Spark remote dev-phase verification enforce all locks."""
    build_text = BUILD_SH.read_text(encoding="utf-8")

    # 1. Host-side verification block (between verify_local_source_manifest and engine_revision_override).
    host_start = build_text.index("verify_local_source_manifest\nsparkinfer_commit=") + len(
        "verify_local_source_manifest\n"
    )
    host_end = build_text.index("\nengine_revision_override=", host_start)
    host_block = build_text[host_start:host_end]

    repo = tmp_path / "repo"
    trees = _make_verified_source_tree(repo)

    host_script = "set -euo pipefail\n" + host_block + '\nprintf "rev=%s\\n" "$sparkinfer_commit"\n'
    res_ok = subprocess.run(
        ["bash", "-c", host_script],
        env={**minimal_env(), "repo_root": str(repo)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert f"rev={'1' * 40}" in res_ok.stdout

    # Mutate transformers -> must fail closed.
    modeling = trees["transformers"] / "src/transformers/models/glm5_next/modeling_glm5_next.py"
    orig_modeling = modeling.read_text(encoding="utf-8")
    modeling.write_text("M = 999\n", encoding="utf-8")
    res_bad_trans = subprocess.run(
        ["bash", "-c", host_script],
        env={**minimal_env(), "repo_root": str(repo)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_bad_trans.returncode != 0
    assert "Transformers source content does not match lock" in res_bad_trans.stderr
    modeling.write_text(orig_modeling, encoding="utf-8")

    # Mutate tool-eval-bench -> must fail closed.
    teval_init = trees["tool-eval-bench"] / "src/tool_eval_bench/__init__.py"
    orig_teval = teval_init.read_text(encoding="utf-8")
    teval_init.write_text('__version__ = "9.9.9"\n', encoding="utf-8")
    res_bad_teval = subprocess.run(
        ["bash", "-c", host_script],
        env={**minimal_env(), "repo_root": str(repo)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_bad_teval.returncode != 0
    assert "tool-eval-bench source content does not match the lock" in res_bad_teval.stderr
    teval_init.write_text(orig_teval, encoding="utf-8")

    # 2. Spark remote dev-phase block inside build_spark_release_leg.
    dev_start = build_text.index('if [[ "$phase" == dev ]]; then\n')
    dev_end = build_text.index("\nelse\n", dev_start)
    dev_block = build_text[dev_start:dev_end] + "\nfi\n"
    # Stub select-dev-image.py so only the real source verifiers execute.
    (repo / "scripts/build/select-dev-image.py").write_text("print('dev:arm64')\n", encoding="utf-8")
    dev_env = {
        **minimal_env(),
        "phase": "dev",
        "remote_dir": str(repo),
        "engine_commit": "a" * 40,
        "dev_manifest": str(tmp_path / "dev-manifest.json"),
    }
    res_dev_ok = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", dev_block],
        cwd=repo,
        env=dev_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_dev_ok.returncode == 0, res_dev_ok.stderr

    # Stale bytecode in tool-eval-bench on Spark must be rejected (--require-no-python-cache).
    stale_pyc = trees["tool-eval-bench"] / "src/tool_eval_bench/__pycache__/stale.pyc"
    stale_pyc.parent.mkdir(parents=True)
    stale_pyc.write_bytes(b"stale")
    res_dev_cache = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", dev_block],
        cwd=repo,
        env=dev_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_dev_cache.returncode != 0
    assert "metadata-free source contains a Python cache" in res_dev_cache.stderr
    shutil.rmtree(stale_pyc.parent)

    # Mutated transformers on Spark must fail closed.
    modeling.write_text("M = 42\n", encoding="utf-8")
    res_dev_trans = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", dev_block],
        cwd=repo,
        env=dev_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_dev_trans.returncode != 0
    assert "Transformers source content does not match lock" in res_dev_trans.stderr


def test_build_sh_spark_release_sync_reconciles_all_four_pinned_submodules(tmp_path: Path) -> None:
    """Real release_sync block deletes stale caches/.git under all 4 pinned submodules on Spark."""
    if not shutil.which("rsync"):
        pytest.skip("rsync not installed")

    build_text = BUILD_SH.read_text(encoding="utf-8")
    sync_start = build_text.index("release_sync --delete \\\n")
    sync_end = build_text.index("\nverify_remote_source_manifest\n", sync_start)
    sync_block = build_text[sync_start:sync_end]

    repo = tmp_path / "repo"
    remote = tmp_path / "remote"
    trees = _make_verified_source_tree(repo)
    remote.mkdir()

    # Add local caches/.git in repo (must be excluded from sync).
    for name, tree in trees.items():
        (tree / ".git").write_text("gitdir: /host-only/modules/" + name + "\n", encoding="utf-8")
        cache = tree / "__pycache__"
        cache.mkdir()
        (cache / "local.cpython-312.pyc").write_bytes(b"local")

    # Pre-populate remote with stale excluded files (caches + .git) under all 4 pinned trees
    # plus a live .cuteafd-release file outside third_party that broad sync must preserve.
    (remote / ".cuteafd-release").mkdir(parents=True)
    (remote / ".cuteafd-release/keep.txt").write_text("keep\n", encoding="utf-8")
    for name in ("sparkinfer", "xgrammar", "transformers", "tool-eval-bench"):
        stale_dir = remote / "third_party" / name
        (stale_dir / "__pycache__").mkdir(parents=True)
        (stale_dir / "__pycache__/stale.pyc").write_bytes(b"stale")
        (stale_dir / "stale.pyo").write_bytes(b"stale")
        (stale_dir / ".git").write_text("stale gitfile\n", encoding="utf-8")
    for name in ("sparkinfer", "transformers", "tool-eval-bench"):
        stale_dir = remote / "third_party" / name
        for d in (".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv-old"):
            (stale_dir / d).mkdir(parents=True)
            (stale_dir / d / "stale").write_text("stale\n", encoding="utf-8")

    # Record manifest of repo BEFORE sync, then run build.sh's real release_sync block locally.
    manifest = tmp_path / "source.sha256"
    subprocess.run(
        [
            sys.executable,
            str(repo / "scripts/build/verify-release-source-manifest.py"),
            "--source",
            str(repo),
            "--write",
            str(manifest),
        ],
        check=True,
    )

    shim = (
        "set -euo pipefail\n"
        'release_sync() {\n'
        '  local args=() a\n'
        '  for a in "$@"; do args+=("${a#seed:}"); done\n'
        '  rsync -a "${args[@]}"\n'
        '}\n'
    )
    res = subprocess.run(
        ["bash", "-c", shim + sync_block],
        env={
            **minimal_env(),
            "repo_root": str(repo),
            "seed_host": "seed",
            "remote_dir": str(remote),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stderr

    # Broad sync preserved .cuteafd-release/keep.txt.
    assert (remote / ".cuteafd-release/keep.txt").read_text(encoding="utf-8") == "keep\n"
    # Every stale excluded cache and .git under all 4 pinned submodules was purged.
    for name in ("sparkinfer", "xgrammar", "transformers", "tool-eval-bench"):
        r_tree = remote / "third_party" / name
        assert not (r_tree / ".git").exists(), f"stale .git survived in {name}"
        assert not (r_tree / "__pycache__").exists(), f"stale __pycache__ survived in {name}"
        assert not (r_tree / "stale.pyo").exists(), f"stale .pyo survived in {name}"
    for name in ("sparkinfer", "transformers", "tool-eval-bench"):
        r_tree = remote / "third_party" / name
        for d in (".mypy_cache", ".pytest_cache", ".ruff_cache", ".venv-old"):
            assert not (r_tree / d).exists(), f"stale {d} survived in {name}"

    # Symlink in transformers preserved and every verifier + source manifest passes on remote!
    assert (remote / "third_party/transformers/AGENTS.md").is_symlink()
    subprocess.run(
        [
            sys.executable,
            str(remote / "scripts/build/verify-release-source-manifest.py"),
            "--source",
            str(remote),
            "--manifest",
            str(manifest),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(remote / "scripts/build/verify-sparkinfer-source.py"),
            "--source",
            str(remote / "third_party/sparkinfer"),
            "--lock",
            str(remote / "third_party/sparkinfer.lock.json"),
            "--require-no-python-cache",
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(remote / "scripts/build/verify-transformers-source.py"),
            "--source",
            str(remote / "third_party/transformers"),
            "--lock",
            str(remote / "third_party/transformers.lock.json"),
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(remote / "scripts/build/verify-tool-eval-source.py"),
            "--source",
            str(remote / "third_party/tool-eval-bench"),
            "--lock",
            str(remote / "third_party/tool-eval-bench.lock.json"),
            "--require-no-python-cache",
        ],
        check=True,
    )


@pytest.mark.parametrize("role", ["coordinator", "expert"])
def test_build_release_artifacts_verifies_transformers_before_and_after_tar(
    tmp_path: Path, role: str
) -> None:
    """build-release-artifacts.sh verifies third_party/transformers pre-tar and post-tar in both roles."""
    script = BUILD_RELEASE_ARTIFACTS.read_text(encoding="utf-8")
    start = script.index('python3 "$source_dir/scripts/build/verify-sparkinfer-source.py"')
    end = script.index('\nif [[ "${CUTEAFD_BUILD_CACHES:-on}" == off ]]; then', start)
    block = script[start:end]

    source = tmp_path / "source"
    build_root_parent = tmp_path / "build-root"
    build_root_parent.mkdir()
    trees = _make_verified_source_tree(source)

    env = {
        **minimal_env(),
        "source_dir": str(source),
        "build_root_parent": str(build_root_parent),
        "xgrammar": "ON" if role == "coordinator" else "OFF",
    }
    res_ok = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", block],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert res_ok.stdout.count("verified Transformers revision=") == 2

    # Mutate transformers -> fails closed before tar / Cargo.
    (trees["transformers"] / "src/transformers/models/glm5_next/modeling_glm5_next.py").write_text(
        "M = 2\n", encoding="utf-8"
    )
    res_bad = subprocess.run(
        ["bash", "-euo", "pipefail", "-c", block],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_bad.returncode != 0
    assert "Transformers source content does not match lock" in res_bad.stderr


def test_run_release_build_preflight_verifies_transformers_and_tool_eval(tmp_path: Path) -> None:
    """run-release-build.sh host preflight verifies transformers and tool-eval-bench locks too."""
    text = RUN_RELEASE_BUILD.read_text(encoding="utf-8")
    start = text.index('preflight_note=""')
    end = text.index('\n{\n  echo "=====', start)
    block = text[start:end]

    source = tmp_path / "source"
    trees = _make_verified_source_tree(source)
    runner = (
        "set -euo pipefail\n"
        'die() { echo "run-release-build: $*" >&2; exit 2; }\n'
        + block
        + '\nprintf "%s\\n" "$preflight_note"\n'
    )
    res_ok = subprocess.run(
        ["bash", "-c", runner],
        env={**minimal_env(), "source_dir": str(source)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert f"Transformers:{'4' * 40}" in res_ok.stdout
    assert f"tool-eval-bench:{'5' * 40}" in res_ok.stdout

    # Mutate tool-eval-bench -> preflight refuses immediately.
    (trees["tool-eval-bench"] / "src/tool_eval_bench/__init__.py").write_text("bad\n", encoding="utf-8")
    res_bad = subprocess.run(
        ["bash", "-c", runner],
        env={**minimal_env(), "source_dir": str(source)},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res_bad.returncode == 2
    assert "source preflight failed (tool-eval-bench pin)" in res_bad.stderr


def test_build_sh_dry_run_never_touches_submodules(tmp_path: Path) -> None:
    """build.sh --dry-run succeeds even without initialized submodules and never runs git submodule."""
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir()
    git_log = tmp_path / "git-calls.log"
    real_git = shutil.which("git")
    assert real_git is not None
    (stub_bin / "git").write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{git_log}"\nexec "{real_git}" "$@"\n',
        encoding="utf-8",
    )
    (stub_bin / "git").chmod(0o755)
    for name in ("docker", "ssh", "rsync", "sha256sum", "install"):
        real = shutil.which(name)
        target = stub_bin / name
        if real:
            target.symlink_to(real)
        else:
            target.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            target.chmod(0o755)

    cfg = tmp_path / "test.config"
    cfg.write_text(
        "COORDINATOR_DOCKER_INFERENCE=ghcr.io/tpurtell/cuteafd-coordinator:v10-test\n"
        "SPARK_EXPERT_DOCKER_INFERENCE=ghcr.io/tpurtell/cuteafd-spark-expert:v10-test\n"
        "SPARK_COUNT=1\n"
        "SPARK_0_HOST=spark-0.example\n"
        "SPARK_0_LANE_A=192.0.2.1\n",
        encoding="utf-8",
    )
    env = {
        k: v
        for k, v in minimal_env().items()
        if not k.startswith("CUTEAFD_RELEASE_")
    }
    env["PATH"] = f"{stub_bin}{os.pathsep}{env['PATH']}"
    res = subprocess.run(
        ["bash", str(BUILD_SH), "--config", str(cfg), "--scope", "explicit", "--dry-run"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    assert "Build dry-run passed; no image, container, SSH or submodule was touched." in res.stdout
    if git_log.exists():
        assert "submodule" not in git_log.read_text(encoding="utf-8")


def test_zero_overlap_with_placement_sources() -> None:
    """None of the #1716 files overlap scripts/build/placement-sources.json."""
    doc = json.loads(PLACEMENT_SOURCES.read_text(encoding="utf-8"))
    tracked: set[str] = set()
    for values in doc.get("compiled", {}).values():
        tracked.update(values)
    for entry in doc.get("selection", {}).values():
        tracked.update(entry.get("files", []))
    for rel in (
        "build.sh",
        "scripts/build/build-release-artifacts.sh",
        "scripts/build/release/run-release-build.sh",
        "scripts/tests/test_release_pinned_submodules.py",
    ):
        assert rel not in tracked, f"{rel} unexpectedly overlaps placement-sources.json"
