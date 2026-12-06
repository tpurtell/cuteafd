"""CPU-only build-script identity and relocatable fixture regression tests."""
from pathlib import Path
import os
import subprocess

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def scripts(tmp_path_factory):
    directory = tmp_path_factory.mktemp("identity-scripts")
    result = {}
    for crate in ("cuteafd-bench", "cuteafd-daemon"):
        binary = directory / crate
        subprocess.run(["rustc", str(ROOT / "rust/crates" / crate / "build.rs"),
                        "--edition=2024", "-o", str(binary)], check=True)
        result[crate] = binary
    return result


def run_script_output(binary, tree, *, manifest=None, output=None, extra_env=None):
    manifest = Path(manifest) if manifest is not None else tree / "rust/crates" / binary.name
    manifest.mkdir(parents=True, exist_ok=True)
    output = Path(output) if output is not None else tree / "out"
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "CARGO_MANIFEST_DIR": str(manifest), "OUT_DIR": str(output),
           "CUTEAFD_BUILD_COMMIT": ""}
    # Avoid inheriting an unrelated git worktree or feature flag from the test runner.
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "CARGO_FEATURE_TEST_SUPPORT"):
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    completed = subprocess.run([str(binary)], env=env, text=True,
                               capture_output=True, check=True)
    lines = completed.stdout.splitlines()
    commit = next((line.split("=", 2)[2] for line in lines
                   if line.startswith("cargo:rustc-env=CUTEAFD_BUILD_COMMIT=")), None)
    rerun_paths = [
        (manifest / raw) if not Path(raw).is_absolute() else Path(raw)
        for line in lines
        if line.startswith("cargo:rerun-if-changed=")
        for raw in (line.split("=", 1)[1],)
    ]
    return commit, output, rerun_paths


def run_script(binary, tree):
    commit, output, _ = run_script_output(binary, tree)
    return commit, output


def _git_env():
    env = {**os.environ, "GIT_AUTHOR_NAME": "Test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
           "GIT_COMMITTER_NAME": "Test", "GIT_COMMITTER_EMAIL": "test@example.invalid"}
    for key in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"):
        env.pop(key, None)
    return env


def _git(cwd, *args):
    return subprocess.run(
        ["git", "-C", str(cwd), *args], env=_git_env(), text=True, capture_output=True, check=True
    ).stdout.strip()


@pytest.mark.parametrize("crate", ["cuteafd-bench", "cuteafd-daemon"])
def test_empty_identity_falls_back_to_git(scripts, tmp_path, crate):
    subprocess.run(["git", "init", "-q", str(tmp_path)], env=_git_env(), check=True)
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "Fixture")
    expected = _git(tmp_path, "rev-parse", "HEAD")
    (tmp_path / "BUILD_IDENTITY.json").write_text("")
    (tmp_path / ".cuteafd-source-revision").write_text("")
    commit, _, rerun_paths = run_script_output(scripts[crate], tmp_path)
    assert commit == expected
    assert rerun_paths and all(path.exists() for path in rerun_paths)


@pytest.mark.parametrize("crate", ["cuteafd-bench", "cuteafd-daemon"])
def test_empty_frozen_identity_is_explicitly_unknown(scripts, tmp_path, crate):
    (tmp_path / "BUILD_IDENTITY.json").write_text("")
    (tmp_path / ".cuteafd-source-revision").write_text("\n")
    commit, _, rerun_paths = run_script_output(scripts[crate], tmp_path)
    assert commit == "unknown"
    assert rerun_paths and all(path.exists() for path in rerun_paths)


def test_generated_fixture_has_no_checkout_path(scripts, tmp_path):
    outputs = []
    for name in ("first", "second"):
        tree = tmp_path / name
        fixture = tree / "scripts/fixtures/agentic-repo"
        fixture.mkdir(parents=True)
        (fixture / "sample.py").write_text('print("escaped \\ content")\n')
        _, output = run_script(scripts["cuteafd-bench"], tree)
        text = (output / "agentic_repo.rs").read_text()
        assert str(tree) not in text
        assert "include_str!" not in text
        outputs.append(text)
    assert outputs[0] == outputs[1]


def test_agentic_repo_skips_rewrite_when_unchanged(scripts, tmp_path):
    fixture = tmp_path / "scripts/fixtures/agentic-repo"
    fixture.mkdir(parents=True)
    sample = fixture / "sample.py"
    sample.write_text("x = 1\n")
    _, output, _ = run_script_output(scripts["cuteafd-bench"], tmp_path)
    generated = output / "agentic_repo.rs"
    assert generated.is_file()
    old_mtime = generated.stat().st_mtime - 120.0
    os.utime(generated, (old_mtime, old_mtime))
    before = generated.stat().st_mtime_ns
    run_script_output(scripts["cuteafd-bench"], tmp_path, output=output)
    assert generated.stat().st_mtime_ns == before
    sample.write_text("x = 2\n")
    run_script_output(scripts["cuteafd-bench"], tmp_path, output=output)
    assert "x = 2" in generated.read_text()


def test_all_workspace_build_scripts_watch_only_existing_paths(tmp_path):
    """Every rust/crates/*/build.rs must emit only existing rerun-if-changed paths across checkout and worktree layouts."""
    build_scripts = sorted((ROOT / "rust/crates").glob("*/build.rs"))
    assert build_scripts
    compiled = {}
    bin_dir = tmp_path / "bins"
    bin_dir.mkdir()
    for script in build_scripts:
        crate = script.parent.name
        binary = bin_dir / crate
        subprocess.run(["rustc", str(script), "--edition=2021", "-o", str(binary)], check=True)
        compiled[crate] = binary

    # 1. Real repository checkout (ROOT): every emitted rerun-if-changed path must exist.
    for crate, binary in compiled.items():
        manifest = ROOT / "rust/crates" / crate
        out = tmp_path / "real-out" / crate
        _, _, rerun_paths = run_script_output(binary, ROOT, manifest=manifest, output=out)
        assert rerun_paths, f"{crate}/build.rs emitted no rerun-if-changed paths"
        missing = [str(p) for p in rerun_paths if not p.exists()]
        assert not missing, f"{crate}/build.rs emitted missing rerun-if-changed paths on checkout: {missing}"
        if not (ROOT / ".cuteafd-source-revision").exists():
            assert all(p.name != ".cuteafd-source-revision" for p in rerun_paths)
        if not (ROOT / "BUILD_IDENTITY.json").exists():
            assert all(p.name != "BUILD_IDENTITY.json" for p in rerun_paths)

    # 2. Linked Git worktree, bare-repo worktree (no common index), and reflog-less worktree (no logs/HEAD).
    origin = tmp_path / "origin"
    origin.mkdir()
    subprocess.run(["git", "init", "-q", str(origin)], env=_git_env(), check=True)
    (origin / "scripts/fixtures/agentic-repo").mkdir(parents=True)
    (origin / "scripts/fixtures/agentic-repo/a.py").write_text("v = 1\n")
    for crate in ("cuteafd-bench", "cuteafd-daemon"):
        (origin / "rust/crates" / crate).mkdir(parents=True)
        (origin / "rust/crates" / crate / "build.rs").write_text("// stub\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "init")
    expected_head = _git(origin, "rev-parse", "HEAD")

    linked_wt = tmp_path / "linked-wt"
    _git(origin, "worktree", "add", "-q", "-b", "wt-linked", str(linked_wt))

    bare = tmp_path / "bare.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(origin), str(bare)], env=_git_env(), check=True)
    assert not (bare / "index").exists()
    bare_wt = tmp_path / "bare-wt"
    _git(bare, "worktree", "add", "-q", "-b", "wt-bare", str(bare_wt))

    no_reflog_wt = tmp_path / "no-reflog-wt"
    _git(origin, "worktree", "add", "-q", "-b", "wt-noreflog", str(no_reflog_wt))
    logs_head = Path(_git(no_reflog_wt, "rev-parse", "--path-format=absolute", "--git-path", "logs/HEAD"))
    if logs_head.exists():
        logs_head.unlink()
    assert not logs_head.exists()

    for label, wt in (("linked", linked_wt), ("bare", bare_wt), ("no-reflog", no_reflog_wt)):
        assert not (wt / ".cuteafd-source-revision").exists()
        assert not (wt / "BUILD_IDENTITY.json").exists()
        common_dir = Path(_git(wt, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve()
        wt_index = Path(_git(wt, "rev-parse", "--path-format=absolute", "--git-path", "index"))
        index_mtime_before = wt_index.stat().st_mtime_ns if wt_index.exists() else None
        for crate in ("cuteafd-bench", "cuteafd-daemon"):
            commit, _, rerun_paths = run_script_output(
                compiled[crate], wt, output=tmp_path / f"out-{label}-{crate}"
            )
            assert commit == expected_head, f"{crate} on {label} worktree got {commit!r}"
            assert rerun_paths, f"{crate} on {label} worktree emitted no rerun-if-changed paths"
            missing = [str(p) for p in rerun_paths if not p.exists()]
            assert not missing, f"{crate} on {label} worktree emitted missing paths: {missing}"
            assert all(p.name not in (".cuteafd-source-revision", "BUILD_IDENTITY.json") for p in rerun_paths)
            # Linked worktrees must never watch the common repo's HEAD or index.
            resolved = {p.resolve() for p in rerun_paths}
            assert (common_dir / "index") not in resolved
            assert (common_dir / "HEAD") not in resolved
            if index_mtime_before is not None:
                assert wt_index.stat().st_mtime_ns == index_mtime_before, (
                    f"{crate}/build.rs modified {wt_index} (missing --no-optional-locks?)"
                )

    # 3. Non-git WIP copy with generated identity/stamp files DOES watch those existing files.
    wip = tmp_path / "wip-copy"
    (wip / "scripts/fixtures/agentic-repo").mkdir(parents=True)
    (wip / "scripts/fixtures/agentic-repo/a.py").write_text("v = 1\n")
    (wip / ".cuteafd-source-revision").write_text("deadbeef1234 dirty\n")
    (wip / "BUILD_IDENTITY.json").write_text('{"remote":"origin","commit":"deadbeef1234","dirty":true}\n')
    for crate, expected_watched in (
        ("cuteafd-daemon", {".cuteafd-source-revision"}),
        ("cuteafd-bench", {"BUILD_IDENTITY.json", ".cuteafd-source-revision"}),
    ):
        commit, _, rerun_paths = run_script_output(compiled[crate], wip, output=tmp_path / f"out-wip-{crate}")
        assert commit == "deadbeef1234"
        assert all(p.exists() for p in rerun_paths)
        assert expected_watched.issubset({p.name for p in rerun_paths})
