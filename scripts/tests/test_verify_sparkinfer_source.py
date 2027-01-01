from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment


SCRIPT = Path(__file__).parents[1] / "build/verify-sparkinfer-source.py"
BOOTSTRAP = Path(__file__).parents[2] / "python" / "tools" / "lib" / "_pinned_sparkinfer.py"
SPEC = importlib.util.spec_from_file_location("verify_sparkinfer_source", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
VERIFIER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(VERIFIER)


def make_source(root: Path) -> Path:
    source = root / "sparkinfer"
    package = source / "b12x"
    package.mkdir(parents=True)
    (source / "LICENSE").write_text("Apache-2.0 fixture\n", encoding="utf-8")
    (source / "pyproject.toml").write_text(
        '[project]\nname = "b12x"\nversion = "1.1.0"\n',
        encoding="utf-8",
    )
    (package / "__init__.py").write_text(
        '__version__ = "1.1.0"\n', encoding="utf-8"
    )
    (package / "kernel.py").write_text("VALUE = 1\n", encoding="utf-8")
    return source


def write_lock(
    source: Path,
    path: Path,
    *,
    revision: str = "1" * 40,
    repository: str = "https://github.com/tpurtell/sparkinfer-cuteafd",
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": repository,
                "revision": revision,
                "source_tree_sha256": VERIFIER.source_tree_sha256(source),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def git(source: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", os.fspath(source), *args],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def test_run_git_trusts_only_the_exact_resolved_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "parent" / ".." / "sparkinfer"
    resolved = source.resolve()
    calls: list[list[str]] = []

    def fake_run(command: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="revision\n", stderr="")

    monkeypatch.setattr(VERIFIER.subprocess, "run", fake_run)

    assert VERIFIER._run_git(source, "rev-parse", "HEAD") == "revision"
    assert calls == [
        [
            "git",
            "-c",
            f"safe.directory={resolved}",
            "-C",
            os.fspath(resolved),
            "rev-parse",
            "HEAD",
        ]
    ]


def test_metadata_free_tree_matches_lock_and_rejects_mutation(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    lock = tmp_path / "sparkinfer.lock.json"
    write_lock(source, lock)

    verified = VERIFIER.verify(source, lock)
    assert verified["revision"] == "1" * 40

    (source / "b12x" / "kernel.py").write_text(
        "VALUE = 2\n", encoding="utf-8"
    )
    with pytest.raises(VERIFIER.VerificationError, match="does not match"):
        VERIFIER.verify(source, lock)


def test_native_extension_cannot_hide_from_archive_digest(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    before = VERIFIER.source_tree_sha256(source)
    (source / "b12x" / "kernel.so").write_bytes(b"untrusted extension")
    assert VERIFIER.source_tree_sha256(source) != before


def test_generated_directory_names_are_ignored_only_at_the_root(
    tmp_path: Path,
) -> None:
    source = make_source(tmp_path)
    before = VERIFIER.source_tree_sha256(source)
    nested = source / "b12x" / "build"
    nested.mkdir()
    (nested / "kernel.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert VERIFIER.source_tree_sha256(source) != before


def test_generated_cache_directories_do_not_change_digest(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    before = VERIFIER.source_tree_sha256(source)
    cache = source / "b12x" / "__pycache__"
    cache.mkdir()
    (cache / "kernel.cpython-312.pyc").write_bytes(b"generated")
    egg_info = source / "sparkinfer.egg-info"
    egg_info.mkdir()
    (egg_info / "PKG-INFO").write_text("generated\n", encoding="utf-8")
    assert VERIFIER.source_tree_sha256(source) == before


@pytest.mark.parametrize(
    "relative",
    (
        Path("sparkinfer/__pycache__/kernel.cpython-312.pyc"),
        Path("sparkinfer/.mypy_cache/kernel.json"),
        Path("sparkinfer/.pytest_cache/nodeids"),
        Path("sparkinfer/.ruff_cache/cache"),
        Path("sparkinfer/kernel.pyo"),
    ),
)
def test_metadata_free_source_rejects_python_caches(
    tmp_path: Path, relative: Path
) -> None:
    source = make_source(tmp_path)
    path = source / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"generated")

    with pytest.raises(
        VERIFIER.VerificationError,
        match="metadata-free source contains a Python cache",
    ):
        VERIFIER.require_no_python_cache(source)


def test_digest_tracks_executable_mode_and_symlink_target(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    kernel = source / "b12x" / "kernel.py"
    link = source / "selected.py"
    link.symlink_to("sparkinfer/kernel.py")
    initial = VERIFIER.source_tree_sha256(source)

    kernel.chmod(0o755)
    executable = VERIFIER.source_tree_sha256(source)
    assert executable != initial

    link.unlink()
    link.symlink_to("b12x/__init__.py")
    assert VERIFIER.source_tree_sha256(source) != executable


def test_source_symlink_cannot_escape_archive_root(tmp_path: Path) -> None:
    source = make_source(tmp_path)
    (source / "outside.py").symlink_to("../outside.py")
    with pytest.raises(VERIFIER.VerificationError, match="escapes"):
        VERIFIER.source_tree_sha256(source)


def test_git_checkout_requires_locked_revision_cleanliness_and_origin(
    tmp_path: Path,
) -> None:
    source = make_source(tmp_path)
    git(source, "init", "-q")
    git(source, "add", ".")
    git(
        source,
        "-c",
        "user.name=CUTEAFD test",
        "-c",
        "user.email=cuteafd-test@example.invalid",
        "commit",
        "-qm",
        "fixture",
    )
    git(
        source,
        "remote",
        "add",
        "origin",
        "git@github.com:tpurtell/sparkinfer-cuteafd.git",
    )
    revision = git(source, "rev-parse", "HEAD")
    lock = tmp_path / "sparkinfer.lock.json"
    write_lock(source, lock, revision=revision)
    VERIFIER.verify(source, lock)

    nested_gitfile = source / "b12x" / "nested" / ".git"
    nested_gitfile.parent.mkdir()
    nested_gitfile.write_text(
        "gitdir: /host-only/submodule/metadata\n", encoding="utf-8"
    )
    archive = tmp_path / "archive"
    archive.mkdir()
    tar_payload = subprocess.run(
        [
            "tar",
            "-C",
            os.fspath(source),
            "--exclude=.git",
            "--exclude=*/.git",
            "-cf",
            "-",
            ".",
        ],
        check=True,
        stdout=subprocess.PIPE,
    ).stdout
    subprocess.run(
        ["tar", "-C", os.fspath(archive), "-xf", "-"],
        check=True,
        input=tar_payload,
    )
    assert not (archive / ".git").exists()
    assert not (archive / "sparkinfer" / "nested" / ".git").exists()
    VERIFIER.verify(archive, lock)
    nested_gitfile.unlink()
    nested_gitfile.parent.rmdir()

    cache = source / "b12x" / "__pycache__"
    cache.mkdir()
    (cache / "untracked.pyc").write_bytes(b"dirty")
    with pytest.raises(VERIFIER.VerificationError, match="source changes"):
        VERIFIER.verify(source, lock)
    (cache / "untracked.pyc").unlink()
    cache.rmdir()

    git(source, "remote", "set-url", "origin", "https://example.invalid/fork.git")
    with pytest.raises(VERIFIER.VerificationError, match="origin"):
        VERIFIER.verify(source, lock)


def test_invalid_package_metadata_is_reported_without_a_traceback(
    tmp_path: Path,
) -> None:
    source = make_source(tmp_path)
    (source / "pyproject.toml").write_text("[project\n", encoding="utf-8")
    lock = tmp_path / "sparkinfer.lock.json"
    write_lock(source, lock)
    with pytest.raises(VERIFIER.VerificationError, match="package metadata"):
        VERIFIER.verify(source, lock)


def test_cli_can_require_import_from_verified_source(tmp_path: Path) -> None:
    source = make_source(tmp_path / "verified")
    lock = tmp_path / "sparkinfer.lock.json"
    write_lock(source, lock)
    env = minimal_env()
    env["PYTHONPATH"] = os.fspath(source)

    result = subprocess.run(
        [
            os.fspath(SCRIPT),
            "--source",
            os.fspath(source),
            "--lock",
            os.fspath(lock),
            "--assert-import-source",
        ],
        check=False,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert f"import={source / 'b12x' / '__init__.py'}" in result.stdout


def test_cli_can_require_cache_free_metadata_source(tmp_path: Path) -> None:
    source = make_source(tmp_path / "verified")
    lock = tmp_path / "sparkinfer.lock.json"
    write_lock(source, lock)
    cache = source / "b12x" / "__pycache__"
    cache.mkdir()
    (cache / "kernel.cpython-312.pyc").write_bytes(b"ignored bytecode")

    normal = subprocess.run(
        [
            os.fspath(SCRIPT),
            "--source",
            os.fspath(source),
            "--lock",
            os.fspath(lock),
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    guarded = subprocess.run(
        [
            os.fspath(SCRIPT),
            "--source",
            os.fspath(source),
            "--lock",
            os.fspath(lock),
            "--require-no-python-cache",
        ],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert normal.returncode == 0, normal.stderr
    assert guarded.returncode == 2
    assert "metadata-free source contains a Python cache" in guarded.stderr


def test_cli_rejects_import_outside_verified_source(tmp_path: Path) -> None:
    source = make_source(tmp_path / "verified")
    other_source = make_source(tmp_path / "other")
    lock = tmp_path / "sparkinfer.lock.json"
    write_lock(source, lock)
    env = minimal_env()
    env["PYTHONPATH"] = os.fspath(other_source)

    result = subprocess.run(
        [
            os.fspath(SCRIPT),
            "--source",
            os.fspath(source),
            "--lock",
            os.fspath(lock),
            "--assert-import-source",
        ],
        check=False,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert result.returncode == 2
    assert "resolves outside the verified source tree" in result.stderr


def test_standalone_bootstrap_honors_explicit_verified_source(
    tmp_path: Path,
) -> None:
    source = make_source(tmp_path / "verified")
    module = source / "b12x" / "_lib" / "aot_host.py"
    module.parent.mkdir()
    module.write_text("def pin_aot_host_target():\n    raise ModuleNotFoundError(name='cutlass')\n", encoding="utf-8")
    lock = tmp_path / "sparkinfer.lock.json"
    write_lock(source, lock)
    env = minimal_env()
    env["CUTEAFD_SPARKINFER_SOURCE_DIR"] = os.fspath(source)
    env["CUTEAFD_SPARKINFER_LOCK_FILE"] = os.fspath(lock)
    env["PYTHONPATH"] = os.fspath(BOOTSTRAP.parent)

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import _pinned_sparkinfer as pinned; "
                "print(pinned.SOURCE); print(pinned.LOCK); "
                "print(pinned.IMPORTED_MODULE); print(pinned.REVISION)"
            ),
        ],
        check=False,
        cwd=BOOTSTRAP.parents[2],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    reported_source, reported_lock, imported_module, revision = (
        result.stdout.strip().splitlines()
    )
    assert Path(reported_source) == source.resolve()
    assert Path(reported_lock) == lock.resolve()
    assert Path(imported_module).is_relative_to(source.resolve())
    assert revision == "1" * 40


def test_runtime_requires_distinct_locked_digest(tmp_path):
    source = make_source(tmp_path)
    lock = tmp_path / "lock"
    write_lock(source, lock)
    with pytest.raises(VERIFIER.VerificationError, match="schema 2"):
        VERIFIER.verify(source, lock, runtime=True)

    data = json.loads(lock.read_bytes())
    data["schema"] = 2
    for bad in (None, "A" * 64, "f" * 63):
        lock.write_text(json.dumps(dict(data, runtime_bundle_sha256=bad)))
        with pytest.raises(VERIFIER.VerificationError, match="runtime_bundle_sha256"):
            VERIFIER.verify(source, lock)

    (source / "bench.py").write_text("pass")
    data["runtime_bundle_sha256"] = data["source_tree_sha256"]
    data["source_tree_sha256"] = VERIFIER.source_tree_sha256(source)
    lock.write_text(json.dumps(data))
    VERIFIER.verify(source, lock)
    with pytest.raises(VERIFIER.VerificationError, match="does not match"):
        VERIFIER.verify(source, lock, runtime=True)
    (source / "bench.py").unlink()
    VERIFIER.verify(source, lock, runtime=True)
    with pytest.raises(VERIFIER.VerificationError, match="does not match"):
        VERIFIER.verify(source, lock)
    (source / ".git").symlink_to("LICENSE")
    with pytest.raises(VERIFIER.VerificationError, match="invalid runtime"):
        VERIFIER.verify(source, lock, runtime=True)
    (source / ".git").unlink()
    (source / "build").mkdir()
    (source / "build/kernel.so").write_bytes(b"untracked")
    with pytest.raises(VERIFIER.VerificationError, match="does not match"):
        VERIFIER.verify(source, lock, runtime=True)


def _tool(filename):
    spec = importlib.util.spec_from_file_location(filename, SCRIPT.with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def runtime_bundle(tmp_path):
    tool = _tool("sparkinfer-runtime.py")
    bundle = tmp_path / "third_party/sparkinfer"
    tool.stage(tool.SOURCE, bundle, tool.MANIFEST.read_text().splitlines())
    VERIFIER.verify(bundle, tool.LOCK, runtime=True)
    return bundle


def test_runtime_manifest_tracks_exporter_imports(runtime_bundle):
    tool = _tool("sparkinfer-runtime.py")
    assert tool.manifest(tool.SOURCE) == tool.MANIFEST.read_text().splitlines()
    assert not (runtime_bundle / "tests").exists()
    assert not (runtime_bundle / "b12x/testing").exists()
    assert not (runtime_bundle / "b12x/integration/cuteafd/trellis_unpack.py").exists()
    with pytest.raises(ValueError, match="invalid runtime file"):
        tool.stage(tool.SOURCE, runtime_bundle, ["b12x/../LICENSE"])


def test_source_hashes_cover_release_shared_inputs():
    hashes = _tool("aot-source-hashes.py")
    policy = json.loads((hashes.ROOT / "scripts/build/spark-package-ranges.json").read_text())
    required = {name for name in policy["shared_inputs"] if not name.startswith("python/")}
    assert required <= set(hashes.EXTRA_FILES)


def test_source_hashes_match_program_recorder(tmp_path, runtime_bundle):
    hashes = _tool("aot-source-hashes.py")
    for relative in hashes.EXTRA_FILES:
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((hashes.ROOT / relative).read_bytes())
    driver = tmp_path / "python/tools/aot/driver.py"
    driver.parent.mkdir(parents=True)
    driver.write_text("import os as env\nN = 5\ndef compile_one(): return N\n")
    (driver.parent / "__pycache__").mkdir()
    (driver.parent / "ignored.pyc").touch()
    pin = tmp_path / "third_party/sparkinfer.lock.json"
    pin.write_bytes((hashes.ROOT / "third_party/sparkinfer.lock.json").read_bytes())
    name = "src:python/tools/aot/driver.py"
    index = hashes.source_hashes(tmp_path)
    assert not index["user_magic"]
    assert {"src:.", "src:third_party", "src:scripts", "src:scripts/build"} <= set(index["stat_only"])
    assert set(index["stat_only"]).isdisjoint(index["dirs"])
    assert set(index["stat_only"]).isdisjoint(index["files"])
    assert index["stat_only"]["src:third_party/sparkinfer.lock.json"] == "file"
    assert index["stat_only"]["src:native"] == "absent"
    pin.write_text("changed pin contents")
    assert hashes.source_hashes(tmp_path) == index
    (tmp_path / "native").mkdir()
    for relative in hashes.EXTRA_FILES:
        assert index["files"]["src:" + relative] == hashes.cache.file_digest(tmp_path / relative)
    assert "src:third_party/sparkinfer.lock.json" not in index["files"]
    assert "src:third_party/sparkinfer/LICENSE" in index["files"]
    assert index["files"][name] == hashes.cache.file_digest(driver)
    assert index["dirs"]["src:python/tools/aot"] == dict(
        entries=["driver.py"], listing_sha256=hashes.cache.listing(driver.parent),
        dist_sha256=hashes.cache.dist_listing(driver.parent))
    assert index["pydefs"] == {
        name + "|" + symbol: hashes.cache.pydef_digest(driver, symbol)
        for symbol in ("env", "N", "compile_one")
    }
    with driver.open("a") as output:
        output.write("def unrelated(): return 0\n")
    updated = hashes.source_hashes(tmp_path)
    assert updated["stat_only"]["src:native"] == "dir"
    assert updated["files"][name] != index["files"][name]
    assert index["pydefs"].items() <= updated["pydefs"].items()
    pin.unlink()
    with pytest.raises(ValueError, match="invalid staged probe"):
        hashes.source_hashes(tmp_path)
    pin.write_bytes((hashes.ROOT / "third_party/sparkinfer.lock.json").read_bytes())
    (tmp_path / "scripts/build/mxfp4-layouts.json").unlink()
    with pytest.raises(ValueError, match="invalid staged input"):
        hashes.source_hashes(tmp_path)


@pytest.mark.container_torch
def test_runtime_dynamic_imports(runtime_bundle):
    """Run in the CPU dev container with --container-torch and no checkout on sys.path."""
    subprocess.run([sys.executable, "-IB", "-c", """
import importlib
from pathlib import Path
import sys
bundle = Path(sys.argv[1])
sys.path.insert(0, str(bundle))
modules = ["b12x._lib.aot_target", "b12x.integration.cuteafd.nemochonk_attn",
           "b12x.integration.cuteafd.gqa_bms_seal", "b12x.attention._shared.gqa_int_cache"]
paths = sorted((bundle / "b12x/gemm/trellis_linear").glob("_v41_*.py"))
assert paths
modules.extend("b12x.gemm.trellis_linear." + path.stem for path in paths)
for name in modules:
    module = importlib.import_module(name)
    assert Path(module.__file__).resolve().is_relative_to(bundle), name
""", str(runtime_bundle)], check=True, env=minimal_env())


def test_installed_release_source_index(tmp_path, runtime_bundle):
    hashes = _tool("aot-source-hashes.py")
    dockerfile = (hashes.ROOT / "docker/Dockerfile.release").read_text()
    stage = dockerfile.index("sparkinfer-runtime.py")
    check = dockerfile.index("--bundle runtime --require-no-python-cache")
    generate = dockerfile.index("RUN python3 /opt/cuteafd/scripts/build/aot-source-hashes.py")
    assert stage < check < generate
    for marker in ("COPY python ", '["shared_inputs"]', "COPY scripts/build/kernel-records.py"):
        assert dockerfile.index(marker) < generate
    assert "> /opt/cuteafd/share/SOURCE_HASHES.json" in dockerfile[generate:]

    # Exercise the installed generator and exporter bootstrap outside the checkout.
    for relative in (*hashes.EXTRA_FILES, "scripts/build/aot-source-hashes.py",
                     "scripts/build/verify-sparkinfer-source.py", "python/tools/lib/_export_cache.py",
                     "python/tools/lib/_pinned_sparkinfer.py", "third_party/sparkinfer.lock.json",
                     "python/tools/aot/package_fp8_moe_aot.py"):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((hashes.ROOT / relative).read_bytes())
    env = minimal_env()
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(tmp_path / "python/tools/lib"))
    bootstrap = [sys.executable, "-c", "import _pinned_sparkinfer"]
    result = subprocess.run(bootstrap, cwd=tmp_path, env=env, capture_output=True)
    assert result.returncode and b"does not match the lock" in result.stderr

    index = tmp_path / "share/SOURCE_HASHES.json"
    index.parent.mkdir()
    generator = [sys.executable, "scripts/build/aot-source-hashes.py", "--root", "."]
    index.write_bytes(subprocess.check_output(generator, env=env, cwd=tmp_path))
    doc = json.loads(index.read_bytes())
    assert doc["pydefs"]
    assert "src:third_party/sparkinfer/b12x/__init__.py" in doc["files"]
    subprocess.run(bootstrap, check=True, cwd=tmp_path, env=env)
    (runtime_bundle / "unexpected").touch()
    for cmd in (generator, bootstrap):
        result = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True)
        assert result.returncode and b"does not match the lock" in result.stderr
