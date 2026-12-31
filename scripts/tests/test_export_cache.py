"""Lean contract tests for the content-addressed export cache (hit/restore, invalidation, fail-closed)."""
from __future__ import annotations

import contextlib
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


@pytest.fixture
def tree(tmp_path):
    """A source root with the cache tooling and a fake exporter that reads one module."""
    source = tmp_path / "source"
    for name in (
        "scripts/build/export-cache.py",
        "python/tools/lib/_export_cache.py",
        "python/tools/lib/export_cache_site/sitecustomize.py",
    ):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, source / name)
    lib = source / "third_party/sparkinfer/kern"
    lib.mkdir(parents=True)
    (lib / "__init__.py").write_text("")
    (lib / "used.py").write_text("SCALE = 3\n")
    (lib / "unused.py").write_text("SCALE = 5\n")
    (source / "rust").mkdir()
    (source / "rust/lib.rs").write_text("// host only\n")
    (source / "python/tools/aot").mkdir(parents=True)
    (source / "python/tools/aot/export_fake.py").write_text('''
import argparse, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "third_party/sparkinfer"))
import kern.used
parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path)
parser.add_argument("--mode", default="plain")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)
value = kern.used.SCALE * int(os.environ.get("CUTEAFD_FAKE_FACTOR", "1"))
(args.output_dir / "kernel.o").write_text(str(value))
lock = Path(__file__).resolve().parents[3] / "third_party/sparkinfer.lock.json"
if lock.exists():
    import json as _json
    revision = _json.loads(lock.read_text())["revision"]
    (args.output_dir / "manifest.json").write_text(_json.dumps({"sparkinfer_revision": revision}))
if args.mode == "foreign":
    open(os.environ["FOREIGN"]).read()
elif args.mode == "spawn":
    import subprocess
    subprocess.run(["true"], check=True)
elif args.mode == "unseen":
    os.system("echo x > " + str(args.output_dir / "native.bin"))
elif args.mode == "optional":
    opt = Path(kern.used.__file__).with_name("optional.dat")
    (args.output_dir / "optional.txt").write_text(opt.read_text() if opt.exists() else "absent")
print("exported", value)
''')
    (source / "third_party/sparkinfer.lock.json").write_text(
        json.dumps({"revision": "a" * 40, "source_tree_sha256": "b" * 64})
    )
    build = tmp_path / "build"
    build.mkdir()
    return source, build


def run(tree, *extra, env=None, mode="plain"):
    source, build = tree
    environment = {
        key: value
        for key, value in minimal_env().items()
        if not key.startswith(("CUTEAFD_", "B12X_", "TRITON_", "CUTE_"))
    }
    environment.update(
        {
            "CUTEAFD_EXPORT_CACHE": str(build.parent / "store"),
            "CUTEAFD_EXPORT_IMAGE_ID": "sha256:" + "0" * 64,
            "CUTEAFD_EXPORT_CACHE_STATS": str(build.parent / "stats.jsonl"),
            "PYTHONDONTWRITEBYTECODE": "1",
            **(env or {}),
        }
    )
    result = subprocess.run(
        [
            sys.executable,
            str(source / "scripts/build/export-cache.py"),
            "run",
            "--build-dir",
            str(build),
            "--",
            sys.executable,
            str(source / "python/tools/aot/export_fake.py"),
            "--output-dir",
            str(build / "out"),
            "--mode",
            mode,
            *extra,
        ],
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    events = re.findall(r"^export cache ([a-z-]+): (.*)$", result.stdout, re.M)
    return events[-1] if events else ("none", "")


def test_cache_hit_restores_outputs_and_invalidates_on_read_source_pin_or_env(tree):
    source, build = tree
    assert run(tree)[0] == "miss"
    (build / "out/kernel.o").unlink()
    assert run(tree)[0] == "hit"
    assert (build / "out/kernel.o").read_text() == "3"

    # Unread sources do not invalidate.
    (source / "third_party/sparkinfer/kern/unused.py").write_text("SCALE = 7\n")
    (source / "rust/lib.rs").write_text("// host only, edited\n")
    assert run(tree)[0] == "hit"

    # Editing a read source invalidates and re-exports fresh artifacts.
    (source / "third_party/sparkinfer/kern/used.py").write_text("SCALE = 4\n")
    assert run(tree)[0] == "miss"
    assert (build / "out/kernel.o").read_text() == "4"

    # Bumping the sparkinfer pin invalidates whole-command cache.
    (source / "third_party/sparkinfer.lock.json").write_text(
        json.dumps({"revision": "d" * 40, "source_tree_sha256": "c" * 64})
    )
    assert run(tree)[0] == "miss"
    assert json.loads((build / "out/manifest.json").read_text()) == {"sparkinfer_revision": "d" * 40}

    # Keyed environment changes miss and re-hit on prior value.
    assert run(tree, env={"CUTEAFD_FAKE_FACTOR": "2"})[0] == "miss"
    assert (build / "out/kernel.o").read_text() == "8"
    assert run(tree)[0] == "hit"
    assert (build / "out/kernel.o").read_text() == "4"


def test_absent_input_becoming_present_invalidates(tree):
    source, build = tree
    assert run(tree, mode="optional")[0] == "miss"
    assert (build / "out/optional.txt").read_text() == "absent"
    assert run(tree, mode="optional")[0] == "hit"
    (source / "third_party/sparkinfer/kern/optional.dat").write_text("now present")
    assert run(tree, mode="optional")[0] == "miss"
    assert (build / "out/optional.txt").read_text() == "now present"


def test_unrecordable_inputs_and_required_hit_miss_fail_closed(tree, tmp_path):
    source, build = tree
    foreign = tmp_path / "foreign.txt"
    foreign.write_text("outside every root")

    event, detail = run(tree, env={"FOREIGN": str(foreign)}, mode="foreign")
    assert event == "uncacheable" and ("read-temporary:" in detail or "read:" in detail), detail

    event, detail = run(tree, mode="unseen")
    assert event == "uncacheable" and "os.system" in detail, detail

    event, detail = run(tree, mode="spawn")
    assert event == "uncacheable" and "spawn:" in detail, detail

    # Required-hit refuses with exit 3 before starting the exporter or creating outputs.
    shutil.rmtree(build / "out")
    env = dict(
        os.environ,
        CUTEAFD_EXPORT_CACHE=str(build.parent / "store"),
        CUTEAFD_EXPORT_IMAGE_ID="sha256:" + "0" * 64,
        CUTEAFD_EXPORT_CACHE_REQUIRE_HIT="1",
    )
    res = subprocess.run(
        [
            sys.executable,
            str(source / "scripts/build/export-cache.py"),
            "run",
            "--build-dir",
            str(build),
            "--",
            sys.executable,
            str(source / "python/tools/aot/export_fake.py"),
            "--output-dir",
            str(build / "out"),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 3 and "required-hit-missed" in res.stdout
    assert not (build / "out/kernel.o").exists()


def test_program_miss_details_follow_lookup_and_hide_values(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    import _export_cache as cache

    stats = tmp_path / "stats.jsonl"
    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE_STATS", str(stats))
    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(tmp_path / "store"))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    recorder = cache.Recorder(cache.Roots(tmp_path, tmp_path / "build"))
    recorder.active = True
    monkeypatch.setattr(cache, "ACTIVE", recorder)
    programs = cache.ProgramCache(tmp_path / "out")
    assert programs.enabled
    identity = {"stem": "rdma", "recipe": "private-recipe"}
    key = programs.key(identity)
    entry = {"files": {}, "metadata": {"detail": "private-metadata"}}
    assert programs.lookup(identity) is None

    path = "python/tools/aot/check_native_rdma_build.py"
    driver = tmp_path / path
    driver.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / path, driver)
    check = f"pydef|src:{path}|repo_root"
    before = cache.evaluate(recorder.roots, check)
    assert before
    programs.store.record(key, {check: before}, entry)
    driver.write_text(driver.read_text().replace("def repo_root()", "def renamed_root()"))
    assert programs.lookup(identity) is None

    env_id = {"label": "decode", "exporter": "dsv4"}
    monkeypatch.setenv("CUTEAFD_TEST_INPUT", "private-current")
    programs.store.record(programs.key(env_id), {"env|CUTEAFD_TEST_INPUT": "private-old"}, entry)
    assert programs.lookup(env_id) is None
    monkeypatch.setenv("CUTEAFD_TEST_INPUT", "private-old")
    assert programs.lookup(env_id) == entry["metadata"]
    assert programs.lookup(env_id, validate_metadata=lambda _: False) is None

    # An unusable newer candidate must stay silent if an older entry hits.
    bad = programs.store.record(key, {"unsupported|src:python": None}, entry)
    candidate = programs.store.root / "identities" / key[:2] / key / (bad + ".json")
    future = candidate.stat().st_mtime + 60
    os.utime(candidate, (future, future))
    assert programs.lookup(identity) is None
    shutil.copyfile(ROOT / path, driver)
    assert programs.lookup(identity) == entry["metadata"]

    variant = {"exporter": "exl3_variant", "width": 4096, "capacity": 64, "topk": 8}
    blob = programs.store.put_blob(driver)
    variant_entry = programs.store.record(programs.key(variant), {check: before},
                                          {"files": {"driver": {"blob": blob, "mode": 0o644}}, "metadata": {}})
    programs.store._blob(blob).unlink()
    assert programs.lookup(variant) is None
    (programs.store.root / "entries" / variant_entry[:2] / (variant_entry + ".json")).write_text("{")
    assert programs.lookup(variant) is None

    raw = stats.read_text()
    assert "private-" not in raw and str(tmp_path) not in raw
    events = [json.loads(line) for line in raw.splitlines()]
    assert all(e["event"] == "program-miss" for e in events)
    assert [(e["label"], e["miss_reason"], e["first_diff"]) for e in events] == [
        ("rdma", "no-entry", None),
        ("rdma", "check-changed", check),
        ("decode", "check-changed", "env|CUTEAFD_TEST_INPUT"),
        ("decode", "metadata-rejected", None),
        ("rdma", "unsupported-check", "unsupported|src:python"),
        ("exl3_w4096_m64_k8", "missing-blob", None),
        ("exl3_w4096_m64_k8", "corrupt-entry", None),
    ]
    assert events[1]["identity_key"] == key
    assert events[2]["identity_key"] == programs.key(env_id)
    programs.report()
    summary = subprocess.check_output(
        [sys.executable, str(ROOT / "scripts/build/export-cache.py"), "stats", str(stats)], text=True
    )
    assert "program-miss" not in summary
    assert "program\thit\t2\t" in summary


def test_cache_miss_check_order_and_candidate_ties(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    import _export_cache as cache

    store = cache.Store(tmp_path / "store")
    roots = cache.Roots(ROOT, tmp_path / "build")
    key = cache.stable({"layer": "program", "label": "rdma"})
    env = "CUTEAFD_TEST_INPUT"
    monkeypatch.setenv(env, "current")
    checks = {"unsupported|src:python": None, f"env|{env}": "previous"}
    changed = {"miss_reason": "check-changed", "first_diff": f"env|{env}"}
    first = store.record(key, checks, {})
    assert store.lookup_with_reason(key, roots) == (None, changed)
    assert store.record(key, dict(reversed(checks.items())), {}) == first
    assert store.lookup_with_reason(key, roots) == (None, changed)

    second = store.record(key, {"unsupported|src:python": None}, {})
    index = store.root / "identities" / key[:2] / key
    for candidate in index.glob("*.json"):
        os.utime(candidate, ns=(1_000_000_000, 1_000_000_000))
    unsupported = {"miss_reason": "unsupported-check", "first_diff": "unsupported|src:python"}
    assert store.lookup_with_reason(key, roots) == (None, changed if first > second else unsupported)


def test_concurrent_cache_stats_are_complete_and_unrecorded(tmp_path):
    stats = tmp_path / "stats.jsonl"
    code = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import _export_cache as cache
root = Path(sys.argv[2])
recorder = cache.Recorder(cache.Roots(root / "source", root)).install()
cache.stats("programs", worker=sys.argv[3])
for i in range(32):
    cache._write_stats("program-miss", worker=sys.argv[3], seq=i, detail="x" * 16384)
recorder.active = False
assert not recorder.written and not recorder.unknown and not recorder.checks, vars(recorder)
"""
    workers = [
        subprocess.Popen(
            [sys.executable, "-IB", "-c", code, str(ROOT / "python/tools/lib"), str(tmp_path), str(i)],
            env={**minimal_env(), "CUTEAFD_EXPORT_CACHE_STATS": str(stats)},
        )
        for i in range(4)
    ]
    assert [child.wait(timeout=30) for child in workers] == [0] * len(workers)
    events = [json.loads(line) for line in stats.read_text().splitlines()]
    assert len(events) == 33 * len(workers)
    for i in range(len(workers)):
        records = [e for e in events if e["worker"] == str(i)]
        assert records[0]["event"] == "programs"
        assert [e["seq"] for e in records[1:]] == list(range(32))
        assert all(e["detail"] == "x" * 16384 for e in records[1:])


def test_program_cache_lookup_validates_metadata_before_restoring_blobs(monkeypatch, tmp_path):
    lib_dir = str(ROOT / "python/tools/lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    import _export_cache as cache

    build = tmp_path / "build"
    store_dir = tmp_path / "store"
    seed_out = build / "seed"
    target_out = build / "target"
    seed_out.mkdir(parents=True)
    target_out.mkdir(parents=True)

    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(store_dir))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)

    recorder = cache.Recorder(cache.Roots(ROOT, build))
    recorder.active = True
    monkeypatch.setattr(cache, "ACTIVE", recorder)

    seed_cache = cache.ProgramCache(seed_out)
    lookup_cache = cache.ProgramCache(target_out)
    try:
        seed_cache.start()
        assert seed_cache.enabled
        (seed_out / "kernel.o").write_bytes(b"cached-object")
        (seed_out / "kernel.h").write_text("/* cached-header */\n")
        identity = {"label": "dsv4f_index_topk_decode_m64"}
        metadata = {"geometry": {"route": "paged_fused", "topk": 512}}
        seed_cache.store_program(identity, cache.Scope(), ["kernel.o", "kernel.h"], metadata)

        lookup_cache.start()
        assert lookup_cache.enabled

        # Raising validator aborts fail-closed before any blob is restored to target_out.
        def _reject(meta):
            raise ValueError(f"rejected route={meta['geometry']['route']}")

        with pytest.raises(ValueError, match="rejected route=paged_fused"):
            lookup_cache.lookup(identity, validate_metadata=_reject)
        assert list(target_out.iterdir()) == []
        assert lookup_cache.hits == 0

        # Returning False declines the hit without writing any blobs.
        assert lookup_cache.lookup(identity, validate_metadata=lambda _meta: False) is None
        assert list(target_out.iterdir()) == []
        assert lookup_cache.hits == 0

        # Passing validator restores both blobs and records the hit.
        restored = lookup_cache.lookup(identity, validate_metadata=lambda _meta: True)
        assert restored == metadata
        assert sorted(p.name for p in target_out.iterdir()) == ["kernel.h", "kernel.o"]
        assert (target_out / "kernel.o").read_bytes() == b"cached-object"
        assert lookup_cache.hits == 1
    finally:
        for pc in (seed_cache, lookup_cache):
            tool = getattr(getattr(pc, "executed", None), "tool", None)
            if tool is not None:
                sys.monitoring.set_events(tool, 0)
                sys.monitoring.free_tool_id(tool)


def _write_exec(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def _make_kache_shim(shim_dir: Path, name: str, launcher: Path, compiler: Path) -> Path:
    import shlex
    text = f"#!/bin/sh\nexec {shlex.quote(str(launcher))} {shlex.quote(str(compiler))} \"$@\"\n"
    return _write_exec(shim_dir / name, text)


_TEST_AUDIT_RECORDER: list = [None]
_TEST_AUDIT_HOOK_INSTALLED = False


def _ensure_test_audit_hook() -> None:
    global _TEST_AUDIT_HOOK_INSTALLED
    if not _TEST_AUDIT_HOOK_INSTALLED:
        def _dispatch(event, args):
            recorder = _TEST_AUDIT_RECORDER[0]
            if recorder is not None:
                recorder.hook(event, args)
        sys.addaudithook(_dispatch)
        _TEST_AUDIT_HOOK_INSTALLED = True


@contextlib.contextmanager
def _armed_recorder(cache, recorder):
    """Arm a real CPython audit hook + stat/environ patches for ``recorder`` and restore cleanly on exit."""
    _ensure_test_audit_hook()
    environ_type = type(os.environ)
    orig_stat = os.stat
    orig_lstat = os.lstat
    orig_getitem = environ_type.__getitem__
    orig_contains = environ_type.__contains__
    orig_setitem = environ_type.__setitem__
    orig_delitem = environ_type.__delitem__
    prev_active = cache.ACTIVE
    cache.ACTIVE = recorder
    recorder._patch_environment()
    recorder._patch_stat()
    recorder.active = True
    _TEST_AUDIT_RECORDER[0] = recorder
    try:
        yield recorder
    finally:
        _TEST_AUDIT_RECORDER[0] = None
        recorder.active = False
        cache.ACTIVE = prev_active
        os.stat = orig_stat
        os.lstat = orig_lstat
        environ_type.__getitem__ = orig_getitem
        environ_type.__contains__ = orig_contains
        environ_type.__setitem__ = orig_setitem
        environ_type.__delitem__ = orig_delitem


def test_resolve_compiler_shim_strict_contract_and_paused_read(tmp_path, monkeypatch):
    lib_dir = str(ROOT / "python/tools/lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    import _export_cache as cache

    launcher = _write_exec(tmp_path / "repo/scripts/build/compiler-cache.sh", "#!/bin/sh\nexec \"$@\"\n")
    real_cxx = _write_exec(tmp_path / "toolchain/g++-real", "#!/bin/sh\nexit 0\n")
    real_cc = _write_exec(tmp_path / "toolchain/gcc-real", "#!/bin/sh\nexit 0\n")
    shim_dir = tmp_path / "wip/compiler-cache/bin/c593622f25622ecc"
    shim_cxx = _make_kache_shim(shim_dir, "c++", launcher, real_cxx)
    shim_cc = _make_kache_shim(shim_dir, "cc", launcher, real_cc)
    monkeypatch.setenv("CUTEAFD_KACHE_SHIM_DIR", str(shim_dir))

    # Active recorder with a real audit hook + stat/environ patches must stay completely clean
    # when resolving a valid shim (classified as foreign, just like /wip/.../compiler-cache/bin).
    build = tmp_path / "wip/native"
    build.mkdir(parents=True)
    roots = cache.Roots(tmp_path / "repo", build)
    roots.temporary = ()
    recorder = cache.Recorder(roots)
    seen_reads: list[str] = []
    orig_note_read = recorder.note_read

    def spy_note_read(path):
        seen_reads.append(str(path))
        return orig_note_read(path)

    monkeypatch.setattr(recorder, "note_read", spy_note_read)
    with _armed_recorder(cache, recorder):
        assert cache.resolve_compiler_shim(str(shim_cxx)) == str(real_cxx.resolve())
        assert cache.resolve_compiler_shim(str(shim_cc)) == str(real_cc.resolve())
        assert not seen_reads and not recorder.unknown and not recorder.checks and not recorder.temp_read

        # Control: prove the armed audit hook and stat patch genuinely catch an unmuted read/stat.
        assert shim_cxx.read_text().startswith("#!/bin/sh\n")
        assert os.path.isfile(launcher)
        assert f"read:{shim_cxx.resolve()}" in recorder.unknown
        assert "stat|src:scripts/build/compiler-cache.sh" in recorder.checks
        assert any(os.path.realpath(path) == str(shim_cxx.resolve()) for path in seen_reads)

    # Reject tampered/non-passthrough shims fail-closed.
    bad_cases = [
        ("injected_flag", f"#!/bin/sh\nexec '{launcher}' '{real_cxx}' -O0 \"$@\"\n"),
        ("preamble_env", f"#!/bin/sh\nexport CXXFLAGS=-O0\nexec '{launcher}' '{real_cxx}' \"$@\"\n"),
        ("wrong_launcher", f"#!/bin/sh\nexec '{real_cc}' '{real_cxx}' \"$@\"\n"),
        ("missing_launcher", f"#!/bin/sh\nexec '{tmp_path / 'missing/compiler-cache.sh'}' '{real_cxx}' \"$@\"\n"),
        ("missing_target", f"#!/bin/sh\nexec '{launcher}' '{tmp_path / 'missing/g++'}' \"$@\"\n"),
        ("relative_target", f"#!/bin/sh\nexec '{launcher}' g++ \"$@\"\n"),
        ("missing_args", f"#!/bin/sh\nexec '{launcher}' '{real_cxx}'\n"),
        ("self_loop", f"#!/bin/sh\nexec '{launcher}' '{shim_cxx}' \"$@\"\n"),
    ]
    for label, content in bad_cases:
        _write_exec(shim_cxx, content)
        assert cache.resolve_compiler_shim(str(shim_cxx)) is None, label

    # Non-cc/c++ basename and mismatched/unset CUTEAFD_KACHE_SHIM_DIR must also return None.
    _make_kache_shim(shim_dir, "c++", launcher, real_cxx)
    other_name = _make_kache_shim(shim_dir, "g++", launcher, real_cxx)
    assert cache.resolve_compiler_shim(str(other_name)) is None
    monkeypatch.setenv("CUTEAFD_KACHE_SHIM_DIR", str(tmp_path / "other-shim-dir"))
    assert cache.resolve_compiler_shim(str(shim_cxx)) is None
    monkeypatch.delenv("CUTEAFD_KACHE_SHIM_DIR")
    assert cache.resolve_compiler_shim(str(shim_cxx)) is None


def test_compiler_shim_invocation_cache_hit_sharing_and_invalidation(tmp_path):
    """Compiler shims outside build_dir are cacheable, share keys with plain --cxx, and fail closed on tampering."""
    source = tmp_path / "source"
    for name in (
        "scripts/build/export-cache.py",
        "python/tools/lib/_export_cache.py",
        "python/tools/lib/export_cache_site/sitecustomize.py",
    ):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, source / name)
    launcher = _write_exec(source / "scripts/build/compiler-cache.sh", "#!/bin/sh\nexec \"$@\"\n")

    fake_cxx_body = (
        "#!/bin/sh\n"
        "tag={tag}\n"
        "out=\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = \"-o\" ]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        "printf '%s' \"$tag\" > \"$out\"\n"
    )
    cxx_v1 = _write_exec(source / "tools/fake_cxx_v1/g++", fake_cxx_body.format(tag="v1"))
    cxx_v2 = _write_exec(source / "tools/fake_cxx_v2/g++", fake_cxx_body.format(tag="v2"))
    foreign_cxx = _write_exec(tmp_path / "foreign_bin/g++", fake_cxx_body.format(tag="foreign"))

    exporter = source / "python/tools/aot/export_link.py"
    exporter.parent.mkdir(parents=True, exist_ok=True)
    exporter.write_text(
        "import argparse, subprocess\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--output-dir', type=Path, required=True)\n"
        "p.add_argument('--cxx', required=True)\n"
        "a = p.parse_args()\n"
        "a.output_dir.mkdir(parents=True, exist_ok=True)\n"
        "src = a.output_dir / 'bridge.cc'\n"
        "src.write_text('extern \"C\" int ok() { return 1; }\\n')\n"
        "subprocess.run([a.cxx, '-shared', '-fPIC', str(src), '-o', str(a.output_dir / 'libout.so')], check=True)\n"
    )

    wip = tmp_path / "wip"
    build = wip / "native"
    build.mkdir(parents=True)
    store = tmp_path / "store"
    stats = tmp_path / "stats.jsonl"

    def run_link(cxx_arg: str, shim_dir: Path | None = None, *, extra_path: str | None = None):
        env = {
            key: value
            for key, value in minimal_env().items()
            if not key.startswith(("CUTEAFD_", "B12X_", "TRITON_", "CUTE_"))
        }
        if extra_path:
            env["PATH"] = extra_path + os.pathsep + env.get("PATH", "")
        env.update({
            "CUTEAFD_EXPORT_CACHE": str(store),
            "CUTEAFD_EXPORT_IMAGE_ID": "sha256:" + "0" * 64,
            "CUTEAFD_EXPORT_CACHE_STATS": str(stats),
            "PYTHONDONTWRITEBYTECODE": "1",
        })
        if shim_dir is not None:
            env["CUTEAFD_KACHE_SHIM_DIR"] = str(shim_dir)
        out = build / "out"
        if out.exists():
            shutil.rmtree(out)
        res = subprocess.run(
            [
                sys.executable, str(source / "scripts/build/export-cache.py"),
                "run", "--build-dir", str(build), "--",
                sys.executable, str(exporter), "--output-dir", str(out), "--cxx", cxx_arg,
            ],
            env=env, capture_output=True, text=True, timeout=60,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        events = re.findall(r"^export cache ([a-z-]+): (.*)$", res.stdout, re.M)
        return events[-1], (out / "libout.so").read_bytes()

    shim_a_dir = wip / "compiler-cache/bin/c593622f25622ecc"
    shim_a = _make_kache_shim(shim_a_dir, "c++", launcher, cxx_v1)
    shim_b_dir = wip / "compiler-cache/bin/ec23928a1d9017d3"
    shim_b = _make_kache_shim(shim_b_dir, "c++", launcher, cxx_v1)

    # 1. Cold populate via kache shim A -> cacheable miss, then hit on repeat.
    (ev, detail), data = run_link(str(shim_a), shim_a_dir)
    assert ev == "miss", detail
    assert data == b"v1"
    (ev, detail), data = run_link(str(shim_a), shim_a_dir)
    assert ev == "hit", detail
    assert data == b"v1"

    # 2. Different shim dir wrapping same compiler AND plain --cxx share the cached entry.
    (ev, detail), data = run_link(str(shim_b), shim_b_dir)
    assert ev == "hit" and data == b"v1", detail
    (ev, detail), data = run_link(str(cxx_v1), None)
    assert ev == "hit" and data == b"v1", detail

    # 3. In-place mutation of wrapped compiler invalidates cleanly.
    _write_exec(cxx_v1, fake_cxx_body.format(tag="v1-mut"))
    (ev, detail), data = run_link(str(shim_a), shim_a_dir)
    assert ev == "miss" and "file|src:tools/fake_cxx_v1/g++" in detail, detail
    assert data == b"v1-mut"
    (ev, detail), data = run_link(str(shim_a), shim_a_dir)
    assert ev == "hit" and data == b"v1-mut", detail

    # 4. Repointing shim to a different compiler invalidates cleanly.
    shim_c_dir = wip / "compiler-cache/bin/1111222233334444"
    shim_c = _make_kache_shim(shim_c_dir, "c++", launcher, cxx_v2)
    (ev, detail), data = run_link(str(shim_c), shim_c_dir)
    assert ev == "miss" and data == b"v2", detail
    (ev, detail), data = run_link(str(shim_c), shim_c_dir)
    assert ev == "hit" and data == b"v2", detail

    # 5. Tampered shim (injected flag / preamble) must miss and fail closed (uncacheable).
    _write_exec(shim_c, f"#!/bin/sh\nexec '{launcher}' '{cxx_v2}' -DPOISON=1 \"$@\"\n")
    (ev, detail), _ = run_link(str(shim_c), shim_c_dir)
    assert ev == "uncacheable", detail
    _write_exec(shim_c, f"#!/bin/sh\nexport POISON=1\nexec '{launcher}' '{cxx_v2}' \"$@\"\n")
    (ev, detail), _ = run_link(str(shim_c), shim_c_dir)
    assert ev == "uncacheable", detail

    # 6. Valid shim invoked without CUTEAFD_KACHE_SHIM_DIR or wrapping a foreign compiler fails closed.
    _make_kache_shim(shim_c_dir, "c++", launcher, cxx_v2)
    (ev, detail), _ = run_link(str(shim_c), None)
    assert ev == "uncacheable", detail
    shim_foreign_dir = wip / "compiler-cache/bin/ffffffff00000000"
    shim_foreign = _make_kache_shim(shim_foreign_dir, "c++", launcher, foreign_cxx)
    (ev, detail), data = run_link(str(shim_foreign), shim_foreign_dir)
    assert ev == "uncacheable" and data == b"foreign", detail

    # 7. Real system c++ (under /usr toolchain) through kache shim shares entry with plain /usr/bin/c++ and bare 'c++'.
    real_sys_cxx = shutil.which("c++")
    if real_sys_cxx and os.path.realpath(real_sys_cxx).startswith("/usr/"):
        sys_shim_dir = wip / "compiler-cache/bin/9999888877776666"
        sys_shim = _make_kache_shim(sys_shim_dir, "c++", launcher, Path(real_sys_cxx).resolve())
        (ev, detail), _ = run_link(str(sys_shim), sys_shim_dir)
        assert ev == "miss", detail
        (ev, detail), _ = run_link(str(sys_shim), sys_shim_dir)
        assert ev == "hit", detail
        (ev, detail), _ = run_link(real_sys_cxx, None)
        assert ev == "hit", detail
        (ev, detail), _ = run_link("c++", None)
        assert ev == "hit", detail


def test_resolve_compiler_shim_and_spawn_thread_local_muting(tmp_path):
    """4 worker threads spawning/resolving through a real kache shim never drop a concurrent reader's 3,000 reads."""
    source = tmp_path / "repo"
    build = tmp_path / "wip/native"
    build.mkdir(parents=True)
    launcher = _write_exec(source / "scripts/build/compiler-cache.sh", "#!/bin/sh\nexec \"$@\"\n")
    real_cxx = _write_exec(source / "tools/bin/g++", "#!/bin/sh\nexit 0\n")
    dummy_src = source / "dummy.cc"
    dummy_src.write_text("int f() { return 0; }\n")
    shim_dir = tmp_path / "wip/compiler-cache/bin/c593622f25622ecc"
    shim_cxx = _make_kache_shim(shim_dir, "c++", launcher, real_cxx)

    file_count = 3000
    inputs_dir = source / "inputs"
    inputs_dir.mkdir(parents=True)
    for i in range(file_count):
        (inputs_dir / f"f{i:04d}.txt").write_text(f"payload-{i}\n")

    probe = tmp_path / "thread_probe.py"
    probe.write_text(
        "import json, os, subprocess, sys, threading\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(ROOT / 'python/tools/lib')!r})\n"
        "import _export_cache as cache\n"
        "source, build, shim_cxx, real_cxx, dummy_src, n_files = (\n"
        "    Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])\n"
        ")\n"
        "roots = cache.Roots(source, build)\n"
        "roots.temporary = ()\n"
        "recorder = cache.Recorder(roots).install()\n"
        "barrier = threading.Barrier(5)\n"
        "done = threading.Event()\n"
        "errors = []\n"
        "spawns = [0, 0, 0, 0]\n"
        "directs = [0, 0, 0, 0]\n"
        "def worker(idx):\n"
        "    try:\n"
        "        barrier.wait()\n"
        "        while not done.is_set() or spawns[idx] < 5:\n"
        "            subprocess.run([shim_cxx, '-c', dummy_src], check=True)\n"
        "            spawns[idx] += 1\n"
        "            resolved = cache.resolve_compiler_shim(shim_cxx)\n"
        "            if resolved != real_cxx:\n"
        "                raise AssertionError(f'unexpected shim target: {resolved!r} != {real_cxx!r}')\n"
        "            directs[idx] += 1\n"
        "    except BaseException as exc:\n"
        "        errors.append(f'worker-{idx}:{type(exc).__name__}:{exc}')\n"
        "def reader():\n"
        "    try:\n"
        "        barrier.wait()\n"
        "        inputs = source / 'inputs'\n"
        "        for i in range(n_files):\n"
        "            with open(inputs / f'f{i:04d}.txt', 'r') as fh:\n"
        "                fh.read()\n"
        "    except BaseException as exc:\n"
        "        errors.append(f'reader:{type(exc).__name__}:{exc}')\n"
        "    finally:\n"
        "        done.set()\n"
        "threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]\n"
        "threads.append(threading.Thread(target=reader))\n"
        "for t in threads:\n"
        "    t.start()\n"
        "for t in threads:\n"
        "    t.join()\n"
        "recorder.active = False\n"
        "missing = [i for i in range(n_files) if f'file|src:inputs/f{i:04d}.txt' not in recorder.checks]\n"
        "print(json.dumps({\n"
        "    'errors': errors,\n"
        "    'missing': len(missing),\n"
        "    'unknown': sorted(recorder.unknown),\n"
        "    'has_compiler': 'file|src:tools/bin/g++' in recorder.checks,\n"
        "    'spawns': spawns,\n"
        "    'directs': directs,\n"
        "}))\n"
    )
    env = dict(minimal_env())
    env["CUTEAFD_KACHE_SHIM_DIR"] = str(shim_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    res = subprocess.run(
        [sys.executable, str(probe), str(source), str(build), str(shim_cxx), str(real_cxx.resolve()),
         str(dummy_src), str(file_count)],
        env=env, capture_output=True, text=True, timeout=120,
    )
    assert res.returncode == 0, res.stdout + res.stderr
    summary = json.loads(res.stdout.strip().splitlines()[-1])
    assert summary["errors"] == [], summary
    assert summary["missing"] == 0, f"lost {summary['missing']}/{file_count} concurrent reads: {summary}"
    assert summary["unknown"] == [], summary
    assert summary["has_compiler"] is True, summary
    assert all(count >= 5 for count in summary["spawns"]), summary
    assert all(count >= 5 for count in summary["directs"]), summary


def test_note_compiler_executable_env_os_environ_and_bytes_path(tmp_path, monkeypatch):
    """Recorder._note_compiler_executable handles env=os.environ, missing PATH, env=os.environb, and bytes dicts."""
    lib_dir = str(ROOT / "python/tools/lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    import _export_cache as cache

    source = tmp_path / "source"
    for name in (
        "scripts/build/export-cache.py",
        "python/tools/lib/_export_cache.py",
        "python/tools/lib/export_cache_site/sitecustomize.py",
    ):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, source / name)

    bin_dir = source / "tools/bin"
    fake_cxx = _write_exec(
        bin_dir / "c++",
        "#!/bin/sh\n"
        "out=\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = \"-o\" ]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        "printf 'ok-env' > \"$out\"\n",
    )
    build = tmp_path / "build"
    build.mkdir()

    # 1. Direct note_child() with real os.environ (str-only mapping) must not raise TypeError.
    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    roots = cache.Roots(source, build)
    roots.temporary = ()
    rec_str = cache.Recorder(roots)
    rec_str.note_child("c++", ["c++", "-c", "bridge.cc"], os.environ)
    assert not rec_str.unknown
    assert "file|src:tools/bin/c++" in rec_str.checks

    # 2. Direct note_child() with bytes-keyed dict and with os.environb.
    rec_bytes = cache.Recorder(roots)
    rec_bytes.note_child("c++", ["c++", "-c", "bridge.cc"], {b"PATH": os.fsencode(str(bin_dir))})
    assert not rec_bytes.unknown
    assert "file|src:tools/bin/c++" in rec_bytes.checks

    rec_envb = cache.Recorder(roots)
    rec_envb.note_child("c++", ["c++", "-c", "bridge.cc"], os.environb)
    assert not rec_envb.unknown
    assert "file|src:tools/bin/c++" in rec_envb.checks

    # 3. Direct note_child() with os.environ when PATH is absent falls back cleanly without TypeError.
    monkeypatch.delenv("PATH", raising=False)
    rec_nopath = cache.Recorder(roots)
    rec_nopath.note_child("c++", ["c++", "-c", "bridge.cc"], os.environ)
    assert not rec_nopath.unknown

    # 4. End-to-end export-cache.py run spawning a bare compiler with env=os.environ stays cacheable (miss -> hit).
    exporter = source / "python/tools/aot/export_os_environ.py"
    exporter.parent.mkdir(parents=True, exist_ok=True)
    exporter.write_text(
        "import argparse, os, subprocess\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--output-dir', type=Path, required=True)\n"
        "a = p.parse_args()\n"
        "a.output_dir.mkdir(parents=True, exist_ok=True)\n"
        "src = a.output_dir / 'bridge.cc'\n"
        "src.write_text('int ok() { return 1; }\\n')\n"
        "subprocess.run(['c++', '-shared', str(src), '-o', str(a.output_dir / 'libout.so')], env=os.environ, check=True)\n"
    )
    store = tmp_path / "store"
    stats = tmp_path / "stats.jsonl"
    env = {
        key: value
        for key, value in minimal_env().items()
        if not key.startswith(("CUTEAFD_", "B12X_", "TRITON_", "CUTE_"))
    }
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env.update({
        "CUTEAFD_EXPORT_CACHE": str(store),
        "CUTEAFD_EXPORT_IMAGE_ID": "sha256:" + "0" * 64,
        "CUTEAFD_EXPORT_CACHE_STATS": str(stats),
        "PYTHONDONTWRITEBYTECODE": "1",
    })

    def run_once():
        out = build / "out_env"
        if out.exists():
            shutil.rmtree(out)
        res = subprocess.run(
            [
                sys.executable, str(source / "scripts/build/export-cache.py"),
                "run", "--build-dir", str(build), "--",
                sys.executable, str(exporter), "--output-dir", str(out),
            ],
            env=env, capture_output=True, text=True, timeout=60,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        events = re.findall(r"^export cache ([a-z-]+): (.*)$", res.stdout, re.M)
        return events[-1], (out / "libout.so").read_bytes()

    (ev, detail), data = run_once()
    assert ev == "miss" and data == b"ok-env", detail
    (ev, detail), data = run_once()
    assert ev == "hit" and data == b"ok-env", detail
    assert fake_cxx.is_file()


def test_normalize_cxx_keeps_clang_and_clangxx_distinct(tmp_path, monkeypatch):
    """Symlinked clang and clang++ pointing to the same binary must keep distinct invocation cache keys."""
    spec = importlib.util.spec_from_file_location("_test_export_cache_cli", ROOT / "scripts/build/export-cache.py")
    export_cache_cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(export_cache_cli)

    source = tmp_path / "source"
    for name in (
        "scripts/build/export-cache.py",
        "python/tools/lib/_export_cache.py",
        "python/tools/lib/export_cache_site/sitecustomize.py",
    ):
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, source / name)
    launcher = _write_exec(source / "scripts/build/compiler-cache.sh", "#!/bin/sh\nexec \"$@\"\n")

    # Multi-call clang binary: driver mode depends on argv[0] (*++* => C++ / libstdc++ vs C).
    clang_bin = _write_exec(
        source / "tools/llvm/bin/clang-23",
        "#!/bin/sh\n"
        "mode=cc\n"
        "case \"$(basename \"$0\")\" in *++*) mode=cxx ;; esac\n"
        "out=\n"
        "while [ $# -gt 0 ]; do\n"
        "  if [ \"$1\" = \"-o\" ]; then out=\"$2\"; shift 2; continue; fi\n"
        "  shift\n"
        "done\n"
        "printf '%s' \"$mode\" > \"$out\"\n",
    )
    bin_dir = source / "tools/bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    clang_link = bin_dir / "clang"
    clangxx_link = bin_dir / "clang++"
    cxx_link = bin_dir / "c++"
    clang_link.symlink_to(clang_bin)
    clangxx_link.symlink_to(clang_bin)
    cxx_link.symlink_to(clangxx_link)

    # Distinct GCC-style C++ binary + symlink + kache shim must still collapse to one shared key.
    gcc_cxx_bin = _write_exec(source / "tools/gcc/bin/g++-15", "#!/bin/sh\nexit 0\n")
    gxx_link = bin_dir / "g++"
    gxx_link.symlink_to(gcc_cxx_bin)
    shim_dir = tmp_path / "wip/compiler-cache/bin/abcdef0123456789"
    shim_cxx = _make_kache_shim(shim_dir, "c++", launcher, gcc_cxx_bin)

    monkeypatch.setenv("PATH", str(bin_dir) + os.pathsep + os.environ.get("PATH", ""))
    monkeypatch.setenv("CUTEAFD_KACHE_SHIM_DIR", str(shim_dir))
    build = tmp_path / "build"
    build.mkdir()
    roots = export_cache_cli.cache.Roots(source, build)

    norm_bare_clang = export_cache_cli._normalize_cxx("clang")
    norm_bare_clangxx = export_cache_cli._normalize_cxx("clang++")
    norm_abs_clang = export_cache_cli._normalize_cxx(str(clang_link))
    norm_abs_clangxx = export_cache_cli._normalize_cxx(str(clangxx_link))
    norm_bare_cxx_to_clangxx = export_cache_cli._normalize_cxx("c++")

    assert norm_bare_clang != norm_bare_clangxx
    assert norm_abs_clang != norm_abs_clangxx
    assert norm_bare_clang == norm_abs_clang
    assert norm_bare_clangxx == norm_abs_clangxx == norm_bare_cxx_to_clangxx
    assert export_cache_cli.normalized("--cxx=clang", roots) != export_cache_cli.normalized("--cxx=clang++", roots)
    assert export_cache_cli.normalized("clang", roots, previous="--cxx") != export_cache_cli.normalized(
        "clang++", roots, previous="--cxx"
    )

    # GCC-style g++ / absolute g++ / kache shim still share the exact canonical path key.
    expected_gcc = str(gcc_cxx_bin.resolve())
    assert export_cache_cli._normalize_cxx("g++") == expected_gcc
    assert export_cache_cli._normalize_cxx(str(gxx_link)) == expected_gcc
    assert export_cache_cli._normalize_cxx(str(shim_cxx)) == expected_gcc

    # End-to-end: running export-cache.py with --cxx clang then --cxx clang++ must miss (not falsely hit).
    exporter = source / "python/tools/aot/export_clang_mode.py"
    exporter.parent.mkdir(parents=True, exist_ok=True)
    exporter.write_text(
        "import argparse, subprocess\n"
        "from pathlib import Path\n"
        "p = argparse.ArgumentParser()\n"
        "p.add_argument('--output-dir', type=Path, required=True)\n"
        "p.add_argument('--cxx', required=True)\n"
        "a = p.parse_args()\n"
        "a.output_dir.mkdir(parents=True, exist_ok=True)\n"
        "src = a.output_dir / 'bridge.cc'\n"
        "src.write_text('int ok() { return 1; }\\n')\n"
        "subprocess.run([a.cxx, '-shared', str(src), '-o', str(a.output_dir / 'libout.so')], check=True)\n"
    )
    store = tmp_path / "store"
    stats = tmp_path / "stats.jsonl"
    env = {
        key: value
        for key, value in minimal_env().items()
        if not key.startswith(("CUTEAFD_", "B12X_", "TRITON_", "CUTE_"))
    }
    env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")
    env.update({
        "CUTEAFD_EXPORT_CACHE": str(store),
        "CUTEAFD_EXPORT_IMAGE_ID": "sha256:" + "0" * 64,
        "CUTEAFD_EXPORT_CACHE_STATS": str(stats),
        "PYTHONDONTWRITEBYTECODE": "1",
    })

    def run_cxx(cxx_arg: str):
        out = build / "out_clang"
        if out.exists():
            shutil.rmtree(out)
        res = subprocess.run(
            [
                sys.executable, str(source / "scripts/build/export-cache.py"),
                "run", "--build-dir", str(build), "--",
                sys.executable, str(exporter), "--output-dir", str(out), "--cxx", cxx_arg,
            ],
            env=env, capture_output=True, text=True, timeout=60,
        )
        assert res.returncode == 0, res.stdout + res.stderr
        events = re.findall(r"^export cache ([a-z-]+): (.*)$", res.stdout, re.M)
        return events[-1], (out / "libout.so").read_bytes()

    (ev, detail), data = run_cxx("clang")
    assert ev == "miss" and data == b"cc", detail
    (ev, detail), data = run_cxx("clang")
    assert ev == "hit" and data == b"cc", detail
    (ev, detail), data = run_cxx("clang++")
    assert ev == "miss" and data == b"cxx", detail
    (ev, detail), data = run_cxx("clang++")
    assert ev == "hit" and data == b"cxx", detail
    (ev, detail), data = run_cxx(str(clangxx_link))
    assert ev == "hit" and data == b"cxx", detail
    (ev, detail), data = run_cxx(str(clang_link))
    assert ev == "hit" and data == b"cc", detail


@pytest.fixture
def cross_release(tree, tmp_path):
    source, build = tree
    # Extend the existing exporter fixture with two independently recorded
    # program inputs. Prime both layers with the normal launcher.
    exporter = source / "python/tools/aot/export_fake.py"
    exporter.write_text(exporter.read_text() + '''
import _export_cache as cache
programs = cache.ProgramCache(args.output_dir)
assert programs.enabled
for stem in ("used", "unused"):
    identity = {"exporter": "fixture", "label": stem}
    if programs.lookup(identity) is None:
        name = stem + ".o"
        path = Path(kern.used.__file__).with_name(stem + ".py")
        with programs.recorder.scope() as scope:
            (args.output_dir / name).write_bytes(path.read_bytes())
        programs.store_program(identity, scope, [name], {"stem": stem})
programs.report()
''')
    run(tree)
    store = tmp_path / "store"

    def snapshot():
        return {p.relative_to(store): (p.stat().st_mtime_ns, p.stat().st_size)
                for p in store.rglob("*")}

    def audit(name, expected=2, success=True, *, env=None, output=None, error=None, declared=()):
        stats = tmp_path / name
        out = output or build / name
        before = snapshot()
        result = subprocess.run([
            sys.executable, str(source / "scripts/build/export-cache.py"), "cross-release",
            "--build-dir", str(build), "--stats", str(stats), "--expected-programs", str(expected),
            *declared, "--", sys.executable, str(exporter), "--output-dir", str(out),
        ], env={**minimal_env(), "CUTEAFD_EXPORT_CACHE": str(store),
                "CUTEAFD_EXPORT_IMAGE_ID": "sha256:" + "0" * 64, "PYTHONDONTWRITEBYTECODE": "1", **(env or {})},
            capture_output=True, text=True, timeout=60)
        assert snapshot() == before
        if error:
            assert error in result.stderr, result.stdout + result.stderr
        assert (result.returncode == 0) == success, result.stdout + result.stderr
        rows = [json.loads(line) for line in stats.read_text().splitlines()] if stats.exists() else []
        assert any(row["event"] == "cross-release" for row in rows) == success
        return rows

    return audit


def test_cross_release_real_lookups_with_frozen_store(tree, tmp_path, cross_release):
    audit = cross_release
    source, build = tree
    exporter = source / "python/tools/aot/export_fake.py"
    store = tmp_path / "store"
    assert audit("warm")[-1]["hit_rate"] == 1
    changed = source / "third_party/sparkinfer/kern/unused.py"
    changed.write_text("SCALE = 7\n")
    rows = audit("next")
    assert rows[-1]["hit_rate"] == 0.5
    summary = subprocess.check_output([
        sys.executable, str(source / "scripts/build/export-cache.py"), "stats", str(tmp_path / "next"),
    ], text=True)
    assert "cross-release\thit_rate\t50.000000%\t1/2" in summary
    assert rows[-1]["miss_reasons"] == {"check-changed": 1}
    miss, = [row for row in rows if row["event"] == "program-miss"]
    assert miss["label"] == "unused"
    assert miss["first_diff"] == "file|src:third_party/sparkinfer/kern/unused.py"
    assert (build / "next/unused.o").read_bytes() == changed.read_bytes()
    audit("partial", expected=3, success=False)
    for blob in (store / "blobs").glob("*/*"):
        blob.unlink()
    assert audit("damaged")[-1]["miss_reasons"] == {"check-changed": 1, "missing-blob": 1}
    exporter.write_text(exporter.read_text().replace('("used", "unused")', '("used", "used")'))
    audit("duplicates", success=False)
    store.rename(tmp_path / "removed")
    audit("absent", success=False)
    assert not store.exists()


def test_cross_release_output_and_environment_guards(tree, tmp_path, cross_release):
    _, build = tree
    store = tmp_path / "store"
    (build / "redirect").symlink_to(store)
    for index, output in enumerate((store / "direct", build / "redirect/sub", tmp_path / "outside")):
        assert not cross_release(f"outside-{index}", success=False, output=output, error="under --build-dir")
        assert not output.exists()
    assert not cross_release("declared", success=False, declared=("--output", str(store / "unsafe")),
                             error="under --build-dir")
    for key in ("CUTEAFD_EXPORT_CACHE_DISABLE_STANDALONE_PROGRAMS", "CUTEAFD_EXPORT_CACHE_REQUIRE_HIT"):
        assert not cross_release(key, success=False, env={key: "1"}, error="cross-release requires")
        assert not (build / key).exists()


@pytest.mark.parametrize(("extra", "error"), [
    ('Path(kern.used.__file__).with_name("extra.py").write_text("# unexpected")', "write-source:"),
    ('subprocess.run([sys.executable, "-S", "-c", "pass"], check=True)', "python-child-without-site"),
    ('''subprocess.run([sys.executable, "-c", "import os; os.getenv('CUTEAFD_FAKE_FACTOR')"],
                  env={**os.environ, "CUTEAFD_FAKE_FACTOR": "4"}, check=True)''', "conflicting-observation:"),
])
def test_cross_release_refuses_unknown_observations(tree, cross_release, extra, error):
    exporter = tree[0] / "python/tools/aot/export_fake.py"
    exporter.write_text(exporter.read_text() + "\nimport subprocess\n" + extra + "\n")
    cross_release("unknown", success=False, error=error)


def test_cross_release_worker_miss_and_unidentified(tree, tmp_path, cross_release):
    source, build = tree
    exporter = source / "python/tools/aot/export_fake.py"
    worker = exporter.with_name("worker.py")
    worker.write_text('''
import _export_cache as cache
from pathlib import Path
import sys
out = Path(sys.argv[1])
programs = cache.ProgramCache(out)
assert programs.enabled and programs.store.read_only
with programs.recorder.scope() as scope:
    (out / "worker.o").write_bytes(Path(__file__).read_bytes())
programs.store_program({"label": "worker"}, scope, ["worker.o"], {"stem": "worker"})
''')
    exporter.write_text(exporter.read_text().replace("programs.report()", '''
import subprocess
if programs.lookup({"label": "worker"}) is None:
    subprocess.run([sys.executable, str(Path(__file__).with_name("worker.py")), str(args.output_dir)], check=True)
    programs.misses += 1
programs.unidentified.append("no recipe")
programs.report()
'''))
    store = tmp_path / "store"
    paths = [store, *store.rglob("*")]
    try:
        for path in paths:
            path.chmod(0o555 if path.is_dir() else 0o444)
        report = cross_release("workers", expected=4)[-1]
    finally:
        for path in paths:
            if path.is_dir():
                path.chmod(0o755)
    # The used program's scope can include the exporter module itself.
    assert report["unidentified"] == 1 and report["miss_reasons"]["no-entry"] == 1
    assert report["hits"] >= 1 and report["hit_rate"] == report["hits"] / 4
    assert (build / "workers/worker.o").read_bytes() == worker.read_bytes()


def test_cross_release_corrupt_baseline_and_missing_second_blob(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    import _export_cache as cache

    root, build = tmp_path / "store", tmp_path / "build"
    stats = tmp_path / "events.jsonl"
    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE_STATS", str(stats))
    monkeypatch.setenv("CUTEAFD_EXPORT_CACHE", str(root))
    monkeypatch.setenv("CUTEAFD_EXPORT_IMAGE_ID", "sha256:" + "0" * 64)
    monkeypatch.setenv(cache.READ_ONLY_ENV, "1")
    recorder = cache.Recorder(cache.Roots(ROOT, build))
    recorder.active = True
    monkeypatch.setattr(cache, "ACTIVE", recorder)
    store = cache.Store(root)
    programs = cache.ProgramCache(build)
    identity = {"label": "driver"}
    key = programs.key(identity)
    source = ROOT / "scripts/build/export-cache.py"
    blob = store.put_blob(source)
    item = {"blob": blob, "mode": 0o644}
    entry_key = store.record(key, {"file|src:scripts/build/export-cache.py": blob},
                             {"files": {"driver": item}, "metadata": {}})
    index = root / "identities" / key[:2] / key / (entry_key + ".json")
    entry = root / "entries" / entry_key[:2] / (entry_key + ".json")

    def reject(path, data, reason="corrupt-entry"):
        previous = path.read_bytes()
        path.write_text(json.dumps(data))
        assert programs.lookup(identity) is None
        assert json.loads(stats.read_text().splitlines()[-1])["miss_reason"] == reason
        assert not build.exists() and not list(tmp_path.glob(".*.restore"))
        path.write_bytes(previous)

    for data in (None, [], {}, {"checks": []}):
        reject(index, data)
        reject(entry, data)
    for name in ("", ".", "nested/..", "../escaped", str(build / "absolute")):
        reject(entry, {"files": {name: item}, "metadata": {}})
    for bad in (None, [], {}, dict(item, blob="X" * 64), dict(item, mode=True), dict(item, mode=-1)):
        reject(entry, {"files": {"driver": bad}, "metadata": {}})
    reject(entry, {"files": {"first": item, "second": dict(item, blob="0" * 64)}, "metadata": {}},
           "missing-blob")
    for target in (root / "bad", tmp_path):
        with pytest.raises(ValueError, match="overlaps"):
            cache.ProgramCache(target)
        with pytest.raises(ValueError, match="overlaps"):
            programs.lookup({"label": "missing"}, output_dir=target)
