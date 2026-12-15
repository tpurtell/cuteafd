"""Lean contract tests for the content-addressed export cache (hit/restore, invalidation, fail-closed)."""
from __future__ import annotations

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

    # Active recorder with audit hook must stay completely clean when resolving a valid shim.
    build = tmp_path / "wip/native"
    build.mkdir(parents=True)
    recorder = cache.Recorder(cache.Roots(tmp_path / "repo", build))
    recorder.active = True
    monkeypatch.setattr(cache, "ACTIVE", recorder)
    seen_reads: list[str] = []
    orig_note_read = recorder.note_read

    def spy_note_read(path):
        seen_reads.append(str(path))
        return orig_note_read(path)

    monkeypatch.setattr(recorder, "note_read", spy_note_read)
    assert cache.resolve_compiler_shim(str(shim_cxx)) == str(real_cxx.resolve())
    assert cache.resolve_compiler_shim(str(shim_cc)) == str(real_cc.resolve())
    assert not seen_reads and not recorder.unknown and not recorder.checks and not recorder.temp_read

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
