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
        for key, value in os.environ.items()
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
