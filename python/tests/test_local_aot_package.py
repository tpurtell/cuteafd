"""CPU dev-image integration gate with CUTEAFD_TEST_AOT_RESOLVER=/path/to/cuteafd-aot-resolve.

Build cuteafd-aot-cache-gc beside the resolver and run with a build slot.
Uses actual exporter predictions, worker slots, DSOs, dense objects, the Rust
single-flight path and a Python-free offline reuse check.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import pytest


@pytest.mark.dev
@pytest.mark.skipif(not os.getenv("CUTEAFD_TEST_AOT_RESOLVER"), reason="requires real AOT build and Rust resolver")
@pytest.mark.parametrize("family", ["exl3", "fp8", "dense"])
def test_local_package(family):
    from cutlass.cute.export.aot_config import get_libdir

    root = Path(__file__).resolve().parents[2]
    if source := os.getenv("CUTEAFD_SPARKINFER_SOURCE_DIR"):
        root = Path(source).parents[1]
    tools = root / "python/tools/aot"
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    runtime = Path(get_libdir()) / "libcute_dsl_runtime.so"
    resolver = Path(os.environ["CUTEAFD_TEST_AOT_RESOLVER"]).resolve(strict=True)
    linker = ["--cuda-include", cuda / "include", "--cuda-libdir", cuda / "lib64"]
    if family == "exl3":
        exporter = tools / "package_exl3_aot.py"
        options = ["--geometry", "v41", "--profile", "rtx-tp1", "--capacities", "1",
                   "--codebook", "mul1", "--bits", "25", "3"]
        linker.extend(["--cuda-driver", cuda / "lib64/stubs/libcuda.so", "--cxx", "g++"])
    elif family == "dense":
        exporter = tools / "export_b12x_dsv4_aot.py"
        options = ["--geometry", "dense_trellis_k6", "--dense-trellis-families", "glimmer",
                   "--live-rows", "glimmer", "--fitq-a8-decode", "--fitq-a8-decode-families", "glimmer"]
    else:
        exporter = tools / "package_fp8_moe_aot.py"
        options = ["--geometry", "glm", "--layouts", "tp2", "--capacities", "1,128,4096"]

    with tempfile.TemporaryDirectory(dir=os.environ["CUTEAFD_BUILD_ROOT"]) as tmp:
        l1 = Path(tmp)
        slots = l1 / "slots"
        slots.mkdir()
        env = dict(os.environ, PYTHON=sys.executable, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="release",
                   CUTEAFD_EXPORT_JOBS="1", CUTEAFD_EXPORT_HOST_SLOT_DIR=str(slots),
                   CUTEAFD_EXPORT_CACHE="off", CUTEAFD_AOT_OFFLINE="0")
        prediction = l1 / "prediction"
        mode, output = ([], "--output-dir") if family == "dense" else (["build", "--role", "coordinator"], "--output")
        subprocess.run([sys.executable, exporter, *mode, *options,
                        "--metadata-only", output, prediction], env=env, check=True)
        metadata, = prediction.glob("*.json")
        # Private cache for this one exporter and pinned dev image.
        key = hashlib.sha256(exporter.read_bytes() + env["CUTEAFD_EXPORT_IMAGE_ID"].encode()).hexdigest()
        plan = json.loads(metadata.read_bytes())
        if family == "dense":
            selected = next(p for p in plan["programs"] if p["op"] == "trellis_linear_fitq_a8_decode_prequant"
                            and p["params"].get("live_rows") and p["params"]["counter_owner"])
            tail = [selected["name"], *options]
        else:
            tail = [runtime, *options, *linker]
        args = [resolver, l1, key, tools, family, "coordinator", metadata, *tail]
        with (l1 / "compile.log").open("w+") as log:
            def launch():
                return subprocess.Popen(args, env=env, stdout=subprocess.PIPE, stderr=log, text=True)

            with launch() as first, launch() as second:
                a, _ = first.communicate()
                b, _ = second.communicate()
                log.seek(0)
                progress = log.read()
                assert first.returncode == second.returncode == 0, progress
                assert progress.count(f"[aot] compiling {family} ") == 1
                assert a == b
        package = Path(a.strip())
        assert package.is_relative_to(l1 / ("entries" if family == "dense" else "groups"))
        assert {p.name for p in package.parent.iterdir()} == {"package", "manifest.sha256"}
        assert not any((l1 / ".tmp").iterdir())
        if family == "dense":
            name = selected["name"]
            assert {p.name for p in package.iterdir()} == {
                f"{name}.o", f"{name}.h", "dsv4_programs.h", "manifest.json",
            }
            artifact, = package.glob("*.o")
            assert not list(package.rglob("*.so"))
            record = json.loads((package / "manifest.json").read_bytes())["program"]
            assert record.pop("object_sha256") == hashlib.sha256(artifact.read_bytes()).hexdigest()
            assert record.pop("entry") and record == selected
            assert artifact.stem == selected["name"]
            assert artifact.with_suffix(".h").is_file() and (package / "dsv4_programs.h").is_file()
        else:
            assert not list(package.rglob("*.o"))
            artifact = next(package.rglob("*.so"))
            subprocess.run([sys.executable, exporter, "verify", "--package", package,
                            "--verify-metadata", metadata], env=env, check=True)
        offline = dict(env, PATH="", PYTHON="/nonexistent/python", CUTEAFD_AOT_OFFLINE="1")
        assert subprocess.check_output(args, env=offline, text=True) == a

        # A different prediction misses without quarantining the admitted package.
        changed = l1 / "changed.json"
        if family == "exl3":
            next(iter(plan.values()))["unique_execution_buffer_bytes"] += 1
        elif family == "dense":
            # Worklist membership never changes a program's cache identity.
            plan["programs"] = [selected]
            changed.write_text(json.dumps(plan))
            subset = [changed if x == metadata else x for x in args]
            assert subprocess.check_output(subset, env=offline, text=True) == a
            for extra in ["--cap=121", "--program=other", "--output-d", "--only"]:
                refused = subprocess.run([*subset, extra], env=offline, text=True, capture_output=True)
                assert refused.returncode and "reserved" in refused.stderr
            selected["params"]["counter_owner"] = False
        else:
            plan["manifest"]["sms"] += 1
        changed.write_text(json.dumps(plan))
        miss = subprocess.run([changed if x == metadata else x for x in args],
                              env=offline, text=True, capture_output=True)
        message = "offline AOT object miss" if family == "dense" else "offline AOT package miss"
        assert miss.returncode and message in miss.stderr
        assert subprocess.check_output(args, env=offline, text=True) == a
        assert not any((l1 / ".tmp").iterdir())

        # An unreadable member must leave the original group in place.
        # Keep ownership of the cache under UID 0 but drop permission bypass.
        prefix = ["/usr/bin/setpriv", "--bounding-set=-dac_override,-dac_read_search", "--"] if os.geteuid() == 0 else []
        mode = artifact.stat().st_mode
        artifact.chmod(0)
        try:
            error = subprocess.run([*prefix, *args], env=offline, text=True, capture_output=True)
            assert error.returncode and "Permission denied" in error.stderr, error.stderr
            assert not any((l1 / ".tmp").iterdir())
        finally:
            artifact.chmod(mode)
        assert subprocess.check_output(args, env=offline, text=True) == a

        if family == "dense":
            check_dense_gc(resolver.with_name("cuteafd-aot-cache-gc"), l1, package.parent, artifact)
            assert subprocess.check_output(args, env=offline, text=True) == a

        # Same-size damage must be detected even when the stored manifest is unchanged.
        with artifact.open("r+b") as stream:
            assert stream.read(4) == b"\x7fELF"
            stream.seek(0)
            stream.write(b"!")
        damaged = subprocess.run(args, env=offline, text=True, capture_output=True)
        assert damaged.returncode and message in damaged.stderr
        assert not package.exists()
        quarantine, = (l1 / ".tmp").glob("damaged-*")
        assert (quarantine / package.parent.name / "package" / artifact.relative_to(package)).is_file()


def check_dense_gc(gc, l1, tree, artifact):
    # Exercise GC against the published object, including its headers and both manifests.
    # Save the verified tree for the subsequent resolver damage checks.
    backup = shutil.copytree(tree, l1 / "backup")
    size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
    old = time.time() - 48 * 3600
    for member in [tree, *tree.rglob("*")]:
        os.utime(member, (old, old))

    def collect(mode):
        result = json.loads(subprocess.check_output([gc, mode, l1, "0"]))
        assert result["report"]["scanned_bytes"] == size
        return result["report"]

    artifact.touch()
    assert collect("--apply")["selected_bytes"] == 0
    os.utime(artifact, (old, old))
    for mode in ["--dry-run", "--apply"]:
        report = collect(mode)
        assert report["selected_bytes"] == size
        assert report["selected_entries"] == [tree.name] and not report["selected_groups"]
        assert tree.exists() == (mode == "--dry-run")
    assert not any((l1 / ".tmp").iterdir())
    backup.rename(tree)
