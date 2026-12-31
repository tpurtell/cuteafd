"""CPU dev-image integration gate with CUTEAFD_TEST_AOT_RESOLVER=/path/to/cuteafd-aot-resolve.

Run with a build slot. Uses actual exporter predictions, worker slots, DSOs,
the Rust single-flight path and a Python-free offline reuse check.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest


@pytest.mark.dev
@pytest.mark.skipif(not os.getenv("CUTEAFD_TEST_AOT_RESOLVER"), reason="requires real AOT build and Rust resolver")
@pytest.mark.parametrize("family", ["exl3", "fp8"])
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
        subprocess.run([sys.executable, exporter, "build", "--role", "coordinator", *options,
                        "--metadata-only", "--output", prediction], env=env, check=True)
        metadata, = prediction.glob("*.json")
        # Private cache for this one exporter and pinned dev image.
        key = hashlib.sha256(exporter.read_bytes() + env["CUTEAFD_EXPORT_IMAGE_ID"].encode()).hexdigest()
        args = [resolver, l1, key, tools, family, "coordinator", metadata, runtime, *options, *linker]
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
        assert package.is_relative_to(l1 / "groups")
        assert {p.name for p in package.parent.iterdir()} == {"package", "manifest.sha256"}
        assert not any((l1 / ".tmp").iterdir())
        assert not list(package.rglob("*.o"))
        subprocess.run([sys.executable, exporter, "verify", "--package", package,
                        "--verify-metadata", metadata], env=env, check=True)
        offline = dict(env, PATH="", PYTHON="/nonexistent/python", CUTEAFD_AOT_OFFLINE="1")
        assert subprocess.check_output(args, env=offline, text=True) == a

        # A different prediction misses without quarantining the admitted package.
        plan = json.loads(metadata.read_bytes())
        changed = l1 / "changed.json"
        if family == "exl3":
            next(iter(plan.values()))["unique_execution_buffer_bytes"] += 1
        else:
            plan["manifest"]["sms"] += 1
        changed.write_text(json.dumps(plan))
        miss = subprocess.run([changed if x == metadata else x for x in args],
                              env=offline, text=True, capture_output=True)
        assert miss.returncode and "offline AOT package miss" in miss.stderr
        assert subprocess.check_output(args, env=offline, text=True) == a
        assert not any((l1 / ".tmp").iterdir())

        # An unreadable member must leave the original group in place.
        dso = next(package.rglob("*.so"))
        # Keep ownership of the cache under UID 0 but drop permission bypass.
        prefix = ["/usr/bin/setpriv", "--bounding-set=-dac_override,-dac_read_search", "--"] if os.geteuid() == 0 else []
        mode = dso.stat().st_mode
        dso.chmod(0)
        try:
            error = subprocess.run([*prefix, *args], env=offline, text=True, capture_output=True)
            assert error.returncode and "Permission denied" in error.stderr, error.stderr
            assert not any((l1 / ".tmp").iterdir())
        finally:
            dso.chmod(mode)
        assert subprocess.check_output(args, env=offline, text=True) == a

        # Same-size damage must be detected even when the stored manifest is unchanged.
        with dso.open("r+b") as stream:
            assert stream.read(4) == b"\x7fELF"
            stream.seek(0)
            stream.write(b"!")
        damaged = subprocess.run(args, env=offline, text=True, capture_output=True)
        assert damaged.returncode and "offline AOT package miss" in damaged.stderr
        assert not package.exists()
        quarantine, = (l1 / ".tmp").glob("damaged-*")
        assert (quarantine / package.parent.name / "package" / dso.relative_to(package)).is_file()
