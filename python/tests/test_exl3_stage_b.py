"""Real EXL3 Stage B parity gate. Run in the CPU dev image with a build slot.

scripts/build/cuteafd-dev.sh cpu -- env CUTEAFD_TEST_EXL3_STAGE_B=1 python3 -m pytest -vs python/tests/test_exl3_stage_b.py
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest


@pytest.mark.dev
@pytest.mark.skipif(os.getenv("CUTEAFD_TEST_EXL3_STAGE_B") != "1", reason="requires real EXL3 AOT compilation")
@pytest.mark.parametrize("role,profile", [("coordinator", "rtx-tp1"), ("spark", "tp1-width2304")])
def test_exl3_stage_b(role, profile):
    from cutlass.cute.export.aot_config import get_libdir

    assert os.environ["CUTEAFD_EXPORT_IMAGE_ID"].startswith("sha256:")
    root = Path(__file__).resolve().parents[2]
    if source := os.getenv("CUTEAFD_SPARKINFER_SOURCE_DIR"):
        root = Path(source).parents[1]
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    runtime = Path(get_libdir()) / "libcute_dsl_runtime.so"
    options = ["--role", role, "--profile", profile, "--geometry", "v41", "--capacities", "1",
               "--codebook", "mul1", "--bits", "25", "3"]
    with tempfile.TemporaryDirectory(dir=os.environ["CUTEAFD_BUILD_ROOT"], prefix="exl3-stage-b-") as tmp:
        build = Path(tmp)
        cache = build / "cache"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="release",
                   CUTEAFD_EXPORT_JOBS="1",
                   CUTEAFD_EXPORT_CACHE=str(cache), CUTEAFD_EXPORT_CACHE_REQUIRE_HIT="0",
                   CUTEAFD_EXPORT_CACHE_DISABLE_STANDALONE_PROGRAMS="0")
        prediction = build / "prediction"
        subprocess.run([sys.executable, root / "python/tools/aot/package_exl3_aot.py", "build",
                        *options, "--metadata-only", "--output", prediction], env=env, check=True)
        metadata = prediction / "exl3.metadata.json"
        plan = json.loads(metadata.read_bytes())
        directory, = plan
        plan[directory]["unique_execution_buffer_bytes"] += 1
        drift = prediction / "drift.json"
        drift.write_text(json.dumps(plan))

        # Distinct output paths force invocation misses, preserving the variant identity.
        for phase in ("reject-cold", "cold", "reject-warm", "warm"):
            slots = build / f"{phase}.slots"
            slots.mkdir()
            env["CUTEAFD_EXPORT_HOST_SLOT_DIR"] = str(slots)
            stage = build / phase
            output = stage / "package"
            raw = stage / "build"
            stats = build / f"{phase}.stats"
            reject = phase.startswith("reject")
            result = subprocess.run(
                [sys.executable, root / "scripts/build/export-cache.py", "run", "--build-dir", build,
                 "--output", output, "--output", raw, "--",
                 sys.executable, root / "python/tools/aot/cuteafd_aot_compile.py", "exl3",
                 "--stage-dir", stage, *options, "--cuda-include", cuda / "include", "--cuda-libdir", cuda / "lib64",
                 "--cuda-driver", cuda / "lib64/stubs/libcuda.so", "--cxx", "g++", "--runtime", runtime,
                 "--verify-metadata", drift if reject else metadata],
                env=dict(env, CUTEAFD_EXPORT_CACHE_STATS=str(stats)),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            print(result.stdout)
            assert f"[aot] compiling exl3 for {role}, host limit 1 " in result.stdout
            # A cache hit verifies in the parent, without spawning a compiler worker.
            assert (slots / "0.lock").is_file() == phase.endswith("cold")
            events = [json.loads(line) for line in stats.read_text().splitlines()]
            report, = [event for event in events if event["event"] == "programs" and event["layer"] == "program"]
            if reject:
                assert result.returncode > 0 and "EXL3 metadata mismatch" in result.stdout
                assert "unique_execution_buffer_bytes" in result.stdout
                assert not stage.exists()
                if phase == "reject-cold":
                    assert report["miss_reasons"] == "no-entry:1"
                    for name in ("entries", "identities", "blobs"):
                        assert not any((cache / name).iterdir())
                continue

            assert result.returncode == 0
            assert stage.stat().st_mode & 0o777 == 0o700
            assert report["hits"] == int(phase == "warm")
            assert report["misses"] == int(phase == "cold")
            with (output / directory / "libcuteafd_exl3.so").open("rb") as library:
                assert library.read(4) == b"\x7fELF"
            assert bool(list(raw.rglob("*.o"))) == (phase == "cold")

            verify = [sys.executable, "-S", root / "python/tools/aot/package_exl3_aot.py", "verify",
                      "--package", output, "--role", role, "--runtime", runtime, "--verify-metadata"]
            subprocess.run([*verify, metadata], env=env, check=True)
            mismatch = subprocess.run([*verify, drift], env=env, capture_output=True, text=True)
            assert mismatch.returncode > 0 and "EXL3 metadata mismatch" in mismatch.stderr
            assert "unique_execution_buffer_bytes" in mismatch.stderr
