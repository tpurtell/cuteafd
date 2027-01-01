"""Opt-in #1729 T4 real FP8 package gate. Run in a CPU dev image with a build slot.

scripts/build/cuteafd-dev.sh cpu -- env CUTEAFD_TEST_FP8_STAGE_B=1 python3 -m pytest -vs python/tests/test_fp8_moe_stage_b.py
"""
import copy
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile

import pytest


def read_events(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest.mark.dev
@pytest.mark.skipif(os.getenv("CUTEAFD_TEST_FP8_STAGE_B") != "1", reason="requires real FP8 AOT compilation")
@pytest.mark.parametrize("role", ["coordinator", "spark"])
def test_fp8_stage_b(role):
    from cutlass.cute.export.aot_config import get_libdir

    assert os.environ["CUTEAFD_EXPORT_IMAGE_ID"].startswith("sha256:")
    # Use the real checkout mount for the recorder, including the pinned fork.
    root = Path(__file__).resolve().parents[2]
    if source := os.getenv("CUTEAFD_SPARKINFER_SOURCE_DIR"):
        root = Path(source).parents[1]
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    runtime = Path(get_libdir()) / "libcute_dsl_runtime.so"
    options = ["--role", role, "--geometry", "glm", "--layouts", "tp2", "--capacities", "1,128,4096"]
    with tempfile.TemporaryDirectory(dir=os.environ["CUTEAFD_BUILD_ROOT"], prefix="fp8-stage-b-") as tmp:
        build = Path(tmp)
        cache = build / "cache"
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="release",
                   CUTEAFD_EXPORT_JOBS="1",
                   CUTEAFD_EXPORT_CACHE=str(cache), CUTEAFD_EXPORT_CACHE_REQUIRE_HIT="0",
                   CUTEAFD_EXPORT_CACHE_DISABLE_STANDALONE_PROGRAMS="0")
        prediction = build / "prediction"
        subprocess.run([sys.executable, root / "python/tools/aot/package_fp8_moe_aot.py", "build",
                        *options, "--metadata-only", "--output", prediction], env=env, check=True)
        assert not cache.exists()
        assert list(prediction.iterdir()) == [prediction / "metadata.json"]
        metadata = prediction / "metadata.json"
        plan = json.loads(metadata.read_text())
        canonical = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False)
        expected_digest = hashlib.sha256(canonical.encode()).hexdigest()
        programs = plan["programs"]["tp2"]
        stems = sorted(p["stem"] for p in programs)
        assert {p["capacity"] for p in programs if not p["segmented"]} == {1, 128, 4096}
        assert any(p["segmented"] for p in programs) == (role == "spark")
        assert any(p["core_only"] for p in programs) == (role == "spark")

        # Leave the layout summary untouched. Only full per-program parity can catch this.
        program = next(p for p in programs if p["capacity"] == 128 and not p["core_only"])
        scratch = program["scratch"]
        program["scratch"] += 1
        drift = build / "drift.json"
        drift.write_text(json.dumps(plan))
        program["scratch"] = scratch
        reuse_drift = drift
        if role == "spark":
            reuse_drift = build / "reply-drift.json"
            changed = copy.deepcopy(plan)
            reply = next(p["reply_layouts"][0] for p in changed["programs"]["tp2"] if p.get("reply_layouts"))
            reply["metadata_bytes"] += 1024
            reuse_drift.write_text(json.dumps(changed))
        for phase in ("reject", "cold", "warm"):
            # The wrapper installs the read recorder. Distinct relative paths force
            # invocation misses while retaining exactly the same program identities.
            slots = build / f"{phase}.slots"
            slots.mkdir()
            env["CUTEAFD_EXPORT_HOST_SLOT_DIR"] = str(slots)
            stage = build / phase
            output = stage / "package"
            raw = stage / "build"
            stats = cache / f"{phase}.stats"
            trace = cache / f"{phase}.trace"
            result = subprocess.run(
                [sys.executable, root / "scripts/build/export-cache.py", "run", "--build-dir", build,
                 "--output", output, "--output", raw, "--",
                 sys.executable, root / "python/tools/aot/cuteafd_aot_compile.py", "fp8",
                 "--stage-dir", stage, *options, "--cuda-include", cuda / "include", "--cuda-libdir", cuda / "lib64",
                 "--runtime", runtime, "--verify-metadata", drift if phase == "reject" else metadata],
                env=dict(env, CUTEAFD_EXPORT_CACHE_STATS=str(stats), CUTEAFD_EXPORT_CACHE_TRACE=str(trace)),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            )
            print(result.stdout)
            assert f"[aot] compiling fp8 for {role}, host limit 1 " in result.stdout
            assert (slots / "0.lock").is_file()
            events = read_events(stats)
            assert not any(e.get("layer") == "invocation" and e["event"] == "hit" for e in events)
            report, = [e for e in events if e["event"] == "programs" and e["layer"] == "program"]
            assert report["uncacheable"] == report["unidentified"] == 0
            assert report["hits"] == (len(stems) if phase == "warm" else 0)
            assert report["misses"] == (len(stems) if phase == "cold" else 0)
            if phase != "warm":
                assert report["miss_reasons"] == f"no-entry:{len(stems)}"
            assert sorted(e["label"] for e in read_events(trace)) == (stems if phase == "cold" else [])
            if phase == "reject":
                assert result.returncode > 0 and "FP8 MoE metadata mismatch" in result.stdout
                changes = re.findall(r'^([-+]) +"scratch": (\d+),?$', result.stdout, re.MULTILINE)
                assert changes == [("-", str(scratch + 1)), ("+", str(scratch))]
                assert not stage.exists()
                # Backend compiler intermediates are separate from published cache records.
                for name in ("entries", "identities", "blobs"):
                    assert not any((cache / name).iterdir())
                continue

            assert result.returncode == 0
            assert stage.stat().st_mode & 0o777 == 0o700
            assert sorted(p.stem for p in raw.rglob("*.o")) == stems
            assert sorted(p.stem for p in raw.rglob("fp8moe_*.h")) == stems
            with (output / "tp2/libcuteafd_fp8moe.so").open("rb") as library:
                assert library.read(4) == b"\x7fELF"
            manifest = json.loads((output / "manifest.json").read_text())
            assert manifest["metadata_sha256"] == expected_digest
            verify = [sys.executable, root / "python/tools/aot/package_fp8_moe_aot.py", "verify",
                      "--package", output, "--verify-metadata"]
            subprocess.run([*verify, metadata], check=True, env=env)
            reject = subprocess.run([*verify, reuse_drift], env=env, capture_output=True, text=True)
            assert reject.returncode > 0 and "metadata_sha256" in reject.stderr
            layout = manifest["layouts"]["tp2"]
            assert [r["capacity"] for r in layout.pop("decode_recipe")] == [1, 128]
            assert layout == plan["manifest"]["layouts"]["tp2"]
