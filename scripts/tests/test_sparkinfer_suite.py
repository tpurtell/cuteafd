"""scripts/dev/sparkinfer-suite: completeness, provenance-bound resume and input passthrough.

Docker is replaced by a stub on PATH that plays the in-container runner, so
these run on the CPU gate without a GPU or an image.
"""
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]

STUB = r"""#!/usr/bin/env bash
# docker stub: `image inspect` prints an id; `run` records its arguments and
# writes results the way STUB_MODE says the container behaved.
if [[ "$1" == image ]]; then echo "sha256:${STUB_IMAGE_ID:-aaaa}"; exit 0; fi
out=""; prev=""
for a in "$@"; do
  [[ "$prev" == -v && "$a" == *:/out ]] && out="${a%:/out}"
  prev="$a"
done
printf '%s\n' "$@" > "$out/state/docker-args.txt"
touch "$out/state/results.tsv"
todo=$(grep -v -x -F -f <(cut -f1 "$out/state/results.tsv") "$out/state/files.txt")
case "${STUB_MODE:-complete}" in
  complete) for f in $todo; do printf '%s\t0\t1.0\n' "$f" >> "$out/state/results.tsv"; done; exit 0 ;;
  failing) for f in $todo; do printf '%s\t1\t1.0\n' "$f" >> "$out/state/results.tsv"; done; exit 1 ;;
  partial) printf '%s\t0\t1.0\n' "$(echo "$todo" | head -n1)" >> "$out/state/results.tsv"; exit 0 ;;
  killed) exit 137 ;;
  harness) for f in $todo; do printf '%s\t0\t1.0\n' "$f" >> "$out/state/results.tsv"; done; exit 2 ;;
esac
"""


@pytest.fixture
def env(tmp_path):
    # A minimal checkout around a copy of the scripts: the launcher resolves the
    # transformers pin and the /workspace/cuteafd mount from its own location.
    repo = tmp_path / "cuteafd"
    (repo / "scripts/dev").mkdir(parents=True)
    for name in ("sparkinfer-suite", "sparkinfer-suite-runner.sh"):
        shutil.copy2(ROOT / "scripts/dev" / name, repo / "scripts/dev" / name)
    (repo / "scripts/lib").mkdir()
    for name in ("peerswarm-ephemeral.sh", "peerswarm-ephemeral-memory.py"):
        shutil.copy2(ROOT / "scripts/lib" / name, repo / "scripts/lib" / name)
    (repo / "third_party/transformers/src/transformers").mkdir(parents=True)
    (repo / "third_party/transformers.lock.json").write_text('{"revision": "0000"}\n')
    source = tmp_path / "sparkinfer"
    (source / "b12x").mkdir(parents=True)
    (source / "tests").mkdir()
    (source / "b12x/__init__.py").write_text("")
    (source / "pyproject.toml").write_text("[project]\nname='b12x'\n")
    for name in ("test_a.py", "test_b.py", "test_c.py"):
        (source / "tests" / name).write_text("def test_x():\n    pass\n")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(STUB)
    docker.chmod(docker.stat().st_mode | stat.S_IEXEC)
    # Ordinary suite fixtures must not enroll into the parent durable gate or
    # measure its live memory; managed identity/cap tests use fixed fixtures.
    environ = {k: v for k, v in minimal_env().items()
               if not k.startswith(("CUTEAFD_", "B12X_", "FIR_", "STUB_", "PEERSWARM_JOB_"))}
    environ.pop("PEERSWARM_RESOURCE_TICKET", None)
    environ["PATH"] = f"{bin_dir}:{environ['PATH']}"
    environ.pop("HF_HOME", None)
    return source, tmp_path / "out", environ, repo


def run(env, *extra, **overrides):
    source, out, environ, repo = env
    return subprocess.run([str(repo / "scripts/dev/sparkinfer-suite"), "--source", str(source), "--out", str(out), *extra],
                          env={**environ, **overrides}, capture_output=True, text=True)


def test_a_complete_passing_run_exits_zero_and_records_every_file(env):
    result = run(env)
    assert result.returncode == 0, result.stderr
    rows = (env[1] / "state/results.tsv").read_text().splitlines()
    assert sorted(r.split("\t")[0] for r in rows) == ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"]


def test_test_failures_exit_one(env):
    assert run(env, STUB_MODE="failing").returncode == 1


@pytest.mark.parametrize("mode", ["partial", "killed"])
def test_an_incomplete_run_is_not_a_pass(env, mode):
    result = run(env, STUB_MODE=mode)
    assert result.returncode == 2
    assert "incomplete" in result.stderr


def test_a_harness_failure_with_a_full_table_is_not_a_pass(env):
    result = run(env, STUB_MODE="harness")
    assert result.returncode == 2 and "harness failure" in result.stderr


@pytest.mark.parametrize("flag,value", [("--workers", "0"), ("--workers", "x"), ("--timeout", "0")])
def test_invalid_arguments_are_refused_before_docker_runs(env, flag, value):
    result = run(env, flag, value)
    assert result.returncode == 2
    assert not (env[1] / "state/docker-args.txt").exists()


def test_resume_finishes_an_incomplete_run_of_the_same_source(env):
    assert run(env, STUB_MODE="partial").returncode == 2
    assert run(env).returncode == 0
    assert len((env[1] / "state/results.tsv").read_text().splitlines()) == 3


def test_resume_refuses_results_from_a_different_source_image_or_file_list(env, tmp_path):
    source, out, _, _ = env
    assert run(env).returncode == 0
    (source / "b12x/__init__.py").write_text("changed = True\n")
    changed = run(env)
    assert changed.returncode == 2 and "different source" in changed.stderr
    (source / "b12x/__init__.py").write_text("")
    assert run(env).returncode == 0
    assert run(env, STUB_IMAGE_ID="bbbb").returncode == 2
    subset = tmp_path / "subset.txt"
    subset.write_text("tests/test_a.py\n")
    assert run(env, "--files", str(subset)).returncode == 2
    fresh = run(env, "--files", str(subset), "--fresh")
    assert fresh.returncode == 0
    assert (out / "state/results.tsv").read_text().splitlines() == ["tests/test_a.py\t0\t1.0"]


def test_a_listed_file_that_is_not_in_the_source_is_refused(env, tmp_path):
    listing = tmp_path / "files.txt"
    listing.write_text("tests/test_missing.py\n")
    result = run(env, "--files", str(listing))
    assert result.returncode == 2 and "is not a file" in result.stderr


def _expected_default_memory_cap(meminfo=Path("/proc/meminfo")):
    try:
        totals = re.findall(r"^MemTotal:\s+([0-9]+)\s+kB\s*$", meminfo.read_text(), re.M)
    except OSError:
        return "24g"
    if len(totals) == 1 and re.fullmatch(r"[1-9][0-9]{0,15}", totals[0]):
        half_bytes = int(totals[0]) * 512
        if half_bytes < 24 * 1024**3:
            return str(max(6 * 1024**2, half_bytes))
    return "24g"


def test_inputs_are_mounted_and_forwarded(env, tmp_path):
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    vendor = tmp_path / "vendor"
    vendor.mkdir()
    other = tmp_path / "other"
    other.mkdir()
    result = run(env, "--env", "STEP5_REFERENCE_SNAPSHOT", FIR_BASELINE_SOURCE=str(baseline),
                 CUTEAFD_PE_VENDOR_DIR=str(vendor), STEP5_REFERENCE_SNAPSHOT=str(other), UNRELATED_PATH=str(other))
    assert result.returncode == 0, result.stderr
    args = (env[1] / "state/docker-args.txt").read_text().splitlines()
    assert "PYTHONPATH=/work:/workspace/cuteafd/third_party/transformers/src" in args
    assert "MKL_DOMAIN_NUM_THREADS=MKL_DOMAIN_VML=1" in args  # #1249
    assert args[args.index("--pids-limit") + 1] == "8192"  # #1250
    expected_mem = _expected_default_memory_cap()
    assert args[args.index("--memory") + 1] == expected_mem  # #1259
    assert args[args.index("--memory-swap") + 1] == expected_mem  # #1259
    assert args.count("--memory") == 1 and args.count("--memory-swap") == 1
    assert f"{env[3]}:/workspace/cuteafd:ro" in args
    for name, path in (("FIR_BASELINE_SOURCE", baseline), ("CUTEAFD_PE_VENDOR_DIR", vendor),
                       ("STEP5_REFERENCE_SNAPSHOT", other)):
        assert f"{name}={path}" in args and f"{path}:{path}:ro" in args
    assert not any(a.startswith("UNRELATED_PATH=") for a in args)


def test_resume_is_invalidated_by_imported_benchmark_sources(env):
    source = env[0]
    (source / "benchmarks").mkdir()
    (source / "benchmarks/benchmark_x.py").write_text("X = 1\n")
    assert run(env).returncode == 0
    (source / "benchmarks/benchmark_x.py").write_text("X = 2\n")
    assert run(env).returncode == 2


def test_resume_is_invalidated_by_the_mounted_transformers_checkout(env):
    repo = env[3]
    checkout = repo / "third_party/transformers"
    git = ["git", "-C", str(checkout), "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
    (checkout / "src/transformers/__init__.py").write_text("V = 1\n")
    subprocess.run([*git, "init", "-q"], check=True)
    subprocess.run([*git, "add", "-A"], check=True)
    subprocess.run([*git, "commit", "-q", "-m", "one"], check=True)
    assert run(env).returncode == 0
    assert run(env).returncode == 0  # same commit, clean: resumable
    (checkout / "src/transformers/__init__.py").write_text("V = 2\n")
    assert run(env).returncode == 2  # uncommitted change
    subprocess.run([*git, "commit", "-q", "-am", "two"], check=True)
    assert run(env).returncode == 2  # new commit, lock file unchanged
    assert run(env, "--fresh").returncode == 0


def test_resume_is_invalidated_by_hf_home_and_by_optional_inputs(env, tmp_path):
    first, second, vendor = tmp_path / "hf1", tmp_path / "hf2", tmp_path / "vendor"
    for path in (first, second, vendor):
        path.mkdir()
    assert run(env, "--hf-home", str(first)).returncode == 0
    assert run(env, "--hf-home", str(first)).returncode == 0
    assert run(env, "--hf-home", str(second)).returncode == 2
    assert run(env, "--hf-home", str(first), CUTEAFD_PE_VENDOR_DIR=str(vendor)).returncode == 2
    provenance = (env[1] / "state/provenance.txt").read_text()
    assert str(first) not in provenance and "HF_HOME=" in provenance


def test_unmanaged_memory_override_and_invalid_refusal(env):
    ok = run(env, CUTEAFD_DEV_MEMORY="16g")
    assert ok.returncode == 0, ok.stderr
    args = (env[1] / "state/docker-args.txt").read_text().splitlines()
    assert args[args.index("--memory") + 1] == "16g"
    assert args[args.index("--memory-swap") + 1] == "16g"
    assert args.count("--memory") == 1 and args.count("--memory-swap") == 1
    assert not any(a.startswith("CUTEAFD_DEV_MEMORY=") for a in args)
    assert "CUTEAFD_DEV_MEMORY=" not in (env[1] / "state/provenance.txt").read_text()


def test_resume_succeeds_when_cuteafd_dev_memory_changes(env):
    # A run that hits the default memory cap partway must resume cleanly with a higher cap.
    partial = run(env, STUB_MODE="partial")
    assert partial.returncode == 2
    resumed = run(env, CUTEAFD_DEV_MEMORY="48g")
    assert resumed.returncode == 0, resumed.stderr
    assert len((env[1] / "state/results.tsv").read_text().splitlines()) == 3
    args = (env[1] / "state/docker-args.txt").read_text().splitlines()
    assert args[args.index("--memory") + 1] == "48g"
    assert args[args.index("--memory-swap") + 1] == "48g"
    assert not any(a.startswith("CUTEAFD_DEV_MEMORY=") for a in args)
    assert "CUTEAFD_DEV_MEMORY=" not in (env[1] / "state/provenance.txt").read_text()
    rerun = run(env, CUTEAFD_DEV_MEMORY="16g")
    assert rerun.returncode == 0, rerun.stderr


@pytest.mark.parametrize("bad", ["0", "0g", "-16g", "5m", "16gb", "max"])
def test_unmanaged_invalid_memory_refused_before_docker_run(env, bad):
    res = run(env, CUTEAFD_DEV_MEMORY=bad)
    assert res.returncode == 2
    assert "CUTEAFD_DEV_MEMORY" in res.stderr
    assert not (env[1] / "state/docker-args.txt").exists()


def test_managed_job_preserves_ephemeral_memory_admission(env, tmp_path):
    _, out, _, repo = env
    # Fix MemAvailable inside the fixture copy so the test never depends on host RAM.
    (repo / "scripts/lib/peerswarm-ephemeral-memory.py").write_text(
        f"#!{sys.executable}\n"
        "import importlib.util, sys\n"
        "from pathlib import Path\n"
        f"spec = importlib.util.spec_from_file_location('m', Path({str(ROOT / 'scripts/lib/peerswarm-ephemeral-memory.py')!r}))\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "print(m.resolve_cap(sys.argv[1], 'MemAvailable: 67108864 kB\\n'))\n"
    )
    cli = tmp_path / "fake-peerswarm"
    cli.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "printf '%s\\n' \"$*\" > \"$ADMIT_LOG\"\n"
        "printf '%s %s/cid\\n' '42949672960' \"$PEERSWARM_ROOT\"\n"
    )
    cli.chmod(0o755)
    gen = "a" * 32
    ws = "b" * 64
    unit = f"peerswarm-cuteafd-suite-r1-{gen}.service"
    res = run(
        env,
        ADMIT_LOG=str(tmp_path / "admit.txt"),
        PEERSWARM_ROOT=str(tmp_path),
        PEERSWARM_EPHEMERAL_CLI=str(cli),
        PEERSWARM_JOB_GEN=gen,
        PEERSWARM_JOB_WORKSPACE="v2:" + ws,
        PEERSWARM_JOB_UNIT=unit,
        PEERSWARM_JOB_ID="77",
    )
    assert res.returncode == 0, res.stderr
    admit = (tmp_path / "admit.txt").read_text().strip()
    assert f"--cap {64 * 1024**3} --auto" in admit
    args = (out / "state/docker-args.txt").read_text().splitlines()
    assert args[args.index("--memory") + 1] == "42949672960"
    assert args[args.index("--memory-swap") + 1] == "42949672960"
    assert args.count("--memory") == 1 and args.count("--memory-swap") == 1
    assert args[args.index("--cidfile") + 1] == f"{tmp_path}/cid"
    assert f"io.peerswarm.generation={gen}" in args
