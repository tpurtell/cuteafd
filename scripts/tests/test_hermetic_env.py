"""A failing helper never prints the job's environment (#846).

Each case runs a nested pytest whose own environment carries a fake secret, the way a
job's API key reaches a direct pytest run, and makes a helper fail inside it. pytest's
long traceback prints every frame's argument values, so a helper handed a copy of
os.environ would put the secret in the report. The fake value must appear in no
output and no saved report. A control case that does copy os.environ shows the check
can see a leak, so a passing guard is not vacuous.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import uuid

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]
SECRET_NAME = "FAKE_SECRET_846"

INNER = '''
import os
import subprocess
import sys
from pathlib import Path

sys.path[:0] = [{lib!r}, {tests!r}]
from hermetic_env import minimal_env
import test_export_cache_narrowing as narrowing

BROKEN = Path({broken!r})


def test_native_key_helper_fails():
    """The real #846 helper: its harness cannot source wip-native-store.sh here."""
    narrowing._eval_wip_native_key(BROKEN, "coordinator", {{}})


def test_minimal_env_child_fails():
    subprocess.run(["bash", "-c", "exit 3"], env=minimal_env(CHILD_SETTING="1"), check=True)


def test_control_copy_of_os_environ_fails():
    subprocess.run(["bash", "-c", "exit 3"], env={{**os.environ, "CHILD_SETTING": "1"}}, check=True)
'''


def _run_inner(tmp_path: Path, secret: str, selection: str) -> tuple[subprocess.CompletedProcess[str], str]:
    broken = tmp_path / "broken-repo"
    (broken / "scripts/build").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/build/build-wip-artifacts.sh", broken / "scripts/build")
    inner = tmp_path / "inner"
    inner.mkdir(exist_ok=True)
    (inner / "test_leak_inner.py").write_text(INNER.format(
        lib=str(ROOT / "scripts/lib"), tests=str(ROOT / "scripts/tests"), broken=str(broken)))
    report = tmp_path / f"report-{selection}.xml"
    # First in the block and printed untruncated (-vv), so a copied environment cannot hide it
    # behind pytest's argument-length limit.
    env = {SECRET_NAME: secret, **minimal_env(PYTHONDONTWRITEBYTECODE="1")}
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-vv", "-p", "no:cacheprovider", "-o", "addopts=", "--tb=long",
         "-rA", "--rootdir", str(inner), "--basetemp", str(tmp_path / f"bt-{selection}"),
         "--junitxml", str(report), "-k", selection, str(inner / "test_leak_inner.py")],
        cwd=inner, env=env, capture_output=True, text=True, timeout=300)
    saved = report.read_text() if report.exists() else ""
    return result, result.stdout + result.stderr + saved


@pytest.mark.parametrize("selection", ["native_key_helper", "minimal_env_child"])
def test_failing_helper_output_never_contains_an_inherited_secret(tmp_path: Path, selection: str) -> None:
    secret = f"fake-{uuid.uuid4().hex}"
    result, output = _run_inner(tmp_path, secret, selection)
    assert result.returncode == 1, "the inner helper must fail for this check to mean anything"
    assert "CalledProcessError" in output
    assert secret not in output, f"{SECRET_NAME}'s fake value reached the failure output of {selection}"


def test_control_copy_of_os_environ_does_leak(tmp_path: Path) -> None:
    secret = f"fake-{uuid.uuid4().hex}"
    result, output = _run_inner(tmp_path, secret, "control_copy")
    assert result.returncode == 1
    assert secret in output, "pytest stopped printing frame arguments; the guard above would pass vacuously"


def test_minimal_env_keeps_test_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fixtures and monkeypatch settings still reach children; overrides win."""
    monkeypatch.setenv("HERMETIC_ENV_846_SET_BY_TEST", "1")
    env = minimal_env({"EXTRA": "2"}, EXTRA="3")
    assert env["HERMETIC_ENV_846_SET_BY_TEST"] == "1" and env["EXTRA"] == "3"
    assert env["PATH"] == os.environ["PATH"] and env["HOME"] == os.environ["HOME"]


def test_minimal_env_keeps_the_jobs_limits() -> None:
    """A child must not see GPUs, go online or use more threads because its environment is minimal."""
    limits = {"CUDA_VISIBLE_DEVICES": "", "NVIDIA_VISIBLE_DEVICES": "void", "HF_HUB_OFFLINE": "1",
              "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
              "MKL_DOMAIN_NUM_THREADS": "MKL_DOMAIN_VML=1"}
    # A fresh process: the limits are inherited at start-up, not set by a test.
    code = ("import json, sys; sys.path.insert(0, sys.argv[1]); import hermetic_env; "
            "print(json.dumps(hermetic_env.minimal_env()))")
    result = subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts/lib")],
                            env=minimal_env(limits, **{SECRET_NAME: "fake"}), capture_output=True, text=True, check=True)
    child = json.loads(result.stdout)
    assert {name: child.get(name) for name in limits} == limits
    assert SECRET_NAME not in child


def test_the_simulated_host_of_a_rust_test_reaches_children() -> None:
    """Rust tests start helpers with CUTEAFD_TEST_HOST; a planner child without it measures the real machine."""
    host = '{"host_ram":[2,1],"gpu_count":1,"gpu_bytes":1,"spark_count":0,"spark_bytes":0}'
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import hermetic_env; "
            "print(hermetic_env.minimal_env().get('CUTEAFD_TEST_HOST'))")
    result = subprocess.run([sys.executable, "-c", code, str(ROOT / "scripts/lib")],
                            env=minimal_env(CUTEAFD_TEST_HOST=host), capture_output=True, text=True, check=True)
    assert result.stdout.strip() == host


def test_a_value_set_again_to_the_jobs_value_reaches_children(tmp_path: Path) -> None:
    """Setting a variable to the value the job already had still counts as set, until it is undone."""
    (tmp_path / "test_same_value_inner.py").write_text(f"""
import sys

import pytest

sys.path.insert(0, {str(ROOT / "scripts/lib")!r})
from hermetic_env import minimal_env

NAME = "HERMETIC_ENV_846_SAME"


def test_same_value(monkeypatch):
    assert NAME not in minimal_env()
    with pytest.MonkeyPatch.context() as outer:
        outer.setenv(NAME, "1")
        assert minimal_env()[NAME] == "1"
        with pytest.MonkeyPatch.context() as inner:
            inner.setenv(NAME, "1")
        assert minimal_env()[NAME] == "1"
        with pytest.MonkeyPatch.context() as inner:
            inner.delenv(NAME)
            assert NAME not in minimal_env()
    assert NAME not in minimal_env()
""")
    env = minimal_env(HERMETIC_ENV_846_SAME="1")
    env.pop("PYTEST_ADDOPTS", None)
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=", "--rootdir", str(tmp_path),
         "--basetemp", str(tmp_path / "bt"), str(tmp_path / "test_same_value_inner.py")],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
