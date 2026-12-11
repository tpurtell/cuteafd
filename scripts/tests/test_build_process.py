"""Isolated tests for scripts/build/build-process.py and WorkerRuns timeout diagnostics."""
from concurrent.futures import CancelledError, ThreadPoolExecutor
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[2]
SUPERVISOR = ROOT / "scripts/build/build-process.py"
SPEC = importlib.util.spec_from_file_location("placement_timeout_diag", ROOT / "scripts/build/export-placement-inputs.py")
publisher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(publisher)


def _wait_pidfile(pidfile: Path, timeout: float = 5.0) -> int:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and not pidfile.exists():
        time.sleep(0.02)
    assert pidfile.exists(), f"child did not write {pidfile}"
    return int(pidfile.read_text().strip())


def test_supervisor_deadline_expiry_reports_explicit_timeout_and_reaps_descendants(tmp_path):
    pidfile = tmp_path / "escaped.pid"
    child = (
        "import pathlib, subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); "
        "time.sleep(60)"
    )
    result = subprocess.run(
        [sys.executable, str(SUPERVISOR), "--timeout", "0.25", "--grace", "2",
         "--label", "compile job", "--", sys.executable, "-c", child, str(pidfile)],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 124
    assert "compile job timed out after 0.25 s" in result.stderr
    assert "terminated (exit" not in result.stderr
    if pidfile.exists():
        pid = int(pidfile.read_text().strip())
        assert not Path(f"/proc/{pid}").exists()


def test_supervisor_default_label_formats_integer_timeout(tmp_path):
    result = subprocess.run(
        [sys.executable, str(SUPERVISOR), "--timeout", "1", "--grace", "2",
         "--", sys.executable, "-c", "import time; time.sleep(60)"],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 124
    assert "build process timed out after 1 s" in result.stderr
    assert "1.0" not in result.stderr
    assert "terminated (exit" not in result.stderr


def test_supervisor_child_exit_124_is_not_reported_as_timeout():
    result = subprocess.run(
        [sys.executable, str(SUPERVISOR), "--timeout", "10", "--grace", "2",
         "--label", "compile job", "--", sys.executable, "-c", "import sys; sys.exit(124)"],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 124
    assert "timed out" not in result.stderr
    assert "terminated" not in result.stderr
    assert result.stderr == ""


def test_supervisor_child_signal_exit_is_not_reported_as_timeout():
    result = subprocess.run(
        [sys.executable, str(SUPERVISOR), "--timeout", "10", "--grace", "2",
         "--label", "compile job", "--", sys.executable, "-c",
         "import os, signal; os.kill(os.getpid(), signal.SIGTERM)"],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 143
    assert "timed out" not in result.stderr
    assert "terminated" not in result.stderr
    assert result.stderr == ""


def test_supervisor_external_sigterm_reports_terminated_not_timeout(tmp_path):
    pidfile = tmp_path / "escaped.pid"
    child = (
        "import pathlib, subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); "
        "time.sleep(60)"
    )
    proc = subprocess.Popen(
        [sys.executable, str(SUPERVISOR), "--timeout", "30", "--grace", "2",
         "--label", "compile job", "--", sys.executable, "-c", child, str(pidfile)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        escaped_pid = _wait_pidfile(pidfile)
        proc.terminate()
        _, stderr = proc.communicate(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    assert proc.returncode == 143
    assert "compile job terminated (exit 143)" in stderr
    assert "timed out" not in stderr
    assert not Path(f"/proc/{escaped_pid}").exists()


@pytest.mark.parametrize("bad_timeout", ["0", "-5"])
def test_supervisor_rejects_non_positive_timeout(bad_timeout):
    result = subprocess.run(
        [sys.executable, str(SUPERVISOR), "--timeout", bad_timeout, "--", sys.executable, "-c", "pass"],
        capture_output=True, text=True, timeout=10,
    )
    assert result.returncode == 2
    assert "positive" in result.stderr


@pytest.mark.parametrize("case,code,timeout_s,expected_code,expect_log_timeout", [
    ("expired", "import time; time.sleep(60)", 0.25, 124, True),
    ("child_124", "import sys; sys.exit(124)", 10, 124, False),
    ("child_sigterm", "import os, signal; os.kill(os.getpid(), signal.SIGTERM)", 10, 143, False),
])
def test_worker_runs_surfaces_exit_limit_and_log_without_mislabeling_timeout(
        tmp_path, capsys, case, code, timeout_s, expected_code, expect_log_timeout):
    log_path = tmp_path / f"{case}.log"
    with publisher.WorkerRuns() as runs, log_path.open("w") as log:
        with pytest.raises(subprocess.CalledProcessError) as exc_info:
            runs.run([sys.executable, "-c", code], env=dict(os.environ), log=log, timeout=timeout_s)
    err = exc_info.value
    parent_stderr = capsys.readouterr().err
    worker_log = log_path.read_text()
    assert err.returncode == expected_code
    for text in (parent_stderr, err.stderr):
        assert f"exit={expected_code}" in text
        assert f"timeout_limit={timeout_s}s" in text
        assert str(log_path) in text
        # Parent WorkerRuns never infers/mislabels timeout expiry from exit code alone.
        assert "timed out" not in text
    if expect_log_timeout:
        assert f"compile job timed out after {timeout_s:g} s" in worker_log
    else:
        assert "timed out" not in worker_log


def test_worker_runs_cancellation_never_mislabeled_as_timeout(tmp_path, capsys):
    pidfile = tmp_path / "cancel.pid"
    log_path = tmp_path / "cancel.log"
    child = (
        "import pathlib, subprocess, sys, time; "
        "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True); "
        "pathlib.Path(sys.argv[1]).write_text(str(p.pid)); "
        "time.sleep(60)"
    )
    with publisher.WorkerRuns() as runs, log_path.open("w") as log:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(runs.run, [sys.executable, "-c", child, str(pidfile)],
                                 env=dict(os.environ), log=log, timeout=30)
            escaped_pid = _wait_pidfile(pidfile)
            runs.cancel()
            with pytest.raises((CancelledError, subprocess.CalledProcessError)):
                future.result(timeout=10)
    parent_stderr = capsys.readouterr().err
    worker_log = log_path.read_text()
    assert not Path(f"/proc/{escaped_pid}").exists()
    assert "compile job terminated (exit 143)" in worker_log
    assert "timed out" not in worker_log
    assert "timed out" not in parent_stderr
    if parent_stderr:
        assert "cancelled" in parent_stderr
        assert str(log_path) in parent_stderr
