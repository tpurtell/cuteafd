"""Unit tests for exit-137 preservation and systemd-oomd diagnostics in golden-run.py (#1434)."""
from __future__ import annotations

import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location('golden_run_oomd', ROOT / 'scripts/bench/golden-run.py')
gr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gr)

SAMPLE_OOMD_OUTPUT = "\n".join([
    "2026-12-27T06:51:19+08:00 raptor systemd-oomd[1070]: Considered 82 cgroups for killing, top candidates were:",
    "2026-12-27T06:51:19+08:00 raptor systemd-oomd[1070]:         Path: /cuteafd.slice/cuteafd-containers.slice/docker-04d048ffe46eaee0608dbea58fe3c43d7e8ad3462ddaa5e60eef0e6148c031b8.scope",
    "2026-12-27T06:51:19+08:00 raptor systemd-oomd[1070]:                 Current Memory Usage: 18.2G",
    "2026-12-27T06:51:19+08:00 raptor systemd-oomd[1070]: Killed /cuteafd.slice/cuteafd-containers.slice/docker-04d048ffe46eaee0608dbea58fe3c43d7e8ad3462ddaa5e60eef0e6148c031b8.scope due to memory pressure for /cuteafd.slice/cuteafd-containers.slice being 67.27% > 60.00% for > 20s with reclaim activity",
])


def test_filter_oomd_kill_lines_prefers_container_scope_and_ignores_unrelated():
    mixed = "\n".join([
        "2026-12-27T06:51:10+08:00 raptor systemd-oomd[1070]: Killed /user.slice/user-1000.slice/user@1000.service/tmux-spawn-abc.scope due to memory pressure",
        SAMPLE_OOMD_OUTPUT,
    ])
    lines = gr.filter_oomd_kill_lines(mixed)
    assert len(lines) == 1
    assert "docker-04d048ffe46eaee0608dbea58fe3c43d7e8ad3462ddaa5e60eef0e6148c031b8.scope" in lines[0]
    assert "67.27% > 60.00%" in lines[0]

    # Exact container ID matching narrows when multiple container kills appear.
    two = "\n".join([
        "2026-12-27T06:51:18+08:00 raptor systemd-oomd[1070]: Killed /cuteafd.slice/cuteafd-containers.slice/docker-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa.scope due to memory pressure",
        "2026-12-27T06:51:19+08:00 raptor systemd-oomd[1070]: Killed /cuteafd.slice/cuteafd-containers.slice/docker-04d048ffe46eaee0608dbea58fe3c43d7e8ad3462ddaa5e60eef0e6148c031b8.scope due to memory pressure",
    ])
    exact = gr.filter_oomd_kill_lines(two, container_id="04d048ffe46eaee0608dbea58fe3c43d7e8ad3462ddaa5e60eef0e6148c031b8")
    assert len(exact) == 1
    assert "04d048ff" in exact[0]


def test_query_oomd_kills_degrades_cleanly_when_journalctl_missing_or_fails(monkeypatch):
    def _missing(*_a, **_kw):
        raise FileNotFoundError("no journalctl")

    monkeypatch.setattr(gr.subprocess, "run", _missing)
    assert gr.query_oomd_kills(1000.0, 1010.0) == []

    def _timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd=["journalctl"], timeout=5.0)

    monkeypatch.setattr(gr.subprocess, "run", _timeout)
    assert gr.query_oomd_kills(1000.0, 1010.0) == []

    def _nonzero(*_a, **_kw):
        return subprocess.CompletedProcess(args=["journalctl"], returncode=1, stdout="", stderr="denied")

    monkeypatch.setattr(gr.subprocess, "run", _nonzero)
    assert gr.query_oomd_kills(1000.0, 1010.0) == []


def _run_arm_fixture(tmp_path, monkeypatch, *, proc_rc, oomd_lines, timed_out=False):
    root = tmp_path / "golden"
    root.mkdir()
    slot = dict(
        instance="inst", slot="slot", root=str(tmp_path), image="dev:img", image_id="sha256:" + "a" * 64,
        image_record={"tags": []}, seal_sha256="b" * 64, artifact_manifest_sha256="c" * 64,
        source_commit="d" * 40, source_dirty=False,
    )
    state = dict(
        task="t1434", family="ling33", root=str(root), gpus=[0, 1], locks=["gpu0", "gpu1"],
        snapshot="/snap", snapshot_container="/snap", hub="/hub", timeout=30,
        golden=["ling33-golden"], extra_mounts=[], mode="golden",
        native_test=None, native_test_sha256=None, fixtures=None, fixtures_writable=False,
        sparks=None, rdma=False, serving_args=[], slots={"A": slot},
    )
    arms = {"A": {"instance": "inst", "slot": "slot", "env": {}, "args": []}}

    class _FakeSampler:
        def __init__(self, *_a, **_kw): pass
        def __enter__(self): return self
        def __exit__(self, *_a): return False
        def summary(self): return {}

    class _FakeProc:
        pid = 999999

        def __init__(self, stdout):
            self._polled = None
            stdout.write("ling33-golden starting...\n")
            stdout.flush()

        def wait(self, timeout=None):
            if timed_out and timeout is not None:
                raise subprocess.TimeoutExpired(cmd=["docker"], timeout=timeout)
            self._polled = proc_rc
            return proc_rc

        def poll(self):
            return self._polled

    monkeypatch.setattr(gr, "docker_command", lambda *a, **kw: (["docker", "run", "fake"], {}))
    monkeypatch.setattr(gr, "PowerSampler", _FakeSampler)
    monkeypatch.setattr(gr, "governor_summary", lambda: None)
    monkeypatch.setattr(gr, "remove_container", lambda _name: None)
    monkeypatch.setattr(gr.os, "killpg", lambda _pid, _sig: None)
    monkeypatch.setattr(gr.subprocess, "Popen", lambda _cmd, stdout, **_kw: _FakeProc(stdout))
    monkeypatch.setattr(gr, "query_oomd_kills", lambda _since, _until, **_kw: list(oomd_lines))

    rec = gr.run_arm(state, "A", 1, arms)
    summary = gr.write_summary(state, [rec], [])
    return rec, root / "A" / "r1", summary


def test_run_arm_exit_137_with_oomd_match_quotes_journal_in_log_and_summary(tmp_path, monkeypatch, capsys):
    oomd_line = SAMPLE_OOMD_OUTPUT.splitlines()[-1]
    rec, run_dir, summary = _run_arm_fixture(tmp_path, monkeypatch, proc_rc=137, oomd_lines=[oomd_line])
    assert rec["exit"] == 137
    assert "exit 137; systemd-oomd" in rec["problem"]
    assert rec["oomd_kills"] == [oomd_line]
    log_text = (run_dir / "log").read_text()
    assert "container exited with 137 (SIGKILL; systemd-oomd kill observed)" in log_text
    assert oomd_line in log_text
    assert "systemd-oomd:" in summary
    assert oomd_line in summary
    assert oomd_line in capsys.readouterr().err
    saved = json.loads((run_dir / "argv.json").read_text())
    assert saved["oomd_kills"] == [oomd_line]


def test_run_arm_exit_137_without_oomd_match_still_explains_sigkill(tmp_path, monkeypatch):
    rec, run_dir, summary = _run_arm_fixture(tmp_path, monkeypatch, proc_rc=137, oomd_lines=[])
    assert rec["exit"] == 137
    assert "exit 137; OOM or external kill" in rec["problem"]
    assert "oomd_kills" not in rec
    log_text = (run_dir / "log").read_text()
    assert "container exited with 137 (SIGKILL; OOM or external kill; no matching systemd-oomd entry)" in log_text
    assert "exit 137" in summary


def test_run_arm_non_137_failure_with_oomd_match_quotes_oomd_line(tmp_path, monkeypatch):
    oomd_line = SAMPLE_OOMD_OUTPUT.splitlines()[-1]
    rec, run_dir, summary = _run_arm_fixture(tmp_path, monkeypatch, proc_rc=1, oomd_lines=[oomd_line])
    assert rec["exit"] == 1
    assert "systemd-oomd killed a container during run" in rec["problem"]
    assert rec["oomd_kills"] == [oomd_line]
    assert oomd_line in (run_dir / "log").read_text()
    assert oomd_line in summary


def test_run_arm_timeout_does_not_mislabel_as_oomd(tmp_path, monkeypatch):
    oomd_line = SAMPLE_OOMD_OUTPUT.splitlines()[-1]
    rec, _run_dir, _summary = _run_arm_fixture(tmp_path, monkeypatch, proc_rc=137, oomd_lines=[oomd_line], timed_out=True)
    assert rec["exit"] == 124
    assert "timed out" in rec["problem"]
    assert "oomd_kills" not in rec


@pytest.mark.parametrize("arm_rc,expected_rc", [(137, 137), (1, 1), (0, 0)])
def test_main_preserves_exit_137_instead_of_masking_to_1(tmp_path, monkeypatch, arm_rc, expected_rc):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"vocab_size": 16}')
    root = tmp_path / f"out-{arm_rc}"

    class _FakeGrant:
        def __enter__(self): return {"ticket_seq": None}
        def __exit__(self, *a): return False

    monkeypatch.setattr(gr, "serving_args", lambda: [])
    monkeypatch.setattr(gr, "preflight", lambda state, arms, at_grant=True: {"a": {"image": "img", "commit": "abc"}})
    monkeypatch.setattr(gr, "ensure_rtx_power_mode", lambda state: None)
    monkeypatch.setattr(gr, "write_summary", lambda *a, **kw: "summary")
    monkeypatch.setattr(gr.hwlock, "hold", lambda *a, **kw: _FakeGrant())
    monkeypatch.setattr(gr.hwlock, "check_preflight", lambda *a, **kw: None)
    monkeypatch.setattr(gr, "build_state", lambda args, arms: {
        "task": args.task, "family": args.family, "root": str(root),
        "gpus": [0], "memory": None, "snapshot": str(model_dir), "snapshot_container": "/model",
        "hub": str(tmp_path), "timeout": 60, "golden": ["true"], "extra_mounts": [],
        "mode": "command", "native_test": None, "native_test_sha256": None, "fixtures": None,
        "fixtures_writable": False, "sparks": None, "rdma": False, "locks": ["gpu0"],
        "power_lock": False, "vocab": 16,
    })
    monkeypatch.setattr(gr, "run_arm", lambda *a, **kw: {"arm": "a", "repeat": 1, "exit": arm_rc})

    rc = gr.main(["--task", f"t{arm_rc}", "--family", "glmf", "--model", str(model_dir),
                  "--arm", "a=inst:slot", "--command", "--", "true"])
    assert rc == expected_rc
