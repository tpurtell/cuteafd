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

OUR_CID = "04d048ffe46eaee0608dbea58fe3c43d7e8ad3462ddaa5e60eef0e6148c031b8"
OTHER_CID = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

OUR_KILL_LINE = (
    f"2026-12-27T06:51:19+08:00 raptor systemd-oomd[1070]: "
    f"Killed /cuteafd.slice/cuteafd-containers.slice/docker-{OUR_CID}.scope "
    f"due to memory pressure for /cuteafd.slice/cuteafd-containers.slice being 67.27% > 60.00% for > 20s with reclaim activity"
)
OTHER_KILL_LINE = (
    f"2026-12-27T06:51:18+08:00 raptor systemd-oomd[1070]: "
    f"Killed /cuteafd.slice/cuteafd-containers.slice/docker-{OTHER_CID}.scope "
    f"due to memory pressure for /cuteafd.slice/cuteafd-containers.slice being 65.00% > 60.00% for > 20s with reclaim activity"
)
SAMPLE_OOMD_OUTPUT = "\n".join([
    "2026-12-27T06:51:19+08:00 raptor systemd-oomd[1070]: Considered 82 cgroups for killing, top candidates were:",
    f"2026-12-27T06:51:19+08:00 raptor systemd-oomd[1070]:         Path: /cuteafd.slice/cuteafd-containers.slice/docker-{OUR_CID}.scope",
    "2026-12-27T06:51:19+08:00 raptor systemd-oomd[1070]:                 Current Memory Usage: 18.2G",
    OUR_KILL_LINE,
])


def test_partition_oomd_requires_exact_scope_and_never_falls_back_to_unrelated():
    mixed = "\n".join([
        "2026-12-27T06:51:10+08:00 raptor systemd-oomd[1070]: Killed /user.slice/user-1000.slice/user@1000.service/tmux-spawn-abc.scope due to memory pressure",
        OTHER_KILL_LINE,
        SAMPLE_OOMD_OUTPUT,
    ])
    res = gr.partition_oomd_kill_lines(mixed, container_id=OUR_CID)
    assert res["matched"] == [OUR_KILL_LINE]
    assert res["other"] == [OTHER_KILL_LINE]

    # When our container ID is known and only an unrelated container died, matched MUST be empty!
    unrelated_only = gr.partition_oomd_kill_lines(OTHER_KILL_LINE, container_id=OUR_CID)
    assert unrelated_only["matched"] == []
    assert unrelated_only["other"] == [OTHER_KILL_LINE]
    assert gr.filter_oomd_kill_lines(OTHER_KILL_LINE, container_id=OUR_CID) == []

    # When container_id is unknown (None), never causally attribute an arbitrary container kill.
    no_cid = gr.partition_oomd_kill_lines(OTHER_KILL_LINE, container_id=None)
    assert no_cid["matched"] == []
    assert no_cid["other"] == [OTHER_KILL_LINE]


def test_query_oomd_kills_distinguishes_unavailable_none_from_checked_empty(monkeypatch):
    def _missing(*_a, **_kw):
        raise FileNotFoundError("no journalctl")

    monkeypatch.setattr(gr.subprocess, "run", _missing)
    assert gr.query_oomd_kills(1000.0, 1010.0, container_id=OUR_CID) is None

    def _timeout(*_a, **_kw):
        raise subprocess.TimeoutExpired(cmd=["journalctl"], timeout=5.0)

    monkeypatch.setattr(gr.subprocess, "run", _timeout)
    assert gr.query_oomd_kills(1000.0, 1010.0, container_id=OUR_CID) is None

    def _nonzero(*_a, **_kw):
        return subprocess.CompletedProcess(args=["journalctl"], returncode=1, stdout="", stderr="denied")

    monkeypatch.setattr(gr.subprocess, "run", _nonzero)
    assert gr.query_oomd_kills(1000.0, 1010.0, container_id=OUR_CID) is None

    def _empty_ok(*_a, **_kw):
        return subprocess.CompletedProcess(args=["journalctl"], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gr.subprocess, "run", _empty_ok)
    assert gr.query_oomd_kills(1000.0, 1010.0, container_id=OUR_CID) == {"matched": [], "other": []}


def _run_arm_fixture(tmp_path, monkeypatch, *, proc_rc, journal_stdout=None, journal_ok=True,
                     written_cid=OUR_CID, timed_out=False):
    root = tmp_path / "golden"
    root.mkdir(parents=True)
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

        def __init__(self, cmd, stdout):
            self._polled = None
            if "--cidfile" in cmd and written_cid is not None:
                cid_path = Path(cmd[cmd.index("--cidfile") + 1])
                cid_path.write_text(written_cid + "\n")
            stdout.write("ling33-golden starting...\n")
            stdout.flush()

        def wait(self, timeout=None):
            if timed_out and timeout is not None:
                raise subprocess.TimeoutExpired(cmd=["docker"], timeout=timeout)
            self._polled = proc_rc
            return proc_rc

        def poll(self):
            return self._polled

    def _fake_docker_cmd(st, name, arm, sl, out_dir, golden, packages=None, *, cidfile=None):
        cmd = ["docker", "run", "--rm"]
        if cidfile:
            cmd += ["--cidfile", str(cidfile)]
        cmd += ["fake"]
        return cmd, {}

    def _fake_query(since_epoch, until_epoch, *, container_id=None, **_kw):
        if not journal_ok:
            return None
        return gr.partition_oomd_kill_lines(journal_stdout or "", container_id=container_id)

    monkeypatch.setattr(gr, "docker_command", _fake_docker_cmd)
    monkeypatch.setattr(gr, "PowerSampler", _FakeSampler)
    monkeypatch.setattr(gr, "governor_summary", lambda: None)
    monkeypatch.setattr(gr, "remove_container", lambda _name: None)
    monkeypatch.setattr(gr.os, "killpg", lambda _pid, _sig: None)
    monkeypatch.setattr(gr.subprocess, "Popen", lambda cmd, stdout, **_kw: _FakeProc(cmd, stdout))
    monkeypatch.setattr(gr, "query_oomd_kills", _fake_query)

    rec = gr.run_arm(state, "A", 1, arms)
    summary = gr.write_summary(state, [rec], [])
    return rec, root / "A" / "r1", summary


def test_run_arm_exit_137_with_exact_cid_match_quotes_journal_and_cleans_cidfile(tmp_path, monkeypatch, capsys):
    rec, run_dir, summary = _run_arm_fixture(tmp_path, monkeypatch, proc_rc=137, journal_stdout=SAMPLE_OOMD_OUTPUT)
    assert rec["exit"] == 137
    assert rec["container_id"] == OUR_CID
    assert "exit 137; systemd-oomd" in rec["problem"]
    assert rec["oomd_kills"] == [OUR_KILL_LINE]
    assert not (run_dir.parent / ".r1.cid").exists()
    log_text = (run_dir / "log").read_text()
    assert "container exited with 137 (SIGKILL; systemd-oomd killed this container)" in log_text
    assert OUR_KILL_LINE in log_text
    assert "systemd-oomd:" in summary
    assert OUR_KILL_LINE in summary
    assert OUR_KILL_LINE in capsys.readouterr().err
    saved = json.loads((run_dir / "argv.json").read_text())
    assert saved["oomd_kills"] == [OUR_KILL_LINE]
    assert saved["container_id"] == OUR_CID


def test_run_arm_exit_137_with_only_unrelated_container_kill_does_not_misattribute(tmp_path, monkeypatch):
    rec, run_dir, summary = _run_arm_fixture(tmp_path, monkeypatch, proc_rc=137, journal_stdout=OTHER_KILL_LINE)
    assert rec["exit"] == 137
    assert rec["container_id"] == OUR_CID
    assert rec["problem"] == "killed by SIGKILL (exit 137; OOM or external kill)"
    assert "systemd-oomd" not in rec["problem"]
    assert "oomd_kills" not in rec
    log_text = (run_dir / "log").read_text()
    assert "no matching systemd-oomd entry for this container" in log_text
    assert "unrelated host systemd-oomd activity (different scope; not attributed to this container)" in log_text
    assert OTHER_KILL_LINE in log_text
    assert "systemd-oomd:\n\n```" not in summary


def test_run_arm_exit_137_when_journal_unavailable_reports_unchecked(tmp_path, monkeypatch):
    rec, run_dir, _summary = _run_arm_fixture(tmp_path, monkeypatch, proc_rc=137, journal_ok=False)
    assert rec["exit"] == 137
    assert rec["oomd_check"] == "unavailable"
    assert "oomd_kills" not in rec
    log_text = (run_dir / "log").read_text()
    assert "systemd-oomd journal could not be checked" in log_text
    assert "no matching systemd-oomd entry" not in log_text


def test_run_arm_non_137_failure_only_attributes_exact_container_match(tmp_path, monkeypatch):
    rec_match, run_dir_match, summary_match = _run_arm_fixture(
        tmp_path / "m", monkeypatch, proc_rc=1, journal_stdout=SAMPLE_OOMD_OUTPUT,
    )
    assert rec_match["exit"] == 1
    assert "systemd-oomd killed this container during run" in rec_match["problem"]
    assert rec_match["oomd_kills"] == [OUR_KILL_LINE]
    assert OUR_KILL_LINE in (run_dir_match / "log").read_text()
    assert OUR_KILL_LINE in summary_match

    # Unrelated container kill on shared host MUST NOT be attributed to a non-137 failure!
    rec_other, run_dir_other, _ = _run_arm_fixture(
        tmp_path / "o", monkeypatch, proc_rc=1, journal_stdout=OTHER_KILL_LINE,
    )
    assert rec_other["exit"] == 1
    assert rec_other["problem"] is None
    assert "oomd_kills" not in rec_other
    assert "systemd-oomd" not in (run_dir_other / "log").read_text()


def test_run_arm_timeout_does_not_mislabel_as_oomd(tmp_path, monkeypatch):
    rec, _run_dir, _summary = _run_arm_fixture(
        tmp_path, monkeypatch, proc_rc=137, journal_stdout=SAMPLE_OOMD_OUTPUT, timed_out=True,
    )
    assert rec["exit"] == 124
    assert "timed out" in rec["problem"]
    assert "oomd_kills" not in rec


def _run_sm121_fixture(tmp_path, monkeypatch, *, proc_rc, ssh_probe_result):
    root = tmp_path / "golden"
    root.mkdir()
    slot = dict(
        root="/remote/slot", image="dev:img", image_id="sha256:" + "a" * 64, sealed_image_id="sha256:" + "a" * 64,
        toolchain="tc", seal_sha256="b" * 64, artifact_manifest_sha256="c" * 64,
        source_commit="d" * 40, source_dirty=False, source_manifest_sha256="e" * 64,
        gpu="GB10", compute_cap="12.1", native_test=None, scratch="/remote/scratch",
        artifacts={}, variants={}, packages={}, stats={}, snapshot="/snap", hub="/hub", serving_args=[], seccomp="/seccomp",
    )
    state = dict(
        task="t1434", family="ling33", root=str(root), gpus=[], locks=["kakapo", "kakapo-gpu"],
        snapshot="/snap", snapshot_container="/snap", hub="/hub", timeout=30,
        golden=["python3", "test.py"], extra_mounts=[], mode="command",
        native_test=None, native_test_sha256=None, fixtures=None, fixtures_writable=False,
        sparks=None, rdma=False, sm121={"host": "kakapo", "memory": "16g", "mounts": []}, slots={"A": slot},
    )
    arms = {"A": {"instance": "inst", "slot": "slot", "env": {}, "args": []}}

    class _FakeProc:
        pid = 999998

        def __init__(self, stdout):
            self._polled = None
            stdout.write("sm121 run starting...\n")
            stdout.flush()

        def wait(self, timeout=None):
            self._polled = proc_rc
            return proc_rc

        def poll(self):
            return self._polled

    ssh_calls = []

    def _fake_ssh(host, command, timeout=120, check=True):
        ssh_calls.append((host, command))
        if "REMOTE_OOMD" in command or "journalctl" in command:
            if isinstance(ssh_probe_result, Exception):
                raise ssh_probe_result
            return ssh_probe_result
        return subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gr, "ssh", _fake_ssh)
    monkeypatch.setattr(gr, "teardown_worker", lambda *a, **kw: None)
    monkeypatch.setattr(gr, "copy_back", lambda *a, **kw: None)
    monkeypatch.setattr(gr.os, "killpg", lambda _pid, _sig: None)
    monkeypatch.setattr(gr.subprocess, "Popen", lambda _cmd, stdout, **_kw: _FakeProc(stdout))

    rec = gr.run_arm_sm121(state, "A", 1, arms)
    summary = gr.write_summary(state, [rec], [])
    return rec, root / "A" / "r1", summary, ssh_calls


def test_run_arm_sm121_exit_137_remote_oomd_match_persists_kills(tmp_path, monkeypatch):
    payload = json.dumps({"container_id": OUR_CID, "journal_ok": True, "stdout": SAMPLE_OOMD_OUTPUT})
    probe_res = subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout=payload + "\n", stderr="")
    rec, run_dir, summary, _calls = _run_sm121_fixture(tmp_path, monkeypatch, proc_rc=137, ssh_probe_result=probe_res)
    assert rec["exit"] == 137
    assert rec["container_id"] == OUR_CID
    assert rec["oomd_kills"] == [OUR_KILL_LINE]
    assert "exit 137; systemd-oomd" in rec["problem"]
    assert OUR_KILL_LINE in (run_dir / "log").read_text()
    assert OUR_KILL_LINE in summary
    assert "--cidfile" in rec["argv"]


def test_run_arm_sm121_exit_137_remote_journal_unavailable_reports_honestly(tmp_path, monkeypatch):
    probe_fail = subprocess.TimeoutExpired(cmd=["ssh"], timeout=10.0)
    rec, run_dir, _summary, _calls = _run_sm121_fixture(tmp_path, monkeypatch, proc_rc=137, ssh_probe_result=probe_fail)
    assert rec["exit"] == 137
    assert rec["oomd_check"] == "unavailable"
    assert "oomd_kills" not in rec
    log_text = (run_dir / "log").read_text()
    assert "systemd-oomd journal could not be checked" in log_text
    assert "no matching systemd-oomd entry" not in log_text


def test_run_arm_sm121_exit_137_remote_checked_empty_reports_no_match(tmp_path, monkeypatch):
    payload = json.dumps({"container_id": OUR_CID, "journal_ok": True, "stdout": ""})
    probe_res = subprocess.CompletedProcess(args=["ssh"], returncode=0, stdout=payload + "\n", stderr="")
    rec, run_dir, _summary, _calls = _run_sm121_fixture(tmp_path, monkeypatch, proc_rc=137, ssh_probe_result=probe_res)
    assert rec["exit"] == 137
    assert rec["container_id"] == OUR_CID
    assert "oomd_check" not in rec
    assert "oomd_kills" not in rec
    assert "no matching systemd-oomd entry for this container" in (run_dir / "log").read_text()


def test_remote_oomd_probe_script_executes_cleanly_in_python(tmp_path):
    cid_file = tmp_path / "r1.cid"
    cid_file.write_text(OUR_CID + "\n")
    res = subprocess.run(
        ["python3", "-c", gr.REMOTE_OOMD_PROBE, str(cid_file), "1000", "1010"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    data = json.loads(res.stdout.strip())
    assert data["container_id"] == OUR_CID
    assert not cid_file.exists()
    assert isinstance(data["journal_ok"], bool)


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
