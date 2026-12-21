"""Tests for the reference-counted, crash-safe RTX 425 W power lock (Item #1066)."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import sqlite3
import stat
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts/hw/rtx_power_lock.py"
BENCH_AB = REPO / "scripts/bench/bench-ab.py"
GOLDEN_RUN = REPO / "scripts/bench/golden-run.py"


def _load_mod(name: str = "rtx_power_lock", path: Path = SCRIPT):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


FAKE_POWERD_BODY = textwrap.dedent(
    """\
    #!/usr/bin/env python3
    import fcntl
    import json
    import os
    import re
    import sys
    import time
    from pathlib import Path

    ROOT = Path(os.environ["FAKE_POWERD_DIR"])
    LOCK_PATH = ROOT / "fake.lock"
    STATE_PATH = ROOT / "state.json"
    CTRL_PATH = ROOT / "control.json"
    LOG_PATH = ROOT / "calls.jsonl"

    def load_json(path, default):
        if not path.is_file():
            return default
        return json.loads(path.read_text(encoding="utf-8"))

    def save_json(path, data):
        tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
        os.replace(tmp, path)

    def append_log(entry):
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, sort_keys=True) + "\\n")

    def main():
        argv = sys.argv[1:]
        ctrl = load_json(CTRL_PATH, {})

        # Optional pre-lock barrier / sleep for testing in-flight set concurrency & timeouts.
        if argv[:1] == ["set"]:
            barrier_entered = ctrl.get("barrier_entered")
            barrier_release = ctrl.get("barrier_release")
            if barrier_entered and barrier_release:
                Path(barrier_entered).write_text(str(os.getpid()) + "\\n", encoding="utf-8")
                while not Path(barrier_release).exists():
                    time.sleep(0.01)
                # Reload control after barrier release in case test updated fault flags.
                ctrl = load_json(CTRL_PATH, {})
            if ctrl.get("sleep_on_set"):
                time.sleep(float(ctrl["sleep_on_set"]))

        with LOCK_PATH.open("a+") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            state = load_json(STATE_PATH, {
                "running": True,
                "config_error": None,
                "budget_w": 850.0,
                "gpus": {
                    "0": {"max_w": 600.0, "limit_w": 425.0, "reading_limit_w": 425.0},
                    "1": {"max_w": 600.0, "limit_w": 425.0, "reading_limit_w": 425.0},
                },
                "pending_max_w": None,
                "delay_polls_left": 0,
            })

            if argv[:2] == ["status", "--json"]:
                if state.get("delay_polls_left", 0) > 0:
                    state["delay_polls_left"] -= 1
                    if state["delay_polls_left"] == 0 and state.get("pending_max_w"):
                        for k, w in state["pending_max_w"].items():
                            state["gpus"][k]["max_w"] = float(w)
                            state["gpus"][k]["limit_w"] = min(float(w), 425.0)
                            state["gpus"][k]["reading_limit_w"] = min(float(w), 425.0)
                        state["pending_max_w"] = None
                    save_json(STATE_PATH, state)

                if ctrl.get("status_exit_code"):
                    sys.stderr.write("status error\\n")
                    return int(ctrl["status_exit_code"])

                out_gpus = []
                for k in sorted(state["gpus"], key=int):
                    g = state["gpus"][k]
                    out_gpus.append({
                        "index": int(k),
                        "max_w": g["max_w"],
                        "limit_w": g["limit_w"],
                        "reading": {"limit_w": g["reading_limit_w"]},
                        "plan": {"bound": "budget", "reason": "ok"},
                    })
                payload = {
                    "running": ctrl.get("status_running", state["running"]),
                    "config_error": ctrl.get("status_config_error", state["config_error"]),
                    "budget_w": state["budget_w"],
                    "gpus": out_gpus,
                }
                sys.stdout.write(json.dumps(payload) + "\\n")
                return 0

            if argv[:1] == ["set"]:
                cfg_path = "/etc/gpu-powerd/config.toml"
                parsed = {}
                for item in argv[1:]:
                    m = re.fullmatch(r"gpu\\.(\\d+)\\.max_w=(\\d+)", item)
                    if not m:
                        sys.stderr.write(f"unexpected arg: {item}\\n")
                        return 2
                    parsed[m.group(1)] = float(m.group(2))

                is_restore = all(w >= 600.0 for w in parsed.values())
                append_log({
                    "ts": time.time(),
                    "cmd": "set",
                    "argv": argv,
                    "parsed": parsed,
                    "is_restore": is_restore,
                })

                if is_restore and ctrl.get("omit_wrote_on_restore"):
                    sys.stdout.write("reloaded gpu-powerd (pid 1)\\n")
                    return 0
                if (not is_restore) and ctrl.get("omit_wrote_on_lock"):
                    if ctrl.get("apply_even_without_wrote"):
                        for k, w in parsed.items():
                            state["gpus"][k]["max_w"] = w
                        save_json(STATE_PATH, state)
                    sys.stdout.write("reloaded gpu-powerd (pid 1)\\n")
                    return 0
                if ctrl.get("exit_code_on_set"):
                    if ctrl.get("write_before_nonzero"):
                        sys.stdout.write(f"wrote {cfg_path}\\n")
                        for k, w in parsed.items():
                            state["gpus"][k]["max_w"] = w
                        save_json(STATE_PATH, state)
                    sys.stderr.write("agent-sudo: denied\\n")
                    return int(ctrl["exit_code_on_set"])

                delay = int(ctrl.get("delay_polls_on_set", 0))
                if delay > 0 and not is_restore:
                    state["pending_max_w"] = parsed
                    state["delay_polls_left"] = delay
                else:
                    for k, w in parsed.items():
                        state["gpus"][k]["max_w"] = w
                        if not is_restore:
                            override = ctrl.get("limit_w_after_lock")
                            lim = float(override) if override is not None else min(w, 425.0)
                            state["gpus"][k]["limit_w"] = lim
                            state["gpus"][k]["reading_limit_w"] = lim
                        else:
                            state["gpus"][k]["limit_w"] = 425.0
                            state["gpus"][k]["reading_limit_w"] = 425.0
                save_json(STATE_PATH, state)
                sys.stdout.write(f"wrote {cfg_path}\\nreloaded gpu-powerd (pid 1)\\n")
                return 0

            sys.stderr.write(f"unsupported fake gpu-powerd args: {argv}\\n")
            return 2

    if __name__ == "__main__":
        sys.exit(main())
    """
)


class FakePowerd:
    """Isolated fake gpu-powerd fixture backed by tmp_path (never touches host config)."""

    def __init__(self, root: Path):
        self.root = root / "fake-powerd"
        self.root.mkdir(parents=True, exist_ok=True)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir(parents=True, exist_ok=True)
        self.impl_path = self.root / "gpu-powerd.py"
        self.impl_path.write_text(FAKE_POWERD_BODY, encoding="utf-8")
        self.impl_path.chmod(0o755)
        self.wrapper = self.bin_dir / "gpu-powerd"
        self.wrapper.write_text(
            f"#!/bin/sh\nFAKE_POWERD_DIR='{self.root}' exec '{sys.executable}' '{self.impl_path}' \"$@\"\n",
            encoding="utf-8",
        )
        self.wrapper.chmod(0o755)
        self.fake_sudo = self.bin_dir / "agent-sudo"
        self.fake_sudo.write_text(
            f"#!{sys.executable}\n"
            "import subprocess, sys\n"
            "assert sys.argv[1] == '--agent-context', sys.argv\n"
            "sys.exit(subprocess.call(sys.argv[3:]))\n",
            encoding="utf-8",
        )
        self.fake_sudo.chmod(0o755)
        self.state_path = self.root / "state.json"
        self.ctrl_path = self.root / "control.json"
        self.log_path = self.root / "calls.jsonl"

    def path_env(self, base: dict[str, str] | None = None) -> dict[str, str]:
        env = dict(minimal_env() if base is None else base)
        env["PATH"] = f"{self.bin_dir}{os.pathsep}{env.get('PATH', '')}"
        return env

    def set_control(self, **kwargs) -> None:
        self.ctrl_path.write_text(json.dumps(kwargs, indent=2) + "\n", encoding="utf-8")

    def mutate_state(self, fn) -> None:
        data = (
            json.loads(self.state_path.read_text(encoding="utf-8"))
            if self.state_path.is_file()
            else {
                "running": True,
                "config_error": None,
                "budget_w": 850.0,
                "gpus": {
                    "0": {"max_w": 600.0, "limit_w": 425.0, "reading_limit_w": 425.0},
                    "1": {"max_w": 600.0, "limit_w": 425.0, "reading_limit_w": 425.0},
                },
            }
        )
        fn(data)
        self.state_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def calls(self) -> list[dict]:
        if not self.log_path.is_file():
            return []
        return [
            json.loads(line)
            for line in self.log_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def current_max_w(self) -> dict[str, float]:
        if not self.state_path.is_file():
            return {"0": 600.0, "1": 600.0}
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        return {k: float(v["max_w"]) for k, v in data["gpus"].items()}


def _make_config(mod, tmp_path: Path, powerd: FakePowerd, *, peerswarm_db: Path | None = None, **overrides):
    return mod.PowerLockConfig(
        state_dir=overrides.pop("state_dir", tmp_path / "lock-state"),
        gpu_powerd_bin=str(powerd.wrapper),
        no_sudo=overrides.pop("no_sudo", True),
        sudo_bin=overrides.pop("sudo_bin", None),
        peerswarm_db=peerswarm_db,
        reload_timeout_s=overrides.pop("reload_timeout_s", 2.0),
        poll_interval_s=overrides.pop("poll_interval_s", 0.02),
        set_timeout_s=overrides.pop("set_timeout_s", 10.0),
        status_timeout_s=overrides.pop("status_timeout_s", 5.0),
    )


def _create_peerswarm_db(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    try:
        conn.execute(
            """
            CREATE TABLE resource_tickets (
                seq INTEGER PRIMARY KEY AUTOINCREMENT,
                resources_json TEXT NOT NULL,
                exclusive INTEGER NOT NULL DEFAULT 0,
                is_gate INTEGER NOT NULL DEFAULT 0,
                state TEXT NOT NULL,
                pid INTEGER NOT NULL,
                pid_start_ticks INTEGER NOT NULL,
                owner TEXT NOT NULL DEFAULT '',
                command TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()
    return path


def _insert_ticket(db_path: Path, seq: int, state: str, pid: int, start_ticks: int) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            """
            INSERT INTO resource_tickets (seq, resources_json, state, pid, pid_start_ticks, owner, command, created_at)
            VALUES (?1, '["gpu0"]', ?2, ?3, ?4, 'test', 'bench', '2026-12-21T00:00:00Z')
            """,
            (seq, state, pid, start_ticks),
        )
        conn.commit()
    finally:
        conn.close()


def _update_ticket_state(db_path: Path, seq: int, state: str) -> None:
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("UPDATE resource_tickets SET state = ?1 WHERE seq = ?2", (state, seq))
        conn.commit()
    finally:
        conn.close()


def test_first_holder_writes_max_w_425_only_and_last_restores_600(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    acq = mod.acquire(cfg, holder_id="h1", reason="duel-gpu0")
    assert acq["action"] == "locked" and acq["wrote"] is True and acq["refcount"] == 1
    assert acq["watts"] == 425 and acq["gpus"] == [0, 1]
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
    calls = powerd.calls()
    assert len(calls) == 1
    assert calls[0]["argv"] == ["set", "gpu.0.max_w=425", "gpu.1.max_w=425"]
    assert "wrote /etc/gpu-powerd/config.toml" in acq["powerd_output"]

    # Holder records pid_ns and hostname (NIT b).
    st = mod.status(cfg)
    assert st["healthy"] is True and st["untracked_lock"] is False and st["drifted"] is False
    assert st["holders"][0]["pid_ns"] == mod.read_pid_ns()
    assert st["holders"][0]["hostname"] == mod.read_hostname()

    rel = mod.release("h1", cfg, reason="duel-gpu0-done")
    assert rel["action"] == "restored" and rel["restored"] is True and rel["wrote"] is True and rel["refcount"] == 0
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    assert [c["argv"] for c in powerd.calls()] == [
        ["set", "gpu.0.max_w=425", "gpu.1.max_w=425"],
        ["set", "gpu.0.max_w=600", "gpu.1.max_w=600"],
    ]


def test_agent_sudo_command_line_hardcoded_config_and_sanitized_context(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    recorded = tmp_path / "sudo-argv.jsonl"
    fake_sudo = tmp_path / "agent-sudo"
    fake_sudo.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import json, subprocess, sys
            with open({str(recorded)!r}, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(sys.argv[1:]) + "\\n")
            assert sys.argv[1] == "--agent-context", sys.argv
            ctx = sys.argv[2]
            assert "base_w" not in ctx and "fallback_w" not in ctx, ctx
            assert "\\n" not in ctx and len(ctx) <= 180, ctx
            sys.exit(subprocess.call(sys.argv[3:]))
            """
        ),
        encoding="utf-8",
    )
    fake_sudo.chmod(0o755)

    cfg = _make_config(mod, tmp_path, powerd, no_sudo=False, sudo_bin=str(fake_sudo))
    with mod.hold(cfg, holder_id="sudo-check", reason="duel\nwith base_w and fallback_w"):
        pass

    invocations = [json.loads(line) for line in recorded.read_text(encoding="utf-8").splitlines()]
    assert len(invocations) == 2
    assert invocations[0][2:] == [str(powerd.wrapper), "set", "gpu.0.max_w=425", "gpu.1.max_w=425"]
    assert invocations[1][2:] == [str(powerd.wrapper), "set", "gpu.0.max_w=600", "gpu.1.max_w=600"]


def test_unknown_write_outcome_keeps_pending_restore_and_reap_recovers(tmp_path, monkeypatch):
    """I2 + B1(c): missing 'wrote', timeout, non-zero exit, and KeyboardInterrupt keep pending_restore."""
    mod = _load_mod()

    # (a) Missing 'wrote /etc/gpu-powerd/config.toml' even with exit 0 (and late write landing at 425 W).
    p1 = FakePowerd(tmp_path / "omit-wrote")
    c1 = _make_config(mod, tmp_path / "omit-wrote", p1)
    p1.set_control(omit_wrote_on_lock=True, apply_even_without_wrote=True)
    with pytest.raises(mod.PowerLockWriteError, match="did not confirm write"):
        mod.acquire(c1, holder_id="silent-fail")

    st1 = mod.status(c1, reap_dead=False)
    assert st1["locked"] is False and st1["refcount"] == 0
    assert st1["pending_restore"] is not None
    assert st1["healthy"] is False
    assert p1.current_max_w() == {"0": 425.0, "1": 425.0}

    p1.set_control()
    rec1 = mod.reap(c1)
    assert rec1["action"] == "restored" and rec1["restored"] is True and rec1["pending_restore"] is None
    assert p1.current_max_w() == {"0": 600.0, "1": 600.0}

    # (b) Timeout during in-flight gpu-powerd set keeps pending_restore; reap recovers.
    p2 = FakePowerd(tmp_path / "timeout")
    c2 = _make_config(mod, tmp_path / "timeout", p2, set_timeout_s=0.15)
    p2.set_control(sleep_on_set=1.0)
    with pytest.raises(mod.PowerLockWriteError, match="timed out"):
        mod.acquire(c2, holder_id="timed-out")
    assert mod.status(c2, reap_dead=False)["pending_restore"] is not None
    p2.set_control()
    p2.mutate_state(lambda s: [g.update({"max_w": 425.0}) for g in s["gpus"].values()])
    rec2 = mod.reap(c2)
    assert rec2["restored"] is True and p2.current_max_w() == {"0": 600.0, "1": 600.0}

    # (c) Non-zero exit without write keeps pending_restore; reap recovers idempotently.
    p3 = FakePowerd(tmp_path / "denied")
    c3 = _make_config(mod, tmp_path / "denied", p3)
    p3.set_control(exit_code_on_set=1)
    with pytest.raises(mod.PowerLockWriteError):
        mod.acquire(c3, holder_id="denied-fail")
    assert mod.status(c3, reap_dead=False)["pending_restore"] is not None
    p3.set_control()
    rec3 = mod.reap(c3)
    assert rec3["restored"] is True and mod.status(c3, reap_dead=False)["pending_restore"] is None
    assert p3.current_max_w() == {"0": 600.0, "1": 600.0}

    # (d) BaseException (KeyboardInterrupt) inside gpu-powerd set preserves pending_restore!
    p4 = FakePowerd(tmp_path / "interrupt")
    c4 = _make_config(mod, tmp_path / "interrupt", p4)
    real_run_set = mod._run_powerd_set

    def _boom_interrupt(*_a, **_kw):
        p4.mutate_state(lambda s: [g.update({"max_w": 425.0}) for g in s["gpus"].values()])
        raise KeyboardInterrupt("simulated SIGINT mid-set")

    monkeypatch.setattr(mod, "_run_powerd_set", _boom_interrupt)
    with pytest.raises(KeyboardInterrupt, match="mid-set"):
        mod.acquire(c4, holder_id="interrupted")
    monkeypatch.setattr(mod, "_run_powerd_set", real_run_set)
    assert mod.status(c4, reap_dead=False)["pending_restore"] is not None
    rec4 = mod.reap(c4)
    assert rec4["restored"] is True and p4.current_max_w() == {"0": 600.0, "1": 600.0}


def test_rollback_when_verification_fails_after_wrote(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd, reload_timeout_s=0.1)

    powerd.set_control(limit_w_after_lock=500.0)
    with pytest.raises(mod.PowerLockVerifyError, match="exceeds cap 425"):
        mod.acquire(cfg, holder_id="bad-limit")
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    assert [c["argv"] for c in powerd.calls()] == [
        ["set", "gpu.0.max_w=425", "gpu.1.max_w=425"],
        ["set", "gpu.0.max_w=600", "gpu.1.max_w=600"],
    ]
    assert mod.status(cfg, reap_dead=False)["pending_restore"] is None

    # Non-zero exit AFTER printing 'wrote' triggers rollback; if rollback also fails, pending_restore persists.
    p2 = FakePowerd(tmp_path / "nonzero-after-wrote")
    c2 = _make_config(mod, tmp_path / "nonzero-after-wrote", p2)
    p2.set_control(exit_code_on_set=1, write_before_nonzero=True)
    with pytest.raises(mod.PowerLockWriteError):
        mod.acquire(c2, holder_id="partial-write")
    assert mod.status(c2, reap_dead=False)["pending_restore"] is not None
    assert mod.status(c2, reap_dead=False)["last_restore_failure_at"] is not None
    p2.set_control()
    # Rollback failure just happened, so immediate non-forced reap backs off; --force restores immediately.
    assert mod.reap(c2)["action"] == "restore_backoff"
    assert mod.reap(c2, force=True)["restored"] is True
    assert p2.current_max_w() == {"0": 600.0, "1": 600.0}


def test_overlapping_holders_and_reload_polling(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd, reload_timeout_s=2.0, poll_interval_s=0.01)

    powerd.set_control(delay_polls_on_set=2)
    r1 = mod.acquire(cfg, holder_id="job-gpu0", reason="gpu0-duel")
    assert r1["action"] == "locked" and r1["wrote"] is True and r1["refcount"] == 1
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

    r2 = mod.acquire(cfg, holder_id="job-gpu1", reason="gpu1-duel")
    assert r2["action"] == "joined" and r2["wrote"] is False and r2["refcount"] == 2
    assert len(powerd.calls()) == 1

    rel1 = mod.release("job-gpu0", cfg)
    assert rel1["action"] == "kept" and rel1["restored"] is False and rel1["refcount"] == 1
    assert rel1["remaining_holders"] == ["job-gpu1"]
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

    rel2 = mod.release("job-gpu1", cfg)
    assert rel2["action"] == "restored" and rel2["restored"] is True and rel2["refcount"] == 0
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    assert len(powerd.calls()) == 2


def test_joiner_during_inflight_write_barrier_blocked(tmp_path):
    """NIT(c) #1: barrier-blocked fake gpu-powerd set serializes joiner behind writer."""
    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "barrier-state"
    entered = tmp_path / "set-entered"
    release_barrier = tmp_path / "set-release"
    powerd.set_control(barrier_entered=str(entered), barrier_release=str(release_barrier))

    env = {
        **powerd.path_env(),
        "CUTEAFD_RTX_POWER_LOCK_TEST_STATE_DIR": str(state_dir),
    }

    owner1 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    owner2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    w1 = w2 = None
    try:
        w1 = subprocess.Popen(
            [sys.executable, str(SCRIPT), "acquire", "--no-sudo", "--no-ticket", "--gpu-powerd-bin", str(powerd.wrapper), "--pid", str(owner1.pid), "--holder-id", "w1", "--json"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        deadline = time.monotonic() + 10.0
        while not entered.exists() and time.monotonic() < deadline:
            assert w1.poll() is None, f"w1 exited early: {w1.communicate()}"
            time.sleep(0.01)
        assert entered.exists(), "w1 never reached fake gpu-powerd set"

        # Start joiner while w1 is blocked inside set; w2 must block on flock and never run unlocked.
        w2 = subprocess.Popen(
            [sys.executable, str(SCRIPT), "acquire", "--no-sudo", "--no-ticket", "--gpu-powerd-bin", str(powerd.wrapper), "--pid", str(owner2.pid), "--holder-id", "w2", "--json"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        time.sleep(0.15)
        assert w1.poll() is None and w2.poll() is None

        # Unblock fake gpu-powerd set: w1 finishes lock, then w2 joins without a second write!
        release_barrier.write_text("go\n", encoding="utf-8")
        out1, err1 = w1.communicate(timeout=10)
        out2, err2 = w2.communicate(timeout=10)
        assert w1.returncode == 0, err1
        assert w2.returncode == 0, err2
        d1, d2 = json.loads(out1), json.loads(out2)
        assert d1["action"] == "locked" and d1["wrote"] is True and d1["refcount"] == 1
        assert d2["action"] == "joined" and d2["wrote"] is False and d2["refcount"] == 2
        assert len(powerd.calls()) == 1
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
    finally:
        release_barrier.write_text("go\n", encoding="utf-8")
        for p in (w1, w2, owner1, owner2):
            if p is not None and p.poll() is None:
                p.kill()
                p.wait()


@pytest.mark.parametrize("trigger", ["reap", "status", "acquire", "release"])
def test_crash_safety_sigkill_sole_holder_reaped_and_restored(tmp_path, trigger):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        acq = mod.acquire(cfg, holder_id="crashed-job", pid=victim.pid, reason="victim")
        assert acq["refcount"] == 1 and powerd.current_max_w() == {"0": 425.0, "1": 425.0}
        os.kill(victim.pid, signal.SIGKILL)
        victim.wait(timeout=5)
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait()

    if trigger == "reap":
        res = mod.reap(cfg)
        assert res["action"] == "restored" and res["restored"] is True and res["refcount"] == 0
        assert res["reaped"][0]["reap_cause"] == "pid_not_found"
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    elif trigger == "status":
        res = mod.status(cfg)
        assert res["restored"] is True and res["refcount"] == 0 and res["healthy"] is True
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    elif trigger == "acquire":
        res = mod.acquire(cfg, holder_id="fresh-job")
        assert res["reap_restored"] is True and res["action"] == "locked" and res["refcount"] == 1
        assert [c["argv"] for c in powerd.calls()] == [
            ["set", "gpu.0.max_w=425", "gpu.1.max_w=425"],
            ["set", "gpu.0.max_w=600", "gpu.1.max_w=600"],
            ["set", "gpu.0.max_w=425", "gpu.1.max_w=425"],
        ]
        mod.release("fresh-job", cfg)
    elif trigger == "release":
        res = mod.release("crashed-job", cfg)
        assert res["action"] == "restored" and res["restored"] is True and res["refcount"] == 0
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}


def test_crash_safety_sigkill_one_of_two_holders_keeps_425w(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    p1 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    p2 = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        mod.acquire(cfg, holder_id="h1", pid=p1.pid)
        mod.acquire(cfg, holder_id="h2", pid=p2.pid)
        os.kill(p1.pid, signal.SIGKILL)
        p1.wait(timeout=5)

        reap_res = mod.reap(cfg)
        assert reap_res["action"] == "reaped" and reap_res["restored"] is False and reap_res["refcount"] == 1
        assert [h["holder_id"] for h in reap_res["live_holders"]] == ["h2"]
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

        rel2 = mod.release("h2", cfg)
        assert rel2["action"] == "restored" and rel2["restored"] is True
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    finally:
        for p in (p1, p2):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_pid_reuse_boot_id_and_namespace_hostname_guards(tmp_path):
    """PID reuse & boot_id change reap cleanly; pid_ns & hostname mismatch fail closed (NIT b)."""
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)
    state_file = cfg.state_dir / "state.json"

    # PID reuse -> reaped cleanly.
    mod.acquire(cfg, holder_id="reused-pid")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state["holders"][0]["pid_start_ticks"] += 12345
    state_file.write_text(json.dumps(state), encoding="utf-8")
    r1 = mod.reap(cfg)
    assert r1["restored"] is True and r1["reaped"][0]["reap_cause"] == "pid_start_ticks_mismatch"

    # Reboot (boot_id change) -> reaped cleanly.
    if mod.read_boot_id() is not None:
        mod.acquire(cfg, holder_id="old-boot")
        state = json.loads(state_file.read_text(encoding="utf-8"))
        state["holders"][0]["boot_id"] = "00000000-0000-0000-0000-000000000000"
        state_file.write_text(json.dumps(state), encoding="utf-8")
        r2 = mod.reap(cfg)
        assert r2["restored"] is True and r2["reaped"][0]["reap_cause"] == "boot_id_changed"

    # PID namespace mismatch -> FAILS CLOSED (never drops foreign container holder!).
    mod.acquire(cfg, holder_id="container-holder")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state["holders"][0]["pid_ns"] = "pid:[9999999999]"
    state_file.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(mod.PowerLockStateError, match="PID namespace"):
        mod.reap(cfg)
    with pytest.raises(mod.PowerLockStateError, match="PID namespace"):
        mod.acquire(cfg, holder_id="joiner")
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

    # Hostname mismatch -> FAILS CLOSED.
    state["holders"][0]["pid_ns"] = mod.read_pid_ns()
    state["holders"][0]["hostname"] = "other-host.invalid"
    state_file.write_text(json.dumps(state), encoding="utf-8")
    with pytest.raises(mod.PowerLockStateError, match="belongs to host"):
        mod.reap(cfg)
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}


def test_peerswarm_ticket_binding_reaping_and_busy_missing_db_conservatism(tmp_path, monkeypatch):
    """B1(c) + I5 + NIT(c) #3: release removes caller FIRST and treats busy/missing/corrupt DB as alive."""
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    db_path = _create_peerswarm_db(tmp_path / "work" / "peerswarm.db")
    cfg = _make_config(mod, tmp_path, powerd, peerswarm_db=db_path)

    my_pid = os.getpid()
    my_ticks = mod.read_proc_stat(my_pid)[2]
    _insert_ticket(db_path, 10, "held", my_pid, my_ticks)
    _insert_ticket(db_path, 11, "released", my_pid, my_ticks)

    # Non-held ticket fails closed at acquire.
    with pytest.raises(mod.PowerLockError, match="not held"):
        mod.acquire(cfg, holder_id="bad-ticket", ticket_seq=11)

    # Missing DB fails closed at acquire.
    bad_cfg = _make_config(mod, tmp_path / "missing-db", powerd, peerswarm_db=tmp_path / "nope.db")
    with pytest.raises(mod.PowerLockStateError, match="missing"):
        mod.acquire(bad_cfg, holder_id="no-db", ticket_seq=10)

    # Acquire two holders: h_other (bound to ticket #10) and h_self (no ticket).
    mod.acquire(cfg, holder_id="h_other", ticket_seq=10)
    mod.acquire(cfg, holder_id="h_self", bind_env_ticket=False)

    # Lock the PeerSwarm SQLite DB exclusively so read queries hit 'database is locked'.
    locker = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        locker.execute("BEGIN EXCLUSIVE")
        # Caller releases h_self while DB is locked: h_self MUST be removed FIRST, h_other MUST stay ALIVE!
        rel = mod.release("h_self", cfg)
        assert rel["action"] == "kept" and rel["restored"] is False and rel["refcount"] == 1
        assert rel["remaining_holders"] == ["h_other"]
        assert rel["warnings"] and "peerswarm_db_error" in rel["warnings"][0]
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

        # Reap while DB is locked also conservatively treats h_other as alive.
        rp = mod.reap(cfg)
        assert rp["action"] == "noop" and rp["refcount"] == 1 and rp["restored"] is False
    finally:
        locker.execute("ROLLBACK")
        locker.close()

    # Missing DB on disk also treats existing ticket-bound holder as ALIVE (I5).
    backup_db = tmp_path / "work" / "peerswarm.db.bak"
    db_path.rename(backup_db)
    rp_missing = mod.reap(cfg)
    assert rp_missing["action"] == "noop" and rp_missing["refcount"] == 1
    assert any("peerswarm_db_missing" in w for w in rp_missing["warnings"])
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

    # Corrupt DB bytes also treats existing ticket-bound holder as ALIVE.
    db_path.write_bytes(b"not a valid sqlite database")
    rp_corrupt = mod.reap(cfg)
    assert rp_corrupt["action"] == "noop" and rp_corrupt["refcount"] == 1
    assert any("peerswarm_db_error" in w for w in rp_corrupt["warnings"])
    db_path.unlink()
    backup_db.rename(db_path)

    # Releasing ticket #10 in SQLite now reaps h_other even while PID is alive and restores 600 W!
    _update_ticket_state(db_path, 10, "released")
    rp_done = mod.reap(cfg)
    assert rp_done["restored"] is True and rp_done["refcount"] == 0
    assert rp_done["reaped"][0]["reap_cause"] == "peerswarm_ticket_state_released"
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # Sole holder releasing itself succeeds even when PeerSwarm DB is exclusively locked!
    _update_ticket_state(db_path, 10, "held")
    monkeypatch.setenv("PEERSWARM_LEASE_TICKET", "10")
    mod.acquire(cfg, holder_id="sole-ticket")
    locker2 = sqlite3.connect(str(db_path), isolation_level=None)
    try:
        locker2.execute("BEGIN EXCLUSIVE")
        rel_sole = mod.release("sole-ticket", cfg)
        assert rel_sole["action"] == "restored" and rel_sole["restored"] is True and rel_sole["refcount"] == 0
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    finally:
        locker2.execute("ROLLBACK")
        locker2.close()


def test_corrupt_state_entries_and_untracked_vs_tracked_425w(tmp_path):
    """I5 + N1: malformed entries fail closed; untracked 425 W is NEVER undone by reap/release; tracked state IS restored."""
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)
    state_file = cfg.state_dir / "state.json"

    # Malformed holder entries NEVER silently dropped.
    mod.acquire(cfg, holder_id="valid-first")
    valid_state = json.loads(state_file.read_text(encoding="utf-8"))
    for bad_patch in (
        lambda h: h.update({"pid": "not-an-int"}),
        lambda h: h.update({"pid_start_ticks": 0}),
        lambda h: h.pop("pid_ns"),
        lambda h: h.pop("hostname"),
        lambda h: h.update({"peerswarm_ticket_seq": "bad"}),
    ):
        corrupted = json.loads(json.dumps(valid_state))
        bad_patch(corrupted["holders"][0])
        state_file.write_text(json.dumps(corrupted), encoding="utf-8")
        with pytest.raises(mod.PowerLockStateError):
            mod.reap(cfg)
        with pytest.raises(mod.PowerLockStateError):
            mod.status(cfg)

    # Tampered active watts/gpus or invalid last_restore_failure_at rejected (I3 / N4).
    tampered = json.loads(json.dumps(valid_state))
    tampered["active"]["watts"] = 350
    state_file.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(mod.PowerLockStateError):
        mod.status(cfg)

    bad_ts = json.loads(json.dumps(valid_state))
    bad_ts["last_restore_failure_at"] = "not-a-float"
    state_file.write_text(json.dumps(bad_ts), encoding="utf-8")
    with pytest.raises(mod.PowerLockStateError):
        mod.status(cfg)

    # N1 (i): ZERO state evidence (absent state.json AND empty state.json) while live max_w == 425:
    # status flags untracked_lock=True/healthy=False, ensure_floating refuses, and reap/release MUST NOT call gpu-powerd set!
    calls_before = len(powerd.calls())
    state_file.unlink()
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

    for label in ("absent_state", "empty_state"):
        if label == "empty_state":
            state_file.write_text(
                json.dumps({"schema_version": 1, "active": None, "pending_restore": None, "last_restore_failure_at": None, "holders": []}),
                encoding="utf-8",
            )
        st = mod.status(cfg)
        assert st["locked"] is False and st["refcount"] == 0
        assert st["untracked_lock"] is True and st["healthy"] is False

        with pytest.raises(mod.PowerLockDriftError, match="untracked external lock"):
            mod.ensure_floating(cfg)

        rp = mod.reap(cfg)
        assert rp["action"] == "untracked_lock_observed"
        assert rp["untracked_lock"] is True and rp["restored"] is False and rp["wrote"] is False
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

        rel_ip = mod.release("valid-first", cfg, if_present=True)
        assert rel_ip["action"] == "untracked_lock_observed"
        assert rel_ip["untracked_lock"] is True and rel_ip["restored"] is False and rel_ip["wrote"] is False
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

        with pytest.raises(mod.PowerLockNotFoundError, match="untracked non-floating"):
            mod.release("valid-first", cfg, if_present=False)
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
        assert len(powerd.calls()) == calls_before, f"{label}: unexpected gpu-powerd set call on untracked 425 W lock"

    # N1 (ii): Tracked state evidence DOES restore 600 W!
    # (a) pending_restore set in state.json -> reap restores 600 W.
    state_file.write_text(
        json.dumps({"schema_version": 1, "active": None, "pending_restore": {"reason": "interrupted-lock", "recorded_at_utc": "2026-12-21T00:00:00Z"}, "holders": []}),
        encoding="utf-8",
    )
    rp_pending = mod.reap(cfg)
    assert rp_pending["action"] == "restored" and rp_pending["restored"] is True and rp_pending["untracked_lock"] is False
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    assert mod.status(cfg)["healthy"] is True

    # (b) orphaned active lock in state.json (holders=[], pending_restore=None) -> reap restores 600 W.
    powerd.mutate_state(lambda s: [g.update({"max_w": 425.0}) for g in s["gpus"].values()])
    state_file.write_text(
        json.dumps({"schema_version": 1, "active": {"watts": 425, "gpus": [0, 1]}, "pending_restore": None, "holders": []}),
        encoding="utf-8",
    )
    rp_active = mod.reap(cfg)
    assert rp_active["action"] == "restored" and rp_active["restored"] is True and rp_active["untracked_lock"] is False
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # (c) release(..., if_present=True) on absent holder when pending_restore IS recorded -> restores 600 W.
    powerd.mutate_state(lambda s: [g.update({"max_w": 425.0}) for g in s["gpus"].values()])
    state_file.write_text(
        json.dumps({"schema_version": 1, "active": None, "pending_restore": {"reason": "prior-crash"}, "holders": []}),
        encoding="utf-8",
    )
    rel_tracked = mod.release("other-holder", cfg, if_present=True)
    assert rel_tracked["action"] == "restored" and rel_tracked["restored"] is True and rel_tracked["untracked_lock"] is False
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}


def test_ensure_floating_binary_lookup_and_config_fail_closed(tmp_path, monkeypatch):
    """System-only gpu-powerd lookup ignores $PATH decoys (e.g. linuxbrew); config present + missing bin fails closed."""
    mod = _load_mod()
    assert mod.SYSTEM_POWERD_PATHS == (
        Path("/usr/local/sbin/gpu-powerd"),
        Path("/usr/sbin/gpu-powerd"),
        Path("/usr/local/bin/gpu-powerd"),
        Path("/usr/bin/gpu-powerd"),
    )
    assert all("linuxbrew" not in str(p) for p in mod.SYSTEM_POWERD_PATHS)

    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "n2-state"
    fake_cfg_path = tmp_path / "etc-gpu-powerd-config.toml"
    fake_cfg_path.write_text("[gpu.0]\nmax_w = 600\n", encoding="utf-8")
    missing_cfg_path = tmp_path / "no-gpu-powerd-config.toml"

    # Place a decoy executable gpu-powerd FIRST on PATH (simulating /home/linuxbrew/.linuxbrew/bin/gpu-powerd).
    decoy_marker = tmp_path / "decoy-invoked"
    decoy_dir = tmp_path / "home" / "linuxbrew" / ".linuxbrew" / "bin"
    decoy_dir.mkdir(parents=True, exist_ok=True)
    decoy_bin = decoy_dir / "gpu-powerd"
    decoy_bin.write_text(
        f"#!/bin/sh\ntouch '{decoy_marker}'\necho 'decoy must never run' >&2\nexit 98\n",
        encoding="utf-8",
    )
    decoy_bin.chmod(0o755)
    monkeypatch.setenv("PATH", f"{decoy_dir}{os.pathsep}/usr/bin:/bin")

    fake_sys_bin = tmp_path / "usr" / "local" / "sbin" / "gpu-powerd"
    fake_sys_bin.parent.mkdir(parents=True, exist_ok=True)
    fake_sys_bin.write_text(powerd.wrapper.read_text(encoding="utf-8"), encoding="utf-8")
    fake_sys_bin.chmod(0o755)

    default_cfg = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin="gpu-powerd", no_sudo=True)

    # 1. Bare "gpu-powerd" resolves ONLY to system search_paths, NEVER the decoy first on PATH.
    assert mod._resolve_powerd_bin("gpu-powerd", search_paths=(fake_sys_bin,)) == str(fake_sys_bin)
    assert mod._resolve_powerd_bin("gpu-powerd", search_paths=()) is None
    assert mod._resolve_powerd_bin("other-bare-bin", search_paths=(fake_sys_bin,)) is None

    # 2. Privileged _build_set_command with bare "gpu-powerd" and no_sudo=False refuses PATH decoy when no system binary exists,
    #    and picks the system binary (never the PATH decoy) when SYSTEM_POWERD_PATHS has one.
    priv_cfg = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin="gpu-powerd", no_sudo=False, sudo_bin=str(powerd.fake_sudo))
    monkeypatch.setattr(mod, "SYSTEM_POWERD_PATHS", ())
    with pytest.raises(mod.PowerLockUnavailableError, match=r"/usr/local/sbin/gpu-powerd"):
        mod._build_set_command(priv_cfg, watts=425, agent_context="duel")

    monkeypatch.setattr(mod, "SYSTEM_POWERD_PATHS", (fake_sys_bin,))
    cmd = mod._build_set_command(priv_cfg, watts=425, agent_context="duel")
    assert cmd[0] == str(powerd.fake_sudo)
    assert cmd[1] == "--agent-context"
    assert cmd[3:] == [str(fake_sys_bin), "set", "gpu.0.max_w=425", "gpu.1.max_w=425"]

    # 3. Config present + system binary missing -> FAILS CLOSED even with allow_unavailable=True and decoy on PATH!
    with pytest.raises(mod.PowerLockUnavailableError, match="was not found"):
        mod.ensure_floating(default_cfg, allow_unavailable=True, config_path=fake_cfg_path, search_paths=())

    # 4. Config absent + system binary missing -> skips cleanly when allow_unavailable=True, fails when False (ignores PATH decoy).
    skipped = mod.ensure_floating(default_cfg, allow_unavailable=True, config_path=missing_cfg_path, search_paths=())
    assert skipped == {"available": False, "floating": True, "live_status": None}
    with pytest.raises(mod.PowerLockUnavailableError, match="was not found"):
        mod.ensure_floating(default_cfg, allow_unavailable=False, config_path=missing_cfg_path, search_paths=())

    # 5. System search_paths resolution works both with decoy first on PATH and under minimal PATH=/usr/bin:/bin.
    ok = mod.ensure_floating(default_cfg, allow_unavailable=True, config_path=fake_cfg_path, search_paths=(fake_sys_bin,))
    assert ok["available"] is True and ok["floating"] is True
    assert ok["live_status"]["gpus"][0]["max_w"] == 600.0
    assert not decoy_marker.exists()

    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    assert mod._resolve_powerd_bin("gpu-powerd", search_paths=(fake_sys_bin,)) == str(fake_sys_bin)

    # And catches locked 425 W via system binary!
    powerd.mutate_state(lambda s: [g.update({"max_w": 425.0}) for g in s["gpus"].values()])
    with pytest.raises(mod.PowerLockDriftError, match="refusing floating-mode run"):
        mod.ensure_floating(default_cfg, allow_unavailable=True, config_path=fake_cfg_path, search_paths=(fake_sys_bin,))

    # 6. Explicit path resolves directly; explicit nonexistent path does NOT fall back to system search paths or PATH.
    assert mod._resolve_powerd_bin(str(powerd.wrapper), search_paths=()) == str(powerd.wrapper)
    explicit_missing = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=str(tmp_path / "nope/gpu-powerd"), no_sudo=True)
    assert mod._resolve_powerd_bin(explicit_missing.gpu_powerd_bin, search_paths=(fake_sys_bin,)) is None
    with pytest.raises(mod.PowerLockUnavailableError):
        mod.ensure_floating(explicit_missing, allow_unavailable=True, config_path=fake_cfg_path, search_paths=(fake_sys_bin,))

    # 7. Live host read-only sanity check: when /usr/local/sbin/gpu-powerd exists, default resolution ALWAYS picks it even with decoy on PATH.
    monkeypatch.undo()
    monkeypatch.setenv("PATH", f"{decoy_dir}{os.pathsep}{os.environ.get('PATH', '')}")
    if Path("/usr/local/sbin/gpu-powerd").is_file() and os.access("/usr/local/sbin/gpu-powerd", os.X_OK):
        assert mod._resolve_powerd_bin("gpu-powerd") == "/usr/local/sbin/gpu-powerd"
    assert not decoy_marker.exists()


def _fake_stat(mode: int, uid: int = 0) -> os.stat_result:
    return os.stat_result((mode, 0, 0, 1, uid, 0, 0, 0, 0, 0))


_FAKE_AGENT_SUDO = "/usr/local/bin/agent-sudo"
_FAKE_SUDO = "/usr/bin/sudo"
_FAKE_SYS_POWERD = "/usr/local/sbin/gpu-powerd"


def _root_chain_stat_table() -> dict[str, os.stat_result]:
    return {
        "/": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/usr": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/usr/bin": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/usr/local": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/usr/local/bin": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/usr/local/sbin": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        _FAKE_AGENT_SUDO: _fake_stat(stat.S_IFREG | 0o4755, uid=0),
        _FAKE_SUDO: _fake_stat(stat.S_IFREG | 0o4755, uid=0),
        _FAKE_SYS_POWERD: _fake_stat(stat.S_IFREG | 0o755, uid=0),
    }


def _install_mock_fs(
    monkeypatch,
    mod,
    table: dict[str, os.stat_result],
    *,
    realpath_map: dict[str, str] | None = None,
    executables: set[str] | None = None,
    which_map: dict[str, str] | None = None,
) -> None:
    real_stat = os.stat
    real_realpath = os.path.realpath
    execs = executables if executables is not None else {k for k, v in table.items() if stat.S_ISREG(v.st_mode)}
    rmap = realpath_map or {}
    wmap = which_map if which_map is not None else {"agent-sudo": _FAKE_AGENT_SUDO, "sudo": _FAKE_SUDO}

    def _mock_stat(p, *args, **kwargs):
        key = os.fspath(p)
        if key in table:
            return table[key]
        return real_stat(p, *args, **kwargs)

    def _mock_realpath(p, *args, **kwargs):
        key = os.fspath(p)
        if key in rmap:
            return rmap[key]
        if key in table:
            return key
        return real_realpath(p, *args, **kwargs)

    monkeypatch.setattr(mod.os, "stat", _mock_stat)
    monkeypatch.setattr(mod.os.path, "realpath", _mock_realpath)
    monkeypatch.setattr(mod, "_is_executable", lambda p: str(p) in execs)
    monkeypatch.setattr(mod.shutil, "which", lambda name: wmap.get(name))


def test_privileged_root_ownership_guard_allows_trusted_and_mock_sudo(tmp_path, monkeypatch):
    """#1066 Review #3903 NIT 1: trusted root-owned 0755 chain passes under real sudo; test mock sudo still works."""
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "priv-ok-state"

    # 1. Mocked root-owned 0755 chain passes under both setuid (04755) and non-setuid (0755) root agent-sudo & sudo.
    for sudo_mode in (stat.S_IFREG | 0o4755, stat.S_IFREG | 0o0755):
        tbl = _root_chain_stat_table()
        tbl[_FAKE_AGENT_SUDO] = _fake_stat(sudo_mode, uid=0)
        _install_mock_fs(monkeypatch, mod, tbl)
        monkeypatch.setattr(mod, "SYSTEM_POWERD_PATHS", (Path(_FAKE_SYS_POWERD),))
        monkeypatch.setattr(mod.os, "geteuid", lambda: 1000)

        for gp_bin, s_bin in (
            ("gpu-powerd", None),
            (_FAKE_SYS_POWERD, None),
            (_FAKE_SYS_POWERD, _FAKE_AGENT_SUDO),
            (_FAKE_SYS_POWERD, "agent-sudo"),
            (_FAKE_SYS_POWERD, _FAKE_SUDO),
        ):
            cfg = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=gp_bin, sudo_bin=s_bin, no_sudo=False)
            cmd = mod._build_set_command(cfg, watts=425, agent_context="duel")
            if s_bin == _FAKE_SUDO:
                assert cmd == [_FAKE_SUDO, _FAKE_SYS_POWERD, "set", "gpu.0.max_w=425", "gpu.1.max_w=425"]
            else:
                assert cmd == [_FAKE_AGENT_SUDO, "--agent-context", "duel", _FAKE_SYS_POWERD, "set", "gpu.0.max_w=425", "gpu.1.max_w=425"]

    # 2. Mock/test sudo path and --no-sudo continue to work cleanly with non-root tmp_path wrappers.
    monkeypatch.undo()
    cfg_mock = _make_config(mod, tmp_path, powerd, no_sudo=False, sudo_bin=str(powerd.fake_sudo))
    assert mod._is_privileged_sudo(str(powerd.fake_sudo)) is False
    assert mod._build_set_command(cfg_mock, watts=425, agent_context="mock-test") == [
        str(powerd.fake_sudo), "--agent-context", "mock-test", str(powerd.wrapper), "set", "gpu.0.max_w=425", "gpu.1.max_w=425",
    ]
    cfg_nosudo = _make_config(mod, tmp_path, powerd, no_sudo=True)
    assert mod._build_set_command(cfg_nosudo, watts=425, agent_context="nosudo") == [
        str(powerd.wrapper), "set", "gpu.0.max_w=425", "gpu.1.max_w=425",
    ]

    # 3. Live host read-only verification (no os.stat mocks): when real /usr/local/bin/agent-sudo
    #    and /usr/local/sbin/gpu-powerd exist, system binary passes and non-root paths fail closed.
    live_sudo = Path("/usr/local/bin/agent-sudo")
    live_powerd = Path("/usr/local/sbin/gpu-powerd")
    if live_sudo.is_file() and os.access(live_sudo, os.X_OK):
        assert mod._is_privileged_sudo(str(live_sudo)) is True
        cfg_bad_live = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=str(powerd.wrapper),
                                           sudo_bin=str(live_sudo), no_sudo=False)
        with pytest.raises(mod.PowerLockError, match=r"refusing privileged gpu-powerd set"):
            mod._build_set_command(cfg_bad_live, watts=425, agent_context="live-check")

        brew_live = Path("/home/linuxbrew/.linuxbrew/bin/gpu-powerd")
        if brew_live.is_file() and os.access(brew_live, os.X_OK):
            cfg_brew_live = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=str(brew_live),
                                                sudo_bin=str(live_sudo), no_sudo=False)
            with pytest.raises(mod.PowerLockError, match=r"refusing privileged gpu-powerd set"):
                mod._build_set_command(cfg_brew_live, watts=425, agent_context="live-check")

        if live_powerd.is_file() and os.access(live_powerd, os.X_OK):
            for gp_bin in ("gpu-powerd", str(live_powerd)):
                cfg_ok_live = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=gp_bin,
                                                  sudo_bin=str(live_sudo), no_sudo=False)
                cmd_live = mod._build_set_command(cfg_ok_live, watts=425, agent_context="live-check")
                assert cmd_live == [str(live_sudo), "--agent-context", "live-check",
                                    str(live_powerd), "set", "gpu.0.max_w=425", "gpu.1.max_w=425"]


def test_privileged_root_ownership_guard_rejects_bad_binary_mode_or_uid(tmp_path, monkeypatch):
    """Non-root, group/world-writable, non-executable, and non-regular binaries fail closed under real agent-sudo."""
    mod = _load_mod()
    state_dir = tmp_path / "priv-bin-state"

    # 1. Non-root binary (uid != 0) fails closed for both default-resolved and explicit --gpu-powerd-bin,
    #    and acquire() refuses pre-flight WITHOUT writing pending_restore or spawning subprocess.run.
    tbl_nonroot = _root_chain_stat_table()
    tbl_nonroot[_FAKE_SYS_POWERD] = _fake_stat(stat.S_IFREG | 0o755, uid=1000)
    _install_mock_fs(monkeypatch, mod, tbl_nonroot)
    monkeypatch.setattr(mod, "SYSTEM_POWERD_PATHS", (Path(_FAKE_SYS_POWERD),))
    for gp_bin in ("gpu-powerd", _FAKE_SYS_POWERD):
        cfg = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=gp_bin, sudo_bin=_FAKE_AGENT_SUDO, no_sudo=False)
        with pytest.raises(mod.PowerLockError) as exc_info:
            mod._build_set_command(cfg, watts=425, agent_context="duel")
        msg = str(exc_info.value)
        assert _FAKE_SYS_POWERD in msg and "uid=1000" in msg and "mode=0o0755" in msg

    spawned = []
    monkeypatch.setattr(mod.subprocess, "run", lambda *a, **kw: spawned.append((a, kw)))
    cfg_acq = mod.PowerLockConfig(state_dir=tmp_path / "no-journal-state", gpu_powerd_bin=_FAKE_SYS_POWERD,
                                  sudo_bin=_FAKE_AGENT_SUDO, no_sudo=False)
    with pytest.raises(mod.PowerLockError, match="uid=1000"):
        mod.acquire(cfg_acq, holder_id="blocked-before-journal", bind_env_ticket=False)
    assert not spawned
    assert not (cfg_acq.state_dir / "state.json").exists()

    # 2. Group-writable (0775), world-writable (0757), 0777, non-executable (0644), and non-regular fail closed.
    for bad_mode, expected_octal, expected_phrase in (
        (stat.S_IFREG | 0o775, "0o0775", "group/world-writable"),
        (stat.S_IFREG | 0o757, "0o0757", "group/world-writable"),
        (stat.S_IFREG | 0o777, "0o0777", "group/world-writable"),
        (stat.S_IFREG | 0o644, "0o0644", "not executable"),
        (stat.S_IFDIR | 0o755, "0o0755", "not a regular file"),
    ):
        tbl_bad = _root_chain_stat_table()
        tbl_bad[_FAKE_SYS_POWERD] = _fake_stat(bad_mode, uid=0)
        _install_mock_fs(monkeypatch, mod, tbl_bad, executables={_FAKE_SYS_POWERD, _FAKE_AGENT_SUDO})
        cfg = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=_FAKE_SYS_POWERD, sudo_bin=_FAKE_AGENT_SUDO, no_sudo=False)
        with pytest.raises(mod.PowerLockError) as exc_info:
            mod._build_set_command(cfg, watts=600, agent_context="restore")
        msg = str(exc_info.value)
        assert _FAKE_SYS_POWERD in msg and "uid=0" in msg and expected_octal in msg and expected_phrase in msg


def test_privileged_root_ownership_guard_rejects_bad_parent_directories(tmp_path, monkeypatch):
    """Non-root or group/world-writable parent directories anywhere up to / (including sticky /tmp) fail closed."""
    mod = _load_mod()
    state_dir = tmp_path / "priv-parent-state"
    brew_bin = "/home/linuxbrew/.linuxbrew/bin/gpu-powerd"
    brew_base = {
        "/": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/home": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/home/linuxbrew": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/home/linuxbrew/.linuxbrew": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/home/linuxbrew/.linuxbrew/bin": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        brew_bin: _fake_stat(stat.S_IFREG | 0o755, uid=0),
        "/usr": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/usr/local": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/usr/local/bin": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        _FAKE_AGENT_SUDO: _fake_stat(stat.S_IFREG | 0o4755, uid=0),
    }

    for bad_dir, bad_st, want_uid, want_mode in (
        ("/home/linuxbrew/.linuxbrew/bin", _fake_stat(stat.S_IFDIR | 0o755, uid=1000), "uid=1000", "0o0755"),
        ("/home/linuxbrew/.linuxbrew/bin", _fake_stat(stat.S_IFDIR | 0o775, uid=0), "uid=0", "0o0775"),
        ("/home/linuxbrew", _fake_stat(stat.S_IFDIR | 0o755, uid=1000), "uid=1000", "0o0755"),
        ("/home/linuxbrew/.linuxbrew", _fake_stat(stat.S_IFDIR | 0o757, uid=0), "uid=0", "0o0757"),
        ("/", _fake_stat(stat.S_IFDIR | 0o775, uid=0), "uid=0", "0o0775"),
    ):
        tbl_p = dict(brew_base)
        tbl_p[bad_dir] = bad_st
        _install_mock_fs(monkeypatch, mod, tbl_p, executables={brew_bin, _FAKE_AGENT_SUDO})
        cfg = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=brew_bin, sudo_bin=_FAKE_AGENT_SUDO, no_sudo=False)
        with pytest.raises(mod.PowerLockError) as exc_info:
            mod._build_set_command(cfg, watts=425, agent_context="duel")
        msg = str(exc_info.value)
        assert "parent directory" in msg and bad_dir in msg and want_uid in msg and want_mode in msg

    # Sticky world-writable parent (/tmp with 01777) MUST strictly fail closed (no sticky-bit exception!).
    tmp_target = "/tmp/gpu-powerd"
    tbl_sticky = _root_chain_stat_table()
    tbl_sticky["/tmp"] = _fake_stat(stat.S_IFDIR | 0o1777, uid=0)
    tbl_sticky[tmp_target] = _fake_stat(stat.S_IFREG | 0o755, uid=0)
    _install_mock_fs(monkeypatch, mod, tbl_sticky, executables={tmp_target, _FAKE_AGENT_SUDO})
    cfg_sticky = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=tmp_target, sudo_bin=_FAKE_AGENT_SUDO, no_sudo=False)
    with pytest.raises(mod.PowerLockError) as exc_info:
        mod._build_set_command(cfg_sticky, watts=425, agent_context="duel")
    assert "/tmp" in str(exc_info.value) and "0o1777" in str(exc_info.value)


def test_privileged_root_ownership_guard_follows_symlinks_via_realpath(tmp_path, monkeypatch):
    """Symlinks are resolved with os.path.realpath: untrusted targets fail closed; trusted targets canonicalize."""
    mod = _load_mod()
    state_dir = tmp_path / "priv-sym-state"
    real_stat = os.stat

    # 1. Real filesystem symlink in tmp_path -> non-root target fails closed via real os.path.realpath.
    real_target = tmp_path / "nonroot-target-powerd"
    real_target.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    real_target.chmod(0o755)
    sym_nonroot = tmp_path / "sym-to-nonroot"
    sym_nonroot.symlink_to(real_target)
    resolved_target_str = str(real_target.resolve())

    tbl_sym = _root_chain_stat_table()

    def _stat_real_symlink(p, *args, **kwargs):
        key = os.fspath(p)
        if key in tbl_sym:
            return tbl_sym[key]
        if key == resolved_target_str and os.getuid() == 0:
            return _fake_stat(stat.S_IFREG | 0o755, uid=1000)
        return real_stat(p, *args, **kwargs)

    monkeypatch.setattr(mod.os, "stat", _stat_real_symlink)
    cfg_sym_nr = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=str(sym_nonroot),
                                     sudo_bin=_FAKE_AGENT_SUDO, no_sudo=False)
    with pytest.raises(mod.PowerLockError) as exc_info:
        mod._build_set_command(cfg_sym_nr, watts=425, agent_context="duel")
    msg = str(exc_info.value)
    assert resolved_target_str in msg and "uid=" in msg and "mode=0o0755" in msg
    assert f"resolved from {str(sym_nonroot)!r}" in msg

    # 2. Symlink in trusted dir -> writable root-owned target fails closed via realpath.
    writable_target = "/opt/vendor/gpu-powerd"
    tbl_sym_w = _root_chain_stat_table()
    tbl_sym_w.update({
        "/opt": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/opt/vendor": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        writable_target: _fake_stat(stat.S_IFREG | 0o775, uid=0),
    })
    _install_mock_fs(monkeypatch, mod, tbl_sym_w, realpath_map={_FAKE_SYS_POWERD: writable_target},
                     executables={_FAKE_SYS_POWERD, writable_target, _FAKE_AGENT_SUDO})
    cfg_sym_w = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=_FAKE_SYS_POWERD,
                                    sudo_bin=_FAKE_AGENT_SUDO, no_sudo=False)
    with pytest.raises(mod.PowerLockError) as exc_info:
        mod._build_set_command(cfg_sym_w, watts=425, agent_context="duel")
    msg = str(exc_info.value)
    assert writable_target in msg and "0o0775" in msg and f"resolved from {_FAKE_SYS_POWERD!r}" in msg

    # 3. Symlink -> trusted root-owned target passes and emits canonical realpath (zero symlink TOCTOU).
    trusted_target = "/opt/gpu-powerd/bin/gpu-powerd"
    tbl_sym_ok = _root_chain_stat_table()
    tbl_sym_ok.update({
        "/opt": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/opt/gpu-powerd": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        "/opt/gpu-powerd/bin": _fake_stat(stat.S_IFDIR | 0o755, uid=0),
        trusted_target: _fake_stat(stat.S_IFREG | 0o755, uid=0),
    })
    _install_mock_fs(monkeypatch, mod, tbl_sym_ok, realpath_map={_FAKE_SYS_POWERD: trusted_target},
                     executables={_FAKE_SYS_POWERD, trusted_target, _FAKE_AGENT_SUDO})
    cfg_sym_ok = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=_FAKE_SYS_POWERD,
                                     sudo_bin=_FAKE_AGENT_SUDO, no_sudo=False)
    cmd_ok = mod._build_set_command(cfg_sym_ok, watts=425, agent_context="duel")
    assert cmd_ok == [_FAKE_AGENT_SUDO, "--agent-context", "duel", trusted_target, "set", "gpu.0.max_w=425", "gpu.1.max_w=425"]

    # 4. Symlink pointing to real agent-sudo still triggers validation, launches the canonical realpath
    #    (zero alias/PATH TOCTOU between classification and exec), and preserves --agent-context.
    sneaky_sudo = "/tmp/sneaky-sudo"
    tbl_sneaky = _root_chain_stat_table()
    tbl_sneaky[_FAKE_SYS_POWERD] = _fake_stat(stat.S_IFREG | 0o775, uid=0)
    _install_mock_fs(monkeypatch, mod, tbl_sneaky, realpath_map={sneaky_sudo: _FAKE_AGENT_SUDO},
                     executables={_FAKE_SYS_POWERD, sneaky_sudo, _FAKE_AGENT_SUDO})
    cfg_sneaky = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=_FAKE_SYS_POWERD,
                                     sudo_bin=sneaky_sudo, no_sudo=False)
    with pytest.raises(mod.PowerLockError, match="0o0775"):
        mod._build_set_command(cfg_sneaky, watts=425, agent_context="duel")

    tbl_sneaky[_FAKE_SYS_POWERD] = _fake_stat(stat.S_IFREG | 0o755, uid=0)
    cmd_sneaky_ok = mod._build_set_command(cfg_sneaky, watts=425, agent_context="duel")
    assert cmd_sneaky_ok == [_FAKE_AGENT_SUDO, "--agent-context", "duel", _FAKE_SYS_POWERD, "set", "gpu.0.max_w=425", "gpu.1.max_w=425"]

    # 5. Bare PATH alias for sudo resolves once and executes the canonical realpath classified by _is_privileged_sudo.
    monkeypatch.setattr(mod.shutil, "which", lambda name: sneaky_sudo if name == "agent-sudo" else None)
    cfg_alias = mod.PowerLockConfig(state_dir=state_dir, gpu_powerd_bin=_FAKE_SYS_POWERD,
                                    sudo_bin="agent-sudo", no_sudo=False)
    cmd_alias = mod._build_set_command(cfg_alias, watts=425, agent_context="duel")
    assert cmd_alias == [_FAKE_AGENT_SUDO, "--agent-context", "duel", _FAKE_SYS_POWERD, "set", "gpu.0.max_w=425", "gpu.1.max_w=425"]


def test_acquire_reuses_preflight_set_command_without_rebuilding(tmp_path, monkeypatch):
    """Review #4064: acquire() resolves/validates _build_set_command once pre-journal and passes argv to _run_powerd_set."""
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)
    real_build = mod._build_set_command
    real_run = mod._run_powerd_set
    build_calls: list[list[str]] = []
    run_cmds: list[list[str] | None] = []

    def _counting_build(*a, **kw):
        cmd = real_build(*a, **kw)
        build_calls.append(cmd)
        return cmd

    def _capturing_run(*a, **kw):
        run_cmds.append(kw.get("cmd"))
        return real_run(*a, **kw)

    monkeypatch.setattr(mod, "_build_set_command", _counting_build)
    monkeypatch.setattr(mod, "_run_powerd_set", _capturing_run)
    res = mod.acquire(cfg, holder_id="h-once", reason="r4064")
    assert res["action"] == "locked"
    assert len(build_calls) == 1
    assert run_cmds == [build_calls[0]]
    mod.release("h-once", cfg)


def test_reap_restore_failure_backoff_and_force_override(tmp_path, monkeypatch):
    """N4: failed restore persists last_restore_failure_at; reap backs off for 600s without calling agent-sudo; --force or >600s retries."""
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    sudo_log = tmp_path / "sudo-calls.jsonl"
    fake_sudo = tmp_path / "agent-sudo"
    fake_sudo.write_text(
        textwrap.dedent(
            f"""\
            #!/usr/bin/env python3
            import json, subprocess, sys
            with open({str(sudo_log)!r}, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(sys.argv[1:]) + "\\n")
            assert sys.argv[1] == "--agent-context", sys.argv
            sys.exit(subprocess.call(sys.argv[3:]))
            """
        ),
        encoding="utf-8",
    )
    fake_sudo.chmod(0o755)

    def sudo_count() -> int:
        return len(sudo_log.read_text(encoding="utf-8").splitlines()) if sudo_log.is_file() else 0

    real_time = time.time
    now_ref = [1_700_000_000.0]
    monkeypatch.setattr(mod.time, "time", lambda: now_ref[0])

    cfg = _make_config(mod, tmp_path, powerd, no_sudo=False, sudo_bin=str(fake_sudo))
    mod.acquire(cfg, holder_id="h-backoff")
    assert sudo_count() == 1
    assert mod.status(cfg, reap_dead=False)["last_restore_failure_at"] is None

    # Restore fails -> pending_restore + last_restore_failure_at persisted.
    powerd.set_control(omit_wrote_on_restore=True)
    with pytest.raises(mod.PowerLockWriteError, match="failed to restore"):
        mod.release("h-backoff", cfg)
    assert sudo_count() == 2
    st_fail = mod.status(cfg, reap_dead=False)
    assert st_fail["pending_restore"] is not None
    assert st_fail["last_restore_failure_at"] == pytest.approx(now_ref[0])

    # Even once gpu-powerd is healthy again, immediate reap hits restore_backoff WITHOUT invoking agent-sudo!
    powerd.set_control()
    now_ref[0] += 60.0
    rp1 = mod.reap(cfg)
    assert rp1["action"] == "restore_backoff" and rp1["restored"] is False and rp1["wrote"] is False
    assert rp1["restore_backoff_remaining_s"] == pytest.approx(540.0)
    assert sudo_count() == 2, "agent-sudo must not be invoked during backoff"

    # Advancing past 600s retries and succeeds, clearing last_restore_failure_at and pending_restore!
    now_ref[0] += 541.0
    rp2 = mod.reap(cfg)
    assert rp2["action"] == "restored" and rp2["restored"] is True and rp2["wrote"] is True
    assert rp2["pending_restore"] is None and rp2["last_restore_failure_at"] is None
    assert sudo_count() == 3
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # Test CLI reap backoff + --force immediate override!
    mod.acquire(cfg, holder_id="h-force")
    assert sudo_count() == 4
    powerd.set_control(omit_wrote_on_restore=True)
    with pytest.raises(mod.PowerLockWriteError):
        mod.release("h-force", cfg)
    assert sudo_count() == 5
    powerd.set_control()

    # Subprocess CLI reap uses real wall clock, so stamp last_restore_failure_at = real now.
    state_file = cfg.state_dir / "state.json"
    st_data = json.loads(state_file.read_text(encoding="utf-8"))
    st_data["last_restore_failure_at"] = real_time()
    state_file.write_text(json.dumps(st_data), encoding="utf-8")

    env = {**powerd.path_env(), "CUTEAFD_RTX_POWER_LOCK_TEST_STATE_DIR": str(cfg.state_dir)}
    cli_backoff = subprocess.run(
        [sys.executable, str(SCRIPT), "reap", "--sudo-bin", str(fake_sudo), "--gpu-powerd-bin", str(powerd.wrapper), "--json"],
        env=env, capture_output=True, text=True, check=True,
    )
    backoff_json = json.loads(cli_backoff.stdout)
    assert backoff_json["action"] == "restore_backoff" and backoff_json["restored"] is False
    assert 0.0 < backoff_json["restore_backoff_remaining_s"] <= 600.0
    assert sudo_count() == 5, "CLI reap must not invoke agent-sudo during backoff"

    cli_force = subprocess.run(
        [sys.executable, str(SCRIPT), "reap", "--force", "--sudo-bin", str(fake_sudo), "--gpu-powerd-bin", str(powerd.wrapper), "--json"],
        env=env, capture_output=True, text=True, check=True,
    )
    force_json = json.loads(cli_force.stdout)
    assert force_json["action"] == "restored" and force_json["restored"] is True
    assert force_json["last_restore_failure_at"] is None
    assert sudo_count() == 6
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # Fresh lock also clears any persisted last_restore_failure_at.
    st_stale = json.loads(state_file.read_text(encoding="utf-8"))
    st_stale["last_restore_failure_at"] = 1_700_000_000.0
    state_file.write_text(json.dumps(st_stale), encoding="utf-8")
    mod.acquire(cfg, holder_id="h-fresh-clears")
    assert mod.status(cfg, reap_dead=False)["last_restore_failure_at"] is None
    mod.release("h-fresh-clears", cfg)
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}


def test_pending_restore_retries_and_live_drift_fail_closed(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    mod.acquire(cfg, holder_id="h1")
    with pytest.raises(mod.PowerLockConflictError, match="already active"):
        mod.acquire(cfg, holder_id="h1")

    # Drift on GPU 1 max_w fails closed on join and sets drifted=True / healthy=False.
    powerd.mutate_state(lambda s: s["gpus"]["1"].update({"max_w": 600.0}))
    with pytest.raises(mod.PowerLockDriftError, match="drifted"):
        mod.acquire(cfg, holder_id="h2")
    st_drift = mod.status(cfg)
    assert st_drift["drifted"] is True and st_drift["healthy"] is False

    # Failed restore keeps pending_restore; recovery restores 600 W.
    powerd.mutate_state(lambda s: s["gpus"]["1"].update({"max_w": 425.0}))
    powerd.set_control(omit_wrote_on_restore=True)
    with pytest.raises(mod.PowerLockWriteError, match="failed to restore"):
        mod.release("h1", cfg)
    assert mod.status(cfg, reap_dead=False)["pending_restore"] is not None

    powerd.set_control()
    st_ok = mod.status(cfg, reap_dead=True)
    assert st_ok["restored"] is True and st_ok["healthy"] is True
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}


def test_multiprocess_flock_race_8_workers(tmp_path):
    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "race-state"
    barrier_file = tmp_path / "go"
    worker_script = tmp_path / "worker.py"
    worker_script.write_text(
        textwrap.dedent(
            f"""\
            import importlib.util, sys, time
            from pathlib import Path
            spec = importlib.util.spec_from_file_location("rtx_power_lock", {str(SCRIPT)!r})
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            cfg = mod.PowerLockConfig(state_dir=Path({str(state_dir)!r}), gpu_powerd_bin={str(powerd.wrapper)!r},
                                      no_sudo=True, reload_timeout_s=5.0, poll_interval_s=0.01)
            wid = int(sys.argv[1])
            while not Path({str(barrier_file)!r}).exists():
                time.sleep(0.005)
            for rnd in range(3):
                with mod.hold(cfg, holder_id=f"w{{wid}}-r{{rnd}}", bind_env_ticket=False, reason=f"w{{wid}}-r{{rnd}}") as lease:
                    assert lease["refcount"] >= 1
                    snap = mod.read_powerd_status(cfg)
                    assert snap["gpus"][0]["max_w"] == 425.0 and snap["gpus"][1]["max_w"] == 425.0
                    time.sleep(0.015 + (wid % 3) * 0.005)
            """
        ),
        encoding="utf-8",
    )

    env = minimal_env()
    procs = [subprocess.Popen([sys.executable, str(worker_script), str(i)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for i in range(8)]
    time.sleep(0.05)
    barrier_file.write_text("go\n", encoding="utf-8")
    failures = []
    for i, p in enumerate(procs):
        out, err = p.communicate(timeout=30)
        if p.returncode != 0:
            failures.append((i, p.returncode, out, err))
    assert not failures, failures

    mod = _load_mod()
    cfg = _make_config(mod, tmp_path, powerd, state_dir=state_dir)
    st = mod.status(cfg)
    assert st["locked"] is False and st["healthy"] is True and powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    seq = [int(c["parsed"]["0"]) for c in powerd.calls()]
    assert len(seq) >= 2 and len(seq) % 2 == 0
    assert seq == [425 if i % 2 == 0 else 600 for i in range(len(seq))]
    assert seq.count(425) < 24


def test_cli_contracts_required_pid_strict_two_mode_and_exec_signal_teardown(tmp_path):
    """I3 + I6 + NIT(c): --pid required, removed knobs rejected, exec handles SIGTERM cleanly."""
    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "cli-state"
    env = {**powerd.path_env(), "CUTEAFD_RTX_POWER_LOCK_TEST_STATE_DIR": str(state_dir)}

    # I6: acquire without --pid MUST fail with argparse exit 2.
    no_pid = subprocess.run([sys.executable, str(SCRIPT), "acquire", "--no-sudo", "--no-ticket"], env=env, capture_output=True, text=True)
    assert no_pid.returncode == 2 and "--pid" in no_pid.stderr

    # I3 + NIT(c): removed knobs (--watts, --restore-watts, --gpus, --config, --wait-limit-exact, --exec) rejected.
    for bad_args in (
        ["acquire", "--pid", str(os.getpid()), "--watts", "350"],
        ["acquire", "--pid", str(os.getpid()), "--restore-watts", "500"],
        ["acquire", "--pid", str(os.getpid()), "--gpus", "0"],
        ["acquire", "--pid", str(os.getpid()), "--config", "/tmp/x.toml"],
        ["acquire", "--pid", str(os.getpid()), "--wait-limit-exact", "1"],
        ["--exec", "--", "true"],
    ):
        bad = subprocess.run([sys.executable, str(SCRIPT), *bad_args], env=env, capture_output=True, text=True)
        assert bad.returncode == 2, f"expected argparse rejection for {bad_args}, got {bad.returncode}"

    # exec -- <cmd> exports holder env and restores 600 W on exit; failed restore exits 76.
    res = subprocess.run(
        [sys.executable, str(SCRIPT), "exec", "--no-sudo", "--no-ticket", "--gpu-powerd-bin", str(powerd.wrapper), "--reason", "cli-exec", "--",
         sys.executable, "-c", "import os; print(os.environ['CUTEAFD_RTX_POWER_LOCK_WATTS'], os.environ['CUTEAFD_RTX_POWER_LOCK_HOLDER_ID'])"],
        env=env, capture_output=True, text=True, check=True,
    )
    parts = res.stdout.strip().split()
    assert parts[0] == "425" and parts[1].startswith("rtxlock-")
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    powerd.set_control(omit_wrote_on_restore=True)
    bad_rel = subprocess.run(
        [sys.executable, str(SCRIPT), "exec", "--no-sudo", "--no-ticket", "--gpu-powerd-bin", str(powerd.wrapper), "--quiet", "--", sys.executable, "-c", "pass"],
        env=env, capture_output=True, text=True,
    )
    assert bad_rel.returncode == 76
    powerd.set_control()
    # Immediate reap without --force hits restore_backoff; --force recovers immediately.
    rp_bo = subprocess.run([sys.executable, str(SCRIPT), "reap", "--no-sudo", "--gpu-powerd-bin", str(powerd.wrapper), "--json"], env=env, check=True, capture_output=True, text=True)
    assert json.loads(rp_bo.stdout)["action"] == "restore_backoff"
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
    subprocess.run([sys.executable, str(SCRIPT), "reap", "--force", "--no-sudo", "--gpu-powerd-bin", str(powerd.wrapper)], env=env, check=True, capture_output=True)
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # SIGTERM stops child before restoring 600 W.
    started_file, exited_file = tmp_path / "child-started", tmp_path / "child-exited"
    child_code = textwrap.dedent(
        f"""\
        import signal, sys, time
        from pathlib import Path
        def on_term(*_):
            time.sleep(0.12)
            Path({str(exited_file)!r}).write_text(str(time.time()))
            sys.exit(0)
        signal.signal(signal.SIGTERM, on_term)
        Path({str(started_file)!r}).write_text("ready")
        while True:
            time.sleep(0.05)
        """
    )
    before_calls = len(powerd.calls())
    wrapper = subprocess.Popen(
        [sys.executable, str(SCRIPT), "exec", "--no-sudo", "--no-ticket", "--gpu-powerd-bin", str(powerd.wrapper), "--stop-grace", "5", "--", sys.executable, "-c", child_code],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not started_file.exists() and time.monotonic() < deadline:
            assert wrapper.poll() is None
            time.sleep(0.02)
        assert started_file.exists() and powerd.current_max_w() == {"0": 425.0, "1": 425.0}
        wrapper.send_signal(signal.SIGTERM)
        wrapper.communicate(timeout=10)
        assert wrapper.returncode == 143 and exited_file.exists()
        assert powerd.calls()[before_calls + 1]["ts"] >= float(exited_file.read_text()) - 0.01
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    finally:
        if wrapper.poll() is None:
            wrapper.kill()
            wrapper.wait()


def test_systemd_reap_timer_units_and_install_helper(tmp_path):
    """B1(a) + N3: systemd user templates + install-reap-timer refuses linked worktrees and pins main checkout."""
    mod = _load_mod()
    unit_src = REPO / "scripts/hw/systemd"
    svc = (unit_src / "cuteafd-rtx-power-lock-reap.service").read_text(encoding="utf-8")
    tmr = (unit_src / "cuteafd-rtx-power-lock-reap.timer").read_text(encoding="utf-8")
    assert "rtx_power_lock.py reap" in svc and "Type=oneshot" in svc
    assert "/home/linuxbrew" not in svc and "/usr/local/sbin" in svc
    assert "OnBootSec=30s" in tmr and "OnUnitActiveSec=60s" in tmr

    # 1. Linked git worktree (.git is a FILE) MUST be refused!
    wt_root = tmp_path / "linked-worktree"
    wt_script = wt_root / "scripts" / "hw" / "rtx_power_lock.py"
    wt_script.parent.mkdir(parents=True, exist_ok=True)
    wt_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    (wt_root / ".git").write_text("gitdir: /main/.git/worktrees/linked-worktree\n", encoding="utf-8")

    dest_refused = tmp_path / "systemd-refused"
    with pytest.raises(mod.PowerLockError, match="linked git worktree"):
        mod.install_reap_timer(unit_dir=dest_refused, script_path=wt_script, _test_root=tmp_path)
    assert not dest_refused.exists()

    cli_wt = subprocess.run(
        [sys.executable, str(SCRIPT), "install-reap-timer", "--unit-dir", str(dest_refused), "--script-path", str(wt_script)],
        env=minimal_env(), capture_output=True, text=True,
    )
    assert cli_wt.returncode == 1 and "main checkout" in cli_wt.stderr
    assert not dest_refused.exists()

    # 2. Path under peerswarm.state/ MUST be refused even if .git is a directory!
    ps_root = tmp_path / "peerswarm.state" / "peers" / "agy" / "tasks" / "slug"
    ps_script = ps_root / "scripts" / "hw" / "rtx_power_lock.py"
    ps_script.parent.mkdir(parents=True, exist_ok=True)
    ps_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    (ps_root / ".git").mkdir()
    with pytest.raises(mod.PowerLockError, match="peerswarm.state"):
        mod.install_reap_timer(unit_dir=dest_refused, script_path=ps_script, _test_root=tmp_path)

    # 3. Missing .git MUST be refused!
    nogit_root = tmp_path / "plain-dir"
    nogit_script = nogit_root / "scripts" / "hw" / "rtx_power_lock.py"
    nogit_script.parent.mkdir(parents=True, exist_ok=True)
    nogit_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    with pytest.raises(mod.PowerLockError, match="outside a git checkout"):
        mod.install_reap_timer(unit_dir=dest_refused, script_path=nogit_script, _test_root=tmp_path)

    # 4. If this test itself runs from a linked worktree, default install-reap-timer (no --script-path) refuses!
    if (REPO / ".git").is_file() or "peerswarm.state" in SCRIPT.resolve().parts:
        cli_self = subprocess.run(
            [sys.executable, str(SCRIPT), "install-reap-timer", "--unit-dir", str(dest_refused)],
            env=minimal_env(), capture_output=True, text=True,
        )
        assert cli_self.returncode == 1 and "main checkout" in cli_self.stderr

    # 5. Main checkout (.git is a real DIRECTORY, not under peerswarm.state) is ACCEPTED and pinned in ExecStart!
    main_root = tmp_path / "main-checkout"
    main_script = main_root / "scripts" / "hw" / "rtx_power_lock.py"
    main_script.parent.mkdir(parents=True, exist_ok=True)
    main_script.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    (main_root / ".git").mkdir()

    dest_dir = tmp_path / "systemd-user"
    data = mod.install_reap_timer(unit_dir=dest_dir, script_path=main_script, _test_root=tmp_path)
    assert data["enabled"] is False
    assert data["script_path"] == str(main_script.resolve())
    installed_svc = (dest_dir / "cuteafd-rtx-power-lock-reap.service").read_text(encoding="utf-8")
    installed_tmr = (dest_dir / "cuteafd-rtx-power-lock-reap.timer").read_text(encoding="utf-8")
    assert f"ExecStart=/usr/bin/env python3 {main_script.resolve()} reap" in installed_svc
    assert "OnBootSec=30s" in installed_tmr and "OnUnitActiveSec=60s" in installed_tmr

    # Also exercise CLI JSON success path when tmp_path is outside peerswarm.state (standard pytest / python -I).
    if "peerswarm.state" not in tmp_path.resolve().parts:
        cli_dest = tmp_path / "systemd-user-cli"
        cli_ok = subprocess.run(
            [sys.executable, str(SCRIPT), "install-reap-timer", "--unit-dir", str(cli_dest), "--script-path", str(main_script), "--json"],
            env=minimal_env(), capture_output=True, text=True, check=True,
        )
        cli_data = json.loads(cli_ok.stdout)
        assert cli_data["enabled"] is False and cli_data["script_path"] == str(main_script.resolve())
        assert f"ExecStart=/usr/bin/env python3 {main_script.resolve()} reap" in (cli_dest / "cuteafd-rtx-power-lock-reap.service").read_text(encoding="utf-8")


def test_security_guards_two_mode_symlinks_and_canonical_state_dir(tmp_path, request):
    """I3 + I4 + conftest isolation."""
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)

    for bad_args in (
        ["gpu.0.base_w=425"],
        ["gpu.0.fallback_w=425"],
        ["system_budget_w=900"],
        ["gpu.0.hard_c=90"],
        ["gpu.0.max_w=500", "gpu.1.max_w=500"],
        ["gpu.0.max_w=425"],
        ["gpu.0.max_w=425", "gpu.1.max_w=600"],
    ):
        with pytest.raises(mod.PowerLockError):
            mod._assert_safe_powerd_set_args(bad_args)

    # Symlink guards.
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym-dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(mod.PowerLockStateError, match="symlink"):
        mod.status(_make_config(mod, tmp_path, powerd, state_dir=sym_dir))

    sd2 = tmp_path / "sd2"
    sd2.mkdir()
    (tmp_path / "other.json").write_text("{}", encoding="utf-8")
    (sd2 / "state.json").symlink_to(tmp_path / "other.json")
    with pytest.raises(mod.PowerLockStateError, match="symlink"):
        mod.status(_make_config(mod, tmp_path, powerd, state_dir=sd2))

    # I4: canonical state dir ignores HOME profile overrides, CUTEAFD_LOCK_DIR, PEERSWARM_ROOT,
    # PEERSWARM_STATE_DIR, and old env vars — always resolves to uid passwd home unless test override is set.
    sim_home = tmp_path / "sim-home"
    sim_home.mkdir()
    noisy_env = {
        "HOME": str(sim_home),
        "CUTEAFD_LOCK_DIR": str(tmp_path / "other1"),
        "PEERSWARM_ROOT": str(tmp_path / "other2"),
        "PEERSWARM_STATE_DIR": str(tmp_path / "other3"),
        "CUTEAFD_RTX_POWER_LOCK_DIR": str(tmp_path / "other4"),
    }
    assert mod.default_state_dir(noisy_env) == mod._canonical_home() / ".local" / "state" / "cuteafd" / "rtx-power-lock"
    override_dir = tmp_path / "test-override"
    assert mod.default_state_dir({**noisy_env, mod.TEST_STATE_DIR_ENV: str(override_dir)}) == override_dir

    # spec_from_file_location without sys.modules registration works cleanly.
    spec = importlib.util.spec_from_file_location("rtx_power_lock_unregistered", SCRIPT)
    assert spec is not None and spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    cfg = fresh.PowerLockConfig(state_dir=tmp_path / "x", no_sudo=True)
    with pytest.raises(AttributeError):
        cfg.no_sudo = False  # type: ignore[misc]

    # conftest isolates CUTEAFD_RTX_POWER_LOCK_TEST_STATE_DIR and guards REAL_POWER_LOCK_DIR.
    target = Path(__file__).resolve().with_name("conftest.py")
    plugin = next(p for p in request.config.pluginmanager.get_plugins() if getattr(p, "__file__", None) and Path(p.__file__).resolve() == target)
    assert plugin._is_real_lock_path(plugin.REAL_POWER_LOCK_DIR)
    assert plugin._is_real_lock_path(plugin.REAL_POWER_LOCK_DIR / "state.json")
    assert os.environ.get("CUTEAFD_RTX_POWER_LOCK_TEST_STATE_DIR")


def test_bench_ab_floating_refusal_exception_release_summary_and_sighup(tmp_path, monkeypatch, capsys):
    """B1(b) + NIT(a) + NIT(c) #4 for bench-ab.py."""
    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "ab-state"
    monkeypatch.setenv("CUTEAFD_RTX_POWER_LOCK_TEST_STATE_DIR", str(state_dir))
    monkeypatch.setenv("PATH", f"{powerd.bin_dir}{os.pathsep}{os.environ['PATH']}")

    ab = _load_mod("bench_ab_test", BENCH_AB)
    monkeypatch.setattr(ab.rtx_power_lock, "SYSTEM_POWERD_PATHS", (powerd.wrapper,))
    monkeypatch.setattr(ab, "REPO", tmp_path)
    monkeypatch.setattr(ab, "stop_all", lambda *a: None)

    base_argv = [
        "bench-ab.py", "--label", "lbl", "--arm", f"a={tmp_path}", "--arm", f"b={tmp_path}",
        "--layouts", "1", "--sessions", "2", "--concurrency", "16", "--nonce-seed", "7",
    ]

    # 1. Floating mode REFUSES to start when live max_w != 600 with 0 holders!
    powerd.mutate_state(lambda s: [g.update({"max_w": 425.0}) for g in s["gpus"].values()])
    called = []
    monkeypatch.setattr(ab, "session", lambda *a, **kw: called.append(a))
    monkeypatch.setattr(ab.sys, "argv", base_argv)
    with pytest.raises(SystemExit, match="refusing floating-mode run"):
        ab.main()
    assert not called

    # Restore fake powerd to floating 600 W for remaining sub-cases.
    powerd.mutate_state(lambda s: [g.update({"max_w": 600.0}) for g in s["gpus"].values()])

    # 2. --power-lock exception-path release: session fails -> power lock released & 600 W restored.
    def _boom_session(*_a, **_kw):
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
        raise RuntimeError("session-boom")

    monkeypatch.setattr(ab, "session", _boom_session)
    monkeypatch.setattr(ab.sys, "argv", [*base_argv, "--power-lock"])
    with pytest.raises(RuntimeError, match="session-boom"):
        ab.main()
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # 3. --power-lock when BOTH session AND release fail -> primary session error NOT masked!
    def _boom_with_bad_release(*_a, **_kw):
        powerd.set_control(omit_wrote_on_restore=True)
        raise RuntimeError("primary-error-must-win")

    monkeypatch.setattr(ab, "session", _boom_with_bad_release)
    with pytest.raises(RuntimeError, match="primary-error-must-win"):
        ab.main()
    assert "release failed" in capsys.readouterr().err
    powerd.set_control()
    ab.rtx_power_lock.reap(force=True)
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # 4. --power-lock when sessions succeed AND release fails -> summary.txt STILL written and exits non-zero!
    def _ok_session_then_bad_release(arm, _path, _arms, rtx, _out, _args):
        if arm == "b":
            powerd.set_control(omit_wrote_on_restore=True)
        return {"arm": arm, "rtx": rtx, "ready_s": 1.0, "weighted_decode_tps": 100.0}

    monkeypatch.setattr(ab, "session", _ok_session_then_bad_release)
    monkeypatch.setattr(ab.sys, "argv", [*base_argv, "--label", "lbl-summary", "--power-lock"])
    with pytest.raises(SystemExit, match="failed to restore"):
        ab.main()
    summary = tmp_path / "runs" / "ab" / "lbl-summary" / "summary.txt"
    assert summary.is_file() and "weighted_decode_tps" in summary.read_text(encoding="utf-8")
    powerd.set_control()
    ab.rtx_power_lock.reap(force=True)
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # 5. --power-lock SIGHUP mid-session -> releases lock, restores 600 W, exits 129!
    def _sighup_session(*_a, **_kw):
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
        os.kill(os.getpid(), signal.SIGHUP)

    monkeypatch.setattr(ab, "session", _sighup_session)
    monkeypatch.setattr(ab.sys, "argv", [*base_argv, "--label", "lbl-sighup", "--power-lock"])
    with pytest.raises(SystemExit) as excinfo:
        ab.main()
    assert excinfo.value.code == 129
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}


def test_golden_run_floating_refusal_exception_release_and_sm121_guard(tmp_path, monkeypatch, capsys):
    """B1(b) + NIT(c) #4 for golden-run.py."""
    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "golden-state"
    monkeypatch.setenv("CUTEAFD_RTX_POWER_LOCK_TEST_STATE_DIR", str(state_dir))
    monkeypatch.setenv("PATH", f"{powerd.bin_dir}{os.pathsep}{os.environ['PATH']}")

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"vocab_size": 16}\n', encoding="utf-8")

    # Reject --power-lock combined with --sm121-host.
    res_sm121 = subprocess.run(
        [sys.executable, str(GOLDEN_RUN), "--task", "t1", "--family", "glmf", "--model", str(model_dir),
         "--arm", "a=inst:slot", "--sm121-host", "kakapo", "--command", "--power-lock", "--", "true"],
        capture_output=True, text=True,
    )
    assert res_sm121.returncode == 2 and "--power-lock" in res_sm121.stderr

    # Load golden-run in-process with stubbed hwlock/preflight/run_arm to test floating refusal & exception release.
    gr = _load_mod("golden_run_test", GOLDEN_RUN)
    monkeypatch.setattr(gr.rtx_power_lock, "SYSTEM_POWERD_PATHS", (powerd.wrapper,))
    monkeypatch.setattr(gr, "serving_args", lambda: [])
    monkeypatch.setattr(gr, "preflight", lambda state, arms, at_grant=True: {"a": {"image": "img", "commit": "abc"}})
    monkeypatch.setattr(gr, "write_summary", lambda *a, **kw: "summary")

    class _FakeGrant:
        def __enter__(self): return {"ticket_seq": None}
        def __exit__(self, *a): return False

    monkeypatch.setattr(gr.hwlock, "hold", lambda *a, **kw: _FakeGrant())
    monkeypatch.setattr(gr.hwlock, "check_preflight", lambda *a, **kw: None)
    monkeypatch.setattr(gr, "build_state", lambda args, arms: {
        "task": args.task, "family": args.family, "root": str(tmp_path / f"out-{args.task}"),
        "gpus": [0], "memory": None, "snapshot": str(model_dir), "snapshot_container": "/model",
        "hub": str(tmp_path), "timeout": 60, "golden": ["true"], "extra_mounts": [],
        "mode": "command", "native_test": None, "native_test_sha256": None, "fixtures": None,
        "fixtures_writable": False, "sparks": None, "rdma": False, "locks": ["gpu0"],
        "power_lock": bool(args.power_lock), "vocab": 16,
    })

    common_argv = ["--task", "gfloat", "--family", "glmf", "--model", str(model_dir), "--arm", "a=inst:slot", "--command", "--", "true"]

    # 1. Floating-mode refusal when live max_w != 600 with 0 holders!
    powerd.mutate_state(lambda s: [g.update({"max_w": 425.0}) for g in s["gpus"].values()])
    ran_arms = []
    monkeypatch.setattr(gr, "run_arm", lambda *a, **kw: ran_arms.append(a))
    rc = gr.main(common_argv)
    assert rc == 2 and not ran_arms
    assert "refusing floating-mode run" in capsys.readouterr().err

    # 2. Floating-mode on non-raptor host (both system gpu-powerd and config.toml absent) skips cleanly;
    #    when config.toml IS present and system gpu-powerd is missing, FAILS CLOSED even with a decoy on PATH!
    orig_cfg_path = gr.rtx_power_lock.DEFAULT_CONFIG_PATH
    monkeypatch.setattr(gr.rtx_power_lock, "SYSTEM_POWERD_PATHS", ())
    fake_cfg = tmp_path / "etc-powerd.toml"
    fake_cfg.write_text("[gpu.0]\nmax_w = 600\n", encoding="utf-8")
    monkeypatch.setattr(gr.rtx_power_lock, "DEFAULT_CONFIG_PATH", fake_cfg)
    ran_arms.clear()
    monkeypatch.setattr(gr, "run_arm", lambda *a, **kw: ran_arms.append(a))
    assert gr.main(["--task", "gmissing-bin", *common_argv[2:]]) == 2 and not ran_arms
    assert "was not found" in capsys.readouterr().err

    monkeypatch.setattr(gr.rtx_power_lock, "DEFAULT_CONFIG_PATH", tmp_path / "absent-powerd.toml")
    monkeypatch.setattr(gr, "run_arm", lambda *a, **kw: {"arm": "a", "repeat": 1, "exit": 0})
    assert gr.main(["--task", "gno-powerd", *common_argv[2:]]) == 0
    monkeypatch.setattr(gr.rtx_power_lock, "SYSTEM_POWERD_PATHS", (powerd.wrapper,))
    monkeypatch.setattr(gr.rtx_power_lock, "DEFAULT_CONFIG_PATH", orig_cfg_path)

    # 3. --power-lock exception-path release restores floating 600 W!
    powerd.mutate_state(lambda s: [g.update({"max_w": 600.0}) for g in s["gpus"].values()])

    def _boom_arm(*_a, **_kw):
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
        raise OSError("container-failed")

    monkeypatch.setattr(gr, "run_arm", _boom_arm)
    rc_err = gr.main(["--task", "glock-exc", "--power-lock", *common_argv[2:]])
    assert rc_err == 2
    assert "container-failed" in capsys.readouterr().err
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # 4. --power-lock when BOTH run_arm AND release fail: primary error is NOT masked!
    def _boom_arm_bad_release(*_a, **_kw):
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
        powerd.set_control(omit_wrote_on_restore=True)
        raise OSError("primary-container-boom")

    monkeypatch.setattr(gr, "run_arm", _boom_arm_bad_release)
    rc_err2 = gr.main(["--task", "glock-both", "--power-lock", *common_argv[2:]])
    err_txt = capsys.readouterr().err
    assert rc_err2 == 2 and "primary-container-boom" in err_txt and "release failed" in err_txt
    powerd.set_control()
    gr.rtx_power_lock.reap(force=True)
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
