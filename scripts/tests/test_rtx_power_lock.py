"""Tests for the reference-counted, crash-safe RTX 425 W power lock (Item #1066)."""
from __future__ import annotations

import importlib.util
import json
import os
import signal
import sqlite3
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


def _load_mod():
    spec = importlib.util.spec_from_file_location("rtx_power_lock", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rtx_power_lock"] = mod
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
                "exact_limit_polls_left": 0,
                "exact_limit_temp_w": None,
            })
            ctrl = load_json(CTRL_PATH, {})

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

                if state.get("exact_limit_polls_left", 0) > 0:
                    state["exact_limit_polls_left"] -= 1
                    temp_w = state.get("exact_limit_temp_w")
                    if state["exact_limit_polls_left"] == 0:
                        for g in state["gpus"].values():
                            g["limit_w"] = min(g["max_w"], 425.0)
                            g["reading_limit_w"] = min(g["max_w"], 425.0)
                        state["exact_limit_temp_w"] = None
                    elif temp_w is not None:
                        state["gpus"]["1"]["limit_w"] = float(temp_w)
                        state["gpus"]["1"]["reading_limit_w"] = float(temp_w)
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
                kv = []
                i = 1
                while i < len(argv):
                    if argv[i] == "--config" and i + 1 < len(argv):
                        cfg_path = argv[i + 1]
                        i += 2
                    else:
                        kv.append(argv[i])
                        i += 1
                parsed = {}
                for item in kv:
                    m = re.fullmatch(r"gpu\\.(\\d+)\\.max_w=(\\d+)", item)
                    if not m:
                        sys.stderr.write(f"unexpected key: {item}\\n")
                        return 2
                    parsed[m.group(1)] = float(m.group(2))

                is_restore = all(w >= 600.0 for w in parsed.values())
                append_log({
                    "ts": time.time(),
                    "cmd": "set",
                    "argv": argv,
                    "config_path": cfg_path,
                    "parsed": parsed,
                    "is_restore": is_restore,
                })

                if is_restore and ctrl.get("omit_wrote_on_restore"):
                    sys.stdout.write("reloaded gpu-powerd (pid 1)\\n")
                    return 0
                if (not is_restore) and ctrl.get("omit_wrote_on_lock"):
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
                    if (not is_restore) and ctrl.get("exact_limit_polls"):
                        state["exact_limit_polls_left"] = int(ctrl["exact_limit_polls"])
                        state["exact_limit_temp_w"] = float(ctrl.get("exact_limit_temp_w", 380.0))
                        state["gpus"]["1"]["limit_w"] = state["exact_limit_temp_w"]
                        state["gpus"]["1"]["reading_limit_w"] = state["exact_limit_temp_w"]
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
        self.bin_path = self.root / "gpu-powerd"
        self.bin_path.write_text(FAKE_POWERD_BODY, encoding="utf-8")
        self.bin_path.chmod(0o755)
        self.wrapper = self.root / "gpu-powerd-wrap"
        self.wrapper.write_text(
            f"#!/bin/sh\nFAKE_POWERD_DIR='{self.root}' exec '{sys.executable}' '{self.bin_path}' \"$@\"\n",
            encoding="utf-8",
        )
        self.wrapper.chmod(0o755)
        self.state_path = self.root / "state.json"
        self.ctrl_path = self.root / "control.json"
        self.log_path = self.root / "calls.jsonl"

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
        state_dir=tmp_path / "lock-state",
        config_path=overrides.pop("config_path", mod.DEFAULT_CONFIG_PATH),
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
    assert acq["action"] == "locked"
    assert acq["wrote"] is True
    assert acq["refcount"] == 1
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
    calls = powerd.calls()
    assert len(calls) == 1
    assert calls[0]["argv"] == ["set", "gpu.0.max_w=425", "gpu.1.max_w=425"]
    assert "base_w" not in " ".join(calls[0]["argv"])
    assert "fallback_w" not in " ".join(calls[0]["argv"])
    assert "wrote /etc/gpu-powerd/config.toml" in acq["powerd_output"]

    rel = mod.release("h1", cfg, reason="duel-gpu0-done")
    assert rel["action"] == "restored"
    assert rel["restored"] is True
    assert rel["wrote"] is True
    assert rel["refcount"] == 0
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    calls = powerd.calls()
    assert len(calls) == 2
    assert calls[1]["argv"] == ["set", "gpu.0.max_w=600", "gpu.1.max_w=600"]
    assert "wrote /etc/gpu-powerd/config.toml" in rel["powerd_output"]


def test_agent_sudo_command_line_matches_delegation_and_sanitizes_context(tmp_path):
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
    # Default config path omits --config to match standing agent-sudo delegation.
    assert invocations[0][2:] == [str(powerd.wrapper), "set", "gpu.0.max_w=425", "gpu.1.max_w=425"]
    assert invocations[1][2:] == [str(powerd.wrapper), "set", "gpu.0.max_w=600", "gpu.1.max_w=600"]

    # Non-default config path passes --config explicitly and expects matching 'wrote <path>'.
    custom_cfg = _make_config(
        mod,
        tmp_path / "custom",
        powerd,
        no_sudo=False,
        sudo_bin=str(fake_sudo),
        config_path="/tmp/custom-gpu-powerd.toml",
    )
    with mod.hold(custom_cfg, holder_id="sudo-custom", reason="custom-cfg"):
        pass
    invocations = [json.loads(line) for line in recorded.read_text(encoding="utf-8").splitlines()]
    assert invocations[2][2:] == [
        str(powerd.wrapper),
        "set",
        "gpu.0.max_w=425",
        "gpu.1.max_w=425",
        "--config",
        "/tmp/custom-gpu-powerd.toml",
    ]


def test_fail_closed_when_wrote_line_missing_or_nonzero_on_lock(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    # 18 Dec outage scenario: exit 0 without 'wrote /etc/gpu-powerd/config.toml'.
    powerd.set_control(omit_wrote_on_lock=True)
    with pytest.raises(mod.PowerLockWriteError, match="did not confirm write"):
        mod.acquire(cfg, holder_id="silent-fail")

    st = mod.status(cfg, reap_dead=False)
    assert st["locked"] is False
    assert st["refcount"] == 0
    assert st["pending_restore"] is None
    assert len(powerd.calls()) == 1  # no spurious rollback when write was not confirmed

    # Non-zero exit without write.
    powerd.set_control(exit_code_on_set=1)
    with pytest.raises(mod.PowerLockWriteError):
        mod.acquire(cfg, holder_id="denied-fail")
    st = mod.status(cfg, reap_dead=False)
    assert st["refcount"] == 0
    assert st["pending_restore"] is None


def test_rollback_when_verification_fails_after_wrote(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd, reload_timeout_s=0.1)

    # config_error after write triggers immediate rollback to 600 W.
    powerd.set_control(limit_w_after_lock=500.0)
    with pytest.raises(mod.PowerLockVerifyError, match="exceeds cap 425"):
        mod.acquire(cfg, holder_id="bad-limit")

    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    calls = powerd.calls()
    assert [c["argv"] for c in calls] == [
        ["set", "gpu.0.max_w=425", "gpu.1.max_w=425"],
        ["set", "gpu.0.max_w=600", "gpu.1.max_w=600"],
    ]
    st = mod.status(cfg, reap_dead=False)
    assert st["refcount"] == 0
    assert st["pending_restore"] is None

    # Non-zero exit AFTER printing 'wrote' also triggers rollback.
    powerd2 = FakePowerd(tmp_path / "nonzero-after-wrote")
    cfg2 = _make_config(mod, tmp_path / "nonzero-after-wrote", powerd2)
    powerd2.set_control(exit_code_on_set=1, write_before_nonzero=True)
    with pytest.raises(mod.PowerLockWriteError):
        mod.acquire(cfg2, holder_id="partial-write")
    # Rollback also failed because exit_code_on_set=1 remained active, so pending_restore persists!
    st2 = mod.status(cfg2, reap_dead=False)
    assert st2["refcount"] == 0
    assert st2["pending_restore"] is not None
    # Clearing fault and calling reap completes the pending restore to 600 W.
    powerd2.set_control()
    reaped = mod.reap(cfg2)
    assert reaped["restored"] is True
    assert powerd2.current_max_w() == {"0": 600.0, "1": 600.0}


def test_overlapping_holders_1_to_2_to_1_to_0(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    r1 = mod.acquire(cfg, holder_id="job-gpu0", reason="gpu0-duel")
    assert r1["action"] == "locked" and r1["wrote"] is True and r1["refcount"] == 1
    assert len(powerd.calls()) == 1

    r2 = mod.acquire(cfg, holder_id="job-gpu1", reason="gpu1-duel")
    assert r2["action"] == "joined" and r2["wrote"] is False and r2["refcount"] == 2
    assert r2["active"]["writer_holder_id"] == "job-gpu0"
    assert len(powerd.calls()) == 1  # joined without rewriting!

    rel1 = mod.release("job-gpu0", cfg)
    assert rel1["action"] == "kept" and rel1["restored"] is False and rel1["refcount"] == 1
    assert rel1["remaining_holders"] == ["job-gpu1"]
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
    assert len(powerd.calls()) == 1  # did NOT restore while job-gpu1 still active!

    rel2 = mod.release("job-gpu1", cfg)
    assert rel2["action"] == "restored" and rel2["restored"] is True and rel2["wrote"] is True
    assert rel2["refcount"] == 0
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    assert len(powerd.calls()) == 2


def test_reload_polling_and_wait_limit_exact(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd, reload_timeout_s=2.0, poll_interval_s=0.01)

    # First 2 status polls lag at 600 W before reload applies 425 W.
    powerd.set_control(delay_polls_on_set=2)
    acq = mod.acquire(cfg, holder_id="delayed-reload")
    assert acq["action"] == "locked"
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
    mod.release("delayed-reload", cfg)

    # GPU 1 temporarily thermally throttled at 380 W, then settles to 425 W on poll 3.
    powerd.set_control(exact_limit_polls=3, exact_limit_temp_w=380.0)
    acq2 = mod.acquire(cfg, holder_id="cool-settle", wait_limit_exact_s=2.0)
    assert acq2["live_status"]["gpus"][1]["limit_w"] == 425.0
    mod.release("cool-settle", cfg)

    # If exact limit never settles before timeout, lease is released and 600 W restored.
    powerd.set_control(exact_limit_polls=100, exact_limit_temp_w=380.0)
    with pytest.raises(mod.PowerLockVerifyError):
        mod.acquire(cfg, holder_id="cool-timeout", wait_limit_exact_s=0.08)
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    assert mod.status(cfg, reap_dead=False)["refcount"] == 0


@pytest.mark.parametrize("trigger", ["reap", "status", "acquire", "release"])
def test_crash_safety_sigkill_sole_holder_reaped_and_restored(tmp_path, trigger):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    victim = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        acq = mod.acquire(cfg, holder_id="crashed-job", pid=victim.pid, reason="victim")
        assert acq["refcount"] == 1
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
        os.kill(victim.pid, signal.SIGKILL)
        victim.wait(timeout=5)
    finally:
        if victim.poll() is None:
            victim.kill()
            victim.wait()

    if trigger == "reap":
        res = mod.reap(cfg)
        assert res["action"] == "restored" and res["restored"] is True and res["refcount"] == 0
        assert res["reaped"][0]["holder_id"] == "crashed-job"
        assert res["reaped"][0]["reap_cause"] == "pid_not_found"
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    elif trigger == "status":
        res = mod.status(cfg)
        assert res["restored"] is True and res["refcount"] == 0 and res["locked"] is False
        assert res["reaped"][0]["holder_id"] == "crashed-job"
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    elif trigger == "acquire":
        res = mod.acquire(cfg, holder_id="fresh-job")
        assert res["reap_restored"] is True
        assert res["reaped"][0]["holder_id"] == "crashed-job"
        assert res["action"] == "locked" and res["wrote"] is True and res["refcount"] == 1
        assert [c["argv"] for c in powerd.calls()] == [
            ["set", "gpu.0.max_w=425", "gpu.1.max_w=425"],
            ["set", "gpu.0.max_w=600", "gpu.1.max_w=600"],
            ["set", "gpu.0.max_w=425", "gpu.1.max_w=425"],
        ]
        mod.release("fresh-job", cfg)
    elif trigger == "release":
        res = mod.release("crashed-job", cfg)
        assert res["action"] == "reaped_and_restored" and res["restored"] is True and res["refcount"] == 0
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
        assert len(powerd.calls()) == 1

        os.kill(p1.pid, signal.SIGKILL)
        p1.wait(timeout=5)

        reap_res = mod.reap(cfg)
        assert reap_res["action"] == "reaped"
        assert reap_res["restored"] is False
        assert reap_res["refcount"] == 1
        assert [h["holder_id"] for h in reap_res["live_holders"]] == ["h2"]
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}
        assert len(powerd.calls()) == 1  # survivor keeps 425 W untouched!

        rel2 = mod.release("h2", cfg)
        assert rel2["action"] == "restored" and rel2["restored"] is True
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    finally:
        for p in (p1, p2):
            if p.poll() is None:
                p.kill()
                p.wait()


def test_pid_reuse_and_boot_id_change_are_reaped(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    # Acquire with our own LIVE PID, then corrupt pid_start_ticks to simulate PID reuse.
    mod.acquire(cfg, holder_id="reused-pid")
    state_file = cfg.state_dir / "state.json"
    state = json.loads(state_file.read_text(encoding="utf-8"))
    state["holders"][0]["pid_start_ticks"] += 12345
    state_file.write_text(json.dumps(state), encoding="utf-8")

    reap_res = mod.reap(cfg)
    assert reap_res["restored"] is True and reap_res["refcount"] == 0
    assert reap_res["reaped"][0]["reap_cause"] == "pid_start_ticks_mismatch"
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # Acquire again and simulate host reboot via boot_id change.
    if mod.read_boot_id() is not None:
        mod.acquire(cfg, holder_id="old-boot")
        state = json.loads(state_file.read_text(encoding="utf-8"))
        state["holders"][0]["boot_id"] = "00000000-0000-0000-0000-000000000000"
        state_file.write_text(json.dumps(state), encoding="utf-8")

        reap_res2 = mod.reap(cfg)
        assert reap_res2["restored"] is True and reap_res2["refcount"] == 0
        assert reap_res2["reaped"][0]["reap_cause"] == "boot_id_changed"


def test_peerswarm_ticket_binding_and_reaping(tmp_path, monkeypatch):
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

    # Held ticket succeeds, then releasing ticket in SQLite reaps even while PID is alive!
    acq = mod.acquire(cfg, holder_id="ticket-10", ticket_seq=10)
    assert acq["peerswarm_ticket_seq"] == 10
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

    _update_ticket_state(db_path, 10, "released")
    reap_res = mod.reap(cfg)
    assert reap_res["restored"] is True and reap_res["refcount"] == 0
    assert reap_res["reaped"][0]["reap_cause"] == "peerswarm_ticket_state_released"
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # Auto-binding from PEERSWARM_LEASE_TICKET and reaping when ticket's own PID dies.
    ticket_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        t_ticks = mod.read_proc_stat(ticket_proc.pid)[2]
        _insert_ticket(db_path, 12, "held", ticket_proc.pid, t_ticks)
        monkeypatch.setenv("PEERSWARM_LEASE_TICKET", "12")
        acq2 = mod.acquire(cfg, holder_id="env-ticket-12")
        assert acq2["peerswarm_ticket_seq"] == 12
        os.kill(ticket_proc.pid, signal.SIGKILL)
        ticket_proc.wait(timeout=5)
        st = mod.status(cfg)
        assert st["restored"] is True and st["refcount"] == 0
        assert st["reaped"][0]["reap_cause"] == "peerswarm_ticket_pid_dead"
    finally:
        if ticket_proc.poll() is None:
            ticket_proc.kill()
            ticket_proc.wait()


def test_pending_restore_retries_after_failed_restore(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    mod.acquire(cfg, holder_id="h1")
    powerd.set_control(omit_wrote_on_restore=True)
    with pytest.raises(mod.PowerLockWriteError, match="failed to restore"):
        mod.release("h1", cfg)

    st = mod.status(cfg, reap_dead=False)
    assert st["refcount"] == 0
    assert st["pending_restore"] is not None
    assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

    # Once gpu-powerd recovers, next status/reap completes the floating 600 W restore.
    powerd.set_control()
    st2 = mod.status(cfg, reap_dead=True)
    assert st2["restored"] is True
    assert st2["pending_restore"] is None
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}


def test_incompatible_target_and_live_drift_fail_closed(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)
    cfg = _make_config(mod, tmp_path, powerd)

    mod.acquire(cfg, holder_id="h1", target_watts=425, restore_watts=600, gpus=(0, 1))

    with pytest.raises(mod.PowerLockConflictError):
        mod.acquire(cfg, holder_id="h2", target_watts=350, restore_watts=600, gpus=(0, 1))
    with pytest.raises(mod.PowerLockConflictError):
        mod.acquire(cfg, holder_id="h2", target_watts=425, restore_watts=550, gpus=(0, 1))
    with pytest.raises(mod.PowerLockConflictError):
        mod.acquire(cfg, holder_id="h2", target_watts=425, restore_watts=600, gpus=(0,))
    with pytest.raises(mod.PowerLockConflictError, match="already active"):
        mod.acquire(cfg, holder_id="h1", target_watts=425, restore_watts=600, gpus=(0, 1))

    # External drift on GPU 1 max_w: joining must fail closed and status reports drifted=True.
    powerd.mutate_state(lambda s: s["gpus"]["1"].update({"max_w": 600.0}))
    with pytest.raises(mod.PowerLockDriftError, match="drifted"):
        mod.acquire(cfg, holder_id="h2")

    st = mod.status(cfg)
    assert st["locked"] is True and st["refcount"] == 1 and st["drifted"] is True
    assert len(powerd.calls()) == 1  # failed joins never wrote

    # Also catch limit_w > target_watts drift.
    powerd.mutate_state(lambda s: s["gpus"]["1"].update({"max_w": 425.0, "limit_w": 500.0, "reading_limit_w": 500.0}))
    with pytest.raises(mod.PowerLockDriftError, match="exceeds cap 425"):
        mod.acquire(cfg, holder_id="h2")

    # Restore clean state and release h1.
    powerd.mutate_state(lambda s: s["gpus"]["1"].update({"limit_w": 425.0, "reading_limit_w": 425.0}))
    mod.release("h1", cfg)


def test_multiprocess_flock_race_8_workers(tmp_path):
    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "race-state"
    barrier_file = tmp_path / "go"
    worker_script = tmp_path / "worker.py"
    worker_script.write_text(
        textwrap.dedent(
            f"""\
            import importlib.util, json, os, sys, time
            from pathlib import Path

            spec = importlib.util.spec_from_file_location("rtx_power_lock", {str(SCRIPT)!r})
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            cfg = mod.PowerLockConfig(
                state_dir=Path({str(state_dir)!r}),
                gpu_powerd_bin={str(powerd.wrapper)!r},
                no_sudo=True,
                reload_timeout_s=5.0,
                poll_interval_s=0.01,
            )
            wid = int(sys.argv[1])
            go = Path({str(barrier_file)!r})
            while not go.exists():
                time.sleep(0.005)
            for rnd in range(3):
                hid = f"w{{wid}}-r{{rnd}}"
                with mod.hold(cfg, holder_id=hid, bind_env_ticket=False, reason=hid) as lease:
                    assert lease["refcount"] >= 1
                    snap = mod.read_powerd_status(cfg)
                    assert snap["gpus"][0]["max_w"] == 425.0
                    assert snap["gpus"][1]["max_w"] == 425.0
                    time.sleep(0.015 + (wid % 3) * 0.005)
            """
        ),
        encoding="utf-8",
    )

    env = minimal_env()
    procs = [
        subprocess.Popen(
            [sys.executable, str(worker_script), str(i)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for i in range(8)
    ]
    time.sleep(0.05)
    barrier_file.write_text("go\n", encoding="utf-8")

    failures = []
    for i, proc in enumerate(procs):
        out, err = proc.communicate(timeout=30)
        if proc.returncode != 0:
            failures.append((i, proc.returncode, out, err))
    assert not failures, f"worker failures: {failures}"

    mod = _load_mod()
    cfg = _make_config(mod, tmp_path, powerd)
    cfg = mod.PowerLockConfig(
        state_dir=state_dir,
        gpu_powerd_bin=str(powerd.wrapper),
        no_sudo=True,
    )
    st = mod.status(cfg)
    assert st["locked"] is False and st["refcount"] == 0 and st["pending_restore"] is None
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    calls = powerd.calls()
    seq = [int(c["parsed"]["0"]) for c in calls]
    assert len(seq) >= 2 and len(seq) % 2 == 0
    # Lock (425) and restore (600) transitions must strictly alternate with zero lost updates.
    assert seq == [425 if i % 2 == 0 else 600 for i in range(len(seq))]
    # With 8 overlapping workers across 3 rounds (24 holds), refcounting shares transitions.
    assert seq.count(425) < 24


def test_cli_exec_and_dash_dash_exec_and_signal_teardown(tmp_path):
    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "cli-state"
    base_env = {
        **minimal_env(),
        "CUTEAFD_RTX_POWER_LOCK_DIR": str(state_dir),
        "CUTEAFD_GPU_POWERD_BIN": str(powerd.wrapper),
        "CUTEAFD_RTX_POWER_NO_SUDO": "1",
    }

    # 1. --exec -- <cmd> form exports holder env and restores 600 W on exit.
    res = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--exec",
            "--no-ticket",
            "--reason",
            "cli-exec-test",
            "--",
            sys.executable,
            "-c",
            "import os; print(os.environ['CUTEAFD_RTX_POWER_LOCK_WATTS'], os.environ['CUTEAFD_RTX_POWER_LOCK_HOLDER_ID'])",
        ],
        env=base_env,
        capture_output=True,
        text=True,
        check=True,
    )
    parts = res.stdout.strip().split()
    assert parts[0] == "425" and parts[1].startswith("rtxlock-")
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    assert "base_w" not in res.stderr and "fallback_w" not in res.stderr

    # 2. Child non-zero exit is preserved while still restoring floating 600 W.
    res_fail = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "exec",
            "--no-ticket",
            "--quiet",
            "--",
            sys.executable,
            "-c",
            "import sys; sys.exit(17)",
        ],
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert res_fail.returncode == 17
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # 3. Failed restore on child exit 0 is NEVER masked as exit 0.
    powerd.set_control(omit_wrote_on_restore=True)
    res_bad_restore = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "exec",
            "--no-ticket",
            "--quiet",
            "--",
            sys.executable,
            "-c",
            "pass",
        ],
        env=base_env,
        capture_output=True,
        text=True,
    )
    assert res_bad_restore.returncode == 76
    powerd.set_control()
    subprocess.run(
        [sys.executable, str(SCRIPT), "reap"],
        env=base_env,
        check=True,
        capture_output=True,
    )
    assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}

    # 4. SIGTERM to exec wrapper stops child BEFORE restoring 600 W.
    started_file = tmp_path / "child-started"
    exited_file = tmp_path / "child-exited"
    child_code = textwrap.dedent(
        f"""\
        import signal, sys, time
        from pathlib import Path
        def on_term(*_):
            time.sleep(0.15)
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
        [
            sys.executable,
            str(SCRIPT),
            "--exec",
            "--no-ticket",
            "--stop-grace",
            "5",
            "--",
            sys.executable,
            "-c",
            child_code,
        ],
        env=base_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not started_file.exists() and time.monotonic() < deadline:
            assert wrapper.poll() is None
            time.sleep(0.02)
        assert started_file.exists()
        assert powerd.current_max_w() == {"0": 425.0, "1": 425.0}

        wrapper.send_signal(signal.SIGTERM)
        wrapper.communicate(timeout=10)
        assert wrapper.returncode == 143
        assert exited_file.exists()
        child_exit_ts = float(exited_file.read_text())
        restore_call = powerd.calls()[before_calls + 1]
        assert restore_call["is_restore"] is True
        assert restore_call["ts"] >= child_exit_ts - 0.01
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    finally:
        if wrapper.poll() is None:
            wrapper.kill()
            wrapper.wait()


def test_cli_acquire_release_holder_id_file_and_status_json(tmp_path):
    powerd = FakePowerd(tmp_path)
    state_dir = tmp_path / "cli-acq-state"
    hid_file = tmp_path / "holder.id"
    env = {
        **minimal_env(),
        "CUTEAFD_RTX_POWER_LOCK_DIR": str(state_dir),
        "CUTEAFD_GPU_POWERD_BIN": str(powerd.wrapper),
        "CUTEAFD_RTX_POWER_NO_SUDO": "1",
    }

    owner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        acq = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "acquire",
                "--no-ticket",
                "--pid",
                str(owner.pid),
                "--holder-id-file",
                str(hid_file),
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        acq_data = json.loads(acq.stdout)
        assert acq_data["action"] == "locked" and acq_data["refcount"] == 1
        assert hid_file.read_text(encoding="utf-8").strip() == acq_data["holder_id"]

        st = subprocess.run(
            [sys.executable, str(SCRIPT), "status", "--json"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        st_data = json.loads(st.stdout)
        assert st_data["locked"] is True and st_data["refcount"] == 1 and st_data["drifted"] is False

        rel = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "release",
                "--holder-id-file",
                str(hid_file),
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        rel_data = json.loads(rel.stdout)
        assert rel_data["action"] == "restored" and rel_data["restored"] is True and rel_data["refcount"] == 0
        assert powerd.current_max_w() == {"0": 600.0, "1": 600.0}
    finally:
        owner.kill()
        owner.wait()


def test_security_guards_forbidden_keys_symlinks_and_corrupt_state(tmp_path):
    mod = _load_mod()
    powerd = FakePowerd(tmp_path)

    for bad_arg in (
        "gpu.0.base_w=425",
        "gpu.0.fallback_w=425",
        "system_budget_w=900",
        "gpu.0.hard_c=90",
        "gpu.0.max_w=700",
        "gpu.0.max_w=100",
        "gpu.0.max_w=",
    ):
        with pytest.raises((mod.PowerLockError, ValueError)):
            mod._assert_safe_powerd_set_args([bad_arg])

    # Symlink state_dir refused.
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym-dir"
    sym_dir.symlink_to(real_dir)
    cfg_sym_dir = mod.PowerLockConfig(state_dir=sym_dir, gpu_powerd_bin=str(powerd.wrapper), no_sudo=True)
    with pytest.raises(mod.PowerLockStateError, match="symlink"):
        mod.status(cfg_sym_dir)

    # Symlink state.json refused.
    sd2 = tmp_path / "sd2"
    sd2.mkdir()
    target = tmp_path / "other.json"
    target.write_text("{}", encoding="utf-8")
    (sd2 / "state.json").symlink_to(target)
    cfg_sym_state = mod.PowerLockConfig(state_dir=sd2, gpu_powerd_bin=str(powerd.wrapper), no_sudo=True)
    with pytest.raises(mod.PowerLockStateError, match="symlink"):
        mod.status(cfg_sym_state)

    # Corrupt state.json fails closed.
    sd3 = tmp_path / "sd3"
    sd3.mkdir()
    (sd3 / "state.json").write_text("{corrupt json", encoding="utf-8")
    cfg_corrupt = mod.PowerLockConfig(state_dir=sd3, gpu_powerd_bin=str(powerd.wrapper), no_sudo=True)
    with pytest.raises(mod.PowerLockStateError, match="corrupt"):
        mod.status(cfg_corrupt)


def test_golden_run_and_bench_ab_power_lock_integration(tmp_path):
    # golden-run.py rejects --power-lock combined with --sm121-host.
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "config.json").write_text('{"vocab_size": 16}\n', encoding="utf-8")
    golden = REPO / "scripts/bench/golden-run.py"
    res = subprocess.run(
        [
            sys.executable,
            str(golden),
            "--task",
            "t1",
            "--family",
            "glmf",
            "--model",
            str(model_dir),
            "--arm",
            "a=inst:slot",
            "--sm121-host",
            "kakapo",
            "--command",
            "--power-lock",
            "--",
            "true",
        ],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 2
    assert "--power-lock" in res.stderr

    # bench-ab.py exposes --power-lock in --help.
    bench_ab = REPO / "scripts/bench/bench-ab.py"
    res_help = subprocess.run(
        [sys.executable, str(bench_ab), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--power-lock" in res_help.stdout


def test_default_state_dir_resolution_and_isolation(tmp_path):
    mod = _load_mod()
    # 1. Explicit CUTEAFD_RTX_POWER_LOCK_DIR wins.
    custom = tmp_path / "custom-lock"
    assert mod.default_state_dir({"CUTEAFD_RTX_POWER_LOCK_DIR": str(custom)}) == custom

    # 2. PEERSWARM_STATE_DIR maps to <state_dir>/work/rtx-power-lock.
    ps_state = tmp_path / "ps-state"
    assert mod.default_state_dir({"PEERSWARM_STATE_DIR": str(ps_state)}) == ps_state / "work" / "rtx-power-lock"

    # 3. Relocated HOME outside checkout never leaks into the real repo state.
    sim_home = tmp_path / "sim-home"
    sim_home.mkdir()
    assert mod.default_state_dir({"HOME": str(sim_home)}) == (
        sim_home / "Developer" / "cuteafd" / "peerswarm.state" / "work" / "rtx-power-lock"
    )

    # 4. Loading via spec_from_file_location WITHOUT registering sys.modules works cleanly.
    spec = importlib.util.spec_from_file_location("rtx_power_lock_unregistered", SCRIPT)
    assert spec is not None and spec.loader is not None
    fresh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fresh)
    cfg = fresh.PowerLockConfig(state_dir=tmp_path / "x", no_sudo=True)
    with pytest.raises(AttributeError):
        cfg.no_sudo = False  # type: ignore[misc]


def test_conftest_isolates_real_power_lock_path(request):
    target = Path(__file__).resolve().with_name("conftest.py")
    plugin = next(
        p for p in request.config.pluginmanager.get_plugins()
        if getattr(p, "__file__", None) and Path(p.__file__).resolve() == target
    )
    assert plugin._is_real_lock_path(plugin.REAL_POWER_LOCK_DIR)
    assert plugin._is_real_lock_path(plugin.REAL_POWER_LOCK_DIR / "lock")
    assert plugin._is_real_lock_path(plugin.REAL_POWER_LOCK_DIR / "state.json")
    assert os.environ.get("CUTEAFD_RTX_POWER_LOCK_DIR")
