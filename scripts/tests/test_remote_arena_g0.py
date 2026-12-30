"""Lean mocked tests for scripts/bench/remote-arena-g0.py (fleet cleanup, responder ownership, private auth)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))  # also when loaded without pytest's conftest
from hermetic_env import minimal_env  # noqa: E402  #846: children never get the job's environment

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/bench/remote-arena-g0.py"


def load_module():
    spec = importlib.util.spec_from_file_location("remote_arena_g0", SCRIPT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_managed_fleet_readiness_and_clean_teardown_on_client_failure(tmp_path: Path, monkeypatch):
    """Remote servers are cleanly reaped with zero orphans even when the client exits nonzero."""
    mod = load_module()
    real_teardown = mod.ManagedSparkFleet.teardown
    monkeypatch.setattr(
        mod.ManagedSparkFleet,
        "teardown",
        lambda self, graceful_timeout_s=5.0, run_remote_cleanup=True: real_teardown(
            self, graceful_timeout_s=0.05, run_remote_cleanup=run_remote_cleanup
        ),
    )
    fake_server = tmp_path / "fake_server.py"
    fake_server.write_text(
        "import json, signal, sys, time\n"
        "running = True\n"
        "def stop(_s, _f):\n"
        "    global running\n"
        "    running = False\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('REMOTE_ARENA_G0_READY ' + json.dumps({'rank': int(sys.argv[1]), 'pid': 1}), flush=True)\n"
        "while running:\n"
        "    time.sleep(0.02)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_failing_client = tmp_path / "fake_client.py"
    fake_failing_client.write_text("import sys; sys.exit(7)\n", encoding="utf-8")

    targets = [
        mod.SparkTarget(rank=0, host="ostrich", fabric_ip="127.0.0.1", port=18760, container_name="c0"),
        mod.SparkTarget(rank=1, host="dodo", fabric_ip="127.0.0.1", port=18761, container_name="c1"),
    ]
    plan = mod.FleetPlan(
        mode="rdma",
        session_id="test-teardown",
        required_locks=["sparks", "gpu0"],
        lease_command=[],
        cuda_device=0,
        suites="all",
        arena_bytes=2 * 1024 * 1024,
        targets=targets,
        spark_commands={
            "ostrich": [sys.executable, str(fake_server), "0"],
            "dodo": [sys.executable, str(fake_server), "1"],
        },
        spark_cleanup_commands={},
        coordinator_command=[sys.executable, str(fake_failing_client)],
        output_dir=str(tmp_path / "out"),
    )

    rc = mod.run_plan(plan, startup_timeout_s=120.0)
    assert rc == 7
    assert json.loads((tmp_path / "out" / "spark-exit-codes.json").read_text()) == {"ostrich": 0, "dodo": 0}
    assert (tmp_path / "out" / "fleet-plan.json").is_file()


def test_per_run_auth_token_passes_privately_and_never_leaks_to_plan_or_logs(tmp_path: Path, monkeypatch):
    """Fresh per-run auth token passes privately via stdin/env and never persists in output artifacts."""
    mod = load_module()
    real_teardown = mod.ManagedSparkFleet.teardown
    monkeypatch.setattr(
        mod.ManagedSparkFleet,
        "teardown",
        lambda self, graceful_timeout_s=5.0, run_remote_cleanup=True: real_teardown(
            self, graceful_timeout_s=0.05, run_remote_cleanup=run_remote_cleanup
        ),
    )
    out_dir = tmp_path / "auth-out"
    srv_tok_file = tmp_path / "server_seen_token.txt"
    cli_tok_file = tmp_path / "client_seen_token.txt"

    fake_server = tmp_path / "auth_server.py"
    fake_server.write_text(
        "import json, os, pathlib, signal, sys, time\n"
        "tok = sys.stdin.readline().strip()\n"
        "pathlib.Path(sys.argv[1]).write_text(tok, encoding='utf-8')\n"
        "running = True\n"
        "def stop(_s, _f):\n"
        "    global running\n"
        "    running = False\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "print('REMOTE_ARENA_G0_READY ' + json.dumps({'rank': 0, 'pid': os.getpid()}), flush=True)\n"
        "while running:\n"
        "    time.sleep(0.02)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    fake_client = tmp_path / "auth_client.py"
    fake_client.write_text(
        "import os, pathlib, sys\n"
        "out = pathlib.Path(sys.argv[1])\n"
        "tok = os.environ.get('CUTEAFD_G0_AUTH_TOKEN', '')\n"
        "pathlib.Path(sys.argv[2]).write_text(tok, encoding='utf-8')\n"
        "(out / 'results.json').write_text('{\"ok\": true}\\n', encoding='utf-8')\n"
        "(out / 'REPORT.md').write_text('# OK\\n', encoding='utf-8')\n",
        encoding="utf-8",
    )

    target = mod.SparkTarget(rank=0, host="ostrich", fabric_ip="127.0.0.1", port=18760, container_name="auth-c0")
    plan = mod.FleetPlan(
        mode="rdma",
        session_id="auth-sess",
        required_locks=["sparks", "gpu0"],
        lease_command=[],
        cuda_device=0,
        suites="all",
        arena_bytes=2 * 1024 * 1024,
        targets=[target],
        spark_commands={"ostrich": [sys.executable, str(fake_server), str(srv_tok_file)]},
        spark_cleanup_commands={},
        coordinator_command=[sys.executable, str(fake_client), str(out_dir), str(cli_tok_file)],
        output_dir=str(out_dir),
    )

    assert mod.run_plan(plan, startup_timeout_s=120.0) == 0
    srv_tok = srv_tok_file.read_text(encoding="utf-8")
    cli_tok = cli_tok_file.read_text(encoding="utf-8")
    assert len(srv_tok) == 64 and srv_tok == cli_tok

    for artifact in out_dir.rglob("*"):
        if artifact.is_file():
            assert srv_tok not in artifact.read_text(encoding="utf-8", errors="replace"), (
                f"auth token leaked into {artifact}"
            )
    sums = (out_dir / "SHA256SUMS").read_text(encoding="utf-8")
    for expected in ("REPORT.md", "fleet-plan.json", "results.json", "spark-exit-codes.json"):
        assert f"  {expected}\n" in sums


def test_port_collision_teardown_never_kills_unrelated_preexisting_responder(tmp_path: Path):
    """Session-scoped PID + environ cleanup must spare pre-existing responders and kill only owned ones."""
    mod = load_module()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    holder_script = tmp_path / "bind_holder.py"
    holder_script.write_text(
        "import os, signal, socket, sys, time\n"
        "port = int(sys.argv[1])\n"
        "sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        "sock.bind(('127.0.0.1', port))\n"
        "sock.listen(1)\n"
        "print(f'BOUND {os.getpid()}', flush=True)\n"
        "running = True\n"
        "def stop(_s, _f):\n"
        "    global running\n"
        "    running = False\n"
        "signal.signal(signal.SIGTERM, stop)\n"
        "while running:\n"
        "    time.sleep(0.02)\n"
        "sock.close()\n",
        encoding="utf-8",
    )

    preexisting = subprocess.Popen(
        [
            sys.executable,
            str(holder_script),
            str(port),
            "bench-remote-arena",
            "--mode",
            "server",
            "--listen",
            f"127.0.0.1:{port}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    owned_stuck = None
    try:
        assert preexisting.stdout is not None
        assert preexisting.stdout.readline().startswith("BOUND ")

        sess_b = "sess-collision-b"
        target_b = mod.SparkTarget(
            rank=0, host="ostrich", fabric_ip="127.0.0.1", port=port, container_name=f"cuteafd-g0-{sess_b}-r0"
        )
        _, prod_cleanup = mod.build_spark_ssh_command(
            target=target_b,
            session_id=sess_b,
            spark_bin="/bin/cuteafd",
            spark_native_lib="/lib/libcuteafd_native.so",
            arena_bytes=2 * 1024 * 1024,
            qps=4,
            timeout_ms=5000,
            watchdog_seconds=60,
        )
        assert "pkill" not in prod_cleanup[-1]
        assert "CUTEAFD_G0_SESSION_ID=$SESS" in prod_cleanup[-1]

        collision_launch_script = (
            f"export CUTEAFD_G0_SESSION_ID={shlex.quote(sess_b)}; "
            f"PIDFILE={shlex.quote(target_b.pidfile)}; "
            f"{shlex.join([sys.executable, str(holder_script), str(port), 'bench-remote-arena', '--mode', 'server', '--listen', target_b.endpoint])} & "
            "CHILD_PID=$!; "
            'printf "%s\\n" "$CHILD_PID" > "$PIDFILE"; '
            f'printf \'{mod.LAUNCH_PREFIX}{{"rank":0,"session_id":"{sess_b}","pid":%s}}\\n\' "$CHILD_PID"; '
            'wait "$CHILD_PID"'
        )
        local_cleanup = [
            "sh",
            "-c",
            mod.build_session_cleanup_script(session_id=sess_b, pidfile=target_b.pidfile),
        ]
        plan_b = mod.FleetPlan(
            mode="rdma",
            session_id=sess_b,
            required_locks=["sparks", "gpu0"],
            lease_command=[],
            cuda_device=0,
            suites="all",
            arena_bytes=2 * 1024 * 1024,
            targets=[target_b],
            spark_commands={"ostrich": ["sh", "-c", collision_launch_script]},
            spark_cleanup_commands={"ostrich": local_cleanup},
            coordinator_command=[sys.executable, "-c", "import sys; sys.exit(0)"],
            output_dir=str(tmp_path / "collision-out"),
        )

        with pytest.raises(RuntimeError, match="exited early"):
            mod.run_plan(plan_b, startup_timeout_s=120.0)
        assert preexisting.poll() is None, "teardown killed unrelated pre-existing responder!"

        # Positive control: session-owned responder IS cleanly terminated while preexisting survives.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe2:
            probe2.bind(("127.0.0.1", 0))
            port2 = probe2.getsockname()[1]
        sess_c = "sess-owned-c"
        pidfile_c = str(tmp_path / "owned-c.pid")
        owned_stuck = subprocess.Popen(
            [
                sys.executable,
                str(holder_script),
                str(port2),
                "bench-remote-arena",
                "--mode",
                "server",
                "--listen",
                f"127.0.0.1:{port2}",
            ],
            env={**minimal_env(), "CUTEAFD_G0_SESSION_ID": sess_c},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert owned_stuck.stdout is not None
        assert owned_stuck.stdout.readline().startswith("BOUND ")
        Path(pidfile_c).write_text(f"{owned_stuck.pid}\n", encoding="utf-8")

        cleanup_c = mod.build_session_cleanup_script(session_id=sess_c, pidfile=pidfile_c)
        subprocess.run(["sh", "-c", cleanup_c], check=True, timeout=120)
        owned_stuck.wait(timeout=60)
        assert owned_stuck.returncode is not None
        assert not Path(pidfile_c).exists()
        assert preexisting.poll() is None, "session C cleanup harmed unrelated pre-existing responder!"
    finally:
        for p in (preexisting, owned_stuck):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=30)


def test_spark_image_command_passes_gpus_all_and_infiniband(tmp_path: Path):
    """Containerized Spark responder mounts GPUs (for libcuda.so.1) and InfiniBand."""
    mod = load_module()
    args = mod.build_parser().parse_args(
        [
            "--hosts",
            "ostrich,moa",
            "--wip-slot",
            "agy-m2a-hw-460",
            "--cache-root",
            "/caches",
            "--spark-image",
            "cuteafd-spark-expert-dev",
            "--arena-bytes",
            str(1 << 30),
            "--output-dir",
            str(tmp_path / "c-out"),
        ]
    )
    plan = mod.build_fleet_plan(args, session_id="sess42")
    ostrich_cmd = plan.spark_commands["ostrich"][-1]
    assert "docker run --rm --name cuteafd-g0-sess42-r0" in ostrich_cmd
    assert "--gpus all" in ostrich_cmd
    assert "--device=/dev/infiniband" in ostrich_cmd
    assert "/libcuteafd_kernels.so:/opt/cuteafd/lib/libcuteafd_kernels.so:ro" in ostrich_cmd
    assert "test -f /caches/wip-roots/agy-m2a-hw-460/expert/workspace/.cuteafd-wip/libcuteafd_kernels.so" in ostrich_cmd
    assert "docker rm -f cuteafd-g0-sess42-r0" in plan.spark_cleanup_commands["ostrich"][-1]


def test_kakapo_and_cassowary_fabric_ips_and_companion_locks(tmp_path: Path):
    """#1681: kakapo (10.55.0.7) and cassowary (10.55.0.8) resolve as RoCE fabric Sparks with GPU companions."""
    mod = load_module()
    assert mod.SPARK_FABRIC_IPS["kakapo"] == "10.55.0.7"
    assert mod.SPARK_FABRIC_IPS["cassowary"] == "10.55.0.8"
    assert mod.required_hardware_locks(("moa", "kakapo", "cassowary"), 0) == [
        "gpu0", "moa", "kakapo", "cassowary", "kakapo-gpu", "cassowary-gpu",
    ]
    targets = mod.resolve_hosts_and_targets("kakapo,cassowary", None, 19600, "sess1681")
    assert [(t.host, t.fabric_ip) for t in targets] == [
        ("kakapo", "10.55.0.7"),
        ("cassowary", "10.55.0.8"),
    ]


def test_kakapo_and_cassowary_require_exclusive_lease_command_and_enclosing_check(tmp_path: Path):
    """#1681 R2 Finding 5: kakapo/cassowary G0 plans emit --exclusive and reject 1-slot enclosing leases."""
    import os
    import subprocess
    import sys

    mod = load_module()
    base_argv = [
        "--wip-slot", "s1",
        "--cache-root", "/caches",
        "--arena-bytes", str(1 << 30),
        "--output-dir", str(tmp_path / "out"),
    ]
    plan_std = mod.build_fleet_plan(mod.build_parser().parse_args(["--hosts", "ostrich,moa", *base_argv]), "s-std")
    assert "--exclusive" not in plan_std.lease_command

    plan_seed = mod.build_fleet_plan(mod.build_parser().parse_args(["--hosts", "moa,cassowary", *base_argv]), "s-seed")
    assert "--exclusive" in plan_seed.lease_command
    assert "gpu0,moa,cassowary,cassowary-gpu" in plan_seed.lease_command

    # Missing companion lock fails closed.
    with pytest.raises(RuntimeError, match=r"cassowary-gpu.*--exclusive"):
        mod.check_enclosing_lease(["gpu0", "cassowary", "cassowary-gpu"], env={"PEERSWARM_LOCKS_HELD": "gpu0,cassowary"})

    # Lock names alone without a verified exclusive ticket fail closed.
    with pytest.raises(RuntimeError, match=r"not verified exclusive.*--exclusive"):
        mod.check_enclosing_lease(
            ["gpu0", "cassowary", "cassowary-gpu"],
            env={"PEERSWARM_LOCKS_HELD": "gpu0,cassowary,cassowary-gpu"},
        )

    # Live peerswarm binary check: 1-slot cassowary+gpu rejected; --exclusive and sparks:8 accepted!
    ps = mod._load_peerswarm_resource()
    ps_bin = ps.peerswarm_bin()
    ws_root = tmp_path / "ws"
    state_dir = tmp_path / "state"
    ws_root.mkdir()
    state_dir.mkdir()
    raw_toml = (mod.REPO_ROOT / "peerswarm.toml").read_text(encoding="utf-8")
    stripped = "\n".join(l for l in raw_toml.splitlines() if not l.lstrip().startswith("coordinator_host")) + "\n"
    (ws_root / "peerswarm.toml").write_text(stripped, encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PEERSWARM_", "CUTEAFD_HW_"))}
    env["PEERSWARM_BIN"] = ps_bin
    env["PEERSWARM_ROOT"] = str(ws_root)
    env["PEERSWARM_STATE_DIR"] = str(state_dir)
    en = subprocess.run(
        [ps_bin, "--root", str(ws_root), "resource", "pool-mode", "enable", "--by", "pytest"],
        env=env, capture_output=True, text=True, check=False,
    )
    if en.returncode != 0 and "unrecognized subcommand" in (en.stderr or "").lower():
        pytest.skip("installed peerswarm binary predates pool-mode")
    assert en.returncode == 0, en.stderr

    script = (
        f"import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('g0', {str(mod.REPO_ROOT / 'scripts/bench/remote-arena-g0.py')!r}); "
        f"m = importlib.util.module_from_spec(spec); sys.modules['g0'] = m; spec.loader.exec_module(m); "
        f"m.check_enclosing_lease(['gpu0', 'cassowary', 'cassowary-gpu'], spark_hosts=['cassowary'])"
    )
    r_nonexcl = subprocess.run(
        [ps_bin, "--root", str(ws_root), "resource", "exec", "--locks", "gpu0,cassowary,cassowary-gpu", "--", sys.executable, "-c", script],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert r_nonexcl.returncode != 0
    assert "not verified exclusive" in r_nonexcl.stderr

    r_excl = subprocess.run(
        [ps_bin, "--root", str(ws_root), "resource", "exec", "--locks", "gpu0,cassowary,cassowary-gpu", "--exclusive", "--", sys.executable, "-c", script],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert r_excl.returncode == 0, r_excl.stderr

    r_pool = subprocess.run(
        [ps_bin, "--root", str(ws_root), "resource", "exec", "--locks", "gpu0,sparks:8", "--", sys.executable, "-c", script],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert r_pool.returncode == 0, r_pool.stderr

