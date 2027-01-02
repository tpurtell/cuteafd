"""PR 0 (#1719) regression tests for per-host two-pass Spark WIP distribution
with full exclusive member+companion locks (zero HOL-blocking of free Sparks).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
WIP = (ROOT / "wip.sh").read_text(encoding="utf-8")
HELPERS = WIP[WIP.index("# The seed Spark's lock:"):WIP.index("\n\ndocker info")]
DISTRIBUTE = WIP[WIP.index("wip_distribute_locks() {"):WIP.index("wip_build_selected_roles() {")]


def _peerswarm_bin() -> str | None:
    return os.environ.get("PEERSWARM_BIN") or shutil.which("peerswarm")


def _make_isolated_workspace(tmp_path: Path) -> tuple[Path, Path, dict[str, str]]:
    binary = _peerswarm_bin()
    if not binary:
        pytest.skip("peerswarm binary not available")
    ws_root = tmp_path / "ws"
    ws_root.mkdir(parents=True, exist_ok=True)
    raw_toml = (ROOT / "peerswarm.toml").read_text(encoding="utf-8")
    safe_toml = "\n".join(
        line for line in raw_toml.splitlines()
        if not line.lstrip().startswith(("coordinator_host", "ssh_host"))
    ) + "\n"
    (ws_root / "peerswarm.toml").write_text(safe_toml, encoding="utf-8")
    ps_state = tmp_path / "ps-state"
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir(parents=True, exist_ok=True)
    (stub_bin / "docker").write_text(
        '#!/usr/bin/env bash\nif [[ "${1:-}" == inspect ]]; then echo "false"; fi\nexit 0\n',
        encoding="utf-8",
    )
    (stub_bin / "docker").chmod(0o755)
    env = {
        **minimal_env(),
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
        "PEERSWARM_BIN": binary,
        "PEERSWARM_ROOT": str(ws_root),
        "PEERSWARM_STATE_DIR": str(ps_state),
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "REPO_ROOT": str(ROOT),
    }
    en = subprocess.run(
        [binary, "--root", str(ws_root), "resource", "pool-mode", "enable", "--by", "pytest"],
        env=env, capture_output=True, text=True, timeout=15,
    )
    if en.returncode != 0 and "unrecognized subcommand" in (en.stderr or "").lower():
        pytest.skip("installed peerswarm binary predates pool-mode")
    assert en.returncode == 0, en.stderr
    return ws_root, ps_state, env


@pytest.mark.parametrize(
    "hosts,expected_csv",
    [
        (["ostrich"], "ostrich"),
        (["dodo"], "dodo"),
        (["emu"], "emu"),
        (["kiwi"], "kiwi"),
        (["rhea"], "rhea"),
        (["moa"], "moa"),
        (["kakapo"], "kakapo,kakapo-gpu"),
        (["cassowary"], "cassowary,cassowary-gpu"),
        (["kakapo", "ostrich"], "kakapo,kakapo-gpu,ostrich"),
        (["cassowary", "kakapo"], "cassowary,cassowary-gpu,kakapo,kakapo-gpu"),
    ],
)
def test_wip_spark_full_lock_args_includes_companions_and_exclusive(hosts, expected_csv):
    """Dual-use Sparks (kakapo, cassowary) expand to member+companion locks with --exclusive;
    single-slot Sparks (ostrich..moa) emit concrete host + --exclusive."""
    host_args = " ".join(hosts)
    script = (
        "set -euo pipefail\n"
        f'repo_root={str(ROOT)!r}\n'
        'release_die() { echo "$*" >&2; exit 2; }\n'
        'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
        f'peerswarm_repo_root() {{ printf "%s\\n" {str(ROOT)!r}; }}\n'
        + HELPERS
        + f'\nwip_spark_full_lock_args {host_args}\n'
    )
    res = subprocess.run(["bash", "-c", script], env=minimal_env(), capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr
    assert res.stdout.splitlines() == ["--locks", expected_csv, "--exclusive"]


def test_two_pass_per_host_distribution_finishes_free_sparks_without_hol_blocking_busy_ostrich(tmp_path):
    """Pass 1 (--wait 0) immediately distributes to free dodo, emu, kiwi even while ostrich is
    busy; Pass 2 queues ONLY on ostrich with zero locks held on any other Spark, and stream
    fallback acquires seed + ONE target at a time."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "events.jsonl"
    busy_file = tmp_path / "busy-locks"
    busy_file.write_text("ostrich\n", encoding="utf-8")

    ps = bin_dir / "peerswarm"
    ps.write_text(r'''#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys
args = sys.argv[1:]
log = pathlib.Path(os.environ["EVENTS"])
busy_file = pathlib.Path(os.environ["BUSY_FILE"])
locks = args[args.index("--locks") + 1]
wait_val = args[args.index("--wait") + 1]
exclusive = "--exclusive" in args
busy = {t.strip() for t in busy_file.read_text(encoding="utf-8").splitlines() if t.strip()} if busy_file.exists() else set()
entry = {"locks": locks, "wait": wait_val, "exclusive": exclusive}
if any(tok in busy for tok in locks.split(",")):
    if wait_val == "0":
        entry["outcome"] = "busy-0"
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        sys.exit(75)
    # In Pass 2 (blocking wait), simulate ostrich becoming free.
    busy_file.write_text("", encoding="utf-8")
entry["outcome"] = "granted"
with log.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(entry) + "\n")
rc = subprocess.run(args[args.index("--") + 1:]).returncode
sys.exit(rc)
''', encoding="utf-8")
    ps.chmod(0o700)

    distributed_path = tmp_path / "distributed.txt"
    script = (
        "set -euo pipefail\n"
        f'repo_root={str(ROOT)!r}\n'
        'release_die() { echo "$*" >&2; exit 2; }\n'
        'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
        f'peerswarm_bin() {{ echo {str(ps)!r}; }}\n'
        f'peerswarm_repo_root() {{ printf "%s\\n" {str(ROOT)!r}; }}\n'
        + HELPERS + "\n" + DISTRIBUTE + f'''
wip_hosts=(ostrich dodo emu kiwi kakapo)
wip_target_hosts=(ostrich dodo emu kiwi kakapo)
seed_host=moa
wip_nest_staged=1
wip_from_slot_nest_source=0
WIP_INSTANCE=pr0-test
fake_nest_dist() {{
  printf '%s\\n' "$*" >>{str(distributed_path)!r}
}}
wip_run_distribute_under_locks fake_nest_dist 1048576 "PR0 nest dist"
'''
    )
    env = {
        **minimal_env(),
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "EVENTS": str(log_path),
        "BUSY_FILE": str(busy_file),
        "TMPDIR": str(tmp_path),
    }
    res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, (res.stdout, res.stderr)

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    # Pass 1 (--wait 0): ostrich is busy -> skipped; dodo, emu, kiwi, kakapo+kakapo-gpu all finish immediately!
    assert events == [
        {"locks": "ostrich", "wait": "0", "exclusive": True, "outcome": "busy-0"},
        {"locks": "dodo", "wait": "0", "exclusive": True, "outcome": "granted"},
        {"locks": "emu", "wait": "0", "exclusive": True, "outcome": "granted"},
        {"locks": "kiwi", "wait": "0", "exclusive": True, "outcome": "granted"},
        {"locks": "kakapo,kakapo-gpu", "wait": "0", "exclusive": True, "outcome": "granted"},
        # Pass 2 (--wait 14400): waits ONLY on ostrich!
        {"locks": "ostrich", "wait": "14400", "exclusive": True, "outcome": "granted"},
    ], events
    assert distributed_path.read_text(encoding="utf-8").splitlines() == [
        "dodo", "emu", "kiwi", "kakapo", "ostrich",
    ]


def test_stream_fallback_locks_seed_plus_one_target_at_a_time_with_companions(tmp_path):
    """When SparkNest is unavailable (stream fallback), wip_distribute_leased_seed acquires
    full exclusive locks on seed + ONE target at a time (never seed + all targets), finishing
    free targets in Pass 1 before waiting on busy targets in Pass 2."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log_path = tmp_path / "stream-events.jsonl"
    busy_file = tmp_path / "busy-locks"
    busy_file.write_text("ostrich\n", encoding="utf-8")

    ps = bin_dir / "peerswarm"
    ps.write_text(r'''#!/usr/bin/env python3
import json, os, pathlib, subprocess, sys
args = sys.argv[1:]
log = pathlib.Path(os.environ["EVENTS"])
busy_file = pathlib.Path(os.environ["BUSY_FILE"])
locks = args[args.index("--locks") + 1]
wait_val = args[args.index("--wait") + 1]
exclusive = "--exclusive" in args
busy = {t.strip() for t in busy_file.read_text(encoding="utf-8").splitlines() if t.strip()} if busy_file.exists() else set()
entry = {"locks": locks, "wait": wait_val, "exclusive": exclusive}
if any(tok in busy for tok in locks.split(",")):
    if wait_val == "0":
        entry["outcome"] = "busy-0"
        with log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")
        sys.exit(75)
    busy_file.write_text("", encoding="utf-8")
entry["outcome"] = "granted"
with log.open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(entry) + "\n")
rc = subprocess.run(args[args.index("--") + 1:]).returncode
sys.exit(rc)
''', encoding="utf-8")
    ps.chmod(0o700)

    distributed_path = tmp_path / "stream-dist.txt"
    script = (
        "set -euo pipefail\n"
        f'repo_root={str(ROOT)!r}\n'
        'release_die() { echo "$*" >&2; exit 2; }\n'
        'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
        f'peerswarm_bin() {{ echo {str(ps)!r}; }}\n'
        f'peerswarm_repo_root() {{ printf "%s\\n" {str(ROOT)!r}; }}\n'
        + HELPERS + "\n" + DISTRIBUTE + f'''
wip_hosts=(ostrich dodo cassowary)
wip_target_hosts=(ostrich dodo cassowary)
seed_host=kakapo
wip_nest_staged=0
wip_from_slot_nest_source=0
wip_seed_slot_bytes=1048576
WIP_INSTANCE=pr0-stream
wip_distribute_seed_child() {{
  printf '%s\\n' "$*" >>{str(distributed_path)!r}
}}
wip_distribute_leased_seed
'''
    )
    env = {
        **minimal_env(),
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "EVENTS": str(log_path),
        "BUSY_FILE": str(busy_file),
        "TMPDIR": str(tmp_path),
    }
    res = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=20)
    assert res.returncode == 0, (res.stdout, res.stderr)

    events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert events == [
        {"locks": "kakapo,kakapo-gpu,ostrich", "wait": "0", "exclusive": True, "outcome": "busy-0"},
        {"locks": "dodo,kakapo,kakapo-gpu", "wait": "0", "exclusive": True, "outcome": "granted"},
        {"locks": "cassowary,cassowary-gpu,kakapo,kakapo-gpu", "wait": "0", "exclusive": True, "outcome": "granted"},
        {"locks": "kakapo,kakapo-gpu,ostrich", "wait": "14400", "exclusive": True, "outcome": "granted"},
    ], events
    assert distributed_path.read_text(encoding="utf-8").splitlines() == ["dodo", "cassowary", "ostrich"]


def test_real_peerswarm_per_host_dist_does_not_hol_block_gpu1_sparks4_and_respects_kakapo_gpu(tmp_path):
    """Real peerswarm SQLite scheduler integration (#55337 -> #55340 & Codex #5943 I1):
    1. While a blocker holds `ostrich`, per-host distribution targeting `ostrich,dodo,emu,kiwi`
       finishes `dodo,emu,kiwi` immediately and queues ONLY on `ostrich`.
    2. While distribution is queued on `ostrich`, a serving ticket `--locks gpu:1,sparks:4`
       is IMMEDIATELY granted on 4 free Sparks (zero HOL-blocking!).
    3. Holding `kakapo-gpu` (or a 1/3 build slot on `kakapo`) blocks per-host distribution to
       `kakapo` (`--locks kakapo,kakapo-gpu --exclusive`), and once released distribution
       acquires all 3 slots `[0, 1, 2]` of `kakapo` plus `[0]` of `kakapo-gpu`.
    """
    ws_root, _, base_env = _make_isolated_workspace(tmp_path)
    ps_bin = base_env["PEERSWARM_BIN"]

    ostrich_ready = tmp_path / "ostrich.ready"
    ostrich_holder = subprocess.Popen(
        [ps_bin, "--root", str(ws_root), "resource", "hold",
         "--locks", "ostrich", "--exclusive", "--max-run", "120", "--stop-grace", "5",
         "--wait", "10", "--owner", "release-blocker", "--ready-file", str(ostrich_ready)],
        env=base_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    dist_proc = None
    try:
        deadline = time.monotonic() + 10
        while not ostrich_ready.exists() and time.monotonic() < deadline:
            assert ostrich_holder.poll() is None, ostrich_holder.stderr.read()
            time.sleep(0.05)
        assert ostrich_ready.exists(), "ostrich blocker failed to acquire"

        done_file = tmp_path / "done-hosts.txt"
        dist_script = (
            "set -euo pipefail\n"
            f'repo_root={str(ROOT)!r}\n'
            'release_die() { echo "$*" >&2; exit 2; }\n'
            'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
            f'peerswarm_bin() {{ echo {ps_bin!r}; }}\n'
            f'peerswarm_repo_root() {{ printf "%s\\n" {str(ws_root)!r}; }}\n'
            + HELPERS + "\n" + DISTRIBUTE + f'''
wip_hosts=(ostrich dodo emu kiwi)
wip_target_hosts=(ostrich dodo emu kiwi)
seed_host=moa
wip_nest_staged=1
wip_from_slot_nest_source=0
WIP_INSTANCE=pr0-live
CUTEAFD_WIP_DISTRIBUTE_WAIT_S=30
fake_extract() {{
  printf '%s\\n' "$1" >>{str(done_file)!r}
}}
wip_run_distribute_under_locks fake_extract 1048576 "live-dist"
'''
        )
        dist_proc = subprocess.Popen(
            ["bash", "-c", dist_script],
            env=base_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )

        # Wait for Pass 1 to finish dodo, emu, kiwi and Pass 2 to queue on ostrich.
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            assert dist_proc.poll() is None, (dist_proc.stdout.read(), dist_proc.stderr.read())
            done = done_file.read_text(encoding="utf-8").splitlines() if done_file.exists() else []
            if done == ["dodo", "emu", "kiwi"]:
                st = subprocess.run(
                    [ps_bin, "--root", str(ws_root), "--json", "resource", "status"],
                    env=base_env, capture_output=True, text=True, check=True,
                )
                ostrich_row = next(r for r in json.loads(st.stdout)["resources"] if r["name"] == "ostrich")
                if ostrich_row["queued"]:
                    break
            time.sleep(0.05)
        assert done_file.read_text(encoding="utf-8").splitlines() == ["dodo", "emu", "kiwi"]

        # While dist_proc is queued ONLY on ostrich, gpu:1,sparks:4 MUST grant immediately!
        serve_res = subprocess.run(
            [ps_bin, "--root", str(ws_root), "resource", "exec",
             "--locks", "gpu:1,sparks:4", "--wait", "2", "--max-run", "30",
             "--", "bash", "-c", 'printf "SERVE_GRANTED=%s\\n" "$PEERSWARM_SPARK_HOSTS"'],
            env=base_env, capture_output=True, text=True, timeout=15,
        )
        assert serve_res.returncode == 0, (serve_res.stdout, serve_res.stderr)
        assert "SERVE_GRANTED=" in serve_res.stdout
        granted_sparks = serve_res.stdout.strip().split("=", 1)[1].split(",")
        assert len(granted_sparks) == 4 and "ostrich" not in granted_sparks, granted_sparks

        # Release ostrich blocker -> dist_proc finishes ostrich and exits 0.
        ostrich_holder.terminate()
        ostrich_holder.wait(timeout=10)
        out, err = dist_proc.communicate(timeout=15)
        assert dist_proc.returncode == 0, (out, err)
        assert done_file.read_text(encoding="utf-8").splitlines() == ["dodo", "emu", "kiwi", "ostrich"]
    finally:
        for proc in (dist_proc, ostrich_holder):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)

    # Part 3: Verify dual-use companion lock exclusivity on kakapo (`kakapo,kakapo-gpu --exclusive`).
    for blocker_locks in ("kakapo-gpu", "kakapo"):
        blk_ready = tmp_path / f"blk-{blocker_locks}.ready"
        blk = subprocess.Popen(
            [ps_bin, "--root", str(ws_root), "resource", "hold",
             "--locks", blocker_locks, "--max-run", "60", "--stop-grace", "5",
             "--wait", "10", "--owner", f"blk-{blocker_locks}", "--ready-file", str(blk_ready)],
            env=base_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            deadline = time.monotonic() + 10
            while not blk_ready.exists() and time.monotonic() < deadline:
                assert blk.poll() is None, blk.stderr.read()
                time.sleep(0.05)
            assert blk_ready.exists()
            # Probe with --wait 0 via wip_spark_full_lock_args -> MUST return 75 (blocked)!
            probe = subprocess.run(
                ["bash", "-c",
                 f'set -euo pipefail\nrepo_root={str(ROOT)!r}\n'
                 'release_die() { echo "$*" >&2; exit 2; }\n'
                 'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
                 f'peerswarm_repo_root() {{ printf "%s\\n" {str(ws_root)!r}; }}\n'
                 + HELPERS
                 + f'\nmapfile -t lock_args < <(wip_spark_full_lock_args kakapo)\n'
                 + f'"{ps_bin}" --root "{ws_root}" resource exec "${{lock_args[@]}}" --wait 0 --max-run 30 -- true\n'],
                env=base_env, capture_output=True, text=True, timeout=15,
            )
            assert probe.returncode == 75, (blocker_locks, probe.returncode, probe.stdout, probe.stderr)
        finally:
            blk.terminate()
            blk.wait(timeout=10)

    # Once free, kakapo full lock acquires ALL 3 slots of kakapo AND slot 0 of kakapo-gpu.
    slot_probe = subprocess.run(
        ["bash", "-c",
         f'set -euo pipefail\nrepo_root={str(ROOT)!r}\n'
         'release_die() { echo "$*" >&2; exit 2; }\n'
         'release_is_lan_seed() { [[ "$1" == kakapo || "$1" == cassowary ]]; }\n'
         f'peerswarm_repo_root() {{ printf "%s\\n" {str(ws_root)!r}; }}\n'
         + HELPERS
         + f'\nmapfile -t lock_args < <(wip_spark_full_lock_args kakapo)\n'
         + f'"{ps_bin}" --root "{ws_root}" resource exec "${{lock_args[@]}}" --wait 5 --max-run 30 -- '
         + f'"{ps_bin}" --root "{ws_root}" --json resource status\n'],
        env=base_env, capture_output=True, text=True, timeout=15,
    )
    assert slot_probe.returncode == 0, slot_probe.stderr
    resources = {r["name"]: r for r in json.loads(slot_probe.stdout)["resources"]}
    assert resources["kakapo"]["held_slots"] == 3 and resources["kakapo"]["capacity"] == 3
    assert resources["kakapo-gpu"]["held_slots"] == 1 and resources["kakapo-gpu"]["capacity"] == 1


def test_roce_counted_seed_stages_to_sparknest_before_release_and_distributes_per_host(tmp_path):
    """RFC #1719 PR 0 (sec 2.3): wip_stage_expert_to_nest is generalized to ANY Spark seed
    (including counted RoCE seeds like `ostrich` or `rhea`), staging to SparkNest BEFORE
    releasing the seed Spark lease so per-host distribution unlocks the seed immediately."""
    spec_nest = (ROOT / "scripts/tests/test_wip_sparknest_staging.py").read_text(encoding="utf-8")
    assert "wip_stage_expert_to_nest" in spec_nest
    # Verify release_is_lan_seed guard is no longer gating wip_stage_expert_to_nest in wip.sh.
    stage_body = WIP[WIP.index("wip_stage_expert_to_nest() {"):WIP.index("\n# Distribute a SparkNest-staged")]
    assert "release_is_lan_seed" not in stage_body, stage_body
    assert "wip_require_lan_seed_lease" in stage_body, stage_body
    assert '[[ "$transfer_mode" != stream ]]' in stage_body, stage_body

