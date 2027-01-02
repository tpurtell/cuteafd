"""Contract tests for #1719 PR 1b Part 2 (--prefer & --pool-allow floating Spark builds)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

REPO = Path(__file__).resolve().parents[2]
BUILD_SH = REPO / "build.sh"
WIP_SH = REPO / "wip.sh"
BUILD_SUPERVISION_SH = REPO / "scripts" / "lib" / "build-supervision.sh"
SCHED_PY = REPO / "scripts" / "build" / "spark-seed-schedule.py"
PS_RESOURCE_PY = REPO / "scripts" / "hw" / "peerswarm_resource.py"
PEERSWARM_TOML = REPO / "peerswarm.toml"

ALL_8_SPARKS = ("ostrich", "dodo", "emu", "kiwi", "rhea", "moa", "kakapo", "cassowary")


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _extract_fn(text: str, name: str) -> str:
    marker = f"{name}() {{"
    start = text.index(marker)
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise AssertionError(f"unterminated function {name}")


def _write_config(path: Path, hosts: tuple[str, ...] = ALL_8_SPARKS) -> None:
    lines = [
        "MODEL_ID=deepseek-ai/DeepSeek-V4.1-Flash",
        "MODEL_REVISION=dba1be0a40aa45a94ad051997016db3960a90277",
        "COORDINATOR_DOCKER_INFERENCE=local/cuteafd-coordinator:v11-test",
        "SPARK_EXPERT_DOCKER_INFERENCE=local/cuteafd-spark-expert:v11-test",
        "COORDINATOR_DOCKER_DEV=local/cuteafd-dev:v11-test",
        "SPARK_EXPERT_DOCKER_DEV=local/cuteafd-spark-dev:v11-test",
    ]
    for idx, host in enumerate(hosts):
        lines.append(f"SPARK_{idx}_HOST={host}")
        lines.append(f"SPARK_{idx}_LANE_A=10.55.0.{idx + 1}")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_dry_run_stubs(bin_dir: Path, marker: Path) -> None:
    for tool in ("docker", "ssh", "rsync", "rdmasync", "git", "peerswarm"):
        p = bin_dir / tool
        p.write_text(f'#!/bin/sh\necho "{tool} $*" >>"{marker}"\nexit 99\n', encoding="utf-8")
        p.chmod(0o755)


def _meminfo(avail_gib: float, total_gib: float = 121.6) -> str:
    avail_kb = int(avail_gib * 1024 * 1024)
    total_kb = int(total_gib * 1024 * 1024)
    return (
        f"MemTotal:       {total_kb} kB\n"
        f"MemFree:        {avail_kb // 2} kB\n"
        f"MemAvailable:   {avail_kb} kB\n"
        "Buffers:          131072 kB\n"
        f"Cached:         {avail_kb // 2} kB\n"
        "Shmem:             65536 kB\n"
        "SwapTotal:             0 kB\n"
        "SwapFree:              0 kB\n"
    )


def _peerswarm_bin() -> str | None:
    ps = _load_module("ps_res_floating_1719", PS_RESOURCE_PY)
    try:
        binary = ps.peerswarm_bin()
    except (FileNotFoundError, RuntimeError):
        return None
    return binary if os.access(binary, os.X_OK) else None


def _make_isolated_peerswarm_ws(tmp_path: Path) -> tuple[str, Path, dict[str, str]]:
    binary = _peerswarm_bin()
    if not binary:
        pytest.skip("live peerswarm binary not available")
    ws_root = tmp_path / "ws"
    ws_root.mkdir(parents=True, exist_ok=True)
    raw_toml = PEERSWARM_TOML.read_text(encoding="utf-8")
    safe_toml = "\n".join(
        line
        for line in raw_toml.splitlines()
        if not line.lstrip().startswith(("coordinator_host", "ssh_host"))
    ) + "\n"
    (ws_root / "peerswarm.toml").write_text(safe_toml, encoding="utf-8")
    stub_bin = tmp_path / "stub-bin"
    stub_bin.mkdir(parents=True, exist_ok=True)
    (stub_bin / "docker").write_text(
        '#!/usr/bin/env bash\nif [[ "${1:-}" == inspect ]]; then echo "false"; fi\nexit 0\n',
        encoding="utf-8",
    )
    (stub_bin / "docker").chmod(0o755)
    env = {
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PEERSWARM_BIN": binary,
        "PEERSWARM_ROOT": str(ws_root),
        "PEERSWARM_STATE_DIR": str(tmp_path / "ps-state"),
    }
    en = subprocess.run(
        [binary, "--root", str(ws_root), "resource", "pool-mode", "enable", "--by", "pytest"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if en.returncode != 0 and "unrecognized subcommand" in (en.stderr or "").lower():
        pytest.skip("installed peerswarm binary predates pool-mode")
    assert en.returncode == 0, en.stderr
    help_out = subprocess.run(
        [binary, "resource", "hold", "--help"],
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if "--pool-allow" not in (help_out.stdout or ""):
        pytest.skip("installed peerswarm binary predates --pool-allow (PR 1b Part 1)")
    return binary, ws_root, env


def _spawn_hold(
    binary: str,
    ws_root: Path,
    env: dict[str, str],
    locks: str,
    ready_file: Path,
    *,
    prefer: str | None = None,
    pool_allow: str | None = None,
    exclusive: bool = False,
    wait: int = 10,
    owner: str = "pytest-holder",
) -> subprocess.Popen[str]:
    cmd = [
        binary,
        "--root",
        str(ws_root),
        "resource",
        "hold",
        "--locks",
        locks,
        "--wait",
        str(wait),
        "--owner",
        owner,
        "--ready-file",
        str(ready_file),
    ]
    if exclusive:
        cmd.append("--exclusive")
    if prefer:
        cmd.extend(["--prefer", prefer])
    if pool_allow:
        cmd.extend(["--pool-allow", pool_allow])
    return subprocess.Popen(
        cmd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _wait_for_ready(proc: subprocess.Popen[str], ready_file: Path, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while not (ready_file.exists() and ready_file.stat().st_size > 0):
        if proc.poll() is not None:
            raise AssertionError(
                f"holder exited early (rc={proc.returncode}): {proc.stderr.read() if proc.stderr else ''}"
            )
        assert time.monotonic() < deadline, f"timed out waiting for {ready_file}"
        time.sleep(0.05)
    return json.loads(ready_file.read_text(encoding="utf-8"))


def _stop_procs(*procs: subprocess.Popen[str] | None) -> None:
    for proc in procs:
        if proc is None:
            continue
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def test_resolve_release_schedule_defaults_overrides_and_fail_closed(tmp_path: Path):
    mod = _load_module("spark_seed_schedule_1719", SCHED_PY)

    # 1. Default unconstrained floating -> prefers kakapo,cassowary; no pool-allow.
    assert mod.resolve_release_schedule(peerswarm_toml=PEERSWARM_TOML) == (
        ["kakapo", "cassowary"],
        None,
    )

    # 2. --spark-hosts subsets narrow allowlist and filter default prefer cleanly.
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        spark_hosts_constrained=True,
        release_build_hosts_csv="ostrich,dodo",
    ) == ([], ["ostrich", "dodo"])

    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        spark_hosts_constrained=True,
        release_build_hosts_csv="ostrich,kakapo",
    ) == (["kakapo"], ["ostrich", "kakapo"])

    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        spark_hosts_constrained=True,
        release_build_hosts_csv="cassowary,kakapo",
    ) == (["kakapo", "cassowary"], ["cassowary", "kakapo"])

    # 3. Explicit --seed pins via single-member pool-allow and omits redundant default prefer.
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        seed_override="moa",
    ) == ([], ["moa"])
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        seed_override="kakapo",
    ) == ([], ["kakapo"])
    # Explicit prefer matching single allowed seed is accepted.
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        seed_override="kakapo",
        prefer_is_set=True,
        prefer_raw="kakapo",
    ) == (["kakapo"], ["kakapo"])

    # 4. Explicit CUTEAFD_RELEASE_SPARK_PREFER overrides or disables (--prefer omitted when "").
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        prefer_is_set=True,
        prefer_raw="rhea, rhea, moa",
    ) == (["rhea", "moa"], None)
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        prefer_is_set=True,
        prefer_raw="",
    ) == ([], None)

    # 5. Intersections across --spark-hosts, CUTEAFD_RELEASE_SPARK_POOL_ALLOW, and --seed.
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        spark_hosts_constrained=True,
        release_build_hosts_csv="ostrich,dodo,kakapo",
        pool_allow_env="kakapo,moa",
    ) == ([], ["kakapo"])
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        spark_hosts_constrained=True,
        release_build_hosts_csv="ostrich,kakapo,cassowary",
        pool_allow_env="cassowary,kakapo,moa",
    ) == (["kakapo", "cassowary"], ["kakapo", "cassowary"])
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        spark_hosts_constrained=True,
        release_build_hosts_csv="ostrich,dodo",
        seed_override="dodo",
    ) == ([], ["dodo"])

    # 6. Empty intersections fail closed.
    for kwargs in (
        dict(spark_hosts_constrained=True, release_build_hosts_csv="ostrich,dodo", seed_override="kakapo"),
        dict(spark_hosts_constrained=True, release_build_hosts_csv="ostrich,dodo", pool_allow_env="moa,rhea"),
        dict(seed_override="ostrich", pool_allow_env="moa,rhea"),
    ):
        with pytest.raises(ValueError, match="empty eligible Spark seed intersection"):
            mod.resolve_release_schedule(peerswarm_toml=PEERSWARM_TOML, **kwargs)

    # 7. Explicit prefer outside active allowlist fails closed.
    for kwargs in (
        dict(spark_hosts_constrained=True, release_build_hosts_csv="ostrich,dodo", prefer_is_set=True, prefer_raw="kakapo"),
        dict(spark_hosts_constrained=True, release_build_hosts_csv="ostrich,kakapo", prefer_is_set=True, prefer_raw="moa,kakapo"),
        dict(seed_override="kakapo", prefer_is_set=True, prefer_raw="cassowary"),
    ):
        with pytest.raises(ValueError, match="outside --pool-allow"):
            mod.resolve_release_schedule(peerswarm_toml=PEERSWARM_TOML, **kwargs)

    # 8. Malformed / unknown / leading-hyphen values fail closed.
    for bad_seed in ("bogus", "maxq", "kakapo-gpu", "ostrich,dodo", "   ", "-bad"):
        with pytest.raises(ValueError):
            mod.resolve_release_schedule(peerswarm_toml=PEERSWARM_TOML, seed_override=bad_seed)
    for bad_prefer in ("kakapo,", ",kakapo", "kakapo,,cassowary", "   ", "-bad", "maxq", "kakapo-gpu"):
        with pytest.raises(ValueError):
            mod.resolve_release_schedule(
                peerswarm_toml=PEERSWARM_TOML,
                prefer_is_set=True,
                prefer_raw=bad_prefer,
            )
    for bad_allow in ("ostrich,", ",ostrich", "ostrich,,dodo", "   ", "-bad", "maxq", "kakapo-gpu"):
        with pytest.raises(ValueError):
            mod.resolve_release_schedule(peerswarm_toml=PEERSWARM_TOML, pool_allow_env=bad_allow)
    with pytest.raises(ValueError, match="unknown Spark pool member"):
        mod.resolve_release_schedule(
            peerswarm_toml=PEERSWARM_TOML,
            spark_hosts_constrained=True,
            release_build_hosts_csv="spark-0.example",
        )

    # 9. Minimal peerswarm.toml without kakapo/cassowary filters default prefer cleanly,
    #    while rejecting explicit kakapo fail-closed.
    small_toml = tmp_path / "small.toml"
    small_toml.write_text(
        '[resources.pools.sparks]\nallocatable = true\nmembers = ["emu", "kiwi"]\n',
        encoding="utf-8",
    )
    assert mod.resolve_release_schedule(peerswarm_toml=small_toml) == ([], None)
    with pytest.raises(ValueError, match="unknown Spark pool member"):
        mod.resolve_release_schedule(
            peerswarm_toml=small_toml,
            prefer_is_set=True,
            prefer_raw="kakapo",
        )

    # 10. resolve_wip_prefer validates opt-in CUTEAFD_WIP_SPARK_PREFER.
    assert mod.resolve_wip_prefer("", peerswarm_toml=PEERSWARM_TOML) == []
    assert mod.resolve_wip_prefer("kakapo, cassowary, kakapo", peerswarm_toml=PEERSWARM_TOML) == [
        "kakapo",
        "cassowary",
    ]
    for bad_wip in ("bogus", "maxq", "kakapo,", "   ", "-bad"):
        with pytest.raises(ValueError):
            mod.resolve_wip_prefer(bad_wip, peerswarm_toml=PEERSWARM_TOML)


def test_build_sh_dry_run_prefer_and_pool_allow_matrix(tmp_path: Path):
    cfg = tmp_path / "cuteafd.config"
    _write_config(cfg, ALL_8_SPARKS)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    marker = tmp_path / "calls.log"
    _write_dry_run_stubs(bin_dir, marker)

    base_env = {
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "HOME": str(tmp_path),
        "CUTEAFD_CACHE_ROOT": str(tmp_path / "cache"),
    }

    def _run(cli_args: list[str], extra_env: dict[str, str] | None = None):
        env = {**base_env, **(extra_env or {})}
        return subprocess.run(
            ["bash", str(BUILD_SH), "--config", str(cfg), "--scope", "v41-flash-1214-min", *cli_args, "--dry-run"],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )

    # 1. Default floating: --prefer kakapo,cassowary, no --pool-allow.
    r_def = _run([])
    assert r_def.returncode == 0, r_def.stderr
    assert "seed host: sparks:1 (assigned at grant)" in r_def.stdout
    assert "seed preference: kakapo,cassowary" in r_def.stdout
    assert "seed allowlist:" not in r_def.stdout
    assert "release-build,export-mem,build,sparks:1 --prefer kakapo,cassowary (" in r_def.stdout

    # 2. --spark-hosts ostrich,dodo -> --pool-allow sparks=ostrich,dodo, no --prefer.
    r_sub = _run(["--spark-hosts", "ostrich,dodo"])
    assert r_sub.returncode == 0, r_sub.stderr
    assert "seed allowlist: sparks=ostrich,dodo" in r_sub.stdout
    assert "seed preference:" not in r_sub.stdout
    assert "release-build,export-mem,build,sparks:1 --pool-allow sparks=ostrich,dodo (" in r_sub.stdout

    # 3. --spark-hosts ostrich,kakapo -> filtered default --prefer kakapo + --pool-allow sparks=ostrich,kakapo.
    r_mix = _run(["--spark-hosts", "ostrich,kakapo"])
    assert r_mix.returncode == 0, r_mix.stderr
    assert "seed preference: kakapo" in r_mix.stdout
    assert "seed allowlist: sparks=ostrich,kakapo" in r_mix.stdout
    assert "release-build,export-mem,build,sparks:1 --prefer kakapo --pool-allow sparks=ostrich,kakapo (" in r_mix.stdout

    # 4. --seed moa overrides CUTEAFD_RELEASE_SEED_HOST=kakapo and pins via --pool-allow sparks=moa.
    r_seed = _run(["--seed", "moa"], {"CUTEAFD_RELEASE_SEED_HOST": "kakapo"})
    assert r_seed.returncode == 0, r_seed.stderr
    assert "seed host: sparks:1 (assigned at grant; pinned to moa)" in r_seed.stdout
    assert "seed allowlist: sparks=moa" in r_seed.stdout
    assert "seed preference:" not in r_seed.stdout
    assert "release-build,export-mem,build,sparks:1 --pool-allow sparks=moa (" in r_seed.stdout

    # 5. Explicit empty CUTEAFD_RELEASE_SPARK_PREFER="" disables --prefer.
    r_nopref = _run([], {"CUTEAFD_RELEASE_SPARK_PREFER": ""})
    assert r_nopref.returncode == 0, r_nopref.stderr
    assert "seed preference:" not in r_nopref.stdout
    assert "release-build,export-mem,build,sparks:1 (waited up to" in r_nopref.stdout

    # 6. Explicit CUTEAFD_RELEASE_SPARK_PREFER=rhea,moa overrides default.
    r_pref = _run([], {"CUTEAFD_RELEASE_SPARK_PREFER": "rhea,moa"})
    assert r_pref.returncode == 0, r_pref.stderr
    assert "seed preference: rhea,moa" in r_pref.stdout
    assert "release-build,export-mem,build,sparks:1 --prefer rhea,moa (" in r_pref.stdout

    # 7. Fail-closed rejections: empty intersection, prefer outside allowlist, leading-hyphen values.
    for cli_args, extra_env, expected_err in (
        (["--spark-hosts", "ostrich,dodo", "--seed", "kakapo"], {}, "empty eligible Spark seed intersection"),
        (["--spark-hosts", "ostrich,dodo"], {"CUTEAFD_RELEASE_SPARK_POOL_ALLOW": "moa,rhea"}, "empty eligible Spark seed intersection"),
        (["--spark-hosts", "ostrich,dodo"], {"CUTEAFD_RELEASE_SPARK_PREFER": "kakapo"}, "outside --pool-allow"),
        (["--seed", "-bad"], {}, "invalid --seed"),
        ([], {"CUTEAFD_RELEASE_SPARK_PREFER": "-bad"}, "invalid host name"),
        (["--seed", "bogus"], {}, "unknown --seed"),
    ):
        bad = _run(cli_args, extra_env)
        assert bad.returncode == 2, (cli_args, extra_env, bad.stdout, bad.stderr)
        assert expected_err in bad.stderr, (cli_args, extra_env, bad.stderr)
        assert "Build dry-run passed" not in bad.stdout

    assert not marker.exists(), f"dry-run invoked external tool(s): {marker.read_text()}"


def test_build_sh_hold_argv_and_grant_allowlist_enforcement(tmp_path: Path):
    cfg = tmp_path / "cuteafd.config"
    _write_config(cfg, ALL_8_SPARKS)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "git").write_text(
        '#!/bin/sh\ncase "$*" in *rev-parse*) echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ;; *) exit 0 ;; esac\n',
        encoding="utf-8",
    )
    (bin_dir / "git").chmod(0o755)
    for tool in ("docker", "ssh", "rsync", "rdmasync"):
        p = bin_dir / tool
        p.write_text(f'#!/bin/sh\necho "{tool} $*" >>"$CALLS_LOG"\nexit 99\n', encoding="utf-8")
        p.chmod(0o755)

    def _run_hold_case(name: str, cli_args: list[str], extra_env: dict[str, str], grant: dict | None):
        calls = tmp_path / f"calls-{name}.log"
        argv_log = tmp_path / f"argv-{name}.jsonl"
        ps_stub = bin_dir / "peerswarm"
        if grant is None:
            ps_body = f"""#!/usr/bin/env python3
import json, pathlib, sys
with pathlib.Path({str(argv_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(sys.argv[1:]) + "\\n")
sys.exit(75)
"""
        else:
            grant_json = json.dumps(grant)
            ps_body = f"""#!/usr/bin/env python3
import json, pathlib, signal, sys, time
args = sys.argv[1:]
with pathlib.Path({str(argv_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if "hold" in args:
    ready = pathlib.Path(args[args.index("--ready-file") + 1])
    ready.write_text({grant_json!r} + "\\n", encoding="utf-8")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        time.sleep(0.05)
sys.exit(0)
"""
        ps_stub.write_text(ps_body, encoding="utf-8")
        ps_stub.chmod(0o755)
        env = {
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "CUTEAFD_CACHE_ROOT": str(tmp_path / "cache"),
            "PEERSWARM_BIN": str(ps_stub),
            "CALLS_LOG": str(calls),
            **extra_env,
        }
        res = subprocess.run(
            ["bash", str(BUILD_SH), "--config", str(cfg), "--scope", "v41-flash-1214-min", *cli_args],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        argvs = [json.loads(line) for line in argv_log.read_text(encoding="utf-8").splitlines()]
        call_lines = calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []
        return res, argvs, call_lines

    # 1. Default floating passes --prefer kakapo,cassowary (no --pool-allow, no --exclusive); exit-75 runs zero SSH.
    res1, argvs1, calls1 = _run_hold_case("default", [], {}, None)
    assert res1.returncode != 0
    assert argvs1[0][argvs1[0].index("--locks") + 1] == "release-build,export-mem,build,sparks:1"
    assert argvs1[0][argvs1[0].index("--prefer") + 1] == "kakapo,cassowary"
    assert "--pool-allow" not in argvs1[0]
    assert "--exclusive" not in argvs1[0]
    assert not any(line.startswith("ssh ") for line in calls1), calls1

    # 2. --spark-hosts ostrich,dodo passes --pool-allow sparks=ostrich,dodo and omits --prefer.
    res2, argvs2, calls2 = _run_hold_case("subset", ["--spark-hosts", "ostrich,dodo"], {}, None)
    assert res2.returncode != 0
    assert argvs2[0][argvs2[0].index("--pool-allow") + 1] == "sparks=ostrich,dodo"
    assert "--prefer" not in argvs2[0]
    assert not any(line.startswith("ssh ") for line in calls2), calls2

    # 3. --spark-hosts ostrich,kakapo passes BOTH --prefer kakapo and --pool-allow sparks=ostrich,kakapo.
    res3, argvs3, calls3 = _run_hold_case("mix", ["--spark-hosts", "ostrich,kakapo"], {}, None)
    assert res3.returncode != 0
    assert argvs3[0][argvs3[0].index("--prefer") + 1] == "kakapo"
    assert argvs3[0][argvs3[0].index("--pool-allow") + 1] == "sparks=ostrich,kakapo"
    assert not any(line.startswith("ssh ") for line in calls3), calls3

    # 4. --seed ostrich passes --pool-allow sparks=ostrich and omits --prefer.
    res4, argvs4, calls4 = _run_hold_case("seed", ["--seed", "ostrich"], {}, None)
    assert res4.returncode != 0
    assert argvs4[0][argvs4[0].index("--pool-allow") + 1] == "sparks=ostrich"
    assert "--prefer" not in argvs4[0]
    assert not any(line.startswith("ssh ") for line in calls4), calls4

    # 5. Stale/buggy scheduler returning kakapo despite --pool-allow sparks=ostrich,dodo fails closed with zero SSH!
    bad_grant = {
        "ticket_seq": 313,
        "borrowed": False,
        "env": {"PEERSWARM_SPARK_HOSTS": "kakapo"},
        "granted_locks": ["release-build", "export-mem", "build", "kakapo", "kakapo-gpu"],
        "slots": {
            "release-build": [0],
            "export-mem": [0],
            "build": [0],
            "kakapo": [0, 1, 2],
            "kakapo-gpu": [0],
        },
    }
    res5, _argvs5, calls5 = _run_hold_case("bad-allow", ["--spark-hosts", "ostrich,dodo"], {}, bad_grant)
    assert res5.returncode != 0
    assert "outside requested --pool-allow sparks=ostrich,dodo" in res5.stderr
    assert not any(line.startswith("ssh ") for line in calls5), calls5
    assert not any(line.startswith("docker ") for line in calls5), calls5


@pytest.mark.parametrize("granted_seed", ["moa", "ostrich"])
def test_build_sh_granted_fallback_seed_memory_guard_and_clean_teardown(tmp_path: Path, granted_seed: str):
    """When kakapo/cassowary are busy and the grant falls back to moa or ostrich:
    1. MemAvailable < 32 GiB check runs strictly against the *granted* seed host (not kakapo).
    2. Failing the < 32 GiB guard tears down cleanly under parent-serialized drop for the
       dynamically granted seed (no unbound variable, no `/.cuteafd-release` SSH error)."""
    cfg = tmp_path / "cuteafd.config"
    _write_config(cfg, ALL_8_SPARKS)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh_log = tmp_path / "ssh.log"
    ps_log = tmp_path / "ps.jsonl"
    status_file = tmp_path / "status.json"

    status_file.write_text(
        json.dumps(
            {
                "resources": [
                    {"name": granted_seed, "capacity": 1, "holders": [{"seq": 412, "slots": [0]}]},
                ]
            }
        ),
        encoding="utf-8",
    )
    grant = {
        "ticket_seq": 412,
        "borrowed": False,
        "env": {"PEERSWARM_SPARK_HOSTS": granted_seed},
        "granted_locks": ["release-build", "export-mem", "build", granted_seed],
        "slots": {
            "release-build": [0],
            "export-mem": [0],
            "build": [0],
            granted_seed: [0],
        },
    }

    ps_stub = bin_dir / "peerswarm"
    ps_stub.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, signal, sys, time
args = sys.argv[1:]
with pathlib.Path({str(ps_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if "hold" in args:
    ready = pathlib.Path(args[args.index("--ready-file") + 1])
    ready.write_text({json.dumps(grant)!r} + "\\n", encoding="utf-8")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    while True:
        time.sleep(0.05)
elif "status" in args:
    print(pathlib.Path({str(status_file)!r}).read_text(encoding="utf-8"))
elif "drop" in args:
    print('{{"ok": true}}')
else:
    sys.exit(0)
""",
        encoding="utf-8",
    )
    ps_stub.chmod(0o755)

    # Stub docker info / image rm so we pass local Docker check and reach Spark seed memory check.
    (bin_dir / "docker").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (bin_dir / "docker").chmod(0o755)

    low_mem = _meminfo(31.5)
    high_mem = _meminfo(110.0)
    (bin_dir / "ssh").write_text(
        f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >>"{ssh_log}"
host=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -o|-F) shift 2 ;;
    -*) shift ;;
    *) host="$1"; shift; break ;;
  esac
done
cmd="$*"
if [[ "$cmd" == *"cat /proc/meminfo"* ]]; then
  if [[ "$host" == "{granted_seed}" ]]; then
    cat <<'MEMLOW'
{low_mem}MEMLOW
  else
    cat <<'MEMHIGH'
{high_mem}MEMHIGH
  fi
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    (bin_dir / "ssh").chmod(0o755)

    # Use real git so submodule/source checks against the real repo succeed cleanly;
    # only intercept nothing else except docker/ssh/peerswarm.
    res = subprocess.run(
        ["bash", str(BUILD_SH), "--config", str(cfg), "--scope", "v41-flash-1214-min"],
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "CUTEAFD_CACHE_ROOT": str(tmp_path / "cache"),
            "PEERSWARM_BIN": str(ps_stub),
        },
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert res.returncode == 2, (res.stdout, res.stderr)
    assert f"memory check failed on granted seed host {granted_seed}" in res.stderr
    assert "32.00GiB fail-closed floor" in res.stderr
    assert "unbound variable" not in res.stderr

    ssh_lines = ssh_log.read_text(encoding="utf-8").splitlines()
    assert ssh_lines, "expected SSH calls against granted seed host"
    assert all(granted_seed in line and "kakapo" not in line for line in ssh_lines), ssh_lines
    assert any("cat /proc/meminfo" in line for line in ssh_lines), ssh_lines
    assert not any(".cuteafd-release" in line for line in ssh_lines), ssh_lines

    ps_calls = [json.loads(line) for line in ps_log.read_text(encoding="utf-8").splitlines()]
    hold_call = next(c for c in ps_calls if "hold" in c)
    assert hold_call[hold_call.index("--prefer") + 1] == "kakapo,cassowary"
    drop_calls = [c for c in ps_calls if "drop" in c]
    assert any(c[c.index("--locks") + 1] == granted_seed for c in drop_calls), drop_calls
    assert not any("kakapo" in c[c.index("--locks") + 1] for c in drop_calls), drop_calls
    assert any(c[c.index("--locks") + 1] == "build,export-mem" for c in drop_calls), drop_calls


@pytest.mark.parametrize(
    "release_hosts,granted_seed,expected_seed_serves,expected_dist_targets",
    [
        (
            ALL_8_SPARKS,
            "kakapo",
            1,
            ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa", "cassowary"],
        ),
        (
            ALL_8_SPARKS,
            "cassowary",
            1,
            ["ostrich", "dodo", "emu", "kiwi", "rhea", "moa", "kakapo"],
        ),
        (
            ALL_8_SPARKS,
            "moa",
            1,
            ["ostrich", "dodo", "emu", "kiwi", "rhea", "kakapo", "cassowary"],
        ),
        (
            ALL_8_SPARKS,
            "ostrich",
            1,
            ["dodo", "emu", "kiwi", "rhea", "moa", "kakapo", "cassowary"],
        ),
        (
            ("ostrich", "dodo", "emu", "kiwi"),
            "kakapo",
            0,
            ["ostrich", "dodo", "emu", "kiwi"],
        ),
    ],
)
def test_build_sh_dynamic_seed_drives_drop_distribution_and_cancel_teardown(
    tmp_path: Path,
    release_hosts: tuple[str, ...],
    granted_seed: str,
    expected_seed_serves: int,
    expected_dist_targets: list[str],
):
    """Any granted Spark drives resource drop, two-pass per-host distribution (skipping self,
    never omitting kakapo/cassowary when another host won), and parent-serialized cancel teardown."""
    build_text = BUILD_SH.read_text(encoding="utf-8")
    fns = "\n".join(
        _extract_fn(build_text, name)
        for name in (
            "release_spark_lock_tokens",
            "release_spark_full_lock_csv",
            "release_record_touched_host",
            "release_remove_touched_host",
            "release_load_staged_archive_marker",
            "release_cleanup_staged_archive",
            "release_verify_seed_lease_held",
            "release_cancel_remote_build",
            "release_drop_locks",
            "release_pending_cleanup",
            "release_phase5_report_state",
            "release_run_per_host_exclusive",
        )
    )
    ps_log = tmp_path / "ps.jsonl"
    status_file = tmp_path / "status.json"
    is_dual = granted_seed in ("kakapo", "cassowary")
    seed_resources = [
        {
            "name": granted_seed,
            "capacity": 3 if is_dual else 1,
            "holders": [{"seq": 505, "slots": [0, 1, 2] if is_dual else [0]}],
        }
    ]
    if is_dual:
        seed_resources.append(
            {"name": f"{granted_seed}-gpu", "capacity": 1, "holders": [{"seq": 505, "slots": [0]}]}
        )
    status_file.write_text(json.dumps({"resources": seed_resources}), encoding="utf-8")

    ps_stub = tmp_path / "peerswarm"
    ps_stub.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
with pathlib.Path({str(ps_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if "status" in args:
    print(pathlib.Path({str(status_file)!r}).read_text(encoding="utf-8"))
elif "drop" in args:
    # Mark seed reassigned after drop so any post-drop cancel SSH would fail closed.
    if args[args.index("--locks") + 1] == {granted_seed!r}:
        pathlib.Path({str(status_file)!r}).write_text(
            json.dumps({{"resources": [{{"name": {granted_seed!r}, "capacity": {3 if is_dual else 1}, "holders": [{{"seq": 9999, "slots": {([0, 1, 2] if is_dual else [0])}}}]}}]}}),
            encoding="utf-8",
        )
    print('{{"ok": true}}')
else:
    sys.exit(0)
""",
        encoding="utf-8",
    )
    ps_stub.chmod(0o755)

    lock_dir = tmp_path / "lock"
    lock_dir.mkdir()
    (lock_dir / "granted.json").write_text('{"ticket_seq": 505}\n', encoding="utf-8")
    log_dir = tmp_path / "legs"
    log_dir.mkdir()

    # 1. Normal completion path: parent drops dynamic $seed_host, then Phase 5 loads dist_targets.
    hosts_bash = " ".join(release_hosts)
    script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_die() {{ echo "$*" >&2; exit 2; }}
release_peerswarm_bin="{ps_stub}"
release_build_lock_dir="{lock_dir}"
release_build_lock_pid=""
release_build_granted=1
release_build_ticket_seq=505
release_build_borrowed=0
release_preserve_pending=0
release_dist_lock_timeout=600
export_mem_lease_active=1
export_mem_drop_deferred=0
build_lease_active=1
seed_lease_active=1
seed_host="{granted_seed}"
RELEASE_BUILD_HOSTS=({hosts_bash})
seed_serves=0
dist_targets=()
for host in "${{RELEASE_BUILD_HOSTS[@]}}"; do
  if [[ "$host" == "$seed_host" ]]; then
    seed_serves=1
  else
    dist_targets+=("$host")
  fi
done
echo "SEED_SERVES=$seed_serves"
echo "DIST_TARGETS=${{dist_targets[*]}}"
touched_dist_hosts=()
release_staged_mode=sparknest
release_staged_archive=/mnt/sparknest/build-cache/release-stage/v11-505.tar.zst
release_staged_partial=""
release_leg_log_dir="{log_dir}"
release_host_op_script=/bin/true
repo_root="{REPO}"
COORDINATOR_DOCKER_INFERENCE=coord:pending-505
complete_coordinator_image=coord:v11
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending-505
complete_spark_image=spark:v11
engine_commit=aaa
release_version=v11
sparkinfer_commit=bbb
source_manifest_sha256=""
spark_tp_roles="tp2;tp3"
export_container=exp-505
remote_dir=/remote
release_ssh_opts=(-o BatchMode=yes)
{fns}
seed_lock_tokens_csv="$(release_spark_full_lock_csv "$seed_host")"
on_complete() {{
  if [[ "$1" == spark && "$2" == 0 ]]; then
    release_drop_locks --container "$export_container-expert" -- "$seed_host"
  fi
}}
leg_spark() {{ :; }}
leg_coord() {{ :; }}
cancel_coord() {{ :; }}
BUILD_SUPERVISE_ON_COMPLETE=on_complete \
build_supervise "release build" "{log_dir}" 0 coord leg_coord cancel_coord coord.log spark leg_spark release_cancel_remote_build spark.log
release_run_per_host_exclusive load 600 release-build-dist "${{dist_targets[@]}}"
"""
    res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=30)
    assert res.returncode == 0, res.stdout + "\n" + res.stderr
    assert f"SEED_SERVES={expected_seed_serves}" in res.stdout
    assert f"DIST_TARGETS={' '.join(expected_dist_targets)}" in res.stdout

    calls = [json.loads(line) for line in ps_log.read_text(encoding="utf-8").splitlines()]
    drop_calls = [c for c in calls if "drop" in c]
    assert len(drop_calls) == 1
    assert drop_calls[0][drop_calls[0].index("--locks") + 1] == granted_seed
    exec_calls = [c for c in calls if "exec" in c]
    expected_exec_locks = [
        f"{h},{h}-gpu" if h in ("kakapo", "cassowary") else h
        for h in expected_dist_targets
    ]
    actual_exec_locks = [c[c.index("--locks") + 1] for c in exec_calls]
    assert actual_exec_locks == expected_exec_locks
    assert all("--exclusive" in c for c in exec_calls)
    # Never self-distributes onto granted seed!
    assert granted_seed not in [tok for csv in actual_exec_locks for tok in csv.split(",")]

    # 2. Cancel/error teardown under parent-serialized supervision: coord fails while spark
    #    has already dropped and been reassigned -> zero unleased SSH to the reassigned seed!
    cancel_ssh_log = tmp_path / "cancel-ssh.log"
    cancel_bin = tmp_path / "cancel-bin"
    cancel_bin.mkdir()
    (cancel_bin / "ssh").write_text(f'#!/bin/sh\necho "ssh $*" >>"{cancel_ssh_log}"\n', encoding="utf-8")
    (cancel_bin / "ssh").chmod(0o755)
    (cancel_bin / "docker").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (cancel_bin / "docker").chmod(0o755)
    status_file.write_text(json.dumps({"resources": seed_resources}), encoding="utf-8")
    cancel_ps_log = tmp_path / "cancel-ps.jsonl"
    cancel_ps = tmp_path / "cancel-peerswarm"
    cancel_ps.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
with pathlib.Path({str(cancel_ps_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(json.dumps(args) + "\\n")
if "status" in args:
    print(pathlib.Path({str(status_file)!r}).read_text(encoding="utf-8"))
elif "drop" in args:
    if args[args.index("--locks") + 1] == {granted_seed!r}:
        pathlib.Path({str(status_file)!r}).write_text(
            json.dumps({{"resources": [{{"name": {granted_seed!r}, "capacity": {3 if is_dual else 1}, "holders": [{{"seq": 9999, "slots": {([0, 1, 2] if is_dual else [0])}}}]}}]}}),
            encoding="utf-8",
        )
    print('{{"ok": true}}')
else:
    sys.exit(0)
""",
        encoding="utf-8",
    )
    cancel_ps.chmod(0o755)
    cancel_log_dir = tmp_path / "cancel-legs"
    cancel_log_dir.mkdir()
    cancel_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_die() {{ echo "$*" >&2; exit 2; }}
release_peerswarm_bin="{cancel_ps}"
release_build_lock_dir="{lock_dir}"
release_build_lock_pid=""
release_build_granted=1
release_build_ticket_seq=505
release_build_borrowed=0
release_preserve_pending=0
export_mem_lease_active=1
export_mem_drop_deferred=0
build_lease_active=1
seed_lease_active=1
seed_host="{granted_seed}"
touched_dist_hosts=()
release_staged_mode=""
release_staged_archive=""
release_staged_partial=""
release_leg_log_dir="{cancel_log_dir}"
release_ssh_opts=(-o BatchMode=yes)
export_container=exp-505
remote_dir=/remote
COORDINATOR_DOCKER_INFERENCE=coord:pending-505
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending-505
{fns}
seed_lock_tokens_csv="$(release_spark_full_lock_csv "$seed_host")"
trap release_pending_cleanup EXIT
on_complete() {{
  if [[ "$1" == spark && "$2" == 0 ]]; then
    release_drop_locks --container "$export_container-expert" -- "$seed_host"
  fi
}}
cancel_coord() {{ :; }}
leg_spark() {{ sleep 0.2; }}
leg_coord() {{ sleep 0.8; exit 9; }}
BUILD_SUPERVISE_ON_COMPLETE=on_complete \
build_supervise "release build" "{cancel_log_dir}" 0 coord leg_coord cancel_coord coord.log spark leg_spark release_cancel_remote_build spark.log
"""
    cancel_res = subprocess.run(
        ["bash", "-c", cancel_script],
        env={"PATH": f"{cancel_bin}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert cancel_res.returncode != 0
    assert not cancel_ssh_log.exists(), f"unexpected SSH to reassigned seed {granted_seed}: {cancel_ssh_log.read_text()}"
    cancel_calls = [json.loads(line) for line in cancel_ps_log.read_text(encoding="utf-8").splitlines()]
    cancel_drops = [c for c in cancel_calls if "drop" in c]
    assert any(c[c.index("--locks") + 1] == granted_seed for c in cancel_drops), cancel_drops
    assert any(c[c.index("--locks") + 1] == "build,export-mem" for c in cancel_drops), cancel_drops


def test_real_peerswarm_v34_prefer_pool_allow_fallback_and_drop(tmp_path: Path):
    """End-to-end with the live peerswarm v34 binary in an isolated tmp_path workspace
    (zero SSH, zero Docker, zero live hardware locks):
    - Default floating (--prefer kakapo,cassowary): kakapo -> cassowary -> moa fallback
      + release_parse_grant_json verification + peerswarm resource drop on moa.
    - --spark-hosts ostrich,dodo (--pool-allow sparks=ostrich,dodo): stays strictly inside
      {ostrich,dodo} and exits 75 when both are busy (never escapes to kakapo/moa).
    - --spark-hosts ostrich,kakapo (--prefer kakapo --pool-allow sparks=ostrich,kakapo):
      prefers kakapo, falls back to ostrich when kakapo is held.
    - --seed ostrich (--pool-allow sparks=ostrich): pins ostrich even when all else is free."""
    binary, ws_root, env = _make_isolated_peerswarm_ws(tmp_path)
    build_text = BUILD_SH.read_text(encoding="utf-8")
    parse_fn = _extract_fn(build_text, "release_parse_grant_json")
    sched_mod = _load_module("sched_live_1719", SCHED_PY)

    def _verify_grant_with_build_sh(ready_file: Path, allowed_csv: str = "") -> tuple[int, str]:
        p = subprocess.run(
            [
                "bash",
                "-euo",
                "pipefail",
                "-c",
                f'{parse_fn}\nrelease_parse_grant_json "$1" "$2" "$3"',
                "_",
                str(ready_file),
                str(ws_root / "peerswarm.toml"),
                allowed_csv,
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        seq_s, borrowed_s, seed = p.stdout.strip().split("\t")
        assert borrowed_s == "0"
        return int(seq_s), seed

    # --- Case 1: Default floating (--prefer kakapo,cassowary) ---
    prefer_def, allow_def = sched_mod.resolve_release_schedule(peerswarm_toml=ws_root / "peerswarm.toml")
    assert prefer_def == ["kakapo", "cassowary"] and allow_def is None

    # 1a. All 8 Sparks free -> kakapo wins!
    r1a = tmp_path / "r1a.json"
    p1a = _spawn_hold(binary, ws_root, env, "release-build,export-mem,build,sparks:1", r1a, prefer=",".join(prefer_def))
    try:
        _wait_for_ready(p1a, r1a)
        _seq1a, seed1a = _verify_grant_with_build_sh(r1a)
        assert seed1a == "kakapo"
    finally:
        _stop_procs(p1a)

    # 1b. kakapo busy -> cassowary wins!
    rk_busy = tmp_path / "k_busy.json"
    pk_busy = _spawn_hold(binary, ws_root, env, "kakapo,kakapo-gpu", rk_busy, exclusive=True, owner="busy-kakapo")
    p1b = None
    try:
        _wait_for_ready(pk_busy, rk_busy)
        r1b = tmp_path / "r1b.json"
        p1b = _spawn_hold(binary, ws_root, env, "release-build,export-mem,build,sparks:1", r1b, prefer=",".join(prefer_def))
        _wait_for_ready(p1b, r1b)
        _seq1b, seed1b = _verify_grant_with_build_sh(r1b)
        assert seed1b == "cassowary"
    finally:
        _stop_procs(p1b)

    # 1c. kakapo AND cassowary busy -> falls back to moa; resource drop moa frees moa while release-build stays held!
    rc_busy = tmp_path / "c_busy.json"
    pc_busy = _spawn_hold(binary, ws_root, env, "cassowary,cassowary-gpu", rc_busy, exclusive=True, owner="busy-cassowary")
    p1c = None
    p_moa_next = None
    try:
        _wait_for_ready(pc_busy, rc_busy)
        r1c = tmp_path / "r1c.json"
        p1c = _spawn_hold(binary, ws_root, env, "release-build,export-mem,build,sparks:1", r1c, prefer=",".join(prefer_def))
        _wait_for_ready(p1c, r1c)
        seq1c, seed1c = _verify_grant_with_build_sh(r1c)
        assert seed1c == "moa"

        # Drop moa (dynamic granted seed) -> immediately unblocks a waiting moa lease while release-build stays held!
        drop_res = subprocess.run(
            [
                binary,
                "--root",
                str(ws_root),
                "resource",
                "drop",
                str(seq1c),
                "--locks",
                seed1c,
                "--ready-file",
                str(r1c),
                "--container",
                "cuteafd-release-export-pytest-expert",
                "--json",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert drop_res.returncode == 0, drop_res.stderr

        r_moa_next = tmp_path / "moa_next.json"
        p_moa_next = _spawn_hold(binary, ws_root, env, "moa", r_moa_next, wait=2, owner="moa-waiter")
        _wait_for_ready(p_moa_next, r_moa_next)

        # Confirm release-build is still held (second release-build request times out with exit 75).
        r_rb = tmp_path / "rb_blocked.json"
        p_rb = _spawn_hold(binary, ws_root, env, "release-build", r_rb, wait=0, owner="second-rb")
        assert p_rb.wait(timeout=10) == 75
    finally:
        _stop_procs(p_moa_next, p1c, pc_busy, pk_busy)

    # --- Case 2: --spark-hosts ostrich,dodo (--pool-allow sparks=ostrich,dodo) ---
    prefer2, allow2 = sched_mod.resolve_release_schedule(
        peerswarm_toml=ws_root / "peerswarm.toml",
        spark_hosts_constrained=True,
        release_build_hosts_csv="ostrich,dodo",
    )
    assert prefer2 == [] and allow2 == ["ostrich", "dodo"]
    allow2_csv = ",".join(allow2)

    r2a = tmp_path / "r2a.json"
    p2a = _spawn_hold(
        binary, ws_root, env, "release-build,export-mem,build,sparks:1", r2a, pool_allow=f"sparks={allow2_csv}"
    )
    try:
        _wait_for_ready(p2a, r2a)
        _seq2a, seed2a = _verify_grant_with_build_sh(r2a, allow2_csv)
        assert seed2a in {"ostrich", "dodo"}
    finally:
        _stop_procs(p2a)

    # Hold both ostrich and dodo -> allowlisted build.sh MUST exit 75 (never escape to kakapo/moa)!
    r_od = tmp_path / "od_busy.json"
    p_od = _spawn_hold(binary, ws_root, env, "ostrich,dodo", r_od, owner="busy-od")
    try:
        _wait_for_ready(p_od, r_od)
        r2b = tmp_path / "r2b.json"
        p2b = _spawn_hold(
            binary, ws_root, env, "release-build,export-mem,build,sparks:1", r2b,
            pool_allow=f"sparks={allow2_csv}", wait=0,
        )
        assert p2b.wait(timeout=10) == 75
        assert not r2b.exists()
    finally:
        _stop_procs(p_od)

    # --- Case 3: --spark-hosts ostrich,kakapo (--prefer kakapo --pool-allow sparks=ostrich,kakapo) ---
    prefer3, allow3 = sched_mod.resolve_release_schedule(
        peerswarm_toml=ws_root / "peerswarm.toml",
        spark_hosts_constrained=True,
        release_build_hosts_csv="ostrich,kakapo",
    )
    assert prefer3 == ["kakapo"] and allow3 == ["ostrich", "kakapo"]
    r3a = tmp_path / "r3a.json"
    p3a = _spawn_hold(
        binary, ws_root, env, "release-build,export-mem,build,sparks:1", r3a,
        prefer="kakapo", pool_allow="sparks=ostrich,kakapo",
    )
    try:
        _wait_for_ready(p3a, r3a)
        _seq3a, seed3a = _verify_grant_with_build_sh(r3a, "ostrich,kakapo")
        assert seed3a == "kakapo"
    finally:
        _stop_procs(p3a)

    rk3 = tmp_path / "k3_busy.json"
    pk3 = _spawn_hold(binary, ws_root, env, "kakapo,kakapo-gpu", rk3, exclusive=True, owner="busy-k3")
    p3b = None
    try:
        _wait_for_ready(pk3, rk3)
        r3b = tmp_path / "r3b.json"
        p3b = _spawn_hold(
            binary, ws_root, env, "release-build,export-mem,build,sparks:1", r3b,
            prefer="kakapo", pool_allow="sparks=ostrich,kakapo",
        )
        _wait_for_ready(p3b, r3b)
        _seq3b, seed3b = _verify_grant_with_build_sh(r3b, "ostrich,kakapo")
        assert seed3b == "ostrich"
    finally:
        _stop_procs(p3b, pk3)

    # --- Case 4: --seed ostrich (--pool-allow sparks=ostrich) ---
    r4 = tmp_path / "r4.json"
    p4 = _spawn_hold(
        binary, ws_root, env, "release-build,export-mem,build,sparks:1", r4, pool_allow="sparks=ostrich"
    )
    try:
        _wait_for_ready(p4, r4)
        _seq4, seed4 = _verify_grant_with_build_sh(r4, "ostrich")
        assert seed4 == "ostrich"
    finally:
        _stop_procs(p4)


def test_wip_sh_opt_in_spark_prefer_default_unchanged_and_real_peerswarm(tmp_path: Path):
    """RFC §2.4: wip.sh keeps default sparks:1 order unchanged when CUTEAFD_WIP_SPARK_PREFER
    is unset, and passes --prefer when explicitly opted in."""
    # 1. Dry-run behavior (default vs opt-in vs invalid).
    dry_env = {**os.environ, "SPARK_HOSTS": "ostrich,dodo"}
    dry_env.pop("WIP_SEED_HOST", None)
    dry_env.pop("WIP_BUILD_SEED", None)
    dry_env.pop("CUTEAFD_WIP_SPARK_PREFER", None)

    r_def = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "dry-pref-def-1719", "--role", "both", "--dry-run"],
        cwd=REPO,
        env=dry_env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_def.returncode == 0, r_def.stderr
    assert "seed host: sparks:1 (assigned at grant)" in r_def.stdout
    assert "seed preference:" not in r_def.stdout

    r_opt = subprocess.run(
        ["bash", str(WIP_SH), "--slot", "dry-pref-opt-1719", "--role", "both", "--dry-run"],
        cwd=REPO,
        env={**dry_env, "CUTEAFD_WIP_SPARK_PREFER": "kakapo,cassowary"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert r_opt.returncode == 0, r_opt.stderr
    assert "seed host: sparks:1 (assigned at grant)" in r_opt.stdout
    assert "seed preference: kakapo,cassowary" in r_opt.stdout

    for bad in ("bogus", "-bad", "kakapo,"):
        r_bad = subprocess.run(
            ["bash", str(WIP_SH), "--slot", "dry-pref-bad-1719", "--role", "both", "--dry-run"],
            cwd=REPO,
            env={**dry_env, "CUTEAFD_WIP_SPARK_PREFER": bad},
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert r_bad.returncode == 2, (bad, r_bad.stdout, r_bad.stderr)

    # 2. Live peerswarm v34 integration for wip_build_resource_acquire:
    #    unset -> moa first (default pool order); CUTEAFD_WIP_SPARK_PREFER=kakapo,cassowary -> kakapo first!
    binary, ws_root, env = _make_isolated_peerswarm_ws(tmp_path)
    wip_text = WIP_SH.read_text(encoding="utf-8")
    helpers = wip_text[wip_text.index("# The seed Spark's lock:") : wip_text.index("\n\ndocker info")]

    def _run_wip_acquire(prefer_env: str | None) -> str:
        run_env = {**env, "REPO_ROOT": str(REPO), "STATE": str(tmp_path / "wip-state")}
        if prefer_env is not None:
            run_env["CUTEAFD_WIP_SPARK_PREFER"] = prefer_env
        body = f"""set -euo pipefail
release_die() {{ echo "$*" >&2; exit 2; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_validate_host_value() {{ [[ "$2" =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || release_die "bad host"; }}
peerswarm_bin() {{ echo "{binary}"; }}
peerswarm_repo_root() {{ echo "{ws_root}"; }}
release_lan_seed_hosts=(kakapo cassowary)
wip_hosts=(ostrich dodo)
seed_host=ostrich
seed_explicit=0
wip_seed_from_option=0
wip_spark_leg=1
role=both
from_slot=""
slot=target
spark_container=""
state_dir="$STATE"
repo_root="$REPO_ROOT"
WIP_INSTANCE=wip-pref-1719
wip_set_up=0
mkdir -p "$state_dir"
{helpers}
trap wip_build_resource_release EXIT
wip_prepare_seed_access
echo "WINNER=$seed_host"
wip_build_resource_release explicit
"""
        res = subprocess.run(
            ["bash", "-c", body],
            env=run_env,
            capture_output=True,
            text=True,
            timeout=20,
        )
        assert res.returncode == 0, (prefer_env, res.stdout, res.stderr)
        winner_line = next(line for line in res.stdout.splitlines() if line.startswith("WINNER="))
        return winner_line.split("=", 1)[1]

    # Unset -> pool order starts with moa.
    assert _run_wip_acquire(None) == "moa"
    # Opt-in kakapo,cassowary -> kakapo wins!
    assert _run_wip_acquire("kakapo,cassowary") == "kakapo"
    # With kakapo busy -> opt-in falls back to cassowary!
    rk = tmp_path / "wip_k_busy.json"
    pk = _spawn_hold(binary, ws_root, env, "kakapo,kakapo-gpu", rk, exclusive=True, owner="wip-busy-k")
    try:
        _wait_for_ready(pk, rk)
        assert _run_wip_acquire("kakapo,cassowary") == "cassowary"
    finally:
        _stop_procs(pk)


def test_build_supervise_preserves_parent_exit_trap_on_success_and_failure(tmp_path: Path):
    """build_supervise must restore the caller's EXIT trap after normal completion AND
    chain into it (preserving exit code) on leg failure so build.sh's release_pending_cleanup
    remains active across both leg failures and Phase 4/5."""
    # 1. Normal completion restores EXIT trap so later exit still invokes parent cleanup.
    ok_marker = tmp_path / "ok_cleanup"
    ok_logs = tmp_path / "ok_logs"
    ok_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
parent_cleanup() {{ local rc=$?; printf 'CLEANUP rc=%s\\n' "$rc" >"{ok_marker}"; exit "$rc"; }}
trap parent_cleanup EXIT
leg_a() {{ :; }}
cancel_a() {{ :; }}
build_supervise "ok-test" "{ok_logs}" 0 a leg_a cancel_a a.log
exit 0
"""
    r_ok = subprocess.run(["bash", "-c", ok_script], capture_output=True, text=True, timeout=20)
    assert r_ok.returncode == 0, r_ok.stderr
    assert ok_marker.read_text(encoding="utf-8").strip() == "CLEANUP rc=0"

    # 2. Failure inside build_supervise chains into parent EXIT trap preserving exit code 2.
    fail_marker = tmp_path / "fail_cleanup"
    fail_logs = tmp_path / "fail_logs"
    fail_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
parent_cleanup() {{ local rc=$?; printf 'CLEANUP rc=%s\\n' "$rc" >"{fail_marker}"; exit "$rc"; }}
trap parent_cleanup EXIT
leg_a() {{ exit 9; }}
cancel_a() {{ :; }}
build_supervise "fail-test" "{fail_logs}" 0 a leg_a cancel_a a.log
"""
    r_fail = subprocess.run(["bash", "-c", fail_script], capture_output=True, text=True, timeout=20)
    assert r_fail.returncode == 2, (r_fail.returncode, r_fail.stderr)
    assert fail_marker.read_text(encoding="utf-8").strip() == "CLEANUP rc=2"
