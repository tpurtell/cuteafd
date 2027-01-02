"""Contract tests for #1719 PR 1b Part 2 (--prefer & --pool-allow floating Spark builds)."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import shutil
import signal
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
    (stub_bin / "ssh").write_text(
        '#!/usr/bin/env bash\necho "unexpected ssh in isolated peerswarm test: $*" >&2\nexit 99\n',
        encoding="utf-8",
    )
    (stub_bin / "ssh").chmod(0o755)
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


def _make_hermetic_build_repo(tmp_path: Path) -> Path:
    """Create a minimal hermetic checkout with verified stub trees + lockfiles for all 4
    pinned submodules so tests invoking `build.sh` past `prepare_pinned_source_dependencies`
    pass cleanly even in a bare worktree without initialized submodules."""
    fake_repo = tmp_path / "hermetic-repo"
    fake_repo.mkdir()
    shutil.copy2(BUILD_SH, fake_repo / "build.sh")
    skip_entries = {
        "build.sh",
        "third_party",
        ".git",
        ".cuteafd-release",
        ".cuteafd-release-image",
        "dist",
        "peerswarm.state",
    }
    for entry in REPO.iterdir():
        if entry.name in skip_entries:
            continue
        (fake_repo / entry.name).symlink_to(entry)

    sb = REPO / "scripts" / "build"
    v_spark = _load_module("v_spark_floating_1719", sb / "verify-sparkinfer-source.py")
    v_xgram = _load_module("v_xgram_floating_1719", sb / "verify-xgrammar-source.py")
    v_trans = _load_module("v_trans_floating_1719", sb / "verify-transformers-source.py")
    v_teval = _load_module("v_teval_floating_1719", sb / "verify-tool-eval-source.py")

    tp = fake_repo / "third_party"

    spark = tp / "sparkinfer"
    (spark / "b12x").mkdir(parents=True)
    (spark / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (spark / "pyproject.toml").write_text('[project]\nname = "b12x"\nversion = "1.0.0"\n', encoding="utf-8")
    (spark / "b12x/__init__.py").write_text('__version__ = "1.0.0"\n', encoding="utf-8")
    (tp / "sparkinfer.lock.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/tpurtell/sparkinfer-glmrt.git",
                "revision": "1" * 40,
                "source_tree_sha256": v_spark.source_tree_sha256(spark),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    xgram = tp / "xgrammar"
    (xgram / "include/xgrammar").mkdir(parents=True)
    (xgram / "cpp").mkdir(parents=True)
    (xgram / "3rdparty/picojson").mkdir(parents=True)
    (xgram / "3rdparty/dlpack/include/dlpack").mkdir(parents=True)
    (xgram / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (xgram / "include/xgrammar/compiler.h").write_text("// compiler\n", encoding="utf-8")
    (xgram / "cpp/grammar_compiler.cc").write_text("// cc\n", encoding="utf-8")
    (xgram / "3rdparty/picojson/picojson.h").write_text("// picojson\n", encoding="utf-8")
    (xgram / "3rdparty/dlpack/include/dlpack/dlpack.h").write_text("// dlpack\n", encoding="utf-8")
    (tp / "xgrammar.lock.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/mlc-ai/xgrammar.git",
                "revision": "2" * 40,
                "dlpack_revision": "3" * 40,
                "source_tree_sha256": v_xgram.source_tree_sha256(xgram),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    trans = tp / "transformers"
    (trans / "src/transformers/models/glm5_next").mkdir(parents=True)
    (trans / "LICENSE").write_text("Apache-2.0\n", encoding="utf-8")
    (trans / "pyproject.toml").write_text('[project]\nname = "transformers"\n', encoding="utf-8")
    (trans / "src/transformers/__init__.py").write_text('__version__ = "5.0.0"\n', encoding="utf-8")
    (trans / "src/transformers/models/glm5_next/modeling_glm5_next.py").write_text("M = 1\n", encoding="utf-8")
    (trans / "src/transformers/models/glm5_next/image_processing_pil_glm5_next.py").write_text(
        "P = 1\n", encoding="utf-8"
    )
    (tp / "transformers.lock.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/malaiwah/transformers.git",
                "revision": "4" * 40,
                "source_tree_sha256": v_trans.source_tree_sha256(trans),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    teval = tp / "tool-eval-bench"
    (teval / "src/tool_eval_bench").mkdir(parents=True)
    (teval / "LICENSE").write_text("MIT\n", encoding="utf-8")
    (teval / "pyproject.toml").write_text(
        '[project]\nname = "tool-eval-bench"\nversion = "2.3.1"\n', encoding="utf-8"
    )
    (teval / "src/tool_eval_bench/__init__.py").write_text('__version__ = "2.3.1"\n', encoding="utf-8")
    (tp / "tool-eval-bench.lock.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "repository": "https://github.com/SeraphimSerapis/tool-eval-bench.git",
                "revision": "5" * 40,
                "source_tree_sha256": v_teval.source_tree_sha256(teval),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    return fake_repo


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

    # 4. Intersections across --spark-hosts and --seed.
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        spark_hosts_constrained=True,
        release_build_hosts_csv="ostrich,dodo",
        seed_override="dodo",
    ) == ([], ["dodo"])
    assert mod.resolve_release_schedule(
        peerswarm_toml=PEERSWARM_TOML,
        spark_hosts_constrained=True,
        release_build_hosts_csv="ostrich,kakapo,cassowary",
        seed_override="kakapo",
    ) == ([], ["kakapo"])

    # 5. Empty intersections fail closed.
    with pytest.raises(ValueError, match="empty eligible Spark seed intersection"):
        mod.resolve_release_schedule(
            peerswarm_toml=PEERSWARM_TOML,
            spark_hosts_constrained=True,
            release_build_hosts_csv="ostrich,dodo",
            seed_override="kakapo",
        )

    # 6. Malformed / unknown / leading-hyphen values fail closed.
    for bad_seed in ("bogus", "maxq", "kakapo-gpu", "ostrich,dodo", "   ", "-bad"):
        with pytest.raises(ValueError):
            mod.resolve_release_schedule(peerswarm_toml=PEERSWARM_TOML, seed_override=bad_seed)
    for bad_hosts in ("ostrich,", ",ostrich", "ostrich,,dodo", "   ", "-bad", "maxq", "kakapo-gpu", "spark-0.example"):
        with pytest.raises(ValueError):
            mod.resolve_release_schedule(
                peerswarm_toml=PEERSWARM_TOML,
                spark_hosts_constrained=True,
                release_build_hosts_csv=bad_hosts,
            )

    # 7. Minimal peerswarm.toml without kakapo/cassowary filters default prefer cleanly.
    small_toml = tmp_path / "small.toml"
    small_toml.write_text(
        '[resources.pools.sparks]\nallocatable = true\nmembers = ["emu", "kiwi"]\n',
        encoding="utf-8",
    )
    assert mod.resolve_release_schedule(peerswarm_toml=small_toml) == ([], None)
    with pytest.raises(ValueError, match="unknown --seed"):
        mod.resolve_release_schedule(peerswarm_toml=small_toml, seed_override="kakapo")

    # 8. CLI prints `prefer|allow` and has no unused --json flag.
    cli_ok = subprocess.run(
        [sys.executable, str(SCHED_PY), "resolve-release", f"--peerswarm-toml={PEERSWARM_TOML}"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert cli_ok.returncode == 0, cli_ok.stderr
    assert cli_ok.stdout.strip() == "kakapo,cassowary|"
    cli_no_json = subprocess.run(
        [sys.executable, str(SCHED_PY), "resolve-release", f"--peerswarm-toml={PEERSWARM_TOML}", "--json"],
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert cli_no_json.returncode != 0

    # 9. resolve_wip_prefer validates opt-in CUTEAFD_WIP_SPARK_PREFER.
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

    # 5. CUTEAFD_RELEASE_SEED_HOST alone also pins via --pool-allow sparks=rhea.
    r_seed_env = _run([], {"CUTEAFD_RELEASE_SEED_HOST": "rhea"})
    assert r_seed_env.returncode == 0, r_seed_env.stderr
    assert "seed host: sparks:1 (assigned at grant; pinned to rhea)" in r_seed_env.stdout
    assert "seed allowlist: sparks=rhea" in r_seed_env.stdout
    assert "seed preference:" not in r_seed_env.stdout
    assert "release-build,export-mem,build,sparks:1 --pool-allow sparks=rhea (" in r_seed_env.stdout

    # 6. Fail-closed rejections: empty intersection, leading-hyphen values, unknown seed.
    for cli_args, extra_env, expected_err in (
        (["--spark-hosts", "ostrich,dodo", "--seed", "kakapo"], {}, "empty eligible Spark seed intersection"),
        (["--spark-hosts", "ostrich,dodo"], {"CUTEAFD_RELEASE_SEED_HOST": "kakapo"}, "empty eligible Spark seed intersection"),
        (["--seed", "-bad"], {}, "invalid --seed"),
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

    # Run against a hermetic repo checkout with verified stub submodules so this test
    # passes identically even in a bare worktree without initialized submodules, and stub
    # git so prepare_pinned_source_dependencies NEVER runs `git submodule update`.
    fake_repo = _make_hermetic_build_repo(tmp_path)
    git_log = tmp_path / "git.log"
    (bin_dir / "git").write_text(
        f"""#!/usr/bin/env bash
printf '%s\\n' "$*" >>"{git_log}"
for arg in "$@"; do
  if [[ "$arg" == "submodule" ]]; then
    echo "unexpected git submodule call: $*" >&2
    exit 99
  fi
done
case "$*" in
  *"rev-parse --show-toplevel"*) exit 1 ;;
  *"rev-parse HEAD"*) echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa; exit 0 ;;
  *"status --porcelain"*) exit 0 ;;
esac
exit 0
""",
        encoding="utf-8",
    )
    (bin_dir / "git").chmod(0o755)

    res = subprocess.run(
        ["bash", str(fake_repo / "build.sh"), "--config", str(cfg), "--scope", "v41-flash-1214-min"],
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
    git_lines = git_log.read_text(encoding="utf-8").splitlines() if git_log.exists() else []
    assert not any("submodule" in line for line in git_lines), git_lines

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
    #    Also verify wip.sh defines spark-seed-schedule.py resolution once (no double resolve).
    binary, ws_root, env = _make_isolated_peerswarm_ws(tmp_path)
    wip_text = WIP_SH.read_text(encoding="utf-8")
    assert wip_text.count("spark-seed-schedule.py") == 1, "wip.sh should resolve CUTEAFD_WIP_SPARK_PREFER once"
    prefer_fn = _extract_fn(wip_text, "wip_resolve_spark_prefer")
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
wip_spark_prefer=""
wip_spark_prefer_resolved=0
mkdir -p "$state_dir"
{prefer_fn}
{helpers}
wip_resolve_spark_prefer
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


def test_build_supervise_subshell_does_not_fire_parent_exit_trap(tmp_path: Path):
    """Review #6301 [BLOCKER]: `( build_supervise ... )` in a subshell (like wip.sh:2099,2103)
    must NOT inherit/re-install the parent's EXIT/INT/TERM traps via `trap -p`!
    The parent's EXIT trap must stay dormant when the subshell exits (both on success and
    on failure, including nested subshells) and fire exactly once when the parent exits."""
    # 1. Subshell + nested subshell success: parent holder stays alive and parent EXIT fires once at parent exit.
    ok_log = tmp_path / "sub_ok.log"
    ok_state = tmp_path / "sub_ok_state"
    ok_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
state_dir="{ok_state}"
mkdir -p "$state_dir"
sleep 30 &
holder_pid=$!
parent_release() {{
  local rc=$?
  printf 'RELEASE pid=%s rc=%s\\n' "$BASHPID" "$rc" >>"{ok_log}"
  kill -TERM "$holder_pid" 2>/dev/null || true
  wait "$holder_pid" 2>/dev/null || true
  rm -rf "$state_dir"
  exit "$rc"
}}
trap parent_release EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
leg_ok() {{ :; }}
cancel_ok() {{ :; }}
( build_supervise "wip-sub" "{tmp_path}/sub-ok-logs" 0 a leg_ok cancel_ok a.log )
# Immediately after subshell exits: holder MUST still be alive, state_dir MUST still exist, release MUST NOT have run!
kill -0 "$holder_pid"
test -d "$state_dir"
test ! -e "{ok_log}"
# Nested subshell must behave identically.
( ( build_supervise "wip-nested" "{tmp_path}/sub-nested-logs" 0 a leg_ok cancel_ok a.log ) )
kill -0 "$holder_pid"
test -d "$state_dir"
test ! -e "{ok_log}"
echo "PARENT_PID=$$"
exit 0
"""
    r_ok = subprocess.run(["bash", "-c", ok_script], capture_output=True, text=True, timeout=20)
    assert r_ok.returncode == 0, r_ok.stdout + "\n" + r_ok.stderr
    parent_pid = next(line.split("=", 1)[1] for line in r_ok.stdout.splitlines() if line.startswith("PARENT_PID="))
    ok_lines = ok_log.read_text(encoding="utf-8").splitlines()
    assert ok_lines == [f"RELEASE pid={parent_pid} rc=0"], ok_lines
    assert not ok_state.exists()

    # 2. Unhandled leg failure inside subshell under `set -e`: sibling cancel runs inside subshell,
    #    parent_release does NOT run in subshell, then runs ONCE in parent with parent PID and rc=2.
    fail_log = tmp_path / "sub_fail.log"
    fail_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
parent_release() {{
  local rc=$?
  printf 'RELEASE pid=%s rc=%s\\n' "$BASHPID" "$rc" >>"{fail_log}"
  exit "$rc"
}}
trap parent_release EXIT
leg_fail() {{ exit 9; }}
leg_slow() {{ sleep 20; }}
cancel_fail() {{ :; }}
cancel_slow() {{ printf 'CANCEL_SLOW pid=%s\\n' "$BASHPID" >>"{fail_log}"; }}
echo "PARENT_PID=$$"
( build_supervise "wip-sub-fail" "{tmp_path}/sub-fail-logs" 0 a leg_fail cancel_fail a.log b leg_slow cancel_slow b.log )
"""
    r_fail = subprocess.run(["bash", "-c", fail_script], capture_output=True, text=True, timeout=20)
    assert r_fail.returncode == 2, (r_fail.returncode, r_fail.stdout, r_fail.stderr)
    fail_parent_pid = next(
        line.split("=", 1)[1] for line in r_fail.stdout.splitlines() if line.startswith("PARENT_PID=")
    )
    fail_lines = fail_log.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("CANCEL_SLOW ") for line in fail_lines), fail_lines
    release_lines = [line for line in fail_lines if line.startswith("RELEASE ")]
    assert release_lines == [f"RELEASE pid={fail_parent_pid} rc=2"], fail_lines
    assert fail_lines.index(release_lines[0]) > 0, fail_lines

    # 3. Caught leg failure `( build_supervise ... ) || sub_rc=$?`: parent trap STILL does not fire on subshell exit.
    caught_log = tmp_path / "sub_caught.log"
    caught_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
parent_release() {{
  local rc=$?
  printf 'RELEASE pid=%s rc=%s\\n' "$BASHPID" "$rc" >>"{caught_log}"
  exit "$rc"
}}
trap parent_release EXIT
leg_fail() {{ exit 7; }}
cancel_fail() {{ :; }}
sub_rc=0
( build_supervise "wip-sub-caught" "{tmp_path}/sub-caught-logs" 0 a leg_fail cancel_fail a.log ) || sub_rc=$?
echo "SUB_RC=$sub_rc"
test ! -e "{caught_log}"
echo "PARENT_PID=$$"
exit 0
"""
    r_caught = subprocess.run(["bash", "-c", caught_script], capture_output=True, text=True, timeout=20)
    assert r_caught.returncode == 0, r_caught.stdout + "\n" + r_caught.stderr
    assert "SUB_RC=2" in r_caught.stdout
    caught_parent_pid = next(
        line.split("=", 1)[1] for line in r_caught.stdout.splitlines() if line.startswith("PARENT_PID=")
    )
    assert caught_log.read_text(encoding="utf-8").splitlines() == [f"RELEASE pid={caught_parent_pid} rc=0"]


def test_build_supervise_restores_int_and_term_traps_in_main_shell(tmp_path: Path):
    """Review #6301 planted faults (a) & (b): in the root shell (BASHPID == $$), build_supervise
    must restore caller INT and TERM traps after normal completion, and chain caller EXIT
    after leg cancellation when SIGINT/SIGTERM arrives during supervision."""
    # 1. After normal completion, INT trap is restored and fires on real SIGINT -> exit 130 + parent EXIT.
    int_log = tmp_path / "int_restored.log"
    int_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
trap 'rc=$?; echo "EXIT rc=$rc" >>"{int_log}"; exit "$rc"' EXIT
trap 'echo "INT_HANDLER" >>"{int_log}"; exit 130' INT
trap 'echo "TERM_HANDLER" >>"{int_log}"; exit 143' TERM
leg_ok() {{ :; }}
cancel_ok() {{ :; }}
build_supervise "int-restore" "{tmp_path}/int-logs" 0 a leg_ok cancel_ok a.log
[[ -n "$(trap -p INT)" ]]
[[ -n "$(trap -p TERM)" ]]
kill -INT $$
echo "SHOULD_NOT_REACH" >>"{int_log}"
"""
    r_int = subprocess.run(["bash", "-c", int_script], capture_output=True, text=True, timeout=20)
    assert r_int.returncode == 130, (r_int.returncode, r_int.stderr)
    assert int_log.read_text(encoding="utf-8").splitlines() == ["INT_HANDLER", "EXIT rc=130"]

    # 2. After normal completion, TERM trap is restored and fires on real SIGTERM -> exit 143 + parent EXIT.
    term_log = tmp_path / "term_restored.log"
    term_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
trap 'rc=$?; echo "EXIT rc=$rc" >>"{term_log}"; exit "$rc"' EXIT
trap 'echo "INT_HANDLER" >>"{term_log}"; exit 130' INT
trap 'echo "TERM_HANDLER" >>"{term_log}"; exit 143' TERM
leg_ok() {{ :; }}
cancel_ok() {{ :; }}
build_supervise "term-restore" "{tmp_path}/term-logs" 0 a leg_ok cancel_ok a.log
[[ -n "$(trap -p INT)" ]]
[[ -n "$(trap -p TERM)" ]]
kill -TERM $$
echo "SHOULD_NOT_REACH" >>"{term_log}"
"""
    r_term = subprocess.run(["bash", "-c", term_script], capture_output=True, text=True, timeout=20)
    assert r_term.returncode == 143, (r_term.returncode, r_term.stderr)
    assert term_log.read_text(encoding="utf-8").splitlines() == ["TERM_HANDLER", "EXIT rc=143"]

    # 3. Signal delivered DURING build_supervise stops legs first, then chains caller EXIT with 130/143.
    for sig, expected_rc in ((signal.SIGINT, 130), (signal.SIGTERM, 143)):
        sig_log = tmp_path / f"during_{expected_rc}.log"
        ready = tmp_path / f"ready_{expected_rc}"
        sig_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
trap 'rc=$?; echo "PARENT_EXIT rc=$rc" >>"{sig_log}"; exit "$rc"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
leg_wait() {{ : >"{ready}"; sleep 30; }}
cancel_wait() {{ echo "CANCEL_LEG" >>"{sig_log}"; }}
build_supervise "during-sig" "{tmp_path}/sig-logs-{expected_rc}" 0 a leg_wait cancel_wait a.log
"""
        proc = subprocess.Popen(["bash", "-c", sig_script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 10.0
            while not ready.exists():
                assert proc.poll() is None, proc.stderr.read() if proc.stderr else ""
                assert time.monotonic() < deadline
                time.sleep(0.05)
            os.kill(proc.pid, sig)
            _out, err = proc.communicate(timeout=20)
            assert proc.returncode == expected_rc, (sig, proc.returncode, err)
            assert sig_log.read_text(encoding="utf-8").splitlines() == ["CANCEL_LEG", f"PARENT_EXIT rc={expected_rc}"]
        finally:
            _stop_procs(proc)


def test_build_sh_phase5_promotion_preserves_pending_and_success_skips_extra_seed_lock(tmp_path: Path):
    """Review #6301 [IMPORTANT #1] & [NIT #1]:
    1. Successful release past promotion (serving seed with spark-seed-has-pending-tag marker)
       removes coordinator's pending tag explicitly after `docker tag`, takes ZERO extra
       exclusive seed cleanup lock, and emits ZERO false cleanup warnings.
    2. Non-75 failure mid-promotion (e.g., ostrich promoted, dodo SSH fails exit 255) preserves
       coordinator & remaining Spark pending images so the finished release is NOT deleted!
    3. Post-promote `docker tag` failure also preserves coordinator pending image.
    4. Deliberate Phase 5 `load` contract: non-75 `load` failure (before any complete tag moves)
       still rolls back staged archive + pending tags cleanly."""
    build_text = BUILD_SH.read_text(encoding="utf-8")
    load_anchor = 'if ((${#dist_targets[@]} == 0)); then'
    promote_anchor = "release_preserve_pending=1\nrelease_run_per_host_exclusive promote"
    assert load_anchor in build_text, "build.sh missing Phase 5 load tail"
    assert promote_anchor in build_text, "build.sh must set release_preserve_pending=1 immediately before promotion"
    phase5_tail = build_text[build_text.index(load_anchor) :]
    load_idx = phase5_tail.index("release_run_per_host_exclusive load")
    preserve_idx = phase5_tail.index("release_preserve_pending=1")
    promote_idx = phase5_tail.index("release_run_per_host_exclusive promote")
    assert load_idx < preserve_idx < promote_idx, "release_preserve_pending=1 must come AFTER load and BEFORE promote"
    assert 'docker image rm "$COORDINATOR_DOCKER_INFERENCE"' in phase5_tail[promote_idx:]
    # Also ensure no top-level code sets release_preserve_pending=1 before Phase 5 load.
    before_load = build_text[: build_text.index(load_anchor)]
    top_level_preserve = [
        line.strip()
        for line in before_load.splitlines()
        if line.strip() == "release_preserve_pending=1" and not line.startswith(" ")
    ]
    assert top_level_preserve == [], f"unexpected top-level release_preserve_pending=1 before load: {top_level_preserve}"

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

    def _run_phase5(
        case_name: str,
        *,
        ps_body: str,
        docker_body: str = 'echo "docker $*" >>"$EVENTS"\nexit 0\n',
    ):
        case_dir = tmp_path / case_name
        case_dir.mkdir()
        bin_dir = case_dir / "bin"
        bin_dir.mkdir()
        events = case_dir / "events.log"
        lock_dir = case_dir / "lock"
        lock_dir.mkdir()
        (lock_dir / "granted.json").write_text('{"ticket_seq": 700}\n', encoding="utf-8")
        log_dir = case_dir / "legs"
        log_dir.mkdir()
        (log_dir / "spark-seed-has-pending-tag").write_text("", encoding="utf-8")
        archive = case_dir / "v11-700.tar.zst"
        archive.write_text("archive", encoding="utf-8")
        (log_dir / "spark-staged-archive.path").write_text(f"local\t{archive}\t\n", encoding="utf-8")

        (bin_dir / "docker").write_text("#!/usr/bin/env bash\n" + docker_body, encoding="utf-8")
        (bin_dir / "docker").chmod(0o755)
        ps_stub = bin_dir / "peerswarm"
        ps_stub.write_text("#!/usr/bin/env bash\n" + ps_body, encoding="utf-8")
        ps_stub.chmod(0o755)

        script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_die() {{ echo "$*" >&2; exit 2; }}
sleep 30 &
release_build_lock_pid=$!
release_peerswarm_bin="{ps_stub}"
release_build_lock_dir="{lock_dir}"
release_build_granted=1
release_build_ticket_seq=700
release_build_borrowed=0
release_preserve_pending=0
export_mem_lease_active=0
build_lease_active=0
seed_lease_active=0
seed_host=kakapo
seed_serves=1
RELEASE_BUILD_HOSTS=(ostrich dodo kakapo)
dist_targets=(ostrich dodo)
hosts_csv="ostrich,dodo,kakapo"
touched_dist_hosts=(kakapo)
release_dist_lock_timeout=10
release_host_op_script=/bin/true
repo_root="{case_dir}"
release_scope=v41-flash-1214-min
COORDINATOR_DOCKER_INFERENCE=coord:pending-700
complete_coordinator_image=coord:v11
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending-700
complete_spark_image=spark:v11
engine_commit=aaa
release_version=v11
sparkinfer_commit=bbb
source_manifest_sha256=""
spark_tp_roles="tp2;tp3"
spark_tp_roles_note="universal"
release_staged_mode=""
release_staged_archive=""
release_staged_partial=""
release_leg_log_dir="{log_dir}"
release_ssh_opts=(-o BatchMode=yes)
export_container=exp-700
remote_dir=""
{fns}
trap release_pending_cleanup EXIT
# Run build_supervise first to prove the EXIT trap stays armed through Phase 5!
leg_ok() {{ :; }}
cancel_ok() {{ :; }}
build_supervise "release build" "{log_dir}" 0 coord leg_ok cancel_ok coord.log spark leg_ok cancel_ok spark.log
{phase5_tail}
"""
        res = subprocess.run(
            ["bash", "-c", script],
            env={"PATH": f"{bin_dir}:{os.environ['PATH']}", "EVENTS": str(events)},
            capture_output=True,
            text=True,
            timeout=30,
        )
        ev_lines = events.read_text(encoding="utf-8").splitlines() if events.exists() else []
        return res, ev_lines, archive, lock_dir

    # 1. Successful release past promotion on serving seed kakapo:
    #    - ZERO extra `release-build-cleanup` lock on kakapo, ZERO false warning!
    #    - Explicit `docker image rm coord:pending-700` strictly AFTER `docker tag`.
    res_ok, ev_ok, arch_ok, lock_ok = _run_phase5(
        "ok",
        ps_body='echo "ps $*" >>"$EVENTS"\nexit 0\n',
    )
    assert res_ok.returncode == 0, res_ok.stdout + "\n" + res_ok.stderr
    assert "Release scope v41-flash-1214-min verified; complete image tags updated." in res_ok.stdout
    assert "WARNING: skipped pending Spark tag cleanup" not in res_ok.stderr
    assert not any("release-build-cleanup" in line for line in ev_ok), ev_ok
    assert not arch_ok.exists()
    assert not lock_ok.exists()
    tag_idx = ev_ok.index("docker tag coord:pending-700 coord:v11")
    rm_indices = [i for i, line in enumerate(ev_ok) if line == "docker image rm coord:pending-700"]
    assert rm_indices == [tag_idx + 1], ev_ok
    promote_indices = [i for i, line in enumerate(ev_ok) if "--owner release-build-promote" in line]
    assert len(promote_indices) == 3 and max(promote_indices) < tag_idx, ev_ok

    # 2. Non-75 failure mid-promotion (ostrich promoted, dodo fails with exit 255):
    #    MUST preserve coordinator pending image AND remaining Spark pending images (kakapo, dodo)!
    res_pf, ev_pf, _arch_pf, lock_pf = _run_phase5(
        "promote-fail",
        ps_body="""echo "ps $*" >>"$EVENTS"
if [[ "$*" == *"--owner release-build-promote"* && "$*" == *"--locks dodo "* ]]; then
  exit 255
fi
exit 0
""",
    )
    assert res_pf.returncode == 2, (res_pf.returncode, res_pf.stdout, res_pf.stderr)
    assert "ALREADY promoted Spark host(s): ostrich" in res_pf.stderr
    assert "Remaining Spark host(s) still on old tag: dodo,kakapo" in res_pf.stderr
    assert "Coordinator (raptor) tag has NOT been moved yet (still pending: coord:pending-700; target: coord:v11)." in res_pf.stderr
    assert "retained pending coordinator image: coord:pending-700" in res_pf.stderr
    assert not any("docker tag " in line for line in ev_pf), ev_pf
    assert not any("docker image rm coord:pending-700" in line for line in ev_pf), ev_pf
    assert not any("release-build-cleanup" in line for line in ev_pf), ev_pf
    assert not lock_pf.exists()

    # 3. Post-promote `docker tag` failure: coordinator pending image MUST still be preserved!
    res_tf, ev_tf, _arch_tf, lock_tf = _run_phase5(
        "tag-fail",
        ps_body='echo "ps $*" >>"$EVENTS"\nexit 0\n',
        docker_body="""echo "docker $*" >>"$EVENTS"
if [[ "${1:-}" == "tag" ]]; then
  exit 1
fi
exit 0
""",
    )
    assert res_tf.returncode != 0
    assert "docker tag coord:pending-700 coord:v11" in ev_tf
    assert not any("docker image rm coord:pending-700" in line for line in ev_tf), ev_tf
    assert not any("release-build-cleanup" in line for line in ev_tf), ev_tf
    assert not lock_tf.exists()

    # 4. Deliberate Phase 5 `load` non-75 failure (executed through the real build.sh
    #    Phase 5 tail before any complete tag moves): rolls back staged archive,
    #    coordinator pending tag, and loaded Spark pending tags, and tells the operator
    #    pending images are removed and a new build is needed!
    res_lf, ev_lf, arch_lf, lock_lf = _run_phase5(
        "load-fail",
        ps_body="""echo "ps $*" >>"$EVENTS"
if [[ "$*" == *"--owner release-build-dist"* && "$*" == *"--locks dodo "* ]]; then
  exit 17
fi
exit 0
""",
    )
    assert res_lf.returncode == 2
    assert not arch_lf.exists()
    assert not lock_lf.exists()
    assert "docker image rm coord:pending-700" in ev_lf
    cleanup_calls = [line for line in ev_lf if "--owner release-build-cleanup" in line]
    assert any("--locks kakapo,kakapo-gpu " in line for line in cleanup_calls), cleanup_calls
    assert any("--locks ostrich " in line for line in cleanup_calls), cleanup_calls
    assert not any("--owner release-build-promote" in line for line in ev_lf), ev_lf
    assert "Phase 5 load failed on dodo (exit 17); rolling back pending release artifacts" in res_lf.stderr
    assert "completed load host(s) before failure: ostrich" in res_lf.stderr
    assert "remaining load host(s): dodo" in res_lf.stderr
    assert "No complete image tags were moved" in res_lf.stderr
    assert "will be removed on exit, and a new build is needed" in res_lf.stderr


def test_build_sh_ctrl_c_setsid_holder_survives_cleanup_and_ignores_second_signal(tmp_path: Path):
    """Review #6301 [IMPORTANT #2] & [NIT #2]:
    - `build.sh` starts `peerswarm resource hold` under `setsid` so foreground Ctrl-C
      (SIGINT to the process group) does NOT drop the Spark lease while remote cancellation
      and remote pending-tag cleanup are still running.
    - Teardown ignores a second SIGINT / SIGTERM (`trap '' INT TERM`) so lock folder,
      remote pending tag cleanup, and phased resource drop finish cleanly, and the `setsid`
      holder is stopped last leaving ZERO held locks in live peerswarm v34."""
    build_text = BUILD_SH.read_text(encoding="utf-8")
    sup_text = BUILD_SUPERVISION_SH.read_text(encoding="utf-8")
    assert "release_need setpriv" in build_text
    assert 'setsid setpriv --pdeathsig TERM "$release_peerswarm_bin"' in build_text
    assert "trap '' INT TERM" in build_text
    assert "trap '' INT TERM" in sup_text

    binary, ws_root, ps_env = _make_isolated_peerswarm_ws(tmp_path)
    fns = "\n".join(
        _extract_fn(build_text, name)
        for name in (
            "release_spark_lock_tokens",
            "release_spark_full_lock_csv",
            "release_record_touched_host",
            "release_remove_touched_host",
            "release_load_staged_archive_marker",
            "release_cleanup_staged_archive",
            "release_parse_grant_json",
            "release_verify_seed_lease_held",
            "release_cancel_remote_build",
            "release_drop_locks",
            "release_pending_cleanup",
        )
    )

    bin_dir = tmp_path / "sig-bin"
    bin_dir.mkdir()
    events = tmp_path / "events.log"
    leg_ready = tmp_path / "leg.ready"
    cancel_started = tmp_path / "cancel.started"
    lock_dir = tmp_path / "lock-dir"
    lock_dir.mkdir()
    log_dir = tmp_path / "leg-logs"
    log_dir.mkdir()

    (bin_dir / "docker").write_text(
        f'#!/usr/bin/env bash\necho "docker $*" >>"{events}"\nif [[ "${{1:-}}" == inspect ]]; then echo "false"; fi\nexit 0\n',
        encoding="utf-8",
    )
    (bin_dir / "docker").chmod(0o755)

    # Stub ssh: when remote cancel runs, signal cancel_started, sleep 1.5s while a second
    # SIGINT + SIGTERM arrive, and check live `peerswarm --json resource status` at BOTH
    # start and end to prove the Spark lease stayed held the entire time!
    (bin_dir / "ssh").write_text(
        f"""#!/usr/bin/env bash
cmd="$*"
if [[ "$cmd" == *"docker image rm"* ]]; then
  echo "SSH_IMAGE_RM $cmd" >>"{events}"
  exit 0
fi
echo "CANCEL_START" >>"{events}"
: >"{cancel_started}"
sleep 1.5
echo "CANCEL_END" >>"{events}"
exit 0
""",
        encoding="utf-8",
    )
    (bin_dir / "ssh").chmod(0o755)

    script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
peerswarm_repo_root() {{ echo "{ws_root}"; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_die() {{ echo "$*" >&2; exit 2; }}
release_peerswarm_bin="{binary}"
release_build_lock_dir="{lock_dir}"
release_build_lock_pid=""
release_build_granted=0
release_build_ticket_seq=""
release_build_borrowed=0
export_mem_lease_active=0
export_mem_drop_deferred=0
build_lease_active=0
seed_lease_active=0
release_drop_last_reason=""
release_preserve_pending=0
seed_host=""
seed_lock_tokens_csv=""
touched_dist_hosts=()
release_staged_mode=""
release_staged_archive=""
release_staged_partial=""
release_leg_log_dir="{log_dir}"
release_ssh_opts=(-o BatchMode=yes)
COORDINATOR_DOCKER_INFERENCE=coord:pending-sig
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending-sig
export_container=exp-sig
remote_dir=/remote/sig
{fns}
trap release_pending_cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

setsid setpriv --pdeathsig TERM "$release_peerswarm_bin" --root "$(peerswarm_repo_root)" resource hold \
  --locks release-build,export-mem,build,sparks:1 \
  --prefer kakapo,cassowary \
  --wait 30 \
  --owner "release-build" \
  --ready-file "$release_build_lock_dir/granted.json" &
release_build_lock_pid=$!
while [[ ! -s "$release_build_lock_dir/granted.json" ]]; do
  kill -0 "$release_build_lock_pid" 2>/dev/null || release_die "hold failed"
  sleep 0.1
done
kill -0 "$release_build_lock_pid" 2>/dev/null || release_die "holder died"
grant_parsed="$(release_parse_grant_json "$release_build_lock_dir/granted.json" "{ws_root}/peerswarm.toml" "")"
IFS=$'\t' read -r release_build_ticket_seq release_build_borrowed seed_host <<<"$grant_parsed"
seed_lock_tokens_csv="$(release_spark_full_lock_csv "$seed_host")"
release_build_granted=1
export_mem_lease_active=1
build_lease_active=1
seed_lease_active=1

leg_coord() {{ sleep 30; }}
cancel_coord() {{ echo "CANCEL_COORD" >>"{events}"; }}
leg_spark() {{ : >"{leg_ready}"; sleep 30; }}
build_supervise "release build" "{log_dir}" 0 \
  coord leg_coord cancel_coord coord.log \
  spark leg_spark release_cancel_remote_build spark.log
"""
    run_env = {**ps_env, "PATH": f"{bin_dir}:{ps_env['PATH']}"}
    proc = subprocess.Popen(
        ["bash", "-c", script],
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not leg_ready.exists():
            assert proc.poll() is None, proc.stderr.read() if proc.stderr else ""
            assert time.monotonic() < deadline
            time.sleep(0.05)

        # 1. Send foreground Ctrl-C (SIGINT to the whole process group!).
        os.killpg(proc.pid, signal.SIGINT)

        # 2. Wait for remote cancellation to begin, then hit with a SECOND Ctrl-C AND SIGTERM!
        deadline = time.monotonic() + 15.0
        while not cancel_started.exists():
            assert proc.poll() is None, proc.stderr.read() if proc.stderr else ""
            assert time.monotonic() < deadline
            time.sleep(0.05)

        # Verify live peerswarm status STILL shows kakapo held during cancellation!
        mid_status = json.loads(
            subprocess.check_output(
                [binary, "--root", str(ws_root), "--json", "resource", "status"],
                env=ps_env,
                text=True,
                timeout=10,
            )
        )
        mid_kakapo = next(r for r in mid_status["resources"] if r["name"] == "kakapo")
        assert mid_kakapo["holders"], f"Ctrl-C prematurely freed kakapo during cancel: {mid_status}"

        os.killpg(proc.pid, signal.SIGINT)
        os.kill(proc.pid, signal.SIGTERM)

        stdout, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 130, (proc.returncode, stdout, stderr)
        assert "no longer owns full lease" not in stderr, stderr
        assert "refusing remote cleanup" not in stderr, stderr
        assert not lock_dir.exists(), "second signal cut teardown short before removing lock dir"

        ev_lines = events.read_text(encoding="utf-8").splitlines()
        assert "CANCEL_START" in ev_lines and "CANCEL_END" in ev_lines, ev_lines
        assert any(line.startswith("SSH_IMAGE_RM ") and "kakapo" in line for line in ev_lines), ev_lines
        assert "== released [kakapo] from ticket #" in stdout, stdout

        # Verify live peerswarm status shows ZERO holders after teardown completes!
        end_status = json.loads(
            subprocess.check_output(
                [binary, "--root", str(ws_root), "--json", "resource", "status"],
                env=ps_env,
                text=True,
                timeout=10,
            )
        )
        leftover = [r["name"] for r in end_status["resources"] if r.get("holders")]
        assert leftover == [], f"orphaned locks after Ctrl-C teardown: {leftover}"
    finally:
        _stop_procs(proc)


def test_build_sh_dead_holder_after_grant_fails_closed(tmp_path: Path):
    """Review #6301 planted fault (c): if the `peerswarm resource hold` process exits right
    after writing `granted.json`, `build.sh` MUST reject it fail-closed with zero SSH/Docker."""
    cfg = tmp_path / "cuteafd.config"
    _write_config(cfg, ALL_8_SPARKS)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.log"
    for tool in ("docker", "ssh", "rsync", "rdmasync"):
        p = bin_dir / tool
        p.write_text(f'#!/bin/sh\necho "{tool} $*" >>"{calls}"\nexit 99\n', encoding="utf-8")
        p.chmod(0o755)
    (bin_dir / "git").write_text(
        '#!/bin/sh\ncase "$*" in *rev-parse*) echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ;; *) exit 0 ;; esac\n',
        encoding="utf-8",
    )
    (bin_dir / "git").chmod(0o755)

    grant = {
        "ticket_seq": 808,
        "borrowed": False,
        "env": {"PEERSWARM_SPARK_HOSTS": "moa"},
        "granted_locks": ["release-build", "export-mem", "build", "moa"],
        "slots": {"release-build": [0], "export-mem": [0], "build": [0], "moa": [0]},
    }
    ps_stub = bin_dir / "peerswarm"
    ps_stub.write_text(
        f"""#!/usr/bin/env python3
import json, pathlib, sys
args = sys.argv[1:]
if "hold" in args:
    ready = pathlib.Path(args[args.index("--ready-file") + 1])
    ready.write_text({json.dumps(grant)!r} + "\\n", encoding="utf-8")
    # Exit immediately after writing granted.json (dead holder!)
    sys.exit(0)
sys.exit(0)
""",
        encoding="utf-8",
    )
    ps_stub.chmod(0o755)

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
        timeout=60,
    )
    assert res.returncode == 2, (res.returncode, res.stdout, res.stderr)
    assert "canonical peerswarm lease holder exited unexpectedly after writing grant" in res.stderr
    assert not calls.exists(), f"dead holder ran external tools: {calls.read_text()}"


def test_build_sh_early_post_grant_failure_initializes_and_guards_remote_dir(tmp_path: Path):
    """Review #6301 planted fault (d):
    1. An early post-grant failure (e.g. `docker info` failing before `remote_dir` is set at
       line 1110, even with a poisoned `remote_dir` env var) runs ZERO SSH (`/.cuteafd-release`
       or `/poisoned/.cuteafd-release`) and cleanly drops the granted seed + local locks.
    2. Calling `release_cancel_remote_build` directly with `remote_dir=""` runs ZERO SSH."""
    cfg = tmp_path / "cuteafd.config"
    _write_config(cfg, ALL_8_SPARKS)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    ssh_log = tmp_path / "ssh.log"
    ps_log = tmp_path / "ps.jsonl"
    grant = {
        "ticket_seq": 909,
        "borrowed": False,
        "env": {"PEERSWARM_SPARK_HOSTS": "moa"},
        "granted_locks": ["release-build", "export-mem", "build", "moa"],
        "slots": {"release-build": [0], "export-mem": [0], "build": [0], "moa": [0]},
    }
    status_json = json.dumps(
        {"resources": [{"name": "moa", "capacity": 1, "holders": [{"seq": 909, "slots": [0]}]}]}
    )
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
    print({status_json!r})
elif "drop" in args:
    print('{{"ok": true}}')
else:
    sys.exit(0)
""",
        encoding="utf-8",
    )
    ps_stub.chmod(0o755)
    (bin_dir / "git").write_text(
        '#!/bin/sh\ncase "$*" in *"rev-parse --show-toplevel"*) exit 1 ;; *rev-parse*) echo aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa ;; *) exit 0 ;; esac\n',
        encoding="utf-8",
    )
    (bin_dir / "git").chmod(0o755)
    # Fail at `docker info` right after grant (before remote_dir is resolved at line 1110).
    (bin_dir / "docker").write_text(
        '#!/usr/bin/env bash\nif [[ "${1:-}" == "info" ]]; then exit 1; fi\nexit 0\n',
        encoding="utf-8",
    )
    (bin_dir / "docker").chmod(0o755)
    (bin_dir / "ssh").write_text(f'#!/bin/sh\necho "ssh $*" >>"{ssh_log}"\nexit 0\n', encoding="utf-8")
    (bin_dir / "ssh").chmod(0o755)

    fake_repo = _make_hermetic_build_repo(tmp_path)
    res = subprocess.run(
        ["bash", str(fake_repo / "build.sh"), "--config", str(cfg), "--scope", "v41-flash-1214-min"],
        env={
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "HOME": str(tmp_path),
            "CUTEAFD_CACHE_ROOT": str(tmp_path / "cache"),
            "PEERSWARM_BIN": str(ps_stub),
            "remote_dir": "/poisoned-env-remote-dir",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 2, (res.returncode, res.stdout, res.stderr)
    assert "local Docker daemon is unavailable" in res.stderr
    assert "unbound variable" not in res.stderr
    assert not ssh_log.exists(), f"early post-grant failure ran SSH: {ssh_log.read_text()}"
    ps_calls = [json.loads(line) for line in ps_log.read_text(encoding="utf-8").splitlines()]
    drop_calls = [c for c in ps_calls if "drop" in c]
    assert any(c[c.index("--locks") + 1] == "moa" for c in drop_calls), drop_calls
    assert any(c[c.index("--locks") + 1] == "build,export-mem" for c in drop_calls), drop_calls

    # Direct guard test: release_cancel_remote_build with empty remote_dir runs ZERO SSH.
    build_text = BUILD_SH.read_text(encoding="utf-8")
    cancel_fn = _extract_fn(build_text, "release_cancel_remote_build")
    direct_ssh_log = tmp_path / "direct-ssh.log"
    direct_bin = tmp_path / "direct-bin"
    direct_bin.mkdir()
    (direct_bin / "ssh").write_text(f'#!/bin/sh\necho "ssh $*" >>"{direct_ssh_log}"\n', encoding="utf-8")
    (direct_bin / "ssh").chmod(0o755)
    direct_res = subprocess.run(
        [
            "bash",
            "-euo",
            "pipefail",
            "-c",
            f"""
release_verify_seed_lease_held() {{ return 0; }}
release_ssh_opts=(-o BatchMode=yes)
seed_host=moa
export_container=exp-909
remote_dir=""
{cancel_fn}
release_cancel_remote_build
""",
        ],
        env={"PATH": f"{direct_bin}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert direct_res.returncode == 0, direct_res.stderr
    assert not direct_ssh_log.exists(), direct_ssh_log.read_text()


def test_build_sh_sigkill_while_queued_terminates_holder_no_orphan_lease(tmp_path: Path):
    """Review #6309 [IMPORTANT #1]: if `build.sh` (or its process group) receives SIGKILL
    while its `setsid setpriv --pdeathsig TERM peerswarm resource hold` is queued behind
    another release-build holder, the kernel immediately delivers SIGTERM to the holder so
    releasing the blocker leaves ZERO orphaned held or queued tickets."""
    binary, ws_root, ps_env = _make_isolated_peerswarm_ws(tmp_path)
    fake_repo = _make_hermetic_build_repo(tmp_path)
    cfg = tmp_path / "cuteafd.config"
    _write_config(cfg, ALL_8_SPARKS)

    blocker_ready = tmp_path / "blocker.json"
    blocker = _spawn_hold(
        binary, ws_root, ps_env, "release-build", blocker_ready, wait=30, owner="blocker-rb"
    )
    build_proc: subprocess.Popen[str] | None = None
    try:
        _wait_for_ready(blocker, blocker_ready)

        build_env = {
            **ps_env,
            "CUTEAFD_CACHE_ROOT": str(tmp_path / "cache"),
            "CUTEAFD_RELEASE_LOCK_TIMEOUT_SECONDS": "60",
        }
        build_proc = subprocess.Popen(
            ["bash", str(fake_repo / "build.sh"), "--config", str(cfg), "--scope", "v41-flash-1214-min"],
            env=build_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )

        # Wait until build.sh's holder appears queued on release-build in live peerswarm status.
        holder_pid: int | None = None
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            assert build_proc.poll() is None, (
                f"build.sh exited early (rc={build_proc.returncode}): "
                f"{build_proc.stderr.read() if build_proc.stderr else ''}"
            )
            st = json.loads(
                subprocess.check_output(
                    [binary, "--root", str(ws_root), "--json", "resource", "status"],
                    env=ps_env,
                    text=True,
                    timeout=10,
                )
            )
            rb = next(r for r in st["resources"] if r["name"] == "release-build")
            queued = rb.get("queued") or []
            if queued:
                holder_pid = int(queued[0]["pid"])
                break
            time.sleep(0.1)
        assert holder_pid is not None, "build.sh holder never appeared in release-build queue"

        # Hard-kill (SIGKILL) build.sh's process group while queued!
        os.killpg(build_proc.pid, signal.SIGKILL)
        build_proc.wait(timeout=10)
        assert build_proc.returncode == -signal.SIGKILL

        # Release the blocker; without `setpriv --pdeathsig TERM`, the orphaned setsid holder
        # would now get granted release-build,build,export-mem,kakapo,kakapo-gpu forever!
        _stop_procs(blocker)
        blocker = None

        # Verify the holder process itself exited promptly via pdeathsig TERM.
        kill_deadline = time.monotonic() + 10.0
        while time.monotonic() < kill_deadline:
            try:
                os.kill(holder_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            try:
                os.kill(holder_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise AssertionError(f"queued holder pid {holder_pid} survived SIGKILL of build.sh!")

        # Verify ZERO held and ZERO queued tickets remain in live peerswarm status.
        clean_deadline = time.monotonic() + 10.0
        leftover_holders: list[str] = []
        leftover_queued: list[str] = []
        while time.monotonic() < clean_deadline:
            end_st = json.loads(
                subprocess.check_output(
                    [binary, "--root", str(ws_root), "--json", "resource", "status"],
                    env=ps_env,
                    text=True,
                    timeout=10,
                )
            )
            leftover_holders = [r["name"] for r in end_st["resources"] if r.get("holders")]
            leftover_queued = [
                r["name"] for r in end_st["resources"] if r.get("queued")
            ] + [
                f"pool:{p['name']}" for p in (end_st.get("pools") or []) if p.get("queued")
            ]
            if not leftover_holders and not leftover_queued:
                break
            time.sleep(0.1)
        assert leftover_holders == [], f"orphaned held locks after SIGKILL while queued: {leftover_holders}"
        assert leftover_queued == [], f"orphaned queued tickets after SIGKILL while queued: {leftover_queued}"
    finally:
        _stop_procs(build_proc, blocker)


def test_build_supervise_cleanup_resets_term_so_timeout_without_k_works(tmp_path: Path):
    """Review #6309 [IMPORTANT #2]: `build_supervise_cleanup` sets `trap '' INT TERM` so a
    second signal cannot abort cleanup, but must run each callback in `(trap - TERM; "$callback")`
    so callers running `timeout 30 ssh` without `-k` (wip.sh:2046, build-dev-images.sh:165)
    still terminate hung children on SIGTERM while keeping SIGINT ignored during cancellation."""
    sup_text = BUILD_SUPERVISION_SH.read_text(encoding="utf-8")
    assert '(trap - TERM; "$callback")' in sup_text

    # 1. Root-shell and subshell `( build_supervise ... )` leg failure: `timeout 1` (NO `-k`)
    #    must terminate a 30s sleeping child promptly with exit 124 instead of hanging 30s.
    for mode, call_line in (
        ("root", 'build_supervise "term-reset" "{logs}" 0 a leg_fail cancel_noop a.log b leg_slow cancel_timed b.log'),
        ("subshell", '( build_supervise "term-reset" "{logs}" 0 a leg_fail cancel_noop a.log b leg_slow cancel_timed b.log )'),
    ):
        logs = tmp_path / f"logs-{mode}"
        cb_log = tmp_path / f"cb-{mode}.log"
        script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
leg_fail() {{ exit 9; }}
leg_slow() {{ sleep 30; }}
cancel_noop() {{ :; }}
cancel_timed() {{
  rc=0
  timeout 1 "{sys.executable}" -c "import time; time.sleep(30)" || rc=$?
  echo "CALLBACK_RC=$rc" >"{cb_log}"
  return 0
}}
{call_line.format(logs=logs)}
"""
        t0 = time.monotonic()
        res = subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=15)
        elapsed = time.monotonic() - t0
        assert res.returncode == 2, (mode, res.returncode, res.stderr)
        assert elapsed < 8.0, f"{mode}: callback hung ignoring SIGTERM ({elapsed:.2f}s)"
        assert cb_log.read_text(encoding="utf-8").strip() == "CALLBACK_RC=124"

    # 2. Ctrl-C during supervision + a SECOND Ctrl-C while callback is running:
    #    INT stays ignored inside the callback (not killed by 130) while `timeout 1`
    #    still terminates the sleeping child via SIGTERM (rc=124)!
    sig_logs = tmp_path / "logs-sig"
    sig_ready = tmp_path / "sig-ready"
    cb_started = tmp_path / "cb-started"
    cb_sig_log = tmp_path / "cb-sig.log"
    sig_script = f"""set -euo pipefail
source "{BUILD_SUPERVISION_SH}"
release_die() {{ echo "$*" >&2; exit 2; }}
leg_wait() {{ : >"{sig_ready}"; sleep 30; }}
cancel_timed() {{
  : >"{cb_started}"
  rc=0
  timeout 1 "{sys.executable}" -c "import time; time.sleep(30)" || rc=$?
  echo "CALLBACK_RC=$rc" >"{cb_sig_log}"
  return 0
}}
build_supervise "term-reset-sig" "{sig_logs}" 0 a leg_wait cancel_timed a.log
"""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        ["bash", "-c", sig_script],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 10.0
        while not sig_ready.exists():
            assert proc.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        os.killpg(proc.pid, signal.SIGINT)
        while not cb_started.exists():
            assert proc.poll() is None
            assert time.monotonic() < deadline
            time.sleep(0.05)
        # Send a second Ctrl-C while the callback is waiting on `timeout 1`.
        os.killpg(proc.pid, signal.SIGINT)
        _out, err = proc.communicate(timeout=15)
        elapsed = time.monotonic() - t0
        assert proc.returncode == 130, (proc.returncode, err)
        assert elapsed < 8.0, f"Ctrl-C callback hung ignoring SIGTERM ({elapsed:.2f}s)"
        assert cb_sig_log.read_text(encoding="utf-8").strip() == "CALLBACK_RC=124"
    finally:
        _stop_procs(proc)


def test_release_drop_locks_ctrl_c_uses_setsid_and_never_fences_live_ticket(tmp_path: Path):
    """Review #6309 [IMPORTANT #3]: Ctrl-C during `release_drop_locks` must not interrupt
    `peerswarm resource drop` mid-transaction (which would fence the ticket with a stale
    partial-release reservation and strand remaining locks until `--force`)."""
    binary, ws_root, ps_env = _make_isolated_peerswarm_ws(tmp_path)
    build_text = BUILD_SH.read_text(encoding="utf-8")
    assert 'setsid --wait "${cmd[@]}"' in build_text

    fns = "\n".join(
        _extract_fn(build_text, name)
        for name in (
            "release_spark_lock_tokens",
            "release_spark_full_lock_csv",
            "release_record_touched_host",
            "release_remove_touched_host",
            "release_load_staged_archive_marker",
            "release_cleanup_staged_archive",
            "release_parse_grant_json",
            "release_verify_seed_lease_held",
            "release_cancel_remote_build",
            "release_drop_locks",
            "release_pending_cleanup",
        )
    )

    # Slow `docker inspect` stub: signals `drop_in_flight` and sleeps 1.2s inside
    # `peerswarm resource drop --container ...` so SIGINT hits right in the reservation window!
    drop_bin = tmp_path / "drop-bin"
    drop_bin.mkdir()
    drop_in_flight = tmp_path / "drop.in_flight"
    (drop_bin / "docker").write_text(
        f"""#!/usr/bin/env bash
if [[ "${{1:-}}" == "inspect" ]]; then
  if [[ ! -f "{drop_in_flight}" ]]; then
    : >"{drop_in_flight}"
    sleep 1.2
  fi
  echo "false"
fi
exit 0
""",
        encoding="utf-8",
    )
    (drop_bin / "docker").chmod(0o755)
    (drop_bin / "ssh").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (drop_bin / "ssh").chmod(0o755)

    lock_dir = tmp_path / "lock-dir"
    lock_dir.mkdir()
    log_dir = tmp_path / "log-dir"
    log_dir.mkdir()
    script = f"""set -euo pipefail
peerswarm_repo_root() {{ echo "{ws_root}"; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_die() {{ echo "$*" >&2; exit 2; }}
release_peerswarm_bin="{binary}"
release_build_lock_dir="{lock_dir}"
release_build_lock_pid=""
release_build_granted=0
release_build_ticket_seq=""
release_build_borrowed=0
export_mem_lease_active=0
export_mem_drop_deferred=0
build_lease_active=0
seed_lease_active=0
release_drop_last_reason=""
release_preserve_pending=0
seed_host=""
seed_lock_tokens_csv=""
touched_dist_hosts=()
release_staged_mode=""
release_staged_archive=""
release_staged_partial=""
release_leg_log_dir="{log_dir}"
release_ssh_opts=(-o BatchMode=yes)
COORDINATOR_DOCKER_INFERENCE=coord:pending-drop
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending-drop
export_container=exp-drop
remote_dir=""
{fns}
trap release_pending_cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

setsid setpriv --pdeathsig TERM "$release_peerswarm_bin" --root "$(peerswarm_repo_root)" resource hold \
  --locks release-build,export-mem,build,sparks:1 \
  --prefer kakapo,cassowary \
  --wait 30 \
  --owner "release-build" \
  --ready-file "$release_build_lock_dir/granted.json" &
release_build_lock_pid=$!
while [[ ! -s "$release_build_lock_dir/granted.json" ]]; do
  kill -0 "$release_build_lock_pid" 2>/dev/null || release_die "hold failed"
  sleep 0.05
done
grant_parsed="$(release_parse_grant_json "$release_build_lock_dir/granted.json" "{ws_root}/peerswarm.toml" "")"
IFS=$'\t' read -r release_build_ticket_seq release_build_borrowed seed_host <<<"$grant_parsed"
seed_lock_tokens_csv="$(release_spark_full_lock_csv "$seed_host")"
release_build_granted=1
export_mem_lease_active=1
build_lease_active=1
seed_lease_active=1

release_drop_locks --container "$export_container-coordinator" -- export-mem
echo "SHOULD_NOT_REACH_AFTER_DEFERRED_INT"
"""
    run_env = {**ps_env, "PATH": f"{drop_bin}:{ps_env['PATH']}"}
    proc = subprocess.Popen(
        ["bash", "-c", script],
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 15.0
        while not drop_in_flight.exists():
            assert proc.poll() is None, proc.stderr.read() if proc.stderr else ""
            assert time.monotonic() < deadline
            time.sleep(0.05)

        # Send foreground Ctrl-C (process-group SIGINT) right while `peerswarm resource drop` is in-flight!
        os.killpg(proc.pid, signal.SIGINT)
        stdout, stderr = proc.communicate(timeout=20)
        assert proc.returncode == 130, (proc.returncode, stdout, stderr)
        assert "== released [export-mem] from ticket #" in stdout, (stdout, stderr)
        assert "SHOULD_NOT_REACH_AFTER_DEFERRED_INT" not in stdout, stdout
        assert "stale partial release" not in stderr.lower(), stderr
        assert "fenced" not in stderr.lower(), stderr
        assert not lock_dir.exists()

        # Verify ZERO holders/fences remain and an immediate full acquire succeeds without --force!
        end_st = json.loads(
            subprocess.check_output(
                [binary, "--root", str(ws_root), "--json", "resource", "status"],
                env=ps_env,
                text=True,
                timeout=10,
            )
        )
        leftover = [r["name"] for r in end_st["resources"] if r.get("holders")]
        assert leftover == [], f"locks stranded/fenced after Ctrl-C during drop: {leftover}"
        reacquire_ready = tmp_path / "reacquire.json"
        reacquire = _spawn_hold(
            binary,
            ws_root,
            ps_env,
            "release-build,export-mem,build,kakapo,kakapo-gpu",
            reacquire_ready,
            wait=0,
            owner="post-drop-check",
        )
        try:
            _wait_for_ready(reacquire, reacquire_ready)
        finally:
            _stop_procs(reacquire)
    finally:
        _stop_procs(proc)

    # Also confirm release_drop_locks preserves already-ignored INT/TERM traps (cleanup context).
    preserve_script = f"""set -euo pipefail
peerswarm_repo_root() {{ echo "{ws_root}"; }}
release_peerswarm_bin="{tmp_path / 'ok_ps'}"
release_build_lock_dir="{tmp_path}"
release_build_granted=1
release_build_ticket_seq=1
release_build_borrowed=0
export_mem_lease_active=1
export_mem_drop_deferred=0
build_lease_active=0
seed_lease_active=0
seed_host=kakapo
{fns}
trap '' INT TERM
release_drop_locks -- export-mem
[[ "$(trap -p INT)" == "trap -- '' SIGINT" ]]
[[ "$(trap -p TERM)" == "trap -- '' SIGTERM" ]]
"""
    ok_ps = tmp_path / "ok_ps"
    ok_ps.write_text('#!/bin/sh\necho \'{"ok":true}\'\n', encoding="utf-8")
    ok_ps.chmod(0o755)
    pres_res = subprocess.run(["bash", "-c", preserve_script], capture_output=True, text=True, timeout=15)
    assert pres_res.returncode == 0, pres_res.stdout + "\n" + pres_res.stderr


def test_release_cleanup_timeout_kill_after_bounds_hung_ssh_and_docker_under_sigign(tmp_path: Path):
    """Review #6309 [NIT #1] & missed planted fault (a): under `trap '' INT TERM` (the exact
    signal state of `release_pending_cleanup`), `ssh` and `docker` inherit `SIG_IGN` on TERM,
    so every remote stop and local Docker cleanup call MUST pass `-k` to `timeout` to escalate
    to `SIGKILL` instead of hanging forever."""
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
            "release_cancel_remote_build",
            "release_drop_locks",
            "release_pending_cleanup",
        )
    )
    real_timeout = shutil.which("timeout")
    assert real_timeout is not None

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    timeout_log = tmp_path / "timeout.log"
    # Thin `timeout` shim: logs exact argv verbatim and only shrinks durations (`30 -> 1`,
    # `20 -> 1`, `2 -> 1`) while preserving flags (including `-k`) identically to real `timeout`.
    # If `-k 2` is removed from `release_cancel_remote_build` or `release_pending_cleanup`,
    # real `timeout` sends only SIGTERM (ignored via SIG_IGN) and hangs for the full 30s!
    (bin_dir / "timeout").write_text(
        f"""#!/usr/bin/env python3
import os, pathlib, sys
args = sys.argv[1:]
with pathlib.Path({str(timeout_log)!r}).open("a", encoding="utf-8") as fh:
    fh.write(" ".join(args) + "\\n")
out = []
i = 0
seen_duration = False
while i < len(args):
    tok = args[i]
    if not seen_duration and tok in ("-k", "--kill-after") and i + 1 < len(args):
        out.extend([tok, "1"])
        i += 2
        continue
    if not seen_duration and not tok.startswith("-"):
        out.append("1")
        seen_duration = True
        i += 1
        continue
    out.append(tok)
    i += 1
os.execv({real_timeout!r}, [{real_timeout!r}, *out])
""",
        encoding="utf-8",
    )
    (bin_dir / "timeout").chmod(0o755)
    (bin_dir / "ssh").write_text("#!/usr/bin/env bash\nexec sleep 30\n", encoding="utf-8")
    (bin_dir / "ssh").chmod(0o755)
    (bin_dir / "docker").write_text("#!/usr/bin/env bash\nexec sleep 30\n", encoding="utf-8")
    (bin_dir / "docker").chmod(0o755)
    ps_stub = bin_dir / "peerswarm"
    ps_stub.write_text('#!/bin/sh\necho \'{"ok":true}\'\n', encoding="utf-8")
    ps_stub.chmod(0o755)

    # 1. Planted fault (a): `release_cancel_remote_build` under `trap '' INT TERM` kills hung `ssh`
    #    via `-k 2` -> SIGKILL (exit 137) promptly instead of hanging 30s!
    remote_script = f"""set -euo pipefail
release_verify_seed_lease_held() {{ return 0; }}
release_ssh_opts=(-o BatchMode=yes)
seed_host=kakapo
export_container=exp-hang
remote_dir=/remote/hang
{fns}
trap '' INT TERM
release_cancel_remote_build
"""
    t0 = time.monotonic()
    res_remote = subprocess.run(
        ["bash", "-c", remote_script],
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=15,
    )
    elapsed_remote = time.monotonic() - t0
    assert res_remote.returncode == 137, (res_remote.returncode, res_remote.stderr)
    assert elapsed_remote < 6.0, f"remote stop hung under SIG_IGN ({elapsed_remote:.2f}s)"
    remote_timeouts = timeout_log.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("-k 2 30 ssh ") for line in remote_timeouts), remote_timeouts

    # 2. [NIT #1]: `release_pending_cleanup` bounds BOTH local `docker rm -f` / `docker image rm`
    #    AND remote `release_cancel_remote_build` / `ssh docker image rm` with `timeout -k 2 30`
    #    so hung Docker + hung SSH still exit cleanly within seconds!
    timeout_log.unlink()
    lock_dir = tmp_path / "lock-hang"
    lock_dir.mkdir()
    (lock_dir / "granted.json").write_text('{"ticket_seq": 612}\n', encoding="utf-8")
    cleanup_script = f"""set -euo pipefail
peerswarm_repo_root() {{ echo "{REPO}"; }}
release_is_lan_seed() {{ [[ "$1" == kakapo || "$1" == cassowary ]]; }}
release_verify_seed_lease_held() {{ return 0; }}
release_peerswarm_bin="{ps_stub}"
release_build_lock_dir="{lock_dir}"
release_build_lock_pid=""
release_build_granted=1
release_build_ticket_seq=612
release_build_borrowed=0
release_preserve_pending=0
export_mem_lease_active=0
export_mem_drop_deferred=0
build_lease_active=0
seed_lease_active=1
seed_host=kakapo
seed_lock_tokens_csv=kakapo,kakapo-gpu
touched_dist_hosts=()
release_staged_mode=""
release_staged_archive=""
release_staged_partial=""
release_leg_log_dir="{tmp_path}"
release_ssh_opts=(-o BatchMode=yes)
coordinator_container=coord-hang
export_container=exp-hang
remote_dir=/remote/hang
COORDINATOR_DOCKER_INFERENCE=coord:pending-hang
SPARK_EXPERT_DOCKER_INFERENCE=spark:pending-hang
{fns}
trap release_pending_cleanup EXIT
exit 7
"""
    t0 = time.monotonic()
    res_cleanup = subprocess.run(
        ["bash", "-c", cleanup_script],
        env={"PATH": f"{bin_dir}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        timeout=20,
    )
    elapsed_cleanup = time.monotonic() - t0
    assert res_cleanup.returncode == 7, (res_cleanup.returncode, res_cleanup.stderr)
    assert elapsed_cleanup < 14.0, f"release_pending_cleanup hung on Docker/SSH ({elapsed_cleanup:.2f}s)"
    cleanup_timeouts = timeout_log.read_text(encoding="utf-8").splitlines()
    assert any(line.startswith("-k 2 30 docker rm -f coord-hang") for line in cleanup_timeouts), cleanup_timeouts
    assert any(line.startswith("-k 2 30 docker image rm coord:pending-hang") for line in cleanup_timeouts), cleanup_timeouts
    assert sum(1 for line in cleanup_timeouts if line.startswith("-k 2 30 ssh ")) == 2, cleanup_timeouts
