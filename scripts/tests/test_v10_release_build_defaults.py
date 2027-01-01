"""#1625: v10 release build defaults (FITQ_RAGGED, FITQ_DENSE_CODES, FITQ2_VISION_AOT) and V4.1 FITQ 2.0 target-only roster."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import threading

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = ROOT / "build.sh"
BUILD_RELEASE_ARTIFACTS = ROOT / "scripts/build/build-release-artifacts.sh"
RELEASE_SCOPE = ROOT / "scripts/build/release-scope.py"
V10_MATRIX = ROOT / "scripts/bench/release-smoke-v10.json"
V10_SUPPLEMENTAL_MATRIX = ROOT / "scripts/bench/release-smoke-v10-supplemental.json"
V7_MATRIX = ROOT / "scripts/bench/release-smoke-v7.json"

NEMOCHONK_NANO_FITQ_M = (
    "nemochonk_nano:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"
)
NEMOCHONK_NANO_FITQ_X = (
    "nemochonk_nano:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5"
    "4q3k4p5q3k5q3k5p5q4k6-fitq"
)
NEMOCHONK_FLASH_FITQ_M = (
    "nemochonk_flash:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"
)
NEMOCHONK_FLASH_FITQ_X = (
    "nemochonk_flash:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5"
    "4q3k4p5q3k5q3k5p5q4k6-fitq"
)
HY4F_FITQ_X = (
    "hy4f:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5"
    "4q3k4p5q3k5q3k5p5q4k6-fitq"
)
GLM54_FITQ_M = (
    "glm:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"
)
GLM54_FITQ_X = (
    "glm:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5"
    "4q3k4p5q3k5q3k5p5q4k6-fitq"
)
LING33_FITQ_M = (
    "ling33_clamp10:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq;"
    "ling33_unclamped:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"
)
LING33_FITQ_X = (
    "ling33_clamp10:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5"
    "4q3k4p5q3k5q3k5p5q4k6-fitq;"
    "ling33_unclamped:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5"
    "4q3k4p5q3k5q3k5p5q4k6-fitq"
)
V41_FITQ_M = (
    "v41:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"
)
V41_FITQ_X = (
    "v41:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5"
    "4q3k4p5q3k5q3k5p5q4k6-fitq"
)
ALL_FITQ_DENSE_CODES = (
    "fq0p5;fq0p75;fq1;fq1p25;fq1p5;fq1p75;fq2;fq2p5;fq3;fq3p5;fq4;fq4p5;fq5;fq5p5"
)


def _read_config(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip("\"'")
    return out


def _stub_tools(tmp_path: Path) -> Path:
    """Minimal tool stubs for build.sh --dry-run (never invokes Docker/SSH)."""
    stub_bin = tmp_path / "bin"
    stub_bin.mkdir(parents=True, exist_ok=True)
    for name in ("docker", "ssh", "rsync", "sha256sum", "install"):
        target = stub_bin / name
        if target.exists() or target.is_symlink():
            continue
        real = shutil.which(name)
        if real:
            target.symlink_to(real)
        else:
            target.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
            target.chmod(0o755)
    return stub_bin


def _dry_run_config(tmp_path: Path) -> Path:
    cfg = tmp_path / "test.config"
    cfg.write_text(
        "COORDINATOR_DOCKER_INFERENCE=ghcr.io/tpurtell/cuteafd-coordinator:v10-test\n"
        "SPARK_EXPERT_DOCKER_INFERENCE=ghcr.io/tpurtell/cuteafd-spark-expert:v10-test\n"
        "SPARK_COUNT=1\n"
        "SPARK_0_HOST=spark-0.example\n"
        "SPARK_0_LANE_A=192.0.2.1\n",
        encoding="utf-8",
    )
    return cfg


_DRY_RUN_CACHE_DIR: Path | None = None


@pytest.fixture(autouse=True, scope="module")
def _init_dry_run_cache_dir(tmp_path_factory: pytest.TempPathFactory):
    """Share immutable read-only build.sh --dry-run outputs across tests and xdist workers within one pytest session."""
    global _DRY_RUN_CACHE_DIR
    base = tmp_path_factory.getbasetemp()
    session_root = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache_dir = session_root / "_v10_build_dry_run_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    _DRY_RUN_CACHE_DIR = cache_dir
    return cache_dir


def _normalize_dry_run_env_key(
    tmp_path: Path, extra_env: dict[str, str | None] | None
) -> tuple[tuple[str, str | None], ...] | None:
    if not extra_env:
        return ()
    allowed_roots = (tmp_path, tmp_path.parent)
    items: list[tuple[str, str | None]] = []
    for key in sorted(extra_env):
        val = extra_env[key]
        if isinstance(val, str):
            p = Path(val)
            if p.is_absolute() and any(p.is_relative_to(root) for root in allowed_roots):
                # Only normalize guaranteed-empty (or nonexistent) per-test offline dirs; unique fixture paths stay uncached.
                if not p.exists() or (p.is_dir() and not any(p.iterdir())):
                    val = f"<empty-dir:{p.name}>"
                else:
                    return None
        items.append((key, val))
    return tuple(items)


def _run_build_dry_run(
    tmp_path: Path,
    *,
    matrix: Path | None,
    scope: str,
    extra_env: dict[str, str | None] | None = None,
) -> subprocess.CompletedProcess[str]:
    cache_dir = _DRY_RUN_CACHE_DIR
    cache_key: str | None = None
    matrix_is_temp = matrix is not None and str(matrix).startswith(str(tmp_path))
    if cache_dir is not None and not matrix_is_temp:
        norm_env = _normalize_dry_run_env_key(tmp_path, extra_env)
        if norm_env is not None:
            payload = json.dumps(
                [str(matrix) if matrix is not None else None, scope, norm_env],
                sort_keys=True,
            )
            cache_key = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _execute() -> subprocess.CompletedProcess[str]:
        stub_bin = _stub_tools(tmp_path)
        cfg = _dry_run_config(tmp_path)
        env = {
            k: v
            for k, v in minimal_env().items()
            if not k.startswith("CUTEAFD_RELEASE_")
        }
        env["PATH"] = f"{stub_bin}:{os.environ['PATH']}"
        if matrix is not None:
            env["CUTEAFD_RELEASE_MATRIX"] = str(matrix)
        if extra_env:
            for key, value in extra_env.items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
        return subprocess.run(
            ["bash", str(BUILD_SH), "--config", str(cfg), "--scope", scope, "--dry-run"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=300,  # The full v10 scope takes about 63 s on an idle host and far longer beside other suites.
        )

    if cache_key is None:
        return _execute()
    cache_file = cache_dir / f"{cache_key}.json"
    lock_file = cache_dir / f"{cache_key}.lock"
    with lock_file.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        if cache_file.is_file():
            data = json.loads(cache_file.read_text(encoding="utf-8"))
            return subprocess.CompletedProcess(
                args=["bash", str(BUILD_SH), "--scope", scope, "--dry-run"],
                returncode=data["returncode"],
                stdout=data["stdout"],
                stderr=data["stderr"],
            )
        res = _execute()
        tmp_file = cache_dir / f"{cache_key}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_file.write_text(
            json.dumps({"returncode": res.returncode, "stdout": res.stdout, "stderr": res.stderr}),
            encoding="utf-8",
        )
        os.replace(tmp_file, cache_file)
        return res


def _extract_exported_var(stdout: str, var: str) -> str:
    matches = [
        line for line in stdout.splitlines()
        if line.startswith(f"export {var}=")
    ]
    assert len(matches) == 1, f"expected one `export {var}=...` line, got {matches!r}\n{stdout}"
    raw_rhs = matches[0].split("=", 1)[1]
    if "$" not in raw_rhs and "`" not in raw_rhs:
        parts = shlex.split(raw_rhs)
        if len(parts) <= 1:
            return parts[0] if parts else ""
    # Fall back to bash for ANSI-C $'...' or complex quoting.
    res = subprocess.run(
        ["bash", "-euc", f"{matches[0]}; printf '%s' \"${{{var}}}\""],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def test_v10_smoke_v41_entries_draft_with_dspark() -> None:
    """#1658: the V4.1 FITQ 2.0 cards draft with dSpark from the default source, as the official ones do."""
    matrix = json.loads(V10_MATRIX.read_text(encoding="utf-8"))
    by_name = {entry["name"]: entry for entry in matrix["entries"]}

    fitq_entries = (
        ("v41-flash-1214-fitq2-2.60bpw-min", "examples/configs/v41-flash-1214-min.config"),
        ("v41-flash-1214-fitq2-2.60bpw-max", "examples/configs/v41-flash-1214-max.config"),
        ("v41-flash-1214-fitq2-3.25bpw-min", "examples/configs/v41-flash-1214-min.config"),
        ("v41-flash-1214-fitq2-3.25bpw-max", "examples/configs/v41-flash-1214-max.config"),
    )
    for name, expected_cfg in fitq_entries:
        entry = by_name[name]
        assert entry["family"] == "deepseek_v41"
        assert entry["config"] == expected_cfg
        assert entry["set"]["SPECULATOR"] == "dspark" and "SPECULATOR_MODEL_ID" not in entry["set"], name
        effective = {**_read_config(ROOT / entry["config"]), **matrix["defaults"]["set"], **entry["set"]}
        assert effective["SPECULATOR"] == "dspark", name

    for official in ("v41-flash-1214-min", "v41-flash-1214-max", "v41-flash-1214-exl3-max"):
        entry = by_name[official]
        assert entry["set"]["SPECULATOR"] == "dspark", official
        effective = {**_read_config(ROOT / entry["config"]), **matrix["defaults"]["set"], **entry["set"]}
        assert effective["SPECULATOR"] == "dspark", official

    for cfg_rel in ("examples/configs/v41-flash-1214-min.config", "examples/configs/v41-flash-1214-max.config"):
        assert _read_config(ROOT / cfg_rel)["SPECULATOR"] == "dspark", cfg_rel


def test_build_sh_dry_run_fitq_ragged_defaults_and_overrides(tmp_path: Path) -> None:
    """build.sh defaults CUTEAFD_RELEASE_FITQ_RAGGED=nemochonk_flash iff NemoChonk FITQ is in scope."""
    # 1. Explicit scope with NemoChonk-Flash FITQ expert family -> defaults to nemochonk_flash.
    res = _run_build_dry_run(
        tmp_path,
        matrix=V10_MATRIX,
        scope="explicit",
        extra_env={
            "CUTEAFD_RELEASE_NEMOCHONK_AOT": "ON",
            "CUTEAFD_RELEASE_EXPERT_FAMILIES": NEMOCHONK_FLASH_FITQ_X,
            "CUTEAFD_RELEASE_FITQ_RAGGED": None,
        },
    )
    assert res.returncode == 0, res.stderr
    assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == "nemochonk_flash"

    # 2. Explicit empty override (`CUTEAFD_RELEASE_FITQ_RAGGED=""`) stays empty even when NemoChonk FITQ is in scope.
    res_empty = _run_build_dry_run(
        tmp_path,
        matrix=V10_MATRIX,
        scope="explicit",
        extra_env={
            "CUTEAFD_RELEASE_NEMOCHONK_AOT": "ON",
            "CUTEAFD_RELEASE_EXPERT_FAMILIES": NEMOCHONK_FLASH_FITQ_X,
            "CUTEAFD_RELEASE_FITQ_RAGGED": "",
        },
    )
    assert res_empty.returncode == 0, res_empty.stderr
    assert _extract_exported_var(res_empty.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == ""

    # 3. Custom comma-separated override normalizes to semicolons.
    res_custom = _run_build_dry_run(
        tmp_path,
        matrix=V10_MATRIX,
        scope="explicit",
        extra_env={
            "CUTEAFD_RELEASE_NEMOCHONK_AOT": "ON",
            "CUTEAFD_RELEASE_EXPERT_FAMILIES": NEMOCHONK_FLASH_FITQ_X,
            "CUTEAFD_RELEASE_FITQ_RAGGED": "nemochonk_flash,glmf",
        },
    )
    assert res_custom.returncode == 0, res_custom.stderr
    assert _extract_exported_var(res_custom.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == "nemochonk_flash;glmf"

    # 4. Narrowed non-NemoChonk scope (and NemoChonk MXFP4-only scope) keep FITQ_RAGGED empty.
    for scope, extra in (
        ("lfm3-1.7b-nvfp4-min", {}),
        ("nemochonk-flash-mxfp4-min", {}),
        ("explicit", {"CUTEAFD_RELEASE_EXPERT_FAMILIES": "nemochonk_flash:mxfp4;glmf:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"}),
    ):
        res_narrow = _run_build_dry_run(
            tmp_path,
            matrix=V10_MATRIX,
            scope=scope,
            extra_env={"CUTEAFD_RELEASE_FITQ_RAGGED": None, **extra},
        )
        assert res_narrow.returncode == 0, f"{scope}: {res_narrow.stderr}"
        assert _extract_exported_var(res_narrow.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == "", scope

    # 5. Narrowed NemoChonk MXFP4 scope still derives all 14 FITQ_DENSE_CODES (including fq4p5;fq5;fq5p5).
    res_nc_mxfp4 = _run_build_dry_run(tmp_path, matrix=V10_MATRIX, scope="nemochonk-flash-mxfp4-min")
    assert res_nc_mxfp4.returncode == 0, res_nc_mxfp4.stderr
    assert _extract_exported_var(res_nc_mxfp4.stdout, "CUTEAFD_RELEASE_FITQ_DENSE_CODES") == ALL_FITQ_DENSE_CODES

    # 6. Invalid CUTEAFD_RELEASE_FITQ_RAGGED fails closed in dry-run (including trailing semicolons).
    for bad in ("bogus", "nemochonk_flash;bogus", "nemochonk_flash;", ";nemochonk_flash"):
        res_bad = _run_build_dry_run(
            tmp_path,
            matrix=V10_MATRIX,
            scope="lfm3-1.7b-nvfp4-min",
            extra_env={"CUTEAFD_RELEASE_FITQ_RAGGED": bad},
        )
        assert res_bad.returncode == 2, f"expected refusal for {bad!r}, got rc={res_bad.returncode}"
        assert "CUTEAFD_RELEASE_FITQ_RAGGED" in res_bad.stderr, bad


def test_build_sh_dry_run_v10_nemo_34bpw_cards_when_snapshot_mounted(tmp_path: Path) -> None:
    """When the mounted v10 NemoChonk 3.4bpw snapshot is present, both min and max enable ragged + dense codes."""
    snap = (
        Path("/mnt/sparknest/hf-home/hub")
        / "models--wrldsuksgo2mars--NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros"
        / "snapshots/a659b4786b26c18dcf028e117ac506f8d60a574d"
    )
    if not snap.is_dir():
        pytest.skip("NemoChonk 3.4bpw-no-zeros snapshot not mounted")
    mounted_env: dict[str, str | None] = {
        "CUTEAFD_NAMESPACE_ROOT": "/mnt/sparknest",
        "HF_HOME": "/mnt/sparknest/hf-home",
        "HF_HUB_OFFLINE": "1",
    }
    calls = (
        ("all", V10_MATRIX, "all", {**mounted_env, "CUTEAFD_RELEASE_FITQ2_VISION_AOT": None}),
        ("v7", V7_MATRIX, "all", mounted_env),
        ("min", V10_MATRIX, "nemochonk-flash-fitq2-3.4bpw-no-zeros-min", mounted_env),
        ("max", V10_MATRIX, "nemochonk-flash-fitq2-3.4bpw-no-zeros-max", mounted_env),
        ("optout", V10_MATRIX, "nemochonk-flash-fitq2-3.4bpw-no-zeros-max", {**mounted_env, "CUTEAFD_RELEASE_FITQ_RAGGED": ""}),
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            tag: pool.submit(_run_build_dry_run, tmp_path / tag, matrix=mat, scope=sc, extra_env=env)
            for tag, mat, sc, env in calls
        }
        results = {tag: fut.result() for tag, fut in futs.items()}

    for tag in ("min", "max", "all"):
        res = results[tag]
        assert res.returncode == 0, f"{tag}: {res.stderr}"
        assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_NEMOCHONK_AOT") == "ON"
        assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == "nemochonk_flash"
        dense = _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_FITQ_DENSE_CODES")
        assert {"fq4p5", "fq5", "fq5p5"} <= set(dense.split(";")), dense

    # Explicit empty override disables FITQ_RAGGED even on a NemoChonk 3.4bpw card scope.
    res_optout = results["optout"]
    assert res_optout.returncode == 0, res_optout.stderr
    assert _extract_exported_var(res_optout.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == ""

    # Historical v7 matrix (no NemoChonk FITQ experts) keeps FITQ_RAGGED empty.
    res_v7 = results["v7"]
    assert res_v7.returncode == 0, res_v7.stderr
    assert _extract_exported_var(res_v7.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == ""


@pytest.mark.parametrize("ragged_value", ["nemochonk_flash", "nemochonk_flash;glmf", ""])
def test_build_sh_forwards_fitq_ragged_to_both_coordinator_and_spark_containers(
    tmp_path: Path, ragged_value: str
) -> None:
    """Execute build.sh's real coordinator docker run and Spark remote heredoc export blocks."""
    build_text = BUILD_SH.read_text(encoding="utf-8")

    # 1. Coordinator docker run block.
    coord_start = build_text.index('timeout --foreground "$export_timeout" docker run --rm --name "$coordinator_export_container"')
    coord_end = build_text.index("coordinator_export_status=$?", coord_start) + len("coordinator_export_status=$?")
    coord_block = build_text[coord_start:coord_end]

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir(parents=True, exist_ok=True)
    docker_stub = stub_bin / "docker"
    docker_stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    docker_stub.chmod(0o755)

    coord_script = f"""set -euo pipefail
export_timeout=30
timeout() {{ shift 2; "$@"; }}
coordinator_export_container=coord-test
PEERSWARM_EPHEMERAL_ARGS=()
release_export_memory_args=()
release_build_user_args=(--user 1000:1000)
compiler_cache_args=()
export_cache_args=()
coordinator_experts="{NEMOCHONK_FLASH_FITQ_X}"
bf16_families=
audio_aot=ON
coordinator_native_build_env_args=()
release_export_jobs_env_args=()
release_build_root_args=()
release_source_dir=/src
artifact_dir=/out
COORDINATOR_DOCKER_DEV=dev:coord
coordinator_export_status=0
{coord_block}
"""
    coord_env = {
        **minimal_env(),
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
        "CUTEAFD_RELEASE_FITQ_RAGGED": ragged_value,
        "CUTEAFD_RELEASE_FITQ_DENSE_CODES": "fq4p5;fq5;fq5p5",
        "CUTEAFD_RELEASE_NEMOCHONK_AOT": "ON",
    }
    coord_res = subprocess.run(["bash", "-c", coord_script], env=coord_env, capture_output=True, text=True, check=True)
    coord_argv = coord_res.stdout.splitlines()
    assert coord_argv.count(f"CUTEAFD_RELEASE_FITQ_RAGGED={ragged_value}") == 1
    assert coord_argv.count("CUTEAFD_RELEASE_FITQ_DENSE_CODES=fq4p5;fq5;fq5p5") == 1

    # 2. Spark remote heredoc (`eval` of base64 release_scope_exports + docker run).
    spark_fn_start = build_text.index("build_spark_release_leg() {")
    remote_start = build_text.index("<<'REMOTE'\n", spark_fn_start) + len("<<'REMOTE'\n")
    remote_end = build_text.index("\nREMOTE\n", remote_start)
    remote_body = build_text[remote_start:remote_end]

    fake_remote = tmp_path / "remote"
    (fake_remote / "scripts/build").mkdir(parents=True)
    (fake_remote / "scripts/build/build-caches.sh").write_text(
        "cuteafd_build_cache_defaults() { :; }\n"
        "cuteafd_build_cache_docker_args() { printf -- '-e\\nCACHE_STUB=1\\n'; }\n"
        "cuteafd_export_cache_docker_args() { printf -- '-e\\nEXPORT_STUB=1\\n'; }\n",
        encoding="utf-8",
    )
    (fake_remote / "scripts/build/select-dev-image.py").write_text(
        "import sys; print('dev:spark')\n",
        encoding="utf-8",
    )
    (fake_remote / "scripts/build/dev-toolchain.py").write_text(
        "print('deadbeef')\n",
        encoding="utf-8",
    )

    quoted_ragged = subprocess.run(
        ["bash", "-euc", 'printf "export CUTEAFD_RELEASE_FITQ_RAGGED=%q\\n" "$1"', "_", ragged_value],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    scope_exports = (
        "export CUTEAFD_RELEASE_SCOPE=all\n"
        "export CUTEAFD_RELEASE_MATRIX_SHA256=abc123\n"
        "export CUTEAFD_RELEASE_NEMOCHONK_AOT=ON\n"
        + quoted_ragged
    )
    encoded_exports = base64.b64encode(scope_exports.encode("utf-8")).decode("ascii")

    spark_args = [
        str(fake_remote),               # 1 remote_dir
        "dev:spark",                    # 2 dev_image
        "inf:spark",                    # 3 inference_image
        "a" * 40,                       # 4 engine_commit
        "b" * 40,                       # 5 sparkinfer_commit
        "v10-test",                     # 6 release_version
        "__legacy__",                   # 7 source_manifest_sha256
        "__legacy__",                   # 8 spark_tp_roles
        "__legacy__",                   # 9 release_build_root
        NEMOCHONK_FLASH_FITQ_X,         # 10 expert_families (comma-encoded)
        "__legacy__",                   # 11 bf16_families
        "export",                       # 12 phase
        "spark-export-test",            # 13 export_container
        "__legacy__",                   # 14 native_build_jobs
        "__legacy__",                   # 15 kache
        "__legacy__",                   # 16 kache_remote
        "__legacy__",                   # 17 kache_cache_dir
        "0",                            # 18 sccache_cuda
        "registry",                     # 19 dev_image_source
        "ON",                           # 20 audio_aot
        "on",                           # 21 build_caches
        encoded_exports,                # 22 base64 release_scope_exports
        str(tmp_path / "cache-root"),   # 23 CUTEAFD_CACHE_ROOT
    ]
    # Run the real remote heredoc without leaking host CUTEAFD_RELEASE_* env vars.
    spark_env = {
        **minimal_env(),
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
    }
    spark_res = subprocess.run(
        ["bash", "-s", "--", *spark_args],
        input=remote_body,
        env=spark_env,
        capture_output=True,
        text=True,
        check=True,
    )
    spark_argv = spark_res.stdout.splitlines()
    assert spark_argv.count(f"CUTEAFD_RELEASE_FITQ_RAGGED={ragged_value}") == 1


def _eval_release_artifacts_fitq_flags(
    role: str,
    *,
    expert_families: str,
    nemochonk_aot: str | None = None,
    fitq_ragged: str | None = None,
    fitq_dense_codes: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute the real FITQ ragged + dense-codes resolution and CMake flag lines from build-release-artifacts.sh."""
    text = BUILD_RELEASE_ARTIFACTS.read_text(encoding="utf-8")
    ragged_start = text.index("default_fitq_ragged=\"\"")
    ragged_end = text.index("\n# Package each supported checkpoint decoder family", ragged_start)
    ragged_block = text[ragged_start:ragged_end]

    dense_line, = [
        line.strip().removesuffix("\\").strip()
        for line in text.splitlines()
        if "-DCUTEAFD_FITQ_DENSE_CODES=" in line
    ]
    ragged_line, = [
        line.strip().removesuffix("\\").strip()
        for line in text.splitlines()
        if "-DCUTEAFD_FITQ_RAGGED=" in line
    ]

    script = (
        "set -euo pipefail\n"
        'expert_families="${CUTEAFD_RELEASE_EXPERT_FAMILIES:-}"\n'
        + ragged_block
        + f"\nprintf '%s\\n' {dense_line} {ragged_line}\n"
    )
    env = {
        "PATH": "/usr/bin:/bin",
        "role": role,
        "CUTEAFD_RELEASE_EXPERT_FAMILIES": expert_families,
    }
    if nemochonk_aot is not None:
        env["CUTEAFD_RELEASE_NEMOCHONK_AOT"] = nemochonk_aot
    if fitq_ragged is not None:
        env["CUTEAFD_RELEASE_FITQ_RAGGED"] = fitq_ragged
    if fitq_dense_codes is not None:
        env["CUTEAFD_RELEASE_FITQ_DENSE_CODES"] = fitq_dense_codes
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("role", ["coordinator", "expert"])
def test_build_release_artifacts_fitq_ragged_and_dense_codes_resolution(role: str) -> None:
    """build-release-artifacts.sh resolves defaults cleanly on both coordinator and Spark, and honors overrides."""
    # 1. NemoChonk FITQ + NEMOCHONK_AOT=ON with both env vars UNSET:
    #    - FITQ_RAGGED defaults to nemochonk_flash on BOTH coordinator and Spark.
    #    - FITQ_DENSE_CODES defaults to fq4p5;fq5;fq5p5 on coordinator and "" on Spark.
    res = _eval_release_artifacts_fitq_flags(
        role,
        expert_families=f"glm:fp8;{NEMOCHONK_FLASH_FITQ_X};v41:exl3-k2p53-mul1",
        nemochonk_aot="ON",
    )
    assert res.returncode == 0, res.stderr
    expected_dense = "fq4p5;fq5;fq5p5" if role == "coordinator" else ""
    assert res.stdout.splitlines() == [
        f"-DCUTEAFD_FITQ_DENSE_CODES={expected_dense}",
        "-DCUTEAFD_FITQ_RAGGED=nemochonk_flash",
    ]

    # 2. Explicit empty overrides (`=""`) stay empty even when NemoChonk FITQ + NEMOCHONK_AOT=ON.
    res_empty = _eval_release_artifacts_fitq_flags(
        role,
        expert_families=NEMOCHONK_FLASH_FITQ_X,
        nemochonk_aot="ON",
        fitq_ragged="",
        fitq_dense_codes="",
    )
    assert res_empty.returncode == 0, res_empty.stderr
    assert res_empty.stdout.splitlines() == [
        "-DCUTEAFD_FITQ_DENSE_CODES=",
        "-DCUTEAFD_FITQ_RAGGED=",
    ]

    # 3. Full release-scope dense codes (all 14) + custom comma-separated ragged override.
    res_full = _eval_release_artifacts_fitq_flags(
        role,
        expert_families=NEMOCHONK_FLASH_FITQ_X,
        nemochonk_aot="ON",
        fitq_ragged="nemochonk_flash,glmf",
        fitq_dense_codes=ALL_FITQ_DENSE_CODES,
    )
    assert res_full.returncode == 0, res_full.stderr
    assert res_full.stdout.splitlines() == [
        f"-DCUTEAFD_FITQ_DENSE_CODES={ALL_FITQ_DENSE_CODES if role == 'coordinator' else ''}",
        "-DCUTEAFD_FITQ_RAGGED=nemochonk_flash;glmf",
    ]

    # 4. Narrowed non-NemoChonk scopes (and NemoChonk MXFP4 + unrelated FITQ) keep both defaults empty.
    for experts in (
        "",
        "glm:fp8;mimo:fp8",
        "nemochonk_flash:mxfp4;glmf:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq",
    ):
        res_other = _eval_release_artifacts_fitq_flags(
            role,
            expert_families=experts,
            nemochonk_aot="OFF",
        )
        assert res_other.returncode == 0, res_other.stderr
        assert res_other.stdout.splitlines() == [
            "-DCUTEAFD_FITQ_DENSE_CODES=",
            "-DCUTEAFD_FITQ_RAGGED=",
        ]

    # 5. Invalid FITQ_RAGGED fails closed with exit 2.
    res_bad = _eval_release_artifacts_fitq_flags(
        role,
        expert_families=NEMOCHONK_FLASH_FITQ_X,
        nemochonk_aot="ON",
        fitq_ragged="not_a_geometry",
    )
    assert res_bad.returncode == 2
    assert "CUTEAFD_RELEASE_FITQ_RAGGED" in res_bad.stderr


def test_cmake_accepts_resolved_release_fitq_flags_for_nemo_and_narrow_scopes(tmp_path: Path) -> None:
    """Real CMake configure validates the exact resolved -DCUTEAFD_FITQ_* flags from build-release-artifacts.sh."""
    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        pytest.skip("cmake not installed")
    lists = (ROOT / "native/CMakeLists.txt").read_text(encoding="utf-8")
    ragged_block, = re.findall(r"^set\(CUTEAFD_FITQ_RAGGED .*?^endforeach\(\)\n", lists, flags=re.S | re.M)
    dense_block, = re.findall(r"^set\(CUTEAFD_FITQ_DENSE_CODES .*?^endif\(\)\n", lists, flags=re.S | re.M)

    src = tmp_path / "cmake-src"
    src.mkdir()
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(test_release_fitq LANGUAGES NONE)\n"
        'set(CUTEAFD_EXPERT_FAMILIES "" CACHE STRING "")\n'
        "option(CUTEAFD_ENABLE_HY4F_AOT \"\" OFF)\n"
        "option(CUTEAFD_ENABLE_GLMF_AOT \"\" OFF)\n"
        "option(CUTEAFD_ENABLE_GLM54_AOT \"\" OFF)\n"
        "option(CUTEAFD_ENABLE_LING33_AOT \"\" OFF)\n"
        "option(CUTEAFD_ENABLE_QWEN4_MOE_AOT \"\" OFF)\n"
        "option(CUTEAFD_ENABLE_NEMOCHONK_AOT \"\" OFF)\n"
        "option(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT \"\" OFF)\n"
        + ragged_block
        + dense_block
        + 'file(WRITE "${CMAKE_BINARY_DIR}/out.txt" "ragged=${CUTEAFD_FITQ_RAGGED}\\ndense=${CUTEAFD_FITQ_DENSE_CODES}\\n")\n',
        encoding="utf-8",
    )

    # Case A: NemoChonk FITQ coordinator defaults pass CMake and propagate both flags.
    nemo_flags = _eval_release_artifacts_fitq_flags(
        "coordinator",
        expert_families=NEMOCHONK_FLASH_FITQ_X,
        nemochonk_aot="ON",
    ).stdout.splitlines()
    b_nemo = tmp_path / "build-nemo-coord"
    r_nemo = subprocess.run(
        [
            cmake_bin, "-S", str(src), "-B", str(b_nemo),
            "-DCUTEAFD_ENABLE_NEMOCHONK_AOT=ON",
            f"-DCUTEAFD_EXPERT_FAMILIES={NEMOCHONK_FLASH_FITQ_X}",
            *nemo_flags,
        ],
        capture_output=True,
        text=True,
    )
    assert r_nemo.returncode == 0, r_nemo.stderr
    assert (b_nemo / "out.txt").read_text(encoding="utf-8") == (
        "ragged=nemochonk_flash\ndense=fq4p5;fq5;fq5p5\n"
    )

    # Case B: NemoChonk FITQ Spark (role=expert) defaults pass CMake with ragged=nemochonk_flash and empty dense codes.
    spark_flags = _eval_release_artifacts_fitq_flags(
        "expert",
        expert_families=NEMOCHONK_FLASH_FITQ_X,
        nemochonk_aot="ON",
    ).stdout.splitlines()
    b_spark = tmp_path / "build-nemo-spark"
    r_spark = subprocess.run(
        [
            cmake_bin, "-S", str(src), "-B", str(b_spark),
            "-DCUTEAFD_ENABLE_NEMOCHONK_AOT=OFF",
            f"-DCUTEAFD_EXPERT_FAMILIES={NEMOCHONK_FLASH_FITQ_X}",
            *spark_flags,
        ],
        capture_output=True,
        text=True,
    )
    assert r_spark.returncode == 0, r_spark.stderr
    assert (b_spark / "out.txt").read_text(encoding="utf-8") == (
        "ragged=nemochonk_flash\ndense=\n"
    )

    # Case C: Narrowed non-NemoChonk coordinator scope passes CMake with both empty (never trips dense-codes guard).
    narrow_flags = _eval_release_artifacts_fitq_flags(
        "coordinator",
        expert_families="glm:fp8",
        nemochonk_aot="OFF",
    ).stdout.splitlines()
    b_narrow = tmp_path / "build-narrow"
    r_narrow = subprocess.run(
        [
            cmake_bin, "-S", str(src), "-B", str(b_narrow),
            "-DCUTEAFD_ENABLE_NEMOCHONK_AOT=OFF",
            "-DCUTEAFD_EXPERT_FAMILIES=glm:fp8",
            *narrow_flags,
        ],
        capture_output=True,
        text=True,
    )
    assert r_narrow.returncode == 0, r_narrow.stderr
    assert (b_narrow / "out.txt").read_text(encoding="utf-8") == "ragged=\ndense=\n"


def test_build_sh_dry_run_fitq2_vision_aot_defaults_and_overrides(tmp_path: Path) -> None:
    """#1625 R2: build.sh defaults CUTEAFD_RELEASE_FITQ2_VISION_AOT=ON for Hy4/GLM-5.4/Ling-3.3 FITQ2 scopes."""
    offline_env = {
        "HF_HOME": str(tmp_path / "empty-hf"),
        "CUTEAFD_NAMESPACE_ROOT": str(tmp_path / "empty-ns"),
        "HF_HUB_OFFLINE": "1",
    }
    vision_scopes = (
        "hy4.1-flash-fitq2-4bpw-min",
        "hy4.1-flash-fitq2-4bpw-max",
        "glm54-fitq2-3.25bpw-min",
        "ling33-fitq2-4bpw-min",
        "ling33-fitq2-2bpw-max",
        "nemochonk-flash-fitq2-3.4bpw-no-zeros-min",
    )
    vision_experts = (
        HY4F_FITQ_X,
        GLM54_FITQ_X,
        LING33_FITQ_X,
        NEMOCHONK_FLASH_FITQ_X,
        NEMOCHONK_FLASH_FITQ_X.replace("nemochonk_flash", "nemochonk_nano"),
    )
    narrow_cases = (
        ("lfm3-1.7b-nvfp4-min", {}),
        ("nemochonk-flash-mxfp4-min", {}),
        ("qwen4-35b-a3b-fitq2-k3-cal-v5-min", {}),
        ("explicit", {"CUTEAFD_RELEASE_EXPERT_FAMILIES": "hy4:exl3-k45-mul1;glmf:exl3-k34;v41:exl3-k2p53-mul1"}),
    )
    bad_vals = ("YES", "1", "true", "bogus")
    v41_snap = (
        Path("/mnt/sparknest/hf-home/hub")
        / "models--Morrowmake--DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw"
        / "snapshots/7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1"
    )

    jobs: list[tuple[str, str, dict[str, str | None]]] = []
    if v41_snap.is_dir():
        jobs.append((
            "all-mounted",
            "all",
            {
                "CUTEAFD_NAMESPACE_ROOT": "/mnt/sparknest",
                "HF_HOME": "/mnt/sparknest/hf-home",
                "HF_HUB_OFFLINE": "1",
                "CUTEAFD_RELEASE_FITQ2_VISION_AOT": None,
            },
        ))
    for scope in vision_scopes:
        jobs.append((f"card:{scope}", scope, {**offline_env, "CUTEAFD_RELEASE_FITQ2_VISION_AOT": None}))
    for idx, experts in enumerate(vision_experts):
        jobs.append((f"exp-on:{idx}", "explicit", {"CUTEAFD_RELEASE_EXPERT_FAMILIES": experts, "CUTEAFD_RELEASE_FITQ2_VISION_AOT": None}))
        for optout in ("OFF", ""):
            jobs.append((f"exp-off:{idx}:{optout}", "explicit", {"CUTEAFD_RELEASE_EXPERT_FAMILIES": experts, "CUTEAFD_RELEASE_FITQ2_VISION_AOT": optout}))
    for optout in ("OFF", ""):
        jobs.append((f"card-off:{optout}", "hy4.1-flash-fitq2-4bpw-min", {**offline_env, "CUTEAFD_RELEASE_FITQ2_VISION_AOT": optout}))
    for idx, (scope, extra) in enumerate(narrow_cases):
        jobs.append((f"narrow:{idx}", scope, {**offline_env, "CUTEAFD_RELEASE_FITQ2_VISION_AOT": None, **extra}))
    jobs.append(("force-on", "lfm3-1.7b-nvfp4-min", {**offline_env, "CUTEAFD_RELEASE_FITQ2_VISION_AOT": "ON"}))
    jobs.append(("vis-off", "hy4.1-flash-fitq2-4bpw-min", {**offline_env, "CUTEAFD_RELEASE_VISION_ATTENTION_AOT": "OFF", "CUTEAFD_RELEASE_FITQ2_VISION_AOT": None}))
    jobs.append(("conflict", "hy4.1-flash-fitq2-4bpw-min", {**offline_env, "CUTEAFD_RELEASE_VISION_ATTENTION_AOT": "OFF", "CUTEAFD_RELEASE_FITQ2_VISION_AOT": "ON"}))
    for bad in bad_vals:
        jobs.append((f"bad:{bad}", "lfm3-1.7b-nvfp4-min", {**offline_env, "CUTEAFD_RELEASE_FITQ2_VISION_AOT": bad}))

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            tag: pool.submit(_run_build_dry_run, tmp_path / f"job_{i}", matrix=V10_MATRIX, scope=sc, extra_env=env)
            for i, (tag, sc, env) in enumerate(jobs)
        }
        results = {tag: fut.result() for tag, fut in futs.items()}

    # 1. Card scopes with native/fq6 FITQ2 vision towers default ON offline.
    for scope in vision_scopes:
        res = results[f"card:{scope}"]
        assert res.returncode == 0, f"{scope}: {res.stderr}"
        assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_VISION_ATTENTION_AOT") == "ON", scope
        assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "ON", scope

    # 2. Explicit scope with each FITQ2 vision family defaults ON; explicit OFF and "" both opt out to OFF.
    for idx, experts in enumerate(vision_experts):
        res_on = results[f"exp-on:{idx}"]
        assert res_on.returncode == 0, res_on.stderr
        assert _extract_exported_var(res_on.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "ON", experts
        for optout in ("OFF", ""):
            res_off = results[f"exp-off:{idx}:{optout}"]
            assert res_off.returncode == 0, res_off.stderr
            assert _extract_exported_var(res_off.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "OFF", (experts, optout)

    # 3. Explicit OFF and "" also override a real v10 Hy4.1-flash card scope.
    for optout in ("OFF", ""):
        res_card_off = results[f"card-off:{optout}"]
        assert res_card_off.returncode == 0, res_card_off.stderr
        assert _extract_exported_var(res_card_off.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "OFF", optout

    # 4. Narrowed scopes without Hy4/GLM-5.4/Ling-3.3 FITQ2 experts default OFF, while explicit ON opts in.
    for idx, (scope, _) in enumerate(narrow_cases):
        res_narrow = results[f"narrow:{idx}"]
        assert res_narrow.returncode == 0, f"{scope}: {res_narrow.stderr}"
        assert _extract_exported_var(res_narrow.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "OFF", scope

    res_force_on = results["force-on"]
    assert res_force_on.returncode == 0, res_force_on.stderr
    assert _extract_exported_var(res_force_on.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "ON"

    # 5. CUTEAFD_RELEASE_VISION_ATTENTION_AOT=OFF disables default FITQ2_VISION_AOT cleanly,
    #    and refuses explicit FITQ2_VISION_AOT=ON fail-closed.
    res_vis_off = results["vis-off"]
    assert res_vis_off.returncode == 0, res_vis_off.stderr
    assert _extract_exported_var(res_vis_off.stdout, "CUTEAFD_RELEASE_VISION_ATTENTION_AOT") == "OFF"
    assert _extract_exported_var(res_vis_off.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "OFF"

    res_conflict = results["conflict"]
    assert res_conflict.returncode == 2
    assert "CUTEAFD_RELEASE_FITQ2_VISION_AOT=ON requires CUTEAFD_RELEASE_VISION_ATTENTION_AOT=ON" in res_conflict.stderr

    # 6. Invalid values fail closed.
    for bad in bad_vals:
        res_bad = results[f"bad:{bad}"]
        assert res_bad.returncode == 2, f"expected refusal for {bad!r}, got rc={res_bad.returncode}"
        assert "CUTEAFD_RELEASE_FITQ2_VISION_AOT" in res_bad.stderr, bad

    # 7. Complete v10 release dry-run (`scope=all`) defaults FITQ2_VISION_AOT=ON when snapshots are mounted.
    if v41_snap.is_dir():
        res_all = results["all-mounted"]
        assert res_all.returncode == 0, res_all.stderr
        assert _extract_exported_var(res_all.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "ON"
        assert _extract_exported_var(res_all.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == "nemochonk_flash"


@pytest.mark.parametrize("vision_aot,fitq2_vision_aot", [("ON", "ON"), ("ON", "OFF"), ("OFF", "OFF")])
def test_build_sh_forwards_fitq2_vision_aot_to_both_coordinator_and_spark_containers(
    tmp_path: Path, vision_aot: str, fitq2_vision_aot: str
) -> None:
    """Execute build.sh's real coordinator docker run and Spark remote heredoc for FITQ2_VISION_AOT."""
    build_text = BUILD_SH.read_text(encoding="utf-8")

    coord_start = build_text.index('timeout --foreground "$export_timeout" docker run --rm --name "$coordinator_export_container"')
    coord_end = build_text.index("coordinator_export_status=$?", coord_start) + len("coordinator_export_status=$?")
    coord_block = build_text[coord_start:coord_end]

    stub_bin = tmp_path / "bin"
    stub_bin.mkdir(parents=True, exist_ok=True)
    docker_stub = stub_bin / "docker"
    docker_stub.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n', encoding="utf-8")
    docker_stub.chmod(0o755)

    coord_script = f"""set -euo pipefail
export_timeout=30
timeout() {{ shift 2; "$@"; }}
coordinator_export_container=coord-vision-test
PEERSWARM_EPHEMERAL_ARGS=()
release_export_memory_args=()
release_build_user_args=(--user 1000:1000)
compiler_cache_args=()
export_cache_args=()
coordinator_experts="{HY4F_FITQ_X}"
bf16_families=
audio_aot=ON
coordinator_native_build_env_args=()
release_export_jobs_env_args=()
release_build_root_args=()
release_source_dir=/src
artifact_dir=/out
COORDINATOR_DOCKER_DEV=dev:coord
coordinator_export_status=0
{coord_block}
"""
    coord_env = {
        **minimal_env(),
        "PATH": f"{stub_bin}:{os.environ['PATH']}",
        "CUTEAFD_RELEASE_VISION_ATTENTION_AOT": vision_aot,
        "CUTEAFD_RELEASE_FITQ2_VISION_AOT": fitq2_vision_aot,
        "CUTEAFD_RELEASE_HY4F_AOT": "ON",
    }
    coord_res = subprocess.run(["bash", "-c", coord_script], env=coord_env, capture_output=True, text=True, check=True)
    coord_argv = coord_res.stdout.splitlines()
    assert coord_argv.count(f"CUTEAFD_RELEASE_VISION_ATTENTION_AOT={vision_aot}") == 1
    assert coord_argv.count(f"CUTEAFD_RELEASE_FITQ2_VISION_AOT={fitq2_vision_aot}") == 1

    # Spark remote heredoc receives exports via base64 release_scope_exports (no host env leakage).
    spark_fn_start = build_text.index("build_spark_release_leg() {")
    remote_start = build_text.index("<<'REMOTE'\n", spark_fn_start) + len("<<'REMOTE'\n")
    remote_end = build_text.index("\nREMOTE\n", remote_start)
    remote_body = build_text[remote_start:remote_end]

    fake_remote = tmp_path / "remote"
    (fake_remote / "scripts/build").mkdir(parents=True)
    (fake_remote / "scripts/build/build-caches.sh").write_text(
        "cuteafd_build_cache_defaults() { :; }\n"
        "cuteafd_build_cache_docker_args() { printf -- '-e\\nCACHE_STUB=1\\n'; }\n"
        "cuteafd_export_cache_docker_args() { printf -- '-e\\nEXPORT_STUB=1\\n'; }\n",
        encoding="utf-8",
    )
    (fake_remote / "scripts/build/select-dev-image.py").write_text("import sys; print('dev:spark')\n", encoding="utf-8")
    (fake_remote / "scripts/build/dev-toolchain.py").write_text("print('deadbeef')\n", encoding="utf-8")

    scope_exports = (
        "export CUTEAFD_RELEASE_SCOPE=all\n"
        "export CUTEAFD_RELEASE_MATRIX_SHA256=abc123\n"
        "export CUTEAFD_RELEASE_HY4F_AOT=ON\n"
        f"export CUTEAFD_RELEASE_VISION_ATTENTION_AOT={vision_aot}\n"
        f"export CUTEAFD_RELEASE_FITQ2_VISION_AOT={fitq2_vision_aot}\n"
    )
    encoded_exports = base64.b64encode(scope_exports.encode("utf-8")).decode("ascii")

    spark_args = [
        str(fake_remote), "dev:spark", "inf:spark", "a" * 40, "b" * 40, "v10-test",
        "__legacy__", "__legacy__", "__legacy__", HY4F_FITQ_X, "__legacy__",
        "export", "spark-vision-export-test", "__legacy__", "__legacy__", "__legacy__", "__legacy__",
        "0", "registry", "ON", "on", encoded_exports, str(tmp_path / "cache-root"),
    ]
    spark_res = subprocess.run(
        ["bash", "-s", "--", *spark_args],
        input=remote_body,
        env={**minimal_env(), "PATH": f"{stub_bin}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=True,
    )
    spark_argv = spark_res.stdout.splitlines()
    assert spark_argv.count(f"CUTEAFD_RELEASE_VISION_ATTENTION_AOT={vision_aot}") == 1
    assert spark_argv.count(f"CUTEAFD_RELEASE_FITQ2_VISION_AOT={fitq2_vision_aot}") == 1


def _eval_release_artifacts_vision_flags(
    role: str,
    *,
    expert_families: str,
    vision_attention_aot: str | None = None,
    fitq2_vision_aot: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute the real vision + FITQ2_VISION_AOT resolution and CMake flag lines from build-release-artifacts.sh."""
    text = BUILD_RELEASE_ARTIFACTS.read_text(encoding="utf-8")
    start = text.index('vision_attention_aot="${CUTEAFD_RELEASE_VISION_ATTENTION_AOT:-ON}"')
    end = text.index("\n# Package each supported checkpoint decoder family", start)
    block = text[start:end]

    vis_line, = [
        line.strip().removesuffix("\\").strip()
        for line in text.splitlines()
        if "-DCUTEAFD_ENABLE_VISION_ATTENTION_AOT=" in line
    ]
    fitq2_vis_line, = [
        line.strip().removesuffix("\\").strip()
        for line in text.splitlines()
        if "-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=" in line
    ]
    script = (
        "set -euo pipefail\n"
        'expert_families="${CUTEAFD_RELEASE_EXPERT_FAMILIES:-}"\n'
        + block
        + f"\nprintf '%s\\n' {vis_line} {fitq2_vis_line}\n"
    )
    env = {"PATH": "/usr/bin:/bin", "role": role, "CUTEAFD_RELEASE_EXPERT_FAMILIES": expert_families}
    if vision_attention_aot is not None:
        env["CUTEAFD_RELEASE_VISION_ATTENTION_AOT"] = vision_attention_aot
    if fitq2_vision_aot is not None:
        env["CUTEAFD_RELEASE_FITQ2_VISION_AOT"] = fitq2_vision_aot
    return subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("role", ["coordinator", "expert"])
def test_build_release_artifacts_fitq2_vision_aot_resolution(role: str) -> None:
    """build-release-artifacts.sh resolves -DCUTEAFD_ENABLE_FITQ2_VISION_AOT identically for coordinator and Spark."""
    # 1. Hy4-flash, GLM-5.4, and Ling-3.3 FITQ2 experts default ON on both roles.
    for experts in (HY4F_FITQ_X, GLM54_FITQ_X, LING33_FITQ_X, NEMOCHONK_FLASH_FITQ_X,
                    NEMOCHONK_FLASH_FITQ_X.replace("nemochonk_flash", "nemochonk_nano")):
        res = _eval_release_artifacts_vision_flags(role, expert_families=experts)
        assert res.returncode == 0, res.stderr
        assert res.stdout.splitlines() == [
            "-DCUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON",
            "-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=ON",
        ]

    # 2. Explicit OFF and empty "" override to OFF on both roles.
    for optout in ("OFF", ""):
        res_off = _eval_release_artifacts_vision_flags(role, expert_families=HY4F_FITQ_X, fitq2_vision_aot=optout)
        assert res_off.returncode == 0, res_off.stderr
        assert res_off.stdout.splitlines() == [
            "-DCUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON",
            "-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=OFF",
        ]

    # 3. Non-matching scopes default OFF; explicit ON opts in.
    for experts in ("", "glm:fp8", "hy4:exl3-k45-mul1", V41_FITQ_X):
        res_other = _eval_release_artifacts_vision_flags(role, expert_families=experts)
        assert res_other.returncode == 0, res_other.stderr
        assert res_other.stdout.splitlines() == [
            "-DCUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON",
            "-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=OFF",
        ]

    res_on = _eval_release_artifacts_vision_flags(role, expert_families="glm:fp8", fitq2_vision_aot="ON")
    assert res_on.returncode == 0, res_on.stderr
    assert res_on.stdout.splitlines() == [
        "-DCUTEAFD_ENABLE_VISION_ATTENTION_AOT=ON",
        "-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=ON",
    ]

    # 4. VISION_ATTENTION_AOT=OFF defaults FITQ2_VISION_AOT to OFF and rejects explicit ON.
    res_vis_off = _eval_release_artifacts_vision_flags(
        role, expert_families=HY4F_FITQ_X, vision_attention_aot="OFF"
    )
    assert res_vis_off.returncode == 0, res_vis_off.stderr
    assert res_vis_off.stdout.splitlines() == [
        "-DCUTEAFD_ENABLE_VISION_ATTENTION_AOT=OFF",
        "-DCUTEAFD_ENABLE_FITQ2_VISION_AOT=OFF",
    ]

    res_bad = _eval_release_artifacts_vision_flags(
        role, expert_families=HY4F_FITQ_X, vision_attention_aot="OFF", fitq2_vision_aot="ON"
    )
    assert res_bad.returncode == 2
    assert "CUTEAFD_RELEASE_FITQ2_VISION_AOT=ON requires CUTEAFD_RELEASE_VISION_ATTENTION_AOT=ON" in res_bad.stderr

    # 5. Invalid value fails closed.
    res_invalid = _eval_release_artifacts_vision_flags(
        role, expert_families=HY4F_FITQ_X, fitq2_vision_aot="invalid"
    )
    assert res_invalid.returncode == 2
    assert "CUTEAFD_RELEASE_FITQ2_VISION_AOT" in res_invalid.stderr


def test_cmake_accepts_resolved_release_fitq2_vision_flags_and_v41_auto_geometry(tmp_path: Path) -> None:
    """Real CMake configure validates FITQ2_VISION_AOT flags and proves V4.1 fitq2_fq6_vision is auto-enabled on SM120+SM121."""
    cmake_bin = shutil.which("cmake")
    if not cmake_bin:
        pytest.skip("cmake not installed")
    lists = (ROOT / "native/CMakeLists.txt").read_text(encoding="utf-8")
    dsv4_cmake = (ROOT / "native/cmake/shared/dsv4_programs.cmake").read_text(encoding="utf-8")
    vision_block, = re.findall(
        r"^option\(CUTEAFD_ENABLE_VISION_ATTENTION_AOT .*?^endif\(\)\n",
        lists,
        flags=re.S | re.M,
    )
    v41_vision_block, = re.findall(
        r"^# The packed vision tower can be placed on a Spark or on the coordinator\.\n"
        r"if\(CUTEAFD_EXPERT_FAMILIES MATCHES .*?^endif\(\)\n",
        dsv4_cmake,
        flags=re.S | re.M,
    )

    src = tmp_path / "cmake-vision-src"
    src.mkdir()
    (src / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.24)\n"
        "project(test_release_fitq2_vision LANGUAGES NONE)\n"
        'set(CUTEAFD_EXPERT_FAMILIES "" CACHE STRING "")\n'
        'set(CUTEAFD_PROGRAM_GEOMETRY "")\n'
        + vision_block
        + v41_vision_block
        + 'file(WRITE "${CMAKE_BINARY_DIR}/out.txt" '
          '"vis=${CUTEAFD_ENABLE_VISION_ATTENTION_AOT}\\n'
          'fitq2_vis=${CUTEAFD_ENABLE_FITQ2_VISION_AOT}\\n'
          'geom=${CUTEAFD_PROGRAM_GEOMETRY}\\n")\n',
        encoding="utf-8",
    )

    # 1. Hy4-flash FITQ2 defaults pass CMake on both coordinator and expert with FITQ2_VISION_AOT=ON.
    for role in ("coordinator", "expert"):
        flags = _eval_release_artifacts_vision_flags(role, expert_families=HY4F_FITQ_X).stdout.splitlines()
        bdir = tmp_path / f"build-hy4-{role}"
        res = subprocess.run([cmake_bin, "-S", str(src), "-B", str(bdir), *flags], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr
        assert (bdir / "out.txt").read_text(encoding="utf-8") == "vis=ON\nfitq2_vis=ON\ngeom=\n"

    # 2. Explicit OFF opt-out passes CMake cleanly with FITQ2_VISION_AOT=OFF.
    off_flags = _eval_release_artifacts_vision_flags(
        "coordinator", expert_families=HY4F_FITQ_X, fitq2_vision_aot="OFF"
    ).stdout.splitlines()
    b_off = tmp_path / "build-hy4-off"
    res_off = subprocess.run([cmake_bin, "-S", str(src), "-B", str(b_off), *off_flags], capture_output=True, text=True)
    assert res_off.returncode == 0, res_off.stderr
    assert (b_off / "out.txt").read_text(encoding="utf-8") == "vis=ON\nfitq2_vis=OFF\ngeom=\n"

    # 3. V4.1 FITQ2 experts auto-append fitq2_fq6_vision to CUTEAFD_PROGRAM_GEOMETRY on BOTH SM120 and SM121
    #    without CUTEAFD_ENABLE_FITQ2_NON128_AOT.
    b_v41 = tmp_path / "build-v41-auto"
    res_v41 = subprocess.run(
        [cmake_bin, "-S", str(src), "-B", str(b_v41), f"-DCUTEAFD_EXPERT_FAMILIES={V41_FITQ_X}"],
        capture_output=True,
        text=True,
    )
    assert res_v41.returncode == 0, res_v41.stderr
    assert (b_v41 / "out.txt").read_text(encoding="utf-8") == "vis=OFF\nfitq2_vis=OFF\ngeom=fitq2_fq6_vision\n"


def test_release_scope_requires_fitq2_vision_and_ragged_programs(tmp_path: Path, monkeypatch) -> None:
    """#1625 R2 ([NIT 1] + #5705 [NIT 2]): release-scope.py catches missing fitq2_* vision and ragged programs."""
    spec = importlib.util.spec_from_file_location("release_scope_r2", RELEASE_SCOPE)
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)

    monkeypatch.setenv("HF_HOME", str(tmp_path / "empty-hf"))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "empty-ns"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    # 1. Hy4.1-flash cal-v5 (1 RTX + 1 Spark) requires fitq2_hy4f symbols on BOTH coordinator and Spark;
    #    VISION=off drops the requirement cleanly.
    hy4_matrix = tmp_path / "hy4-matrix.json"
    hy4_matrix.write_text(
        json.dumps({
            "entries": [
                {
                    "name": "hy4-1spark",
                    "config": "examples/configs/hy4.1-flash-fitq2-4bpw-1rtx-1spark.config",
                    "set": {},
                },
                {
                    "name": "hy4-novision",
                    "config": "examples/configs/hy4.1-flash-fitq2-4bpw-min.config",
                    "set": {"VISION": "off"},
                },
            ]
        }),
        encoding="utf-8",
    )
    hy4_spark, hy4_novis = release.requirements(ROOT, hy4_matrix, "all")[:2]
    assert hy4_spark["fitq2_vision_group"] == "fitq2_hy4f"
    hy4_syms = set(hy4_spark["fitq2_vision_symbols"])
    assert hy4_syms == {
        "cuteafd_vision_fitq2_fq6_vision_k1152_n1152_r128_a8_bias_cuda_init",
        "cuteafd_vision_fitq2_fq6_vision_k1152_n4304_r128_a8_bias_cuda_init",
        "cuteafd_vision_fitq2_fq6_vision_k4304_n1152_r16_a8_bias_cuda_init",
    }
    assert "fitq2_vision_symbols" not in hy4_novis

    # Check both coordinator and Spark fail closed when any single fitq2_hy4f symbol is missing.
    vision_only = {**hy4_spark, "programs": [], "experts": [], "spark_experts": []}
    for role in ("coordinator", "expert"):
        release.check_inventory(tmp_path, role, [vision_only], symbols=hy4_syms)
        for missing_sym in sorted(hy4_syms):
            with pytest.raises(ValueError, match=rf"fitq2_hy4f.*{re.escape(missing_sym)}"):
                release.check_inventory(tmp_path, role, [vision_only], symbols=hy4_syms - {missing_sym})

    # 2. Scope `all` emits a `fitq2-vision-aot` Spark-checked union record even when Hy4 cards have 0 Sparks.
    hy4_min_only = tmp_path / "hy4-min-only.json"
    hy4_min_only.write_text(
        json.dumps({"entries": [{"name": "hy4-min", "config": "examples/configs/hy4.1-flash-fitq2-4bpw-min.config", "set": {}}]}),
        encoding="utf-8",
    )
    all_reqs = release.requirements(ROOT, hy4_min_only, "all")
    union_rec, = [r for r in all_reqs if r["name"] == "fitq2-vision-aot"]
    assert union_rec["spark_count"] == 1 and set(union_rec["fitq2_vision_symbols"]) == hy4_syms
    with pytest.raises(ValueError, match="CUTEAFD_ENABLE_FITQ2_VISION_AOT=ON"):
        release.check_inventory(tmp_path, "expert", [union_rec], symbols=set())
    release.check_inventory(tmp_path, "expert", [union_rec], symbols=hy4_syms)

    # 3. GLM-5.4 and Ling-3.3 FITQ2 cards require fitq2_glm54 (7 symbols) and fitq2_ling33 (6 symbols).
    glm_req, = release.requirements(ROOT, V10_MATRIX, "glm54-fitq2-3.25bpw-min")
    ling_req, = release.requirements(ROOT, V10_MATRIX, "ling33-fitq2-4bpw-min")
    assert glm_req["fitq2_vision_group"] == "fitq2_glm54" and len(glm_req["fitq2_vision_symbols"]) == 7
    assert ling_req["fitq2_vision_group"] == "fitq2_ling33" and len(ling_req["fitq2_vision_symbols"]) == 6

    # 4. NemoChonk-Flash 3.4bpw requires ragged FITQ 2.0 sibling variants on both coordinator and Spark (#5705 [NIT 2]).
    nemo_req, = release.requirements(ROOT, V10_MATRIX, "nemochonk-flash-fitq2-3.4bpw-no-zeros-min")
    assert "fitq2_vision_group" not in nemo_req  # shipping card explicitly sets VISION=off
    nemo_entry = next(e for e in json.loads(V10_MATRIX.read_text())["entries"] if e["name"] == nemo_req["name"])
    nemo_entry["set"]["VISION"] = "auto"
    nemo_matrix = tmp_path / "nemo-vision.json"
    nemo_matrix.write_text(json.dumps({"entries": [nemo_entry]}))
    nemo_req, = release.requirements(ROOT, nemo_matrix, nemo_entry["name"])
    assert nemo_req["fitq2_vision_group"] == "fitq2_nemochonk"
    nemo_symbols = set(nemo_req["fitq2_vision_symbols"])
    assert len(nemo_symbols) == 8
    slot_item = NEMOCHONK_FLASH_FITQ_X
    slot_contract = nemo_req["fitq_slot_packages"][slot_item]
    assert slot_contract["ragged"] is True
    for role in ("coordinator", "expert"):
        progs = set(slot_contract["programs"][role])
        assert {"m1-ragged", "m1-a8-decode-ragged", "m64-a8-decode-ragged", "m4096-a8-ragged"} <= progs

    def write_nemo_pkg(root: Path, role: str, layouts: list[str], *, fitq_ragged: bool = True,
                       omit_program: str | None = None, drop_variant_ragged: bool = False) -> None:
        pkg_dir = root / "lib/exl3" / ("exl3-" + slot_item.replace(":exl3-", "-"))
        variants, files = [], {}
        for layout in layouts:
            for prog in slot_contract["programs"][role]:
                if prog == omit_program:
                    continue
                directory = f"{layout}/{prog}"
                variant = {"directory": directory, "bits": slot_contract["bits"], "codebook": "fitq", "fitq_abi": 1}
                if prog.endswith("-ragged") and not drop_variant_ragged:
                    variant["ragged"] = True
                variants.append(variant)
                for fname in release.FITQ_PROGRAM_FILES:
                    f = pkg_dir / directory / fname
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(b"x")
                    files[f"{directory}/{fname}"] = {"bytes": 1, "sha256": hashlib.sha256(b"x").hexdigest()}
        manifest = {
            "schema": "cuteafd.exl3-package.v1",
            "role": "spark" if role == "expert" else role,
            "geometry": "nemochonk_flash",
            "codebook": "fitq",
            "fitq_abi": 1,
            "variants": variants,
            "files": files,
        }
        if fitq_ragged:
            manifest["fitq_ragged"] = True
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    nemo_alone = {**nemo_req, "programs": []}
    nemo_alone.pop("fitq_dense_int8_decode", None)
    for role, layouts in (("coordinator", ["rtx-tp1"]), ("expert", ["tp2-rank0", "tp2-rank1"])):
        rdir = tmp_path / f"nemo-{role}"
        write_nemo_pkg(rdir, role, layouts)
        release.check_inventory(rdir, role, [nemo_alone], symbols=nemo_symbols)

        with pytest.raises(ValueError, match="fitq2_nemochonk"):
            release.check_inventory(rdir, role, [nemo_alone], symbols=set())

        # Missing top-level fitq_ragged=true fails closed.
        write_nemo_pkg(rdir, role, layouts, fitq_ragged=False)
        with pytest.raises(ValueError, match="missing FITQ 2.0 ragged sibling exports"):
            release.check_inventory(rdir, role, [nemo_alone], symbols=nemo_symbols)

        # Missing any -ragged variant fails closed.
        write_nemo_pkg(rdir, role, layouts, omit_program="m64-a8-decode-ragged")
        with pytest.raises(ValueError, match="m64-a8-decode-ragged"):
            release.check_inventory(rdir, role, [nemo_alone], symbols=nemo_symbols)

        # Missing per-variant ragged=true metadata fails closed.
        write_nemo_pkg(rdir, role, layouts, drop_variant_ragged=True)
        with pytest.raises(ValueError, match="missing ragged=true"):
            release.check_inventory(rdir, role, [nemo_alone], symbols=nemo_symbols)

    # 5. V4.1 FITQ 2.0 requires `fitq2_fq6_vision` in PROGRAMS.json on both coordinator and Spark (when mounted).
    v41_snap = (
        Path("/mnt/sparknest/hf-home/hub")
        / "models--Morrowmake--DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw"
        / "snapshots/7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1"
    )
    if v41_snap.is_dir():
        monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", "/mnt/sparknest")
        monkeypatch.setenv("HF_HOME", "/mnt/sparknest/hf-home")
        v41_req, = release.requirements(ROOT, V10_MATRIX, "v41-flash-1214-fitq2-2.60bpw-min")
        assert "fitq2_fq6_vision" in v41_req["programs"]
        v41_spark_only = {**v41_req, "experts": [], "spark_experts": [], "roles": []}
        spark_root = tmp_path / "v41-spark"
        (spark_root / "share").mkdir(parents=True)
        (spark_root / "share/V41_EXPERT_AOT.json").write_text('{"variants":["ok"]}', encoding="utf-8")
        (spark_root / "share/V41_EXPERT_TP_AOT.json").write_text('{"spark_tp_roles":[]}', encoding="utf-8")
        (spark_root / "share/PROGRAMS.json").write_text('{"programs":[]}', encoding="utf-8")
        with pytest.raises(ValueError, match="fitq2_fq6_vision"):
            release.check_inventory(
                spark_root, "expert", [v41_spark_only], symbols={"cuteafd_v41_spark_tp3_expert_launch"}
            )
        (spark_root / "share/PROGRAMS.json").write_text(
            '{"programs":[{"family":"fitq2_fq6_vision","name":"fitq2_fq6_vision_k1024_n3072_r128_a8_bias"}]}',
            encoding="utf-8",
        )
        release.check_inventory(
            spark_root, "expert", [v41_spark_only], symbols={"cuteafd_v41_spark_tp3_expert_launch"}
        )


def test_v10_release_fixes_have_zero_compiled_placement_sources_overlap() -> None:
    """#1625 / #1662 files stay completely outside placement-sources.json `compiled` (zero AOT rebuild).

    `scripts/build/release-scope.py` is listed under `selection.all.files` (Tier-2 selection metadata,
    re-attestable via `--reattest-from` without recompiling), and is not in `compiled.all`, `compiled.v4`,
    or `selection.v4.files`. All other touched files stay outside both `compiled` and `selection`.
    """
    placement = json.loads((ROOT / "scripts/build/placement-sources.json").read_text(encoding="utf-8"))
    compiled = set(placement["compiled"]["all"]) | set(placement["compiled"]["v4"])
    selection_all = set(placement["selection"]["all"]["files"])
    selection_v4 = set(placement["selection"]["v4"]["files"])

    assert "scripts/build/release-scope.py" not in compiled
    assert "scripts/build/release-scope.py" in selection_all
    assert "scripts/build/release-scope.py" not in selection_v4

    tracked = compiled | selection_all | selection_v4
    for rel in (
        "scripts/bench/release-smoke-v10.json",
        "build.sh",
        "scripts/build/build-release-artifacts.sh",
        "scripts/tests/test_example_configs.py",
        "scripts/tests/test_fitq_a8_decode_defaults.py",
        "scripts/tests/test_v10_release_build_defaults.py",
    ):
        assert rel not in tracked, f"{rel} unexpectedly overlaps placement-sources.json"


def _load_release_scope():
    spec = importlib.util.spec_from_file_location("release_scope_v10_complete", RELEASE_SCOPE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_v10_release_scope_offline_complete_parity_and_v7_superset(tmp_path: Path, monkeypatch) -> None:
    """#1625: release-smoke-v10.json offline derive/requirements match live byte-for-byte, preserve 100% of v7, and cover v10 + supplemental."""
    release = _load_release_scope()
    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    off_env = {
        k: v
        for k, v in minimal_env().items()
        if not k.startswith(("CUTEAFD_RELEASE_", "HF_")) and k != "CUTEAFD_NAMESPACE_ROOT"
    }
    off_env.update({
        "HF_HOME": str(empty_hf),
        "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
        "HF_HUB_OFFLINE": "1",
    })

    # 1. Offline CLI derive (--shell) and requirements succeed on v10, v10-supplemental, and v7.
    cli_outputs: dict[tuple[Path, str], str] = {}
    for matrix in (V10_MATRIX, V10_SUPPLEMENTAL_MATRIX, V7_MATRIX):
        for action, extra in (("derive", ["--shell"]), ("requirements", [])):
            res = subprocess.run(
                [sys.executable, str(RELEASE_SCOPE), action, "--matrix", str(matrix), "--scope", "all", *extra],
                cwd=ROOT,
                env=off_env,
                capture_output=True,
                text=True,
                timeout=120,
            )
            assert res.returncode == 0, f"{matrix.name} {action}: {res.stderr}"
            cli_outputs[(matrix, action)] = res.stdout

    # 2. Strict v7 superset invariant: zero dropped switches, expert families, Spark counts, or list tokens.
    v7_env, _ = release.derive(ROOT, V7_MATRIX, "all", off_env)
    v10_env, _ = release.derive(ROOT, V10_MATRIX, "all", off_env)
    assert set(v7_env) == set(v10_env)
    for key in sorted(v7_env):
        if key.endswith("_AOT"):
            if v7_env[key] == "ON":
                assert v10_env[key] == "ON", f"v10 dropped release switch {key}"
        else:
            dropped = release.tokens(v7_env[key]) - release.tokens(v10_env[key])
            assert not dropped, f"v10 dropped tokens from {key}: {sorted(dropped)}"

    # 3. Every release switch (including ML4, QWEN_DENSE, INKLING2_MINI, LING33, NEMOCHONK, MUSE_GLIMMER) is ON.
    for switch in release.SWITCHES:
        assert v10_env[f"CUTEAFD_RELEASE_{switch}_AOT"] == "ON", switch
    assert v10_env["CUTEAFD_RELEASE_FITQ_DENSE_CODES"] == ALL_FITQ_DENSE_CODES

    experts = release.tokens(v10_env["CUTEAFD_RELEASE_EXPERT_FAMILIES"])
    counts = release.tokens(v10_env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"])
    expected_experts = {
        V41_FITQ_M,
        V41_FITQ_X,
        "v41:exl3-k2p53-mul1",
        "v41_dspark:exl3-k34-mul1",
        "ling33:fp8",
        "ling33_post10:fp8",
        *LING33_FITQ_M.split(";"),
        *LING33_FITQ_X.split(";"),
        "nemochonk_nano:mxfp4",
        "nemochonk_flash:mxfp4",
        NEMOCHONK_FLASH_FITQ_M,
        NEMOCHONK_FLASH_FITQ_X,
        GLM54_FITQ_M,
        GLM54_FITQ_X,
        HY4F_FITQ_X,
        "hy4f:exl3-k45-mul1",
        "glmf:exl3-k34-mul1",
        "ml4:exl3-k45",
        "qwen4moe:exl3-k45-mul1",
        "inkling2:mxfp8",
        "inkling2:nvfp4a4",
        "inkling2_mini:mxfp8",
        "inkling2_mini:nvfp4a4",
        "dsv4f:rtx_backbone",
        "dsv4f:rtx_tp2",
        "dsv4f:spark",
        "ergo:exl3-k45-mul1",
        *release.qwen4_fitq_packages(ROOT),
    }
    assert expected_experts <= experts, sorted(expected_experts - experts)
    for prefix in (
        "ling33:fp8",
        "ling33_post10:fp8",
        "ling33_clamp10:fitq",
        "ling33_unclamped:fitq",
        "nemochonk_flash:fitq",
        "v41:fitq",
        "glm:fitq",
        "glmf:fitq",
        "hy4f:fitq",
        "qwen4moe:fitq",
    ):
        expected_worlds = {f"{prefix}={w}" for w in range(1, 9)}
        assert expected_worlds <= counts, sorted(expected_worlds - counts)
    assert {f"nemochonk_flash:mxfp4={w}" for w in range(2, 9)} <= counts
    assert {f"hy4f:exl3={w}" for w in range(1, 7)} <= counts
    assert {f"ml4:exl3={w}" for w in range(5, 9)} <= counts
    assert {"qwen4moe:exl3=1", "qwen4moe:exl3=2", "qwen4moe:exl3=4", "ergo:exl3=6"} <= counts

    # 4. v10 requirements cover 100% of v10-supplemental, Kimi K3.1, V4.1 FITQ2 vision, Ling-3.3 FP8,
    #    coordinator-only NemoChonk Nano FITQ2 (Class X trunk + Class M MTP, zero Spark scope changes),
    #    and all 24 fitq2 vision symbols.
    coord_only = release.tokens(v10_env["CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES"])
    assert coord_only == {NEMOCHONK_NANO_FITQ_M, NEMOCHONK_NANO_FITQ_X}
    assert NEMOCHONK_NANO_FITQ_M not in experts
    assert NEMOCHONK_NANO_FITQ_X not in experts
    assert not any(c.startswith("nemochonk_nano:fitq=") for c in counts)

    v10_reqs = json.loads(cli_outputs[(V10_MATRIX, "requirements")])
    supp_reqs = json.loads(cli_outputs[(V10_SUPPLEMENTAL_MATRIX, "requirements")])

    def _collect(records):
        return {
            "programs": {p for r in records for p in r.get("programs", [])},
            "experts": {e for r in records for e in r.get("experts", [])},
            "spark_experts": {e for r in records for e in r.get("spark_experts", [])},
            "fitq_slots": {k for r in records for k in r.get("fitq_slot_packages", {})},
            "fitq_ragged": {k for r in records for k, v in r.get("fitq_slot_packages", {}).items() if v.get("ragged")},
            "vision_syms": {s for r in records for s in r.get("fitq2_vision_symbols", [])},
        }

    v10_sets, supp_sets = _collect(v10_reqs), _collect(supp_reqs)
    for field, wanted in supp_sets.items():
        assert wanted <= v10_sets[field], f"v10 missing supplemental {field}: {sorted(wanted - v10_sets[field])}"
    assert {"kimik31", "fitq2_fq6_vision", "ling33", "ling332", "ling3", "ling32", "native_attention", "nemochonk"} <= v10_sets["programs"]
    assert NEMOCHONK_FLASH_FITQ_X in v10_sets["fitq_ragged"]
    assert NEMOCHONK_FLASH_FITQ_M in v10_sets["fitq_slots"]
    assert {NEMOCHONK_NANO_FITQ_M, NEMOCHONK_NANO_FITQ_X} <= v10_sets["fitq_slots"]
    assert NEMOCHONK_NANO_FITQ_M not in v10_sets["fitq_ragged"]
    assert NEMOCHONK_NANO_FITQ_X not in v10_sets["fitq_ragged"]
    assert NEMOCHONK_NANO_FITQ_M not in v10_sets["spark_experts"]
    assert NEMOCHONK_NANO_FITQ_X not in v10_sets["spark_experts"]
    assert len(v10_sets["vision_syms"]) == 24  # hy4f (3) + glm54 (7) + ling33 (6) + nemochonk (8)
    ling_fp8 = next(r for r in v10_reqs if r["name"] == "ling33-fp8-export-max")
    assert set(ling_fp8["experts"]) == {"ling33:fp8", "ling33_post10:fp8"}
    assert "native_attention" in ling_fp8["programs"]

    # 5. Live vs offline byte-identical parity when /mnt/sparknest/hf-home snapshots are mounted.
    live_root = Path("/mnt/sparknest/hf-home/hub")
    v41_snap = (
        live_root
        / "models--Morrowmake--DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw"
        / "snapshots/7909f6e2e8aa5b920d9f03551bc8bcfdba15b4d1"
    )
    if v41_snap.is_dir():
        live_env = {
            **off_env,
            "HF_HOME": "/mnt/sparknest/hf-home",
            "CUTEAFD_NAMESPACE_ROOT": "/mnt/sparknest",
        }
        live_jobs = [
            (matrix, action, extra)
            for matrix in (V10_MATRIX, V10_SUPPLEMENTAL_MATRIX)
            for action, extra in (("derive", ["--shell"]), ("requirements", []))
        ]
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                (
                    matrix,
                    action,
                    pool.submit(
                        subprocess.run,
                        [sys.executable, str(RELEASE_SCOPE), action, "--matrix", str(matrix), "--scope", "all", *extra],
                        cwd=ROOT,
                        env=live_env,
                        capture_output=True,
                        text=True,
                        timeout=120,
                        check=True,
                    ),
                )
                for matrix, action, extra in live_jobs
            ]
            for matrix, action, fut in futs:
                live_res = fut.result()
                assert live_res.stdout == cli_outputs[(matrix, action)], f"live/offline mismatch for {matrix.name} {action}"


def test_v10_offline_pinned_revisions_fail_closed_on_unpinned_sha(tmp_path: Path, monkeypatch) -> None:
    """Offline pin tables only match their exact recorded immutable revision; arbitrary SHAs fail closed."""
    release = _load_release_scope()
    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    off_env = {
        "HF_HOME": str(empty_hf),
        "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
        "HF_HUB_OFFLINE": "1",
    }
    bogus_rev = "0" * 40
    for entry, pattern in (
        (
            {
                "family": "deepseek_v41",
                "config": "examples/configs/v41-flash-1214-min.config",
                "set": {
                    "MODEL_ID": "Morrowmake/DeepSeek-V4.1-Flash-1214-FITQ2-2.60bpw",
                    "MODEL_REVISION": bogus_rev,
                },
            },
            "checkpoint snapshot with config.json and fitq_manifest.json is missing",
        ),
        (
            {
                "family": "nemochonk",
                "config": "examples/configs/nemochonk-nano-mxfp4-2rtx.config",
                "set": {
                    "MODEL_ID": "wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-2.75bpw",
                    "MODEL_REVISION": bogus_rev,
                },
            },
            "checkpoint snapshot with config.json and fitq_manifest.json is missing",
        ),
        (
            {
                "family": "deepseek_v4",
                "config": "examples/configs/deepseek-v4-pro-exl3-max.config",
                "set": {"MODEL_REVISION": bogus_rev},
            },
            "model.safetensors.index.json is missing",
        ),
        (
            {
                "family": "ernie55_flash",
                "config": "examples/configs/ernie55-flash-exl3-k4-mc-min.config",
                "set": {"MODEL_REVISION": bogus_rev},
            },
            "ernie55_flash target AOT requires published EXL3 K4 expert metadata",
        ),
        (
            {
                "family": "qwen3_5",
                "config": "examples/configs/qwen35-9b-bf16-min.config",
                "set": {"MODEL_REVISION": bogus_rev},
            },
            "dense Qwen WIP AOT scopes require checkpoint config.json",
        ),
    ):
        with pytest.raises(ValueError, match=pattern):
            release.entry_scopes(ROOT, entry, off_env)


def test_build_sh_dry_run_v10_complete_scope_offline(tmp_path: Path) -> None:
    """build.sh --scope all --dry-run with release-smoke-v10.json succeeds offline and enables all v10 flags."""
    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    res = _run_build_dry_run(
        tmp_path,
        matrix=V10_MATRIX,
        scope="all",
        extra_env={
            "HF_HOME": str(empty_hf),
            "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
            "HF_HUB_OFFLINE": "1",
            "CUTEAFD_RELEASE_FITQ_RAGGED": None,
            "CUTEAFD_RELEASE_FITQ2_VISION_AOT": None,
        },
    )
    assert res.returncode == 0, res.stderr
    assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == "nemochonk_flash"
    assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "ON"
    assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_VISION_ATTENTION_AOT") == "ON"
    assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_FITQ_DENSE_CODES") == ALL_FITQ_DENSE_CODES
    for var in (
        "CUTEAFD_RELEASE_ML4_AOT",
        "CUTEAFD_RELEASE_QWEN_DENSE_AOT",
        "CUTEAFD_RELEASE_INKLING2_MINI_AOT",
        "CUTEAFD_RELEASE_LING33_AOT",
        "CUTEAFD_RELEASE_NEMOCHONK_AOT",
        "CUTEAFD_RELEASE_MUSE_GLIMMER_AOT",
        "CUTEAFD_RELEASE_GLM54_AOT",
        "CUTEAFD_RELEASE_HY4F_AOT",
        "CUTEAFD_RELEASE_QWEN4_MOE_AOT",
        "CUTEAFD_RELEASE_ERGO_AOT",
    ):
        assert _extract_exported_var(res.stdout, var) == "ON", var


def test_nemochonk_nano_dual_rtx_coordinator_inventory_refuses_tp1_only_package(tmp_path: Path, monkeypatch) -> None:
    """#1738: coordinator fp8-nemochonk_nano ships both tp1 and tp2; dual-RTX Nano must refuse tp1-only while 1-RTX requires tp1."""
    release = _load_release_scope()
    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(empty_ns))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    nano_max, = release.requirements(ROOT, V10_MATRIX, "nemochonk-nano-mxfp4-max")
    assert nano_max["dual"] is True
    assert nano_max["experts"] == ["nemochonk_nano:mxfp4"]

    nano_min, = release.requirements(ROOT, V10_MATRIX, "nemochonk-nano-mxfp4-min")
    assert nano_min["dual"] is False
    assert nano_min["experts"] == ["nemochonk_nano:mxfp4"]

    pkg_dir = tmp_path / "image/lib/fp8/fp8-nemochonk_nano"

    def write_pkg(layouts: tuple[str, ...]) -> None:
        if pkg_dir.exists():
            shutil.rmtree(pkg_dir)
        pkg_dir.mkdir(parents=True)
        files = {}
        layout_map = {}
        for layout in layouts:
            so = pkg_dir / layout / "libcuteafd_fp8moe.so"
            so.parent.mkdir(parents=True, exist_ok=True)
            so.write_bytes(b"nano")
            files[f"{layout}/libcuteafd_fp8moe.so"] = {
                "bytes": 4,
                "sha256": hashlib.sha256(b"nano").hexdigest(),
            }
            layout_map[layout] = {"intermediate": 4096}
        manifest = {
            "schema": "cuteafd.fp8moe-package.v1",
            "role": "coordinator",
            "geometry": "nemochonk_nano",
            "layouts": layout_map,
            "files": files,
        }
        (pkg_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    nano_max_pkg_only = {**nano_max, "programs": []}
    nano_max_pkg_only.pop("fitq_dense_int8_decode", None)
    nano_min_pkg_only = {**nano_min, "programs": []}
    nano_min_pkg_only.pop("fitq_dense_int8_decode", None)

    # Dual-RTX nemochonk-nano-mxfp4-max refuses tp1-only and tp2-only; passes with tp1+tp2.
    write_pkg(("tp1",))
    with pytest.raises(ValueError, match=r"fp8/fp8-nemochonk_nano: missing layouts \['tp2'\]"):
        release.check_inventory(tmp_path / "image", "coordinator", [nano_max_pkg_only], symbols=set())
    # Single-RTX nemochonk-nano-mxfp4-min accepts tp1.
    release.check_inventory(tmp_path / "image", "coordinator", [nano_min_pkg_only], symbols=set())

    write_pkg(("tp2",))
    with pytest.raises(ValueError, match=r"fp8/fp8-nemochonk_nano: missing layouts \['tp1'\]"):
        release.check_inventory(tmp_path / "image", "coordinator", [nano_max_pkg_only], symbols=set())
    with pytest.raises(ValueError, match=r"fp8/fp8-nemochonk_nano: missing layouts \['tp1'\]"):
        release.check_inventory(tmp_path / "image", "coordinator", [nano_min_pkg_only], symbols=set())

    write_pkg(("tp1", "tp2"))
    release.check_inventory(tmp_path / "image", "coordinator", [nano_max_pkg_only], symbols=set())
    release.check_inventory(tmp_path / "image", "coordinator", [nano_min_pkg_only], symbols=set())


def test_nemochonk_flash_dual_rtx_coordinator_inventory_refuses_tp1_only_package(tmp_path: Path, monkeypatch) -> None:
    """#1662 / #5723 [NIT]: only TP1-only coordinator families (glmfdense, inkling2_mini) skip tp2; 2-RTX NemoChonk-Flash must refuse tp1-only."""
    release = _load_release_scope()
    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(empty_ns))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    flash_max, = release.requirements(ROOT, V10_MATRIX, "nemochonk-flash-mxfp4-max")
    assert flash_max["dual"] is True
    assert flash_max["experts"] == ["nemochonk_flash:mxfp4"]

    intermediate = release.flash_reply_geometry(ROOT)["intermediate"]
    pkg_dir = tmp_path / "image/lib/fp8/fp8-nemochonk_flash"

    def write_pkg(layouts: tuple[str, ...]) -> None:
        files = {}
        layout_map = {}
        for layout in layouts:
            so = pkg_dir / layout / "libcuteafd_fp8moe.so"
            so.parent.mkdir(parents=True, exist_ok=True)
            so.write_bytes(b"flash")
            files[f"{layout}/libcuteafd_fp8moe.so"] = {
                "bytes": 5,
                "sha256": hashlib.sha256(b"flash").hexdigest(),
            }
            layout_map[layout] = {"intermediate": intermediate}
        manifest = {
            "schema": "cuteafd.fp8moe-package.v1",
            "role": "coordinator",
            "geometry": "nemochonk_flash",
            "layouts": layout_map,
            "files": files,
        }
        (pkg_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    flash_pkg_only = {**flash_max, "programs": [], "spark_experts": []}
    flash_pkg_only.pop("fitq_dense_int8_decode", None)

    write_pkg(("tp1",))
    with pytest.raises(ValueError, match=r"fp8/fp8-nemochonk_flash: missing layouts \['tp2'\]"):
        release.check_inventory(tmp_path / "image", "coordinator", [flash_pkg_only], symbols=set())

    write_pkg(("tp1", "tp2"))
    release.check_inventory(tmp_path / "image", "coordinator", [flash_pkg_only], symbols=set())


def test_nemochonk_34bpw_no_zeros_offline_pin_and_fail_closed(tmp_path: Path) -> None:
    """Explicitly guard the 3.4bpw-no-zeros offline pin even without SparkNest mounted."""
    release = _load_release_scope()
    main = json.loads(V10_MATRIX.read_text(encoding="utf-8"))
    no_zeros_entry = next(e for e in main["entries"] if e["name"] == "nemochonk-flash-fitq2-3.4bpw-no-zeros-max")
    model_id = "wrldsuksgo2mars/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros"
    revision = "a659b4786b26c18dcf028e117ac506f8d60a574d"
    assert no_zeros_entry["set"]["MODEL_ID"] == model_id
    assert no_zeros_entry["set"]["MODEL_REVISION"] == revision
    assert release.FITQ2_OFFLINE_PACKAGES[(model_id, revision)] == ("nemochonk", NEMOCHONK_FLASH_FITQ_X)
    assert release.FITQ2_RAGGED_OFFLINE_PACKAGES[(model_id, revision)] == "nemochonk_flash"
    assert release.FITQ2_VISION_OFFLINE_PACKAGES[(model_id, revision)] == "nemochonk"

    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    off_env = {
        "HF_HOME": str(empty_hf),
        "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
        "HF_HUB_OFFLINE": "1",
    }
    family, _, scopes = release.entry_scopes(ROOT, no_zeros_entry, off_env)
    assert family == "nemochonk"
    assert scopes["CUTEAFD_WIP_NEMOCHONK_AOT"] == "ON"
    assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == NEMOCHONK_FLASH_FITQ_X
    assert scopes["CUTEAFD_WIP_FITQ_RAGGED"] == "nemochonk_flash"

    # Unpinned revision for the same model must fail closed offline.
    bad_entry = {**no_zeros_entry, "set": {**no_zeros_entry["set"], "MODEL_REVISION": "0" * 40}}
    with pytest.raises(ValueError, match="checkpoint snapshot with config.json and fitq_manifest.json is missing"):
        release.entry_scopes(ROOT, bad_entry, off_env)


def test_v41_fitq_coordinator_inventory_requires_v41_fitq_dense_a8_decode(tmp_path: Path, monkeypatch) -> None:
    """#1662 / #5723 [NIT]: deepseek_v41 FITQ 2.0 entries enforce v41_fitq dense INT8 decode without breaking Mia MUL1."""
    from unittest.mock import MagicMock

    release = _load_release_scope()
    assert release.FITQ_DENSE_A8_DECODE_INVENTORY["deepseek_v41"] == "v41_fitq"

    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(empty_ns))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    v41_fitq_req, = release.requirements(ROOT, V10_MATRIX, "v41-flash-1214-fitq2-2.60bpw-min")
    v41_mul1_req, = release.requirements(ROOT, V10_MATRIX, "v41-flash-1214-exl3-max")
    v41_mxfp4_req, = release.requirements(ROOT, V10_MATRIX, "v41-flash-1214-min")

    expected_needs = release.fitq_dense_int8_decode(ROOT)["v41_fitq"]
    assert "dense_trellis_k6" in v41_fitq_req["programs"]
    assert "fitq2_fq6_vision" in v41_fitq_req["programs"]
    assert v41_fitq_req["fitq_dense_int8_decode"] == {"v41_fitq": expected_needs}
    assert "dense_trellis_k6" in v41_mul1_req["programs"]
    assert "fitq_dense_int8_decode" not in v41_mul1_req
    assert "dense_trellis_k6" not in v41_mxfp4_req["programs"]
    assert "fitq_dense_int8_decode" not in v41_mxfp4_req

    # Build a synthetic dense PROGRAMS.json (without compiling) for glmf-only vs v41_fitq-only.
    for mod in ("trellis_linear", "trellis_transform", "qwen4moe_split"):
        monkeypatch.setitem(sys.modules, "b12x.integration.cuteafd." + mod, MagicMock())
    monkeypatch.syspath_prepend(str(ROOT / "python/tools/lib"))
    dense_spec = importlib.util.spec_from_file_location(
        "v41_fitq_dense_test", ROOT / "python/tools/aot/export_b12x_dense_trellis_k6_aot.py"
    )
    dense = importlib.util.module_from_spec(dense_spec)
    dense_spec.loader.exec_module(dense)

    def build_dense(fams: tuple[str, ...]):
        codes = tuple(c for c in release.FITQ_DENSE_CODES if any(c in dense.fitq_extra_codes(f) for f in fams))
        header = {"architectures": list(fams), "row_policies": dense.row_policies(fams), "fitq_abi": 1}
        work: list = []
        dense.add_fitq_extra_codes(work, header, fams, codes)
        dense.add_fitq_a8_decode(work, header, fams)
        names = {item[1] for item in work} | {
            row[k] for row in header["row_policies"] for k in ("native_input", "output_program")
        }
        progs = [{"family": "dense_trellis_k6", "name": "dense_trellis_k6_" + n} for n in sorted(names)]
        progs.append({"family": "fitq2_fq6_vision", "name": "fitq2_fq6_vision_k1024_n3072_r128_a8_bias"})
        return {"programs": progs, "families": {"dense_trellis_k6": header}}

    inv = tmp_path / "v41-coord-inv"
    (inv / "share/V41_EXPERT_WORKSPACES").mkdir(parents=True)
    for stub in ("V41_EXPERT_AOT.json", "V41_FP8_AOT.json", "V41_EXPERT_WORKSPACES/mxfp4_rtx_backbone.json"):
        (inv / "share" / stub).write_text('{"variants":[1]}', encoding="utf-8")

    # Strip routed expert packages so only dense_trellis_k6 + fitq2_fq6_vision checks execute.
    v41_fitq_dense_only = {**v41_fitq_req, "experts": [], "spark_experts": []}

    # An image with only glmf dense programs (missing v41_fitq) must FAIL closed.
    (inv / "share/PROGRAMS.json").write_text(json.dumps(build_dense(("glmf",))), encoding="utf-8")
    with pytest.raises(ValueError, match=r"lacks dense INT8 decode programs that its families need: v41_fitq"):
        release.check_inventory(inv, "coordinator", [v41_fitq_dense_only], symbols=set())

    # An image with v41_fitq dense programs (and no Mia MUL1 v41 shapes) PASSES.
    (inv / "share/PROGRAMS.json").write_text(json.dumps(build_dense(("v41_fitq",))), encoding="utf-8")
    release.check_inventory(inv, "coordinator", [v41_fitq_dense_only], symbols=set())


def test_default_matrix_is_v10_across_cli_and_plain_build_sh_dry_run(tmp_path: Path, monkeypatch) -> None:
    """#1662: DEFAULT_MATRIX flips to release-smoke-v10.json for release-scope.py and plain build.sh --scope all."""
    release = _load_release_scope()
    assert release.DEFAULT_MATRIX == "scripts/bench/release-smoke-v10.json"
    assert release.V7_MATRIX in release.COMPLETE_RELEASE_MATRICES

    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    off_env = {
        k: v
        for k, v in minimal_env().items()
        if not k.startswith(("CUTEAFD_RELEASE_", "HF_")) and k != "CUTEAFD_NAMESPACE_ROOT"
    }
    off_env.update({
        "HF_HOME": str(empty_hf),
        "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
        "HF_HUB_OFFLINE": "1",
    })

    # 1. `release-scope.py default-matrix` reports scripts/bench/release-smoke-v10.json.
    dm = subprocess.run(
        [sys.executable, str(RELEASE_SCOPE), "default-matrix"],
        cwd=ROOT,
        env=off_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert dm.stdout.strip() == "scripts/bench/release-smoke-v10.json"

    # 2. `derive` and `requirements` with no `--matrix` match explicit `--matrix release-smoke-v10.json` byte-for-byte.
    for action, extra in (("derive", ["--shell"]), ("requirements", [])):
        default_res = subprocess.run(
            [sys.executable, str(RELEASE_SCOPE), action, "--scope", "all", *extra],
            cwd=ROOT,
            env=off_env,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        explicit_res = subprocess.run(
            [sys.executable, str(RELEASE_SCOPE), action, "--matrix", str(V10_MATRIX), "--scope", "all", *extra],
            cwd=ROOT,
            env=off_env,
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
        assert default_res.stdout == explicit_res.stdout, action

    # 3. Plain `build.sh --scope all --dry-run` (no CUTEAFD_RELEASE_MATRIX) matches explicit v10 byte-for-byte.
    plain_res = _run_build_dry_run(
        tmp_path,
        matrix=None,
        scope="all",
        extra_env={
            "HF_HOME": str(empty_hf),
            "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
            "HF_HUB_OFFLINE": "1",
        },
    )
    assert plain_res.returncode == 0, plain_res.stderr
    explicit_build_res = _run_build_dry_run(
        tmp_path,
        matrix=V10_MATRIX,
        scope="all",
        extra_env={
            "HF_HOME": str(empty_hf),
            "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
            "HF_HUB_OFFLINE": "1",
        },
    )
    assert explicit_build_res.returncode == 0, explicit_build_res.stderr
    assert plain_res.stdout == explicit_build_res.stdout
    expected_sha = hashlib.sha256(V10_MATRIX.read_bytes()).hexdigest()
    assert _extract_exported_var(plain_res.stdout, "CUTEAFD_RELEASE_MATRIX_SHA256") == expected_sha
    assert _extract_exported_var(plain_res.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == "nemochonk_flash"
    assert _extract_exported_var(plain_res.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "ON"
    assert _extract_exported_var(plain_res.stdout, "CUTEAFD_RELEASE_NEMOCHONK_AOT") == "ON"
    assert _extract_exported_var(plain_res.stdout, "CUTEAFD_RELEASE_LING33_AOT") == "ON"
    assert _extract_exported_var(plain_res.stdout, "CUTEAFD_RELEASE_MUSE_GLIMMER_AOT") == "ON"

    # 4. `revision_requirements` (used by push-containers.sh publish check) resolves v10 entries at HEAD.
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(empty_ns))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    rev_names = {entry["name"] for entry in release.revision_requirements(ROOT, head)}
    assert {
        "v41-flash-1214-fitq2-2.60bpw-min",
        "nemochonk-nano-fitq2-2.8bpw-min",
        "nemochonk-nano-fitq2-2.8bpw-max",
        "nemochonk-flash-fitq2-3.4bpw-no-zeros-min",
        "ling33-fitq2-4bpw-min",
        "muse-glimmer-1.5-30b-fitq2-k6-min",
    } <= rev_names


def test_revision_requirements_cli_fresh_subprocess_archives_sparkinfer_capabilities(tmp_path: Path) -> None:
    """`release-scope.py requirements --revision HEAD` (used by push-containers.sh) must archive
    `python/tools/lib/_sparkinfer_capabilities.py` and succeed in a fresh interpreter with empty sys.modules."""
    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    off_env = {
        k: v
        for k, v in minimal_env().items()
        if not k.startswith(("CUTEAFD_RELEASE_", "HF_")) and k != "CUTEAFD_NAMESPACE_ROOT"
    }
    off_env.update({
        "HF_HOME": str(empty_hf),
        "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
        "HF_HUB_OFFLINE": "1",
    })
    head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    res = subprocess.run(
        [sys.executable, str(RELEASE_SCOPE), "requirements", "--revision", head],
        cwd=ROOT,
        env=off_env,
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    reqs = {entry["name"]: entry for entry in json.loads(res.stdout)}
    for card in ("nemochonk-nano-fitq2-2.8bpw-min", "nemochonk-nano-fitq2-2.8bpw-max"):
        assert reqs[card]["experts"] == [NEMOCHONK_NANO_FITQ_M, NEMOCHONK_NANO_FITQ_X]
        assert reqs[card]["spark_experts"] == []
    assert "fitq-dense-int8-decode" in reqs
    assert {"nemochonk", "hy4f", "v41_fitq"} <= set(reqs["fitq-dense-int8-decode"]["fitq_dense_int8_decode"])
    assert "fitq2-vision-aot" in reqs


def test_nemochonk_nano_fitq2_28bpw_coordinator_only_offline_and_inventory(tmp_path: Path, monkeypatch) -> None:
    """#1740: NemoChonk-Nano-95B FITQ2 2.8bpw-auto derives coordinator-only Class X trunk + Class M MTP
    (rtx-tp1 & rtx-tp2, 0 Spark changes)."""
    release = _load_release_scope()
    model_id = "wrldsuksgo2mars/NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto"
    revision = "d9014ea143c2160c2828ef3272be6edfbad21106"
    nano_both = f"{NEMOCHONK_NANO_FITQ_M};{NEMOCHONK_NANO_FITQ_X}"

    assert release.FITQ2_OFFLINE_PACKAGES[(model_id, revision)] == ("nemochonk", NEMOCHONK_NANO_FITQ_X)
    assert release.FITQ2_MTP_OFFLINE_PACKAGES[(model_id, revision)] == NEMOCHONK_NANO_FITQ_M
    assert release.FITQ2_VISION_OFFLINE_PACKAGES[(model_id, revision)] == "nemochonk"
    assert (model_id, revision) not in release.FITQ2_RAGGED_OFFLINE_PACKAGES

    empty_hf = tmp_path / "empty-hf"
    empty_ns = tmp_path / "empty-ns"
    empty_hf.mkdir()
    empty_ns.mkdir()
    off_env = {
        k: v
        for k, v in minimal_env().items()
        if not k.startswith(("CUTEAFD_RELEASE_", "HF_")) and k != "CUTEAFD_NAMESPACE_ROOT"
    }
    off_env.update({
        "HF_HOME": str(empty_hf),
        "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
        "HF_HUB_OFFLINE": "1",
    })
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(empty_ns))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    # 1. Offline narrow derivation for both min (1x RTX) and max (2x RTX) routes Nano FITQ2 (Class X trunk
    #    + Class M MTP) strictly to CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES with zero Spark changes.
    for card in ("nemochonk-nano-fitq2-2.8bpw-min", "nemochonk-nano-fitq2-2.8bpw-max"):
        env, entries = release.derive(ROOT, V10_MATRIX, card, off_env)
        assert [e["name"] for e in entries] == [card]
        assert env["CUTEAFD_RELEASE_NEMOCHONK_AOT"] == "ON"
        assert env["CUTEAFD_RELEASE_FITQ_DENSE_CODES"] == ALL_FITQ_DENSE_CODES
        assert env["CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES"] == nano_both
        assert env["CUTEAFD_RELEASE_EXPERT_FAMILIES"] == ""
        assert env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"] == ""
        assert "CUTEAFD_RELEASE_FITQ2_VISION_AOT" not in env

        # build.sh dry-run enables FITQ2_VISION_AOT=ON and leaves FITQ_RAGGED empty (Nano is non-ragged).
        dry = _run_build_dry_run(
            tmp_path,
            matrix=V10_MATRIX,
            scope=card,
            extra_env={
                "HF_HOME": str(empty_hf),
                "CUTEAFD_NAMESPACE_ROOT": str(empty_ns),
                "HF_HUB_OFFLINE": "1",
                "CUTEAFD_RELEASE_FITQ_RAGGED": None,
                "CUTEAFD_RELEASE_FITQ2_VISION_AOT": None,
            },
        )
        assert dry.returncode == 0, f"{card}: {dry.stderr}"
        assert _extract_exported_var(dry.stdout, "CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES") == nano_both
        assert _extract_exported_var(dry.stdout, "CUTEAFD_RELEASE_EXPERT_FAMILIES") == ""
        assert _extract_exported_var(dry.stdout, "CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS") == ""
        assert _extract_exported_var(dry.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == ""
        assert _extract_exported_var(dry.stdout, "CUTEAFD_RELEASE_FITQ2_VISION_AOT") == "ON"

    # SPECULATOR=off offline omits the MTP-only Class M package.
    _, _, off_spec_scopes = release.entry_scopes(
        ROOT,
        {
            "name": "nano-fitq2-spec-off",
            "family": "nemochonk",
            "config": "examples/configs/nemochonk-nano-fitq2-2.8bpw-min.config",
            "set": {"SPECULATOR": "off"},
        },
        off_env,
    )
    assert off_spec_scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == NEMOCHONK_NANO_FITQ_X

    # 2. Explicit Spark attachment (SPARK_COUNT > 0) promotes ONLY trunk Class X to EXPERT_FAMILIES;
    #    MTP Class M stays strictly in COORDINATOR_ONLY_EXPERT_FAMILIES (never exported to Sparks).
    spark_matrix = tmp_path / "nano-spark.json"
    spark_matrix.write_text(
        json.dumps({
            "entries": [{
                "name": "nano-fitq2-2spark",
                "family": "nemochonk",
                "config": "examples/configs/nemochonk-nano-fitq2-2.8bpw-min.config",
                "set": {"SPARK_COUNT": "2", "EXPERT_BACKEND": "spark"},
            }]
        }),
        encoding="utf-8",
    )
    spark_env, _ = release.derive(ROOT, spark_matrix, "nano-fitq2-2spark", off_env)
    assert spark_env["CUTEAFD_RELEASE_EXPERT_FAMILIES"] == NEMOCHONK_NANO_FITQ_X
    assert spark_env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"] == "nemochonk_nano:fitq=2"
    assert spark_env["CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES"] == NEMOCHONK_NANO_FITQ_M

    # 2b. Spark-eligible geometry (nemochonk_flash) with Class X trunk + Class M MTP keeps Class M
    #     strictly coordinator-only on both SPARK_COUNT=2 and SPARK_COUNT=0 narrow derivations.
    wip_fixtures_spec = importlib.util.spec_from_file_location(
        "wip_fixtures_for_split_flash", ROOT / "scripts/tests/test_wip_aot_scopes.py"
    )
    wip_fixtures = importlib.util.module_from_spec(wip_fixtures_spec)
    wip_fixtures_spec.loader.exec_module(wip_fixtures)
    flash_split_snap = wip_fixtures._write_fitq2_snapshot(
        tmp_path / "flash-trunk-x-mtp-m",
        family="nemochonk",
        variant="flash",
        routed_codes=("fq1p5", "fq4"),
        mtp_code="fq3",
    )
    for spk in ("0", "2"):
        flash_split_matrix = tmp_path / f"flash-split-{spk}.json"
        flash_split_matrix.write_text(
            json.dumps({
                "entries": [{
                    "name": f"flash-split-spk{spk}",
                    "family": "nemochonk",
                    "config": "examples/configs/nemochonk-flash-mxfp4-min.config",
                    "set": {
                        "MODEL_ID": str(flash_split_snap),
                        "MODEL_REVISION": "",
                        "SPARK_COUNT": spk,
                        "VISION": "off",
                    },
                }]
            }),
            encoding="utf-8",
        )
        fs_env, _ = release.derive(ROOT, flash_split_matrix, f"flash-split-spk{spk}", off_env)
        assert fs_env["CUTEAFD_RELEASE_EXPERT_FAMILIES"] == NEMOCHONK_FLASH_FITQ_X
        assert fs_env["CUTEAFD_RELEASE_COORDINATOR_ONLY_EXPERT_FAMILIES"] == NEMOCHONK_FLASH_FITQ_M
        assert fs_env["CUTEAFD_RELEASE_GENERIC_SPARK_COUNTS"] == (f"nemochonk_flash:fitq={spk}" if spk != "0" else "")

    # 3. Unpinned revision fails closed offline.
    bad_entry = {
        "name": "nemochonk-nano-fitq2-unpinned",
        "family": "nemochonk",
        "config": "examples/configs/nemochonk-nano-fitq2-2.8bpw-min.config",
        "set": {"MODEL_REVISION": "0" * 40},
    }
    with pytest.raises(ValueError, match="checkpoint snapshot with config.json and fitq_manifest.json is missing"):
        release.entry_scopes(ROOT, bad_entry, off_env)

    # 4. Coordinator inventory requires BOTH Class M (MTP) and Class X (trunk), non-ragged,
    #    for rtx-tp1 (min) and rtx-tp1 + rtx-tp2 (max), plus all 8 fitq2_nemochonk vision symbols;
    #    Spark inventory skips both (spark_count=0).
    nano_min, nano_max = release.requirements(
        ROOT, V10_MATRIX, "nemochonk-nano-fitq2-2.8bpw-min,nemochonk-nano-fitq2-2.8bpw-max"
    )
    assert nano_min["dual"] is False and nano_max["dual"] is True
    for req in (nano_min, nano_max):
        assert req["family"] == "nemochonk"
        assert req["spark_count"] == 0 and req["spark_experts"] == []
        assert req["experts"] == [NEMOCHONK_NANO_FITQ_M, NEMOCHONK_NANO_FITQ_X]
        assert req["fitq2_vision_group"] == "fitq2_nemochonk"
        assert len(req["fitq2_vision_symbols"]) == 8
        for pkg in (NEMOCHONK_NANO_FITQ_M, NEMOCHONK_NANO_FITQ_X):
            contract = req["fitq_slot_packages"][pkg]
            assert contract["geometry"] == "nemochonk_nano"
            assert not contract.get("ragged")
            assert {"m1", "m1-a8-decode", "m64-a8-decode", "m4096-a8"} <= set(contract["programs"]["coordinator"])
            assert not any(p.endswith("-ragged") for p in contract["programs"]["coordinator"])

    vision_syms = set(nano_max["fitq2_vision_symbols"])

    def write_nano_fitq_pkg(root: Path, pkg: str, layouts: list[str]) -> None:
        contract = nano_max["fitq_slot_packages"][pkg]
        pkg_dir = root / "lib/exl3" / ("exl3-" + pkg.replace(":exl3-", "-"))
        if pkg_dir.exists():
            shutil.rmtree(pkg_dir)
        variants, files = [], {}
        for layout in layouts:
            for prog in contract["programs"]["coordinator"]:
                directory = f"{layout}/{prog}"
                variants.append({"directory": directory, "bits": contract["bits"], "codebook": "fitq", "fitq_abi": 1})
                for fname in release.FITQ_PROGRAM_FILES:
                    f = pkg_dir / directory / fname
                    f.parent.mkdir(parents=True, exist_ok=True)
                    f.write_bytes(b"n")
                    files[f"{directory}/{fname}"] = {"bytes": 1, "sha256": hashlib.sha256(b"n").hexdigest()}
        manifest = {
            "schema": "cuteafd.exl3-package.v1",
            "role": "coordinator",
            "geometry": "nemochonk_nano",
            "codebook": "fitq",
            "fitq_abi": 1,
            "variants": variants,
            "files": files,
        }
        pkg_dir.mkdir(parents=True, exist_ok=True)
        (pkg_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    min_pkg_only = {**nano_min, "programs": []}
    min_pkg_only.pop("fitq_dense_int8_decode", None)
    max_pkg_only = {**nano_max, "programs": []}
    max_pkg_only.pop("fitq_dense_int8_decode", None)

    # Missing MTP Class M package (Class X only) fails closed on coordinator inventory.
    inv = tmp_path / "nano-fitq-inv"
    write_nano_fitq_pkg(inv, NEMOCHONK_NANO_FITQ_X, ["rtx-tp1", "rtx-tp2"])
    with pytest.raises(ValueError, match=r"missing or invalid manifest\.json"):
        release.check_inventory(inv, "coordinator", [min_pkg_only], symbols=vision_syms)

    # Both Class M and Class X with rtx-tp1 satisfy min; max still requires rtx-tp2.
    write_nano_fitq_pkg(inv, NEMOCHONK_NANO_FITQ_M, ["rtx-tp1"])
    write_nano_fitq_pkg(inv, NEMOCHONK_NANO_FITQ_X, ["rtx-tp1"])
    release.check_inventory(inv, "coordinator", [min_pkg_only], symbols=vision_syms)
    with pytest.raises(ValueError, match=r"missing layouts \['rtx-tp2'\]"):
        release.check_inventory(inv, "coordinator", [max_pkg_only], symbols=vision_syms)

    write_nano_fitq_pkg(inv, NEMOCHONK_NANO_FITQ_M, ["rtx-tp1", "rtx-tp2"])
    write_nano_fitq_pkg(inv, NEMOCHONK_NANO_FITQ_X, ["rtx-tp1", "rtx-tp2"])
    release.check_inventory(inv, "coordinator", [min_pkg_only, max_pkg_only], symbols=vision_syms)
    with pytest.raises(ValueError, match="fitq2_nemochonk"):
        release.check_inventory(inv, "coordinator", [max_pkg_only], symbols=set())

    # Spark inventory skips both entries completely even with an empty root/symbol set.
    release.check_inventory(tmp_path / "empty-spark", "expert", [nano_min, nano_max], symbols=set())

    # 4. If the live SparkNest snapshot is mounted, live and offline derive + requirements match byte-for-byte.
    live_snap = (
        Path("/mnt/sparknest/hf-home/hub")
        / "models--wrldsuksgo2mars--NemoChonk-Nano-95B-A7B-Preview-FITQ2-2.8bpw-auto"
        / "snapshots"
        / revision
    )
    if live_snap.is_dir():
        live_env = {
            **off_env,
            "HF_HOME": "/mnt/sparknest/hf-home",
            "CUTEAFD_NAMESPACE_ROOT": "/mnt/sparknest",
        }
        scope = "nemochonk-nano-fitq2-2.8bpw-min,nemochonk-nano-fitq2-2.8bpw-max"
        for action, extra in (("derive", ["--shell"]), ("requirements", [])):
            off_res = subprocess.run(
                [sys.executable, str(RELEASE_SCOPE), action, "--matrix", str(V10_MATRIX), "--scope", scope, *extra],
                cwd=ROOT, env=off_env, capture_output=True, text=True, check=True, timeout=120,
            )
            live_res = subprocess.run(
                [sys.executable, str(RELEASE_SCOPE), action, "--matrix", str(V10_MATRIX), "--scope", scope, *extra],
                cwd=ROOT, env=live_env, capture_output=True, text=True, check=True, timeout=120,
            )
            assert live_res.stdout == off_res.stdout, f"live/offline mismatch for Nano FITQ2 {action}"
