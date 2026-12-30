"""#1625: v10 release build defaults (FITQ_RAGGED, FITQ_DENSE_CODES) and V4.1 FITQ 2.0 target-only roster."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))
from hermetic_env import minimal_env  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
BUILD_SH = ROOT / "build.sh"
BUILD_RELEASE_ARTIFACTS = ROOT / "scripts/build/build-release-artifacts.sh"
V10_MATRIX = ROOT / "scripts/bench/release-smoke-v10.json"
V7_MATRIX = ROOT / "scripts/bench/release-smoke-v7.json"

NEMOCHONK_FLASH_FITQ_X = (
    "nemochonk_flash:exl3-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5"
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


def _run_build_dry_run(
    tmp_path: Path,
    *,
    matrix: Path,
    scope: str,
    extra_env: dict[str, str | None] | None = None,
) -> subprocess.CompletedProcess[str]:
    stub_bin = _stub_tools(tmp_path)
    cfg = _dry_run_config(tmp_path)
    env = {
        k: v
        for k, v in minimal_env().items()
        if not k.startswith("CUTEAFD_RELEASE_")
    }
    env["PATH"] = f"{stub_bin}:{os.environ['PATH']}"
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
        timeout=120,
    )


def _extract_exported_var(stdout: str, var: str) -> str:
    matches = [
        line for line in stdout.splitlines()
        if line.startswith(f"export {var}=")
    ]
    assert len(matches) == 1, f"expected one `export {var}=...` line, got {matches!r}\n{stdout}"
    # Decode bash %q / shlex-quoted export assignment safely via bash itself.
    res = subprocess.run(
        ["bash", "-euc", f"{matches[0]}; printf '%s' \"${{{var}}}\""],
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout


def test_v10_smoke_v41_fitq2_entries_are_target_only_and_preserve_official_dspark() -> None:
    """#1625 / #1563: V4.1 FITQ 2.0 cards set SPECULATOR=off in entry.set only."""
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
        assert entry["set"]["SPECULATOR"] == "off", name
        effective = {**_read_config(ROOT / entry["config"]), **matrix["defaults"]["set"], **entry["set"]}
        assert effective["SPECULATOR"] == "off", name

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
    for scope in (
        "nemochonk-flash-fitq2-3.4bpw-no-zeros-min",
        "nemochonk-flash-fitq2-3.4bpw-no-zeros-max",
        "all",
    ):
        res = _run_build_dry_run(
            tmp_path,
            matrix=V10_MATRIX,
            scope=scope,
            extra_env={
                "CUTEAFD_NAMESPACE_ROOT": "/mnt/sparknest",
                "HF_HOME": "/mnt/sparknest/hf-home",
                "HF_HUB_OFFLINE": "1",
            },
        )
        assert res.returncode == 0, f"{scope}: {res.stderr}"
        assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_NEMOCHONK_AOT") == "ON"
        assert _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == "nemochonk_flash"
        dense = _extract_exported_var(res.stdout, "CUTEAFD_RELEASE_FITQ_DENSE_CODES")
        assert {"fq4p5", "fq5", "fq5p5"} <= set(dense.split(";")), dense

    # Explicit empty override disables FITQ_RAGGED even on a NemoChonk 3.4bpw card scope.
    res_optout = _run_build_dry_run(
        tmp_path,
        matrix=V10_MATRIX,
        scope="nemochonk-flash-fitq2-3.4bpw-no-zeros-max",
        extra_env={
            "CUTEAFD_NAMESPACE_ROOT": "/mnt/sparknest",
            "HF_HOME": "/mnt/sparknest/hf-home",
            "HF_HUB_OFFLINE": "1",
            "CUTEAFD_RELEASE_FITQ_RAGGED": "",
        },
    )
    assert res_optout.returncode == 0, res_optout.stderr
    assert _extract_exported_var(res_optout.stdout, "CUTEAFD_RELEASE_FITQ_RAGGED") == ""

    # Historical v7 matrix (no NemoChonk FITQ experts) keeps FITQ_RAGGED empty.
    res_v7 = _run_build_dry_run(
        tmp_path,
        matrix=V7_MATRIX,
        scope="all",
        extra_env={
            "CUTEAFD_NAMESPACE_ROOT": "/mnt/sparknest",
            "HF_HOME": "/mnt/sparknest/hf-home",
            "HF_HUB_OFFLINE": "1",
        },
    )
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


def test_v10_release_fixes_have_zero_placement_sources_overlap() -> None:
    """Every file touched by #1625 release readiness fixes stays completely outside placement-sources.json."""
    placement = json.loads((ROOT / "scripts/build/placement-sources.json").read_text(encoding="utf-8"))
    tracked = (
        set(placement["compiled"]["all"])
        | set(placement["compiled"]["v4"])
        | set(placement["selection"]["all"]["files"])
        | set(placement["selection"]["v4"]["files"])
    )
    for rel in (
        "scripts/bench/release-smoke-v10.json",
        "build.sh",
        "scripts/build/build-release-artifacts.sh",
        "scripts/tests/test_example_configs.py",
        "scripts/tests/test_v10_release_build_defaults.py",
    ):
        assert rel not in tracked, f"{rel} unexpectedly overlaps placement-sources.json"
