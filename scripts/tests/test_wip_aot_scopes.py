"""CLI unit tests for scripts/lib/wip_aot_scopes.py."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/lib/wip_aot_scopes.py"


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_accepts_nemochonk_and_fails_closed_on_missing_manifest(tmp_path: Path) -> None:
    missing = tmp_path / "missing-PROGRAMS.json"
    result = _run_cli("--family", "nemochonk", "--check-programs", str(missing))
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal coordinator slot for nemochonk:" in result.stderr
    assert "CUTEAFD_WIP_NEMOCHONK_AOT=ON" in result.stderr


def test_cli_accepts_nemochonk_spark_role_and_fails_closed_on_empty_manifest(tmp_path: Path) -> None:
    empty_manifest = tmp_path / "PROGRAMS.json"
    empty_manifest.write_text(json.dumps({"programs": []}))
    result = _run_cli(
        "--family",
        "nemochonk",
        "--role",
        "spark",
        "--check-programs",
        str(empty_manifest),
    )
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal Spark expert slot for nemochonk:" in result.stderr


def test_cli_accepts_nemochonk_with_nonempty_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "PROGRAMS.json"
    manifest.write_text(json.dumps({"programs": [{"name": "nemochonk_stub"}]}))
    result = _run_cli("--family", "nemochonk", "--check-programs", str(manifest))
    assert result.returncode == 0, result.stderr


def test_nemochonk_flash_wip_requires_expert_package_in_both_roles():
    for role in ("coordinator", "expert"):
        result = subprocess.run([
            "bash", "-euc", """
            source scripts/build/wip-native-store.sh
            role=$1
            host_isas=(baseline)
            v41_coordinator_aot=OFF
            expert_families=nemochonk_flash:mxfp4
            wip_native_required_items
            """, "wip-required", role,
        ], cwd=ROOT, capture_output=True, text=True, check=True)
        assert "file fp8/fp8-nemochonk_flash/manifest.json" in result.stdout.splitlines()


def test_nemochonk_flash_wip_exports_both_coordinator_topologies(tmp_path: Path):
    shared = ROOT / "native/cmake/shared"
    (tmp_path / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(nemochonk_wip NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_ENABLE_NEMOCHONK_AOT ON)
set(CUTEAFD_EXPERT_FAMILIES nemochonk_flash:mxfp4)
set(CUTEAFD_LIVE_ROW_FAMILIES nemochonk)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{shared / 'expert_families.cmake'}")
include("{shared / 'dsv4_programs.cmake'}")
""")
    build = tmp_path / "build"
    subprocess.run(["cmake", "-S", str(tmp_path), "-B", str(build)], check=True, timeout=60)
    argv = (build / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
    assert argv[argv.index("--geometry") + 1].split(",") == [
        "nemochonk_flash", "nemochonk_flash2", "dense_trellis_k6", "expert_reply",
    ]
    assert argv[argv.index("--live-rows") + 1] == "nemochonk"


def test_nemochonk_flash_configs_resolve_without_local_checkpoint(tmp_path: Path, monkeypatch):
    # Placement export reads example configs directly, without the gate matrix's family tag.
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "namespace"))
    for size in ("min", "max"):
        config = ROOT / f"examples/configs/nemochonk-flash-mxfp4-{size}.config"
        result = _run_cli("--config", str(config))
        assert result.returncode == 0, result.stderr
        scopes = dict(line.split("=", 1) for line in result.stdout.splitlines())
        assert scopes["CUTEAFD_WIP_PROGRAM_FAMILY"] == "nemochonk"
        assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == "nemochonk_flash:mxfp4"
        assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == "nemochonk_flash:mxfp4"
        assert scopes["CUTEAFD_WIP_GENERIC_SPARK_COUNTS"] == "nemochonk_flash=2"


def test_cli_accepts_muse_glimmer_and_fails_closed_on_missing_manifest(tmp_path: Path) -> None:
    missing = tmp_path / "missing-PROGRAMS.json"
    result = _run_cli("--family", "muse_glimmer", "--check-programs", str(missing))
    assert result.returncode == 2
    assert "invalid choice" not in result.stderr
    assert "WIP AOT: cannot seal coordinator slot for muse_glimmer:" in result.stderr
    assert "CUTEAFD_WIP_MUSE_GLIMMER_AOT=ON" in result.stderr

    manifest = tmp_path / "PROGRAMS.json"
    manifest.write_text(json.dumps({"programs": [{"name": "dense_trellis_k6_trellis_glimmer_q_fitq_q4k6"}]}))
    ok = _run_cli("--family", "muse_glimmer", "--check-programs", str(manifest))
    assert ok.returncode == 0, ok.stderr


def test_muse_glimmer_wip_scopes_bf16_fitq2_vision_and_spark_refusal(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("CUTEAFD_NAMESPACE_ROOT", str(tmp_path / "namespace"))
    import importlib.util

    spec = importlib.util.spec_from_file_location("wip_aot_scopes_glimmer", SCRIPT)
    assert spec is not None and spec.loader is not None
    wip = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wip)

    # 1. Local BF16 snapshot: MUSE_GLIMMER_AOT=ON, VISION_ATTENTION_AOT=ON by default, no FITQ_SROW_BYTES.
    bf16_snap = tmp_path / "glimmer-bf16"
    bf16_snap.mkdir()
    (bf16_snap / "config.json").write_text(json.dumps({"model_type": "muse_glimmer", "text_config": {"hidden_size": 6656}}))
    fam, scopes = wip.config_scopes({"MODEL_ID": str(bf16_snap), "RTX_GPUS": "1"})
    assert fam == "muse_glimmer"
    assert scopes["CUTEAFD_WIP_MUSE_GLIMMER_AOT"] == "ON"
    assert scopes["CUTEAFD_WIP_VISION_ATTENTION_AOT"] == "ON"
    assert "CUTEAFD_WIP_FITQ_SROW_BYTES" not in scopes
    assert scopes["CUTEAFD_WIP_COORDINATOR_EXPERT_FAMILIES"] == ""
    assert scopes["CUTEAFD_WIP_EXPERT_FAMILIES"] == ""

    # VISION=off drops CUTEAFD_WIP_VISION_ATTENTION_AOT.
    _, scopes_novis = wip.config_scopes({"MODEL_ID": str(bf16_snap), "RTX_GPUS": "1", "VISION": "off"})
    assert "CUTEAFD_WIP_VISION_ATTENTION_AOT" not in scopes_novis

    # 2. Local FITQ 2.0 snapshot: readers key on container version==2 + s_row dtype (not pinning "2.0-dev").
    fitq_snap = tmp_path / "glimmer-fitq2"
    fitq_snap.mkdir()
    (fitq_snap / "config.json").write_text(json.dumps({
        "model_type": "muse_glimmer",
        "quantization_config": {
            "quant_method": "fitq",
            "version": "2.0",
            "tile_order": "input_major",
            "manifest": "fitq_manifest.json",
        },
    }))
    (fitq_snap / "fitq_manifest.json").write_text(json.dumps({
        "format": "FITQ",
        "version": 2,
        "tile_order": "input_major",
        "meta": {"required_features": []},
        "tensors": {
            "model.language_model.layers.0.self_attn.q_proj.weight": {
                "kind": "packed",
                "code": "fq6",
                "parts": {"streams": "a.streams", "s_row": "a.s_row", "out_signs": "a.out_signs"},
            }
        },
    }))
    fam_f, scopes_f = wip.config_scopes({"MODEL_ID": str(fitq_snap), "RTX_GPUS": "2"})
    assert fam_f == "muse_glimmer"
    assert scopes_f["CUTEAFD_WIP_MUSE_GLIMMER_AOT"] == "ON"
    assert scopes_f["CUTEAFD_WIP_FITQ_SROW_BYTES"] == "4"
    assert scopes_f["CUTEAFD_WIP_VISION_ATTENTION_AOT"] == "ON"
    assert wip.config_quant_format(json.loads((fitq_snap / "config.json").read_text())) == "fitq"

    # Bad container version or unknown required_features in fitq_manifest.json fails closed.
    bad_snap = tmp_path / "glimmer-fitq-bad"
    bad_snap.mkdir()
    (bad_snap / "config.json").write_text((fitq_snap / "config.json").read_text())
    (bad_snap / "fitq_manifest.json").write_text(json.dumps({"format": "FITQ", "version": 1, "meta": {}}))
    import pytest
    with pytest.raises(ValueError, match="unsupported FITQ manifest container"):
        wip.config_scopes({"MODEL_ID": str(bad_snap), "RTX_GPUS": "1"})
    (bad_snap / "fitq_manifest.json").write_text(
        json.dumps({"format": "FITQ", "version": 2, "meta": {"required_features": ["future-feat"]}})
    )
    with pytest.raises(ValueError, match="unsupported FITQ required_features"):
        wip.config_scopes({"MODEL_ID": str(bad_snap), "RTX_GPUS": "1"})

    # 3. Offline resolution for published/draft release IDs without local cache.
    fam_off_bf16, scopes_off_bf16 = wip.config_scopes({"MODEL_ID": "meta-models/Muse-Glimmer-1.5-30B", "RTX_GPUS": "1"})
    assert fam_off_bf16 == "muse_glimmer"
    assert scopes_off_bf16["CUTEAFD_WIP_MUSE_GLIMMER_AOT"] == "ON"
    assert "CUTEAFD_WIP_FITQ_SROW_BYTES" not in scopes_off_bf16

    fam_off_fitq, scopes_off_fitq = wip.config_scopes({"MODEL_ID": "wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6", "RTX_GPUS": "1"})
    assert fam_off_fitq == "muse_glimmer"
    assert scopes_off_fitq["CUTEAFD_WIP_MUSE_GLIMMER_AOT"] == "ON"
    assert scopes_off_fitq["CUTEAFD_WIP_FITQ_SROW_BYTES"] == "4"

    # 4. 0-Spark dense model refuses Spark expert layouts.
    for extra in ({"SPARK_COUNT": "1"}, {"SPARK_HOSTS": "moa"}, {"EXPERT_BACKEND": "spark"}):
        with pytest.raises(ValueError, match="0-Spark dense"):
            wip.config_scopes({"MODEL_ID": str(fitq_snap), "RTX_GPUS": "1", **extra})


def test_muse_glimmer_cmake_and_wip_store_contract(tmp_path: Path) -> None:
    shared = ROOT / "native/cmake/shared"
    src_sm120 = tmp_path / "sm120"
    src_sm120.mkdir()
    (src_sm120 / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(muse_glimmer_wip NONE)
set(CUTEAFD_CUDA_ARCHITECTURES 120)
set(CUTEAFD_CONTEXT_SPLIT_AOT OFF)
set(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT ON)
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{shared / 'dsv4_programs.cmake'}")
file(WRITE "${{CMAKE_BINARY_DIR}}/scope.txt" "${{CUTEAFD_PROGRAM_GEOMETRY}}|${{CUTEAFD_DENSE_TRELLIS_FAMILIES}}|${{CUTEAFD_FITQ_SROW_BYTES}}")
""")
    build = src_sm120 / "build"
    subprocess.run(["cmake", "-S", str(src_sm120), "-B", str(build)], check=True, timeout=60)
    assert (build / "scope.txt").read_text() == "dense_trellis_k6,expert_reply|glimmer|4"
    argv = (build / "dsv4_programs.stamp").read_text().strip().split("|", 1)[1].split(";")
    assert argv[argv.index("--dense-trellis-families") + 1] == "glimmer"
    assert argv[argv.index("--fitq-srow-bytes") + 1] == "4"

    # SM121, context-split ONLY, and CUTEAFD_FITQ_SROW_BYTES=2 fail closed when CUTEAFD_ENABLE_MUSE_GLIMMER_AOT=ON.
    for label, arch, split, extra_cmake, needle in (
        ("sm121", 121, "OFF", "", "coordinator programs require the SM120 build"),
        ("split_only", 120, "ONLY", "", "Muse-Glimmer dense core programs cannot be exported with context-split ONLY"),
        ("srow2", 120, "OFF", "set(CUTEAFD_FITQ_SROW_BYTES 2)",
         "CUTEAFD_ENABLE_MUSE_GLIMMER_AOT requires CUTEAFD_FITQ_SROW_BYTES=4"),
    ):
        src = tmp_path / label
        src.mkdir()
        (src / "CMakeLists.txt").write_text(f"""cmake_minimum_required(VERSION 3.24)
project(muse_glimmer_{label} NONE)
set(CUTEAFD_CUDA_ARCHITECTURES {arch})
set(CUTEAFD_CONTEXT_SPLIT_AOT {split})
set(CUTEAFD_ENABLE_MUSE_GLIMMER_AOT ON)
{extra_cmake}
add_custom_target(cuteafd_verify_sparkinfer_source)
include("{shared / 'dsv4_programs.cmake'}")
""")
        bad = subprocess.run(["cmake", "-S", str(src), "-B", str(src / "build")], capture_output=True, text=True, timeout=60)
        assert bad.returncode != 0 and needle in " ".join((bad.stdout + bad.stderr).split())

    # wip-native-store requires libcuteafd_kernels.so when CUTEAFD_WIP_MUSE_GLIMMER_AOT=ON on coordinator.
    res = subprocess.run([
        "bash", "-euc", """
        source scripts/build/wip-native-store.sh
        role=coordinator
        host_isas=(baseline)
        v41_coordinator_aot=OFF
        expert_families=""
        CUTEAFD_WIP_MUSE_GLIMMER_AOT=ON
        wip_native_required_items
        """,
    ], cwd=ROOT, capture_output=True, text=True, check=True)
    assert "file libcuteafd_kernels.so" in res.stdout.splitlines()
