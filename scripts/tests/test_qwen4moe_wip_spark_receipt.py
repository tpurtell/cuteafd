"""Qwen4 MoE WIP Spark role-receipt packaging, attachment, resealing, and fail-closed tests (CPU only)."""
from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD_WIP = ROOT / "scripts/build/build-wip-artifacts.sh"
FINALIZE_WIP = ROOT / "scripts/build/finalize-wip-slot.sh"
WIP_SH = ROOT / "wip.sh"
REUSE_PY = ROOT / "scripts/build/wip-slot-reuse.py"
KIT_PY = ROOT / "scripts/build/package-qwen4moe-program-kit.py"
LOCK_FILE = ROOT / "third_party/sparkinfer.lock.json"

sys.path.insert(0, str(ROOT / "scripts/lib"))
import wip_aot_scopes as aot  # noqa: E402


def _load_kit_mod():
    spec = importlib.util.spec_from_file_location("qwen4moe_wip_spark_kit", KIT_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_elf64(path: Path, e_type: int, e_machine: int, salt: bytes = b"") -> Path:
    buf = bytearray(64)
    buf[0:6] = b"\x7fELF\x02\x01"
    buf[16:18] = e_type.to_bytes(2, "little")
    buf[18:20] = e_machine.to_bytes(2, "little")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf) + salt)
    return path


def _build_union_programs_and_objects(
    sm: int,
    objects_dir: Path | None = None,
    *,
    tag: str = "v1",
) -> tuple[object, list[dict]]:
    kit_mod = _load_kit_mod()
    e_machine = 62 if sm == 120 else 183
    programs: list[dict] = []
    if sm == 120:
        core_fixture = json.loads(
            (ROOT / "rust/crates/cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json").read_text()
        )
        for row in core_fixture:
            name = row["name"]
            programs.append({
                "name": name,
                "family": "qwen4moe",
                "op": name.removeprefix("qwen4moe_"),
                "capacity_rows": row["capacity_rows"],
                "scratch_bytes_at_capacity": row["scratch"],
                "pointers": [{"name": p, "dtype": "bfloat16", "shape": "[rows]", "role": "in"} for p in row["pointers"]],
                "scalars": [{"name": f"s{i}", "type": "int32"} for i in range(len(row["scalar_kinds"]))],
                "geometry": row["geometry"],
            })

    scratch_by_rows = {
        1: 49_408,
        64: 2_572_880,
        128: 5_141_712,
        2048: 82_206_672,
        2752: 110_463_824,
        4096: 164_409_296,
        8192: 328_818_592,
    }
    if objects_dir is not None:
        objects_dir.mkdir(parents=True, exist_ok=True)

    for rows, units, owned in kit_mod.WIDENED_GEOMETRIES:
        scratch = scratch_by_rows[rows]
        label = f"qwen4moe_fp8_r{rows}_u{units}_n{owned}"
        rank_geom = {
            "recipe": "qwen4moe:fp8",
            "hidden": 2048,
            "intermediate": 512,
            "experts": 256,
            "top_k": 8,
            "tile_m": 16,
            "unit_order": "ascending_expert_then_logical_unit",
            "activation": "dynamic_e4m3_f32_k128",
            "weight_scale": "f32_128x128",
            "wire": "bf16",
            "max_rows": rows,
            "units_per_expert": units,
            "owned_units": owned,
            "scratch_regions": {"main": [0, scratch]},
        }
        pointers = kit_mod.expected_routed_pointers(owned)
        if objects_dir is not None:
            obj_path = _make_elf64(objects_dir / f"{label}.o", 1, e_machine, f"{tag}:{sm}:{label}".encode())
            object_sha = _sha256_bytes(obj_path.read_bytes())
            header_bytes = f"/* {tag} {label} */\n".encode()
            (objects_dir / f"{label}.h").write_bytes(header_bytes)
            rank_receipt = {
                "schema": "qwen4moe.union-rank-program.v1",
                "label": label,
                "arch": sm,
                "geometry": rank_geom,
                "scratch_bytes": {"scratch": scratch},
                "object_sha256": object_sha,
                "header_sha256": _sha256_bytes(header_bytes),
                "abi": {
                    "pointers": [[p[k] for k in ("name", "dtype", "shape", "role")] for p in pointers],
                    "scalars": [["rows", "int32"]],
                    "stream": "stream",
                },
                "rank_bindings": [{"world": 1, "rank": 0}],
            }
            receipt_bytes = (json.dumps(rank_receipt, indent=2, sort_keys=True) + "\n").encode()
            (objects_dir / f"{label}.rank-receipt.json").write_bytes(receipt_bytes)
            receipt_sha = _sha256_bytes(receipt_bytes)
        else:
            receipt_sha = _sha256_bytes(f"receipt:{tag}:sm{sm}:{label}".encode())
            object_sha = _sha256_bytes(f"object:{tag}:sm{sm}:{label}".encode())

        table_name = "qwen4moe_fp8_" + base64.urlsafe_b64encode(bytes.fromhex(receipt_sha)).decode("ascii").rstrip("=")
        programs.append({
            "name": table_name,
            "family": "qwen4moe",
            "op": "routed_w8a8",
            "object_file": label + ".o",
            "rank_receipt_file": label + ".rank-receipt.json",
            "object_sha256": object_sha,
            "capacity_rows": rows,
            "scratch_bytes_at_capacity": {"scratch": scratch},
            "pointers": pointers,
            "scalars": [{"name": "rows", "type": "int32"}],
            "geometry": {
                "arch": sm,
                "receipt_sha256": receipt_sha,
                "object_sha256": object_sha,
                "rank_geometry": rank_geom,
            },
        })
    return kit_mod, programs


def _make_spark_receipt(
    base_dir: Path,
    *,
    tag: str = "spark-v1",
    lock_file: Path = LOCK_FILE,
) -> Path:
    kit_mod, spark_programs = _build_union_programs_and_objects(121, tag=tag)
    base_dir.mkdir(parents=True, exist_ok=True)
    manifest = base_dir / "PROGRAMS.json"
    manifest.write_text(json.dumps({"schema": 1, "programs": spark_programs}), encoding="utf-8")
    spark_lib = _make_elf64(base_dir / "libcuteafd_native.so", 3, 183, tag.encode())
    kit_mod.package_kit(
        role="spark",
        manifest_path=manifest,
        native_lib_path=spark_lib,
        output_dir=base_dir / "qwen4moe",
        sparkinfer_lock_path=lock_file,
    )
    return base_dir / "qwen4moe/roles/spark/role-receipt.json"


def _seed_coordinator_build_and_output(tmp_path: Path, *, tag: str = "coord-v1") -> tuple[Path, Path]:
    build = tmp_path / f"build-{tag}"
    output = tmp_path / f"output-{tag}"
    objects_dir = build / "native/dsv4_programs"
    _, coord_programs = _build_union_programs_and_objects(120, objects_dir=objects_dir, tag=tag)
    (objects_dir / "dsv4_programs.json").write_text(
        json.dumps({"schema": 1, "programs": coord_programs}), encoding="utf-8"
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "cuteafd").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (output / "cuteafd").chmod(0o755)
    _make_elf64(output / "libcuteafd_native.so", 3, 62, tag.encode())
    (output / "V41_EXPERT_AOT.json").write_text('{"schema":1,"role":"coordinator","enabled":false,"variants":[]}\n')
    (output / "V41_EXPERT_TP_AOT.json").write_text('{"schema":1,"spark_tp_roles":[]}\n')
    (output / "V41_FP8_AOT.json").write_text('{"schema":1,"role":"coordinator","enabled":false}\n')
    (output / "V41_EXPERT_WORKSPACES").mkdir(exist_ok=True)
    (output / "bin-variants").mkdir(exist_ok=True)
    (output / "lib-variants").mkdir(exist_ok=True)
    return build, output


def _run_build_wip_packaging_tail(
    *,
    build_dir: Path,
    output_dir: Path,
    native_store: Path,
    native_key: str,
    native_hit: int,
    spark_receipt: Path | None = None,
    phase: str = "native",
) -> subprocess.CompletedProcess:
    script = BUILD_WIP.read_text(encoding="utf-8")
    tail = "# Generic-family tables" + script.split("# Generic-family tables", 1)[1]
    native_entry = native_store / f"coordinator-120/{native_key}"
    preamble = (
        "set -euo pipefail\n"
        'source_dir="$TEST_SOURCE_DIR"\n'
        'build_dir="$TEST_BUILD_DIR"\n'
        'output_dir="$TEST_OUTPUT_DIR"\n'
        'native_store_root="$TEST_NATIVE_STORE"\n'
        'native_key="$TEST_NATIVE_KEY"\n'
        'native_entry="$TEST_NATIVE_ENTRY"\n'
        'native_hit="$TEST_NATIVE_HIT"\n'
        'role=coordinator; cuda_arch=120; phase="$TEST_PHASE"\n'
        'qwen4_moe_aot=ON; v41_expert_aot=OFF; ergo_aot=OFF\n'
        'native_items=(libcuteafd_native.so lib-variants PROGRAMS.json V41_EXPERT_AOT.json '
        'V41_EXPERT_TP_AOT.json V41_FP8_AOT.json V41_EXPERT_WORKSPACES exl3 fp8 qwen4moe)\n'
        'if ((native_hit)); then rm -rf "${output_dir:?}/qwen4moe"; cp -a "$native_entry/output/." "$output_dir/"; fi\n'
    )
    env = {k: v for k, v in os.environ.items() if not k.startswith("CUTEAFD_WIP_")}
    env.update({
        "TEST_SOURCE_DIR": str(ROOT),
        "TEST_BUILD_DIR": str(build_dir),
        "TEST_OUTPUT_DIR": str(output_dir),
        "TEST_NATIVE_STORE": str(native_store),
        "TEST_NATIVE_KEY": native_key,
        "TEST_NATIVE_ENTRY": str(native_entry),
        "TEST_NATIVE_HIT": str(native_hit),
        "TEST_PHASE": phase,
    })
    if spark_receipt is not None:
        env["CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT"] = str(spark_receipt)
    return subprocess.run(["bash", "-c", preamble + tail], env=env, capture_output=True, text=True, timeout=60)


def test_build_wip_coordinator_only_packaging_without_spark_receipt(tmp_path):
    """0-Spark / coordinator-only builds package pure SM120 ProgramKit without requiring a Spark receipt."""
    kit_mod = _load_kit_mod()
    build_dir, output_dir = _seed_coordinator_build_and_output(tmp_path)
    native_store = tmp_path / "native-store"
    key = "1" * 64

    res = _run_build_wip_packaging_tail(
        build_dir=build_dir,
        output_dir=output_dir,
        native_store=native_store,
        native_key=key,
        native_hit=0,
        spark_receipt=None,
    )
    assert res.returncode == 0, res.stderr

    kit = json.loads((output_dir / "qwen4moe/kit.json").read_text(encoding="utf-8"))
    assert set(kit["roles"].keys()) == {"coordinator"}
    assert not (output_dir / "qwen4moe/roles/spark/role-receipt.json").exists()

    # Passes coordinator-only verification, and still fails closed when Spark is required.
    kit_mod.verify_kit(
        role="coordinator",
        manifest_path=output_dir / "PROGRAMS.json",
        kit_dir=output_dir / "qwen4moe",
        native_lib_path=output_dir / "libcuteafd_native.so",
        sparkinfer_lock_path=LOCK_FILE,
        require_spark=False,
    )
    with pytest.raises(ValueError, match="missing attached Spark role receipt"):
        kit_mod.verify_kit(
            role="coordinator",
            manifest_path=output_dir / "PROGRAMS.json",
            kit_dir=output_dir / "qwen4moe",
            native_lib_path=output_dir / "libcuteafd_native.so",
            sparkinfer_lock_path=LOCK_FILE,
            require_spark=True,
        )

    sums = (output_dir / "ARTIFACT_SHA256SUMS").read_text(encoding="utf-8")
    assert "qwen4moe/kit.json" in sums
    assert "qwen4moe/roles/coordinator/role-receipt.json" in sums
    assert "qwen4moe/core/core-receipt.json" in sums
    assert "qwen4moe/roles/spark/role-receipt.json" not in sums


def test_build_wip_spark_receipt_attached_on_native_miss_and_native_hit(tmp_path):
    """Combined Spark builds attach roles/spark/role-receipt.json on both native miss and native cache hit."""
    kit_mod = _load_kit_mod()
    build_dir, output_miss = _seed_coordinator_build_and_output(tmp_path, tag="coord-miss")
    native_store = tmp_path / "native-store"
    key = "2" * 64
    spark_receipt_v1 = _make_spark_receipt(tmp_path / "spark-v1", tag="spark-v1")

    # 1. Native cache MISS: packages pure SM120 to native store, then attaches Spark v1 receipt before ARTIFACT_SHA256SUMS.
    res_miss = _run_build_wip_packaging_tail(
        build_dir=build_dir,
        output_dir=output_miss,
        native_store=native_store,
        native_key=key,
        native_hit=0,
        spark_receipt=spark_receipt_v1,
    )
    assert res_miss.returncode == 0, res_miss.stderr

    attached_v1 = output_miss / "qwen4moe/roles/spark/role-receipt.json"
    assert attached_v1.is_file()
    assert attached_v1.read_bytes() == spark_receipt_v1.read_bytes()
    verified_v1 = kit_mod.verify_kit(
        role="coordinator",
        manifest_path=output_miss / "PROGRAMS.json",
        kit_dir=output_miss / "qwen4moe",
        native_lib_path=output_miss / "libcuteafd_native.so",
        sparkinfer_lock_path=LOCK_FILE,
        require_spark=True,
    )
    assert set(verified_v1["roles"].keys()) == {"coordinator", "spark"}
    aot.check_programs(
        "qwen4_moe",
        output_miss / "PROGRAMS.json",
        role="coordinator",
        require_kit=True,
        require_spark=True,
        native_lib=output_miss / "libcuteafd_native.so",
        sparkinfer_lock=LOCK_FILE,
    )
    sums_v1 = (output_miss / "ARTIFACT_SHA256SUMS").read_text(encoding="utf-8")
    assert "qwen4moe/roles/spark/role-receipt.json" in sums_v1

    # Native-store entry stays pure SM120 so 0-Spark and rebuilt-Spark slots share it cleanly.
    cached_kit = json.loads((native_store / f"coordinator-120/{key}/output/qwen4moe/kit.json").read_text())
    assert set(cached_kit["roles"].keys()) == {"coordinator"}
    assert not (native_store / f"coordinator-120/{key}/output/qwen4moe/roles/spark/role-receipt.json").exists()

    # 2. Native cache HIT (as in #6858): restores pure SM120 from store and attaches fresh Spark v2 receipt.
    _, output_hit = _seed_coordinator_build_and_output(tmp_path, tag="coord-hit")
    spark_receipt_v2 = _make_spark_receipt(tmp_path / "spark-v2", tag="spark-v2")
    assert spark_receipt_v2.read_bytes() != spark_receipt_v1.read_bytes()

    res_hit = _run_build_wip_packaging_tail(
        build_dir=tmp_path / "unused-build",
        output_dir=output_hit,
        native_store=native_store,
        native_key=key,
        native_hit=1,
        spark_receipt=spark_receipt_v2,
    )
    assert res_hit.returncode == 0, res_hit.stderr
    assert (output_hit / "qwen4moe/roles/spark/role-receipt.json").read_bytes() == spark_receipt_v2.read_bytes()
    verified_v2 = kit_mod.verify_kit(
        role="coordinator",
        manifest_path=output_hit / "PROGRAMS.json",
        kit_dir=output_hit / "qwen4moe",
        native_lib_path=output_hit / "libcuteafd_native.so",
        sparkinfer_lock_path=LOCK_FILE,
        require_spark=True,
    )
    assert verified_v2["roles"]["spark"]["receipt_sha256"] == _sha256_bytes(spark_receipt_v2.read_bytes())
    assert verified_v2["roles"]["spark"]["library_sha256"] != verified_v1["roles"]["spark"]["library_sha256"]
    assert "qwen4moe/roles/spark/role-receipt.json" in (output_hit / "ARTIFACT_SHA256SUMS").read_text()


def test_build_wip_native_key_ignores_spark_role_receipt_env(tmp_path):
    """rust and native phases compute the exact same native cache key even when Spark receipt is set only in native."""
    script = BUILD_WIP.read_text(encoding="utf-8")
    start = script.index("wip_native_key() {")
    fn = script[start:script.index("\n}\n", start) + 3]

    source = tmp_path / "source"
    for rel in (
        "scripts/build/kernel-input-rules.json",
        "scripts/build/native-key-files.py",
        "scripts/build/wip-native-store.sh",
        "scripts/build/build-wip-artifacts.sh",
        "python/tools/lib/spark_packages.py",
        "native/CMakeLists.txt",
        "third_party/sparkinfer.lock.json",
        "rust/crates/cuteafd-core/src/concurrency.rs",
        "rust/crates/cuteafd-core/src/dspark_verify.rs",
        "rust/crates/cuteafd-core/src/serving_capacity.rs",
    ):
        (source / rel).parent.mkdir(parents=True, exist_ok=True)
        (source / rel).write_bytes((ROOT / rel).read_bytes())

    base_env = {
        k: v for k, v in os.environ.items() if not k.startswith(("CUTEAFD_WIP_", "CUTEAFD_CUTE"))
    }
    base_env.update({
        "CUTEAFD_WIP_DEV_IMAGE_ID": "sha256:fixture",
        "CUTEAFD_WIP_HOST_ISA": "x86-64-v4",
        "CUTEAFD_WIP_QWEN4_MOE_AOT": "ON",
        "role": "coordinator",
        "cuda_arch": "120",
        "source_dir": str(source),
        "audio_aot": "OFF",
        "exl3_aot": "OFF",
        "nvfp4_aot": "OFF",
        "expert_families": "",
        "bf16_families": "",
        "spark_tp_roles": "",
        "coordinator_aot": "ON",
        "xgrammar": "ON",
        "v41_expert_aot": "OFF",
        "v41_coordinator_aot": "OFF",
        "v41_nvfp4_aot": "OFF",
        "vision_attention_aot": "OFF",
    })
    cmd = 'set -euo pipefail\nsource "$source_dir/scripts/build/wip-native-store.sh"\nhost_isas=(x86-64-v4)\n' + fn + "wip_native_key\n"

    key_without = subprocess.run(["bash", "-c", cmd], env=base_env, capture_output=True, text=True, check=True).stdout.strip()
    key_with = subprocess.run(
        ["bash", "-c", cmd],
        env={**base_env, "CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT": "/wip/incoming/receipt.json"},
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert key_with == key_without


@pytest.mark.parametrize("case", ["missing", "corrupt_json", "invalid_utf8", "coordinator_as_spark", "wrong_lock"])
def test_build_wip_missing_or_corrupt_spark_receipt_fails_closed(tmp_path, case):
    """Missing, corrupt, wrong-role, or mismatched-lock Spark receipts fail closed before sealing."""
    build_dir, output_dir = _seed_coordinator_build_and_output(tmp_path, tag=case)
    native_store = tmp_path / "native-store"
    key = "3" * 64

    if case == "missing":
        bad_receipt = tmp_path / "does-not-exist.json"
    elif case == "corrupt_json":
        bad_receipt = tmp_path / "corrupt.json"
        bad_receipt.write_text("{not valid json", encoding="utf-8")
    elif case == "invalid_utf8":
        bad_receipt = tmp_path / "binary.json"
        bad_receipt.write_bytes(b"\xff\xfe\x00\x80")
    elif case == "coordinator_as_spark":
        kit_mod = _load_kit_mod()
        _, coord_progs = _build_union_programs_and_objects(120, tag="wrong-role")
        coord_tmp = tmp_path / "coord-as-spark"
        coord_tmp.mkdir()
        (coord_tmp / "PROGRAMS.json").write_text(json.dumps({"schema": 1, "programs": coord_progs}))
        lib = _make_elf64(coord_tmp / "libcuteafd_native.so", 3, 62, b"wrong-role")
        kit_mod.package_kit(
            role="coordinator",
            manifest_path=coord_tmp / "PROGRAMS.json",
            native_lib_path=lib,
            output_dir=coord_tmp / "qwen4moe",
            sparkinfer_lock_path=LOCK_FILE,
        )
        bad_receipt = coord_tmp / "qwen4moe/roles/coordinator/role-receipt.json"
    else:
        bad_lock = tmp_path / "other.lock.json"
        bad_lock.write_text(json.dumps({"revision": "f" * 40, "source_tree_sha256": "e" * 64}))
        bad_receipt = _make_spark_receipt(tmp_path / "spark-bad-lock", tag="bad-lock", lock_file=bad_lock)

    res = _run_build_wip_packaging_tail(
        build_dir=build_dir,
        output_dir=output_dir,
        native_store=native_store,
        native_key=key,
        native_hit=0,
        spark_receipt=bad_receipt,
    )
    assert res.returncode == 2
    assert "qwen4moe ProgramKit error:" in res.stderr
    assert not (output_dir / "ARTIFACT_SHA256SUMS").exists()


@pytest.mark.parametrize("role,aot_flag,receipt_exists,expected_msg", [
    ("expert", "ON", True, "only valid for the coordinator role"),
    ("coordinator", "OFF", True, "requires CUTEAFD_WIP_QWEN4_MOE_AOT=ON"),
    ("coordinator", "ON", False, "does not exist"),
])
def test_build_wip_startup_validation_rejects_invalid_spark_receipt_env(
    tmp_path, role, aot_flag, receipt_exists, expected_msg
):
    receipt = tmp_path / "spark-receipt.json"
    if receipt_exists:
        receipt.write_text("{}", encoding="utf-8")
    env = {
        "PATH": "/usr/bin:/bin",
        "TMPDIR": str(tmp_path),
        "CARGO_HOME": str(tmp_path / "cargo"),
        "CUTEAFD_WIP_QWEN4_MOE_AOT": aot_flag,
        "CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT": str(receipt),
    }
    res = subprocess.run(
        ["bash", str(BUILD_WIP), str(ROOT), role, "120" if role == "coordinator" else "121",
         str(tmp_path / "b"), str(tmp_path / "o"), "native"],
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 2
    assert expected_msg in res.stderr


def test_finalize_wip_slot_enforces_require_spark_fail_closed(tmp_path):
    """finalize-wip-slot.sh refuses to seal a Spark-required qwen4_moe coordinator slot lacking roles/spark."""
    build_dir, output_dir = _seed_coordinator_build_and_output(tmp_path, tag="finalize")
    res = _run_build_wip_packaging_tail(
        build_dir=build_dir,
        output_dir=output_dir,
        native_store=tmp_path / "ns",
        native_key="4" * 64,
        native_hit=0,
        spark_receipt=None,
    )
    assert res.returncode == 0, res.stderr

    # With CUTEAFD_WIP_QWEN4_MOE_REQUIRE_SPARK=ON, finalize-wip-slot.sh refuses the coordinator-only kit.
    rejected = subprocess.run(
        ["bash", str(FINALIZE_WIP), str(ROOT), "coordinator", "test-slot", str(output_dir), "img", "sha256:img"],
        env={
            **os.environ,
            "CUTEAFD_WIP_PROGRAM_FAMILY": "qwen4_moe",
            "CUTEAFD_WIP_QWEN4_MOE_AOT": "ON",
            "CUTEAFD_WIP_QWEN4_MOE_REQUIRE_SPARK": "ON",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert rejected.returncode == 2
    assert "missing attached Spark role receipt" in rejected.stderr

    # Invalid value is also refused cleanly.
    bad_val = subprocess.run(
        ["bash", str(FINALIZE_WIP), str(ROOT), "coordinator", "test-slot", str(output_dir), "img", "sha256:img"],
        env={**os.environ, "CUTEAFD_WIP_QWEN4_MOE_REQUIRE_SPARK": "yes"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert bad_val.returncode == 2
    assert "CUTEAFD_WIP_QWEN4_MOE_REQUIRE_SPARK must be ON or OFF" in bad_val.stderr

    # With a verified Spark receipt attached, finalize-wip-slot.sh seals cleanly under REQUIRE_SPARK=ON.
    source = tmp_path / "finalize-src"
    (source / "third_party").mkdir(parents=True)
    shutil.copy2(LOCK_FILE, source / "third_party/sparkinfer.lock.json")
    (source / "third_party/transformers.lock.json").write_text(
        json.dumps({"schema": 1, "repository": "https://example.invalid/t.git", "revision": "a" * 40, "source_tree_sha256": "b" * 64})
    )
    for rel in (
        "scripts/build/package-qwen4moe-program-kit.py",
        "scripts/build/verify-release-source-manifest.py",
        "scripts/build/wip-slot-reuse.py",
        "scripts/lib/wip_aot_scopes.py",
        "scripts/lib/checkpoint-family.py",
        "scripts/lib/cuteafd_paths.py",
    ):
        dest = source / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dest)
    (source / "scripts/build/verify-sparkinfer-source.py").write_text('print("fixture-sparkinfer")\n')
    (source / "scripts/build/verify-transformers-source.py").write_text('print("' + "a" * 40 + '")\n')

    wip_dir = tmp_path / "fake-wip"
    finalize_script = FINALIZE_WIP.read_text(encoding="utf-8").replace("/wip/", str(wip_dir) + "/")

    # 1. Coordinator-only (0-Spark) seals cleanly with REQUIRE_SPARK=OFF.
    subprocess.run([sys.executable, str(REUSE_PY), "claim", "--root", str(wip_dir), "--slot", "solo", "--generation", "g1"], check=True)
    ok_solo = subprocess.run(
        ["bash", "-c", finalize_script, "finalize", str(source), "coordinator", "solo", str(output_dir), "img", "sha256:img"],
        env={
            **os.environ,
            "CUTEAFD_WIP_SLOT_GENERATION": "g1",
            "CUTEAFD_WIP_PROGRAM_FAMILY": "qwen4_moe",
            "CUTEAFD_WIP_QWEN4_MOE_AOT": "ON",
            "CUTEAFD_WIP_QWEN4_MOE_REQUIRE_SPARK": "OFF",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ok_solo.returncode == 0, ok_solo.stderr
    assert (wip_dir / "slots/solo/coordinator/FINGERPRINT").is_file()
    assert not (wip_dir / "slots/solo/coordinator/workspace/.cuteafd-wip/qwen4moe/roles/spark/role-receipt.json").exists()

    # 2. Spark-attached coordinator seals cleanly with REQUIRE_SPARK=ON and preserves 0644 permissions.
    spark_receipt = _make_spark_receipt(tmp_path / "spark-finalize", tag="finalize-spark")
    build_dir2, output_dir2 = _seed_coordinator_build_and_output(tmp_path, tag="finalize-spark")
    res2 = _run_build_wip_packaging_tail(
        build_dir=build_dir2,
        output_dir=output_dir2,
        native_store=tmp_path / "ns2",
        native_key="6" * 64,
        native_hit=0,
        spark_receipt=spark_receipt,
    )
    assert res2.returncode == 0, res2.stderr
    assert (output_dir2 / "qwen4moe/roles/spark/role-receipt.json").stat().st_mode & 0o777 == 0o644
    assert (output_dir2 / "qwen4moe/kit.json").stat().st_mode & 0o777 == 0o644

    subprocess.run([sys.executable, str(REUSE_PY), "claim", "--root", str(wip_dir), "--slot", "sparks", "--generation", "g2"], check=True)
    ok_sparks = subprocess.run(
        ["bash", "-c", finalize_script, "finalize", str(source), "coordinator", "sparks", str(output_dir2), "img", "sha256:img"],
        env={
            **os.environ,
            "CUTEAFD_WIP_SLOT_GENERATION": "g2",
            "CUTEAFD_WIP_PROGRAM_FAMILY": "qwen4_moe",
            "CUTEAFD_WIP_QWEN4_MOE_AOT": "ON",
            "CUTEAFD_WIP_QWEN4_MOE_REQUIRE_SPARK": "ON",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert ok_sparks.returncode == 0, ok_sparks.stderr
    sealed_receipt = wip_dir / "slots/sparks/coordinator/workspace/.cuteafd-wip/qwen4moe/roles/spark/role-receipt.json"
    assert sealed_receipt.is_file()
    assert sealed_receipt.read_bytes() == spark_receipt.read_bytes()


def _sealed_qwen4moe_coordinator_slot(
    root: Path,
    slot: str,
    tmp_path: Path,
    *,
    build_key: str = "a" * 64,
    spark_receipt: Path | None = None,
    tag: str = "slot",
) -> Path:
    build_dir, output_dir = _seed_coordinator_build_and_output(tmp_path / f"seed-{tag}", tag=tag)
    res = _run_build_wip_packaging_tail(
        build_dir=build_dir,
        output_dir=output_dir,
        native_store=tmp_path / f"ns-{tag}",
        native_key="5" * 64,
        native_hit=0,
        spark_receipt=spark_receipt,
    )
    assert res.returncode == 0, res.stderr

    slot_dir = root / "slots" / slot / "coordinator"
    artifacts = slot_dir / "workspace/.cuteafd-wip"
    shutil.copytree(output_dir, artifacts)
    lock_dest = slot_dir / "workspace/third_party/sparkinfer.lock.json"
    lock_dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(LOCK_FILE, lock_dest)
    src_sums = f"{_sha256_bytes(lock_dest.read_bytes())}  ./third_party/sparkinfer.lock.json\n"
    (slot_dir / "SOURCE_SHA256SUMS").write_text(src_sums, encoding="utf-8")
    meta = {
        "schema": 1,
        "wip_instance": "test",
        "wip_root": str(root),
        "slot": slot,
        "role": "coordinator",
        "build_key": build_key,
        "source_manifest_sha256": _sha256_bytes((slot_dir / "SOURCE_SHA256SUMS").read_bytes()),
        "artifact_manifest_sha256": _sha256_bytes((artifacts / "ARTIFACT_SHA256SUMS").read_bytes()),
    }
    meta_bytes = (json.dumps(meta, indent=2, sort_keys=True) + "\n").encode("utf-8")
    (slot_dir / "META.json").write_bytes(meta_bytes)
    (slot_dir / "FINGERPRINT").write_text(_sha256_bytes(meta_bytes) + "\n", encoding="utf-8")
    return slot_dir


def test_wip_slot_reuse_attach_qwen4moe_spark_reseals_atomically_and_preserves_hardlink_ancestors(tmp_path):
    """attach-qwen4moe-spark reseals hardlink-safe, is idempotent, updates on new Spark receipt, and fails closed."""
    kit_mod = _load_kit_mod()
    root = tmp_path / "wip-root"
    build_key = "a" * 64
    base_slot = _sealed_qwen4moe_coordinator_slot(root, "base", tmp_path, build_key=build_key, tag="base")
    base_fp_before = (base_slot / "FINGERPRINT").read_text()
    base_kit_before = (base_slot / "workspace/.cuteafd-wip/qwen4moe/kit.json").read_bytes()

    # Clone base -> child using cp -al (hardlinks) just like wip.sh --from-slot --role expert.
    subprocess.run([sys.executable, str(REUSE_PY), "claim", "--root", str(root), "--slot", "child", "--generation", "gen-1"], check=True)
    subprocess.run(
        [sys.executable, str(REUSE_PY), "clone", "--root", str(root), "--slot", "child", "--role", "coordinator",
         "--generation", "gen-1", "--source", str(base_slot)],
        check=True,
    )
    child_slot = root / "slots/child/coordinator"
    assert os.stat(child_slot / "workspace/.cuteafd-wip/qwen4moe/kit.json").st_ino == os.stat(
        base_slot / "workspace/.cuteafd-wip/qwen4moe/kit.json"
    ).st_ino

    spark_v1 = _make_spark_receipt(tmp_path / "spark-v1", tag="slot-spark-v1")
    res = subprocess.run(
        [sys.executable, str(REUSE_PY), "attach-qwen4moe-spark", "--root", str(root), "--slot", "child",
         "--generation", "gen-1", "--spark-receipt", str(spark_v1), "--sparkinfer-lock", str(LOCK_FILE),
         "--kit-helper", str(KIT_PY), "--expected-build-key", build_key],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Qwen4 MoE Spark receipt attached" in res.stdout

    # Child slot passes full verification including --require-spark and wip-slot-reuse verify.
    child_art = child_slot / "workspace/.cuteafd-wip"
    assert (child_art / "qwen4moe/roles/spark/role-receipt.json").read_bytes() == spark_v1.read_bytes()
    kit_mod.verify_kit(
        role="coordinator",
        manifest_path=child_art / "PROGRAMS.json",
        kit_dir=child_art / "qwen4moe",
        native_lib_path=child_art / "libcuteafd_native.so",
        sparkinfer_lock_path=LOCK_FILE,
        require_spark=True,
    )
    sha_check = subprocess.run(["sha256sum", "-c", "ARTIFACT_SHA256SUMS"], cwd=child_art, capture_output=True, text=True)
    assert sha_check.returncode == 0, sha_check.stderr
    assert json.loads((child_slot / "META.json").read_text())["build_key"] == build_key

    # Base slot (hardlinked clone source) was NEVER mutated!
    assert (base_slot / "FINGERPRINT").read_text() == base_fp_before
    assert (base_slot / "workspace/.cuteafd-wip/qwen4moe/kit.json").read_bytes() == base_kit_before
    assert not (base_slot / "workspace/.cuteafd-wip/qwen4moe/roles/spark/role-receipt.json").exists()

    # Re-attaching the exact same Spark receipt is an idempotent no-op (FINGERPRINT unchanged).
    child_fp_v1 = (child_slot / "FINGERPRINT").read_text()
    noop = subprocess.run(
        [sys.executable, str(REUSE_PY), "attach-qwen4moe-spark", "--root", str(root), "--slot", "child",
         "--generation", "gen-1", "--spark-receipt", str(spark_v1), "--sparkinfer-lock", str(LOCK_FILE)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "already has verified Qwen4 MoE Spark receipt" in noop.stdout
    assert (child_slot / "FINGERPRINT").read_text() == child_fp_v1

    # Attaching a rebuilt Spark v2 receipt with empty expected-build-key (dirty expert build) updates slot and clears build_key.
    spark_v2 = _make_spark_receipt(tmp_path / "spark-v2", tag="slot-spark-v2")
    res2 = subprocess.run(
        [sys.executable, str(REUSE_PY), "attach-qwen4moe-spark", "--root", str(root), "--slot", "child",
         "--generation", "gen-1", "--spark-receipt", str(spark_v2), "--sparkinfer-lock", str(LOCK_FILE),
         "--expected-build-key", ""],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Qwen4 MoE Spark receipt attached" in res2.stdout
    assert (child_art / "qwen4moe/roles/spark/role-receipt.json").read_bytes() == spark_v2.read_bytes()
    assert (child_slot / "FINGERPRINT").read_text() != child_fp_v1
    assert "build_key" not in json.loads((child_slot / "META.json").read_text())

    # Corrupt receipt fails closed and leaves child slot untouched at v2.
    child_fp_v2 = (child_slot / "FINGERPRINT").read_text()
    corrupt = tmp_path / "corrupt-spark.json"
    corrupt.write_text('{"schema": "bad"}\n', encoding="utf-8")
    bad = subprocess.run(
        [sys.executable, str(REUSE_PY), "attach-qwen4moe-spark", "--root", str(root), "--slot", "child",
         "--generation", "gen-1", "--spark-receipt", str(corrupt), "--sparkinfer-lock", str(LOCK_FILE)],
        capture_output=True,
        text=True,
    )
    assert bad.returncode != 0
    assert (child_slot / "FINGERPRINT").read_text() == child_fp_v2
    assert (child_art / "qwen4moe/roles/spark/role-receipt.json").read_bytes() == spark_v2.read_bytes()


@pytest.mark.parametrize("spark_leg,expect_receipt", [(0, False), (1, True)])
@pytest.mark.parametrize("native_hit", [False, True])
def test_wip_sh_build_coordinator_wires_spark_receipt_only_when_spark_leg_active(
    tmp_path, spark_leg, expect_receipt, native_hit
):
    """wip.sh build_coordinator fetches and forwards Spark receipt for Spark-connected qwen4_moe, never for 0-Spark."""
    text = WIP_SH.read_text(encoding="utf-8")
    helpers = text[text.index("# Native/AOT outputs are cached by input key"):text.index("build_expert() (")]
    state = tmp_path / "state"
    (state / "incoming").mkdir(parents=True)
    seed_root = tmp_path / "seed-wip"
    remote_receipt = seed_root / "slots/q4/spark-expert/workspace/.cuteafd-wip/qwen4moe/roles/spark/role-receipt.json"
    remote_receipt.parent.mkdir(parents=True)
    remote_receipt.write_text('{"fixture":"spark-receipt"}\n', encoding="utf-8")

    trace = tmp_path / "trace"
    setup = f"""set -euo pipefail
repo_root={str(ROOT)!r}
state_dir={str(state)!r}
slot=q4
wip_generation=gen-test
wip_spark_leg={spark_leg}
wip_program_family=qwen4_moe
CUTEAFD_WIP_QWEN4_MOE_AOT=ON
seed_host=kakapo
coordinator_container=coord-ctr
COORDINATOR_DOCKER_DEV=coord-img
bf16_families=
audio_aot=OFF
sync_local_source() {{ :; }}
release_die() {{ echo "DIE: $*" >&2; exit 2; }}
cuteafd_compiler_cache_warn() {{ :; }}
wip_spark_mount() {{ printf '%s\\n' {str(seed_root)!r}; }}
ssh() {{ shift 3; bash -c "$*"; }}
docker() {{
  if [[ "$1" == image && "$2" == inspect ]]; then
    echo "sha256:fixture"
    return 0
  fi
  printf 'docker %s\\n' "$*" >> {str(trace)!r}
}}
"""
    overrides = f"""
wip_exec() {{ "$@"; }}
native_store_sync() {{ :; }}
native_store_has() {{ return {0 if native_hit else 1}; }}
build_coordinator native "$state_dir/source-staging"
"""
    res = subprocess.run(
        ["bash", "-c", setup + helpers + overrides],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert res.returncode == 0, res.stderr
    lines = trace.read_text(encoding="utf-8").splitlines()
    native_line = next(line for line in lines if "/build-wip-artifacts.sh" in line)
    finalize_line = next(line for line in lines if "/finalize-wip-slot.sh" in line)

    assert "CUTEAFD_WIP_QWEN4_MOE_AOT=ON" in finalize_line
    if expect_receipt:
        assert "CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT=/wip/incoming/qwen4moe-spark-role-receipt.q4.gen-test.json" in native_line
        assert "CUTEAFD_WIP_QWEN4_MOE_REQUIRE_SPARK=ON" in finalize_line
    else:
        assert "CUTEAFD_WIP_QWEN4_MOE_SPARK_ROLE_RECEIPT" not in native_line
        assert "CUTEAFD_WIP_QWEN4_MOE_REQUIRE_SPARK" not in finalize_line
    # Temporary staged receipt file is always cleaned up after build_coordinator finishes.
    assert not list((state / "incoming").iterdir())


def test_wip_sh_fetch_missing_spark_receipt_fails_closed(tmp_path):
    """Missing remote Spark role receipt fails closed cleanly and leaves no temp artifacts."""
    text = WIP_SH.read_text(encoding="utf-8")
    start = text.index("wip_fetch_qwen4_moe_spark_receipt() {")
    fn = text[start:text.index("\n}\n", start) + 3]
    dest = tmp_path / "incoming/receipt.json"
    setup = f"""set -euo pipefail
seed_host=kakapo
slot=q4
wip_spark_mount() {{ printf '%s\\n' {str(tmp_path / 'empty-seed')!r}; }}
ssh() {{ shift 3; bash -c "$*"; }}
release_die() {{ echo "DIE: $*" >&2; exit 2; }}
{fn}
wip_fetch_qwen4_moe_spark_receipt {str(dest)!r}
"""
    res = subprocess.run(["bash", "-c", setup], capture_output=True, text=True, timeout=15)
    assert res.returncode == 2
    assert "missing or empty Spark Qwen4 MoE role receipt" in res.stderr
    assert not dest.exists() and not dest.with_name(dest.name + ".tmp").exists()


@pytest.mark.parametrize("role,reused_coord,has_coord_slot,has_qwen4_kit,expect_sync", [
    ("expert", 0, False, False, False),   # Fresh --role expert: no coordinator slot yet
    ("expert", 0, True, False, False),    # Pre-existing non-qwen4_moe coordinator slot: skip
    ("expert", 0, True, True, True),      # --role expert into existing qwen4_moe coordinator slot: attach & reseal!
    ("both", 1, True, True, True),        # --role both with reused coordinator: verify/attach & reseal!
])
def test_wip_sh_sync_qwen4_moe_spark_receipt_handles_expert_and_reused_coordinator_paths(
    tmp_path, role, reused_coord, has_coord_slot, has_qwen4_kit, expect_sync
):
    text = WIP_SH.read_text(encoding="utf-8")
    fetch_start = text.index("wip_fetch_qwen4_moe_spark_receipt() {")
    fetch_fn = text[fetch_start:text.index("\n}\n", fetch_start) + 3]
    sync_start = text.index("wip_sync_qwen4_moe_spark_receipt() {")
    sync_fn = text[sync_start:text.index("\n}\n", sync_start) + 3]
    flow_start = text.index("wip_build_selected_roles() {")
    flow_fn = text[flow_start:text.index("\n}\n", flow_start) + 3]

    state = tmp_path / "state"
    seed_root = tmp_path / "seed"
    remote_receipt = seed_root / "slots/q4/spark-expert/workspace/.cuteafd-wip/qwen4moe/roles/spark/role-receipt.json"
    remote_receipt.parent.mkdir(parents=True)
    remote_receipt.write_text('{"fixture":"spark"}\n', encoding="utf-8")
    if has_coord_slot:
        coord = state / "slots/q4/coordinator"
        coord.mkdir(parents=True)
        (coord / "FINGERPRINT").write_text("fp\n", encoding="utf-8")
        if has_qwen4_kit:
            kit = coord / "workspace/.cuteafd-wip/qwen4moe/kit.json"
            kit.parent.mkdir(parents=True)
            kit.write_text("{}\n", encoding="utf-8")

    trace = tmp_path / "trace"
    setup = f"""set -euo pipefail
state_dir={str(state)!r}
staging_dir={str(ROOT)!r}
slot=q4
role={role}
from_slot=""
wip_generation=gen-sync
wip_coordinator_key=""
wip_reused_coordinator={reused_coord}
wip_reused_expert=1
wip_spark_leg=1
CUTEAFD_WIP_QWEN4_MOE_AOT=ON
seed_host=kakapo
wip_spark_mount() {{ printf '%s\\n' {str(seed_root)!r}; }}
ssh() {{ shift 3; bash -c "$*"; }}
release_die() {{ echo "DIE: $*" >&2; exit 2; }}
build_coordinator() {{ echo "build_coordinator $*" >> {str(trace)!r}; }}
wip_build_resource_acquire() {{ :; }}
build_expert() {{ :; }}
wip_retain_counterpart() {{ :; }}
wip_build_resource_release() {{ :; }}
wip_distribute_sealed_expert() {{ :; }}
wip_slot_writer() {{ printf 'slot_writer %s\\n' "$*" >> {str(trace)!r}; }}
{fetch_fn}
{sync_fn}
{flow_fn}
wip_build_selected_roles
"""
    res = subprocess.run(["bash", "-c", setup], capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, res.stderr
    lines = trace.read_text(encoding="utf-8").splitlines() if trace.exists() else []
    if expect_sync:
        assert len(lines) == 1 and "attach-qwen4moe-spark" in lines[0]
        assert "--spark-receipt" in lines[0] and "--sparkinfer-lock" in lines[0]
    else:
        assert lines == []
    assert not (state / "incoming").exists() or not list((state / "incoming").iterdir())
