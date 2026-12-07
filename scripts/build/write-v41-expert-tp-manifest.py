#!/usr/bin/env python3
"""Write the built-role manifest for a CUTEAFD expert image.

The manifest is derived from the AOT export manifests that CMake actually
produced, never from a caller-supplied claim, and it is only written after the
role export has been validated against the build that produced it:

* the export manifest declares ``schema == 1`` and ``capability == [12, 1]``;
* its geometry matches the official checkpoint (experts 384, hidden 5120,
  intermediate 1152 for tp2 / 768 for tp3 / 384 for tp6 / 288 for tp8, topk 6);
  stored widths come from the exporter's shared native Spark artifact policy;
* its non-empty ``variants`` cover the authoritative V4.1 target capacities;
* every file named in ``artifact_sha256`` exists in the role export directory
  and hashes to the declared value, so a stale or partial JSON cannot be
  advertised; and
* when ``--native-library`` is given (required whenever a role is requested)
  the built shared library is hashed into the manifest and, when a symbol
  reader (``nm -D`` or ``readelf``) is available, its dynamic symbols for the
  role are verified.

Trust boundary: the manifest binds the *role export directory contents* and the
built library hash. Symbol verification additionally proves the library was
linked with the role module. It does not execute the kernels and does not prove
numerical correctness or device compatibility; that remains a hardware
qualification gate.

Exit status 2 means the build did not produce a validated role it was asked
for; the build must fail rather than ship an image that advertises an unbuilt
topology.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

_package_spec = importlib.util.spec_from_file_location(
    "manifest_spark_packages", Path(__file__).resolve().parents[2] / "python/tools/lib/spark_packages.py")
_packages = importlib.util.module_from_spec(_package_spec)
_package_spec.loader.exec_module(_packages)
NATIVE_ARTIFACTS = _packages.native_spark_artifacts("v41")
ROLE_ARTIFACT = {f"tp{world}": artifact for world, artifacts in NATIVE_ARTIFACTS.items()
                 for artifact in artifacts if artifact.name == f"spark_tp{world}"}
ROLE_TP_DEGREE = {role: int(role.removeprefix("tp")) for role in ROLE_ARTIFACT}
# Unequal worlds (TP5, TP7) run adjacent-width packages (`spark_wWIDTH`) shared
# by key, not a degree-named role export.
WIDTH_ROLE_ARTIFACTS = {f"tp{world}": artifacts for world, artifacts in NATIVE_ARTIFACTS.items()
                        if f"tp{world}" not in ROLE_ARTIFACT and world != 4}
ROLE_INFO_SYMBOL = {
    "tp2": "cuteafd_v41_spark_tp2_expert_info",
    "tp3": "cuteafd_v41_spark_tp3_expert_info",
    "tp6": "cuteafd_v41_spark_tp6_expert_info",
    "tp8": "cuteafd_v41_spark_tp8_expert_info",
}
ROLE_LAUNCH_SYMBOL = {
    "tp2": "cuteafd_v41_spark_tp2_expert_launch",
    "tp3": "cuteafd_v41_spark_tp3_expert_launch",
    "tp6": "cuteafd_v41_spark_tp6_expert_launch",
    "tp8": "cuteafd_v41_spark_tp8_expert_launch",
}
EXPECTED_EXPERTS = 384
EXPECTED_HIDDEN = 5120
EXPECTED_TOPK = 6
EXPECTED_CAPABILITY = [12, 1]
_capacity_spec = importlib.util.spec_from_file_location(
    "manifest_v41_capacities", Path(__file__).resolve().parents[2] / "python/tools/lib/v41_capacities.py")
_capacity_module = importlib.util.module_from_spec(_capacity_spec)
_capacity_spec.loader.exec_module(_capacity_module)
EXPECTED_CAPACITIES = _capacity_module.TARGET_CAPACITIES


def validate_native_wide_decode(path: Path, payload: dict) -> None:
    role = payload.get("role")
    if payload.get("family", "v41") != "v41" or role not in _capacity_module.SPARK_WIDE_ROLES:
        return
    expected = _capacity_module.spark_target_capacities(role)
    capacities = {v.get("capacity_rows") for v in payload.get("variants", []) if isinstance(v, dict) and type(v.get("capacity_rows")) is int}
    decode = [*_capacity_module.DECODE_CAPACITIES, _capacity_module.SPARK_DECODE_ROWS, _capacity_module.SPARK_MAX_DECODE_ROWS]
    if not set(expected) <= capacities or payload.get("decode_capacities") != decode:
        fail(f"{path}: missing V4.1 {role} wide decode contract {decode}; have {sorted(capacities)}")
    stems = [f"v41_{role}_m{rows}" for rows in (_capacity_module.SPARK_DECODE_ROWS, _capacity_module.SPARK_MAX_DECODE_ROWS)]
    hashes = payload.get("artifact_sha256") or {}
    for name in (f"{stem}.{suffix}" for stem in stems for suffix in ("o", "h")):
        artifact = path.parent / name
        if not artifact.is_file() or sha256_file(artifact) != hashes.get(name):
            fail(f"{path}: {name} missing or not attested by artifact_sha256")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fail(message: str) -> "None":
    print(f"write-v41-expert-tp-manifest: {message}", file=sys.stderr)
    raise SystemExit(2)


def parse_roles(value: str) -> list[str]:
    roles = [entry for entry in value.split(";") if entry]
    if len(set(roles)) != len(roles):
        fail(f"duplicate Spark TP role in {value!r}")
    allowed = {f"tp{world}" for world in NATIVE_ARTIFACTS if world != 4}
    for role in roles:
        if role not in allowed:
            fail(f"unsupported Spark TP role {role!r}; expected {', '.join(sorted(allowed))}")
    # Match CMake's v41_spark_tp_experts.cmake selection from the same
    # native_spark_artifacts inventory; adjacent-width packages have own manifests
    # (`width_roles`).
    return [role for role in roles if role in ROLE_ARTIFACT]


def width_roles(requested: str) -> list[str]:
    return [role for role in requested.split(";") if role in WIDTH_ROLE_ARTIFACTS]


def validate_width_role(role: str, native_build_dir: Path, symbols: set[str], symbol_tool: str) -> dict | None:
    """Attest an unequal V4.1 world from its adjacent-width packages.

    None when the build produced no V4.1 width package for this world (another
    family's build of the same count, e.g. ML4). A partial or invalid V4.1 set
    fails: the image must never advertise a world it cannot load."""
    artifacts = WIDTH_ROLE_ARTIFACTS[role]
    found = {artifact.name: native_build_dir / f"v41_{artifact.name}_experts" / "v41_experts.json"
             for artifact in artifacts}
    present = {name: path for name, path in found.items() if path.is_file()}
    if not present:
        return None
    missing = sorted(set(found) - set(present))
    if missing:
        fail(f"V4.1 {role} needs width packages {sorted(found)}; missing {missing}")
    packages = {}
    for artifact in artifacts:
        path = present[artifact.name]
        payload = json.loads(path.read_text())
        if payload.get("schema") != 1 or payload.get("capability") != EXPECTED_CAPABILITY:
            fail(f"{path}: schema/capability differs from the SM121 native contract")
        if payload.get("role") != artifact.name or payload.get("family", "v41") != "v41":
            fail(f"{path}: role {payload.get('role')!r}, expected {artifact.name}")
        geometry = payload.get("geometry") or {}
        expected = {"experts": EXPECTED_EXPERTS, "hidden": EXPECTED_HIDDEN, "intermediate": artifact.logical,
                    "kernel_intermediate": artifact.stored, "topk": EXPECTED_TOPK}
        for key, value in expected.items():
            if geometry.get(key) != value:
                fail(f"{path}: geometry.{key} {geometry.get(key)!r}, expected {value}")
        capacities = sorted({v.get("capacity_rows") for v in payload.get("variants") or [] if isinstance(v, dict)})
        absent = [capacity for capacity in EXPECTED_CAPACITIES if capacity not in capacities]
        if absent:
            fail(f"{path}: variants do not cover capacities {absent}; have {capacities}")
        hashes = payload.get("artifact_sha256")
        if not isinstance(hashes, dict) or not any(name.endswith(".o") for name in hashes):
            fail(f"{path}: artifact_sha256 lists no compiled object")
        for name, digest in hashes.items():
            if not (path.parent / name).is_file() or sha256_file(path.parent / name) != digest:
                fail(f"{path}: artifact {name} is missing or does not match its hash")
        if symbol_tool:
            wanted = [f"cuteafd_v41_{artifact.name}_expert_{entry}" for entry in ("info", "launch")]
            if any(symbol not in symbols for symbol in wanted):
                fail(f"native library is missing {role} width symbols {wanted}")
        packages[artifact.name] = {"file": str(path.relative_to(native_build_dir)), "sha256": sha256_file(path),
                                   "logical": artifact.logical, "stored": artifact.stored}
    return {"spark_tp_degree": int(role.removeprefix("tp")), "width_packages": packages}


def dynamic_symbols(library: Path) -> tuple[set[str], str]:
    """Return (symbols, tool). An empty tool means no reader was available."""
    for tool, command in (
        ("nm", ["nm", "-D", "--defined-only", str(library)]),
        ("readelf", ["readelf", "--dyn-syms", "--wide", str(library)]),
    ):
        if shutil.which(tool) is None:
            continue
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0:
            continue
        symbols = set()
        for line in result.stdout.splitlines():
            fields = line.split()
            if not fields:
                continue
            name = fields[-1].split("@", 1)[0]
            symbols.add(name)
        return symbols, tool
    return set(), ""


def validate_role_export(role: str, manifest_path: Path, export_dir: Path, *, nvfp4: bool = False) -> dict:
    if not manifest_path.is_file():
        fail(f"requested role {role} produced no manifest: {manifest_path}")
    payload = json.loads(manifest_path.read_text())
    if payload.get("schema") != 1:
        fail(f"{manifest_path}: schema {payload.get('schema')!r}, expected 1")
    if payload.get("capability") != EXPECTED_CAPABILITY:
        fail(f"{manifest_path}: capability {payload.get('capability')!r}, expected {EXPECTED_CAPABILITY}")
    if payload.get("role") != f"spark_{role}":
        fail(f"{manifest_path}: role {payload.get('role')!r}, expected spark_{role}")
    if nvfp4 and (payload.get("quant_mode") != "nvfp4" or payload.get("input_format") != "bf16"):
        fail(f"{manifest_path}: NVFP4 role requires native W4A4 with BF16 fabric input")
    if nvfp4 and payload.get("share_input") is not False:
        fail(f"{manifest_path}: NVFP4 role requires per-expert input calibration")
    expected_degree = ROLE_TP_DEGREE[role]
    if payload.get("spark_tp_degree") != expected_degree:
        fail(f"{manifest_path}: spark_tp_degree {payload.get('spark_tp_degree')!r}, expected {expected_degree}")
    geometry = payload.get("geometry")
    if not isinstance(geometry, dict):
        fail(f"{manifest_path}: missing geometry")
    artifact = ROLE_ARTIFACT[role]
    expected_geometry = {
        "experts": EXPECTED_EXPERTS,
        "hidden": EXPECTED_HIDDEN,
        "intermediate": artifact.logical,
        "kernel_intermediate": artifact.stored,
        "topk": EXPECTED_TOPK,
    }
    for key, expected in expected_geometry.items():
        if geometry.get(key) != expected:
            fail(f"{manifest_path}: geometry.{key} {geometry.get(key)!r}, expected {expected}")

    variants = payload.get("variants")
    if not isinstance(variants, list) or not variants:
        fail(f"{manifest_path}: variants must be a non-empty list")
    capacities = sorted({variant.get("capacity_rows") for variant in variants if isinstance(variant, dict)})
    expected_capacities = (EXPECTED_CAPACITIES if nvfp4 else _capacity_module.spark_target_capacities(f"spark_{role}"))
    missing = [capacity for capacity in expected_capacities if capacity not in capacities]
    if not nvfp4:
        validate_native_wide_decode(manifest_path, payload)
    if missing:
        fail(f"{manifest_path}: variants do not cover capacities {missing}; have {capacities}")

    artifact_hashes = payload.get("artifact_sha256")
    if not isinstance(artifact_hashes, dict) or not artifact_hashes:
        fail(f"{manifest_path}: artifact_sha256 must be a non-empty mapping")
    verified_objects = 0
    for name, expected_digest in artifact_hashes.items():
        artifact = export_dir / name
        if not artifact.is_file():
            fail(f"{manifest_path}: artifact {name} is missing from {export_dir}")
        actual = sha256_file(artifact)
        if actual != expected_digest:
            fail(f"{manifest_path}: artifact {name} hashes to {actual}, expected {expected_digest}")
        if artifact.suffix == ".o":
            verified_objects += 1
    if verified_objects == 0:
        fail(f"{manifest_path}: artifact_sha256 lists no compiled object")

    return {
        "file": str(manifest_path.relative_to(export_dir.parent)),
        "sha256": sha256_file(manifest_path),
        "spark_tp_degree": expected_degree,
        "geometry": geometry,
        "capability": payload.get("capability"),
        "sparkinfer_revision": payload.get("sparkinfer_revision"),
        "capacities": capacities,
        "verified_artifacts": len(artifact_hashes),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", choices=("coordinator", "expert"), required=True)
    parser.add_argument("--requested", default="", help="semicolon-separated tp2..tp8 list")
    parser.add_argument("--native-build-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--nvfp4", action="store_true", help="also require per-expert NVFP4 Spark TP3/TP6 exports")
    parser.add_argument(
        "--native-library",
        type=Path,
        default=None,
        help="built libcuteafd_native.so; required when a role is requested",
    )
    args = parser.parse_args()

    roles = parse_roles(args.requested)
    widths = width_roles(args.requested)
    if args.role != "expert" and (roles or widths):
        fail("only the expert role can build extra Spark TP roles")

    native_library_sha256 = None
    symbols: set[str] = set()
    symbol_tool = ""
    if args.native_library is not None:
        if not args.native_library.is_file():
            fail(f"native library not found: {args.native_library}")
        native_library_sha256 = sha256_file(args.native_library)
        if roles or widths:
            symbols, symbol_tool = dynamic_symbols(args.native_library)
    elif roles:
        fail("--native-library is required when requesting Spark TP roles")

    manifests: dict[str, dict] = {}
    for role in roles:
        export_dir = args.native_build_dir / f"v41_spark_{role}_experts"
        manifests[role] = validate_role_export(
            role, export_dir / "v41_experts.json", export_dir
        )
        if args.native_library is not None and symbol_tool:
            missing_symbols = [
                symbol
                for symbol in (ROLE_INFO_SYMBOL[role], ROLE_LAUNCH_SYMBOL[role])
                if symbol not in symbols
            ]
            if missing_symbols:
                fail(
                    f"{args.native_library} is missing {role} symbols {missing_symbols}; "
                    "the role module was not linked into the built library"
                )

    for role in widths:
        attested = validate_width_role(role, args.native_build_dir, symbols, symbol_tool) \
            if args.native_library is not None else None
        if attested is not None:
            manifests[role] = attested
    roles = sorted(manifests, key=lambda role: int(role.removeprefix("tp")))

    nvfp4_manifests: dict[str, dict] = {}
    if args.nvfp4:
        for role in roles:
            if role not in ("tp3", "tp6"):
                continue
            export_dir = args.native_build_dir / f"v41_nvfp4_spark_{role}"
            nvfp4_manifests[role] = validate_role_export(
                role, export_dir / "v41_nvfp4_experts.json", export_dir, nvfp4=True
            )
            if symbol_tool:
                required = [f"cuteafd_v41_nvfp4_spark_{role}_expert_{entry}" for entry in ("info", "launch", "shared_input")]
                missing = [symbol for symbol in required if symbol not in symbols]
                if missing:
                    fail(f"{args.native_library} is missing NVFP4 {role} symbols {missing}")

    native_packages = {}
    for path in sorted(args.native_build_dir.glob("*/v41_experts.json")):
        package = json.loads(path.read_text())
        validate_native_wide_decode(path, package)
        if "decode_capacities" in package:
            key = f"{package.get('family', 'v41')}:{package['role']}"
            if key in native_packages:
                fail(f"duplicate native expert package {key}")
            native_packages[key] = package
    nvfp4_packages = {}
    for path in sorted(args.native_build_dir.glob("*/v41_nvfp4_experts.json")):
        package = json.loads(path.read_text())
        if "decode_capacities" in package:
            key = f"{package.get('family', 'v41')}:{package['role']}"
            if key in nvfp4_packages:
                fail(f"duplicate NVFP4 expert package {key}")
            nvfp4_packages[key] = package
    document = {
        "nvfp4_packages": nvfp4_packages,
        "native_packages": native_packages,
        "schema": 1,
        "role": args.role,
        "requested": args.requested,
        "spark_tp_roles": roles,
        "native_library_sha256": native_library_sha256,
        "symbols_verified": bool(roles) and bool(symbol_tool),
        "symbol_verification_tool": symbol_tool or None,
        "manifests": manifests,
        "nvfp4_spark_tp_roles": list(nvfp4_manifests),
        "nvfp4_manifests": nvfp4_manifests,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
