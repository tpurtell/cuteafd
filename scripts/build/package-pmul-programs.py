#!/usr/bin/env python3
"""Verify PMUL role unions and install the exact worker union beside the coordinator's."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

PREFIX = "kimi_pmul1x_k1p5_"


def loads(data):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("duplicate JSON key in PMUL input")
        return obj

    def invalid(number):
        raise ValueError(f"invalid JSON number {number}")

    return json.loads(data, object_pairs_hook=unique, parse_constant=invalid)


def load_union(path):
    data = path.read_bytes()
    return data, loads(data)


def entries(manifest):
    return [entry for entry in manifest["programs"] if entry["name"].startswith(PREFIX)]


def same_json(left, right):
    """Preserve array order and numeric types (Python equality treats False as 0)."""
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def verify_union(manifest, role, pin):
    if (type(manifest.get("schema")) is not int or manifest["schema"] != 1
            or manifest.get("sparkinfer_revision") != pin or manifest.get("role", role) != role
            or manifest.get("capability") != [12, 0 if role == "coordinator" else 1]
            or any(type(n) is not int for n in manifest["capability"])):
        raise ValueError(f"{role} PMUL union has a different schema, fork pin or capability")
    names = [entry["name"] for entry in manifest["programs"]]
    if (not names or any(not isinstance(name, str) or not name or "\0" in name for name in names)
            or len(set(names)) != len(names)):
        raise ValueError(f"empty or duplicate name in {role} program inventory")


def verify(manifest, role, pin, contract):
    verify_union(manifest, role, pin)
    verify_entries(entries(manifest), role, contract)


def verified_worker(path, pin, contract, expected=None):
    data, worker = load_union(path)
    verify(worker, "spark", pin, contract)
    if expected is not None and not same_json(entries(worker), expected):
        raise ValueError("linked worker union differs from supplied SM121 object inventory")
    return data


def verify_entries(programs, role, contract):
    required = {name for r, s in contract.program_inventory(role) for name in contract.programs(r, s)}
    for entry in programs:
        name = entry["name"]
        if name not in required:
            raise ValueError(f"duplicate or unexpected {role} program {name}")
        required.remove(name)
        _, schedule, stage = contract.validate_manifest_entry(entry)
        geometry = contract.geometry(role, schedule)
        params = {"max_rows": geometry["max_rows"], "role": role, "schedule": schedule.value}
        if (entry.get("geometry") != geometry or entry.get("params") != params
                or entry.get("family") != PREFIX.rstrip("_") or entry.get("op") != "pmul_" + stage.value):
            raise ValueError(f"{name} has unexpected geometry or program metadata")
        if any(not isinstance(p, dict) for p in entry["pointers"]) or any(
                not isinstance(s, dict) or s.get("type") != "int32" for s in entry["scalars"]):
            raise ValueError(f"{name} lacks the installed typed operand descriptors")
        symbol = entry.get("entry")
        if not isinstance(symbol, str) or not re.fullmatch(r"_mlir_" + name + r"__[A-Za-z0-9_]+", symbol):
            raise ValueError(f"{name} has no native entry")
        if not re.fullmatch(r"[0-9a-f]{64}", entry.get("object_sha256", "")):
            raise ValueError(f"{name} has no native object SHA256")
    if required:
        raise ValueError(f"{role} PMUL union missing {sorted(required)}")


def verified_authority(root, fork, lock):
    pin = subprocess.check_output(
        [sys.executable, str(root / "scripts/build/verify-sparkinfer-source.py"),
         "--source", str(fork), "--lock", str(lock), "--print-revision"], text=True).strip()
    spec = importlib.util.spec_from_file_location(
        "pmul_contract", fork / "b12x/integration/cuteafd/pmul_contract.py")
    contract = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = contract
    # Build sources can be read-only, and the verifier rejects bytecode in release copies.
    old_bytecode = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        spec.loader.exec_module(contract)
    finally:
        sys.dont_write_bytecode = old_bytecode
    return pin, contract


def package(root, primary, role, spark_source, check=False, candidate=None):
    _, manifest = load_union(primary)
    companion = primary.with_name("PROGRAMS.spark.json")
    if not entries(manifest):
        if role == "coordinator" and spark_source:
            raise ValueError("supplied PMUL Spark union requires a PMUL coordinator union")
        if check and companion.exists():
            raise ValueError(f"unexpected PMUL Spark union {companion}")
        if not check:
            companion.unlink(missing_ok=True)
        return
    pin, contract = verified_authority(root, root / "third_party/sparkinfer", root / "third_party/sparkinfer.lock.json")
    verify(manifest, role, pin, contract)
    if role != "coordinator":
        if check and companion.exists():
            raise ValueError(f"unexpected PMUL Spark companion in worker kit {companion}")
        if not check:
            companion.unlink(missing_ok=True)
        return
    if check:
        spark_source = companion
    elif spark_source is None:
        spark_source = candidate or primary.parent.parent / "expert/PROGRAMS.json"
    if not spark_source.is_file():
        raise ValueError(f"PMUL coordinator needs a real SM121 worker export, missing {spark_source}; "
                         "set CUTEAFD_PMUL_SPARK_PROGRAMS to its PROGRAMS.json")
    data = verified_worker(spark_source, pin, contract)
    if not check:
        with tempfile.NamedTemporaryFile(dir=companion.parent, delete=False) as output:
            tmp = Path(output.name)
            try:
                output.write(data)
                output.flush()
                os.fchmod(output.fileno(), 0o644)
                os.replace(tmp, companion)
            finally:
                tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", required=True, type=Path)
    parser.add_argument("--role", required=True, choices=["coordinator", "expert", "spark-expert"])
    parser.add_argument("--spark-candidate", type=Path, help="worker output from this build, when available")
    parser.add_argument("--check", action="store_true", help="verify the installed files in place")
    args = parser.parse_args()
    source = os.environ.get("CUTEAFD_PMUL_SPARK_PROGRAMS")
    role = "coordinator" if args.role == "coordinator" else "spark"
    package(Path(__file__).resolve().parents[2], args.primary, role,
            Path(source) if source and not args.check else None, args.check, args.spark_candidate)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"PMUL program packaging: {exc}")
