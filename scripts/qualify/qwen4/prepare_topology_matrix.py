#!/usr/bin/env python3
"""Prepare source-bound Qwen4-35B FP8 topology expectations without running a server."""
import argparse
import hashlib
import json
import re
from pathlib import Path

MODEL = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "7e689cc8aa1658cac9c3186dacd502852f312385"
TARGET_LAYERS = 40
UNITS_PER_LAYER = 256 * 4
ROOT = Path(__file__).resolve().parents[3]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank_layers(path, topology):
    """Read actual Rust RankUnits receipts and cross-check the independent header audit."""
    layers = {world: [[None] * world for _ in range(TARGET_LAYERS + 1)] for world in range(1, 9)}
    for line in path.read_text().splitlines():
        if not line.startswith("rank "):
            continue
        _, world, layer, rank, count, fingerprint = line.split()
        world, layer, rank, count = map(int, (world, layer, rank, count))
        if (world not in layers or not 0 <= layer <= TARGET_LAYERS or not 0 <= rank < world
                or not 0 < count <= UNITS_PER_LAYER or not re.fullmatch("[0-9a-f]{64}", fingerprint)):
            raise ValueError(f"invalid production owner record: {line}")
        if layers[world][layer][rank] is not None:
            raise ValueError(f"duplicate owner record: {line}")
        layers[world][layer][rank] = count
    for world, rows in layers.items():
        if any(None in row or sum(row) != UNITS_PER_LAYER for row in rows):
            raise ValueError(f"missing expert units or owner rows for TP{world}")
        independent = topology[str(world)]
        if (rows[0] != independent["units_per_rank_layer0"]
                or list(map(sum, zip(*rows))) != independent["units_per_rank_all_layers"]):
            raise ValueError(f"independent ownership audit disagrees for TP{world}")
    return layers


def arm(rtx, world, policy, local, rows):
    remote = None if local is None else list(range(local, TARGET_LAYERS))
    units = None if remote is None else [sum(rows[layer][rank] for layer in remote) for rank in range(world)]
    stage = {0: "all-local", 1: "bootstrap", 2: "bootstrap", 3: "unequal-adjacent", 4: "bootstrap",
             5: "compact", 6: "compact", 7: "additional-serving-hosts", 8: "additional-serving-hosts"}
    return {
        "id": f"rtx{rtx}-spark{world}-{policy}", "phase": stage[world],
        "rtx_ranks": rtx, "requested_expert_spark_ranks": world, "onboarding": policy,
        "condition": ("either RTX count's auto plan on this world removes all remote target layers"
                      if policy == "fixed-partial" else "required when feasible"),
        "expected_local_target_prefix": local, "expected_remote_target_layers": remote,
        "expected_remote_target_units_per_rank": units,
    }


def prepare(audit_path, owners_path, ref_path, partial):
    if not 1 <= partial < TARGET_LAYERS:
        raise ValueError("partial prefix requires 1..39 target layers")
    audit = json.loads(audit_path.read_text())
    ref = json.loads(ref_path.read_text())
    identity = ref["snapshot_identity"]
    if (audit["snapshot"] != REVISION or identity["snapshot_revision"] != REVISION
            or identity["checkpoint"] != MODEL or ref["mode"] != "cpu-preflight"
            or identity["config_sha256"] != audit["checkpoint_files_sha256"]["config.json"]):
        raise ValueError("official source/reference identities disagree")
    ids = ref["prompt_ids"]
    if (not isinstance(ids, list) or len(ids) != 36 or any(type(token) is not int or token < 0 for token in ids)
            or ref["prompt_source"] != "official README-tokenizer.md text-only example"):
        raise ValueError("expected the checkpoint-native 36-token diagnostic")
    if (identity["shards"] != 33 or len(audit["header_sha256"]) != 33 or audit["tensor_count"] != 64361
            or sum(audit["bytes_by_source"].values()) != audit["physical_weight_bytes"]
            or audit["physical_weight_bytes"] != 60156564986):
        raise ValueError("header counts or source-byte totals disagree")
    rows = rank_layers(owners_path, audit["topology"])
    controls = [arm(rtx, 0, "all-local", TARGET_LAYERS, []) for rtx in (1, 2)]
    for world in (1, 2, 4, 3, 5, 6, 7, 8):
        for rtx in (1, 2):
            for policy, local in (("zero", 0), ("auto", None), ("fixed-partial", partial)):
                controls.append(arm(rtx, world, policy, local, rows[world]))
    lossless = ROOT / "scripts/bench/fixtures/spec-lossless-set-v1.json"
    cases = json.loads(lossless.read_text())
    case_ids = [case["id"] for case in cases]
    if len(set(case_ids)) != 10 or len(case_ids) != 10:
        raise ValueError("expected the ten distinct shared lossless cases")
    return {
        "scope": "CPU study design; admission, payload execution and timings pending",
        "checkpoint": MODEL, "revision": REVISION,
        "input_sha256": {"header_audit": digest(audit_path), "rust_rank_maps": digest(owners_path),
                         "reference_preflight": digest(ref_path), "lossless_fixture": digest(lossless)},
        "source_bytes": audit["bytes_by_source"],
        "vendor_diagnostic": {"source": ref["prompt_source"], "prompt_ids": ref["prompt_ids"],
                              "tokenizer_sha256": identity["tokenizer_sha256"]},
        "performance": {"panel": "baseline", "concurrency": [1, 4, 8, 16], "cold_prefill_tokens": 8192,
                        "target_only": True, "vision_idle": True},
        "spec_lossless_case_ids": case_ids,
        "full_remote_target_units_by_layer_by_rank": {world: r[:TARGET_LAYERS] for world, r in rows.items()},
        "mtp_units_if_remotely_dispatched_by_rank": {world: r[TARGET_LAYERS] for world, r in rows.items()},
        "arms": controls,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--header-audit", type=Path, required=True)
    parser.add_argument("--rank-maps", type=Path, required=True)
    parser.add_argument("--reference-preflight", type=Path, required=True)
    parser.add_argument("--partial-prefix", type=int, default=20,
                        help="common proposed target prefix, subject to admission by both coordinator layouts")
    args = parser.parse_args()
    try:
        plan = prepare(args.header_audit, args.rank_maps, args.reference_preflight, args.partial_prefix)
    except (KeyError, ValueError, OSError) as error:
        parser.exit(1, f"unable to prepare topology matrix: {error}\n")
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
