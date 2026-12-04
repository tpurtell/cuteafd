#!/usr/bin/env python3
"""Check CPU byte evidence for one real cold vs speculative replay case.

This compares two instrumented executions of the same native engine. It
cannot confer independent MTP forward equivalence or generated-row fidelity.
"""
import argparse
import json
import math
from pathlib import Path
import re

from mtp_oracle import digest, inspect_pilot, require

STAGES = {"verify", "boundary", "continuation", "after_continuation"}
STATE_OWNERS = {"target_position", "target_gdn", "target_qsa", "target_ple", "mtp_position", "mtp_qsa", "mtp_feedback"}
WIDTH = {"U8": 1, "I8": 1, "F8_E4M3": 1, "BF16": 2, "F16": 2, "I32": 4, "F32": 4, "I64": 8}


def validate_layout(layout, depth, count):
    require(layout.get("schema") == "cuteafd.qwen4-moe.replay-layout/1" and set(layout["stages"]) == STAGES,
            "expected independently published complete layout for all replay stages")
    for stage, entries in layout["stages"].items():
        owners = set()
        for name, spec in entries.items():
            require(re.fullmatch(r"[a-zA-Z0-9_.-]+", name) and name not in {".", ".."}, "invalid state component")
            shape = spec["shape"]
            require(isinstance(shape, list) and all(type(n) is int and n > 0 for n in shape)
                    and spec["dtype"] in WIDTH and isinstance(spec["owner"], str), "invalid typed state extent")
            owners.add(spec["owner"])
        if stage in {"verify","continuation"}:
            rows = depth if stage == "verify" else count
            keys = ["target_logits"] if stage == "verify" else ["target_logits", "draft_logits"]
            for key in keys:
                require(key in entries and entries[key]["shape"] == [rows, 248320]
                        and entries[key]["dtype"] in {"F32", "BF16"}, f"full {stage}/{key} rows required")
        else:
            require(STATE_OWNERS <= owners, f"incomplete state owner inventory at {stage}")


def alignment(tokens, prompt_length, anchor, depth, accepted, count):
    require(all(type(n) is int for n in [anchor, depth, accepted, count]), "nonintegral replay coordinates")
    require(prompt_length <= anchor and depth > 0 and 0 <= accepted <= depth and count > 0
            and max(anchor + depth, anchor + accepted + count) <= len(tokens), "case outside sealed generated rows")
    return tokens[:anchor+accepted], tokens[anchor+accepted:anchor+accepted+count]


def compare(pilot_dir, pilot_hash, layout_path, layout_hash, cold_dir, restored_dir):
    checked = inspect_pilot(pilot_dir, pilot_hash)
    require(digest(layout_path) == layout_hash, "state layout differs from independently supplied digest")
    layout = json.loads(layout_path.read_bytes())
    cold, restored = [json.loads((p / "trace.json").read_bytes()) for p in [cold_dir,restored_dir]]
    require(cold_dir.resolve() != restored_dir.resolve() and cold["run_id"] and restored["run_id"]
            and cold["run_id"] != restored["run_id"], "cold and restored runs must be independent")
    require(cold["origin"] == "cold-prefix-decode", "incorrect cold state provenance")
    for trace in [cold, restored]:
        require(trace["schema"] == "cuteafd.qwen4-moe.replay-case/1" and trace["layout_sha256"] == layout_hash
                and trace["pilot_sha256"] == pilot_hash and trace["capture_sha256"] == checked["capture_sha256"],
                "wrong pilot or state layout binding")
    require(cold["runtime_build_sha256"] == restored["runtime_build_sha256"] == layout["runtime_build_sha256"]
            and re.fullmatch(r"[a-f0-9]{64}", layout["runtime_build_sha256"]), "mismatched native runtime build")
    pilot = json.loads((pilot_dir / "pilot.json").read_bytes())
    tokens = pilot["prompt_ids"] + pilot["generated_ids"]
    anchor, proposals, accepted = restored["anchor_length"], restored["actual_draft_ids"], restored["accepted"]
    require(isinstance(proposals, list) and all(type(t) is int and 0 <= t < 248320 for t in proposals), "invalid draft IDs")
    emitted = cold["continuation_token_ids"]
    require(emitted == restored["continuation_token_ids"], "independent emitted continuation differs")
    committed, held_out = alignment(tokens, len(pilot["prompt_ids"]), anchor, len(proposals), accepted, len(emitted))
    require(cold["committed_ids"] == restored["committed_ids"] == committed, "wrong restored logical prefix")
    require(proposals[:accepted] == tokens[anchor:anchor+accepted] and emitted == held_out,
            "prefix or continuation diverged from held-out pilot row")
    expected_origin = "speculative-verify-rollback" if accepted < len(proposals) else "speculative-verify-commit"
    require(restored["origin"] == expected_origin, "incorrect speculative state provenance")
    if accepted < len(proposals):
        require(proposals[accepted] != tokens[anchor+accepted], "reported rejection is not an observed disagreement")
    # Plain target decode must teacher-force the same proposed history for
    # every verifier row, including rows beyond the first rejected proposal.
    for trace in [cold,restored]:
        require(trace["verify_conditioning_ids"] == proposals[:-1] and trace["verify_first_position"] == anchor-1,
                "target verification rows conditioned on different proposals or offset")
    validate_layout(layout, len(proposals), len(emitted))
    compared = 0
    for stage in sorted(STAGES):
        entries = layout["stages"][stage]
        for trace in [cold, restored]:
            require(set(trace["artifacts"][stage]) == set(entries), "unexpected or omitted state component")
        for name, spec in entries.items():
            paths = [directory / stage / name for directory in [cold_dir,restored_dir]]
            size = math.prod(spec["shape"]) * WIDTH[spec["dtype"]]
            for path in paths:
                require(path.stat().st_size == size, f"incorrect byte extent at {stage}/{name}")
            require(not paths[0].samefile(paths[1]), f"shared artifact at {stage}/{name}")
            # Digest each independent artifact, including every original byte of
            # scales, indices and partial blocks listed by the owner inventory.
            fingerprints = [digest(p) for p in paths]
            for trace, actual in zip([cold,restored], fingerprints):
                require(trace["artifacts"][stage][name] == actual, f"corrupt artifact at {stage}/{name}")
            require(fingerprints[0] == fingerprints[1], f"first divergent component: {stage}/{name}")
            compared += size
    return {"mode": "one-native-replay-case", "anchor_length": anchor, "drafted": len(proposals),
            "accepted": accepted, "continuation_rows": len(emitted), "bytes_compared_per_run": compared,
            "layout_sha256": layout_hash, "pilot_sha256": pilot_hash, "cold_trace_sha256": digest(cold_dir/"trace.json"),
            "restored_trace_sha256": digest(restored_dir/"trace.json"), "independent_mtp_forward": False,
            "release_qualified": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["pilot", "layout", "cold", "restored"]:
        parser.add_argument("--"+name, type=Path, required=True)
    for name in ["pilot-sha256", "layout-sha256"]:
        parser.add_argument("--"+name, required=True)
    args = parser.parse_args()
    print(json.dumps(compare(args.pilot, args.pilot_sha256, args.layout, args.layout_sha256, args.cold, args.restored),
                     sort_keys=True, indent=2))
