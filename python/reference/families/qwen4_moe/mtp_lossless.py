#!/usr/bin/env python3
"""Check the native Qwen4 MoE MTP LosslessSet evidence from a completed bench report."""
import argparse
import hashlib
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[4]
CASES = ROOT / "scripts/bench/fixtures/spec-lossless-set-v1.json"
LOCK = json.loads(Path(__file__).with_name("reference-lock.json").read_bytes())
TOKENS = 128


def require(condition, message):
    if not condition:
        raise ValueError(message)


def token_ids(values):
    return isinstance(values, list) and bool(values) and all(type(v) is int and 0 <= v < 248320 for v in values)


def check_case(case, evidence, engine):
    prompt = evidence["prompt_ids"]
    name = case["id"]
    require(evidence["nonce"] == case["nonce"] and evidence["text"] == f"[{case['nonce']}] {case['prompt']}"
            and evidence["max_tokens"] == TOKENS and evidence["temperature"] == 0 and token_ids(prompt),
            f"{name}: wrong probe request")
    hashes = {}
    for arm in ("on", "off"):
        record = evidence[arm]
        require(record["engine"] == engine and record["cold"] is True and record["no_speculation"] is (arm == "off"),
                f"{name}/{arm}: wrong engine or probe mode")
        generated = record["generated"]
        require(token_ids(generated) and len(generated) == TOKENS, f"{name}/{arm}: missing generated tokens")
        rows = record["rows"]
        require(len(rows) == TOKENS, f"{name}/{arm}: incomplete generated rows")
        positions = {}
        for row in rows:
            p, digest = row["position"], row["hash"]
            require(type(p) is int and len(prompt) <= p < len(prompt) + TOKENS and p not in positions,
                    f"{name}/{arm}: invalid or duplicate generated position {p}")
            require(isinstance(digest, str) and re.fullmatch("[0-9a-f]{16}", digest),
                    f"{name}/{arm}: missing or invalid raw f32 row hash at {p}")
            positions[p] = digest
        hashes[arm] = positions
    for i, (a, b) in enumerate(zip(evidence["on"]["generated"], evidence["off"]["generated"])):
        require(a == b, f"{name}: emitted token differs at offset {i}")
        p = len(prompt) + i
        require(hashes["on"][p] == hashes["off"][p], f"{name}: target logit hash differs at offset {i}")


def check(report):
    require(report["schema"] == "cuteafd.bench.report/1" and report["status"] == "done" and not report.get("error"),
            "requires a completed bench report")
    server = report["server"]
    require(server["family"] == "qwen4_moe" and server["model"] == LOCK["checkpoint"]
            and server["revision"] == LOCK["snapshot_revision"], "wrong Qwen4 MoE target identity")
    speculator = server["configuration"]["speculator"]
    require(isinstance(speculator, str) and re.fullmatch(r"MTP ×[1-9][0-9]*", speculator),
            "native MTP depth missing from server configuration")
    devices = [s["value"] for s in server["configuration"]["settings"] if s["name"] == "device"]
    require(len(devices) == 1 and isinstance(devices[0], str) and devices[0].isdecimal(),
            "missing physical device for rank 0")
    rank = {"cuda_rank": int(devices[0])}
    layout = server["drafter"]
    require(layout["kind"] == "mtp" and layout["placement"] == "whole" and layout["lead"] == rank
            and layout["ranks"] == [rank] and len(layout["arena_bytes"]) == 1
            and type(layout["arena_bytes"][0]) is int and layout["arena_bytes"][0] > 0,
            "runtime must report resident whole native MTP on rank 0")
    panels = [p for p in report["panels"] if p["id"] == "spec_lossless_set"]
    require(len(panels) == 1 and panels[0]["status"] == "done" and not panels[0].get("error")
            and panels[0]["passes"], "missing completed LosslessSet panel")
    cases = json.loads(CASES.read_bytes())
    digest = hashlib.sha256(json.dumps(cases, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    names = {c["id"] for c in cases}
    require(len(names) == len(cases) == 10, "expected the shipped ten-case set")
    for panel in panels[0]["passes"]:
        require(panel["set"] == {"name": CASES.stem, "sha256": digest, "cases": 10}
                and panel["speculator"] == speculator and panel["gate"] == "pass" and panel["passed"] == panel["total"] == 10,
                "wrong set, drafter, or failed LosslessSet pass")
        evidence = panel["evidence"]
        require(set(evidence) == names, "incomplete LosslessSet evidence")
        for case in cases:
            check_case(case, evidence[case["id"]], server["family"])
    return {"checkpoint": server["model"], "revision": server["revision"], "speculator": speculator,
            "passes": len(panels[0]["passes"]), "cases_per_pass": len(cases), "rows_per_case": TOKENS,
            "case_set_sha256": digest}


def unique_keys(pairs):
    value = {}
    for key, item in pairs:
        require(key not in value, f"duplicate report key {key}")
        value[key] = item
    return value


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(json.loads(args.report.read_bytes(), object_pairs_hook=unique_keys))))
    except (KeyError, TypeError, ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
