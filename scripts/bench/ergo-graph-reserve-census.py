#!/usr/bin/env python3
"""Read Ergo's rank-local PROFILE=census + GRAPH_TRACE reserve observations.

This validates the physical measurements, not workload coverage or promotion.
An observed working set is never installed by this script. Pair actual modes,
cover the complete row/parity/context/placement inventory and verify repeated
warm windows separately before adding any row to ergo_graphs.rs.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

SCHEMA = "cuteafd.graph_census_observer/1"
CHUNK = 2 << 20
COUNTERS = (
    "evictions", "physical_floor_skips", "updates_soft", "updates_hard",
    "donor_rekeys", "eager_hard_stop", "eager_projected_hard_stop",
    "eager_soft_room", "eager_vampire", "eager_sealed", "eager_preference",
    "eager_other", "eager_runs",
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def count(value):
    require(type(value) is int and value >= 0, "expected non-negative integer")
    return value


def rank_observation(records):
    require(len(records) >= 4, "missing seed, capture, cycle or terminal summary")
    first, summary = records[0], records[-1]
    require(first["record_kind"] == "seed", "missing uncaptured seed")
    require(summary["record_kind"] == "summary" and summary["status"] == "ok",
            "missing successful terminal summary")
    identity_fields = ("session_id", "family", "rank", "device", "device_uuid", "sm", "site")
    identity = {key: first[key] for key in identity_fields}
    require(identity["family"] == "ergo" and identity["sm"] == "sm_120"
            and identity["site"] == "ergo.segment", "wrong census family/device")
    require(isinstance(identity["device_uuid"], str) and bool(identity["device_uuid"]),
            "missing device identity")
    layout = summary["layout"]
    require(isinstance(layout, dict) and bool(layout.get("checkpoint")), "missing checkpoint view")
    require(isinstance(layout.get("programs"), str) and len(layout["programs"]) == 64
            and all(ch in "0123456789abcdef" for ch in layout["programs"]),
            "missing exact program manifest identity")
    sms = layout["physical_sms"]
    rank = count(identity["rank"])
    require(rank < 2, "invalid coordinator rank")
    require(isinstance(sms, list) and len(sms) == 2 and count(sms[rank]) > 0,
            "missing actual SM count")
    require(type(summary["live"]) is bool, "missing resolved mode")
    require(count(first["charged_after_bytes"]) == 0, "seed already has graph charge")
    largest, step_growth, high_water, captures = 0, 0, 0, 0
    phases = set()
    phase_order = []
    previous_captures = 0
    for index, row in enumerate(records, 1):
        require(row["schema"] == SCHEMA and count(row["seq"]) == index, "missing/reordered record")
        require(all(row[key] == identity[key] for key in identity_fields), "mixed session identity")
        kind = row["record_kind"]
        if index == len(records):
            break
        require(kind in {"seed", "completed_cycle", "isolated_capture", "cycle_settlement"},
                f"unexpected record {kind}")
        require(kind != "seed" or index == 1, "duplicate seed")
        require(row["measurement_failed"] is False and row["unmeasured_after"] is False
                and row["hard_stopped"] is False, "unhealthy measurement or capped graph cache")
        charged = count(row["charged_after_bytes"])
        require(charged >= high_water, "graph high-water regressed")
        high_water = charged
        if kind == "isolated_capture":
            require(row["capture_delta_attribution"] == "isolated_single_capture"
                    and count(row["settled_count"]) == 1, "capture not isolated")
            largest = max(largest, count(row["isolated_single_capture_delta_bytes"]))
            captures += 1
        elif kind == "cycle_settlement":
            require(count(row["settled_count"]) == 0, "unisolated capture settlement")
        elif kind == "completed_cycle":
            require(all(count(row[key]) == 0 for key in (
                "event_pending_cycles", "pending_count_after", "pending_bytes_after")),
                "incomplete cycle")
            counters = row["counters_delta"]
            require(all(count(counters[key]) == 0 for key in COUNTERS),
                    "census includes discarded/donor/capped graph work")
            previous_captures += count(counters["captures"])
            require(previous_captures == captures, "missing isolated capture observations")
            step_growth = max(step_growth, charged - count(row["charged_before_bytes"]))
            phases.add(row["phase"])
            phase_order.append(row["phase"])
    require(phases and captures and captures == previous_captures and largest and high_water,
            "no positive completed physical working-set observation")
    stats = summary["stats"]
    require(count(stats["records_emitted"]) == len(records) - 1, "truncated session")
    require(not stats["any_unisolated_capture"] and
            count(stats["multi_capture_refused_settlements"]) == 0,
            "summary reports capture attribution failure")
    for observed, key in (
        (captures, "isolated_capture_count"), (largest, "largest_isolated_single_capture_growth_bytes"),
        (high_water, "high_water_charged_bytes"), (step_growth, "max_observed_complete_step_growth_bytes"),
    ):
        require(count(stats[key]) == observed, f"summary differs from raw {key}")
    require(high_water % CHUNK == 0, "graph arena not aligned to 2MiB chunks")
    return {**identity, "layout": layout, "live": summary["live"],
            "phases": sorted(phases), "captures": captures,
            "completed_cycles": len(phase_order),
            "ordered_phase_sha256": hashlib.sha256(json.dumps(phase_order).encode()).hexdigest(),
            "working_set": {"w1": high_water, "step_growth": step_growth,
                            "capture_growth": largest}}


def collect(paths):
    rows = [rank_observation([json.loads(line) for line in path.read_text().splitlines()])
            for path in paths]
    require(rows and len(rows) <= 2, "expected one or two rank files")
    first = rows[0]
    require(count(first["layout"]["gpus"]) == len(rows), "incomplete rank set")
    require(sorted(count(row["rank"]) for row in rows) == list(range(len(rows))),
            "duplicate or missing rank")
    require(len({row["device_uuid"] for row in rows}) == len(rows), "duplicate physical device")
    require(all(row["session_id"] == first["session_id"] and row["layout"] == first["layout"]
                and row["live"] == first["live"] and row["ordered_phase_sha256"] == first["ordered_phase_sha256"]
                for row in rows), "ranks differ in session, shape, mode or phase coverage")
    return {"status": "observed_not_qualified",
            "note": "requires external full workload and warm replay evidence, both reachable modes",
            "ranks": sorted(rows, key=lambda row: row["rank"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rank_jsonl", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        report = collect(args.rank_jsonl)
    except (ValueError, OSError, KeyError, TypeError) as error:
        print(json.dumps({"status": "reject", "reason": str(error)}))
        return 1
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
