#!/usr/bin/env python3
"""Summarize Spark L1 export-cache telemetry on floated release builds (#1719 RFC §3.1)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize_stats(
    stats_path: Path,
    *,
    seed_host: str,
    release_hosts: list[str],
    release_version: str,
    engine_commit: str,
    sparkinfer_commit: str,
) -> dict:
    invocation = {
        "hit": 0,
        "miss": 0,
        "bypassed": 0,
        "hit_seconds": 0.0,
        "miss_seconds": 0.0,
        "bypassed_seconds": 0.0,
    }
    program = {
        "hit": 0,
        "miss": 0,
        "uncacheable": 0,
        "unidentified": 0,
    }
    miss_diffs: dict[str, int] = {}

    for line in stats_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        kind = event.get("event")
        if kind == "programs":
            for src_key, dst_key in (
                ("hits", "hit"),
                ("misses", "miss"),
                ("uncacheable", "uncacheable"),
                ("unidentified", "unidentified"),
            ):
                program[dst_key] += int(event.get(src_key, 0))
            if event.get("top_diff"):
                diff = str(event["top_diff"])
                miss_diffs[diff] = miss_diffs.get(diff, 0) + 1
        elif event.get("layer") == "invocation" and kind in ("hit", "miss", "bypassed"):
            invocation[kind] += 1
            invocation[f"{kind}_seconds"] += float(event.get("seconds", 0.0))
            if kind == "miss" and event.get("first_diff"):
                diff = str(event["first_diff"])
                miss_diffs[diff] = miss_diffs.get(diff, 0) + 1

    for key in ("hit_seconds", "miss_seconds", "bypassed_seconds"):
        invocation[key] = round(invocation[key], 3)

    top_diffs = [
        {"diff": diff, "count": count}
        for diff, count in sorted(miss_diffs.items(), key=lambda item: (-item[1], item[0]))[:10]
    ]
    floated = bool(release_hosts) and seed_host != release_hosts[0]
    return {
        "schema": 1,
        "seed_host": seed_host,
        "release_build_hosts": release_hosts,
        "floated": floated,
        "release_version": release_version,
        "engine_commit": engine_commit,
        "sparkinfer_commit": sparkinfer_commit,
        "invocation": invocation,
        "program": program,
        "top_miss_diffs": top_diffs,
        "cross_spark_warm_attribution": "unavailable_without_l2_cas",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("summarize")
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--seed-host", required=True)
    p.add_argument("--release-hosts", required=True)
    p.add_argument("--release-version", required=True)
    p.add_argument("--engine-commit", required=True)
    p.add_argument("--sparkinfer-commit", required=True)
    p.add_argument("--output", type=Path)
    args = parser.parse_args()

    hosts = [h for h in args.release_hosts.split(",") if h]
    summary = summarize_stats(
        args.stats,
        seed_host=args.seed_host,
        release_hosts=hosts,
        release_version=args.release_version,
        engine_commit=args.engine_commit,
        sparkinfer_commit=args.sparkinfer_commit,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    inv = summary["invocation"]
    prog = summary["program"]
    print(
        f"  spark L1 telemetry: seed={summary['seed_host']} "
        f"floated={str(summary['floated']).lower()} "
        f"invocation(hit={inv['hit']}, miss={inv['miss']}, bypassed={inv['bypassed']}, "
        f"miss_seconds={inv['miss_seconds']:.1f}s) "
        f"program(hit={prog['hit']}, miss={prog['miss']}, "
        f"uncacheable={prog['uncacheable']}, unidentified={prog['unidentified']}) "
        "cross_spark_warm=unavailable_without_l2_cas"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
