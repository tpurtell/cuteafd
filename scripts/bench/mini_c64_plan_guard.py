"""Offline pool-forecast gate for the Mini text-only C64 qualification (#526).

Read saved deployment dry-run output. This is not a launch, live admission,
role-identity check, named-owner reconciliation, or served-pool attestation.
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

TARGET = 2 << 20
PHASES = ("Load", "PostTargetKv", "DraftLoad", "Warmup", "Ready", "Growth")
BUDGETS = frozenset(("rtx0", "host"))


@dataclass(frozen=True)
class PoolForecast:
    mode: str
    requested_tokens: int
    resolved_tokens: int
    minimum_phase_margin_bytes: int


def extract_deployment(stdout: str) -> dict[str, Any]:
    """Require one deployment object in saved stock launcher stdout/JSON."""
    found = []
    decoder = json.JSONDecoder()
    consumed = 0
    for match in re.finditer(r"(?m)^[ \t]*\{", stdout):
        if match.start() < consumed:
            continue
        try:
            candidate, consumed = decoder.raw_decode(stdout, match.end() - 1)
        except ValueError:
            continue
        if isinstance(candidate, dict) and {"spark_roles", "memory_layout", "report"} <= candidate.keys():
            found.append(candidate)
    if len(found) != 1:
        raise ValueError("missing or ambiguous deployment in saved plan")
    return found[0]


def require(condition: bool, message: str) -> None:
    # Unlike assert, admission checks must also run with Python -O.
    if not condition:
        raise ValueError(message)


def uint(value: Any, label: str) -> int:
    require(type(value) is int and 0 <= value < 2**64, f"invalid {label}")
    return value


def guard(deployment: dict[str, Any]) -> PoolForecast:
    """Check the recorded Mini C64 plan forecast; malformed fields refuse."""
    try:
        report = deployment["report"]
        require(uint(deployment["version"], "deployment version") == 1, "unsupported deployment version")
        require(
            deployment["family"] == report["family"] == "inkling2_mini"
            and uint(deployment["rtx_gpus"], "RTX count") == 1
            and uint(deployment["spark_ranks"], "Spark count") == 0
            and deployment["spark_roles"] == [],
            "expected Mini 1RTX/0Spark plan",
        )
        require(
            deployment["executable"] is True and deployment["wip_launchable"] is True
            and report["fits"] is True and report["placement_supported"] is True,
            "plan is not executable and fitting",
        )
        require(
            uint(deployment["decode_rows"], "decode rows") == 64
            and deployment["speculator"] == "dflash2"
            and report["vision"] == report["audio"] == "off"
            and uint(report["onboard_layers"], "onboard layers") == 24,
            "unexpected Mini C64 text-only plan settings",
        )
        require(
            report["missing_shards"] == report["unclassified"] == []
            and report["config_error"] is None,
            "checkpoint/report is incomplete",
        )

        # AdmissionArgs is the requested CLI spelling, not the forecast.
        # The launcher serializes auto as 0; this token-count gate does not
        # interpret a separate --kv-pool-size byte-size request.
        admission = deployment["admission"]
        requested = uint(admission["pool_tokens"], "requested pool")
        require(admission["kv_pool_size"] is None, "unexpected byte-size pool request")
        require(requested == 0 or requested >= TARGET, "fixed requested pool below target")

        layout_pool = uint(deployment["memory_layout"]["pool_tokens"], "layout pool")
        placement_pool = uint(deployment["estimated_placement"]["pool_tokens"], "placement pool")
        report_pool = uint(report["memory_layout"]["pool_tokens"], "report pool")
        require(layout_pool == placement_pool == report_pool, "inconsistent resolved pool")
        require(layout_pool >= TARGET, "resolved pool below target")

        ledger = report["phase_ledger"]
        policy = ledger["pool_policy"]
        require(uint(policy["target"], "pool target") == TARGET, "changed pool target")
        unit = uint(policy["unit_rows"], "pool unit rows")
        require(unit > 0 and layout_pool % unit == 0, "unaligned resolved pool")
        if requested == 0:
            require(
                policy["raw_requested"] is None and policy["requested"] is None,
                "auto request disagrees with resolved policy",
            )
        else:
            # PoolPolicy aligns a legal fixed token request upward by unit
            # rows, and requires that exact aligned request, not a shrink.
            aligned = ((requested + unit - 1) // unit) * unit
            require(
                uint(policy["raw_requested"], "raw fixed pool") == requested
                and uint(policy["requested"], "aligned fixed pool") == aligned
                and layout_pool == aligned,
                "fixed request disagrees with resolved policy",
            )

        budget_ids = [budget["id"] for budget in ledger["budgets"]]
        require(
            len(budget_ids) == len(BUDGETS) and set(budget_ids) == BUDGETS,
            "expected one RTX and combined host budget",
        )
        expected = {(budget, phase) for budget in BUDGETS for phase in PHASES}
        seen = set()
        margins = []
        for row in ledger["phases"]:
            key = (row["budget"], row["phase"])
            require(key in expected and key not in seen, f"unexpected/duplicate phase: {key}")
            seen.add(key)
            available = uint(row["available"], "phase available")
            owned = uint(row["owned"], "phase owned")
            opaque = uint(row["opaque"], "phase opaque")
            margin = available - owned - opaque
            require(margin >= 0, f"negative phase margin: {key}")
            margins.append(margin)
        require(seen == expected, "incomplete phase ledger")
        return PoolForecast("auto" if requested == 0 else "fixed", requested, layout_pool, min(margins))
    except (KeyError, TypeError) as error:
        raise ValueError("missing or malformed deployment evidence") from error


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path, help="saved launcher stdout or deployment JSON")
    args = parser.parse_args()
    try:
        forecast = guard(extract_deployment(args.plan.read_text()))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Mini C64 pool forecast REFUSED: {error}\n")
    print("Mini C64 pool forecast accepted (not live readiness):", json.dumps(asdict(forecast)))


if __name__ == "__main__":
    main()
