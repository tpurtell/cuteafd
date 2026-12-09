#!/usr/bin/env python3
"""Capture container entry point: ``driver.py --plan /capture/plan.json --window <id>``.

One process captures one window (GPU memory and upstream patches never outlive it). The family driver
named by the plan is a sibling module of this file; nothing outside this directory is imported from us.
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import sys
import traceback

FAMILIES = ("vllm_ling3",)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--window", required=True)
    parser.add_argument("--work", type=Path, default=Path("/tmp/capture-work"))
    a = parser.parse_args(argv)
    plan = json.loads(a.plan.read_text())
    if plan["family"] not in FAMILIES:
        raise SystemExit(f"unknown capture family {plan['family']!r}")
    windows = {window["id"]: window for window in plan["windows"]}
    if a.window not in windows:
        raise SystemExit(f"unknown window {a.window!r}; plan has {sorted(windows)}")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    family = importlib.import_module(plan["family"])
    out = a.plan.resolve().parent
    a.work.mkdir(parents=True, exist_ok=True)
    try:
        manifest = family.run(plan, windows[a.window], out, a.work)
    except BaseException:
        (out / "windows").mkdir(exist_ok=True)
        (out / "windows" / f"{a.window}.error.txt").write_text(traceback.format_exc())
        raise
    print(json.dumps({"window": a.window, "probes": {k: v["tensors"] for k, v in manifest["probes"].items()}}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
