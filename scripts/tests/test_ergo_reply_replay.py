#!/usr/bin/env python3
"""Unit tests for scripts/bench/ergo-reply-replay.py (RFC #574 Step 0B fleet runner)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/bench/ergo-reply-replay.py"

spec = importlib.util.spec_from_file_location("ergo_reply_replay_runner", SCRIPT_PATH)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


class ErgoReplyReplayRunnerTests(unittest.TestCase):
    def test_required_hardware_locks_canonical_order(self) -> None:
        self.assertEqual(
            runner.required_hardware_locks(("moa", "ostrich", "rhea", "dodo", "emu", "kiwi"), 0),
            ["sparks", "gpu0", "rhea", "moa"],
        )
        self.assertEqual(
            runner.required_hardware_locks(("ostrich", "dodo", "emu", "kiwi", "rhea", "moa"), 1),
            ["sparks", "gpu1", "rhea", "moa"],
        )
        with self.assertRaises(ValueError):
            runner.required_hardware_locks(("unknown-spark",), 0)
        with self.assertRaises(ValueError):
            runner.required_hardware_locks(("ostrich",), 2)

    def test_enclosing_lease_check_fails_closed(self) -> None:
        required = ["sparks", "gpu0", "rhea", "moa"]
        runner.check_enclosing_lease(required, {"PEERSWARM_LOCKS_HELD": "sparks,gpu0,rhea,moa"})
        runner.check_enclosing_lease(required, {"CUTEAFD_HW_LOCKS_HELD": "sparks,gpu0,rhea,moa"})
        with self.assertRaises(RuntimeError) as ctx:
            runner.check_enclosing_lease(required, {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"})
        self.assertIn("rhea", str(ctx.exception))
        self.assertIn("moa", str(ctx.exception))

    def test_dry_run_fleet_plan_covers_all_six_sparks_and_zero_copy_servers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            proc = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--dry-run",
                    "--coordinator-bin",
                    "/opt/test/x86/ergo-reply-replay",
                    "--coordinator-native-lib",
                    "/opt/test/x86/libcuteafd_native.so",
                    "--spark-bin",
                    "/opt/test/arm64/ergo-reply-replay",
                    "--spark-native-lib",
                    "/opt/test/arm64/libcuteafd_native.so",
                    "--output-dir",
                    tmp,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            plan = json.loads(proc.stdout)
            self.assertEqual(plan["mode"], "roce")
            self.assertEqual(plan["required_locks"], ["sparks", "gpu0", "rhea", "moa"])
            self.assertEqual(plan["intakes"], ["host", "gpu", "pinned-h2d"])
            self.assertEqual(plan["layers"], 63)
            self.assertEqual(plan["tokens"], 8192)
            self.assertEqual(plan["unit_rows"], 2752)
            self.assertEqual(plan["waves_in_flight"], 3)
            self.assertEqual(plan["ring_depth"], 4)
            self.assertEqual(plan["threshold_gb_s"], 26.0)
            self.assertEqual(len(plan["targets"]), 6)
            expected_ips = [f"10.55.0.{i}" for i in range(1, 7)]
            self.assertEqual([t["fabric_ip"] for t in plan["targets"]], expected_ips)
            for host, cmd in plan["spark_commands"].items():
                joined = " ".join(cmd)
                self.assertIn("--server-mode zero-copy", joined, host)
                self.assertIn("--world 6", joined, host)
                self.assertIn("--format i8", joined, host)
            for host, cleanup in plan["spark_cleanup_commands"].items():
                joined = " ".join(cleanup)
                self.assertIn("CUTEAFD_ERGO_REPLAY_SESSION", joined, host)
                self.assertNotIn("pkill", joined, host)
            for intake in ("host", "gpu", "pinned-h2d"):
                coord = plan["coordinator_commands"][intake]
                self.assertIn("--intake", coord)
                self.assertIn(intake, coord)
                self.assertIn(
                    "10.55.0.1:19891,10.55.0.2:19892,10.55.0.3:19893,"
                    "10.55.0.4:19894,10.55.0.5:19895,10.55.0.6:19896",
                    coord,
                )

    def test_render_markdown_report_summarizes_verdicts(self) -> None:
        args = runner.build_parser().parse_args(
            ["--mock-loopback", "--output-dir", "/tmp/unused"]
        )
        plan = runner.build_fleet_plan(args, "test-sess")
        md = runner.render_markdown_report(
            plan,
            {
                "host": {
                    "summary_verdict": {
                        "wall_seconds": 5.1,
                        "reply_ingest_gb_s": 41.66,
                        "total_wire_gb_s": 46.87,
                        "implied_wire_ceiling_tok_s": 1606.0,
                        "verdict": "PASS_PROCEED_PHASE_1A",
                        "reason": "PASS: 41.66 GB/s > 26.00 GB/s",
                    }
                },
                "gpu": {
                    "summary_verdict": {
                        "wall_seconds": 11.2,
                        "reply_ingest_gb_s": 18.97,
                        "total_wire_gb_s": 21.34,
                        "implied_wire_ceiling_tok_s": 731.0,
                        "verdict": "STOP_REPLAN_WIRE_CODECS",
                        "reason": "STOP: 18.97 GB/s <= 26.00 GB/s",
                    }
                },
            },
        )
        self.assertIn("PASS_PROCEED_PHASE_1A", md)
        self.assertIn("STOP_REPLAN_WIRE_CODECS", md)
        self.assertIn("41.66", md)
        self.assertIn("18.97", md)


if __name__ == "__main__":
    unittest.main()
