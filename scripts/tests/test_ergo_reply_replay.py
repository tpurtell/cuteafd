#!/usr/bin/env python3
"""Unit tests for scripts/bench/ergo-reply-replay.py (RFC #574 Step 0B fleet runner)."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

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
                    "byte_accounting": "observed_payload_len",
                    "gate_eligible": True,
                    "summary_verdict": {
                        "wall_seconds": 5.1,
                        "reply_ingest_gb_s": 41.66,
                        "total_wire_gb_s": 46.87,
                        "implied_wire_ceiling_tok_s": 1606.0,
                        "verdict": "PASS_PROCEED_PHASE_1A",
                        "reason": "PASS: 41.66 GB/s > 26.00 GB/s",
                    },
                },
                "gpu": {
                    "byte_accounting": "plan_derived_landed_mask",
                    "byte_accounting_note": "WaveReceipt exposes only landed_mask",
                    "gate_eligible": True,
                    "summary_verdict": {
                        "wall_seconds": 11.2,
                        "reply_ingest_gb_s": 18.97,
                        "total_wire_gb_s": 21.34,
                        "implied_wire_ceiling_tok_s": 731.0,
                        "verdict": "STOP_REPLAN_WIRE_CODECS",
                        "reason": "STOP: 18.97 GB/s <= 26.00 GB/s",
                    },
                },
            },
        )
        self.assertIn("PASS_PROCEED_PHASE_1A", md)
        self.assertIn("STOP_REPLAN_WIRE_CODECS", md)
        self.assertIn("observed_payload_len", md)
        self.assertIn("plan_derived_landed_mask", md)
        self.assertIn("Overall Verdict", md)
        self.assertIn("41.66", md)
        self.assertIn("18.97", md)

    def test_lease_command_round_trips_all_cli_parameters(self) -> None:
        argv = [
            "--hosts",
            "ostrich,dodo,rhea",
            "--peer-ips",
            "10.55.0.11,10.55.0.12,10.55.0.15",
            "--base-port",
            "21000",
            "--device",
            "1",
            "--intakes",
            "gpu,pinned-h2d",
            "--format",
            "fp8",
            "--layers",
            "32",
            "--tokens",
            "4096",
            "--unit-rows",
            "2048",
            "--uniform-unit-rows",
            "--waves-in-flight",
            "2",
            "--ring-depth",
            "3",
            "--warmup-waves",
            "4",
            "--repeats",
            "3",
            "--threshold-gb-s",
            "31.5",
            "--timeout-secs",
            "95",
            "--max-run-seconds",
            "900",
            "--no-egress",
            "--allow-stop-exit-0",
            "--coordinator-bin",
            "/opt/bin/x86/ergo-reply-replay",
            "--coordinator-native-lib",
            "/opt/lib/x86/libcuteafd_native.so",
            "--spark-bin",
            "/opt/bin/arm64/ergo-reply-replay",
            "--spark-native-lib",
            "/opt/lib/arm64/libcuteafd_native.so",
            "--spark-image",
            "cuteafd-spark:test",
            "--output-dir",
            "/tmp/ergo-roundtrip",
        ]
        args = runner.build_parser().parse_args(argv)
        plan = runner.build_fleet_plan(args, "roundtrip-sess")

        sep = plan.lease_command.index("--")
        self.assertEqual(
            plan.lease_command[:sep],
            [
                "peerswarm",
                "resource",
                "exec",
                "--locks",
                "sparks,gpu1,rhea",
                "--max-run",
                "900",
            ],
        )
        self.assertEqual(
            plan.lease_command[sep + 1 : sep + 3],
            ["python3", "scripts/bench/ergo-reply-replay.py"],
        )
        forwarded_argv = plan.lease_command[sep + 3 :]
        reparsed = runner.build_parser().parse_args(forwarded_argv)
        rebuilt = runner.build_fleet_plan(reparsed, "roundtrip-sess")

        for field in (
            "hosts",
            "peer_ips",
            "base_port",
            "device",
            "intakes",
            "format",
            "layers",
            "tokens",
            "unit_rows",
            "uniform_unit_rows",
            "waves_in_flight",
            "ring_depth",
            "warmup_waves",
            "repeats",
            "threshold_gb_s",
            "timeout_secs",
            "max_run_seconds",
            "no_egress",
            "allow_stop_exit_0",
            "coordinator_bin",
            "coordinator_native_lib",
            "spark_bin",
            "spark_native_lib",
            "spark_image",
            "output_dir",
        ):
            self.assertEqual(getattr(reparsed, field), getattr(args, field), field)
        self.assertEqual(rebuilt, plan)

    def test_resolve_targets_rejects_unknown_hosts_and_leading_dash(self) -> None:
        for bad_hosts in (
            "-oProxyCommand=id",
            "ostrich,-dodo",
            "unknown-spark",
            "ostrich,ostrich",
            "",
        ):
            with self.assertRaises(ValueError, msg=f"expected rejection for `{bad_hosts}`"):
                runner.resolve_targets(bad_hosts, None, 19891, "sess")
        with self.assertRaises(ValueError):
            runner.resolve_targets("ostrich", "-10.55.0.1", 19891, "sess")

    def _run_mocked_sweep(
        self,
        tmp: str,
        intake_payloads: dict[str, dict],
        extra_args: list[str] | None = None,
        timeout_cleanup_host: str | None = None,
    ) -> tuple[int, list[str], list[tuple[list[str], int | None]], str]:
        executed_intakes: list[str] = []
        cleanup_calls: list[tuple[list[str], int | None]] = []

        class FakeProc:
            def __init__(self) -> None:
                self.returncode = None
                self.waited = False

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.waited = True
                self.returncode = 0
                return 0

            def kill(self):
                self.returncode = -9

        fake_procs: list[FakeProc] = []

        def fake_popen(*_args, **_kwargs):
            p = FakeProc()
            fake_procs.append(p)
            return p

        def fake_run(cmd, *args, **kwargs):
            if cmd and cmd[0] == "ssh":
                timeout = kwargs.get("timeout")
                cleanup_calls.append((cmd, timeout))
                if timeout_cleanup_host and timeout_cleanup_host in cmd:
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout or 30)
                return subprocess.CompletedProcess(cmd, 0)
            intake = cmd[cmd.index("--intake") + 1]
            json_out = Path(cmd[cmd.index("--json-out") + 1])
            executed_intakes.append(intake)
            json_out.write_text(json.dumps(intake_payloads[intake]), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)

        argv = [
            "--hosts",
            "ostrich,dodo",
            "--intakes",
            ",".join(intake_payloads.keys()),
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
            *(extra_args or []),
        ]
        stderr_buf = io.StringIO()
        stdout_buf = io.StringIO()
        with (
            mock.patch.dict(runner.os.environ, {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"}),
            mock.patch.object(runner.subprocess, "Popen", side_effect=fake_popen),
            mock.patch.object(runner, "wait_for_spark_listener", return_value=None),
            mock.patch.object(runner.subprocess, "run", side_effect=fake_run),
            mock.patch.object(sys, "stderr", stderr_buf),
            mock.patch.object(sys, "stdout", stdout_buf),
        ):
            rc = runner.main(argv)
        self.assertTrue(all(p.waited for p in fake_procs))
        return rc, executed_intakes, cleanup_calls, stderr_buf.getvalue()

    def _make_intake_report(
        self,
        gb_s: float,
        verdict: str,
        byte_accounting: str = "observed_payload_len",
        gate_eligible: bool = True,
    ) -> dict:
        return {
            "byte_accounting": byte_accounting,
            "gate_eligible": gate_eligible,
            "summary_verdict": {
                "wall_seconds": 212.45 / gb_s,
                "reply_ingest_gb_s": gb_s,
                "total_wire_gb_s": gb_s * 1.125,
                "implied_wire_ceiling_tok_s": 8192.0 / (212.45 / gb_s),
                "verdict": verdict,
                "reason": f"{verdict}: {gb_s:.2f} GB/s",
            },
        }

    def test_multi_intake_sweep_runs_all_modes_and_passes_when_best_clears_gate(self) -> None:
        # `gpu` runs FIRST and fails <= 26 GB/s, but sweep MUST NOT abort before `host` runs.
        payloads = {
            "gpu": self._make_intake_report(
                18.97, "STOP_REPLAN_WIRE_CODECS", byte_accounting="plan_derived_landed_mask"
            ),
            "host": self._make_intake_report(41.66, "PASS_PROCEED_PHASE_1A"),
            "pinned-h2d": self._make_intake_report(32.10, "PASS_PROCEED_PHASE_1A"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, cleanup_calls, _stderr = self._run_mocked_sweep(tmp, payloads)
            self.assertEqual(rc, 0)
            self.assertEqual(executed, ["gpu", "host", "pinned-h2d"])
            self.assertEqual(len(cleanup_calls), 2)
            for _cmd, timeout in cleanup_calls:
                self.assertEqual(timeout, 30)
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], "PASS_PROCEED_PHASE_1A")
            self.assertEqual(results["overall_verdict"]["best_intake"], "host")
            self.assertEqual(results["overall_verdict"]["passing_intakes"], ["host", "pinned-h2d"])
            self.assertEqual(results["overall_verdict"]["failing_intakes"], ["gpu"])
            report_md = (Path(tmp) / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("plan_derived_landed_mask", report_md)
            self.assertTrue((Path(tmp) / "SHA256SUMS").is_file())

    def test_multi_intake_sweep_exits_3_on_overall_stop_and_honors_allow_stop_flag(self) -> None:
        payloads = {
            "gpu": self._make_intake_report(
                18.97, "STOP_REPLAN_WIRE_CODECS", byte_accounting="plan_derived_landed_mask"
            ),
            "host": self._make_intake_report(24.50, "STOP_REPLAN_WIRE_CODECS"),
        }
        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, _cleanups, _stderr = self._run_mocked_sweep(tmp, payloads)
            self.assertEqual(rc, 3)
            self.assertEqual(executed, ["gpu", "host"])
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], "STOP_REPLAN_WIRE_CODECS")
            self.assertEqual(results["overall_verdict"]["best_intake"], "host")
            self.assertTrue((Path(tmp) / "REPORT.md").is_file())

        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, _cleanups, _stderr = self._run_mocked_sweep(
                tmp, payloads, extra_args=["--allow-stop-exit-0"]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(executed, ["gpu", "host"])
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], "STOP_REPLAN_WIRE_CODECS")

        # Diagnostic-only (gate_eligible=False) intake must NOT pass the overall gate.
        diag_payloads = {
            "host": self._make_intake_report(45.0, "PASS_PROCEED_PHASE_1A", gate_eligible=False),
        }
        with tempfile.TemporaryDirectory() as tmp:
            rc, _executed, _cleanups, _stderr = self._run_mocked_sweep(tmp, diag_payloads)
            self.assertEqual(rc, 3)

    def test_remote_cleanup_timeout_warns_and_continues_remaining_hosts(self) -> None:
        payloads = {"host": self._make_intake_report(40.0, "PASS_PROCEED_PHASE_1A")}
        with tempfile.TemporaryDirectory() as tmp:
            rc, _executed, cleanup_calls, stderr = self._run_mocked_sweep(
                tmp, payloads, timeout_cleanup_host="ostrich"
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(cleanup_calls), 2)
            for _cmd, timeout in cleanup_calls:
                self.assertEqual(timeout, 30)
            self.assertIn("warning: remote cleanup timed out after 30s on ostrich", stderr)


if __name__ == "__main__":
    unittest.main()
