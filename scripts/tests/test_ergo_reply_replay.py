#!/usr/bin/env python3
"""Unit tests for scripts/bench/ergo-reply-replay.py (RFC #574 Step 0B fleet runner)."""

from __future__ import annotations

import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts/bench/ergo-reply-replay.py"
RUST_SRC_PATH = REPO_ROOT / "rust/crates/cuteafd-transport/src/bin/ergo-reply-replay.rs"


def _find_rust_replay_binary() -> Path | None:
    candidates: list[Path] = []
    explicit = os.environ.get("ERGO_REPLY_REPLAY_BIN")
    if explicit:
        candidates.append(Path(explicit))
    cargo_target = os.environ.get("CARGO_TARGET_DIR")
    if cargo_target:
        for profile in ("debug", "release"):
            candidates.append(Path(cargo_target) / profile / "ergo-reply-replay")
    for profile in ("debug", "release"):
        candidates.append(REPO_ROOT / "rust/target" / profile / "ergo-reply-replay")
    for path in candidates:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    return None

spec = importlib.util.spec_from_file_location("ergo_reply_replay_runner", SCRIPT_PATH)
assert spec and spec.loader
runner = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = runner
spec.loader.exec_module(runner)


class ErgoReplyReplayRunnerTests(unittest.TestCase):
    def test_required_hardware_locks_canonical_order(self) -> None:
        self.assertEqual(
            runner.required_hardware_locks(("moa", "ostrich", "rhea", "dodo", "emu", "kiwi"), [0]),
            ["sparks", "gpu0", "rhea", "moa"],
        )
        self.assertEqual(
            runner.required_hardware_locks(("ostrich", "dodo", "emu", "kiwi", "rhea", "moa"), [1]),
            ["sparks", "gpu1", "rhea", "moa"],
        )
        # Split landing holds both GPUs, still in canonical order.
        self.assertEqual(
            runner.required_hardware_locks(("ostrich", "dodo", "emu", "kiwi", "rhea", "moa"), [1, 0]),
            ["sparks", "gpu0", "gpu1", "rhea", "moa"],
        )
        with self.assertRaises(ValueError):
            runner.required_hardware_locks(("unknown-spark",), [0])
        with self.assertRaises(ValueError):
            runner.required_hardware_locks(("ostrich",), [2])
        with self.assertRaises(ValueError):
            runner.required_hardware_locks(("ostrich",), [])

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
                        "verdict": runner.VERDICT_PASS,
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
                        "verdict": runner.VERDICT_STOP,
                        "reason": "STOP: 18.97 GB/s <= 26.00 GB/s",
                    },
                },
            },
        )
        self.assertIn("PASS_PROCEED_PHASE1A", md)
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
        intake_payloads: dict[str, dict | Exception],
        extra_args: list[str] | None = None,
        timeout_cleanup_host: str | None = None,
        nonzero_cleanup_hosts: dict[str, tuple[int, str]] | None = None,
        locks_held: str = "sparks,gpu0",
        hosts: str = "ostrich,dodo",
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
                if nonzero_cleanup_hosts:
                    for host, (rc, err_text) in nonzero_cleanup_hosts.items():
                        if host in cmd:
                            return subprocess.CompletedProcess(cmd, rc, stdout="", stderr=err_text)
                return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
            json_out = Path(cmd[cmd.index("--json-out") + 1])
            slug = json_out.name[len("replay-") : -len(".json")]
            intake = next(label for label in intake_payloads if runner.arm_slug(label) == slug)
            executed_intakes.append(intake)
            payload = intake_payloads[intake]
            if isinstance(payload, Exception):
                stderr_fp = kwargs.get("stderr")
                if hasattr(stderr_fp, "write") and getattr(payload, "stderr", None):
                    raw = payload.stderr
                    stderr_fp.write(raw if isinstance(raw, bytes) else str(raw).encode("utf-8"))
                    stderr_fp.flush()
                raise payload
            json_out.write_text(json.dumps(payload), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)

        argv = [
            "--hosts",
            hosts,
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
            mock.patch.dict(runner.os.environ, {"PEERSWARM_LOCKS_HELD": locks_held}),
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
        gate_eligible: bool | None = True,
    ) -> dict:
        rep: dict = {
            "byte_accounting": byte_accounting,
            "summary_verdict": {
                "wall_seconds": 212.45 / gb_s,
                "reply_ingest_gb_s": gb_s,
                "total_wire_gb_s": gb_s * 1.125,
                "implied_wire_ceiling_tok_s": 8192.0 / (212.45 / gb_s),
                "verdict": verdict,
                "reason": f"{verdict}: {gb_s:.2f} GB/s",
            },
        }
        if gate_eligible is not None:
            rep["gate_eligible"] = gate_eligible
        return rep

    def test_parse_arms_devices_and_split_rules(self) -> None:
        arms = runner.parse_arms("gpu@0,gpu@1,gpu@0+1,pinned-h2d,host", default_device=0, world=6)
        self.assertEqual(
            [(a.label, a.intake, a.devices) for a in arms],
            [
                ("gpu@0", "gpu", (0,)),
                ("gpu@1", "gpu", (1,)),
                ("gpu@0+1", "gpu", (0, 1)),
                ("pinned-h2d", "pinned-h2d", (0,)),
                ("host", "host", (0,)),
            ],
        )
        self.assertEqual(arms[2].slug, "gpu-dev0+1")
        self.assertEqual(runner.arm_slug("gpu"), "gpu")
        # Bare intakes follow --device; duplicates collapse; case-insensitive.
        arms = runner.parse_arms("GPU,gpu, host", default_device=1, world=6)
        self.assertEqual([(a.label, a.devices) for a in arms], [("gpu", (1,)), ("host", (1,))])
        self.assertEqual(runner.parse_intakes("gpu@0,gpu@0+1,host"), ["gpu", "host"])
        for bad in (
            "",
            "gpu@",
            "gpu@0+",
            "gpu@a",
            "gpu@2",
            "gpu@0+0",
            "gpu@-1",
            "host@0+1",
            "pinned-h2d@0+1",
            "dma@0",
        ):
            with self.assertRaises(ValueError, msg=f"expected rejection for `{bad}`"):
                runner.parse_arms(bad, default_device=0, world=6)
        with self.assertRaises(ValueError):
            runner.parse_arms("gpu@0+1", default_device=0, world=3)
        with self.assertRaises(ValueError):
            runner.parse_arms("gpu", default_device=2, world=6)

    def test_dry_run_dual_gpu_plan_splits_ranks_and_holds_both_gpus(self) -> None:
        argv = [
            "--intakes",
            "gpu@0,gpu@1,gpu@0+1,pinned-h2d",
            "--repeats",
            "3",
            "--max-run-seconds",
            "300",
            "--coordinator-bin",
            "/opt/test/x86/ergo-reply-replay",
            "--coordinator-native-lib",
            "/opt/test/x86/libcuteafd_native.so",
            "--spark-bin",
            "/opt/test/arm64/ergo-reply-replay",
            "--spark-native-lib",
            "/opt/test/arm64/libcuteafd_native.so",
            "--output-dir",
            "/tmp/ergo-dual",
        ]
        args = runner.build_parser().parse_args(argv)
        plan = runner.build_fleet_plan(args, "dual-sess")
        self.assertEqual(plan.required_locks, ["sparks", "gpu0", "gpu1", "rhea", "moa"])
        self.assertEqual(plan.intakes, ["gpu@0", "gpu@1", "gpu@0+1", "pinned-h2d"])
        self.assertEqual(
            plan.arm_devices,
            {"gpu@0": [0], "gpu@1": [1], "gpu@0+1": [0, 1], "pinned-h2d": [0]},
        )
        # Step 0B plan/wave/ring/warm-up settings stay the defaults on every arm.
        for label, cmd in plan.coordinator_commands.items():
            for flag, value in (
                ("--layers", "63"),
                ("--tokens", "8192"),
                ("--unit-rows", "2752"),
                ("--waves-in-flight", "3"),
                ("--ring-depth", "4"),
                ("--warmup-waves", "6"),
                ("--repeats", "3"),
                ("--format", "i8"),
            ):
                self.assertEqual(cmd[cmd.index(flag) + 1], value, (label, flag))
        split = plan.coordinator_commands["gpu@0+1"]
        self.assertEqual(split[split.index("--intake") + 1], "gpu")
        self.assertEqual(split[split.index("--devices") + 1], "0,1")
        self.assertNotIn("--device", split)
        self.assertEqual(split[split.index("--json-out") + 1], "/tmp/ergo-dual/replay-gpu-dev0+1.json")
        gpu1 = plan.coordinator_commands["gpu@1"]
        self.assertEqual(gpu1[gpu1.index("--device") + 1], "1")
        self.assertNotIn("--devices", gpu1)
        pinned = plan.coordinator_commands["pinned-h2d"]
        self.assertEqual(pinned[pinned.index("--device") + 1], "0")
        # The lease wrapper names both GPUs and forwards the arms verbatim.
        sep = plan.lease_command.index("--")
        self.assertEqual(plan.lease_command[4], "sparks,gpu0,gpu1,rhea,moa")
        reparsed = runner.build_parser().parse_args(plan.lease_command[sep + 3 :])
        self.assertEqual(reparsed.intakes, "gpu@0,gpu@1,gpu@0+1,pinned-h2d")
        self.assertEqual(runner.build_fleet_plan(reparsed, "dual-sess"), plan)
        # A split needs an even rank count.
        odd = runner.build_parser().parse_args([*argv, "--hosts", "ostrich,dodo,emu"])
        with self.assertRaises(ValueError):
            runner.build_fleet_plan(odd, "dual-sess")

    def _make_split_report(self, total_gb_s: float, per_device_gb_s: tuple[float, float]) -> dict:
        rep = self._make_intake_report(
            total_gb_s, runner.VERDICT_PASS, byte_accounting="plan_derived_landed_mask"
        )
        rep["cuda_devices"] = [0, 1]
        rep["rank_landing_devices"] = [0, 0, 0, 1, 1, 1]
        rep["passes"] = [
            {
                "per_device": [
                    {
                        "device": 0,
                        "ranks": [0, 1, 2],
                        "reply_ingest_gb_s": per_device_gb_s[0],
                        "wave_landed_p50_ms": 60.0 + i,
                    },
                    {
                        "device": 1,
                        "ranks": [3, 4, 5],
                        "reply_ingest_gb_s": per_device_gb_s[1],
                        "wave_landed_p50_ms": 61.0 + i,
                    },
                ]
            }
            for i in range(3)
        ]
        return rep

    def test_dual_gpu_sweep_reports_per_gpu_and_reading(self) -> None:
        def payloads(split_total: float) -> dict:
            return {
                "gpu@0": self._make_intake_report(
                    28.88, runner.VERDICT_PASS, byte_accounting="plan_derived_landed_mask"
                ),
                "gpu@1": self._make_intake_report(
                    28.10, runner.VERDICT_PASS, byte_accounting="plan_derived_landed_mask"
                ),
                "gpu@0+1": self._make_split_report(split_total, (split_total / 2, split_total / 2)),
                "pinned-h2d": self._make_intake_report(47.02, runner.VERDICT_PASS),
            }

        cases = ((46.5, "SCALES"), (29.4, "SHARED_CAP"), (38.0, "PARTIAL"))
        for split_total, reading in cases:
            with self.subTest(reading=reading), tempfile.TemporaryDirectory() as tmp:
                rc, executed, _cleanups, _stderr = self._run_mocked_sweep(
                    tmp,
                    payloads(split_total),
                    extra_args=["--repeats", "3"],
                    locks_held="sparks,gpu0,gpu1,rhea,moa",
                    hosts="ostrich,dodo,emu,kiwi,rhea,moa",
                )
                self.assertEqual(rc, 0)
                self.assertEqual(executed, ["gpu@0", "gpu@1", "gpu@0+1", "pinned-h2d"])
                results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
                scaling = results["dual_gpu_scaling"]
                self.assertEqual(scaling["reading"], reading)
                self.assertEqual(scaling["split_arm"], "gpu@0+1")
                self.assertEqual(scaling["split_devices"], [0, 1])
                self.assertEqual(scaling["best_single_gpu_arm"], "gpu@0")
                self.assertEqual(scaling["control_arm"], "pinned-h2d")
                self.assertAlmostEqual(scaling["split_vs_single"], split_total / 28.88)
                self.assertEqual(
                    [(d["device"], d["ranks"]) for d in scaling["split_per_device"]],
                    [(0, [0, 1, 2]), (1, [3, 4, 5])],
                )
                self.assertAlmostEqual(scaling["split_per_device"][1]["wave_landed_p50_ms"], 62.0)
                self.assertEqual(
                    results["plan"]["required_locks"], ["sparks", "gpu0", "gpu1", "rhea", "moa"]
                )
                report_md = (Path(tmp) / "REPORT.md").read_text(encoding="utf-8")
                self.assertIn("## Dual-GPU Split Landing (#574)", report_md)
                self.assertIn(f"`{reading}`", report_md)
                self.assertIn("| `gpu@0+1` | 0+1 |", report_md)
                self.assertIn("per GPU: GPU0 (ranks [0, 1, 2])", report_md)
                sums = (Path(tmp) / "SHA256SUMS").read_text(encoding="utf-8")
                self.assertIn("coordinator-gpu-dev0+1.log", sums)

        # Split arm without the single-GPU and control arms cannot be read.
        with tempfile.TemporaryDirectory() as tmp:
            rc, _executed, _cleanups, _stderr = self._run_mocked_sweep(
                tmp,
                {"gpu@0+1": self._make_split_report(40.0, (20.0, 20.0))},
                locks_held="sparks,gpu0,gpu1",
            )
            self.assertEqual(rc, 0)
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["dual_gpu_scaling"]["reading"], "INCOMPLETE")

        # Missing gpu1 lease fails closed before any Spark starts.
        with tempfile.TemporaryDirectory() as tmp, self.assertRaises(RuntimeError):
            self._run_mocked_sweep(tmp, {"gpu@0+1": self._make_split_report(40.0, (20.0, 20.0))})

    def test_dual_gpu_reading_absent_without_split_or_when_split_failed(self) -> None:
        args = runner.build_parser().parse_args(
            [
                "--intakes",
                "gpu@0,gpu@0+1",
                "--coordinator-bin",
                "/x/bin",
                "--coordinator-native-lib",
                "/x/lib.so",
                "--spark-bin",
                "/a/bin",
                "--spark-native-lib",
                "/a/lib.so",
                "--output-dir",
                "/tmp/unused",
            ]
        )
        plan = runner.build_fleet_plan(args, "s")
        single = self._make_intake_report(28.88, runner.VERDICT_PASS)
        self.assertIsNone(runner.evaluate_dual_gpu_scaling(plan, {"gpu@0": single}))
        failed = runner.make_failed_intake_report("gpu@0+1", 1, "", "exit code 1", 26.0)
        self.assertIsNone(
            runner.evaluate_dual_gpu_scaling(plan, {"gpu@0": single, "gpu@0+1": failed})
        )
        md = runner.render_markdown_report(plan, {"gpu@0": single, "gpu@0+1": failed})
        self.assertIn("| `gpu@0+1` | 0+1 | — | **FAILED** |", md)
        self.assertNotIn("Dual-GPU Split Landing", md)

    def test_rust_binary_dry_run_reports_split_landing(self) -> None:
        bin_path = _find_rust_replay_binary()
        if bin_path is None:
            self.skipTest(
                "ergo-reply-replay Rust binary not built; set ERGO_REPLY_REPLAY_BIN or CARGO_TARGET_DIR"
            )
        proc = subprocess.run(
            [str(bin_path), "dry-run", "--devices", "0,1"],
            capture_output=True,
            text=True,
            check=True,
        )
        split = json.loads(proc.stdout)["split_landing"]
        self.assertEqual(split["rank_landing_devices"], [0, 0, 0, 1, 1, 1])
        self.assertEqual([d["ranks"] for d in split["per_device"]], [[0, 1, 2], [3, 4, 5]])
        bad = subprocess.run(
            [
                str(bin_path),
                "client",
                "--peers",
                "127.0.0.1:1,127.0.0.1:2",
                "--intake",
                "host",
                "--devices",
                "0,1",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad.returncode, 0)
        self.assertIn("--intake gpu", bad.stderr)

    def test_verdict_constants_and_legacy_typo_rejected(self) -> None:
        self.assertEqual(runner.VERDICT_PASS, "PASS_PROCEED_PHASE1A")
        self.assertEqual(runner.VERDICT_STOP, "STOP_REPLAN_WIRE_CODECS")
        rust_src = RUST_SRC_PATH.read_text(encoding="utf-8")
        self.assertIn('#[serde(rename_all = "SCREAMING_SNAKE_CASE")]', rust_src)
        self.assertIn("PassProceedPhase1a,", rust_src)
        self.assertIn("StopReplanWireCodecs,", rust_src)

        args = runner.build_parser().parse_args(["--mock-loopback", "--output-dir", "/tmp/unused"])
        plan = runner.build_fleet_plan(args, "verdict-check")
        # Regression: legacy typo `PASS_PROCEED_PHASE_1A` (extra underscore) must NOT pass.
        typo_overall = runner.evaluate_overall_verdict(
            plan,
            {"host": self._make_intake_report(47.02, "PASS_PROCEED_PHASE_1A")},
        )
        self.assertEqual(typo_overall["verdict"], runner.VERDICT_STOP)
        # Exact Rust serialized string `PASS_PROCEED_PHASE1A` passes.
        exact_overall = runner.evaluate_overall_verdict(
            plan,
            {"host": self._make_intake_report(47.02, "PASS_PROCEED_PHASE1A")},
        )
        self.assertEqual(exact_overall["verdict"], runner.VERDICT_PASS)
        self.assertEqual(exact_overall["best_intake"], "host")

    def test_rust_binary_loopback_and_dry_run_verdict_parity(self) -> None:
        bin_path = _find_rust_replay_binary()
        if bin_path is None:
            self.skipTest(
                "ergo-reply-replay Rust binary not built; set ERGO_REPLY_REPLAY_BIN or CARGO_TARGET_DIR"
            )

        # 1) `dry-run` gate verdict constants match Python runner constants verbatim.
        dry_proc = subprocess.run(
            [str(bin_path), "dry-run"],
            capture_output=True,
            text=True,
            check=True,
        )
        dry_json = json.loads(dry_proc.stdout)
        self.assertEqual(dry_json["gate"]["verdicts"]["pass"], runner.VERDICT_PASS)
        self.assertEqual(dry_json["gate"]["verdicts"]["stop"], runner.VERDICT_STOP)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # 2) Real Rust `loopback-test` PASS string matches `runner.VERDICT_PASS`.
            pass_json = tmp_path / "loopback-pass.json"
            subprocess.run(
                [
                    str(bin_path),
                    "loopback-test",
                    "--layers",
                    "1",
                    "--tokens",
                    "8",
                    "--unit-rows",
                    "8",
                    "--warmup-waves",
                    "0",
                    "--threshold-gb-s",
                    "0.000001",
                    "--json-out",
                    str(pass_json),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            pass_rep = json.loads(pass_json.read_text(encoding="utf-8"))
            self.assertEqual(pass_rep["summary_verdict"]["verdict"], runner.VERDICT_PASS)
            self.assertFalse(pass_rep["gate_eligible"])

            # Feeding the actual Rust JSON (with gate_eligible=True) into Python's evaluator MUST pass.
            eligible_rep = dict(pass_rep)
            eligible_rep["gate_eligible"] = True
            args = runner.build_parser().parse_args(
                ["--mock-loopback", "--threshold-gb-s", "0.000001", "--output-dir", tmp]
            )
            plan = runner.build_fleet_plan(args, "parity-pass")
            overall = runner.evaluate_overall_verdict(plan, {"host": eligible_rep})
            self.assertEqual(overall["verdict"], runner.VERDICT_PASS)
            self.assertEqual(overall["passing_intakes"], ["host"])

            # 3) Real Rust `loopback-test` STOP string matches `runner.VERDICT_STOP`.
            stop_json = tmp_path / "loopback-stop.json"
            subprocess.run(
                [
                    str(bin_path),
                    "loopback-test",
                    "--layers",
                    "1",
                    "--tokens",
                    "8",
                    "--unit-rows",
                    "8",
                    "--warmup-waves",
                    "0",
                    "--threshold-gb-s",
                    "1000000",
                    "--json-out",
                    str(stop_json),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )
            stop_rep = json.loads(stop_json.read_text(encoding="utf-8"))
            self.assertEqual(stop_rep["summary_verdict"]["verdict"], runner.VERDICT_STOP)

            # 4) End-to-end `--mock-loopback` invokes real Rust binary and mirrors STOP -> exit 3.
            mock_dir = tmp_path / "mock-run"
            rc = runner.main(
                [
                    "--mock-loopback",
                    "--coordinator-bin",
                    str(bin_path),
                    "--mock-layers",
                    "1",
                    "--mock-tokens",
                    "8",
                    "--mock-unit-rows",
                    "8",
                    "--threshold-gb-s",
                    "0.000001",
                    "--output-dir",
                    str(mock_dir),
                ]
            )
            # `loopback-test` is diagnostic-only (`verify_pattern=true` => `gate_eligible=false`) -> exit 3.
            self.assertEqual(rc, 3)
            loopback_rep = json.loads((mock_dir / "replay-loopback.json").read_text(encoding="utf-8"))
            self.assertEqual(loopback_rep["summary_verdict"]["verdict"], runner.VERDICT_PASS)
            self.assertTrue((mock_dir / "SHA256SUMS").is_file())

            mock_dir_allow = tmp_path / "mock-run-allow"
            rc_allow = runner.main(
                [
                    "--mock-loopback",
                    "--coordinator-bin",
                    str(bin_path),
                    "--mock-layers",
                    "1",
                    "--mock-tokens",
                    "8",
                    "--mock-unit-rows",
                    "8",
                    "--threshold-gb-s",
                    "0.000001",
                    "--allow-stop-exit-0",
                    "--output-dir",
                    str(mock_dir_allow),
                ]
            )
            self.assertEqual(rc_allow, 0)

    def test_multi_intake_sweep_runs_all_modes_and_passes_when_best_clears_gate(self) -> None:
        # `gpu` runs FIRST and fails <= 26 GB/s, but sweep MUST NOT abort before `host` runs.
        payloads = {
            "gpu": self._make_intake_report(
                18.97, runner.VERDICT_STOP, byte_accounting="plan_derived_landed_mask"
            ),
            "host": self._make_intake_report(41.66, runner.VERDICT_PASS),
            "pinned-h2d": self._make_intake_report(32.10, runner.VERDICT_PASS),
        }
        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, cleanup_calls, _stderr = self._run_mocked_sweep(tmp, payloads)
            self.assertEqual(rc, 0)
            self.assertEqual(executed, ["gpu", "host", "pinned-h2d"])
            self.assertEqual(len(cleanup_calls), 2)
            for _cmd, timeout in cleanup_calls:
                self.assertEqual(timeout, 30)
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], runner.VERDICT_PASS)
            self.assertEqual(results["overall_verdict"]["best_intake"], "host")
            self.assertEqual(results["overall_verdict"]["passing_intakes"], ["host", "pinned-h2d"])
            self.assertEqual(results["overall_verdict"]["failing_intakes"], ["gpu"])
            self.assertEqual(results["overall_verdict"]["errored_intakes"], [])
            self.assertEqual(results["cleanup_failures"], [])
            report_md = (Path(tmp) / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("plan_derived_landed_mask", report_md)
            self.assertTrue((Path(tmp) / "SHA256SUMS").is_file())

    def test_multi_intake_sweep_exits_3_on_overall_stop_and_honors_allow_stop_flag(self) -> None:
        payloads = {
            "gpu": self._make_intake_report(
                18.97, runner.VERDICT_STOP, byte_accounting="plan_derived_landed_mask"
            ),
            "host": self._make_intake_report(24.50, runner.VERDICT_STOP),
        }
        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, _cleanups, _stderr = self._run_mocked_sweep(tmp, payloads)
            self.assertEqual(rc, 3)
            self.assertEqual(executed, ["gpu", "host"])
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], runner.VERDICT_STOP)
            self.assertEqual(results["overall_verdict"]["best_intake"], "host")
            self.assertTrue((Path(tmp) / "REPORT.md").is_file())

        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, _cleanups, _stderr = self._run_mocked_sweep(
                tmp, payloads, extra_args=["--allow-stop-exit-0"]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(executed, ["gpu", "host"])
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], runner.VERDICT_STOP)

        # Diagnostic-only (gate_eligible=False) intake must NOT pass the overall gate.
        diag_payloads = {
            "host": self._make_intake_report(45.0, runner.VERDICT_PASS, gate_eligible=False),
        }
        with tempfile.TemporaryDirectory() as tmp:
            rc, _executed, _cleanups, _stderr = self._run_mocked_sweep(tmp, diag_payloads)
            self.assertEqual(rc, 3)

    def test_missing_gate_eligible_fails_closed(self) -> None:
        # Review #1833 [I3]: report omitting `gate_eligible` MUST default to False (fail-closed).
        missing_flag_payloads = {
            "host": self._make_intake_report(47.02, runner.VERDICT_PASS, gate_eligible=None),
        }
        self.assertNotIn("gate_eligible", missing_flag_payloads["host"])
        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, _cleanups, _stderr = self._run_mocked_sweep(tmp, missing_flag_payloads)
            self.assertEqual(rc, 3)
            self.assertEqual(executed, ["host"])
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], runner.VERDICT_STOP)
            self.assertEqual(results["overall_verdict"]["passing_intakes"], [])
            self.assertIn("missing gate_eligible", results["overall_verdict"]["reason"])
            report_md = (Path(tmp) / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("missing gate_eligible", report_md)

    def test_per_intake_called_process_error_isolated_and_artifacts_preserved(self) -> None:
        # Review #1833 [I2]: hard failure in one intake must not abort remaining intakes or skip artifacts.
        gpu_err = subprocess.CalledProcessError(
            returncode=1,
            cmd=["ergo-reply-replay", "client", "--intake", "gpu"],
            stderr="Error: selecting CUDA device 0\nCaused by: CUDA_ERROR_NO_DEVICE\n",
        )
        # Case A: `gpu` crashes, `host` and `pinned-h2d` pass -> artifacts written, overall PASS, exit 0.
        payloads_partial = {
            "gpu": gpu_err,
            "host": self._make_intake_report(47.02, runner.VERDICT_PASS),
            "pinned-h2d": self._make_intake_report(46.87, runner.VERDICT_PASS),
        }
        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, _cleanups, stderr = self._run_mocked_sweep(tmp, payloads_partial)
            self.assertEqual(rc, 0)
            self.assertEqual(executed, ["gpu", "host", "pinned-h2d"])
            self.assertIn("warning: intake `gpu` failed with rc=1", stderr)
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], runner.VERDICT_PASS)
            self.assertEqual(results["overall_verdict"]["best_intake"], "host")
            self.assertEqual(results["overall_verdict"]["passing_intakes"], ["host", "pinned-h2d"])
            self.assertEqual(results["overall_verdict"]["failing_intakes"], ["gpu"])
            self.assertEqual(results["overall_verdict"]["errored_intakes"], ["gpu"])
            self.assertEqual(results["intakes"]["gpu"]["status"], "failed")
            self.assertEqual(results["intakes"]["gpu"]["returncode"], 1)
            self.assertIn("CUDA_ERROR_NO_DEVICE", results["intakes"]["gpu"]["stderr_tail"])
            report_md = (Path(tmp) / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("FAILED (rc=1)", report_md)
            self.assertIn("CUDA_ERROR_NO_DEVICE", report_md)
            self.assertIn("47.02", report_md)
            self.assertTrue((Path(tmp) / "SHA256SUMS").is_file())

        # Case B: `gpu` crashes and `host` misses gate -> fail closed exit 3, both preserved.
        payloads_fail_plus_stop = {
            "gpu": gpu_err,
            "host": self._make_intake_report(24.0, runner.VERDICT_STOP),
        }
        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, _cleanups, _stderr = self._run_mocked_sweep(tmp, payloads_fail_plus_stop)
            self.assertEqual(rc, 3)
            self.assertEqual(executed, ["gpu", "host"])
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], runner.VERDICT_STOP)
            self.assertEqual(results["overall_verdict"]["best_intake"], "host")
            self.assertEqual(results["overall_verdict"]["errored_intakes"], ["gpu"])
            self.assertTrue((Path(tmp) / "REPORT.md").is_file())
            self.assertTrue((Path(tmp) / "SHA256SUMS").is_file())

        # Case C: ALL intakes crash -> fail closed exit 3, artifacts still written, best_intake is None.
        host_err = subprocess.CalledProcessError(
            returncode=2,
            cmd=["ergo-reply-replay", "client", "--intake", "host"],
            stderr="Error: RDMA bootstrap timeout\n",
        )
        payloads_all_fail = {"gpu": gpu_err, "host": host_err}
        with tempfile.TemporaryDirectory() as tmp:
            rc, executed, _cleanups, _stderr = self._run_mocked_sweep(tmp, payloads_all_fail)
            self.assertEqual(rc, 3)
            self.assertEqual(executed, ["gpu", "host"])
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["overall_verdict"]["verdict"], runner.VERDICT_STOP)
            self.assertIsNone(results["overall_verdict"]["best_intake"])
            self.assertEqual(results["overall_verdict"]["errored_intakes"], ["gpu", "host"])
            self.assertTrue((Path(tmp) / "REPORT.md").is_file())
            self.assertTrue((Path(tmp) / "SHA256SUMS").is_file())

    def test_mock_loopback_mirrors_stop_exit_contract(self) -> None:
        # Review #1833 [N1]: `--mock-loopback` mirrors STOP -> exit 3 unless `--allow-stop-exit-0`.
        def run_mock(payload: dict, extra_args: list[str] | None = None) -> int:
            def fake_run(cmd, *_args, **_kwargs):
                json_out = Path(cmd[cmd.index("--json-out") + 1])
                json_out.write_text(json.dumps(payload), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            with tempfile.TemporaryDirectory() as tmp:
                argv = ["--mock-loopback", "--output-dir", tmp, *(extra_args or [])]
                with mock.patch.object(runner.subprocess, "run", side_effect=fake_run):
                    return runner.main(argv)

        stop_rep = self._make_intake_report(20.0, runner.VERDICT_STOP)
        self.assertEqual(run_mock(stop_rep), 3)
        self.assertEqual(run_mock(stop_rep, ["--allow-stop-exit-0"]), 0)

        pass_rep = self._make_intake_report(45.0, runner.VERDICT_PASS, gate_eligible=True)
        self.assertEqual(run_mock(pass_rep), 0)

    def test_wait_for_spark_listener_retains_and_logs_probe_timeout(self) -> None:
        # Review #1833 [N2]: probe timeouts are logged to stderr and retained in RuntimeError.
        target = runner.SparkTarget(
            rank=0,
            host="ostrich",
            fabric_ip="10.55.0.1",
            port=19891,
            container_name="test-c",
            pidfile="/tmp/test-c.pid",
        )
        times = iter([0.0, 0.1, 1.0, 5.0])
        stderr_buf = io.StringIO()
        with (
            mock.patch.object(runner.time, "monotonic", side_effect=lambda: next(times, 99.0)),
            mock.patch.object(runner.time, "sleep", return_value=None),
            mock.patch.object(
                runner.subprocess,
                "run",
                side_effect=subprocess.TimeoutExpired(cmd=["ssh", "ostrich"], timeout=15),
            ),
            mock.patch.object(sys, "stderr", stderr_buf),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                runner.wait_for_spark_listener(target, timeout_secs=2.0)
        self.assertIn("SSH listener probe timed out after 15s", str(ctx.exception))
        self.assertIn("warning: SSH listener probe timed out after 15s", stderr_buf.getvalue())

    def test_remote_cleanup_failures_recorded_in_results_and_report(self) -> None:
        # Review #1833 [N3]: remote cleanup timeouts & non-zero exits are recorded in artifacts.
        payloads = {"host": self._make_intake_report(40.0, runner.VERDICT_PASS)}
        with tempfile.TemporaryDirectory() as tmp:
            rc, _executed, cleanup_calls, stderr = self._run_mocked_sweep(
                tmp,
                payloads,
                timeout_cleanup_host="ostrich",
                nonzero_cleanup_hosts={"dodo": (255, "ssh: connect to host dodo: Connection refused\n")},
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(cleanup_calls), 2)
            for _cmd, timeout in cleanup_calls:
                self.assertEqual(timeout, 30)
            self.assertIn("warning: remote cleanup timed out after 30s on ostrich", stderr)
            self.assertIn("warning: remote cleanup exited with rc=255 on dodo", stderr)
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            failures_by_host = {f["host"]: f for f in results["cleanup_failures"]}
            self.assertEqual(set(failures_by_host.keys()), {"ostrich", "dodo"})
            self.assertEqual(failures_by_host["ostrich"]["kind"], "timeout")
            self.assertEqual(failures_by_host["dodo"]["kind"], "nonzero_exit")
            self.assertEqual(failures_by_host["dodo"]["returncode"], 255)
            self.assertIn("Connection refused", failures_by_host["dodo"]["stderr_tail"])
            report_md = (Path(tmp) / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("## Remote Cleanup Warnings", report_md)
            self.assertIn("ostrich", report_md)
            self.assertIn("dodo", report_md)
            self.assertIn("Connection refused", report_md)

    def test_local_ssh_kill_wait_timeout_records_warning_and_cleans_remaining_hosts(self) -> None:
        # Review #1848 [I1]: surviving launcher after kill()+wait(5) must warn, record failure,
        # clean up all remaining hosts, and never mask an original exception.
        class CustomProc:
            def __init__(self, host: str, mode: str) -> None:
                self.host = host
                self.mode = mode
                self.returncode: int | None = None
                self.wait_calls: list[int | None] = []
                self.killed = False

            def poll(self):
                return self.returncode

            def wait(self, timeout=None):
                self.wait_calls.append(timeout)
                if self.mode == "survives_kill":
                    raise subprocess.TimeoutExpired(cmd=["ssh", self.host], timeout=timeout or 0)
                if self.mode == "dies_on_kill":
                    if not self.killed:
                        raise subprocess.TimeoutExpired(cmd=["ssh", self.host], timeout=timeout or 0)
                    self.returncode = -9
                    return -9
                self.returncode = 0
                return 0

            def kill(self):
                self.killed = True
                if self.mode == "dies_on_kill":
                    self.returncode = -9

        def run_case(tmp: str, wait_side_effect=None):
            modes = {
                "ostrich": "survives_kill",
                "dodo": "dies_on_kill",
                "emu": "clean",
            }
            procs_by_host: dict[str, CustomProc] = {}
            payload = self._make_intake_report(42.0, runner.VERDICT_PASS)

            def fake_popen(cmd, *_args, **_kwargs):
                for host in modes:
                    if host in cmd:
                        proc = CustomProc(host, modes[host])
                        procs_by_host[host] = proc
                        return proc
                raise AssertionError(f"unexpected popen cmd: {cmd}")

            def fake_run(cmd, *_args, **_kwargs):
                if cmd and cmd[0] == "ssh":
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                json_out = Path(cmd[cmd.index("--json-out") + 1])
                json_out.write_text(json.dumps(payload), encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            argv = [
                "--hosts",
                "ostrich,dodo,emu",
                "--intakes",
                "host",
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
            ]
            stderr_buf = io.StringIO()
            stdout_buf = io.StringIO()
            with (
                mock.patch.dict(runner.os.environ, {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"}),
                mock.patch.object(runner.subprocess, "Popen", side_effect=fake_popen),
                mock.patch.object(
                    runner,
                    "wait_for_spark_listener",
                    side_effect=wait_side_effect,
                    return_value=None,
                ),
                mock.patch.object(runner.subprocess, "run", side_effect=fake_run),
                mock.patch.object(sys, "stderr", stderr_buf),
                mock.patch.object(sys, "stdout", stdout_buf),
            ):
                rc = runner.main(argv)
            return rc, procs_by_host, stderr_buf.getvalue()

        # Case A: normal run completes, records ostrich kill-timeout & dodo kill, cleans up emu.
        with tempfile.TemporaryDirectory() as tmp:
            rc, procs, stderr = run_case(tmp)
            self.assertEqual(rc, 0)
            self.assertTrue(procs["ostrich"].killed)
            self.assertEqual(procs["ostrich"].wait_calls, [10, 5])
            self.assertTrue(procs["dodo"].killed)
            self.assertEqual(procs["dodo"].wait_calls, [10, 5])
            self.assertFalse(procs["emu"].killed)
            self.assertEqual(procs["emu"].wait_calls, [10])
            self.assertIn("ostrich", stderr)
            self.assertIn("still alive 5s after kill", stderr)
            self.assertIn("dodo", stderr)
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            failures = {f["host"]: f for f in results["cleanup_failures"]}
            self.assertEqual(set(failures.keys()), {"ostrich", "dodo"})
            self.assertEqual(failures["ostrich"]["kind"], "local_ssh_kill_timeout")
            self.assertIsNone(failures["ostrich"]["returncode"])
            self.assertEqual(failures["dodo"]["kind"], "local_ssh_kill")
            self.assertEqual(failures["dodo"]["returncode"], -9)
            report_md = (Path(tmp) / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("## Remote Cleanup Warnings", report_md)
            self.assertIn("local_ssh_kill_timeout", report_md)
            self.assertIn("local_ssh_kill", report_md)
            self.assertTrue((Path(tmp) / "SHA256SUMS").is_file())

        # Case B: original BaseException (KeyboardInterrupt) is NOT masked by ostrich wait(5)
        # timeout, and remaining hosts (dodo, emu) are still cleaned up in finally.
        with tempfile.TemporaryDirectory() as tmp:
            procs_seen: dict[str, CustomProc] = {}
            stderr_buf = io.StringIO()

            def fake_popen_b(cmd, *_args, **_kwargs):
                for host, mode in (
                    ("ostrich", "survives_kill"),
                    ("dodo", "dies_on_kill"),
                    ("emu", "clean"),
                ):
                    if host in cmd:
                        proc = CustomProc(host, mode)
                        procs_seen[host] = proc
                        return proc
                raise AssertionError(f"unexpected popen cmd: {cmd}")

            argv = [
                "--hosts",
                "ostrich,dodo,emu",
                "--intakes",
                "host",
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
            ]
            with (
                mock.patch.dict(runner.os.environ, {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"}),
                mock.patch.object(runner.subprocess, "Popen", side_effect=fake_popen_b),
                mock.patch.object(
                    runner,
                    "wait_for_spark_listener",
                    side_effect=KeyboardInterrupt("operator abort"),
                ),
                mock.patch.object(
                    runner.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(["ssh"], 0, stdout="", stderr=""),
                ),
                mock.patch.object(sys, "stderr", stderr_buf),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    runner.main(argv)
            self.assertEqual(procs_seen["ostrich"].wait_calls, [10, 5])
            self.assertTrue(procs_seen["dodo"].killed)
            self.assertEqual(procs_seen["dodo"].wait_calls, [10, 5])
            self.assertEqual(procs_seen["emu"].wait_calls, [10])
            self.assertIn("still alive 5s after kill", stderr_buf.getvalue())

    def test_wait_for_spark_listener_failure_persists_failed_artifacts_and_cleanup_failures(
        self,
    ) -> None:
        # Review #1848 [I2]: RuntimeError from wait_for_spark_listener must NOT bypass
        # results.json / REPORT.md / SHA256SUMS persistence or drop cleanup_failures.
        for extra_args in ([], ["--allow-stop-exit-0"]):
            with tempfile.TemporaryDirectory() as tmp:
                executed_intakes: list[str] = []
                cleanup_hosts: list[str] = []

                class FakeProc:
                    def __init__(self) -> None:
                        self.returncode: int | None = None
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

                def fake_wait(target, proc=None, log_path=None, timeout_secs=30.0):
                    if target.host == "dodo":
                        if log_path is not None:
                            log_path.write_text(
                                "bind failed: Cannot assign requested address\n",
                                encoding="utf-8",
                            )
                        raise RuntimeError(
                            f"Spark responder on {target.host} ({target.endpoint}) "
                            f"did not listen within {timeout_secs}s; last probe error: probe rc=1"
                        )

                def fake_run(cmd, *_args, **kwargs):
                    if cmd and cmd[0] == "ssh":
                        for host in ("ostrich", "dodo"):
                            if host in cmd:
                                cleanup_hosts.append(host)
                        if "ostrich" in cmd:
                            raise subprocess.TimeoutExpired(cmd=cmd, timeout=kwargs.get("timeout", 30))
                        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                    executed_intakes.append(cmd[cmd.index("--intake") + 1])
                    raise AssertionError("coordinator must not run after Spark listener startup failure")

                argv = [
                    "--hosts",
                    "ostrich,dodo",
                    "--intakes",
                    "gpu,host",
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
                    *extra_args,
                ]
                stderr_buf = io.StringIO()
                stdout_buf = io.StringIO()
                with (
                    mock.patch.dict(runner.os.environ, {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"}),
                    mock.patch.object(runner.subprocess, "Popen", side_effect=fake_popen),
                    mock.patch.object(runner, "wait_for_spark_listener", side_effect=fake_wait),
                    mock.patch.object(runner.subprocess, "run", side_effect=fake_run),
                    mock.patch.object(sys, "stderr", stderr_buf),
                    mock.patch.object(sys, "stdout", stdout_buf),
                ):
                    rc = runner.main(argv)

                self.assertEqual(rc, 3, f"expected exit 3 for extra_args={extra_args}")
                self.assertEqual(executed_intakes, [])
                self.assertEqual(cleanup_hosts, ["ostrich", "dodo"])
                self.assertTrue(all(p.waited for p in fake_procs))

                out_dir = Path(tmp)
                results_path = out_dir / "results.json"
                report_path = out_dir / "REPORT.md"
                sums_path = out_dir / "SHA256SUMS"
                self.assertTrue(results_path.is_file())
                self.assertTrue(report_path.is_file())
                self.assertTrue(sums_path.is_file())

                results = json.loads(results_path.read_text(encoding="utf-8"))
                self.assertEqual(results["status"], "failed")
                self.assertFalse(results["gate_eligible"])
                self.assertIn("did not listen within 30.0s", results["error"])
                self.assertEqual(results["overall_verdict"]["verdict"], runner.VERDICT_STOP)
                self.assertIsNone(results["overall_verdict"]["best_intake"])
                self.assertEqual(results["overall_verdict"]["errored_intakes"], ["gpu", "host"])
                for intake in ("gpu", "host"):
                    rep = results["intakes"][intake]
                    self.assertEqual(rep["status"], "failed")
                    self.assertFalse(rep["gate_eligible"])
                    self.assertIn("did not listen within 30.0s", rep["error"])
                    self.assertIn("Cannot assign requested address", rep["stderr_tail"])
                self.assertEqual(len(results["cleanup_failures"]), 1)
                self.assertEqual(results["cleanup_failures"][0]["host"], "ostrich")
                self.assertEqual(results["cleanup_failures"][0]["kind"], "timeout")

                report_md = report_path.read_text(encoding="utf-8")
                self.assertIn("Startup Error", report_md)
                self.assertIn("did not listen within 30.0s", report_md)
                self.assertIn("Cannot assign requested address", report_md)
                self.assertIn("## Remote Cleanup Warnings", report_md)
                self.assertIn("ostrich", report_md)

                sums_text = sums_path.read_text(encoding="utf-8")
                for fname in (
                    "fleet-plan.json",
                    "results.json",
                    "REPORT.md",
                    "spark-rank0-ostrich.log",
                    "spark-rank1-dodo.log",
                ):
                    self.assertIn(f"  {fname}", sums_text)

    def test_empty_startup_error_rendered_in_report_and_fallback_to_exception_type(self) -> None:
        # Review #1852 [N1]: `startup_error is not None` renders even when empty/whitespace,
        # and empty exception messages fall back to exception type name in `main()`.
        args = runner.build_parser().parse_args(["--mock-loopback", "--output-dir", "/tmp/unused"])
        plan = runner.build_fleet_plan(args, "empty-err-sess")

        md_none = runner.render_markdown_report(plan, {}, startup_error=None)
        self.assertNotIn("Startup Error", md_none)

        for empty_msg in ("", "   \n\t\n"):
            md_empty = runner.render_markdown_report(plan, {}, startup_error=empty_msg)
            self.assertIn("- **Startup Error**: (no message)", md_empty)

        md_leading_nl = runner.render_markdown_report(
            plan, {}, startup_error="\nfirst real line\nsecond line"
        )
        self.assertIn("- **Startup Error**: first real line", md_leading_nl)

        with tempfile.TemporaryDirectory() as tmp:
            class FakeProc:
                def __init__(self) -> None:
                    self.returncode: int | None = None

                def poll(self):
                    return self.returncode

                def wait(self, timeout=None):
                    self.returncode = 0
                    return 0

                def kill(self):
                    self.returncode = -9

            argv = [
                "--hosts",
                "ostrich",
                "--intakes",
                "host",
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
            ]
            stderr_buf = io.StringIO()
            stdout_buf = io.StringIO()
            with (
                mock.patch.dict(runner.os.environ, {"PEERSWARM_LOCKS_HELD": "sparks,gpu0"}),
                mock.patch.object(runner.subprocess, "Popen", side_effect=lambda *_a, **_k: FakeProc()),
                mock.patch.object(runner, "wait_for_spark_listener", side_effect=RuntimeError()),
                mock.patch.object(
                    runner.subprocess,
                    "run",
                    return_value=subprocess.CompletedProcess(["ssh"], 0, stdout="", stderr=""),
                ),
                mock.patch.object(sys, "stderr", stderr_buf),
                mock.patch.object(sys, "stdout", stdout_buf),
            ):
                rc = runner.main(argv)

            self.assertEqual(rc, 3)
            results = json.loads((Path(tmp) / "results.json").read_text(encoding="utf-8"))
            self.assertEqual(results["status"], "failed")
            self.assertFalse(results["gate_eligible"])
            self.assertEqual(results["error"], "RuntimeError")
            self.assertEqual(results["intakes"]["host"]["error"], "RuntimeError")
            report_md = (Path(tmp) / "REPORT.md").read_text(encoding="utf-8")
            self.assertIn("- **Startup Error**: RuntimeError", report_md)

    def test_record_cleanup_failure_helper_schema_and_kill_os_error(self) -> None:
        # Review #1852 [N2]: `_record_cleanup_failure` records consistent schema and stderr warning.
        failures: list[dict[str, object]] = []
        stderr_buf = io.StringIO()
        with mock.patch.object(sys, "stderr", stderr_buf):
            runner._record_cleanup_failure(
                failures,
                host="ostrich",
                kind="local_ssh_kill_error",
                returncode=None,
                error="kill failed: EPERM",
            )
        self.assertEqual(
            failures,
            [
                {
                    "host": "ostrich",
                    "kind": "local_ssh_kill_error",
                    "returncode": None,
                    "error": "kill failed: EPERM",
                    "stderr_tail": "",
                }
            ],
        )
        self.assertIn("warning: kill failed: EPERM", stderr_buf.getvalue())


if __name__ == "__main__":
    unittest.main()
