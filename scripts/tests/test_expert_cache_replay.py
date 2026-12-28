"""Unit tests for the #1520 4-arm offline route-trace replay simulator (pure Python stdlib)."""
from __future__ import annotations

import contextlib
import gzip
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("expert_cache_replay", ROOT / "scripts/dev/expert_cache_replay.py")
assert _SPEC is not None and _SPEC.loader is not None
sim = importlib.util.module_from_spec(_SPEC)
sys.modules["expert_cache_replay"] = sim
_SPEC.loader.exec_module(sim)


class TestTraceIngestion(unittest.TestCase):
    def test_jsonl_generic_flat_and_short_keys(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "generic.jsonl"
            records = [
                {"step_idx": 0, "layer_id": 0, "batch_rows": 2, "topk_ids": [0, 1, 2, 3], "ts_ms": 100.0},
                {"step_idx": 0, "layer_id": 1, "batch_rows": 2, "topk_ids": [[4, 5], [5, 6]], "ts_ms": 110.0},
                {"step": 1, "layer": 0, "rows": 2, "experts": [1, 2, 3, 4], "ts_ms": 200.0},
                {"step": 1, "layer": 1, "rows": 2, "experts": [[5, 6], [6, 7]], "ts_ms": 210.0},
            ]
            p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            tr = sim.load_route_trace(p)
            self.assertEqual(tr.format_name, "jsonl")
            self.assertEqual(tr.total_steps, 2)
            self.assertEqual(tr.total_waves, 4)
            self.assertEqual(tr.layers, [0, 1])
            self.assertEqual(tr.num_experts, 8)
            self.assertEqual(tr.topk, 2)
            self.assertTrue(tr.has_timestamps)
            self.assertAlmostEqual(tr.recording_duration_s, 0.110, places=6)
            self.assertEqual(tr.steps[0][1].distinct_experts, (4, 5, 6))
            self.assertEqual(tr.steps[0][1].total_routes, 4)

    def test_jsonl_claude_1523_schema_with_prefill_rows_per_expert(self) -> None:
        """Verify Claude's #1523 GLM-5.3-Flash recording schema (decode + wide >64-row prefill)."""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "claude_glm53.jsonl"
            records = [
                # Turn 1 wide prefill (> 64 rows) using dict rows_per_expert
                {
                    "time": 1798300000.000,
                    "layer": 3,
                    "rows": 256,
                    "kind": "prefill",
                    "rows_per_expert": {"0": 120, "15": 80, "287": 56},
                    "num_requests": 1,
                },
                # Wide prefill using [[expert, rows], ...] list form
                {
                    "time": 1798300000.015,
                    "layer": 4,
                    "rows": 256,
                    "kind": "prefill",
                    "rows_per_expert": [[2, 100], [9, 156]],
                    "num_requests": 1,
                },
                # Decode step 0 (C8 mixed -> num_requests=8)
                {
                    "time": 1798300000.100,
                    "layer": 3,
                    "rows": 2,
                    "kind": "decode",
                    "expert_ids": [[1, 2, 3, 4], [2, 3, 5, 6]],
                    "num_requests": 8,
                },
                {
                    "time": 1798300000.120,
                    "layer": 4,
                    "rows": 2,
                    "kind": "decode",
                    "expert_ids": [[10, 11, 12, 13], [11, 12, 14, 15]],
                    "num_requests": 8,
                },
                # Interleaved Turn 2 wide prefill using dense rows_per_expert list
                {
                    "time": "2026-12-28T06:10:00.500Z",
                    "layer": 3,
                    "rows": 128,
                    "kind": "prefill",
                    "rows_per_expert": [0, 64, 0, 64],
                    "num_requests": 1,
                },
                # Decode step 1
                {
                    "time": 1798300000.600,
                    "layer": 3,
                    "rows": 2,
                    "kind": "decode",
                    "expert_ids": [[1, 2, 7, 8], [1, 2, 3, 9]],
                    "num_requests": 8,
                },
                {
                    "time": 1798300000.620,
                    "layer": 4,
                    "rows": 2,
                    "kind": "decode",
                    "expert_ids": [[10, 11, 16, 17], [10, 12, 14, 18]],
                    "num_requests": 8,
                },
            ]
            p.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
            tr = sim.load_route_trace(p, preset=sim.PRESETS["glm53_flash"])
            self.assertEqual(tr.total_steps, 2)
            self.assertEqual(tr.total_waves, 4)
            self.assertEqual(len(tr.prefill_waves), 3)
            self.assertEqual(tr.prefill_waves[0].after_decode_step, -1)
            self.assertEqual(tr.prefill_waves[0].distinct_experts, (0, 15, 287))
            self.assertEqual(tr.prefill_waves[1].distinct_experts, (2, 9))
            self.assertEqual(tr.prefill_waves[2].after_decode_step, 0)
            self.assertEqual(tr.prefill_waves[2].distinct_experts, (1, 3))
            self.assertAlmostEqual(tr.mean_num_requests, 8.0)
            self.assertEqual(tr.max_num_requests, 8)
            self.assertEqual(tr.num_experts, 288)

    def test_jsonl_cuteafd_route_log_looped_steps_and_dedup_half(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "expert-routes-host.jsonl"
            # Two unique steps of looped GLM-5.4 order [3, 37, 37, 54], repeated verbatim in second half
            half_records = []
            ts = 1_798_299_279_000_000_000
            for s in range(2):
                for l in (3, 37, 37, 54):
                    half_records.append(
                        {
                            "event": "expert_routes",
                            "unix_ns": ts,
                            "transport": 0,
                            "pass": 0,
                            "kind": "decode",
                            "layer": l,
                            "rows": 1,
                            "ranks": 4,
                            "topk": [[(s + l + k) % 256 for k in range(8)]],
                        }
                    )
                    ts += 1_000_000
            full_records = half_records + [dict(r, unix_ns=r["unix_ns"] + 50_000_000) for r in half_records]
            # Also mix in a non-route event and a truncated trailing line
            text = "\n".join(json.dumps(r) for r in full_records) + '\n{"event":"expert_timing"}\n{"event":"expert_rou'
            p.write_text(text, encoding="utf-8")

            preset = sim.PRESETS["glm54_2x4"]
            tr_raw = sim.load_route_trace(p, preset=preset, dedup_repeat_half=False)
            self.assertTrue(tr_raw.duplicate_half_detected)
            self.assertFalse(tr_raw.duplicate_half_deduped)
            self.assertEqual(tr_raw.total_steps, 4)
            self.assertEqual(tr_raw.total_waves, 16)

            tr_dedup = sim.load_route_trace(p, preset=preset, dedup_repeat_half=True)
            self.assertTrue(tr_dedup.duplicate_half_detected)
            self.assertTrue(tr_dedup.duplicate_half_deduped)
            self.assertEqual(tr_dedup.total_steps, 2)
            self.assertEqual(tr_dedup.total_waves, 8)
            self.assertAlmostEqual(tr_dedup.observed_visits_per_step[37], 2.0)
            self.assertAlmostEqual(tr_dedup.observed_visits_per_step[3], 1.0)

    def test_npz_and_binary_roundtrip_and_gzip(self) -> None:
        waves = [
            (0, 0, 2, 10.0, [0, 1, 2, 3, 1, 4, 5, 6]),
            (0, 1, 2, 20.0, [2, 3, 4, 5, 6, 7, 8, 9]),
            (1, 0, 2, 35.0, [0, 2, 4, 6, 1, 3, 5, 7]),
            (1, 1, 2, 45.0, [3, 4, 5, 6, 7, 8, 9, 10]),
        ]
        with tempfile.TemporaryDirectory() as td:
            npz_path = Path(td) / "trace.npz"
            bin_path = Path(td) / "trace.bin"
            gz_path = Path(td) / "trace.jsonl.gz"

            sim.write_npz_trace(npz_path, waves)
            tr_npz_stdlib = sim.load_route_trace(npz_path, force_stdlib_npz=True)
            tr_npz_default = sim.load_route_trace(npz_path, force_stdlib_npz=False)
            self.assertEqual(tr_npz_stdlib.total_steps, 2)
            self.assertEqual(tr_npz_stdlib.total_waves, 4)
            self.assertEqual(tr_npz_stdlib.steps[0][0].distinct_experts, (0, 1, 2, 3, 4, 5, 6))
            self.assertEqual(tr_npz_stdlib.steps[1][1].distinct_experts, tr_npz_default.steps[1][1].distinct_experts)
            self.assertAlmostEqual(tr_npz_stdlib.recording_duration_s, 0.035, places=6)

            sim.write_binary_trace(bin_path, waves, num_experts=16, topk=4)
            tr_bin = sim.load_route_trace(bin_path)
            self.assertEqual(tr_bin.format_name, "bin")
            self.assertEqual(tr_bin.total_steps, 2)
            self.assertEqual(tr_bin.num_experts, 16)
            self.assertEqual(tr_bin.steps[0][0].distinct_experts, tr_npz_stdlib.steps[0][0].distinct_experts)

            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                for s, l, r, t_ms, ids in waves:
                    fh.write(json.dumps({"step_idx": s, "layer_id": l, "batch_rows": r, "ts_ms": t_ms, "topk_ids": ids}) + "\n")
            tr_gz = sim.load_route_trace(gz_path)
            self.assertEqual(tr_gz.total_steps, 2)
            self.assertEqual(tr_gz.steps[1][0].distinct_experts, tr_bin.steps[1][0].distinct_experts)


class TestPolicyAndArenaInvariants(unittest.TestCase):
    def test_cost_model_exact_math(self) -> None:
        cm = sim.CostModel(
            t_wave_rtt_us=200.0,
            t_spark_per_cold_expert_us=20.0,
            t_rtx_base_us=40.0,
            t_rtx_per_expert_us=10.0,
            t_split_combine_us=15.0,
            t_non_moe_per_layer_us=100.0,
            pull_overhead_pct=1.0,
            skip_zero_cold_wave=True,
        )
        # Full layer: 0 us Spark RTT/compute, only local RTX
        moe, total, spark = cm.wave_time_us(10, 10, is_full_layer=True, pull_active=True)
        self.assertFalse(spark)
        self.assertAlmostEqual(moe, 140.0)
        self.assertAlmostEqual(total, 240.0)

        # Partial all-hot with skip_zero_cold_wave=True
        moe, total, spark = cm.wave_time_us(10, 10, is_full_layer=False, pull_active=False)
        self.assertFalse(spark)
        self.assertAlmostEqual(moe, 155.0)
        self.assertAlmostEqual(total, 255.0)

        # Partial mixed with Spark dominating & active pull (+1% of Spark time)
        # T_spark = 200 + 20*6 = 320, T_rtx = 40 + 10*4 = 80 -> max=320 + 15 + 3.2 = 338.2
        moe, total, spark = cm.wave_time_us(10, 4, is_full_layer=False, pull_active=True)
        self.assertTrue(spark)
        self.assertAlmostEqual(moe, 338.2)
        self.assertAlmostEqual(total, 438.2)

        # Partial mixed with RTX dominating (overlap crossover!)
        # d_cold = 1 -> T_spark = 220; d_hot = 30 -> T_rtx = 340 -> max=340 + 15 = 355
        moe, _, spark = cm.wave_time_us(31, 30, is_full_layer=False, pull_active=False)
        self.assertTrue(spark)
        self.assertAlmostEqual(moe, 355.0)

    def test_immutable_whole_layers_never_evicted(self) -> None:
        # L0 & L1 are pinned whole (P=2), receive 0 hits on their experts, while L2 & L3 hammer experts 20..27
        raw_waves = []
        for s in range(120):
            # L0, L1 route only expert 0..1 (so experts 2..31 have 0 utility), L2, L3 hammer cold experts
            for l in (0, 1):
                raw_waves.append(sim._RawWave(s, l, 1, s * 0.05, sim.Counter([0, 1]), 2, 2, "decode", 1))
            for l in (2, 3):
                raw_waves.append(sim._RawWave(s, l, 2, s * 0.05, sim.Counter([20, 21, 22, 23]), 4, 2, "decode", 1))
        trace = sim._finalize_trace(
            raw_waves,
            name="pin_check",
            source_path="mem",
            format_name="synthetic",
            preset=None,
            dedup_repeat_half=False,
            max_steps=None,
            kinds_seen={"decode": len(raw_waves)},
            skipped_records=0,
            header_num_experts=32,
            header_topk=2,
        )
        exp_b = 4 * sim.MIB
        budget = (2 * 32 + 16) * exp_b  # 2 whole layers + 16 dynamic slots
        policy = sim.PolicyConfig(hold_steps=2, tau_short_steps=10, tau_long_steps=60, pull_mib_per_wave=4.0)
        cm = sim.CostModel()
        for arm in ("adaptive_per_layer", "adaptive_global"):
            res = sim.simulate_arm(
                trace,
                arm=arm,
                vram_budget_bytes=budget,
                cost_model=cm,
                policy=policy,
                pinned_whole_layers=2,
                expert_bytes_default=exp_b,
            )
            self.assertEqual(res.pinned_whole_layers, 2)
            self.assertEqual(res.pinned_layer_ids, (0, 1))
            self.assertEqual(res.final_layer_resident_counts[0], 32)
            self.assertEqual(res.final_layer_resident_counts[1], 32)
            self.assertGreaterEqual(res.full_layer_wave_skip_pct, 50.0)
            self.assertGreater(res.total_swaps, 0)

    def test_full_layer_inside_s_skips_wave_and_prefill_unmasked(self) -> None:
        # P=0, 2 layers of E=16, budget fits 24 slots -> L0 starts full (16/16) inside S, L1 starts partial
        raw_waves = []
        # Interleave prefill waves on L0 (full) and L1 (partial)
        raw_waves.append(sim._RawWave(None, 0, 128, 0.0, sim.Counter({0: 64, 1: 64}), 128, 1, "prefill", 1))
        raw_waves.append(sim._RawWave(None, 1, 128, 0.01, sim.Counter({10: 64, 15: 64}), 128, 1, "prefill", 1))
        for s in range(20):
            raw_waves.append(sim._RawWave(s, 0, 1, 0.1 + s * 0.05, sim.Counter([0, 1]), 2, 2, "decode", 1))
            raw_waves.append(sim._RawWave(s, 1, 1, 0.12 + s * 0.05, sim.Counter([0, 1]), 2, 2, "decode", 1))
        trace = sim._finalize_trace(
            raw_waves,
            name="full_in_s",
            source_path="mem",
            format_name="synthetic",
            preset=None,
            dedup_repeat_half=False,
            max_steps=None,
            kinds_seen={"decode": 40, "prefill": 2},
            skipped_records=0,
            header_num_experts=16,
            header_topk=2,
        )
        exp_b = 4 * sim.MIB
        res = sim.simulate_arm(
            trace,
            arm="adaptive_global",
            vram_budget_bytes=24 * exp_b,
            cost_model=sim.CostModel(),
            policy=sim.PolicyConfig(pull_mib_per_wave=0.0, k_stage=2),
            pinned_whole_layers=0,
            expert_bytes_default=exp_b,
        )
        self.assertEqual(res.pinned_whole_layers, 0)
        self.assertEqual(res.final_layer_resident_counts[0], 16)
        self.assertAlmostEqual(res.full_layer_wave_skip_pct, 50.0)
        self.assertEqual(res.prefill_waves, 2)
        self.assertAlmostEqual(res.prefill_full_layer_skip_pct, 50.0)
        self.assertEqual(res.mib_pulled, 0.0)

    def test_arm3_strictly_enforces_511_local_slot_cap(self) -> None:
        # E = 512 (e.g. Ling-3.3 / Hy4.1 / NemoChonk), huge budget (> 512/layer), P = 0
        raw_waves = [
            sim._RawWave(s, l, 1, s * 0.05, sim.Counter([s % 512, (s + 1) % 512]), 2, 2, "decode", 1)
            for s in range(15)
            for l in (0, 1)
        ]
        trace = sim._finalize_trace(
            raw_waves,
            name="cap511",
            source_path="mem",
            format_name="synthetic",
            preset=None,
            dedup_repeat_half=False,
            max_steps=None,
            kinds_seen={"decode": len(raw_waves)},
            skipped_records=0,
            header_num_experts=512,
            header_topk=2,
        )
        exp_b = 4 * sim.MIB
        huge_budget = 2 * 512 * exp_b
        res3 = sim.simulate_arm(
            trace,
            arm="adaptive_per_layer",
            vram_budget_bytes=huge_budget,
            cost_model=sim.CostModel(),
            policy=sim.PolicyConfig(k_stage=2, hold_steps=1, pull_mib_per_wave=4.0),
            pinned_whole_layers=0,
            expert_bytes_default=exp_b,
        )
        self.assertLessEqual(res3.max_per_layer_slots, 511)
        for cnt in res3.final_layer_resident_counts.values():
            self.assertLessEqual(cnt, 511)

        # Arm 4 (SLOT_ABI_VERSION=2) is NOT capped at 511
        res4 = sim.simulate_arm(
            trace,
            arm="adaptive_global",
            vram_budget_bytes=huge_budget,
            cost_model=sim.CostModel(),
            policy=sim.PolicyConfig(k_stage=2, hold_steps=1, pull_mib_per_wave=4.0),
            pinned_whole_layers=0,
            expert_bytes_default=exp_b,
        )
        self.assertEqual(res4.final_layer_resident_counts[0], 512)

    def test_pull_budget_throttling_4mib_vs_1mib(self) -> None:
        trace = sim.generate_zipf_domain_shift_trace(
            num_layers=4, num_experts=64, topk=4, batch_rows=4, num_steps=160, num_phases=2, seed=77
        )
        exp_b = 12 * sim.MIB
        budget = 64 * exp_b  # 1 layer worth = 16 slots/layer across 4 layers
        cm = sim.CostModel()
        p_fast = sim.PolicyConfig(pull_mib_per_wave=4.0, hold_steps=5, tau_short_steps=20, tau_long_steps=120)
        p_slow = sim.PolicyConfig(pull_mib_per_wave=1.0, hold_steps=5, tau_short_steps=20, tau_long_steps=120)

        r_fast = sim.simulate_arm(
            trace, arm="adaptive_per_layer", vram_budget_bytes=budget, cost_model=cm, policy=p_fast, expert_bytes_default=exp_b
        )
        r_slow = sim.simulate_arm(
            trace, arm="adaptive_per_layer", vram_budget_bytes=budget, cost_model=cm, policy=p_slow, expert_bytes_default=exp_b
        )
        self.assertGreater(r_fast.mib_pulled, r_slow.mib_pulled)
        self.assertGreater(r_fast.total_swaps, r_slow.total_swaps)
        self.assertGreater(r_fast.distinct_hit_rate_pct, r_slow.distinct_hit_rate_pct)
        # Never exceed physical upper bound: waves * pull_mib_per_wave
        self.assertLessEqual(r_slow.mib_pulled, r_slow.waves * 1.0 + 1e-6)
        self.assertLessEqual(r_fast.mib_pulled, r_fast.waves * 4.0 + 1e-6)

    def test_zero_pull_budget_exact_zero_drift_vs_static(self) -> None:
        trace = sim.generate_zipf_domain_shift_trace(
            num_layers=6, num_experts=64, topk=4, batch_rows=4, num_steps=80, num_phases=2, seed=99
        )
        exp_b = 8 * sim.MIB
        budget = 96 * exp_b  # 1.5 layers
        cm = sim.CostModel()
        zero_pull = sim.PolicyConfig(pull_mib_per_wave=0.0, k_stage=0)

        s_bottom = sim.simulate_arm(
            trace, arm="static_max", vram_budget_bytes=budget, cost_model=cm, policy=zero_pull, expert_bytes_default=exp_b
        )
        a_global = sim.simulate_arm(
            trace, arm="adaptive_global", vram_budget_bytes=budget, cost_model=cm, policy=zero_pull, expert_bytes_default=exp_b
        )
        self.assertEqual(a_global.total_swaps, 0)
        self.assertEqual(a_global.mib_pulled, 0.0)
        self.assertEqual(a_global.distinct_hits, s_bottom.distinct_hits)
        self.assertAlmostEqual(a_global.predicted_step_us, s_bottom.predicted_step_us, places=9)

        s_even = sim.simulate_arm(
            trace,
            arm="static",
            vram_budget_bytes=budget,
            cost_model=cm,
            policy=zero_pull,
            expert_bytes_default=exp_b,
            static_init_mode="even",
        )
        a_per_layer = sim.simulate_arm(
            trace, arm="adaptive_per_layer", vram_budget_bytes=budget, cost_model=cm, policy=zero_pull, expert_bytes_default=exp_b
        )
        self.assertEqual(a_per_layer.total_swaps, 0)
        self.assertEqual(a_per_layer.distinct_hits, s_even.distinct_hits)
        self.assertAlmostEqual(a_per_layer.predicted_step_us, s_even.predicted_step_us, places=9)

    def test_step_clock_immune_to_slow_all_spark_recording_timestamps(self) -> None:
        """Recording with all 42 layers on Sparks runs ~2-3x slower than serving; --clock steps must be invariant."""
        base = sim.generate_zipf_domain_shift_trace(
            num_layers=6, num_experts=64, topk=4, batch_rows=4, num_steps=200, step_ms=30.0, num_phases=2, seed=42
        )
        # Clone trace with 3.5x stretched recording wall-clock timestamps
        slow_steps = []
        for st in base.steps:
            slow_steps.append(
                [
                    sim.WaveRecord(
                        step_idx=w.step_idx,
                        layer_id=w.layer_id,
                        batch_rows=w.batch_rows,
                        ts_s=(w.ts_s * 3.5 if w.ts_s is not None else None),
                        distinct_experts=w.distinct_experts,
                        route_counts=w.route_counts,
                        total_routes=w.total_routes,
                        kind=w.kind,
                        num_requests=w.num_requests,
                    )
                    for w in st
                ]
            )
        stretched = sim.RouteTrace(
            name="stretched",
            source_path=base.source_path,
            format_name=base.format_name,
            steps=slow_steps,
            layers=list(base.layers),
            num_experts=base.num_experts,
            topk=base.topk,
            has_timestamps=True,
            recording_duration_s=base.recording_duration_s * 3.5,
            duplicate_half_detected=False,
            duplicate_half_deduped=False,
            observed_visits_per_step=dict(base.observed_visits_per_step),
        )
        exp_b = 8 * sim.MIB
        budget = 96 * exp_b
        cm = sim.CostModel()

        for mode in ("steps", "simulated"):
            pol = sim.PolicyConfig(clock_mode=mode, pull_mib_per_wave=4.0, hold_time_s=1.0)
            r1 = sim.run_four_arm_replay(base, vram_budget_bytes=budget, small_vram_budget_bytes=None, cost_model=cm, policy=pol, expert_bytes_default=exp_b)
            r2 = sim.run_four_arm_replay(stretched, vram_budget_bytes=budget, small_vram_budget_bytes=None, cost_model=cm, policy=pol, expert_bytes_default=exp_b)
            for arm_key in ("adaptive_per_layer", "adaptive_global"):
                self.assertEqual(r1["arms"][arm_key].total_swaps, r2["arms"][arm_key].total_swaps)
                self.assertAlmostEqual(r1["arms"][arm_key].predicted_step_us, r2["arms"][arm_key].predicted_step_us, places=9)

        # In contrast, recording clock mode DOES observe the 3.5x stretched timestamps
        pol_rec = sim.PolicyConfig(clock_mode="recording", pull_mib_per_wave=4.0, hold_time_s=1.5)
        r_rec1 = sim.simulate_arm(base, arm="adaptive_per_layer", vram_budget_bytes=budget, cost_model=cm, policy=pol_rec, expert_bytes_default=exp_b)
        r_rec2 = sim.simulate_arm(stretched, arm="adaptive_per_layer", vram_budget_bytes=budget, cost_model=cm, policy=pol_rec, expert_bytes_default=exp_b)
        self.assertNotEqual(r_rec1.total_swaps, r_rec2.total_swaps)

    def test_retire_delay_k_stage_and_non_promotable_bitset(self) -> None:
        trace = sim.generate_zipf_domain_shift_trace(
            num_layers=4, num_experts=64, topk=4, batch_rows=4, num_steps=120, num_phases=2, seed=55
        )
        exp_b = 4 * sim.MIB
        budget = 64 * exp_b
        cm = sim.CostModel()
        # Tight k_stage=1 + long retire_delay_steps=8 must stall more than k_stage=4 + retire_delay_steps=1
        r_tight = sim.simulate_arm(
            trace,
            arm="adaptive_global",
            vram_budget_bytes=budget,
            cost_model=cm,
            policy=sim.PolicyConfig(k_stage=1, retire_delay_steps=8, hold_steps=2, tau_short_steps=10, pull_mib_per_wave=16.0),
            expert_bytes_default=exp_b,
        )
        r_wide = sim.simulate_arm(
            trace,
            arm="adaptive_global",
            vram_budget_bytes=budget,
            cost_model=cm,
            policy=sim.PolicyConfig(k_stage=4, retire_delay_steps=1, hold_steps=2, tau_short_steps=10, pull_mib_per_wave=16.0),
            expert_bytes_default=exp_b,
        )
        self.assertGreater(r_tight.k_stage_stalls, r_wide.k_stage_stalls)

        # Non-promotable bitset (e.g. V4.1 FC2 span > 15) must never be promoted.
        # With 64 slots across 4 layers and k_stage=2, initial active experts per layer are 0..13.
        blocked = {(l, e) for l in range(4) for e in range(14, 64)}
        r_np = sim.simulate_arm(
            trace,
            arm="adaptive_per_layer",
            vram_budget_bytes=budget,
            cost_model=cm,
            policy=sim.PolicyConfig(k_stage=2, hold_steps=1, pull_mib_per_wave=16.0),
            expert_bytes_default=exp_b,
            non_promotable=blocked,
        )
        self.assertEqual(r_np.total_swaps, 0)

    def test_zero_staging_slot_rejected_and_stalls_reported_in_text(self) -> None:
        trace = sim.generate_zipf_domain_shift_trace(
            num_layers=4, num_experts=64, topk=4, batch_rows=4, num_steps=120, num_phases=2, seed=56
        )
        exp_b = 4 * sim.MIB
        budget = 64 * exp_b
        cm = sim.CostModel()

        for arm in ("adaptive_per_layer", "adaptive_global"):
            with self.assertRaisesRegex(ValueError, "0 free staging slots"):
                sim.simulate_arm(
                    trace,
                    arm=arm,
                    vram_budget_bytes=budget,
                    cost_model=cm,
                    policy=sim.PolicyConfig(k_stage=0, pull_mib_per_wave=4.0),
                    expert_bytes_default=exp_b,
                )

        # Even with k_stage=2, a pool of capacity 1 leaves 0 free staging slots.
        with self.assertRaisesRegex(ValueError, "0 free staging slots"):
            sim.simulate_arm(
                trace,
                arm="adaptive_global",
                vram_budget_bytes=exp_b,
                cost_model=cm,
                policy=sim.PolicyConfig(k_stage=2, pull_mib_per_wave=4.0),
                expert_bytes_default=exp_b,
            )

        with self.assertRaisesRegex(ValueError, "0 free staging slots"):
            sim.simulate_arm(
                trace,
                arm="adaptive_per_layer",
                vram_budget_bytes=4 * exp_b,
                cost_model=cm,
                policy=sim.PolicyConfig(k_stage=2, pull_mib_per_wave=4.0),
                expert_bytes_default=exp_b,
            )

        rep = sim.run_four_arm_replay(
            trace,
            vram_budget_bytes=budget,
            small_vram_budget_bytes=None,
            cost_model=cm,
            policy=sim.PolicyConfig(
                k_stage=1, retire_delay_steps=8, hold_steps=2, tau_short_steps=10, pull_mib_per_wave=16.0
            ),
            expert_bytes_default=exp_b,
        )
        self.assertGreater(rep["arms"]["adaptive_global"].k_stage_stalls, 0)
        text_with_stalls = sim.format_report_text(rep)
        self.assertIn("k_stage_stalls", text_with_stalls)

        rep_clean = sim.run_four_arm_replay(
            trace,
            vram_budget_bytes=budget,
            small_vram_budget_bytes=None,
            cost_model=cm,
            policy=sim.PolicyConfig(k_stage=0, pull_mib_per_wave=0.0),
            expert_bytes_default=exp_b,
        )
        self.assertNotIn("k_stage_stalls", sim.format_report_text(rep_clean))

    def test_preset_exact_whole_layer_budgets(self) -> None:
        expected_whole_layers = {
            "glm53_flash": 19,
            "glm53_flash_2x2": 19,
            "v41_1x3": 9,
            "v41_2x6": 23,
        }
        for preset_name, want_layers in expected_whole_layers.items():
            preset = sim.PRESETS[preset_name]
            card_b = (preset.expert_bytes + preset.default_cards - 1) // preset.default_cards
            layer_b = card_b * preset.num_experts
            budget_b = int(round(preset.default_vram_budget_gib * sim.GIB))
            self.assertEqual(budget_b, want_layers * layer_b, msg=preset_name)
            self.assertEqual(budget_b // layer_b, want_layers, msg=preset_name)

            raw_waves = [
                sim._RawWave(0, l, 1, 0.0, sim.Counter([0]), 1, 1, "decode", 1)
                for l in preset.routed_layers
            ]
            tr = sim._finalize_trace(
                raw_waves,
                name=preset_name,
                source_path="mem",
                format_name="synthetic",
                preset=preset,
                dedup_repeat_half=False,
                max_steps=None,
                kinds_seen={"decode": len(raw_waves)},
                skipped_records=0,
            )
            res = sim.simulate_arm(
                tr,
                arm="static_max",
                vram_budget_bytes=budget_b,
                cost_model=preset.cost_model,
                policy=sim.PolicyConfig(),
                preset=preset,
                cards=preset.default_cards,
            )
            full_layers = sum(1 for c in res.final_layer_resident_counts.values() if c == preset.num_experts)
            partial_layers = sum(
                1 for c in res.final_layer_resident_counts.values() if 0 < c < preset.num_experts
            )
            self.assertEqual(full_layers, want_layers, msg=preset_name)
            self.assertEqual(partial_layers, 0, msg=preset_name)

        # glm54_1x2_k3 default budget must hold at least its mandatory P_min=9 whole layers.
        k3 = sim.PRESETS["glm54_1x2_k3"]
        k3_card_b = (k3.expert_bytes + k3.default_cards - 1) // k3.default_cards
        k3_layer_b = k3_card_b * k3.num_experts
        self.assertGreaterEqual(int(round(k3.default_vram_budget_gib * sim.GIB)) // k3_layer_b, k3.default_p_min)

    def test_mandatory_p_min_enforced_and_diagnostic_override_forces_fail(self) -> None:
        preset = sim.PRESETS["glm54_1x2_k3"]
        self.assertEqual(preset.default_p_min, 9)
        base = sim.generate_zipf_domain_shift_trace(
            num_layers=12, num_experts=preset.num_experts, topk=8, batch_rows=4, num_steps=300, num_phases=3, seed=1520
        )
        # Remap layer ids to valid routed layers of glm54_1x2_k3 (include looped layers 26..37)
        layer_map = {i: 26 + i for i in range(12)}
        steps = [
            [
                sim.WaveRecord(
                    step_idx=w.step_idx,
                    layer_id=layer_map[w.layer_id],
                    batch_rows=w.batch_rows,
                    ts_s=w.ts_s,
                    distinct_experts=w.distinct_experts,
                    route_counts=w.route_counts,
                    total_routes=w.total_routes,
                    kind=w.kind,
                    num_requests=w.num_requests,
                )
                for w in st
            ]
            for st in base.steps
        ]
        trace = sim.RouteTrace(
            name="glm54_k3_pmin",
            source_path="mem",
            format_name="jsonl",
            steps=steps,
            layers=[layer_map[i] for i in range(12)],
            num_experts=preset.num_experts,
            topk=8,
            has_timestamps=base.has_timestamps,
            recording_duration_s=base.recording_duration_s,
            duplicate_half_detected=False,
            duplicate_half_deduped=False,
            observed_visits_per_step={layer_map[k]: v for k, v in base.observed_visits_per_step.items()},
        )
        layer_b = preset.expert_bytes * preset.num_experts
        budget_ok = 10 * layer_b  # fits 10 >= 9 layers
        budget_small = 5 * layer_b  # fits 5 < 9 layers
        pol = sim.PolicyConfig(
            clock_mode="steps", tau_short_steps=30, tau_long_steps=200, hold_steps=10, pull_mib_per_wave=16.0
        )

        # Direct simulate_arm rejects below P_min (requested or budget-limited).
        with self.assertRaisesRegex(ValueError, "P_min=9"):
            sim.simulate_arm(
                trace,
                arm="adaptive_per_layer",
                vram_budget_bytes=budget_ok,
                cost_model=preset.cost_model,
                policy=pol,
                preset=preset,
                pinned_whole_layers=0,
            )
        with self.assertRaisesRegex(ValueError, "P_min=9"):
            sim.simulate_arm(
                trace,
                arm="adaptive_global",
                vram_budget_bytes=budget_small,
                cost_model=preset.cost_model,
                policy=pol,
                preset=preset,
                pinned_whole_layers=9,
            )

        # run_four_arm_replay rejects P below P_min and undersized budgets.
        with self.assertRaisesRegex(ValueError, "P_min"):
            sim.run_four_arm_replay(
                trace,
                vram_budget_bytes=budget_ok,
                small_vram_budget_bytes=None,
                cost_model=preset.cost_model,
                policy=pol,
                preset=preset,
                p_values=[0],
            )
        with self.assertRaisesRegex(ValueError, "P_min"):
            sim.run_four_arm_replay(
                trace,
                vram_budget_bytes=budget_small,
                small_vram_budget_bytes=None,
                cost_model=preset.cost_model,
                policy=pol,
                preset=preset,
                p_values=[9],
            )

        # Diagnostic override allows execution, emits prominent warning, and forces gate FAIL
        # even when adaptive improvement exceeds the 3% bar.
        rep_diag = sim.run_four_arm_replay(
            trace,
            vram_budget_bytes=budget_ok,
            small_vram_budget_bytes=None,
            cost_model=preset.cost_model,
            policy=pol,
            preset=preset,
            p_values=[0],
            allow_below_p_min=True,
        )
        self.assertGreaterEqual(rep_diag["arms"]["adaptive_global"].net_improvement_vs_static_max_pct, 3.0)
        self.assertFalse(rep_diag["gate"]["p_min_satisfied"])
        self.assertFalse(rep_diag["gate"]["arm3_passes"])
        self.assertFalse(rep_diag["gate"]["arm4_passes"])
        self.assertFalse(rep_diag["arms"]["adaptive_global"].passes_bar)
        self.assertTrue(any("BELOW MANDATORY P_min=9" in w for w in rep_diag["warnings"]))
        diag_text = sim.format_report_text(rep_diag)
        self.assertIn("[below P_min=9]", diag_text)
        self.assertIn("Arm3=FAIL | Arm4=FAIL", diag_text)

        # Undersized budget with allow_below_p_min also warns and forces FAIL instead of clamping to PASS.
        rep_small = sim.run_four_arm_replay(
            trace,
            vram_budget_bytes=budget_small,
            small_vram_budget_bytes=None,
            cost_model=preset.cost_model,
            policy=pol,
            preset=preset,
            allow_below_p_min=True,
        )
        self.assertEqual(rep_small["arms"]["adaptive_global"].pinned_whole_layers, 5)
        self.assertFalse(rep_small["gate"]["p_min_satisfied"])
        self.assertFalse(rep_small["gate"]["arm3_passes"])
        self.assertFalse(rep_small["gate"]["arm4_passes"])

        # Mixed P sweep [0, 9] with allow_below_p_min still forces overall deployment gate to FAIL.
        rep_mixed = sim.run_four_arm_replay(
            trace,
            vram_budget_bytes=budget_ok,
            small_vram_budget_bytes=None,
            cost_model=preset.cost_model,
            policy=pol,
            preset=preset,
            p_values=[0, 9],
            allow_below_p_min=True,
        )
        self.assertFalse(rep_mixed["gate"]["p_min_satisfied"])
        self.assertFalse(rep_mixed["gate"]["arm3_passes"])
        self.assertFalse(rep_mixed["gate"]["arm4_passes"])

        # CLI enforcement & --allow-below-p-min.
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "k3.jsonl"
            lines = [
                json.dumps({"step": w.step_idx, "layer": w.layer_id, "rows": w.batch_rows, "kind": "decode", "expert_ids": [e for e, c in w.route_counts for _ in range(c)]})
                for st in trace.steps[:20]
                for w in st
            ]
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            budget_ok_gib = budget_ok / sim.GIB
            budget_small_gib = budget_small / sim.GIB

            for bad_args in (
                ["--preset", "glm54_1x2_k3", "--vram-budget-gib", str(budget_ok_gib), "--p-min", "0", str(p)],
                ["--preset", "glm54_1x2_k3", "--vram-budget-gib", str(budget_ok_gib), "--p-values", "0", str(p)],
                ["--preset", "glm54_1x2_k3", "--vram-budget-gib", str(budget_small_gib), str(p)],
                ["--preset", "glm54_1x2_k3", "--vram-budget-gib", str(budget_ok_gib), "--sweep-p", "--p-max", "5", str(p)],
            ):
                err_buf = io.StringIO()
                with contextlib.redirect_stderr(err_buf), self.assertRaises(SystemExit) as ctx:
                    sim.main(bad_args)
                self.assertEqual(ctx.exception.code, 2, msg=bad_args)

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = sim.main(
                    [
                        "--preset",
                        "glm54_1x2_k3",
                        "--vram-budget-gib",
                        str(budget_small_gib),
                        "--sweep-p",
                        "--allow-below-p-min",
                        str(p),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("BELOW MANDATORY P_min=9", out_buf.getvalue())
            self.assertIn("[below P_min=9]", out_buf.getvalue())

    def test_write_binary_trace_rejects_ragged_wave(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "ragged.bin"
            with self.assertRaisesRegex(ValueError, "ragged binary wave"):
                sim.write_binary_trace(out, [(0, 0, 2, 1.0, [0, 1, 2])])
            self.assertFalse(out.exists())

    def test_cli_default_kinds_includes_benchmark_and_include_prefill_as_decode(self) -> None:
        parser = sim.build_arg_parser()
        default_kinds = {k.strip() for k in parser.parse_args([]).kinds.split(",")}
        self.assertIn("benchmark", default_kinds)

        with tempfile.TemporaryDirectory() as td:
            bench_path = Path(td) / "bench.jsonl"
            bench_lines = [
                json.dumps({"step": s, "layer": l, "rows": 2, "kind": "benchmark", "expert_ids": [0, 1, 2, 3]})
                for s in range(4)
                for l in (0, 1)
            ]
            bench_path.write_text("\n".join(bench_lines) + "\n", encoding="utf-8")
            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc = sim.main(["--preset", "custom", "--slots-budget", "8", "--expert-mib", "4", str(bench_path)])
            self.assertEqual(rc, 0)
            self.assertIn("steps=4 waves=8", out_buf.getvalue())

            prefill_path = Path(td) / "prefill_only.jsonl"
            prefill_lines = [
                json.dumps({"step": s, "layer": l, "rows": 4, "kind": "prefill", "expert_ids": [0, 1, 2, 3]})
                for s in range(4)
                for l in (0, 1)
            ]
            prefill_path.write_text("\n".join(prefill_lines) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "--include-prefill-as-decode"):
                sim.main(["--preset", "custom", "--slots-budget", "8", "--expert-mib", "4", str(prefill_path)])

            pf_buf = io.StringIO()
            with contextlib.redirect_stdout(pf_buf):
                rc = sim.main(
                    [
                        "--preset",
                        "custom",
                        "--slots-budget",
                        "8",
                        "--expert-mib",
                        "4",
                        "--include-prefill-as-decode",
                        str(prefill_path),
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("steps=4 waves=8", pf_buf.getvalue())
            self.assertNotIn("prefill_waves=", pf_buf.getvalue())

    def test_heterogeneous_expert_bytes_utility_preference(self) -> None:
        # Two cold candidates (e=10 small 4 MiB, e=11 large 16 MiB) get identical hits;
        # utility = rate * visits / slot_bytes must strictly prefer the smaller expert e=10!
        raw_waves = []
        for s in range(60):
            raw_waves.append(sim._RawWave(s, 0, 1, s * 0.05, sim.Counter([10, 11]), 2, 2, "decode", 1))
        trace = sim._finalize_trace(
            raw_waves,
            name="hetero",
            source_path="mem",
            format_name="synthetic",
            preset=None,
            dedup_repeat_half=False,
            max_steps=None,
            kinds_seen={"decode": len(raw_waves)},
            skipped_records=0,
            header_num_experts=16,
            header_topk=2,
        )
        exp_default = 8 * sim.MIB
        overrides = {(0, 10): 4 * sim.MIB, (0, 11): 16 * sim.MIB}
        # Only 2 total slots (1 active + 1 k_stage) -> only ONE of {10, 11} can be promoted!
        res = sim.simulate_arm(
            trace,
            arm="adaptive_global",
            vram_budget_bytes=2 * 16 * sim.MIB,
            cost_model=sim.CostModel(),
            policy=sim.PolicyConfig(k_stage=1, hold_steps=2, tau_short_steps=10, pull_mib_per_wave=16.0, max_in_flight=1),
            expert_bytes_default=exp_default,
            expert_bytes_override=overrides,
        )
        # Verify at least one swap happened and small expert (4 MiB) was pulled before 16 MiB
        self.assertGreaterEqual(res.total_swaps, 1)
        self.assertLess(res.mib_pulled, 20.0)


class TestFourArmWorkloadsAndCLI(unittest.TestCase):
    def test_zipf_domain_shift_beats_static_max_by_at_least_3pct(self) -> None:
        trace = sim.generate_zipf_domain_shift_trace(
            num_layers=8, num_experts=96, topk=4, batch_rows=4, num_steps=450, num_phases=3, seed=1520
        )
        exp_b = 10 * sim.MIB
        budget = 2 * 96 * exp_b  # 25% of model
        cm = sim.CostModel()
        pol = sim.PolicyConfig(
            clock_mode="steps",
            tau_short_steps=40,
            tau_long_steps=300,
            hold_steps=15,
            k_stage=2,
            pull_mib_per_wave=4.0,
        )
        rep = sim.run_four_arm_replay(
            trace,
            vram_budget_bytes=budget,
            small_vram_budget_bytes=None,
            cost_model=cm,
            policy=pol,
            p_values=[0, 1],
            expert_bytes_default=exp_b,
        )
        arm3 = rep["arms"]["adaptive_per_layer"]
        arm4 = rep["arms"]["adaptive_global"]
        self.assertGreaterEqual(arm3.net_improvement_vs_static_max_pct, 3.0)
        self.assertGreaterEqual(arm4.net_improvement_vs_static_max_pct, 3.0)
        self.assertTrue(arm3.passes_bar)
        self.assertTrue(arm4.passes_bar)
        self.assertGreater(arm3.distinct_hit_rate_pct, rep["arms"]["static_max"].distinct_hit_rate_pct + 15.0)
        self.assertGreater(arm4.distinct_hit_rate_pct, rep["arms"]["static_max"].distinct_hit_rate_pct + 15.0)

    def test_flat_uniform_net_benefit_throttle_suppresses_churn(self) -> None:
        trace = sim.generate_uniform_trace(
            num_layers=8, num_experts=64, topk=4, batch_rows=4, num_steps=400, seed=1521
        )
        exp_b = 8 * sim.MIB
        # 2.5 layers of VRAM (160 slots): static_max & adaptive_global both have 2 full layers + 1 partial layer
        budget = 160 * exp_b
        cm = sim.CostModel()
        pol_throttled = sim.PolicyConfig(
            clock_mode="steps",
            tau_short_steps=20,
            tau_long_steps=120,
            hold_steps=10,
            throttle_eval_steps=25,
            throttle_min_swaps=4,
            k_stage=2,
            pull_mib_per_wave=4.0,
            enable_net_benefit_throttle=True,
        )
        pol_unthrottled = sim.PolicyConfig(
            clock_mode="steps",
            tau_short_steps=20,
            tau_long_steps=120,
            hold_steps=10,
            k_stage=2,
            pull_mib_per_wave=4.0,
            enable_net_benefit_throttle=False,
        )
        rep_t = sim.run_four_arm_replay(
            trace, vram_budget_bytes=budget, small_vram_budget_bytes=None, cost_model=cm, policy=pol_throttled, p_values=[0], expert_bytes_default=exp_b
        )
        rep_u = sim.run_four_arm_replay(
            trace, vram_budget_bytes=budget, small_vram_budget_bytes=None, cost_model=cm, policy=pol_unthrottled, p_values=[0], expert_bytes_default=exp_b
        )
        arm3_t = rep_t["arms"]["adaptive_per_layer"]
        arm3_u = rep_u["arms"]["adaptive_per_layer"]
        arm4_t = rep_t["arms"]["adaptive_global"]
        arm4_u = rep_u["arms"]["adaptive_global"]

        # Net-benefit throttle ratchets hysteresis toward 2.5x and sharply cuts uniform churn
        self.assertGreater(arm3_t.final_hysteresis, pol_throttled.hysteresis)
        self.assertLess(arm3_t.total_swaps * 2, arm3_u.total_swaps)
        self.assertGreater(arm4_t.final_hysteresis, pol_throttled.hysteresis)
        self.assertLessEqual(arm4_t.total_swaps, arm4_u.total_swaps)
        # Boundary guards + throttle keep full layers intact and regression vs static_max <= 0.5%
        self.assertEqual(arm4_t.final_layer_resident_counts[0], 64)
        self.assertEqual(arm4_t.final_layer_resident_counts[1], 64)
        self.assertGreaterEqual(arm4_t.net_improvement_vs_static_max_pct, -0.5)
        self.assertFalse(arm4_t.passes_bar)

    def test_multi_workload_gate_and_cli_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            trace_a = Path(td) / "single.jsonl"
            trace_b = Path(td) / "mixed.jsonl"
            out_json = Path(td) / "report.json"

            t1 = sim.generate_zipf_domain_shift_trace(num_layers=4, num_experts=64, topk=4, batch_rows=4, num_steps=220, seed=10)
            t2 = sim.generate_mixed_multidomain_trace(num_layers=4, num_experts=64, topk=4, batch_rows=8, num_steps=220, seed=20)
            for path, tr in ((trace_a, t1), (trace_b, t2)):
                lines = []
                for st in tr.steps:
                    for w in st:
                        ids = [e for e, c in w.route_counts for _ in range(c)]
                        lines.append(
                            json.dumps(
                                {
                                    "time": w.ts_s,
                                    "layer": w.layer_id,
                                    "rows": w.batch_rows,
                                    "kind": "decode",
                                    "expert_ids": ids,
                                    "num_requests": w.num_requests,
                                }
                            )
                        )
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = sim.main(
                    [
                        "--preset",
                        "custom",
                        "--slots-budget",
                        "64",
                        "--expert-mib",
                        "8",
                        "--tau-short-steps",
                        "25",
                        "--tau-long-steps",
                        "150",
                        "--hold-steps",
                        "10",
                        "--p-values",
                        "0,1",
                        "--json-out",
                        str(out_json),
                        f"single={trace_a}",
                        f"mixed={trace_b}",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertIn("Joint Multi-Workload Gate", buf.getvalue())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(data["workloads"]), 2)
            self.assertIsNotNone(data["joint_gate"])
            self.assertTrue(data["joint_gate"]["recommend_online_policy"])
            self.assertTrue(data["joint_gate"]["arm3_joint_pass"])
            self.assertTrue(data["joint_gate"]["arm4_joint_pass"])


if __name__ == "__main__":
    unittest.main()
