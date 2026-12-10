"""CPU-only protocol rejection tests; no fake model-generated proof."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.qwen4_moe import generation_identity as gi, text, qualification as q


class GenerationIdentityContract(unittest.TestCase):
    def test_distinct_versions_and_dtype(self):
        self.assertNotEqual(gi.Precision.BF16.route, gi.Precision.F32.route)
        self.assertEqual(gi.Precision.BF16.value, "bfloat16")
        self.assertEqual(gi.Precision.F32.value, "float32")
        for dtype in (None, "bf16", "fp8", "float16"):
            with self.subTest(dtype=dtype):
                self.assertFalse(gi.valid_arm({"dtype": dtype}))
        # These incomplete receipts deliberately cannot pass either validator.
        for schema in (gi.SCHEMA, "cuteafd.qwen4_moe.greedy-pilot/1"):
            evidence = {"schema": schema, "passed": False, "binding": {}}
            with self.assertRaises(ValueError):
                gi.validate_identity(evidence, {})
            with self.assertRaises(ValueError):
                text.validate_pilot(evidence, {})
        with self.assertRaisesRegex(ValueError, "matching measured"):
            text.validate_pilot({"schema": gi.SCHEMA, "passed": True, "binding": {}}, {})
        with self.assertRaisesRegex(ValueError, "matching measured"):
            gi.validate_identity({"schema": "cuteafd.qwen4_moe.greedy-pilot/1",
                                  "passed": True, "binding": {}}, {})

    def test_arm_no_pilot_or_dtype_mix(self):
        # Protocol-level metadata only, not a qualified receipt or panel.
        arm = {"text_source": "hf", "dtype": "bfloat16",
               "generation_identity_schema": gi.SCHEMA,
               "generation_identity_sha256": hashlib.sha256(b"protocol fixture, not evidence").hexdigest(),
               "generation_route": gi.Precision.BF16.route,
               "in_request_cache": True, "do_sample": False,
               "source_pin": {"dtype": "bfloat16", "route": gi.Precision.BF16.route,
                   "use_cache": True, "prefix_cache": False, "do_sample": False,
                   "speculation": False}}
        self.assertTrue(gi.valid_arm(arm))  # arm shape only, not evidence qualification
        for changed in ({"dtype": "float32"}, {"greedy_pilot_sha256": arm["generation_identity_sha256"]},
                        {"generation_route": gi.Precision.F32.route},
                        {"in_request_cache": False}, {"generation_identity_schema": None}):
            self.assertFalse(gi.valid_arm({**arm, **changed}))
        self.assertFalse(gi.valid_arm({**arm, "source_pin": {**arm["source_pin"], "prefix_cache": True}}))
        self.assertFalse(gi.valid_arm({**arm, "source_pin": "not a binding"}))

    def test_client_fails_before_family_init(self):
        for receipt in ({"schema": gi.SCHEMA, "passed": False, "binding": {"dtype": "bfloat16"}},
                        {"schema": "cuteafd.qwen4_moe.greedy-pilot/1", "passed": True,
                         "binding": {"dtype": "float32"}}):
            with patch.object(gi.sources, "sealed_json", return_value=receipt):
                with self.assertRaises(ValueError):
                    gi.IdentityClient(None, None, snapshot=None, identity={}, device="cuda",
                                      lfs_lock=None, lfs_sha=None, runtime_lock=None, runtime_sha=None,
                                      pilot=None, pilot_sha=None, topup_b=0, precision="bfloat16")

    def test_distinct_evidence_files(self):
        self.assertEqual(q.FILES["generation_identity_sha256"], "generation-identity.json")
        self.assertEqual(q.FILES["generation_prompts_sha256"], "identity-prompts.json")
        self.assertNotIn("greedy_pilot_sha256", q.FILES)
        self.assertIn("sparse_receipt_sha256", q.FILES)
        self.assertIn("cast_trace_sha256", q.FILES)
        self.assertIn("legacy_reference_sha256", q.FILES)

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_9973_DIAGNOSTIC"), "actual sealed terminal logits optional")
    def test_row_identity_driver_protocol_with_actual_saved_bytes(self):
        import time
        from types import SimpleNamespace
        import torch
        from families.qwen4_moe.phase_trace import PhaseTrace
        directory = Path(os.environ["QWEN4_MOE_9973_DIAGNOSTIC"])
        manifest = (directory.parent / "SHA256SUMS").read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(),
                         "8b3c3f088dd01b1530c6696a8a2668da62d92a2026101b0b69de4aaaa9c6656b")
        entries = {str(Path(line.split()[-1])): line.split()[0] for line in manifest.decode().splitlines()}
        def load(name):
            raw = (directory / name).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entries["diagnostic/" + name])
            return torch.frombuffer(bytearray(raw), dtype=torch.float32)
        cached, replay = load("s6-cached-logits.bin"), load("s6-replay-logits.bin")
        self.assertEqual(int(cached.argmax()), int(replay.argmax()))
        self.assertFalse(torch.equal(cached, replay))

        class SavedRowDriver:
            # A dependency-injected protocol test using *existing* real row
            # bytes. Not a live model, new reference, or pilot.
            def __init__(self, row):
                self.value, self.initial_caches = row, []
                self.family = SimpleNamespace(trace=PhaseTrace())
            def row(self, ids, *, cache=None):
                self.initial_caches.append(cache)
                return self.value, object()

        driver = SavedRowDriver(cached)
        prompt = [760,1156,16561,264,4437,3296]  # prior actual accepted IDs
        first, hashes, _, _ = gi.generate(driver, prompt, 1, deadline=time.monotonic()+5, capture_hashes=True)
        expected = {"generated_ids": first, "logits_sha256": hashes}
        second, second_hashes, _, _ = gi.generate(driver,prompt,1,deadline=time.monotonic()+5,
                                                   capture_hashes=True,expected=expected)
        self.assertEqual((second,second_hashes),(first,hashes))
        self.assertEqual(driver.initial_caches,[None,None])
        driver.value = replay
        with self.assertRaisesRegex(ValueError,"same-route identity failed at token 0"):
            gi.generate(driver,prompt,1,deadline=time.monotonic()+5,capture_hashes=True,expected=expected)
        self.assertEqual(driver.initial_caches,[None,None,None])

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_9853_SUMMARY"), "actual sealed RED receipt optional")
    def test_actual_9853_red_remains_red(self):
        # Sealed real failure, never synthesize a passing receipt.
        path = Path(os.environ["QWEN4_MOE_9853_SUMMARY"])
        manifest = (path.parent / "SHA256SUMS").read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(),
                         "243afb2757e327668cf9543ca96b502f7896fdd5ee998b0edb779fb4a585e18e")
        expected = next(line.split()[0] for line in manifest.decode().splitlines()
                        if line.split()[-1] == "summary.json")
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), expected)
        summary = json.loads(path.read_bytes())
        failed = summary["parity_steps"][-1]
        self.assertEqual(failed["step"], 6)
        self.assertFalse(failed["passed"])
        self.assertGreater(failed["relative_logit_l2"], 1e-4)
        self.assertGreater(failed["kl"], 1e-6)
        # Actual RED stopped before a pilot receipt could complete.
        for validator in (text.validate_pilot, gi.validate_identity):
            with self.assertRaises(ValueError):
                validator(summary, {})
        # Isolate the untouched old metric gate using the actual failed
        # measured scalars/accepted prefix, not a success or new receipt.
        row = {"prompt_tokens": summary["prompt"]["native_prompt_tokens"],
               "generated_ids": summary["accepted_ids"],
               "requested_limit": len(summary["accepted_ids"]),
               "greedy_ids_equal": failed["cached_argmax"] == failed["replay_argmax"],
               "max_relative_logit_l2": failed["relative_logit_l2"],
               "max_kl": failed["kl"]}
        with self.assertRaisesRegex(ValueError, "numerical bound failed"):
            text.validate_pilot({"schema": "cuteafd.qwen4_moe.greedy-pilot/1",
                                 "passed": True, "binding": {}, "cases": [row]}, {})


if __name__ == "__main__":
    unittest.main()
