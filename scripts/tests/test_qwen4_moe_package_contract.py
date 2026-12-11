"""Fail-closed dormant package tests; no invented passing reference or receipts."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"python/reference"))
from families.qwen4_moe import qualification as q, sources


class PackageContract(unittest.TestCase):
    def test_root_and_diagnostic_refusal(self):
        self.assertEqual(q.TOKENIZER_SHA,"6f83268fdc3ada3a0d708a1a9547e803aa75ce1c35b1c4736a49f6078f2cf927")
        spec=importlib.util.spec_from_file_location("pack",ROOT/"scripts/bench/package-reference-only-fidelity.py")
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        panel={"family":"qwen4_moe"}
        self.assertEqual(module.reference_precision({"root_arithmetic":sources.ROOT_ARITHMETIC},panel),
                         "BF16 checkpoint (F32 computation)")
        with self.assertRaisesRegex(ValueError,"root arithmetic"):
            module.reference_precision({},panel)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"diagnostic"):
                q.expected_source_identity(Path(d),{"diagnostic_only":True},panel)
            with self.assertRaisesRegex(ValueError,"exclusive native F32"):
                q.expected_source_identity(Path(d),{"diagnostic_only":False},panel)

    def test_missing_sparse_cast_and_payload_refused(self):
        # Rejections of incomplete claims only, never generate a fake oracle.
        with self.assertRaisesRegex(ValueError,"LFS inventory"):
            sources.locked_payload_inventory(sources.FP8_LOCK)
        with self.assertRaisesRegex(ValueError,"sparse QSA source"):
            q.validate_sparse({}, {}, {}, directory=ROOT)
        with self.assertRaisesRegex(ValueError,"incomplete live"):
            q.validate_cast({}, {}, {"set_sha256":"not a sealed set"})
        with self.assertRaises(ValueError):
            q.validate_own_text({"schema":"cuteafd.bench.reference/1"})

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_TEST_SNAPSHOT"),"actual metadata optional")
    def test_actual_original_identity(self):
        self.assertEqual(sources.verify_metadata(os.environ["QWEN4_MOE_TEST_SNAPSHOT"]),q.IDENTITY)

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_TEST_HISTORICAL_PILOT"),"actual historic ID fixture optional")
    def test_turn_digest_codec_on_actual_pilot_ids(self):
        # Old native-FP8 real pilot is only an ID codec fixture; not a BF16
        # source, Standard panel, or valid Stage2 proof.
        pilot=json.loads(Path(os.environ["QWEN4_MOE_TEST_HISTORICAL_PILOT"]).read_text())
        prompt,generated=pilot["prompt_ids"],pilot["generated_ids"]
        raw=q.digest({"generated":generated,"prompt_sha256":q.digest(prompt)})
        eve=q.turn_evidence(prompt,generated,{"raw_response_sha256":raw})
        self.assertEqual(eve["raw_response_sha256"],raw)
        with self.assertRaisesRegex(ValueError,"native generated reply"):
            q.turn_evidence(prompt,generated[:-1],{"raw_response_sha256":raw})


if __name__=="__main__":
    unittest.main()
