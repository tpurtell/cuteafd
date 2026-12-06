"""Validate the MTP reference contract on CPU. No model activations are generated."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference/families/qwen4_moe"))
import mtp_lossless as lossless
import mtp_oracle as mtp
import mtp_replay as replay


class StateContract(unittest.TestCase):
    def test_other_checkpoint_refused_before_io(self):
        with self.assertRaisesRegex(ValueError, "official snapshot revision"):
            mtp.audit(Path("qwen4_exp"))

    def test_actual_weight_group_multiplicity(self):
        keys = mtp.expanded_layout()
        self.assertEqual(len(keys), 1567)
        self.assertEqual(keys["mtp.layers.0.mlp.experts.255.down_proj.weight_scale_inv"], {"dtype":"F32","shape":[16,4]})
        self.assertEqual(keys["mtp.pre_fc_norm_hidden.weight"]["shape"], [8192])

    def test_replay_cannot_drop_state_owners(self):
        layout = {"schema":"cuteafd.qwen4-moe.replay-layout/1","stages":{s:{} for s in replay.STAGES}}
        with self.assertRaisesRegex(ValueError, "required|incomplete"):
            replay.validate_layout(layout, 2, 1)

    def test_positions_are_exact_generated_row_coordinates(self):
        # Published input IDs exercise indexing only. This is not a generated trajectory.
        sequence = mtp.LOCK["pilot_input_ids"]
        self.assertEqual(replay.alignment(sequence, 10, 15, 3, 1, 2), (sequence[:16], sequence[16:18]))
        for cut in [(8, 3, 1, 1), (15, 3, 4, 1), (len(sequence)-1, 3, 1, 2), (15, 1, 1, 0)]:
            with self.assertRaisesRegex(ValueError, "outside"):
                replay.alignment(sequence, 10, *cut)

    def test_an_unsealed_pilot_cannot_supply_inputs(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path/"pilot.json").write_bytes(b"{}")
            # Invalid pilot metadata is not a reference fixture. Even when
            # vendor dependencies are unavailable, seal checks must win.
            with patch.dict(sys.modules, {"torch": None, "safetensors": None}):
                with self.assertRaisesRegex(ValueError, "sealed receipt"):
                    mtp.inspect_pilot(path)
                with self.assertRaisesRegex(ValueError, "sealed receipt"):
                    mtp.inspect_pilot(path, hashlib.sha256(b"changed").hexdigest())


class LosslessEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Exercise the wire format with a real archived ten-case probe pair.
        # Its server identity must always fail the Qwen4 MoE qualification gate.
        fixture = ROOT / "benchmarks/qwen3_5/2026-11-15-tp2-qualification-2rtx-dspark/report.json"
        cls.report = json.loads(fixture.read_bytes())
        cls.cases = json.loads(lossless.CASES.read_bytes())
        panel = next(p for p in cls.report["panels"] if p["id"] == "spec_lossless_set")
        cls.evidence = panel["passes"][0]["evidence"]
        cls.engine = cls.report["server"]["family"]

    def test_real_case_pairs_and_foreign_checkpoint(self):
        for case in self.cases:
            lossless.check_case(case, self.evidence[case["id"]], self.engine)
        with self.assertRaisesRegex(ValueError, "target identity"):
            lossless.check(self.report)

    def test_incomplete_matching_arms_and_divergence_fail(self):
        case = self.cases[0]
        for corruption, message in [("short", "missing generated tokens"), ("gap", "incomplete generated rows"),
                                    ("duplicate", "duplicate generated position"), ("no_hash", "invalid raw f32"),
                                    ("token", "emitted token differs"), ("logit", "target logit hash differs")]:
            with self.subTest(corruption=corruption):
                e = copy.deepcopy(self.evidence[case["id"]])
                for arm in ("on", "off"):
                    rows = e[arm]["rows"]
                    if corruption == "short":
                        e[arm]["generated"].pop()
                    elif corruption == "gap":
                        rows.pop()
                    elif corruption == "duplicate":
                        rows[-1]["position"] = rows[0]["position"]
                    elif corruption == "no_hash":
                        rows[-1]["hash"] = ""
                    elif arm == "on" and corruption == "token":
                        e[arm]["generated"][-1] ^= 1
                    elif arm == "on" and corruption == "logit":
                        rows[-1]["hash"] = f"{int(rows[-1]['hash'], 16) ^ 1:016x}"
                with self.assertRaisesRegex(ValueError, message):
                    lossless.check_case(case, e, self.engine)


@unittest.skipUnless(os.environ.get("QWEN4_REFERENCE_SNAPSHOT"), "requires actual official checkpoint/source")
class OfficialSource(unittest.TestCase):
    def test_header_proof_and_meta_hook_geometry(self):
        import torch
        import transformers
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeForConditionalGeneration, Qwen4MoeTextGatedResidual,
        )
        snapshot = Path(os.environ["QWEN4_REFERENCE_SNAPSHOT"])
        audit = mtp.audit(snapshot)
        self.assertEqual(audit["weight_payload_bytes_read"], 0)
        self.assertEqual(audit["mtp_tensor_counts"], {"BF16":29,"F32":768,"F8_E4M3":768})
        self.assertEqual(audit["mtp_stored_bytes"], {"BF16":106636800,"F32":196608,"F8_E4M3":805306368})
        self.assertFalse(audit["independent_mtp_forward"])
        module = Path(transformers.__file__).parent / "models/qwen4_moe/modeling_qwen4_moe.py"
        self.assertEqual(mtp.digest(module), mtp.LOCK["transformers_files"]["models/qwen4_moe/modeling_qwen4_moe.py"])
        self.assertIn(r"^mtp\.", Qwen4MoeForConditionalGeneration._keys_to_ignore_on_load_unexpected)
        cfg = transformers.AutoConfig.from_pretrained(snapshot, local_files_only=True).text_config
        with torch.device("meta"):
            mixer = Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        for key, param in mixer.named_parameters():
            self.assertTrue(param.is_meta)
            self.assertEqual(list(param.shape), mtp.expanded_layout()["mtp.hyper_connection_mixer."+key]["shape"])
        self.assertEqual((mixer.hc_count, mixer.hidden_size), (4,2048))


if __name__ == "__main__":
    unittest.main()
