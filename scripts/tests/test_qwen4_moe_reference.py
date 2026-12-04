"""CPU integration checks against the official offline snapshot and vendor environment."""
import importlib.util
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

REFERENCE = Path(__file__).resolve().parents[2] / "python/reference"
spec = importlib.util.spec_from_file_location("qwen4_moe_golden", REFERENCE / "families/qwen4_moe/golden.py")
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)


class Qwen4MoeIdentity(unittest.TestCase):
    def test_previous_family_revision_refused_before_loading(self):
        with self.assertRaisesRegex(ValueError, "official revision"):
            golden.checkpoint(Path("/qwen4_exp"), False)

    def test_modified_files_rejected(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "source digest mismatch: config.json"):
                golden.verify_files(root, {"config.json": golden.LOCK["snapshot_files"]["config.json"]})


@unittest.skipUnless(os.environ.get("QWEN4_REFERENCE_SNAPSHOT"), "requires official pinned snapshot")
class Qwen4MoeCheckpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = Path(os.environ["QWEN4_REFERENCE_SNAPSHOT"])
        cls.identity = golden.checkpoint(cls.snapshot, False)

    def test_native_chat_example_matches_vendor_document(self):
        tokenizer = golden.load_tokenizer(self.snapshot)
        section = (self.snapshot / "README-tokenizer.md").read_text().split("The following content should be printed:", 1)[1]
        documented = [int(n) for n in re.findall(r"^\s*(\d+) '", section.split("```")[1], re.MULTILINE)]
        self.assertEqual(golden.example(tokenizer), documented)
        self.assertEqual(len(documented), 36)
        self.assertEqual(documented.count(248068), 1)
        self.assertEqual(self.identity["tensor_dtypes"], {"F8_E4M3": 31616, "F32": 31488, "BF16": 1254, "I64": 3})

    def test_official_quantizer_constructs_native_meta_model(self):
        import torch
        from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
        from transformers.quantizers import AutoHfQuantizer
        from transformers.integrations.finegrained_fp8 import FP8Embedding, FP8Experts

        config = Qwen4MoeConfig.from_pretrained(self.snapshot, local_files_only=True)
        with torch.device("meta"):
            model = Qwen4MoeForConditionalGeneration(config)
            quantizer = AutoHfQuantizer.from_config(config.quantization_config, pre_quantized=True)
            quantizer.preprocess_model(model, dtype=torch.bfloat16)
        layers = model.model.language_model.layers
        self.assertEqual(len(layers), 40)
        for layer in layers:
            expert = layer.mlp.experts
            self.assertIsInstance(expert, FP8Experts)
            self.assertEqual(tuple(expert.gate_up_proj.shape), (256, 1024, 2048))
            self.assertEqual(tuple(expert.down_proj.shape), (256, 2048, 512))
            self.assertEqual(expert.gate_up_proj.dtype, torch.float8_e4m3fn)
            self.assertEqual(expert.down_proj_scale_inv.dtype, torch.float32)
        ple = layers[1].ple.ple_embedding.ngram_embedding
        self.assertIsInstance(ple, FP8Embedding)
        self.assertEqual(tuple(ple.weight.shape), (128 * 1250028, 128))
        self.assertEqual(ple.weight.dtype, torch.float8_e4m3fn)
        self.assertTrue(all(p.is_meta for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
