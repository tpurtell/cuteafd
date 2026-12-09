"""Pure CPU component contracts; these never load model weights or create fidelity goldens."""
import ast
import hashlib
import math
import json
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.qwen4_moe import sources, model


class SourceContract(unittest.TestCase):
    def test_canonical_root_and_cast_ledger(self):
        self.assertNotEqual(sources.CHECKPOINT, sources.FP8_LOCK["checkpoint"])
        self.assertEqual(len(sources.SHARDS), 33)
        ledger = json.loads(Path(sources.__file__).with_name("f32-cast-ledger.json").read_text())
        self.assertEqual(ledger["modeling_sha256"], sources.FP8_LOCK["transformers_files"]
                         ["models/qwen4_moe/modeling_qwen4_moe.py"])
        self.assertTrue(ledger["casts"])
        self.assertTrue(all(row["output"] != "review required" for row in ledger["casts"]))

    def test_lock_digest_fails_closed(self):
        path = Path(sources.__file__).with_name("reference-lock.json")
        with self.assertRaisesRegex(ValueError, "lock digest"):
            sources.sealed_json(path, "0" * 64)
        with self.assertRaisesRegex(ValueError, "BF16 root"):
            sources.verify_snapshot(Path(sources.REVISION), path, sources.sha256(path))


try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "CPU Torch unavailable")
class ComponentContract(unittest.TestCase):
    def test_determinism(self):
        receipt = model.configure_f32()
        self.assertEqual(receipt["cublas_workspace_config"], ":4096:8")
        self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertTrue(torch.backends.cudnn.deterministic)
        self.assertFalse(torch.backends.cudnn.benchmark)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)

    def test_fixed_conv_both_dilations(self):
        # Explicit arithmetic fixture (not a checkpoint/model/quality fixture).
        x = torch.arange(2 * 640, dtype=torch.float32).reshape(1, 2, -1) / 128
        weight = torch.tensor([[.125, -.25, .5, .25], [.25, .5, -.25, .125]])
        def eager(hidden, weight, bias=None, activation=None, dilation=1, **kwargs):
            return F.conv1d(hidden, weight[:, None], bias, padding=(weight.shape[-1]-1)*dilation,
                            dilation=dilation, groups=2)[..., :hidden.shape[-1]]
        for d in (1, 3):
            tiled = model.fixed_conv(eager)
            short, long = tiled(x[..., :576], weight, dilation=d), tiled(x, weight, dilation=d)
            self.assertTrue(torch.equal(short, long[..., :576]))
            torch.testing.assert_close(long, eager(x, weight, dilation=d), rtol=1e-6, atol=1e-6)

    def test_sequential_experts_order(self):
        # Three real mathematical expert inputs and different per-token route order.
        ex = SimpleNamespace(num_experts=3, act_fn=F.silu,
            gate_up_proj=torch.arange(24, dtype=torch.float32).reshape(3, 4, 2)/16,
            down_proj=torch.arange(12, dtype=torch.float32).reshape(3, 2, 2)/8)
        x = torch.tensor([[.25, .5], [-.5, .75]])
        ids = torch.tensor([[2, 0, 1], [1, 2, 0]])
        weights = torch.tensor([[.5, .125, .375], [.25, .5, .25]])
        result = model.ordered_experts(ex, x, ids, weights)
        self.assertTrue(torch.equal(result, model.ordered_experts(ex, x, ids.flip(-1), weights.flip(-1))))
        expected = []
        for token, row in enumerate(x):
            val = torch.zeros_like(row)
            for e in range(3):
                gate, up = F.linear(row, ex.gate_up_proj[e]).chunk(2)
                w = weights[token, (ids[token] == e).nonzero().item()]
                val = val + F.linear(F.silu(gate)*up, ex.down_proj[e])*w
            expected.append(val)
        torch.testing.assert_close(result, torch.stack(expected), rtol=1e-6, atol=1e-6)

    def test_partial_attention_extent(self):
        from families.muse_spark.model import causal_tiles
        calls = []
        def eager(module, q, k, v, mask, scaling, dropout=0., **kwargs):
            calls.append((q.shape[-2], k.shape[-2]))
            return ((q @ k.transpose(-1,-2) * scaling + mask).softmax(-1) @ v).transpose(1,2), None
        tiled = causal_tiles(eager)
        base = torch.arange(640*4, dtype=torch.float32).reshape(1,1,640,4) / 4096
        mask = torch.full((1,1,640,640), torch.finfo(torch.float32).min).triu(1)
        module = SimpleNamespace(training=False)
        short = tiled(module, base[:,:,:576], base[:,:,:576], base[:,:,:576], mask[:,:,:576,:576], .5)[0]
        a = list(calls); calls.clear()
        long = tiled(module, base, base, base, mask, .5)[0]
        self.assertEqual(a, calls)
        self.assertEqual(calls[-1], (128,640))
        self.assertTrue(torch.equal(short, long[:,:576]))


@unittest.skipIf(torch is None or not os.environ.get("QWEN4_MOE_TEST_VENDOR_SOURCE"),
                 "pinned vendor source optional for CPU component parity")
class PinnedVendorComponents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Compile selected exact function/class bodies; remove only unavailable
        # HF decorators. This is a component unit test, not a vendor runtime or
        # actual checkpoint qualification.
        path = Path(os.environ["QWEN4_MOE_TEST_VENDOR_SOURCE"])
        if sources.sha256(path) != sources.FP8_LOCK["transformers_files"]["models/qwen4_moe/modeling_qwen4_moe.py"]:
            raise ValueError("component fixture must be the exact pinned vendor source")
        names = {"Qwen4MoeTextRMSNorm", "Qwen4MoeTextQSAIndexer", "rotate_half",
                 "apply_rotary_pos_emb", "prepare_compression_groups", "select_compression_indices",
                 "select_topk_indices", "l2norm", "torch_chunk_gated_delta_rule",
                 "repeat_kv", "eager_attention_forward"}
        parsed = ast.parse(path.read_text())
        selected = []
        for node in parsed.body:
            if getattr(node, "name", None) in names:
                node.decorator_list = []
                if isinstance(node, ast.ClassDef):
                    for member in node.body:
                        if isinstance(member, ast.FunctionDef):
                            member.decorator_list = []
                selected.append(node)
        if {node.name for node in selected} != names:
            raise ValueError("vendor source definitions differ")
        module = ast.Module(body=[ast.parse("from __future__ import annotations").body[0], *selected],
                            type_ignores=[])
        ns = {"torch":torch, "nn":torch.nn, "F":F, "math":math,
              "is_torchdynamo_exporting":lambda:False}
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), ns)
        cls.ref = SimpleNamespace(**ns)
        cls.ns = ns
        model.configure_f32()

    def test_vendor_gdn_chunk_geometry(self):
        from torch import arange
        f = self.ref.torch_chunk_gated_delta_rule
        q = (arange(1*640*2*4, dtype=torch.float32).reshape(1,640,2,4)%19-9)/16
        k, v = q.roll(1,-1), q.roll(3,1)
        g = q[...,0].abs()*-.02
        beta = q[...,1].sigmoid()
        adapted = model.fixed_chunk(f)
        short = adapted(q[:,:576],k[:,:576],v[:,:576],g[:,:576],beta[:,:576],
                         use_qk_l2norm_in_kernel=True)[0]
        long = adapted(q,k,v,g,beta,use_qk_l2norm_in_kernel=True)[0]
        self.assertTrue(torch.equal(short, long[:,:576]))
        official = f(q,k,v,g,beta,use_qk_l2norm_in_kernel=True)[0]
        torch.testing.assert_close(long,official,rtol=2e-5,atol=2e-6)

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_TEST_HEADER_INVENTORY"), "actual header inventory optional")
    def test_official_meta_tensor_inventory(self):
        # Constructor-only actual source metadata parity against original
        # checkpoint headers. No model payloads or vendor distribution claim.
        from families.qwen4_moe.f32_golden import Family
        src = Path(os.environ["QWEN4_MOE_TEST_VENDOR_SOURCE"])
        inventory = json.loads(Path(os.environ["QWEN4_MOE_TEST_HEADER_INVENTORY"]).read_text())
        self.assertTrue(inventory["metadata_only"])
        self.assertEqual(inventory["headers_sha256"],sources.HEADERS_SHA256)
        names = {"Qwen4MoeTextRMSNorm", "Qwen4MoeTextRMSNormGated", "Qwen4MoeTextGatedDeltaNet",
                 "Qwen4MoeTextMLP","Qwen4MoeTextExperts","Qwen4MoeTextTopKRouter",
                 "Qwen4MoeTextSparseMoeBlock","Qwen4MoeTextNGramEmbedding","Qwen4MoeTextPLELayer",
                 "Qwen4MoeTextAttention","Qwen4MoeTextQSAIndexer","Qwen4MoeTextGatedResidual",
                 "Qwen4MoeTextDecoderLayer","_splitmix64","_build_layer_multipliers","_is_prime",
                 "_find_nth_prime_after"}
        selected=[]
        for node in ast.parse(src.read_text()).body:
            if isinstance(node, ast.Assign) and all(isinstance(t,ast.Name) and
                t.id in {"_MASK64","_SPLITMIX_GAMMA","_SPLITMIX_M1","_SPLITMIX_M2","_PRIME_1"} for t in node.targets):
                selected.append(node)
            if getattr(node,"name",None) in names:
                node.decorator_list=[]
                if isinstance(node,ast.ClassDef):
                    for member in node.body:
                        if isinstance(member,ast.FunctionDef):
                            member.decorator_list=[]
                selected.append(node)
        ns={"torch":torch,"nn":torch.nn,"F":F,"math":math,
            "ACT2FN":{"silu":F.silu,"sigmoid":torch.sigmoid},
            "GradientCheckpointingLayer":torch.nn.Module}
        mod=ast.Module(body=[ast.parse("from __future__ import annotations").body[0],*selected],type_ignores=[])
        exec(compile(ast.fix_missing_locations(mod),str(src),"exec"),ns)
        family=object.__new__(Family)
        family.reference=SimpleNamespace(**ns)
        cfg=inventory["config"]["text_config"]
        # These constructor-only defaults affect no parameter shape; persisted ngram buffers are loaded from checkpoint at runtime.
        family.config=SimpleNamespace(**{"norm_topk_prob":True,"seed":0,**cfg})
        family.layers=cfg["num_hidden_layers"]
        family.checkpoint=SimpleNamespace(index=inventory["index"],
            descriptor=lambda name:(inventory["index"][name],inventory["descriptors"][name]))
        family.check_all()

    def test_vendor_qsa_partial_and_sparse(self):
        from shape_invariant import fixed_index_topk, linear
        cfg = SimpleNamespace(indexer_n_heads=4,indexer_kv_heads=1,indexer_head_dim=8,
              indexer_budget=2048,indexer_compress_ratio=4,hidden_size=16,rms_norm_eps=1e-6)
        torch.manual_seed(47)
        qsa = self.ref.Qwen4MoeTextQSAIndexer(cfg, 3).eval()
        features = torch.randn(1,2560,16)
        angle = torch.arange(2560).float().view(1,-1,1)*torch.tensor([.013,.033])
        cos = torch.cat((angle.cos(),angle.cos()),-1)
        sin = torch.cat((angle.sin(),angle.sin()),-1)
        official_topk = self.ns["select_topk_indices"]
        self.ns["select_topk_indices"] = lambda scores,budget: official_topk(scores,budget,deterministic=True)
        original_linear = F.linear
        def canonical(t):
            return t.sort(-1).values
        with torch.inference_mode():
            try:
                official = qsa(features,(cos,sin),torch.arange(2561))
                def topk(scores,budget):
                    result=fixed_index_topk(scores,budget)
                    return result.indices.masked_fill(result.values == -float("inf"), -1)
                self.ns["select_topk_indices"] = topk
                F.linear = linear
                tiled=model.fixed_qsa(self.ref)
                def run(n):
                    return tiled(qsa,features[:,:n],(cos[:,:n],sin[:,:n]),torch.arange(n+1))
                a,b,long=run(576),run(640),run(2560)
                self.assertTrue(torch.equal(a,b[:,:576]))
                self.assertTrue(torch.equal(canonical(long),canonical(official)))
                self.assertTrue((long[0,-1]>=0).sum().item() < 2560)
                self.assertEqual((long[0,-1]>=0).sum().item(),2048)
            finally:
                F.linear=original_linear
                self.ns["select_topk_indices"]=official_topk


if __name__ == "__main__":
    unittest.main()
