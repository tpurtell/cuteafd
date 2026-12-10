"""Actual step-6 fixture metadata and optional pinned CPU component checks.

No fabricated logits, reference rows, full model, or GPU.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"python/reference"), str(ROOT/"python/tools/lib"), str(ROOT/"scripts/tests")]
from families.qwen4_moe import e32_localization as loc, model, sources, text

PROMPTS = os.environ.get("QWEN559_E32_PROMPTS")
TERMINAL = os.environ.get("QWEN559_E32_TERMINAL")
SNAP = os.environ.get("QWEN559_E32_SNAPSHOT")
RUNTIME = os.environ.get("QWEN559_E32_RUNTIME")
try:
    import torch
except ImportError:
    torch = None


class FixtureMetadata(unittest.TestCase):
    def test_inventory_has_hard_bound(self):
        plan = loc.fixture()
        self.assertEqual(tuple(plan["fixed_supplied_suffix"]), loc.SUFFIX)
        self.assertNotIn(loc.SENTINEL_ID, loc.SUFFIX)
        self.assertEqual(plan["prior_qualification"], "RED")
        spec = loc.inventory(16)
        self.assertEqual(len([k for k in spec if k.endswith(".qsa_ids")]), 10)
        self.assertEqual(len([k for k in spec if k.endswith(".input")]), 40)
        self.assertLessEqual(4*sum(p.nbytes for p in spec.values()), loc.RAW_CAP)
        rows = plan["prior_observations"]
        self.assertEqual([r["step"] for r in rows], list(range(7)))
        self.assertEqual([r["prior_passed"] for r in rows], [True]*6+[False])
        self.assertGreater(rows[-1]["prior_relative_logit_l2"], 1e-4)
        self.assertGreater(rows[-1]["prior_kl"], 1e-6)
        with self.assertRaises(ValueError):
            text.validate_pilot({"schema":loc.SCHEMA,"passed":False}, {})

    @unittest.skipUnless(PROMPTS and TERMINAL, "requires sealed actual prompt and terminal artifacts")
    def test_real_prior_trace_binding(self):
        plan = loc.fixture()
        case = loc.prompt_case(Path(PROMPTS))
        self.assertEqual(case["native_prompt_sha256"], plan["prompt"]["native_prompt_sha256"])
        for name in ("summary.json","pilot.json.phases.jsonl"):
            self.assertEqual(sources.sha256(Path(TERMINAL)/name),plan["sealed_inputs"]["terminal-9853/"+name])
        trace=[json.loads(line) for line in (Path(TERMINAL)/"pilot.json.phases.jsonl").read_bytes().splitlines()]
        rows=[r for r in trace if r["phase"]=="parity_step"]
        self.assertEqual(len(rows),7)
        for i,(old,new) in enumerate(zip(rows,plan["prior_observations"],strict=True)):
            self.assertEqual(old["prefix_sha256"],new["expected_prefix_sha256"])
            self.assertEqual(old["generated_ids"],list(loc.SUFFIX[:min(i+1,6)]))
            for metric in ("kl","relative_logit_l2"):
                self.assertEqual(old[metric],new["prior_"+metric])
            self.assertEqual(old["cached_argmax"],new["prior_observed_equal_argmax"])

    def test_empty_is_incomplete_and_metadata_errors_fail_closed(self):
        plan=loc.fixture()
        spec=loc.inventory(16)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)/"raw"
            a=loc.Artifact(d)
            metrics,missing=loc.paired_metrics(d,spec,plan)
            self.assertFalse(metrics)
            self.assertEqual(len(missing),2*len(spec))
            # Only a malformed metadata record, not a synthesized score row.
            row={"step":7,"arm":"cached","point":"logits"}
            a.write("rows.jsonl",json.dumps(row).encode()+b"\n")
            with self.assertRaises(ValueError):
                loc.read_rows(d,spec,plan)
            with self.assertRaises(ValueError):
                a.write("overflow", b"x"*(loc.RAW_CAP+1), raw=True)
            self.assertFalse((d/"overflow").exists())


@unittest.skipUnless(torch is not None and SNAP and PROMPTS and RUNTIME,
                     "requires actual pinned CPU vendor runtime, snapshot and prompt")
class ActualReducedPrefix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from checkpoint_tokenizer import load_tokenizer
        from fidelity_generation import ChatRenderer
        from families.muse_spark.model import Checkpoint
        from safetensors import safe_open
        from transformers.models.qwen4_moe import modeling_qwen4_moe as vendor
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        import test_qwen4_moe_cache_components as existing

        cls.plan=loc.fixture()
        cls.snap=Path(SNAP)
        sources.verify_vendor(Path(RUNTIME),cls.plan["sealed_inputs"]["runtime-lock.json"])
        sources.verify_metadata(cls.snap)
        cls.prompt=loc.bind_prompt(ChatRenderer(load_tokenizer(cls.snap,chat=True)).prompt(
            loc.prompt_case(Path(PROMPTS))["body"]),cls.plan)
        cls.ids=torch.tensor([cls.prompt[-21:]+list(loc.SUFFIX)],dtype=torch.int64)
        cls.vendor=vendor
        cls.config=Qwen4MoeTextConfig(**json.loads((cls.snap/"config.json").read_bytes())["text_config"])
        cls.config._attn_implementation="eager"
        cls.config._experts_implementation="eager"
        cls.cp=Checkpoint(cls.snap)
        cls.load=existing.RealVendorCacheComponents.load
        model.configure_f32()
        name=model.PREFIX+"embed_tokens.weight"
        shard,_=cls.cp.descriptor(name)
        with safe_open(str(cls.snap/shard),framework="pt",device="cpu") as h:
            view=h.get_slice(name)
            cls.x=torch.stack([view[i:i+1][0].float() for i in cls.ids[0].tolist()])[None]

    def test_prompt_binding_negative_metadata(self):
        self.assertEqual(tuple(self.ids[0,-6:].tolist()),loc.SUFFIX)
        for key,change in (("fixed_supplied_suffix",list(reversed(loc.SUFFIX))),("stop_after_step",7)):
            plan=copy.deepcopy(self.plan)
            plan[key]=change
            with self.assertRaises(ValueError):
                loc.bind_prompt(self.prompt,plan)
        plan=copy.deepcopy(self.plan)
        plan["prior_observations"][6]["expected_prefix_sha256"]=plan["prior_observations"][5]["expected_prefix_sha256"]
        with self.assertRaises(ValueError):
            loc.bind_prompt(self.prompt,plan)

    def test_real_terminal_component_and_owned_row(self):
        # Reduced genuine 21+6 history, never claims full-model equivalence.
        idx=self.config.layer_types.index("linear_attention")
        m=self.load(lambda:self.vendor.Qwen4MoeTextGatedDeltaNet(self.config,idx),idx,"linear_attn")
        with torch.inference_mode():
            cache=self.vendor.DynamicCache(config=self.config)
            m(self.x[:,:21],cache=cache)
            for i in range(21,27):
                got=m(self.x[:,i:i+1],cache=cache)
                replay=m(self.x[:,:i+1],cache=None)
                if i<25:
                    continue
                # Actual reduced component tensors; no fabricated model rows.
                point=loc.Point(2048)
                a=loc.terminal(got,point,1)
                b=loc.terminal(replay,point,i+1)
                self.assertTrue(torch.equal(a,got[0,-1]))
                self.assertTrue(torch.equal(b,replay[0,-1]))
                self.assertTrue(torch.isfinite(a).all() and torch.isfinite(b).all())
                self.assertNotEqual(a.data_ptr(),got.data_ptr())
                before=a.numpy().tobytes()
                # Change only the detached copy, proving the saved row has no
                # alias of vendor activation (no modification to the model).
                got_copy=got.detach().clone()
                owned=loc.terminal(got_copy,point,1)
                got_copy.neg_()
                self.assertEqual(owned.numpy().tobytes(),before)
                with tempfile.TemporaryDirectory() as tmp:
                    art=loc.Artifact(Path(tmp)/"raw")
                    art.capture(i-20,"cached","reduced.component",got,point,1,
                                loc.digest(self.ids[0,:i+1].tolist()))
                    self.assertEqual(hashlib.sha256(before).hexdigest(),loc.sources.sha256(
                        art.directory/f"s{i-20}-cached-reduced.component.bin"))
                    # No replay is fabricated to fill this intentionally
                    # incomplete reduced-component capture.
                    with self.assertRaises(ValueError):
                        art.capture(i-20,"cached","reduced.component",got,point,1,"duplicate")

    def test_real_index_and_ple_terminal_shapes(self):
        from families.qwen4_moe import model
        v,c=self.vendor,self.config
        idx=c.layer_types.index("indexed_attention")
        qsa=self.load(lambda:v.Qwen4MoeTextAttention(c,idx),idx,"self_attn")
        rotary=v.Qwen4MoeTextRotaryEmbedding(c)
        pos=torch.arange(self.x.shape[1])[None,None,:].expand(3,1,-1)
        with torch.inference_mode(), model.geometry(v,tiled=False):
            cs,sn=rotary(self.x,pos)
            seen=[]
            def capture(_m,_args,out):
                seen.append(loc.terminal(out,loc.Point(2051,"sequence","index"),out.shape[1]))
            h=qsa.indexer.register_forward_hook(capture)
            try:
                mask=v.create_compression_mask(config=c,inputs_embeds=self.x,attention_mask=None,cache=None)
                qsa(self.x,(cs,sn),attention_mask=mask,cache=None)
                self.assertEqual(len(seen),1)
                self.assertEqual(seen[0].numel(),2051)
                self.assertTrue(((seen[0]>=-1)&(seen[0]<27)).all())
            finally:
                h.remove()
            self.assertFalse(qsa.indexer._forward_hooks)
        idx=c.ple_layer_ids[0]-1
        ple=self.load(lambda:v.Qwen4MoeTextPLELayer(c,idx,0),idx,"ple")
        seen=[]
        h=ple.ple_embedding.ngram_embedding.register_forward_pre_hook(
            lambda _m,args: seen.append(loc.terminal(args[0],loc.Point(16,"sequence","int64"),27)))
        try:
            with torch.inference_mode():
                y=ple(self.x.repeat(1,1,c.hc_count),self.ids,None)
                self.assertEqual(loc.terminal(y,loc.Point(8192),27).numel(),8192)
                self.assertEqual(len(seen),1)
                self.assertEqual(seen[0].numel(),16)
        finally:
            h.remove()
        self.assertFalse(ple.ple_embedding.ngram_embedding._forward_pre_hooks)

if __name__=="__main__":
    unittest.main()
