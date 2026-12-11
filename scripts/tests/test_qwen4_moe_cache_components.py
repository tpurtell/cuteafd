"""Actual pinned CPU component cache/replay diagnostic, never generated text.

Use consecutive native prompt IDs and genuine BF16 component weights. Numeric
deltas are diagnostic observations, not model-level thresholds or qualification.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"python/reference"))
from families.qwen4_moe import model, sources
from fidelity_windows import canonical

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch=None

inference_mode = torch.inference_mode if torch is not None else lambda: (lambda f: f)

SNAP=os.environ.get("QWEN4_MOE_TEST_SNAPSHOT")
PROMPTS=os.environ.get("QWEN4_MOE_TEST_PROMPTS")
RECEIPT=os.environ.get("QWEN4_MOE_TEST_CACHE_RECEIPT")
RUNTIME=os.environ.get("QWEN4_MOE_TEST_RUNTIME_LOCK")


@unittest.skipIf(torch is None or not (SNAP and PROMPTS and RECEIPT and RUNTIME),
                 "actual official snapshot/native prompt and receipt paths required")
class RealVendorCacheComponents(unittest.TestCase):
    PREFILL=17  # same mod4 as actual E789; traverse >=8 token boundaries
    DECODE=8

    @classmethod
    def setUpClass(cls):
        runtime=sources.verify_vendor(Path(RUNTIME),os.environ["QWEN4_MOE_TEST_RUNTIME_SHA"])
        from transformers.models.qwen4_moe import modeling_qwen4_moe as vendor
        from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig
        from families.muse_spark.model import Checkpoint
        from checkpoint_tokenizer import load_tokenizer
        from fidelity_generation import ChatRenderer
        from safetensors import safe_open
        cls.snapshot=Path(SNAP)
        identity=sources.verify_metadata(cls.snapshot)
        if sources.sha256(vendor.__file__) != sources.FP8_LOCK["transformers_files"]["models/qwen4_moe/modeling_qwen4_moe.py"]:
            raise ValueError("requires pinned actual vendor module")
        # Exact previously CPU-validated native prompt, not synthetic generated IDs.
        doc=sources.sealed_json(Path(PROMPTS),os.environ["QWEN4_MOE_TEST_PROMPTS_SHA"])
        e=next(row for row in doc["cases"] if row["id"]=="e00" and row["block"]=="E")
        tok=load_tokenizer(cls.snapshot,chat=True)
        ids=ChatRenderer(tok).prompt(e["body"])
        if hashlib.sha256(canonical(ids)).hexdigest()!=e["native_prompt_sha256"]:
            raise ValueError("native E prompt differs")
        cls.ids=torch.tensor([ids[-(cls.PREFILL+cls.DECODE):]],dtype=torch.int64)
        cls.prompt_sha=e["native_prompt_sha256"]
        cls.vendor=vendor
        cls.config=Qwen4MoeTextConfig(**json.loads((cls.snapshot/"config.json").read_bytes())["text_config"])
        cls.config._attn_implementation="eager"
        cls.config._experts_implementation="eager"
        cls.cp=Checkpoint(cls.snapshot)
        cls.linear_idx=cls.config.layer_types.index("linear_attention")
        cls.indexed_idx=cls.config.layer_types.index("indexed_attention")
        cls.ple_idx=cls.config.ple_layer_ids[0]-1
        model.configure_f32()
        name=model.PREFIX+"embed_tokens.weight"
        shard,_=cls.cp.descriptor(name)
        with safe_open(str(cls.snapshot/shard),framework="pt",device="cpu") as h:
            view=h.get_slice(name)
            cls.x=torch.stack([view[i:i+1][0].float() for i in cls.ids[0].tolist()])[None]
        cls.receipt=Path(RECEIPT)
        with cls.receipt.open("xb"):
            pass
        cls.write({"event":"source","prompt_sha256":cls.prompt_sha,"input_ids":cls.ids[0].tolist(),
                   "tokenizer_sha256":identity["tokenizer_sha256"],"prefill":cls.PREFILL,"decode":cls.DECODE,
                   "vendor_sha256":sources.sha256(vendor.__file__),
                   "runtime_lock_sha256":runtime["runtime_lock_sha256"],"diagnostic_only":True})

    @classmethod
    def write(cls,row):
        with cls.receipt.open("ab") as f:
            f.write(json.dumps(row,sort_keys=True).encode()+b"\n")
            f.flush()
            os.fsync(f.fileno())

    def metric(self, component, step, cached, replay):
        self.assertEqual(cached.shape,replay.shape)
        self.assertEqual(cached.dtype,replay.dtype)
        finite=bool(torch.isfinite(cached).all() and torch.isfinite(replay).all())
        if cached.is_floating_point():
            self.assertEqual(cached.dtype,torch.float32)
            a,b=cached.double(),replay.double()
            rel=float((a-b).norm()/b.norm().clamp_min(1e-30))
            absmax=float((a-b).abs().max()) if a.numel() else 0.
            equal=torch.equal(cached.contiguous().view(torch.int32),replay.contiguous().view(torch.int32))
            row={"relative_l2":rel if finite else None,"max_abs":absmax if finite else None}
        else:
            equal=torch.equal(cached,replay)
            row={"different_values":int((cached!=replay).sum())}
        self.write({"event":"component","component":component,"step":step,"finite":finite,
                    "bitwise_equal":equal,"shape":list(cached.shape),"diagnostic_only":True,**row})
        self.assertTrue(finite)
        return equal

    def load(self, constructor, layer, component):
        prefix=f"{model.PREFIX}layers.{layer}.{component}."
        with torch.device("meta"):
            module=constructor()
        for name, value in list(module.named_parameters())+list(module.named_buffers()):
            if name=="ple_embedding.ngram_embedding.weight":
                module.ple_embedding.ngram_embedding=model.lazy_ple(
                    self.cp,prefix+"ple_embedding.ngram_embedding.",value.shape[0],value.shape[1],"cpu")
                continue
            stored=self.cp.get(prefix+name,"cpu")
            self.assertEqual(tuple(stored.shape),tuple(value.shape))
            value=stored.float() if stored.is_floating_point() else stored
            parent,_,leaf=name.rpartition(".")
            owner=module.get_submodule(parent) if parent else module
            if leaf in owner._parameters:
                owner._parameters[leaf]=torch.nn.Parameter(value,requires_grad=False)
            else:
                owner._buffers[leaf]=value
        self.cp.close()
        return module.eval()

    @inference_mode()
    def test_actual_conv_and_gdn_cache_rows(self):
        v,c,idx=self.vendor,self.config,self.linear_idx
        module=self.load(lambda:v.Qwen4MoeTextGatedDeltaNet(c,idx),idx,"linear_attn")
        # Same projected sequence on both conv arms isolates update vs full geometry.
        conv_input=module.in_proj_qkv(self.x).transpose(1,2)
        conv_cache=v.DynamicCache(config=c)
        v.causal_conv1d_forward(module.conv1d,conv_input[:,:,:self.PREFILL],conv_cache,idx,activation=module.activation)
        cache=v.DynamicCache(config=c)
        module(self.x[:,:self.PREFILL],cache=cache)
        for step in range(self.DECODE):
            t=self.PREFILL+step
            conv=v.causal_conv1d_forward(module.conv1d,conv_input[:,:,t:t+1],conv_cache,idx,activation=module.activation)
            full_conv=v.causal_conv1d_forward(module.conv1d,conv_input[:,:,:t+1],None,idx,activation=module.activation)
            self.metric("causal_conv1d",step,conv[:,:,-1],full_conv[:,:,-1])
            fresh_conv=v.DynamicCache(config=c)
            v.causal_conv1d_forward(module.conv1d,conv_input[:,:,:t+1],fresh_conv,idx,activation=module.activation)
            self.assertTrue(self.metric("causal_conv_state",step,conv_cache.get_conv_state(idx),fresh_conv.get_conv_state(idx)))
            got=module(self.x[:,t:t+1],cache=cache)
            full=module(self.x[:,:t+1],cache=None)
            self.metric("gdn_output",step,got[:,-1],full[:,-1])
            fresh=v.DynamicCache(config=c)
            module(self.x[:,:t+1],cache=fresh)
            self.metric("gdn_recurrent_state",step,cache.get_recurrent_state(idx),fresh.get_recurrent_state(idx))

    @inference_mode()
    def test_actual_qsa_cache_rows_and_indices(self):
        v,c,idx=self.vendor,self.config,self.indexed_idx
        module=self.load(lambda:v.Qwen4MoeTextAttention(c,idx),idx,"self_attn")
        rotary=v.Qwen4MoeTextRotaryEmbedding(c)
        positions=torch.arange(self.x.shape[1])[None,None,:].expand(3,1,-1)
        cos,sin=rotary(self.x,positions)
        seen=[]
        handle=module.indexer.register_forward_hook(lambda _m,_a,out:seen.append(out.detach().clone()))
        def run(start,end,cache):
            x=self.x[:,start:end]
            mask=v.create_compression_mask(config=c,inputs_embeds=x,attention_mask=None,cache=cache)
            result,_=module(x,(cos[:,start:end],sin[:,start:end]),attention_mask=mask,cache=cache)
            return result,seen.pop()
        try:
            with model.geometry(v,tiled=False):
                cache=v.DynamicCache(config=c)
                run(0,self.PREFILL,cache)
                for step in range(self.DECODE):
                    t=self.PREFILL+step
                    got,indices=run(t,t+1,cache)
                    full,full_indices=run(0,t+1,None)
                    self.metric("qsa_output",step,got[:,-1],full[:,-1])
                    self.assertTrue(self.metric("qsa_indices_order",step,indices[:,-1],full_indices[:,-1]))
                    self.assertTrue(self.metric("qsa_indices_set",step,indices[:,-1].sort(-1).values,full_indices[:,-1].sort(-1).values))
                    fresh=v.DynamicCache(config=c)
                    run(0,t+1,fresh)
                    self.metric("qsa_compression_tail",step,cache.get_compression_tail(idx),fresh.get_compression_tail(idx))
        finally:
            handle.remove()

    @inference_mode()
    def test_actual_ple_cache_rows_and_ngram_ids(self):
        v,c,idx=self.vendor,self.config,self.ple_idx
        module=self.load(lambda:v.Qwen4MoeTextPLELayer(c,idx,0),idx,"ple")
        x=self.x.repeat(1,1,c.hc_count)
        seen=[]
        handle=module.ple_embedding.ngram_embedding.register_forward_pre_hook(
            lambda _m,args:seen.append(args[0].detach().clone()))
        def run(start,end,cache):
            h=module(x[:,start:end],self.ids[:,start:end],cache)
            return h,seen.pop()
        try:
            cache=v.DynamicCache(config=c)
            run(0,self.PREFILL,cache)
            for step in range(self.DECODE):
                t=self.PREFILL+step
                got,ids=run(t,t+1,cache)
                full,full_ids=run(0,t+1,None)
                self.metric("ple_output",step,got[:,-1],full[:,-1])
                self.assertTrue(self.metric("ple_ngram_ids",step,ids[:,-1],full_ids[:,-1]))
                fresh=v.DynamicCache(config=c)
                run(0,t+1,fresh)
                self.assertTrue(self.metric("ple_history",step,cache.get_conv_state(idx,state_idx=2),fresh.get_conv_state(idx,state_idx=2)))
                self.metric("ple_short_conv_state",step,cache.get_conv_state(idx,state_idx=1),fresh.get_conv_state(idx,state_idx=1))
        finally:
            handle.remove()

    @inference_mode()
    def test_actual_f32_row_reductions(self):
        v,c,idx=self.vendor,self.config,self.linear_idx
        module=self.load(lambda:v.Qwen4MoeTextGatedDeltaNet(c,idx),idx,"linear_attn")
        for step in range(self.DECODE):
            t=self.PREFILL+step
            for name in ("in_proj_qkv","in_proj_z","in_proj_a","in_proj_b"):
                projection=getattr(module,name)
                got=projection(self.x[:,t:t+1])
                full=projection(self.x[:,:t+1])
                self.metric("dense_"+name,step,got[:,-1],full[:,-1])

if __name__=="__main__":
    unittest.main()
