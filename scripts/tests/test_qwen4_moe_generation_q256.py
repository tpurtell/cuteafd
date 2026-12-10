"""Q256 CPU contracts; actual saved data only as component operands, not oracle."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"python/reference"))
sys.path.insert(0, str(ROOT/"scripts/tests"))
from families.qwen4_moe import generation_identity as gi, generation_q256 as q256, sources
from test_qwen4_moe_generation_identity import protocol_shape
from families.qwen4_moe.phase_trace import PhaseTrace


class Q256Contract(unittest.TestCase):
    def test_static_query_memory_shape_and_short_unchanged(self):
        for q in (1,1352,1608,2047,4095):
            self.assertFalse(q256.use_q256(q,None))
        self.assertTrue(q256.use_q256(4096,None))
        self.assertFalse(q256.use_q256(1,object()))
        with self.assertRaisesRegex(ValueError,"single-token"):
            q256.use_q256(2,object())
        for length,count,last in ((11276,45,12),(15360,60,256),(16384,64,256)):
            ranges=list(q256.tile_ranges(length))
            self.assertEqual(len(ranges),count)
            self.assertEqual(ranges[-1][1]-ranges[-1][0],last)
            self.assertEqual(sum(hi-lo for lo,hi in ranges),length)
            self.assertEqual(ranges[0][0],0)
            self.assertEqual(ranges[-1][1],length)
            self.assertTrue(all(0<hi-lo<=256 for lo,hi in ranges))
            self.assertEqual(max(16*(hi-lo)*length*2 for lo,hi in ranges),16*256*length*2)
            self.assertLess(16*256*length*2,16*length*length*2)
            self.assertTrue(all(ranges[i][1]==ranges[i+1][0] for i in range(len(ranges)-1)))

    def test_distinct_route_version_and_forecast_unchanged(self):
        self.assertEqual(gi.identity_contract(gi.Precision.BF16,gi.AttentionRoute.Q256),(q256.SCHEMA,q256.ROUTE))
        self.assertEqual(gi.identity_contract(gi.Precision.BF16),(gi.SCHEMA,gi.Precision.BF16.route))
        self.assertEqual(gi.MAX_RECIPE_SECONDS,12*3600)
        with self.assertRaisesRegex(ValueError,"BF16"):
            gi.identity_contract(gi.Precision.F32,gi.AttentionRoute.Q256)
        receipt,_=protocol_shape()
        binding=receipt["binding"]
        binding.update(route=q256.ROUTE,attention_q256_sha256=sources.sha256(q256.__file__),
                       attention_qtile=256,attention_qtile_min_context=4096)
        receipt["schema"]=q256.SCHEMA
        # A protocol shape can reach the unchanged forecast gate, never a
        # synthetic passing identity receipt or model result.
        with self.assertRaisesRegex(ValueError,"unapproved identity full-recipe"):
            gi.validate_identity(receipt,binding)
        self.assertEqual(gi.q256_source_metadata(binding,q256.SCHEMA),
                         {k:binding[k] for k in gi.Q256_BINDING_FIELDS})
        for key,value in (("attention_qtile",128),("attention_qtile",True),
                          ("attention_qtile_min_context",2048),("attention_q256_sha256","0"*64),
                          ("dtype","float32"),("route",gi.Precision.BF16.route)):
            r=copy.deepcopy(receipt); r["binding"][key]=value
            with self.subTest(key=key,value=value), self.assertRaisesRegex(ValueError,"route differs"):
                gi.validate_identity(r,r["binding"])
        r=copy.deepcopy(receipt);r["schema"]=gi.SCHEMA
        with self.assertRaisesRegex(ValueError,"route differs"):
            gi.validate_identity(r,r["binding"])
        r,_=protocol_shape();r["schema"]=q256.SCHEMA
        with self.assertRaisesRegex(ValueError,"route differs"):
            gi.validate_identity(r,r["binding"])
        arm={"dtype":"bfloat16","text_source":"hf","generation_identity_schema":q256.SCHEMA,
             "generation_identity_sha256":gi.digest("metadata only"),
             "generation_route":q256.ROUTE,"in_request_cache":True,"do_sample":False,
             "source_pin":binding}
        self.assertTrue(gi.valid_arm(arm))  # metadata shape only
        self.assertFalse(gi.valid_arm({**arm,"generation_identity_schema":gi.SCHEMA}))
        self.assertFalse(gi.valid_arm({**arm,"generation_route":gi.Precision.BF16.route}))
        old={**arm,"generation_identity_schema":gi.SCHEMA,"generation_route":gi.Precision.BF16.route,
             "source_pin":{**binding,"route":gi.Precision.BF16.route}}
        self.assertFalse(gi.valid_arm(old))  # stale Q256 fields on eager route

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_9999_PARTIAL"),"actual old partial receipt optional")
    def test_actual_old_bf16_partial_not_promoted(self):
        path=Path(os.environ["QWEN4_MOE_9999_PARTIAL"])
        manifest=(path.parent/"SHA256SUMS").read_bytes()
        self.assertEqual(hashlib.sha256(manifest).hexdigest(),
                         "5157279d24a1f84c78bc41ca429d23a16b7d22bfb57f2afb5574fd332f972892")
        entries={str(Path(l.split()[-1])):l.split()[0] for l in manifest.decode().splitlines()}
        self.assertEqual(sources.sha256(path),entries[path.name])
        old=json.loads(path.read_bytes())
        self.assertEqual(old["schema"],gi.SCHEMA)
        self.assertFalse(old["passed"])
        self.assertEqual(old["binding"]["route"],gi.Precision.BF16.route)
        with self.assertRaises(ValueError):
            gi.validate_identity(old,old["binding"])
        trial={**old,"schema":q256.SCHEMA,"passed":True}
        with self.assertRaisesRegex(ValueError,"route differs"):
            gi.validate_identity(trial,trial["binding"])

    def test_cli_route_requires_bf16_before_snapshot(self):
        spec=importlib.util.spec_from_file_location("q256_cli",ROOT/"scripts/bench/fidelity-set.py")
        cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
        args=["--family","qwen4_moe","--model",sources.CHECKPOINT,"--checkpoint",sources.CHECKPOINT,
              "--version","protocol-only","--tokenizer","/never-read","--arm-manifest","/never-read",
              "--backend","hf","--recipe","v2","--snapshot","/never-read","--legacy-reference","/never-read",
              "--qwen4-moe-device","cuda","--qwen4-moe-lfs-lock","/never-read","--qwen4-moe-lfs-sha","0"*64,
              "--qwen4-moe-runtime-lock","/never-read","--qwen4-moe-runtime-sha","0"*64,
              "--qwen4-moe-generation-identity","/never-read","--qwen4-moe-generation-identity-sha","0"*64,
              "--qwen4-moe-legacy-sha","0"*64,
              "--qwen4-moe-generation-dtype","float32","--qwen4-moe-attention-route","q256"]
        stream=io.StringIO()
        with patch.object(sources,"verify_metadata",side_effect=AssertionError("must refuse before load")):
            with contextlib.redirect_stderr(stream), self.assertRaises(SystemExit) as error:
                cli.main(args)
        self.assertEqual(error.exception.code,2)
        self.assertIn("Q256 requires native BF16",stream.getvalue())

    def test_passive_telemetry_no_context_or_masked_failure(self):
        def forbidden():
            self.fail("no getter may initialize CUDA")
        dormant=SimpleNamespace(is_initialized=lambda:False,memory_allocated=forbidden,
            memory_reserved=forbidden,max_memory_allocated=forbidden,max_memory_reserved=forbidden)
        self.assertEqual(q256.allocation_sample(dormant),{"cuda_initialized":False})
        initialized=SimpleNamespace(is_initialized=lambda:True,memory_allocated=lambda:1,
            memory_reserved=lambda:2,max_memory_allocated=lambda:3,max_memory_reserved=lambda:4)
        self.assertEqual(q256.allocation_sample(initialized),{"cuda_initialized":True,
            "cuda_allocated_bytes":1,"cuda_reserved_bytes":2,"cuda_peak_allocated_bytes":3,
            "cuda_peak_reserved_bytes":4})
        events=[]
        trace=SimpleNamespace(path="test trace",next_id=0)
        def emit(event,*args,**kwargs):
            events.append((event,kwargs))
            if event=="error":
                raise RuntimeError("secondary telemetry failure")
        trace.emit=emit
        with self.assertRaisesRegex(ValueError,"native first failure"):
            with q256.phase(trace,initialized,"test"):
                raise ValueError("native first failure")
        self.assertEqual([e[0] for e in events],["begin","error"])
        self.assertEqual(events[-1][1]["error_type"],"ValueError")


@unittest.skipUnless(os.environ.get("QWEN4_MOE_9973_DIAGNOSTIC"),
                     "actual sealed component operands and pinned vendor runtime optional")
class ActualVendorQ256(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from transformers.models.qwen4_moe import modeling_qwen4_moe as vendor
        from transformers import masking_utils
        cls.torch,cls.vendor,cls.masking=torch,vendor,masking_utils
        assert sources.sha256(vendor.__file__)=="c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164"
        assert sources.sha256(masking_utils.__file__)=="3166bf68728cd98ef3325eb341bda7e62d1c5d48b99ef64b63b38f4a456c982d"
        directory=Path(os.environ["QWEN4_MOE_9973_DIAGNOSTIC"])
        manifest=(directory.parent/"SHA256SUMS").read_bytes()
        assert hashlib.sha256(manifest).hexdigest()=="8b3c3f088dd01b1530c6696a8a2668da62d92a2026101b0b69de4aaaa9c6656b"
        entries={str(Path(l.split()[-1])):l.split()[0] for l in manifest.decode().splitlines()}
        def load(name):
            raw=(directory/name).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==entries["diagnostic/"+name]
            return torch.frombuffer(bytearray(raw),dtype=torch.float32)
        # Real saved numeric operands, reinterpreted into an explicitly
        # operator-test shape. Not genuine attention history or reference
        # logits; never claim model/BF16 route qualification from this test.
        cls.data=torch.cat([load("s5-cached-recurrent_in.bin"),
                            load("s5-cached-recurrent_returned.bin"),
                            load("s6-cached-recurrent_returned.bin")])
        cls.index_data=load("s6-cached-logits.bin")

    def run_actual_component(self, qlen,klen,heads,kvheads,dim,budget, native_strided=False):
        torch,vendor=self.torch,self.vendor
        qn=qlen*heads*dim;kn=klen*kvheads*dim
        self.assertLessEqual(qn+2*kn,self.data.numel())
        def operand(data, h, n):
            if native_strided:
                return data.reshape(1,n,h,dim).transpose(1,2).to(torch.bfloat16)
            return data.reshape(1,h,n,dim).to(torch.bfloat16)
        q=operand(self.data[:qn],heads,qlen)
        k=operand(self.data[qn:qn+kn],kvheads,klen)
        v=operand(self.data[qn+kn:qn+2*kn],kvheads,klen)
        if native_strided:
            self.assertFalse(q.is_contiguous())
        # Actual native selector and mask builder, with genuine saved values
        # as component score operands (not a real attention trajectory).
        groups=(klen+3)//4
        score=self.index_data[:qlen*groups].reshape(1,qlen,groups)
        counts=torch.arange(klen+1,dtype=torch.int64).unsqueeze(0)
        idx=vendor.select_compression_indices(score,counts,budget,group_size=4)
        config=SimpleNamespace(_attn_implementation="eager")
        mask=self.masking.build_attention_mask_from_topk(config,idx,q,klen)
        module=SimpleNamespace(training=False,config=config,num_key_value_groups=heads//kvheads,layer_idx=3)
        original=vendor.eager_attention_forward
        scale=dim**-0.5
        calls=[]
        def observed(mod,qt,kt,vt,mt,sc,**kw):
            lo=sum(c[0] for c in calls);n=qt.shape[-2]
            self.assertLessEqual(n,256)
            self.assertIs(kt,k);self.assertIs(vt,v)
            self.assertEqual(kt.shape[-2],klen)
            self.assertTrue(torch.equal(mt,mask[:,:,lo:lo+n]))
            self.assertTrue(torch.equal(kw["indices"],idx[:,lo:lo+n]))
            self.assertEqual(sc,scale)
            result=original(mod,qt,kt,vt,mt,sc,**kw)
            self.assertEqual(tuple(result[1].shape),(1,heads,n,klen))
            calls.append((n,klen))
            return result
        with torch.inference_mode():
            baseline,weights=original(module,q,k,v,mask,scale,indices=idx)
            del weights
            out,weights=q256.tiled_eager(observed,module,q,k,v,mask,scale,indices=idx)
            self.assertIsNone(weights)
            self.assertEqual(calls,[(256,klen),(qlen-256,klen)])
            calls.clear()
            other,_=q256.tiled_eager(observed,module,q,k,v,mask,scale,indices=idx)
        self.assertTrue(torch.equal(out,other),"same-route component differs")
        # Exact untiled CPU native operation comparison on this component
        # fixture. This does not establish real GPU route bit equivalence.
        self.assertTrue(torch.equal(out,baseline),"tiled vs untiled component differs")
        self.assertEqual(out.dtype,torch.bfloat16)
        self.assertTrue(torch.isfinite(out).all())
        with self.assertRaisesRegex(ValueError,"weights unobserved"):
            q256.tiled_eager(original,module,q,k,v,mask,scale,indices=idx,output_attentions=True)
        with self.assertRaisesRegex(ValueError,"mask or QSA"):
            q256.tiled_eager(original,module,q,k,v,mask[:,:,:-1],scale,indices=idx)

    def test_real_saved_operand_native_16_head_tile_and_tail(self):
        self.run_actual_component(257,257,16,2,256,2048)

    def test_real_saved_operand_native_sparse_non_square_mask(self):
        self.run_actual_component(257,513,16,2,32,32,native_strided=True)

    def test_actual_vendor_interface_dispatch_scope_restore(self):
        # No model construction/forward; actual vendor get_interface used
        # with protocol-only fake layer objects and test double for tile call.
        vendor=self.vendor
        class Module:
            def forward(self):return "unchanged"
        g=Module();g.layer_type="linear_attention";g.linear_attn=Module()
        a=Module();a.layer_type="full_attention";a.self_attn=Module();a.self_attn.indexer=Module()
        tx=SimpleNamespace(config=SimpleNamespace(_attn_implementation="eager",output_attentions=False),
                           layers=[g,a])
        original=vendor.eager_attention_forward
        q=SimpleNamespace(shape=(1,16,4096,256))
        mod=SimpleNamespace(layer_idx=1)
        with patch.object(q256,"tiled_eager",return_value=("protocol-only",None)) as tile:
            with q256.long_prefill(vendor,tx,PhaseTrace(),None):
                self.assertEqual(g.forward(),"unchanged")
                fn=vendor.ALL_ATTENTION_FUNCTIONS.get_interface("eager",vendor.eager_attention_forward)
                self.assertEqual(fn(mod,q,None,None,None,1),("protocol-only",None))
                tile.assert_called_once()
            self.assertIs(vendor.eager_attention_forward,original)
            self.assertNotIn("forward",g.__dict__)
            self.assertNotIn("forward",a.self_attn.indexer.__dict__)
            with self.assertRaisesRegex(ValueError,"coverage incomplete"):
                with q256.long_prefill(vendor,tx,PhaseTrace(),None):
                    pass
            self.assertIs(vendor.eager_attention_forward,original)
            with self.assertRaisesRegex(RuntimeError,"native first failure"):
                with q256.long_prefill(vendor,tx,PhaseTrace(),None):
                    raise RuntimeError("native first failure")
            self.assertIs(vendor.eager_attention_forward,original)


if __name__=="__main__":
    unittest.main()
