"""CPU lock/probe component contracts. Never creates passing model qualification."""
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"python/reference"))
from families.qwen4_moe import sources, stage2_locks, stage2_probes, model


class Locks(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("QWEN4_MOE_TEST_SNAPSHOT") and os.environ.get("QWEN4_MOE_TEST_HF_METADATA"),
                         "actual official metadata and snapshot required")
    def test_real_official_lfs_lock_derivation(self):
        raw=json.loads(Path(os.environ["QWEN4_MOE_TEST_HF_METADATA"]).read_text())
        snapshot=Path(os.environ["QWEN4_MOE_TEST_SNAPSHOT"])
        lock,_=stage2_locks.lock_from_hf_metadata(raw,snapshot)
        self.assertEqual(len(lock["shards"]),33)
        self.assertEqual(sum(v["bytes"] for v in lock["shards"].values()),113646722552)
        expected=json.loads(Path(os.environ["QWEN4_MOE_TEST_LFS_LOCK"]).read_text())
        self.assertEqual(lock,expected)
        with self.assertRaisesRegex(ValueError,"exact public"):
            stage2_locks.lock_from_hf_metadata({**raw,"sha":sources.FP8_LOCK["snapshot_revision"]},snapshot)

    def test_actual_installed_record(self):
        try:
            dist=importlib.metadata.distribution("tokenizers")
        except importlib.metadata.PackageNotFoundError:
            self.skipTest("tokenizers package absent")
        digest=stage2_locks.verify_installed_record(dist)
        self.assertTrue(sources.digest_is_sha256(digest))

    def test_record_scope_keeps_overlay_inside_venv(self):
        import base64
        import hashlib
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            base, overlay = Path(d)/"base", Path(d)/"overlay"
            for p in (base, overlay):
                (p/"site").mkdir(parents=True)
                (p/"bin").mkdir()
            data = Path(sources.__file__).read_bytes()
            encoded = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            for p in (base, overlay):
                (p/"bin"/"source.py").write_bytes(data)
            def dist(p, name):
                return SimpleNamespace(locate_file=lambda n: p/"site"/n,
                    read_text=lambda _: f"{name},sha256={encoded},{len(data)}\n")
            with patch.object(sys,"prefix",str(overlay)), patch.object(sys,"base_prefix",str(base)):
                # Existing actual repo source copied into each test prefix, not a model oracle.
                self.assertTrue(sources.digest_is_sha256(stage2_locks.verify_installed_record(dist(base,"../bin/source.py"))))
                self.assertTrue(sources.digest_is_sha256(stage2_locks.verify_installed_record(dist(overlay,"../bin/source.py"))))
                with self.assertRaisesRegex(ValueError,"RECORD entry"):
                    stage2_locks.verify_installed_record(dist(overlay,"../../base/bin/source.py"))
                with self.assertRaisesRegex(ValueError,"RECORD entry"):
                    stage2_locks.verify_installed_record(dist(base,"../../overlay/bin/source.py"))
                with self.assertRaisesRegex(ValueError,"invalid declared base provenance"):
                    stage2_locks.verify_installed_record(dist(overlay,"../bin/source.py"),
                        base_provenance=stage2_locks.NGC_BASE_PROVENANCE)
                (base/"bin"/"source.py").write_bytes(b" "+data[1:])
                with self.assertRaisesRegex(ValueError,"differs from RECORD"):
                    stage2_locks.verify_installed_record(dist(base,"../bin/source.py"))

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_TEST_NGC_PROVENANCE"),"exact approved base only")
    def test_actual_ngc_binary_provenance(self):
        dist = importlib.metadata.distribution("torch")
        with self.assertRaisesRegex(ValueError,"libtorch_global_deps"):
            stage2_locks.verify_installed_record(dist)
        self.assertTrue(sources.digest_is_sha256(stage2_locks.verify_installed_record(
            dist,base_provenance=stage2_locks.NGC_BASE_PROVENANCE)))
        bad = {**stage2_locks.NGC_BASE_PROVENANCE,"observed_sha256":"0"*64}
        with self.assertRaisesRegex(ValueError,"invalid declared base provenance"):
            stage2_locks.verify_installed_record(dist,base_provenance=bad)

    def test_phase_trace_survives_error_and_records_boundaries(self):
        from families.qwen4_moe.phase_trace import PhaseTrace
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"trace.jsonl"
            trace=PhaseTrace(p)
            trace.checkpoint=SimpleNamespace(read_bytes=12,read_seconds=.25)
            with self.assertRaisesRegex(ValueError,"stop"):
                with trace.span("outer"):
                    with trace.span("layer",layer=7):
                        pass
                    raise ValueError("stop")
            rows=[json.loads(line) for line in p.read_text().splitlines()]
            self.assertEqual([(r["event"],r["phase"],r["span_id"]) for r in rows],
                [("begin","outer",0),("begin","layer",1),("end","layer",1),("error","outer",0)])
            self.assertEqual(rows[-1]["error_type"],"ValueError")
            for row in rows:
                self.assertGreater(row["rss_bytes"],0)
                self.assertGreater(row["mem_available_bytes"],0)
                if row["rss_file_bytes"] is not None:
                    self.assertGreaterEqual(row["rss_file_bytes"],0)
                if row["host_file_cache_bytes"]["Cached"] is not None:
                    self.assertGreaterEqual(row["host_file_cache_bytes"]["Cached"],0)
                if row["memory_psi"] is not None:
                    self.assertGreaterEqual(row["memory_psi"]["some"]["avg10"],0)
                self.assertGreaterEqual(row["major_faults"],0)
                self.assertGreaterEqual(row["process_rchar"],0)
                self.assertEqual(row["checkpoint_read_bytes"],12)
            with self.assertRaises(FileExistsError):
                PhaseTrace(p)

    def test_phase_trace_unavailable_optional_proc_fields_are_null(self):
        from unittest.mock import patch
        from families.qwen4_moe.phase_trace import PhaseTrace
        original_read = Path.read_text
        observed=[]
        def read(path, *args, **kwargs):
            if str(path) == "/proc/pressure/memory":
                raise FileNotFoundError(str(path))
            data = original_read(path, *args, **kwargs)
            if str(path)=="/proc/self/status":
                observed.append({line.split(":",1)[0]:line.split(":",1)[1].strip() for line in data.splitlines() if ":" in line})
                return "\n".join(line for line in data.splitlines() if line.split(":",1)[0]
                                 not in ("RssAnon","RssShmem"))
            if str(path)=="/proc/meminfo":
                return "\n".join(line for line in data.splitlines() if line.split(":",1)[0]!="Mapped")
            return data
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"trace.jsonl"
            trace=PhaseTrace(path)
            with patch.object(Path,"read_text",read):
                with trace.span("component"):
                    pass
            rows=[json.loads(line) for line in path.read_text().splitlines()]
            self.assertEqual(len(rows),2)
            for row in rows:
                self.assertIsNone(row["memory_psi"])
                self.assertIsNone(row["rss_anon_bytes"])
                self.assertIsNone(row["rss_shmem_bytes"])
                self.assertIsNone(row["host_file_cache_bytes"]["Mapped"])
                self.assertGreater(row["rss_bytes"],0)
                self.assertGreater(row["mem_available_bytes"],0)
            # Real optional fields remain measured when available, not silently zeroed.
            self.assertEqual(len(observed),2)
            for row,status in zip(rows,observed):
                self.assertEqual(row["rss_file_bytes"],PhaseTrace._optional_kib(status,"RssFile"))

    def test_wheel_inventory_rejects_aliases_at_boundary(self):
        canonical = {"huggingface-hub": {"version": "2.4.0"}, "tokenizers": {"version": "0.23.3"}}
        self.assertIs(stage2_locks.require_canonical_wheel_names(canonical), canonical)
        for names in ({"huggingface_hub": {}}, {"Tokenizers": {}},
                      {**canonical, "huggingface_hub": {}},
                      {**canonical, "TOKENIZERS": {}}):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError,"non-canonical overlay wheel"):
                stage2_locks.require_canonical_wheel_names(names)

    def test_vendor_runtime_lock_rejects_non_manifest(self):
        path=Path(sources.__file__).with_name("reference-lock.json")
        with self.assertRaisesRegex(ValueError,"vendor-source manifest"):
            stage2_locks.runtime_lock_from_installed(path,manifest_sha=sources.sha256(path),
                 image="",image_sha="")


try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch=None


@unittest.skipIf(torch is None,"CPU Torch unavailable")
class CastComponent(unittest.TestCase):
    def test_actual_forward_observations(self):
        trace=stage2_probes.CastTrace()
        module=torch.nn.Sequential(torch.nn.Linear(2,3),torch.nn.SiLU())
        with trace.observe(module,3):
            module(torch.tensor([[1.,2.]]))
        names={row["name"]:row["count"] for row in trace.receipt_layers()[0]["observations"]}
        self.assertEqual(names,{"0":1,"1":1,"decoder":1})
        bad=torch.nn.Identity()
        with self.assertRaisesRegex(ValueError,"non-F32 module"):
            with trace.observe(bad,4):
                bad(torch.tensor([1.],dtype=torch.bfloat16))

@unittest.skipIf(torch is None or not os.environ.get("QWEN4_MOE_TEST_VENDOR_SOURCE"),
                 "exact vendor source and CPU Torch optional")
class SparseComponent(unittest.TestCase):
    def test_real_vendor_component_capture_2560(self):
        self.capture_component(2560)

    def test_real_vendor_component_capture_4096(self):
        self.capture_component(4096)

    def capture_component(self,length):
        # Actual pinned vendor functions on a small math component fixture,
        # not actual checkpoint activation tensors, no qualification emitted.
        from test_qwen4_moe_f32_adapter import PinnedVendorComponents
        from shape_invariant import fixed_index_topk,linear
        import numpy as np
        PinnedVendorComponents.setUpClass()
        ns=PinnedVendorComponents.ns
        class Ref:
            def __getattr__(self,name): return ns[name]
            def __setattr__(self,name,value): ns[name]=value
        ref=Ref()
        cfg=SimpleNamespace(indexer_n_heads=4,indexer_kv_heads=1,indexer_head_dim=8,
            indexer_budget=2048,indexer_compress_ratio=4,hidden_size=16,rms_norm_eps=1e-6)
        torch.manual_seed(47)
        indexer=ref.Qwen4MoeTextQSAIndexer(cfg,3).eval()
        features=torch.randn(1,length,16)
        angle=torch.arange(length).float().view(1,-1,1)*torch.tensor([.013,.033])
        cos=torch.cat((angle.cos(),angle.cos()),-1)
        sin=torch.cat((angle.sin(),angle.sin()),-1)
        # Exact vendor eager attention function with a trivial one-key math
        # fixture for its real output shape, testing the trace writer only.
        query=torch.arange(length*16*256,dtype=torch.float32).reshape(1,16,length,256)/1024
        key=query[:,:,:1,:]
        value=key.clone()
        attention=SimpleNamespace(num_key_value_groups=1,training=False)
        vendor_select=ref.select_topk_indices
        original_linear=F.linear
        with tempfile.TemporaryDirectory() as d, torch.inference_mode():
            try:
                ref.select_topk_indices=lambda scores,budget:vendor_select(scores,budget,deterministic=True)
                a=stage2_probes.SparseCapture(d,tokens=length,layer=3,arm="official")
                with a.installed(ref):
                    oi=indexer(features,(cos,sin),torch.arange(length+1))
                    out,_=ref.eager_attention_forward(attention,query,key,value,None,1.0)
                first=a.finalize()
                def fixed(scores,budget):
                    result=fixed_index_topk(scores,budget)
                    return result.indices.masked_fill(result.values==-float("inf"),-1)
                ref.select_topk_indices=fixed
                F.linear=linear
                b=stage2_probes.SparseCapture(d,tokens=length,layer=3,arm="adapted")
                with b.installed(ref):
                    ti=model.fixed_qsa(ref)(indexer,features,(cos,sin),torch.arange(length+1))
                    ref.eager_attention_forward(attention,query,key,value,None,1.0)
                second=b.finalize()
                self.assertTrue(torch.equal(oi.sort(-1).values,ti.sort(-1).values))
                for key,entry in {**first,**second}.items():
                    self.assertEqual(sources.sha256(Path(d)/entry["path"]),entry["sha256"])
                    dtype="<i4" if key.endswith("indices") else "<f4"
                    arr=np.memmap(Path(d)/entry["path"],dtype=dtype,mode="r",shape=tuple(entry["shape"]))
                    if key.endswith("indices"):
                        expected=(oi if key.startswith("official") else ti)[0,2051:].cpu().numpy()
                        self.assertTrue(np.array_equal(arr,expected))
                    if key.endswith("attention"):
                        self.assertTrue(np.array_equal(arr,out[0,2051:].cpu().numpy()))
            finally:
                ref.select_topk_indices=vendor_select
                F.linear=original_linear


if __name__=="__main__":
    unittest.main()
