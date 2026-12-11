"""CPU regression checks using saved native F32 observations and the pinned selector."""
import ast
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"python/reference"))
try:
    import numpy as np
    import torch
except ModuleNotFoundError:
    np=torch=None


@unittest.skipUnless(np is not None and os.getenv("QWEN4_NATIVE_ARCHIVE"),"requires original #10616 raw data and CPU Torch")
class NativeV1(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from families.qwen4_moe import native_metrics as nm, native_sparse as sp, native_runner as runner
        cls.nm,cls.sp,cls.runner=nm,sp,runner
        cls.archive=Path(os.environ["QWEN4_NATIVE_ARCHIVE"])
        cls.raw=nm.archived_arrays(cls.archive)

    def test_archived_bounded_and_all_extended_finite(self):
        result=self.nm.archived_agreement(self.archive)
        self.assertEqual((result["different_rows"],result["different_words"],result["extended_rows"]),(512,124409082,576))
        self.assertAlmostEqual(result["relative_logit_l2"],1.6988146740448638e-6,places=15)
        self.assertTrue(self.nm.bounded(result))
        a=self.raw["prefix_short"][:2,:16]
        b=self.raw["prefix_extended"][:3,:16].copy()
        b[-1,-1]=math.nan
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            self.nm.metrics(a,b)

    def test_canary_bitwise_and_layer_binding(self):
        # Historical per-layer hashes are unavailable; exercise rejection and the
        # persisted final comparison against real independently computed raw logits.
        official = self.raw["official_short"]
        actual = self.raw["adapted_short"]
        self.assertEqual(self.nm.same_length_bytes(official, self.nm.SHORT_HIDDEN, actual), self.nm.SHORT_LOGITS)
        with self.assertRaisesRegex(ValueError, "layer replay differs"):
            self.nm.verify_canary(self.archive, self.nm.SHORT_HIDDEN, [], actual)
        with self.assertRaisesRegex(ValueError, "replay differs"):
            self.nm.same_length_bytes(official, self.nm.SHORT_HIDDEN, self.raw["prefix_short"][:511])

    def test_signed_zero_word_and_frozen_core(self):
        from families.qwen4_moe import native_contract as contract
        # Change only the sign bit of zeros derived from real input. The numerical
        # comparison is equal, while the bytewise canary reports the changed word.
        row = self.raw["official_short"][:1,:2]
        positive = np.abs(row - row)
        negative = positive.copy()
        negative.view("<u4")[0,1] ^= np.uint32(1 << 31)
        self.assertTrue(np.array_equal(positive, negative))
        self.assertEqual(self.nm.first_different_word(positive, negative)["vocab_id"], 1)
        pin = contract.native_sources()
        self.assertEqual(pin["native_execution_sources"]["model.py"],
                         "c4fbe20a4c1b8bb5b799957c0e49dc1c7521ee02da762a280fc389b35333f4d1")

    @unittest.skipUnless(os.getenv("QWEN4_LEGACY_CONTEXT"), "requires sealed #10520 original context")
    def test_unscored_context_and_failed_receipt_recovery(self):
        from families.qwen4_moe import legacy, native_contract as contract, qualification, sources
        manifest = json.loads(Path(os.environ["QWEN4_LEGACY_CONTEXT"]).read_bytes())
        self.assertIs(legacy.validate_hosted_context(manifest, qualification.IDENTITY, legacy.CONTEXT_SHA256), manifest)
        tampered = {**manifest, "legacy_context_only":False}
        with self.assertRaisesRegex(ValueError, "unscored"):
            legacy.validate_hosted_context(tampered, qualification.IDENTITY, legacy.CONTEXT_SHA256)
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            legacy.validate_hosted_context(manifest, {**qualification.IDENTITY,"checkpoint":"wrong"}, legacy.CONTEXT_SHA256)
        long_ids = manifest["windows"][1]["tokens"]
        for length, _, _, expected in self.nm.ARCHIVE.values():
            self.assertEqual(qualification.digest(long_ids[:length]), expected)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            evidence = root/"golden/evidence"
            evidence.mkdir(parents=True)
            (evidence/"legacy-context.json").write_bytes(Path(os.environ["QWEN4_LEGACY_CONTEXT"]).read_bytes())
            with self.assertRaisesRegex(ValueError, "unexpected native input"):
                self.runner.stage_seal(root, manifest)
            self.assertFalse((evidence/"evidence-manifest.json").exists())
            with self.assertRaisesRegex(ValueError,"cast trace"):
                contract.cast_summary([], [2])
            with self.assertRaisesRegex(ValueError,"sparse queries|active sparse"):
                contract.longest(manifest)
            with self.assertRaisesRegex(ValueError,"evidence path"):
                contract.fit_artifacts(root, manifest["windows"][0])

    def test_negative_kl_and_inclusive_limits(self):
        self.assertEqual(math.copysign(1,self.nm.normalized_kl(-0.)),1.)
        self.assertEqual(self.nm.normalized_kl(-1e-12),0.)
        with self.assertRaisesRegex(ValueError,"F64 KL"):
            self.nm.normalized_kl(math.nextafter(-1e-12,-math.inf))
        r=dict(finite=True,argmax_disagreements=0,kl=1e-6,relative_logit_l2=1e-4)
        self.assertTrue(self.nm.bounded(r))
        self.assertFalse(self.nm.bounded({**r,"kl":-0.0}))
        for key in ("kl","relative_logit_l2"):
            self.assertFalse(self.nm.bounded({**r,key:math.nextafter(r[key],math.inf)}))
        self.assertFalse(self.nm.bounded({**r,"argmax_disagreements":1}))
        q=self.raw["official_short"][:4,:80].astype("<f8")
        self.assertEqual(self.nm.ordered_sum(q[0]),sum(q[0].tolist()))
        row=self.raw["official_short"][:1,:16].copy()
        # Algebraic zero on real data exercises the invalid-zero-denominator guard.
        with self.assertRaisesRegex(ValueError,"reference norm"):
            self.nm.metrics(row-row,row)

    def test_rank_three_native_head_scans_unscored_tail(self):
        raw=self.raw["official_short"]
        x=torch.from_numpy(raw[:70,:16].copy())[None]
        weights=torch.from_numpy(raw[100:121,:16].copy())
        config=SimpleNamespace(hc_count=2,hidden_size=8,vocab_size=21)
        class Family:
            def official_final(self,h):
                self.seen=tuple(h.shape)
                y=torch.nn.functional.linear(h,weights)
                if self.invalid:
                    y[0,-1,0]=float("inf")
                return y
        f=Family()
        f.config=config
        f.invalid=False
        expected=torch.nn.functional.linear(x,weights)[0,63:69].numpy()
        np.testing.assert_array_equal(self.runner.native_head(f,x,64),expected)
        self.assertEqual(f.seen,(1,70,16))
        f.invalid=True
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            self.runner.native_head(f,x,64)
        with self.assertRaisesRegex(ValueError,"rank-three"):
            self.runner.native_head(f,x[0],64)

    def test_pinned_vendor_sparse_selection_and_boundary_ties(self):
        vendor=Path(os.environ["QWEN4_MOE_TEST_VENDOR_SOURCE"])
        from families.qwen4_moe import sources
        self.assertEqual(sources.sha256(vendor),"c9631783e2a1ed9719a325a7a681f19b4e53b3763eaf943bc18d40e5ee0ed164")
        src=vendor.read_text()
        names={"select_topk_indices","select_compression_indices"}
        defs=[ast.get_source_segment(src,f) for f in ast.parse(src).body if isinstance(f,ast.FunctionDef) and f.name in names]
        space={"torch":torch,"F":torch.nn.functional}
        exec("\n".join(defs),space)
        # Select from genuine F32 observations, including a pair of exactly equal
        # observed words, to exercise vendor topk without fabricating an oracle.
        original=self.raw["official_short"][0]
        distinct,counts=np.unique(original,return_counts=True)
        tie=distinct[(counts>1)&(distinct<np.median(distinct))][-1]
        scores=np.concatenate((distinct[distinct>tie][:511],original[original==tie][:2]))
        t=torch.from_numpy(scores)[None,None,:]
        for tail in range(4):
            n=4*513+tail
            mask=torch.arange(n+1)[None]
            selected=space["select_compression_indices"](t,mask,2048,4)[0,0].numpy()
            self.assertEqual(self.sp.cutoff(scores,selected,n-1),(float(tie),2,1))
            bad=selected.copy()
            bad[:4]=bad[4:8]
            with self.assertRaisesRegex(ValueError,"illegal"):
                self.sp.cutoff(scores,bad,n-1)
            bad=selected.copy()
            omitted=next(i for i in (511,512) if i not in selected[:2048:4]//4)
            higher=next(i for i,g in enumerate(bad[:2048:4]//4) if g<511)
            bad[4*higher:4*higher+4]=np.arange(omitted*4,omitted*4+4)
            with self.assertRaisesRegex(ValueError,"optimal"):
                self.sp.cutoff(scores,bad,n-1)
            bad=selected.copy()
            bad[-1]=n
            with self.assertRaisesRegex(ValueError,"illegal"):
                self.sp.cutoff(scores,bad,n-1)

    def test_proof_and_archive_reject_substitution(self):
        from families.qwen4_moe import native_contract as contract
        for geometry in ("tiled","official-full",self.nm.GEOMETRY):
            with self.assertRaisesRegex(ValueError,"identity"):
                contract.validate_proof({"geometry":geometry,"native_f32_qualification":{}},
                                        {"family":"lfm3","checkpoint":"wrong"},{})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises((ValueError,FileNotFoundError)):
                self.nm.archived_arrays(Path(tmp))
