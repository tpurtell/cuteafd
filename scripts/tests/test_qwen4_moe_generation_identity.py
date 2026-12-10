"""CPU-only protocol rejection tests; no fake model-generated proof."""
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.qwen4_moe import generation_identity as gi, text, qualification as q


def protocol_shape(precision=gi.Precision.BF16, prompts=None):
    """In-memory validator branch fixture, deliberately incapable of passing.

    No generated reference/score rows or valid forecast. Token extents and
    digests are protocol test values (not logits). Native tokenizer integration
    may supply authentic rendered input IDs, never generated reference output.
    """
    bodies = [{"temperature": 0, "seed": 0, "stream": False,
               "messages": [{"role": "user", "content": f"fixture {block}"}],
               "tools": [{"type": "function"}] if block == "A" else []}
              for block in "ABDE"]
    if prompts is None:
        prompts = [(block, body, [i+1]*(9000 if block=="B" else 10), 32 if block=="E" else 1)
                   for i, (block,body) in enumerate(zip("ABDE",bodies))]
    manifest = {"schema": gi.PROMPTS_SCHEMA, "cases": [
        {"block": block, "body": body, "limit": limit} for block,body,_,limit in prompts]}
    binding = {"dtype":precision.value,"device":"cuda","route":precision.route,"gpu":"CPU protocol fixture",
               "compute_capability":[12,1],"use_cache":True,"prefix_cache":False,
               "do_sample":False,"speculation":False}
    rows = []
    for block, body, ids, limit in prompts:
        # Deliberately protocol-only ID and digest shape, not model output.
        arm = {"initial_cache":"none","finite":True,"generated_ids":[1]*limit,
               "logits_sha256":[gi.digest("protocol shape; not a logit")]*limit,
               "logits_dtype":precision.value,"seconds":0.002*limit,"prefill_seconds":0.001,
               "peak_cuda_bytes":1,"peak_rss_bytes":1}
        rows.append({"block":block,"requested_limit":limit,"prompt_ids":ids,"prompt_sha256":gi.digest(ids),
                     "request_sha256":gi.digest(body),"tool_turn":bool(body.get("tools")),
                     "arms":[{**copy.deepcopy(arm),"cold_arm":i} for i in range(2)],
                     "parse":{"retokenization":"none: native generated IDs and ID-level parser",
                              "parse_outcome":"parsed","stop":"length"}})
    receipt = {"schema":gi.SCHEMA,"passed":True,"binding":binding,"prompts_sha256":gi.digest(manifest),
               "cases":rows,"forecast_tokens":53*1024,"planned_topup_b":0,
               "forecast_seconds":None}  # Never qualifies. All tests assert rejection.
    return receipt, manifest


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
        self.assertFalse(gi.valid_arm({**arm, "source_pin": {**arm["source_pin"], "greedy_pilot_sha256": None}}))
        full={**arm, **q.IDENTITY, "template_kwargs":{"preserve_thinking":True},
              "speculation":False,"prefix_cache":False}
        # Isolate new metadata rejection without making a passing fake panel.
        panel={"family":"qwen4_moe","checkpoint":gi.sources.CHECKPOINT,"reference_snapshot":q.IDENTITY,
               "generation_arm":full,"recipe":{"version":{"id":"own-text-v2"}},"windows":[
                   {"provenance":{"generation":{"greedy_pilot_sha256":None}}}]}
        with patch.object(q,"validate_set"):
            with self.assertRaisesRegex(ValueError,"native generation identity"):
                q.validate_own_text(panel)

    def test_shared_resident_memory_uma_and_discrete(self):
        # Fixed injected budgets: no GPU calls, no live host-memory reliance.
        extent = 70_075_214_360
        with tempfile.TemporaryDirectory() as tmp:
            info=Path(tmp)/"meminfo"
            info.write_text("MemFree: 1024 kB\nMemAvailable: 125829120 kB\n")
            uma=SimpleNamespace(synchronize=lambda:None,current_device=lambda:0,
                get_device_properties=lambda _:SimpleNamespace(is_integrated=True,total_memory=119*2**30),
                mem_get_info=lambda *_:self.fail("UMA must not use raw CUDA-free gate"))
            self.assertEqual(gi.admit_resident_text(uma,extent,meminfo=info),
                             (119*2**30,119*2**30,"MemAvailable"))
            info.write_text("MemAvailable: 1 kB\n")
            with self.assertRaisesRegex(ValueError,"allocatable .*MemAvailable"):
                gi.admit_resident_text(uma,extent,meminfo=info)
            info.write_text("MemFree: 120000000 kB\n")
            with self.assertRaisesRegex(ValueError,"MemAvailable"):
                gi.admit_resident_text(uma,extent,meminfo=info)
            discrete=SimpleNamespace(synchronize=lambda:None,current_device=lambda:0,
                get_device_properties=lambda _:SimpleNamespace(is_integrated=False,total_memory=96*2**30),
                mem_get_info=lambda _: (extent,96*2**30))
            # Invalid host MemAvailable is irrelevant for a discrete device.
            self.assertEqual(gi.admit_resident_text(discrete,extent,meminfo=info),
                             (extent,96*2**30,"cudaMemGetInfo"))
            with self.assertRaisesRegex(ValueError,"allocatable .*cudaMemGetInfo"):
                gi.admit_resident_text(discrete,extent+1,meminfo=info)
            for bad in (True,0,-1):
                with self.assertRaisesRegex(ValueError,"resident text extent"):
                    gi.admit_resident_text(discrete,bad,meminfo=info)

    def test_identity_deep_negative_boundaries(self):
        def reject(edit, message, precision=gi.Precision.BF16):
            receipt,_=protocol_shape(precision)
            edit(receipt)
            with self.assertRaisesRegex(ValueError,message):
                gi.validate_identity(receipt,receipt["binding"])
        for precision in gi.Precision:
            with self.subTest(precision=precision):
                # Shape reaches final forecast bar, but is not a valid receipt.
                reject(lambda _:None,"unapproved identity full-recipe",precision)
        for key,value in (("dtype","float16"),("compute_capability",[True,1]),("gpu",""),
                          ("device","cpu"),("route","wrong"),("use_cache",False),
                          ("prefix_cache",True),("do_sample",True),("speculation",True)):
            with self.subTest(binding=key):
                reject(lambda r:r["binding"].__setitem__(key,value),
                       "unsupported generation dtype" if key=="dtype" else "identity route differs")
        reject(lambda r:r["binding"].__setitem__("greedy_pilot_sha256",None),"matching measured")
        reject(lambda r:r["cases"][0]["arms"][0].__setitem__("greedy_pilot_sha256",None),"matching measured")
        reject(lambda r:r.__setitem__("greedy_pilot_sha256",None),"matching measured")
        reject(lambda r:r.__setitem__("cases",[]),"missing identity cases")
        reject(lambda r:r["cases"].append(copy.deepcopy(r["cases"][0])),"invalid identity prompt")
        for key,value in (("prompt_ids",[True]),("prompt_sha256","0"*64),("requested_limit",True),
                          ("block","C"),("request_sha256","not a digest"),("tool_turn",1)):
            with self.subTest(prompt=key):
                reject(lambda r:r["cases"][0].__setitem__(key,value),"invalid identity prompt")
        reject(lambda r:r["cases"][0].__setitem__("arms",[]),"two independent cold-cache arms")
        for key,value in (("cold_arm",False),("initial_cache","reused"),("finite",False),
                          ("generated_ids",[True]),("logits_dtype","float32"),("logits_sha256",["x"*64]),
                          ("seconds",0),("prefill_seconds",9),("peak_cuda_bytes",False),("peak_rss_bytes",0)):
            with self.subTest(arm=key):
                reject(lambda r:r["cases"][0]["arms"][0].__setitem__(key,value),"invalid cold-arm")
        reject(lambda r:r["cases"][0]["arms"][1].__setitem__("generated_ids",[2]),"same-route native IDs")
        reject(lambda r:r["cases"][0]["arms"][1].__setitem__("logits_sha256",[gi.digest("different protocol hash")]),
               "same-route native IDs")
        reject(lambda r:r["cases"][-1]["arms"][0]["generated_ids"].__setitem__(0,text.IM_END),
               "invalid cold-arm")
        reject(lambda r:r["cases"][0]["parse"].__setitem__("stop","im_end"),"missing native parse")
        reject(lambda r:r["cases"][0]["parse"].__setitem__("parse_outcome","unknown"),"missing native parse")
        reject(lambda r:r["cases"].pop(),"identity lacks short")
        reject(lambda r:r["cases"][0].__setitem__("tool_turn",False),"identity lacks short")
        def no_long(r):
            row=r["cases"][1]
            row["prompt_ids"]=[9]
            row["prompt_sha256"]=gi.digest(row["prompt_ids"])
        reject(no_long,"identity lacks short")
        def early_stop(r):
            row=r["cases"][-1]
            for arm in row["arms"]:
                arm["generated_ids"]=[text.IM_END]
                arm["logits_sha256"]=arm["logits_sha256"][:1]
            row["parse"]["stop"]="im_end"
        reject(early_stop,"identity lacks short")
        for key,value in (("planned_topup_b",1),("forecast_tokens",1),("forecast_seconds",12*3600+1),
                          ("forecast_seconds",1),("forecast_seconds",float("nan"))):
            with self.subTest(forecast=key,value=value):
                reject(lambda r:r.__setitem__(key,value),"unapproved identity full-recipe")

    def test_manifest_and_bool_controls(self):
        receipt, manifest=protocol_shape()
        gi.validate_prompt_manifest(receipt,manifest,receipt["prompts_sha256"])  # request shape only
        for key,value in (("schema","cuteafd.qwen4_moe.pilot-prompts/1"),("cases",[]),
                          ("greedy_pilot_sha256",None)):
            with self.subTest(manifest=key):
                bad={**manifest,key:value}
                with self.assertRaisesRegex(ValueError,"manifest differs"):
                    gi.validate_prompt_manifest(receipt,bad,receipt["prompts_sha256"])
        with self.assertRaisesRegex(ValueError,"manifest differs"):
            gi.validate_prompt_manifest(receipt,manifest,"0"*64)
        for key,value in (("temperature",False),("seed",False),("seed",0.0),("stream",0)):
            with self.subTest(request=key,value=value):
                r,m=protocol_shape()
                body=m["cases"][0]["body"]
                body[key]=value
                # Match hashes to isolate typed control check, never make a reference.
                r["cases"][0]["request_sha256"]=gi.digest(body)
                r["prompts_sha256"]=gi.digest(m)
                self.assertFalse(gi.deterministic_request(body))
                with self.assertRaisesRegex(ValueError,"case request differs"):
                    gi.validate_prompt_manifest(r,m,r["prompts_sha256"])
                client=object.__new__(gi.IdentityClient)
                with self.assertRaisesRegex(ValueError,"deterministic fixed"):
                    client(body)  # before inherited cache access
                with self.assertRaisesRegex(ValueError,"deterministic fixed"):
                    client.generate(body)
        for key,value in (("limit",True),("block","E")):
            r,m=protocol_shape()
            m["cases"][0][key]=value
            r["prompts_sha256"]=gi.digest(m)
            with self.assertRaisesRegex(ValueError,"case request differs"):
                gi.validate_prompt_manifest(r,m,r["prompts_sha256"])

    def test_stage2_schema_and_mixed_file_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            directory=root/"golden/evidence"
            directory.mkdir(parents=True)
            path=directory/"evidence-manifest.json"
            panel={"set_sha256":gi.digest("protocol-only set identity")}
            for bundle in ({"schema":"cuteafd.qwen4_moe.stage2-evidence/1","set_sha256":panel["set_sha256"]},
                           {"schema":"cuteafd.qwen4_moe.stage2-evidence/2","set_sha256":"0"*64},
                           {"schema":"cuteafd.qwen4_moe.stage2-evidence/2","set_sha256":panel["set_sha256"],
                            "greedy_pilot_sha256":None}):
                path.write_text(json.dumps(bundle))
                with self.assertRaisesRegex(ValueError,"manifest binding differs"):
                    q.stage2_evidence(root,panel)
            path.write_text(json.dumps({"schema":"cuteafd.qwen4_moe.stage2-evidence/2","set_sha256":panel["set_sha256"]}))
            with self.assertRaisesRegex(ValueError,"reviewed Stage2 evidence manifest differs"):
                q.stage2_evidence(root,panel,reviewed_bundle_sha="0"*64)
            old=directory/"greedy-pilot.json"
            old.write_text("{}")
            path.write_text(json.dumps({"schema":"cuteafd.qwen4_moe.stage2-evidence/2",
                "set_sha256":panel["set_sha256"],"files":[{"path":old.name,
                "sha256":gi.sources.sha256(old),"bytes":old.stat().st_size}]}))
            with self.assertRaisesRegex(ValueError,"mixed legacy"):
                q.stage2_evidence(root,panel)
            with self.assertRaisesRegex(ValueError,"mixed legacy"):
                q.expected_source_identity(root,{"diagnostic_only":False,
                    "gates":{"greedy_pilot_sha256":None}},panel)

    def test_fidelity_set_cli_missing_dtype_and_legacy_flag(self):
        spec=importlib.util.spec_from_file_location("fidelity_set_cli",ROOT/"scripts/bench/fidelity-set.py")
        cli=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        args=["--family","qwen4_moe","--model",gi.sources.CHECKPOINT,"--checkpoint",gi.sources.CHECKPOINT,
              "--version","protocol-only","--tokenizer","/never-read","--arm-manifest","/never-read",
              "--backend","hf","--recipe","v2","--snapshot","/never-read","--legacy-reference","/never-read",
              "--qwen4-moe-device","cuda","--qwen4-moe-lfs-lock","/never-read","--qwen4-moe-lfs-sha","0"*64,
              "--qwen4-moe-runtime-lock","/never-read","--qwen4-moe-runtime-sha","0"*64,
              "--qwen4-moe-generation-identity","/never-read","--qwen4-moe-generation-identity-sha","0"*64,
              "--qwen4-moe-legacy-sha","0"*64]
        for more,message in (([],"explicit generation dtype"),
                (["--qwen4-moe-pilot","/never-read"],"unrecognized arguments"),
                (["--qwen4-moe-generation-dtype","bf16"],"invalid choice")):
            stream=io.StringIO()
            with patch.object(gi.sources,"verify_metadata",side_effect=AssertionError("must refuse before load")):
                with contextlib.redirect_stderr(stream), self.assertRaises(SystemExit) as error:
                    cli.main(args+more)
            self.assertEqual(error.exception.code,2)
            self.assertIn(message,stream.getvalue())

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_TEST_SNAPSHOT")
                         and os.environ.get("QWEN4_MOE_TEST_PROMPTS"),
                         "actual pinned tokenizer and historic prompt source optional")
    def test_actual_native_prompt_request_shape_only(self):
        from checkpoint_tokenizer import load_tokenizer
        from fidelity_generation import ChatRenderer
        path=Path(os.environ["QWEN4_MOE_TEST_PROMPTS"])
        self.assertEqual(gi.sources.sha256(path),
                         "fb1f108ae2d62d68de44b3ab59164d409de74b47ea3b5066ab0458e805713e12")
        old=json.loads(path.read_bytes())
        self.assertEqual(old["schema"],"cuteafd.qwen4_moe.pilot-prompts/1")
        renderer=ChatRenderer(load_tokenizer(os.environ["QWEN4_MOE_TEST_SNAPSHOT"],chat=True))
        native=[(c["block"],c["body"],renderer.prompt(c["body"]),c["limit"]) for c in old["cases"]]
        r,m=protocol_shape(prompts=native)
        gi.validate_prompt_manifest(r,m,r["prompts_sha256"])
        with self.assertRaisesRegex(ValueError,"unapproved identity full-recipe"):
            gi.validate_identity(r,r["binding"])
        # The existing genuine prompts are used only for renderer/request
        # protocol tests, not an E32 retry or a reviewed new manifest.
        with self.assertRaisesRegex(ValueError,"manifest differs"):
            gi.validate_prompt_manifest(r,old,r["prompts_sha256"])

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
