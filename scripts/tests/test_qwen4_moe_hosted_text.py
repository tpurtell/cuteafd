"""CPU protocol tests only: no hosted requests or claimed reference rows."""
import base64
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/reference"))
from families.qwen4_moe import hosted_text as ht, qualification as q, sources, generation_identity as gi
from fidelity_generation import ChatRenderer


def policy():
    # Deliberate protocol-only fake provider strings; not a usable route.
    return {"schema": ht.POLICY_SCHEMA, "endpoint": ht.ENDPOINT, "model_id":"fixture/model",
            "provider_slug":"fixture", "provider":"Fixture", "response_model":"fixture/model",
            "revision":"unknown", "precision":"unknown", "reasoning":{"effort":"high"},
            "max_requests":2, "max_total_prompt_tokens":40000, "max_total_completion_tokens":2048,
            "max_total_microusd":20, "max_call_microusd":10, "max_call_prompt_tokens":20000,
            "approval":"protocol-only, unapproved"}


def body():
    return {"model":sources.CHECKPOINT, "messages":[{"role":"user","content":"Explain the premise of this test."}],
            "temperature":0, "seed":0, "max_tokens":1024, "stream":False, "reasoning_effort":"high"}


def response():
    # Literal contract fixture, not model output or fidelity evidence.
    return {"provider":"Fixture", "model":"fixture/model", "id":"protocol-test",
            "choices":[{"finish_reason":"stop", "message":{"role":"assistant",
                "reasoning":"Structural check.", "content":"Protocol-only text."}}],
            "usage":{"prompt_tokens":20,"completion_tokens":12,"cost":0.000001}}


def record(req, res, pol):
    wire = ht.ordered(req)
    raw = json.dumps(res, indent=2).encode()
    return {"policy_sha256":ht.digest(pol),"request_b64":base64.b64encode(wire).decode(),
            "request_sha256":ht.sha(wire),"response_b64":base64.b64encode(raw).decode(),
            "response_sha256":ht.sha(raw), "utc":"2026-12-11T00:00:00+00:00"}


class HostedProtocolTests(unittest.TestCase):
    def test_policy_and_source_disjoint(self):
        pol = policy()
        ht.validate_policy(pol)
        arm = {**q.IDENTITY, **ht.policy_identity(pol), "endpoint":ht.ENDPOINT, "model_id":pol["model_id"],
               "text_source":"api", "wire_order":"request","template_kwargs":{"preserve_thinking":True}}
        self.assertTrue(ht.valid_arm(arm))
        self.assertFalse(gi.valid_arm(arm))
        for key,value in (("revision","unverified"),("precision","bf16"),("max_requests",True),
                          ("endpoint","https://elsewhere.invalid"),("reasoning",{"effort":"low"})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ht.validate_policy({**pol,key:value})
        for key,value in (("dtype","float32"),("generation_identity_sha256","a"*64),
                          ("in_request_cache",True),("source_pin",{}),("greedy_pilot_sha256",None)):
            self.assertFalse(ht.valid_arm({**arm,key:value}))
        panel={"generation_arm":arm}
        self.assertEqual(q.stage2_schema(panel),q.HOSTED_STAGE2_SCHEMA)
        self.assertIn("hosted_receipts_sha256",q.stage2_files(panel))
        self.assertNotIn("generation_identity_sha256",q.stage2_files(panel))
        self.assertEqual(q.stage2_files({}),q.FILES)

    def test_policy_provider_receipt_and_raw_bytes(self):
        pol = policy()
        req = ht.resolved_request(body(), pol)
        self.assertEqual(req["provider"],{"only":["fixture"],"allow_fallbacks":False,
                                        "require_parameters":True})
        rec = record(req,response(),pol)
        self.assertEqual(ht.decode_record(rec,pol),(req,response()))
        for key,val in (("provider","Different"),("model","other/model"),
                        ("id",""),("choices",[])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ht.decode_record(record(req,{**response(),key:val},pol),pol)
        for key,val in (("seed",False),("provider",{"only":["fixture"],"allow_fallbacks":True}),
                        ("provider",{"only":["fixture","fallback"],"allow_fallbacks":False}),
                        ("reasoning",{"effort":"low"}),("stream",True),("max_tokens",1025)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ht.decode_record(record({**req,key:val},response(),pol),pol)
        for key,val in (("request_sha256","f"*64),("response_sha256","f"*64),
                        ("policy_sha256","f"*64),("utc","2026-12-11T00:00:00")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ht.decode_record({**rec,key:val},pol)
        # Same JSON object, different exact request wire hash.
        reverse = record(dict(reversed(list(req.items()))),response(),pol)
        self.assertNotEqual(rec["request_sha256"],reverse["request_sha256"])
        self.assertEqual(ht.decode_record(reverse,pol)[0],req)
        with self.assertRaises(ValueError):
            ht.unique_json(b'{"provider":"one","provider":"two"}')

    def test_usage_and_attempts(self):
        pol=policy()
        req=ht.resolved_request(body(),pol)
        row=record(req,response(),pol)
        self.assertEqual(ht.validate_usage([row],pol),[20,12,1])
        with self.assertRaises(ValueError):
            ht.validate_usage([row,row],pol)
        with self.assertRaises(ValueError):
            ht.validate_usage([row],{**pol,"max_total_prompt_tokens":1})
        with self.assertRaises(ValueError):
            ht.validate_usage([row],pol,next_completion=5000,requested=True)
        with tempfile.TemporaryDirectory() as d, patch.object(ht.HostedClient,"request",
                    side_effect=AssertionError("network prohibited")):
            renderer=type("Renderer",(),{"identity":{},"prompt":lambda self,b:[1]})()
            client=ht.HostedClient(renderer,d,identity={},policy=pol)
            with self.assertRaisesRegex(ValueError,"raw receipt"):
                client(body())
            ht._write(Path(d)/"unknown.attempt",{"request_sha256":"unknown"})
            with self.assertRaisesRegex(ValueError,"unresolved attempt"):
                client.check_usage()

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_TEST_SNAPSHOT"),"actual pinned native tokenizer optional")
    def test_pinned_native_reconstruction_replay_and_role_refusal(self):
        from checkpoint_tokenizer import load_tokenizer
        snapshot=Path(os.environ["QWEN4_MOE_TEST_SNAPSHOT"])
        ident=sources.verify_metadata(snapshot)
        renderer=ChatRenderer(load_tokenizer(snapshot,chat=True))
        pol=policy()
        req=ht.resolved_request(body(),pol)
        rec=record(req,response(),pol)
        prompt,gen,roles,_,_=ht.reconstruct(renderer,req,response(),pol)
        self.assertIn("gen",roles)
        self.assertIn("ctx",roles)
        visible=renderer.tokenizer.decode([g for g,r in zip(gen,roles) if r=="gen"])
        self.assertEqual(visible,"Structural check.Protocol-only text.")
        self.assertTrue(all(x < 248044 for x,r in zip(gen,roles) if r=="gen"))
        self.assertEqual(prompt,renderer.prompt(req))
        # Protocol replay only; no scored/published panel or fake full records.
        with tempfile.TemporaryDirectory() as temp, patch.object(ht.HostedClient,"request",
                    side_effect=AssertionError("network prohibited")):
            d=Path(temp)
            client=ht.HostedClient(renderer,d/"cache",identity=ident,policy=pol)
            key=rec["request_sha256"]
            ht._write(client.directory/(key+".attempt"),{"request_sha256":key})
            ht._write(client.directory/(key+".response.json"),rec)
            chat=client(body())
            self.assertEqual(chat["probe"]["generated_roles"],roles)
            self.assertEqual(chat["probe"]["generated"],gen)
            self.assertTrue(ht.valid_arm(client.identity))
            # Minimal turn contract fixture (NOT a Standard/passing record).
            t={"prompt_tokens":len(prompt),"generated_tokens":len(gen),**ht.turn_evidence(chat)}
            panel={"set_sha256":"protocol-only","generation_arm":client.identity,
                "windows":[{"id":"protocol-only","block":"A","tokens":prompt+gen,
                "roles":["ctx"]*len(prompt)+roles,"score_from":len(prompt),
                "provenance":{"engine":"api","turns":[t],"scored_end_turn":1,
                              "scored_generated":roles.count("gen"),"generation":chat["generation_provenance"]}}]}
            client.seal(d/"evidence",panel,snapshot)
            evidence=json.loads((d/"evidence/hosted-generation.json").read_bytes())
            self.assertEqual(ht.validate_receipts(d/"evidence",panel,pol,evidence)["hosted_receipt_count"],1)
            bad=copy.deepcopy(panel)
            bad["windows"][0]["roles"][len(prompt)+roles.index("ctx")]="gen"
            bad["windows"][0]["provenance"]["scored_generated"]+=1
            with self.assertRaisesRegex(ValueError,"generated role extent"):
                ht.validate_receipts(d/"evidence",bad,pol,evidence)
            bad=copy.deepcopy(panel)
            bad["windows"][0]["provenance"]["turns"][0]["raw_response_sha256"]="0"*64
            with self.assertRaisesRegex(ValueError,"turn IDs/roles"):
                ht.validate_receipts(d/"evidence",bad,pol,evidence)


if __name__=="__main__":
    unittest.main()
