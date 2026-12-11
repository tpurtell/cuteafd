"""CPU protocol tests only: no hosted requests or claimed reference rows."""
import base64
import copy
import json
import io
from types import SimpleNamespace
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
            "approval":"protocol-only, unapproved", "usage_matching":"exact-local-prompt-completion-visible-reasoning"}


def body():
    return {"model":sources.CHECKPOINT, "messages":[{"role":"user","content":"Explain the premise of this test."}],
            "temperature":0, "seed":0, "max_tokens":1024, "stream":False, "reasoning_effort":"high"}


def response():
    # Literal contract fixture, not model output or fidelity evidence.
    return {"provider":"Fixture", "model":"fixture/model", "id":"protocol-test",
            "choices":[{"finish_reason":"stop", "message":{"role":"assistant",
                "reasoning":"Structural check.", "content":"Protocol-only text."}}],
            "usage":{"prompt_tokens":20,"completion_tokens":12,"cost":0.000001,
                     "completion_tokens_details":{"reasoning_tokens":3}}}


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

    def test_usage_and_attempts_live_mock(self):
        pol=policy()
        renderer=type("Renderer",(),{"identity":{}, "prompt":lambda self,b:[1]*20})()
        fixture=([1]*20,[2]*12,["gen"]*12,response()["choices"][0]["message"],"stop")
        def reconstruct_contract(renderer, request, raw, policy):
            ht.validate_response(raw, policy)
            return fixture
        with tempfile.TemporaryDirectory() as d, patch.object(ht,"reconstruct",side_effect=reconstruct_contract):
            root=Path(d)
            key=root/"mock-key"
            fake="ProtocolOnlyFakeKeyNotARealSecret"
            key.write_text(fake)
            key.chmod(0o600)
            cache=root/"cache"
            client=ht.HostedClient(renderer,cache,identity={},policy=pol,key_file=key,live=True)
            first=ht.resolved_request(body(),pol)
            first_key=ht.sha(ht.ordered(first))
            second={**body(),"messages":[{"role":"user","content":"Second protocol case."}]}
            second_key=ht.sha(ht.ordered(ht.resolved_request(second,pol)))
            def transport(request):
                self.assertTrue((cache/(first_key+".attempt")).exists())
                self.assertEqual(request.full_url,ht.ENDPOINT)
                self.assertEqual(request.get_header("Authorization"),"Bearer "+fake)
                self.assertNotIn(fake.encode(),request.data)
                # First response rejected but its actual bytes survive and no
                # selected generated row can reference them.
                raw={**response(),"provider":"Wrong"}
                return io.BytesIO(ht.ordered(raw))
            with patch.object(client,"transport",side_effect=transport) as mock:
                with self.assertRaisesRegex(ValueError,"rejected or abandoned"):
                    client(body())
                with self.assertRaisesRegex(ValueError,"rejected or abandoned"):
                    client(body())
                self.assertEqual(mock.call_count,1)
            rows=client.records()
            self.assertEqual([r["status"] for r in rows],["rejected"])
            self.assertEqual(client.check_usage()[1],[20,12,1])
            good={**response(),"id":"second"}
            with patch.object(client,"transport",return_value=io.BytesIO(ht.ordered(good))) as mock:
                self.assertEqual(client(second)["probe"]["generated"],[2]*12)
                self.assertEqual(mock.call_count,1)
            self.assertEqual([r["status"] for r in client.records()],["rejected","usable"])
            self.assertEqual(client.used,{second_key})
            self.assertEqual(client.check_usage()[1],[40,24,2])
            with self.assertRaisesRegex(ValueError,"ordered attempts"):
                ht.validate_ledger(list(reversed(client.records())),pol,renderer)
            bad=copy.deepcopy(client.records())
            bad[0]["status"]="usable"
            with self.assertRaisesRegex(ValueError,"classification differs"):
                ht.validate_ledger(bad,pol,renderer)
            for path in cache.iterdir():
                self.assertNotIn(fake.encode(),path.read_bytes())
            replay=ht.HostedClient(renderer,cache,identity={},policy=pol)
            with self.assertRaisesRegex(ValueError,"replay-only"):
                replay.request(first)
            self.assertEqual(replay(second)["probe"]["generated"],[2]*12)

    def test_failed_attempt_abandonment_and_secret_echo(self):
        pol={**policy(),"max_requests":3,"max_total_prompt_tokens":60000,
             "max_total_completion_tokens":3072,"max_total_microusd":30}
        renderer=type("Renderer",(),{"identity":{}, "prompt":lambda self,b:[1]})()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            key=root/"mock-key"
            fake="ProtocolOnlyFakeKeyNotARealSecret"
            key.write_text(fake);key.chmod(0o600)
            cache=root/"cache"
            client=ht.HostedClient(renderer,cache,identity={},policy=pol,key_file=key,live=True)
            received=ht.sha(ht.ordered(ht.resolved_request(body(),pol)))
            with patch.object(client,"transport",side_effect=RuntimeError(fake)) as mock:
                with self.assertRaisesRegex(ValueError,"unresolved attempt") as error:
                    client(body())
                self.assertNotIn(fake,str(error.exception))
                with self.assertRaisesRegex(ValueError,"unresolved attempt"):
                    client(body())
                self.assertEqual(mock.call_count,1)
            client.resolve_abandoned(received,approval="fixture audited abandonment")
            with self.assertRaisesRegex(ValueError,"not unresolved"):
                client.resolve_abandoned(received,approval="fixture repeat")
            self.assertEqual(client.check_usage()[1],[20000,1024,10])
            with self.assertRaisesRegex(ValueError,"rejected or abandoned"):
                client(body())
            second={**body(),"messages":[{"role":"user","content":"Second protocol case."}]}
            with patch.object(client,"transport",return_value=io.BytesIO(ht.ordered({"error":fake}))):
                with self.assertRaisesRegex(ValueError,"quarantined") as error:
                    client(second)
                self.assertNotIn(fake,str(error.exception))
            self.assertEqual([r["status"] for r in client.records()],["abandoned","unresolved"])
            for path in cache.iterdir():
                self.assertNotIn(fake.encode(),path.read_bytes())

    def test_response_refusal_and_explicit_source_declaration(self):
        from fidelity_windows import validate_text_source
        pol=policy()
        for mutation in (lambda r:r["usage"].pop("completion_tokens_details"),
                         lambda r:r["choices"][0]["message"].update(reasoning=""),
                         lambda r:r["choices"][0].update(finish_reason="content_filter"),
                         lambda r:r["usage"].update(completion_tokens=1025),
                         lambda r:r["usage"].update(cost=1),
                         lambda r:r["choices"][0]["message"].update(role="user")):
            raw=response(); mutation(raw)
            with self.assertRaises(ValueError):
                ht.validate_response(raw,pol)
        arm={**q.IDENTITY, **ht.policy_identity(pol), "endpoint":ht.ENDPOINT, "model_id":pol["model_id"],
             "text_source":"api", "wire_order":"request","template_kwargs":{"preserve_thinking":True}}
        panel={"family":"qwen4_moe","checkpoint":sources.CHECKPOINT,"generation_arm":arm}
        with self.assertRaisesRegex(ValueError,"official API declaration"):
            validate_text_source(panel)
        panel["text_source_declaration"]=ht.source_declaration(arm)
        validate_text_source(panel)
        panel["text_source_declaration"]["relationship"]="higher_fidelity_same_model"
        with self.assertRaises(ValueError): validate_text_source(panel)

    def test_multi_turn_mask_preservation_and_rewrite(self):
        pol=policy()
        # Abstract protocol positions only, not a reference panel.
        first=([1,2],[3,4],["gen","ctx"])
        second=([1,2,3,4,5],[6,7],["ctx","gen"])
        index={};turns=[]
        for i,(p,g,m) in enumerate((first,second)):
            req={**ht.resolved_request(body(),pol),"messages":[{"role":"user","content":str(i)}]}
            raw=response();raw["id"]=str(i)
            raw["usage"].update(prompt_tokens=len(p),completion_tokens=len(g))
            rec=record(req,raw,pol);k=rec["request_sha256"]
            turns.append({"request_sha256":k,"raw_response_sha256":rec["response_sha256"],
                          "prompt_ids_sha256":ht.digest(p),"generated_ids_sha256":ht.digest(g),
                          "generated_roles_sha256":ht.digest(m),"prompt_tokens":len(p),"generated_tokens":len(g)})
            index[k]=(p,g,m,rec,raw)
        k=turns[-1]["request_sha256"];p,g,m,rec,raw=index[k]
        gen={**ht.policy_identity(pol),**turns[-1],"provider":raw["provider"],"response_id":raw["id"],
             "response_model":raw["model"],"usage":raw["usage"],"local_prompt_tokens":len(p),
             "local_completion_tokens":len(g),"finish_reason":"stop","date":rec["utc"]}
        roles=["ctx","ctx","gen","ctx","ctx","ctx","gen"]
        panel={"windows":[{"id":"protocol","block":"A","tokens":p+g,"roles":roles,"score_from":2,
                           "provenance":{"engine":"api","turns":turns,"scored_end_turn":2,
                                         "scored_generated":2,"generation":gen}}]}
        ht.validate_window_receipts(panel,pol,index,set(index))
        # Rewritten earlier history cannot claim an earlier generated token.
        p2=[1,2,9,4,5];index[k]=(p2,g,m,rec,raw)
        rewritten=copy.deepcopy(panel)
        rewritten["windows"][0]["tokens"]=p2+g
        t=rewritten["windows"][0]["provenance"]
        t["turns"][-1]["prompt_ids_sha256"]=ht.digest(p2)
        t["generation"]["prompt_ids_sha256"]=ht.digest(p2)
        with self.assertRaisesRegex(ValueError,"final turn provenance"):
            ht.validate_window_receipts(rewritten,pol,index,set(index))
        rewritten["windows"][0]["roles"][2]="ctx";t["scored_generated"]=1
        ht.validate_window_receipts(rewritten,pol,index,set(index))
        with self.assertRaisesRegex(ValueError,"turn receipt absent"):
            ht.validate_window_receipts(rewritten,pol,index,{k})

    def test_hosted_bundle_mixed_sources_and_public_description(self):
        from families.qwen4_moe import stage2_probes
        import importlib.util
        root=Path(__file__).resolve().parents[2]
        def module(name, path):
            spec=importlib.util.spec_from_file_location(name,root/path)
            value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
            return value
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp);directory=path/"golden/evidence";directory.mkdir(parents=True)
            pol=policy()
            arm={**q.IDENTITY,**ht.policy_identity(pol),"endpoint":ht.ENDPOINT,
                 "model_id":pol["model_id"],"text_source":"api","wire_order":"request",
                 "template_kwargs":{"preserve_thinking":True}}
            panel={"generation_arm":arm,"set_sha256":"protocol-only"}
            for name in q.stage2_files(panel).values():
                (directory/name).write_text("{}")
            foreign=directory/"generation-identity.json"
            foreign.write_text("{}")
            with self.assertRaisesRegex(ValueError,"mixed native/hosted"):
                stage2_probes.seal_bundle(path,panel)
            inventory=json.loads((directory/"evidence-manifest.json").read_text())
            self.assertEqual(inventory["schema"],q.HOSTED_STAGE2_SCHEMA)
            self.assertIn("hosted-generation.json",[x["path"] for x in inventory["files"]])
            foreign.unlink()
            (directory/"evidence-manifest.json").unlink()
            with patch.object(q,"stage2_evidence",side_effect=ValueError("deliberately no qualification")):
                with self.assertRaisesRegex(ValueError,"deliberately no qualification"):
                    stage2_probes.seal_bundle(path,panel)
            (directory/"evidence-manifest.json").unlink()
            native={"generation_arm":{},"set_sha256":"protocol-only"}
            for name in q.stage2_files(native).values():
                if not (directory/name).exists(): (directory/name).write_text("{}")
            with self.assertRaisesRegex(ValueError,"mixed hosted/native"):
                stage2_probes.seal_bundle(path,native)
        pack=module("hosted_pack_test","scripts/bench/package-reference-only-fidelity.py")
        description=pack.qwen_hosted_text_note(ht.policy_identity(policy()))
        for word in ("Fixture","unknown","Visible text","exactly","separate F32"):
            self.assertIn(word,description)
        builder=module("hosted_set_test","scripts/bench/fidelity-set.py")
        args=["--family","qwen4_moe","--model",sources.CHECKPOINT,"--checkpoint",sources.CHECKPOINT,
              "--version","protocol-only","--tokenizer","missing","--arm-manifest","missing",
              "--snapshot","missing","--legacy-reference","missing","--recipe","v2","--backend","api"]
        # Refuse invalid routes before opening any checkpoint, credentials or API.
        for extra in ([],["--api-base","https://elsewhere.invalid"],["--qwen4-moe-hosted-live"]):
            with self.assertRaises(SystemExit) as error: builder.main(args+extra)
            self.assertEqual(error.exception.code,2)

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_TEST_SNAPSHOT"),"actual pinned native tokenizer optional")
    def test_pinned_native_reconstruction_replay_and_role_refusal(self):
        from checkpoint_tokenizer import load_tokenizer
        snapshot=Path(os.environ["QWEN4_MOE_TEST_SNAPSHOT"])
        ident=sources.verify_metadata(snapshot)
        renderer=ChatRenderer(load_tokenizer(snapshot,chat=True))
        pol=policy()
        req=ht.resolved_request(body(),pol)
        raw=response()
        msg=raw["choices"][0]["message"]
        raw["usage"]["prompt_tokens"]=len(renderer.prompt(req))
        raw["usage"]["completion_tokens"]=len(renderer.completion(req,{**msg,"reasoning_content":msg["reasoning"],"tool_calls":[]}))
        raw["usage"]["completion_tokens_details"]["reasoning_tokens"]=len(renderer.tokenizer.tokenize_segment(msg["reasoning"],allow_special=False))
        for field in ("prompt_tokens","completion_tokens"):
            bad=copy.deepcopy(raw);bad["usage"][field]+=1
            with self.assertRaisesRegex(ValueError,"provider/local token usage"):
                ht.reconstruct(renderer,req,bad,pol)
        for marker in ("<think>","</think>","<tool_call>","<|im_end|>"):
            bad=copy.deepcopy(raw);bad["choices"][0]["message"]["content"]=marker
            with self.assertRaisesRegex(ValueError,"literal special"):
                ht.reconstruct(renderer,req,bad,pol)
        rec=record(req,raw,pol)
        prompt,gen,roles,_,_=ht.reconstruct(renderer,req,raw,pol)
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
            a=ht.attempt_record(ht.ordered(req),pol,0)
            ht._write(client.directory/(key+".attempt"),a)
            ht._write(client.directory/(key+".response.json"),ht.response_record(a,base64.b64decode(rec["response_b64"])))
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
