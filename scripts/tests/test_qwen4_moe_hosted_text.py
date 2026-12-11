"""CPU protocol tests only: no hosted requests or claimed reference rows."""
import base64
import copy
import json
import io
from types import ModuleType, SimpleNamespace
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
        length={**pol,"usage_matching":ht.LENGTH_USAGE}
        ht.validate_policy(length)
        self.assertNotEqual(ht.digest(length),ht.digest(pol))
        with self.assertRaises(ValueError):
            ht.validate_policy({**pol,"usage_matching":"tolerate-three"})
        arm = {**q.IDENTITY, **ht.policy_identity(pol), "endpoint":ht.ENDPOINT, "model_id":pol["model_id"],
               "text_source":"api", "wire_order":"request","template_kwargs":{"preserve_thinking":True}}
        self.assertTrue(ht.valid_arm(arm))
        self.assertFalse(ht.valid_arm({**arm,"hosted_usage_matching":"tolerate-three"}))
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
        fixture=([1]*20,[2]*12,["gen"]*12,response()["choices"][0]["message"],"stop",
                 ht._completion_extent([2]*12,[2]*12,[],mode="full-native-completion"))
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
            extent=ht._completion_extent(g,g,[],mode="full-native-completion")
            turns.append({"reconstruction_extent":extent,"request_sha256":k,"raw_response_sha256":rec["response_sha256"],
                          "prompt_ids_sha256":ht.digest(p),"generated_ids_sha256":ht.digest(g),
                          "generated_roles_sha256":ht.digest(m),"prompt_tokens":len(p),"generated_tokens":len(g)})
            index[k]=(p,g,m,rec,raw,extent)
        k=turns[-1]["request_sha256"];p,g,m,rec,raw,extent=index[k]
        gen={**ht.policy_identity(pol),**turns[-1],"provider":raw["provider"],"response_id":raw["id"],
             "response_model":raw["model"],"usage":raw["usage"],"local_prompt_tokens":len(p),
             "local_completion_tokens":len(g),"finish_reason":"stop","date":rec["utc"]}
        roles=["ctx","ctx","gen","ctx","ctx","ctx","gen"]
        panel={"windows":[{"id":"protocol","block":"A","tokens":p+g,"roles":roles,"score_from":2,
                           "provenance":{"engine":"api","turns":turns,"scored_end_turn":2,
                                         "scored_generated":2,"generation":gen}}]}
        ht.validate_window_receipts(panel,pol,index,set(index))
        # Rewritten earlier history cannot claim an earlier generated token.
        p2=[1,2,9,4,5];index[k]=(p2,g,m,rec,raw,extent)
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
        self.assertIn("provider prompt, completion and visible reasoning",description)
        self.assertNotIn("closure controls are excluded",description)
        length_description=pack.qwen_hosted_text_note(ht.policy_identity({**policy(),"usage_matching":ht.LENGTH_USAGE}))
        self.assertIn("retained completion",length_description)
        self.assertIn("exact visible prefix",length_description)
        self.assertIn("closure controls are excluded",length_description)
        builder=module("hosted_set_test","scripts/bench/fidelity-set.py")
        args=["--family","qwen4_moe","--model",sources.CHECKPOINT,"--checkpoint",sources.CHECKPOINT,
              "--version","protocol-only","--tokenizer","missing","--arm-manifest","missing",
              "--snapshot","missing","--legacy-reference","missing","--recipe","v2","--backend","api"]
        # Refuse invalid routes before opening any checkpoint, credentials or API.
        for extra in ([],["--api-base","https://elsewhere.invalid"],["--qwen4-moe-hosted-live"]):
            with self.assertRaises(SystemExit) as error: builder.main(args+extra)
            self.assertEqual(error.exception.code,2)

    def test_length_prefix_protocol_stub_accept_and_refuse(self):
        """Always-run native API contract, not a reference/model fixture."""
        module_name="_hosted_structural_protocol_stub"
        native=ModuleType(module_name)
        native.THINK_C="</think>"
        native.IM_END="<|im_end|>"
        special={native.THINK_C:0x110001,native.IM_END:0x110002}

        class Tokenizer:
            _fidelity_identity={"tokenizer_files":{"encoding_qwen4.py":"protocol-only",
                                                   "tokenization_qwen4.py":"protocol-only"}}
            def tokenize_segment(self,text,*,allow_special=False):
                if not allow_special:
                    return [ord(c) for c in text]
                result=[]
                while text:
                    marker=next((m for m in special if text.startswith(m)),None)
                    if marker:
                        result.append(special[marker]);text=text[len(marker):]
                    else:
                        result.append(ord(text[0]));text=text[1:]
                return result
            def decode(self,ids,*,skip_special_tokens=False):
                return "".join(chr(i) for i in ids)

        class Qwen4ChatEncoder:
            def __init__(self,tokenizer):self.tokenizer=tokenizer
            def encode(self,*args,**kwargs):return copy.deepcopy(self.tokenizer.parts)

        Tokenizer.__module__=Qwen4ChatEncoder.__module__=module_name
        native.Qwen4ChatEncoder=Qwen4ChatEncoder
        pol={**policy(),"usage_matching":ht.LENGTH_USAGE}
        req=ht.resolved_request(body(),pol)

        def segment(text,tag,allow_special,trainable):
            return SimpleNamespace(text=text,tag=tag,allow_special=allow_special,trainable=trainable)

        def fixture(reason_len=1024,completion=1024):
            tok=Tokenizer()
            tok.parts=[segment("p","prompt",False,False),
                       segment("x"*reason_len,"asst/think",False,True),
                       segment(native.THINK_C,"asst/think",True,True),
                       segment(native.IM_END,"asst/role",True,True),
                       segment("\n","asst/role",True,False)]
            def full():
                return [i for s in tok.parts for i in tok.tokenize_segment(s.text,allow_special=s.allow_special)][1:]
            renderer=SimpleNamespace(tokenizer=tok,prompt=lambda _: [ord("p")],
                                     completion=lambda *_:full(),template_options=lambda _: {})
            raw=response()
            raw["choices"][0]["finish_reason"]="length"
            raw["choices"][0]["message"].update(reasoning="x"*reason_len,content="")
            raw["usage"].update(prompt_tokens=1,completion_tokens=completion,
                                completion_tokens_details={"reasoning_tokens":reason_len})
            return renderer,raw

        def reject(pattern,mutate=lambda *_:None,*,reason_len=1024,completion=1024,policy_arg=pol):
            renderer,raw=fixture(reason_len,completion)
            mutate(renderer,raw)
            with self.assertRaisesRegex(ValueError,"^"+pattern+"$"):
                ht.reconstruct(renderer,req,raw,policy_arg)

        with patch.dict(sys.modules,{module_name:native}):
            renderer,raw=fixture()
            prompt,generated,roles,message,finish,proof=ht.reconstruct(renderer,req,raw,pol)
            self.assertEqual((len(prompt),len(generated),finish),(1,1024,"length"))
            self.assertEqual(roles,["gen"]*1024)
            self.assertEqual(proof["mode"],"length-reasoning-prefix-local-closure")
            self.assertEqual(proof["synthesized_suffix_tokens"],3)
            self.assertTrue(all(s["ownership"]=="local-synthesized-context"
                                for s in proof["synthesized_suffix_segments"]))
            # Original strict policy and non-length responses never get the
            # structural exception. A length response with already exact full
            # count keeps its previous full-count path, explicitly not "complete".
            reject("hosted provider/local token usage differs",policy_arg=policy())
            reject("hosted provider/local token usage differs",
                   lambda _,r:r["choices"][0].update(finish_reason="stop"))
            for p in (policy(),pol):
                ren,res=fixture(1021,1024)
                *_,actual=ht.reconstruct(ren,req,res,p)
                self.assertEqual(actual["mode"],"length-full-native-render-count-match")
                self.assertEqual(actual["synthesized_suffix_tokens"],0)

            # Each counterexample reaches its named refusal, not an earlier
            # generic invalid response. In particular, do not infer an offset.
            reject("hosted length reasoning-prefix geometry differs",reason_len=1000,completion=1000)
            reject("hosted length reasoning-prefix geometry differs",reason_len=1000,completion=1024)
            reject("hosted length reasoning-prefix geometry differs",
                   lambda _,r:r["choices"][0]["message"].update(content="extra"))
            reject("hosted provider/local token usage differs",
                   lambda _,r:r["usage"].update(prompt_tokens=2))
            reject("hosted provider/local token usage differs",
                   lambda _,r:r["usage"]["completion_tokens_details"].update(reasoning_tokens=1023))
            reject("hosted visible text contains literal special markers",
                   lambda _,r:r["choices"][0]["message"].update(content=native.IM_END))
            for p in (policy(),pol):
                for finish in ("stop","length"):
                    for field in ("reasoning","content"):
                        def replacement(_,r):
                            r["choices"][0]["finish_reason"]=finish
                            r["choices"][0]["message"][field]="\ufffd"
                        with self.subTest(policy=p["usage_matching"],finish=finish,field=field):
                            reject("hosted visible text contains ambiguous replacement character",replacement,policy_arg=p)
                        def surrogate(ren,r):
                            r["choices"][0]["finish_reason"]=finish
                            r["choices"][0]["message"][field]="\ud83d"
                            # Even if the other field is valid, neither may be
                            # tokenized until both pass strict UTF-8 checks.
                            def unexpected(*_a,**_k):
                                raise AssertionError("invalid visible Unicode reached tokenizer")
                            ren.tokenizer.tokenize_segment=unexpected
                        with self.subTest(policy=p["usage_matching"],finish=finish,surrogate_field=field):
                            reject("hosted visible text is not strictly UTF-8 encodable",surrogate,policy_arg=p)

            # Realistic cap-truncated replacement: all 1024 visible IDs would
            # round-trip and all counts match if not for the ambiguity guard.
            def realistic_replacement(ren,r):
                text="x"*1023+"\ufffd"
                r["choices"][0]["message"]["reasoning"]=text
                ren.tokenizer.parts[1].text=text
            reject("hosted visible text contains ambiguous replacement character",realistic_replacement)

            # Segment zero must itself be exact visible ordinary data.
            for field,value in (("tag","asst/content"),("allow_special",True),
                                ("trainable",False),("text","y"*1024)):
                with self.subTest(data_field=field):
                    reject("hosted length visible reasoning is not an exact token prefix",
                           lambda ren,_:setattr(ren.tokenizer.parts[1],field,value))
            reject("hosted length visible reasoning is not an exact token prefix",
                   lambda ren,_:setattr(ren.tokenizer,"decode",lambda *_a,**_k:"replacement"))
            def cross(ren,_):
                ren.tokenizer.parts[1].text="p"+ren.tokenizer.parts[1].text
                ren.tokenizer.parts.pop(0)
            reject("hosted length prompt crosses native segment boundary",cross)
            reject("hosted native segment reconstruction differs",
                   lambda ren,_:setattr(ren,"completion",lambda *_:[1,2]))
            for field,value in (("tag","asst/content"),("allow_special",False),
                                ("trainable",False),("text","wrong closure")):
                with self.subTest(closure_field=field):
                    reject("hosted length closure controls differ from pinned native suffix",
                           lambda ren,_:setattr(ren.tokenizer.parts[2],field,value))
            reject("hosted length reasoning-prefix geometry differs",
                   lambda ren,_:ren.tokenizer.parts.append(segment("x","asst/content",False,True)))

            # Defensive role comparisons are provably satisfied by the helper's
            # exact structure. Fault-inject its return to exercise both guards.
            renderer,raw=fixture()
            full=renderer.completion(req,{})
            for invalid,why in ((full[:1025],"hosted length visible reasoning roles differ"),
                                (full[:1023],"hosted length synthesized closure is not context")):
                with patch.object(ht,"_length_reasoning_prefix",return_value=(invalid,proof)):
                    with self.assertRaisesRegex(ValueError,"^"+why+"$"):
                        ht.reconstruct(renderer,req,raw,pol)
            encoder=Qwen4ChatEncoder(renderer.tokenizer)
            _,message,_=ht.validate_response(raw,pol)
            spans=[(s,renderer.tokenizer.tokenize_segment(s.text,allow_special=s.allow_special))
                   for s in renderer.tokenizer.parts[1:]]
            with self.assertRaisesRegex(ValueError,"^hosted length closure is not an exact native suffix$"):
                ht._length_reasoning_prefix(renderer.tokenizer,encoder,message,raw["usage"],req,full+[0],spans)
            # Isolate the no-trim geometry invariant: a protocol stub whose
            # raw trailing whitespace round-trips with all counts intact would
            # otherwise satisfy every other structural helper check.
            ws="x"*1023+" "
            ws_message={**message,"reasoning_content":ws}
            ws_spans=copy.deepcopy(spans)
            ws_spans[0][0].text=ws
            ws_spans[0]=(ws_spans[0][0],renderer.tokenizer.tokenize_segment(ws,allow_special=False))
            ws_full=[token for _,tokens in ws_spans for token in tokens]
            with self.assertRaisesRegex(ValueError,"^hosted length reasoning-prefix geometry differs$"):
                ht._length_reasoning_prefix(renderer.tokenizer,encoder,ws_message,raw["usage"],req,
                                            ws_full,ws_spans)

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
        prompt,gen,roles,_,_,extent=ht.reconstruct(renderer,req,raw,pol)
        self.assertEqual(extent["mode"],"full-native-completion")
        self.assertEqual(extent["synthesized_suffix_tokens"],0)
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
            bad=copy.deepcopy(panel)
            bad["windows"][0]["provenance"]["turns"][0]["reconstruction_extent"]["synthesized_suffix_tokens"]=3
            with self.assertRaisesRegex(ValueError,"turn IDs/roles"):
                ht.validate_receipts(d/"evidence",bad,pol,evidence)

    @unittest.skipUnless(os.environ.get("QWEN4_MOE_TEST_SNAPSHOT") and os.environ.get("QWEN4_MOE_TEST_HOSTED_REJECTED_RECEIPT"),
                         "authentic private rejected receipt and pinned tokenizer optional")
    def test_actual_saved_length_prefix_replay(self):
        from checkpoint_tokenizer import load_tokenizer
        from fidelity_generation import normalized_messages
        snapshot=Path(os.environ["QWEN4_MOE_TEST_SNAPSHOT"])
        cache=Path(os.environ["QWEN4_MOE_TEST_HOSTED_REJECTED_RECEIPT"])
        sources.verify_metadata(snapshot)
        renderer=ChatRenderer(load_tokenizer(snapshot,chat=True))
        strict=ht.unique_json((cache/"policy.json").read_bytes())
        actual=ht.unique_json(next(cache.glob("*.response.json")).read_bytes())
        self.assertEqual(actual["response_sha256"],"49a8cf9256cacf0454853ad6d11ee73523e12528bc9444ca97885f747f05cc90")
        req,wire=ht.decode_record(actual,strict,require_usable=False)
        raw=ht.unique_json(wire)
        # Preserve immutable RED under its original strict policy, never
        # rebind the old paid record into a new cache/policy.
        with self.assertRaisesRegex(ValueError,"provider/local token usage"):
            ht.reconstruct(renderer,req,raw,strict)
        candidate={**strict,"usage_matching":ht.LENGTH_USAGE,
                   "approval":"CPU structural replay proposal only; no paid authority"}
        with self.assertRaisesRegex(ValueError,"record binding"):
            ht.decode_record(actual,candidate)
        p,g,roles,message,finish,extent=ht.reconstruct(renderer,req,raw,candidate)
        self.assertEqual(finish,"length")
        self.assertEqual((len(p),len(g)),(1352,1024))
        self.assertTrue(all(r=="gen" for r in roles))
        self.assertTrue(renderer.tokenizer.decode(g,skip_special_tokens=False)==message["reasoning_content"])
        self.assertEqual(extent["mode"],"length-reasoning-prefix-local-closure")
        self.assertEqual(extent["full_local_completion_tokens"],1027)
        self.assertEqual(extent["synthesized_suffix_tokens"],3)  # observed receipt, not rule
        self.assertEqual([x["tag"] for x in extent["synthesized_suffix_segments"]],
                         ["asst/think","asst/role","asst/role"])
        self.assertTrue(all(x["allow_special"] and x["ownership"]=="local-synthesized-context"
                            for x in extent["synthesized_suffix_segments"]))
        for mutate in (
            lambda x:x["choices"][0].update(finish_reason="stop"),
            lambda x:x["usage"].update(prompt_tokens=1353),
            lambda x:x["usage"].update(completion_tokens=1023),
            lambda x:x["usage"]["completion_tokens_details"].update(reasoning_tokens=1023),
            lambda x:x["choices"][0]["message"].update(reasoning="",reasoning_content=""),
            lambda x:x["choices"][0]["message"].update(content="protocol-only extra data"),
            lambda x:x["choices"][0]["message"].update(content="<|im_end|>"),
            lambda x:x["choices"][0]["message"].update(reasoning=message["reasoning_content"]+" ",
                                                       reasoning_content=message["reasoning_content"]+" "),
        ):
            bad=copy.deepcopy(raw); mutate(bad)
            with self.assertRaises(ValueError):
                ht.reconstruct(renderer,req,bad,candidate)
        # Test structural attribution itself: no generic +/-N offset.
        tok=renderer.tokenizer
        module=sys.modules[type(tok).__module__]
        encoder=module.Qwen4ChatEncoder(tok)
        parts=encoder.encode(normalized_messages(req["messages"]+[message]),tools=req.get("tools"),
                             add_generation_prompt=False,**renderer.template_options(req))
        cursor=0; spans=[]
        for seg in parts:
            tokens=list(tok.tokenize_segment(seg.text,allow_special=seg.allow_special))
            if cursor>=len(p) and tokens:spans.append((seg,tokens))
            cursor+=len(tokens)
        full=renderer.completion(req,message)
        self.assertEqual(len(spans),4)
        for mutate in (
            lambda x:setattr(x[1][0],"tag","asst/content"),
            lambda x:setattr(x[1][0],"allow_special",False),
            lambda x:setattr(x[2][0],"trainable",False),
            lambda x:setattr(x[3][0],"text"," "),
            lambda x:x[1][1].append(1),
            lambda x:x.append(x[-1]),
        ):
            bad=copy.deepcopy(spans); mutate(bad)
            with self.assertRaises(ValueError):
                ht._length_reasoning_prefix(tok,encoder,message,raw["usage"],req,full,bad)
        self.assertEqual(ht.sha(wire),actual["response_sha256"])




def tool_context_policy(pol=None):
    return {**(pol or policy()), "schema": ht.CONTEXT_POLICY_SCHEMA,
            "usage_matching": ht.CONTEXT_USAGE, "fixture": ht.fixture_identity(),
            "approval": "offline protocol/diagnostic only; no acquisition"}


def normalized_context_policy(pol=None):
    return {**tool_context_policy(pol), "schema":ht.NORMALIZED_POLICY_SCHEMA,
            "usage_matching":ht.NORMALIZED_USAGE, "normalization":ht.trim_policy_binding()}


class HostedContextProtocolTests(unittest.TestCase):
    normalized = False

    def context_policy(self, pol=None):
        return normalized_context_policy(pol) if self.normalized else tool_context_policy(pol)

    def test_context_schema_fixture_and_read_only_tool_contract(self):
        pol = self.context_policy()
        ht.validate_policy(pol)
        ident, files, _ = ht.fixture_inventory()
        self.assertEqual(pol["fixture"], ident)
        arm = {**q.IDENTITY, **ht.policy_identity(pol), "endpoint": ht.ENDPOINT,
               "model_id": pol["model_id"], "text_source": "api", "wire_order": "request",
               "template_kwargs": {"preserve_thinking": True}}
        self.assertTrue(ht.valid_arm(arm))
        self.assertFalse(gi.valid_arm(arm))
        self.assertEqual(q.stage2_schema({"generation_arm": arm}),
                         "cuteafd.qwen4_moe.stage2-hosted-evidence/3" if self.normalized else
                         "cuteafd.qwen4_moe.stage2-hosted-evidence/2")
        self.assertEqual(ht.evidence_schema(pol), ht.NORMALIZED_EVIDENCE_SCHEMA if self.normalized else ht.CONTEXT_EVIDENCE_SCHEMA)
        if self.normalized:
            self.assertEqual(arm["generation_identity_schema"],ht.NORMALIZED_SCHEMA)
            self.assertFalse(ht.valid_arm({**arm,"generation_identity_schema":ht.CONTEXT_SCHEMA}))
            self.assertEqual(arm["hosted_trim_whitelist_sha256"],ht.digest(list(ht.TRIM_WHITELIST)))
        else:
            self.assertFalse(ht.valid_arm({**arm,"generation_identity_schema":ht.NORMALIZED_SCHEMA}))
        self.assertFalse(ht.valid_arm({**arm, "generation_identity_schema": ht.SCHEMA}))
        self.assertFalse(ht.valid_arm({**arm, "hosted_context_turn_limit": True}))
        for key,value in (
            ("hosted_fixture_inventory_sha256","a"*64),
            ("hosted_fixture_adapter_sha256","b"*64),
            ("hosted_fixture_tool_policy","different"),
            ("hosted_context_turn_limit",2),
            ("hosted_context_turn_limit",1.0)):
            with self.subTest(arm_field=key,value=value):
                self.assertFalse(ht.valid_arm({**arm,key:value}))
        for bad in ({**pol, "usage_matching": ht.LENGTH_USAGE}, {**pol, "schema": ht.POLICY_SCHEMA},
                    {**pol, "fixture": {**ident, "inventory_sha256": "a"*64}},
                    {**pol, "fixture": {**ident, "max_context_turns": 2}},
                    {**pol, "fixture": {**ident, "max_context_turns": True}},
                    {**pol, "fixture": {**ident, "max_context_turns": 1.0}}):
            with self.assertRaisesRegex(ValueError,"^hosted (policy requires exact local usage counts|policy must disclose unknown provider revision/precision|context policy requires exact public fixture identity)$"):
                ht.validate_policy(bad)
        import importlib.util
        spec = importlib.util.spec_from_file_location("fixture_contract", ht.fixture_inventory()[2])
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
        req = ht.resolved_request({**body(), "tools": m.TOOLS, "tool_choice": "auto"}, pol)

        def msg(name, arguments):
            return {"role": "assistant", "content": "", "reasoning_content": "",
                    "tool_calls": [{"type": "function", "id": "contract-1", "index": 0,
                                    "function": {"name": name, "arguments": arguments}}]}
        file = next(path for path in sorted(files) if path.endswith(".py"))
        good = msg("read_file", json.dumps({"path": file, "start_line": 1, "end_line": 1}))
        with patch.object(m.Workspace, "execute", side_effect=AssertionError("never generic execute")), \
                patch.object(ht.importlib.util, "module_from_spec", return_value=m), \
                patch.object(spec.loader, "exec_module", return_value=None), \
                patch.object(ht.importlib.util, "spec_from_file_location", return_value=spec):
            assistant, result = ht.fixture_result(req, good, pol)
        self.assertNotIn("index", assistant["tool_calls"][0])
        self.assertEqual(result["content"], m.Workspace(files).read_file(file, 1, 1))
        self.assertEqual(ht.fixture_result(req, msg("list_dir", '{"path":"."}'), pol)[1]["content"],
                         m.Workspace(files).list_dir("."))
        seeded=copy.deepcopy(req)
        seeded["messages"] += [assistant,result]
        ht.validate_context_opening(seeded,pol)
        tampered=copy.deepcopy(seeded)
        tampered["messages"][-1]["content"] += "unverified"
        with self.assertRaisesRegex(ValueError,"seeded fixture result differs"):
            ht.validate_context_opening(tampered,pol)
        tampered=copy.deepcopy(seeded)
        tampered["messages"][-2]["content"]="unverified assistant text"
        with self.assertRaisesRegex(ValueError,"unreceipted assistant/tool"):
            ht.validate_context_opening(tampered,pol)
        for name, args in (("grep", '{"pattern":"x"}'), ("run_tests", '{}'), ("edit", '{}'),
                           ("write_file", '{}'), ("read_file", '{"path":"../README.md"}'),
                           ("read_file", '{"path":"/etc/passwd"}'), ("read_file", '{"path":"./README.md"}'),
                           ("read_file", '{"path":"README.md","path":"README.md"}'),
                           ("read_file", '{"path":"README.md","start_line":true}'),
                           ("read_file", '{"path":"README.md","end_line":999999}'),
                           ("read_file", '{"path":"README.md","other":1}'),
                           ("list_dir", '{"path":"no-such-directory"}')):
            with self.subTest(name=name, arguments=args), self.assertRaises(ValueError):
                ht.fixture_result(req, msg(name, args), pol)
        with self.assertRaisesRegex(ValueError,"^hosted context fixture path is not canonical and relative$"):
            ht.fixture_result(req,msg("read_file",'{"path":"../README.md"}'),pol)
        for invalid in ({**good, "tool_calls": good["tool_calls"]*2},
                        msg("read_file", {"path": file}), msg("read_file", "[]")):
            with self.assertRaises(ValueError): ht.fixture_result(req, invalid, pol)
        for invalid in ({**req, "tools": []}, {**req, "tools": req["tools"]*2},
                        {**req, "messages": req["messages"]+[{"role":"tool", "tool_call_id":"contract-1", "content":"x"}]}):
            with self.assertRaises(ValueError): ht.fixture_result(invalid, good, pol)

    def test_context_package_note_distinguishes_unattributed_provider_count(self):
        root=Path(__file__).resolve().parents[2]
        spec=ht.importlib.util.spec_from_file_location("context_package_note",root/"scripts/bench/package-reference-only-fidelity.py")
        pack=ht.importlib.util.module_from_spec(spec);spec.loader.exec_module(pack)
        text=pack.qwen_hosted_text_note(ht.policy_identity(self.context_policy()))
        self.assertIn("provider-reported completion count",text)
        self.assertIn("can differ from local envelope length",text)
        self.assertIn("no tool envelope contributes generated rows",text)
        self.assertIn("Reference arithmetic remains separate F32",text)
        self.assertNotIn("can differ from local envelope length",pack.qwen_hosted_text_note(ht.policy_identity(policy())))

    def test_real_context_reconstruct_and_anchored_refusals(self):
        """Exercise real application predicates with an abstract native API stub.

        Ord/marker IDs only model protocol geometry; no numerical/model
        reference or provider request is made. The fixture reader is real.
        """
        module_name="_hosted_context_protocol_stub"
        native=ModuleType(module_name)
        native.THINK_C="</think>"
        native.IM_END="<|im_end|>"
        special={native.THINK_C:0x110001,native.IM_END:0x110002,"<tool>":0x110003}

        class Tokenizer:
            _fidelity_identity={"tokenizer_files":{"encoding_qwen4.py":"protocol-only",
                                                   "tokenization_qwen4.py":"protocol-only"}}
            def tokenize_segment(self,text,*,allow_special=False):
                if not allow_special:
                    return [ord(c) for c in text]
                result=[]
                while text:
                    marker=next((m for m in special if text.startswith(m)),None)
                    if marker:
                        result.append(special[marker]);text=text[len(marker):]
                    else:
                        result.append(ord(text[0]));text=text[1:]
                return result
            def decode(self,ids,*,skip_special_tokens=False):
                return "".join(chr(i) for i in ids)

        class Qwen4ChatEncoder:
            def __init__(self,tokenizer):self.tokenizer=tokenizer
            def encode(self,*args,**kwargs):return copy.deepcopy(self.tokenizer.parts)
        Tokenizer.__module__=Qwen4ChatEncoder.__module__=module_name
        native.Qwen4ChatEncoder=Qwen4ChatEncoder
        pol=self.context_policy()
        spec=ht.importlib.util.spec_from_file_location("context_native_fixture",ht.fixture_inventory()[2])
        fixture_adapter=ht.importlib.util.module_from_spec(spec);spec.loader.exec_module(fixture_adapter)
        generic={**body(),"tools":[t for t in fixture_adapter.TOOLS if t["function"]["name"]=="list_dir"],
                 "tool_choice":"auto"}
        req=ht.resolved_request(generic,pol)
        def segment(text,tag,allow_special=False,trainable=False):
            return SimpleNamespace(text=text,tag=tag,allow_special=allow_special,trainable=trainable)

        def fixture(kind="tool_calls"):
            tok=Tokenizer()
            prompt=segment("p","prompt")
            raw=response()
            msg=raw["choices"][0]["message"]
            raw["choices"][0]["finish_reason"]=kind
            if kind=="tool_calls":
                msg.update(reasoning="think",content="visible",tool_calls=[
                    {"type":"function","id":"protocol-call","index":0,"function":{
                        "name":"list_dir","arguments":'{"path":"."}'}}])
                tok.parts=[prompt,segment("think","asst/think",trainable=True),
                           segment("visible","asst/content",trainable=True),
                           segment("<tool>","tool/open",True),segment('{"path":"."}',"tool/body"),
                           segment(native.IM_END,"asst/role",True)]
            elif kind=="length":
                msg.update(reasoning="x"*1024,content="",tool_calls=[])
                tok.parts=[prompt,segment("x"*1024,"asst/think",trainable=True),
                           segment(native.THINK_C,"asst/think",True,True),
                           segment(native.IM_END,"asst/role",True,True),
                           segment("\n","asst/role",True,False)]
            else:
                msg.update(reasoning="",content="visible",tool_calls=[])
                tok.parts=[prompt,segment("visible","asst/content",trainable=True),
                           segment(native.IM_END,"asst/role",True,True)]
            def flat():
                return [t for s in tok.parts for t in tok.tokenize_segment(s.text,allow_special=s.allow_special)]
            def render(request):
                return [ord("p")] if len(request["messages"])==len(req["messages"]) else flat()+[ord("n")]
            renderer=SimpleNamespace(tokenizer=tok,prompt=render,completion=lambda *_:flat()[1:],
                                     template_options=lambda _: {},identity={})
            raw["usage"].update(prompt_tokens=1,
                                completion_tokens=(1024 if kind=="length" else len(flat())-1-(kind=="tool_calls")),
                                completion_tokens_details={"reasoning_tokens":len(msg["reasoning"])})
            return renderer,raw

        def reject(why,mutate=lambda *_:None,*,kind="tool_calls",policy_arg=pol):
            ren,raw=fixture(kind)
            mutate(ren,raw)
            with self.assertRaisesRegex(ValueError,"^"+why+"$"):
                ht.reconstruct(ren,req,raw,policy_arg)

        with patch.dict(sys.modules,{module_name:native}):
            ren,raw=fixture()
            p,g,m,message,finish,extent=ht.reconstruct(ren,req,raw,pol)
            self.assertEqual(finish,"tool_calls")
            self.assertEqual(extent["mode"],"structured-tool-context-only")
            self.assertEqual(extent["provider_reported_completion_tokens"],len(g)-1)
            self.assertEqual(extent["local_context_tokens"],len(g))
            self.assertEqual(m,["ctx"]*len(g))
            self.assertTrue(set(map(ord,"thinkvisible")) <= set(g))
            # The same abstract visible segments stay gen in ordinary visible
            # stop; the context override, not the stub's encoder, relabels them.
            visible_ren,visible_raw=fixture("stop")
            self.assertIn("gen",ht.reconstruct(visible_ren,req,visible_raw,pol)[2])
            private_req={**req,"messages":[{"role":"user","content":"Protocol-only private-path sentinel /home/example"}]}
            with self.assertRaisesRegex(ValueError,"^hosted wire contains private-host path or hostname$"):
                ht.reconstruct(visible_ren,private_req,visible_raw,pol)
            reject("hosted provider/local token usage differs",
                   policy_arg={**policy(),"usage_matching":ht.LENGTH_USAGE})
            reject("hosted context finish/tool envelope differs",
                   lambda _,r:r["choices"][0].update(finish_reason="stop"))
            reject("hosted context finish/tool envelope differs",
                   lambda _,r:r["choices"][0]["message"].update(refusal="refused"))
            def hidden(ren,r):
                r["choices"][0]["message"].update(reasoning="",reasoning_details=[{"type":"reasoning.encrypted"}])
                r["usage"]["completion_tokens_details"]["reasoning_tokens"]=0
                ren.tokenizer.parts.pop(1)
            reject("hosted context finish/tool envelope differs",hidden)
            def crossed(ren,_):
                ren.tokenizer.parts[1].text="p"+ren.tokenizer.parts[1].text
                ren.tokenizer.parts.pop(0)
            reject("hosted context prompt crosses native segment boundary",crossed)
            reject("hosted provider/local token usage differs",
                   lambda _,r:r["usage"].update(prompt_tokens=2))
            def controls(ren,_):
                tokenize=ren.tokenizer.tokenize_segment
                def guarded(text,*,allow_special=False):
                    if allow_special and text=='{"path":"."}':
                        return [0x110004]
                    return tokenize(text,allow_special=allow_special)
                ren.tokenizer.tokenize_segment=guarded
            reject("hosted context fixture text contains ambiguous controls",controls)
            def rewrite(ren,_):
                previous=ren.prompt
                ren.prompt=lambda b: previous(b) if len(b["messages"])==len(req["messages"]) else [ord("n")]
            reject("hosted context continuation rewrites native history",rewrite)
            def bound(ren,_):
                previous=ren.prompt
                ren.prompt=lambda b: (previous(b) if len(b["messages"])==len(req["messages"])
                                     else previous(b)+[1]*ht.MAX_TOKENS)
            reject("hosted context continuation exceeds bound",bound)
            def no_gen(ren,_):
                ren.tokenizer.parts[1].trainable=False
            reject("hosted context policy requires actual visible generation on non-tool turns",no_gen,kind="stop")
            length_ren,length_raw=fixture("length")
            lp,lg,lm,_,_,le=ht.reconstruct(length_ren,req,length_raw,pol)
            self.assertEqual((len(lp),len(lg)),(1,1024))
            self.assertEqual(lm,["gen"]*1024)
            self.assertEqual(le["mode"],"length-reasoning-prefix-local-closure")
            self.assertEqual(le["synthesized_suffix_tokens"],3)
            # Real client path, replay-only; no old or new receipts and no key.
            with tempfile.TemporaryDirectory() as temp:
                client=ht.HostedClient(ren,Path(temp)/"cache",identity={},policy=pol)
                chat={"content":message["content"],"reasoning":message["reasoning_content"],
                      "tool_calls":message["tool_calls"],"generation_provenance":{
                          "receipt_status":"context-only","request_sha256":ht.sha(ht.ordered(req)),
                          "reconstruction_extent":extent}}
                following=client.fixture_continuation(generic,chat,p+g)
                self.assertEqual(ht.sha(ht.ordered(ht.resolved_request(following,pol))),
                                 extent["fixture_continuation"]["next_wire_sha256"])
                wrong_status=copy.deepcopy(chat);wrong_status["generation_provenance"]["receipt_status"]="usable"
                with self.assertRaisesRegex(ValueError,"^hosted continuation requires a context-only receipt$"):
                    client.fixture_continuation(generic,wrong_status,p+g)
                bad=copy.deepcopy(chat)
                bad["generation_provenance"]["reconstruction_extent"]["fixture_continuation"]["result_sha256"]="f"*64
                with self.assertRaisesRegex(ValueError,"^hosted context continuation proof differs$"):
                    client.fixture_continuation(generic,bad,p+g)
                with self.assertRaisesRegex(ValueError,"^hosted context continuation opening wire differs$"):
                    client.fixture_continuation({**generic,"messages":[{"role":"user","content":"Different opening."}]},
                                                chat,p+g)
                self.assertEqual(client.records(),[])

    def test_fidelity_set_context_branch_stays_bounded_and_never_executes_generic_tools(self):
        """Drive nested builder branch, stop before any synthetic reference set exists."""
        from families.qwen4_moe import legacy
        root=Path(__file__).resolve().parents[2]
        spec=ht.importlib.util.spec_from_file_location("context_builder_contract",root/"scripts/bench/fidelity-set.py")
        builder=ht.importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)
        adapter=builder.load_agentic()
        pol=self.context_policy()
        arm={**q.IDENTITY,**ht.policy_identity(pol),"text_source":"api","endpoint":ht.ENDPOINT,
             "model_id":pol["model_id"],"wire_order":"request","template_kwargs":{"preserve_thinking":True}}
        self.assertTrue(ht.valid_arm(arm))

        class EndContract(Exception):
            pass

        class CorpusTokenizer:
            def encode(self,text,add_special_tokens=False):
                return SimpleNamespace(ids=[ord(c) for c in text])

        class Probe:
            def __init__(self,mode):
                self.identity=arm
                self.mode=mode
                self.calls=[]
                self.continuations=[]
                self.opening=[11]*1024
                self.envelope=[22]*10
            def prompt(self,b):
                # Only protocol control-flow geometry, not real tokenizer IDs.
                if "Fidelity fixture a01" in b["messages"][0]["content"]:
                    if (len(self.calls)!=2 or [m["role"] for m in b["messages"]]!=["system","user"]
                            or b["messages"][-1]["content"]!=adapter.TASKS[1]["prompt"]
                            or b["messages"][-1]["content"]==self.calls[0]["messages"][-1]["content"]):
                        raise AssertionError("next A window must be a fresh independent task")
                    raise EndContract("stop after first window; never construct reference panel")
                following=any(m["role"]=="tool" for m in b["messages"])
                size={"stratum":1800,"post-call-bucket":1536}.get(self.mode,1044)
                ids=self.opening+self.envelope+[33]*(size-1034) if following else self.opening
                if following and self.mode=="prefix-only":
                    ids=[55]+ids[1:]
                if self.mode=="opening-cap":
                    ids=[11]*builder.MAX_TOKENS
                return {"probe":{"prompt_ids":ids}}
            def __call__(self,b):
                self.calls.append(b)
                following=any(m["role"]=="tool" for m in b["messages"])
                ids=self.prompt(b)["probe"]["prompt_ids"]
                call={"type":"function","id":"protocol-builder-call","function":{"name":"list_dir","arguments":'{"path":"."}'}}
                second_bad=following and self.mode=="second-status"
                if (not following and self.mode!="json-offset") or second_bad:
                    gen=self.envelope;roles=["ctx"]*len(gen);status="context-only"
                    calls=[] if second_bad else [call]
                else:
                    # Deliberately over-cap abstract geometry to exercise the
                    # builder's post-call failure backstop (upstream would refuse).
                    gen=[44]*(1025 if self.mode=="post-call-bucket" else 512)
                    roles=["ctx" if self.mode=="no-gen" else "gen"]*len(gen)
                    status="usable";calls=[call] if self.mode=="second-tool" else []
                if not following and self.mode=="post-call-cap":
                    gen=[44]*builder.MAX_TOKENS;roles=["ctx"]*len(gen)
                if following and self.mode=="sample-only":
                    ids=ids[:-1]+[55]
                return {"probe":{"prompt_ids":ids,"generated":gen,"generated_roles":roles,"engine":"api"},
                        "content":"","reasoning":"","tool_calls":calls,"server":{},
                        "generation_provenance":{"receipt_status":status,"request_sha256":ht.digest(b),
                            "usage":{"prompt_tokens":len(ids)+(self.mode=="json-offset")},
                            "raw_response_sha256":"a"*64,"prompt_ids_sha256":ht.digest(ids),
                            "generated_ids_sha256":ht.digest(gen),"generated_roles_sha256":ht.digest(roles),
                            "reconstruction_extent":{"mode":"structured-tool-context-only" if calls else "full-native-completion"}}}
            def fixture_continuation(self,b,chat,tokens):
                if tokens!=self.opening+self.envelope:
                    raise AssertionError("context envelope must be exact current prefix")
                self.continuations.append(b)
                req=ht.resolved_request(b,pol)
                message={"role":"assistant","content":chat["content"],"reasoning_content":chat["reasoning"],
                         "tool_calls":chat["tool_calls"]}
                assistant,result=ht.fixture_result(req,message,pol)
                return {**b,"messages":b["messages"]+[assistant,result]}

        def run(probe):
            # Only the nested control flow is relevant: no fabricated anchor,
            # scorer or panel validation. Stop before a second window.
            with patch.object(builder,"load_agentic",return_value=adapter), \
                    patch.object(adapter.Workspace,"execute",side_effect=AssertionError("generic tools forbidden")), \
                    patch.object(legacy,"validate_hosted_context",side_effect=lambda context, *_: context), \
                    patch.object(builder,"legacy_window",return_value={"id":"legacy","roles":[],"block":"E"}):
                return builder.build_set(family="qwen4_moe",model=sources.CHECKPOINT,checkpoint=sources.CHECKPOINT,
                    version="protocol-only",arm=arm,tokenizer=CorpusTokenizer(),probe=probe,root=root,
                    files=["scripts/bench/bench-agentic-session.py"],legacy_context={"protocol_only":True},
                    legacy_provenance={"sha256":"b"*64},recipe="v2")

        probe=Probe("success")
        with self.assertRaisesRegex(EndContract,"^stop after first window; never construct reference panel$"):
            run(probe)
        self.assertEqual((len(probe.calls),len(probe.continuations)),(2,1))
        for mode,why,expected_calls in (
            ("stratum","^a00: hosted context continuation outside scheduled stratum$",1),
            ("sample-only","^a00: hosted context continuation not a visible exact successor$",2),
            ("prefix-only","^a00: hosted context continuation not a visible exact successor$",2),
            ("second-status","^a00: hosted context continuation not a visible exact successor$",2),
            ("second-tool","^a00: hosted context continuation not a visible exact successor$",2),
            ("no-gen","^a00: hosted context policy has no visible generation$",2)):
            probe=Probe(mode)
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError,why):
                run(probe)
            self.assertEqual((len(probe.calls),len(probe.continuations)),(expected_calls,1))
        probe=Probe("opening-cap")
        with self.assertRaisesRegex(builder.ContextCap,"^a00: original history exceeds 16K cap$"):
            run(probe)
        self.assertEqual((len(probe.calls),len(probe.continuations)),(0,0))
        for mode,why,counts in (
            ("post-call-cap","^a00: reconstructed assistant span exceeds 16K cap$",(1,0)),
            ("post-call-bucket","^a00: history lands in 2-8K, expected 0-2K; supply a shorter recording/history$",(2,1))):
            probe=Probe(mode)
            with self.subTest(mode=mode),self.assertRaisesRegex(ValueError,why):
                run(probe)
            self.assertEqual((len(probe.calls),len(probe.continuations)),counts)
        # Isolate the D0 JSON-mode control flow without constructing any of
        # the preceding synthetic windows, or a panel. A counterfactual
        # provider offset from the protocol stub must never cause an API re-ask.
        def d_only_range(*args):
            return range(0) if args in ((26,),(12,),(10,)) else range(*args)
        probe=Probe("json-offset")
        with patch.object(builder,"range",side_effect=d_only_range,create=True):
            with self.assertRaisesRegex(ValueError,"^hosted context policy disallows replacement requests$"):
                run(probe)
        self.assertEqual((len(probe.calls),len(probe.continuations)),(1,0))

    def test_context_ledger_binds_successor_and_stops(self):
        pol = {**self.context_policy(), "max_requests": 4, "max_total_completion_tokens": 4096,
               "max_total_prompt_tokens": 80000, "max_total_microusd": 40}
        req = ht.resolved_request(body(), pol)
        following = ht.resolved_request({**body(), "messages": [{"role":"user", "content":"second"}]}, pol)
        unrelated = ht.resolved_request({**body(), "messages": [{"role":"user", "content":"third"}]}, pol)
        k2 = ht.sha(ht.ordered(following))
        context = ([1], [2], ["ctx"], {}, "tool_calls",
                   {"mode":"structured-tool-context-only", "fixture_continuation":{"next_wire_sha256":k2}})
        visible = ([1,2,3], [4], ["gen"], {}, "stop", {"mode":"full-native-completion"})

        def row(request, i, status):
            a = ht.attempt_record(ht.ordered(request), pol, i)
            raw = response(); raw["id"] = str(i)
            r = ht.response_record(a, ht.ordered(raw))
            return {"attempt":a,"response":r,"resolution":None,"status":status,"accounted":[20,12,1]}
        first, second = row(req,0,"context-only"), row(following,1,"usable")
        with patch.object(ht,"reconstruct",side_effect=lambda renderer, req, *unused: context if req==ht.resolved_request(body(), pol) else visible):
            index,_ = ht.validate_ledger([first], pol, None, requested=True, next_request=following)
            self.assertEqual(len(index),1)
            with self.assertRaisesRegex(ValueError,"continuation wire"):
                ht.validate_ledger([first],pol,None,requested=True,next_request=unrelated)
            with self.assertRaisesRegex(ValueError,"continuation wire"):
                ht.validate_ledger([first,row(unrelated,1,"usable")],pol,None)
            self.assertEqual(len(ht.validate_ledger([first,second],pol,None)[0]),2)
            bad = copy.deepcopy(first); bad["status"] = "usable"
            with self.assertRaisesRegex(ValueError,"classification differs"): ht.validate_ledger([bad],pol,None)
        with patch.object(ht,"reconstruct",return_value=context):
            with self.assertRaisesRegex(ValueError,"turn limit"):
                ht.validate_ledger([first,row(following,1,"context-only")],pol,None)
        with patch.object(ht,"reconstruct",side_effect=ValueError("rejection")):
            rejected = row(req,0,"rejected")
            with self.assertRaisesRegex(ValueError,"stopped"):
                ht.validate_ledger([rejected],pol,None,requested=True,next_request=following)

    def test_cost_and_ledger_replay_refusals(self):
        pol={**self.context_policy(),"max_total_microusd":10}
        raw=response()
        missing=copy.deepcopy(raw);missing["usage"].pop("cost")
        with self.assertRaisesRegex(ValueError,"^hosted response lacks accounted cost$"):
            ht.validate_response(missing,pol)
        req=ht.resolved_request(body(),pol)
        second=ht.resolved_request({**body(),"messages":[{"role":"user","content":"Second protocol case."}]},pol)
        visible=([1],[2],["gen"],{},"stop",{"mode":"full-native-completion"})
        def row(r,i,amount,status="usable"):
            a=ht.attempt_record(ht.ordered(r),pol,i)
            raw=response();raw["id"]=str(i);raw["usage"]["cost"]=amount/1_000_000
            return {"attempt":a,"response":ht.response_record(a,ht.ordered(raw)),"resolution":None,
                    "status":status,"accounted":[20,12,amount]}
        with patch.object(ht,"reconstruct",side_effect=ValueError("rejected receipt")):
            with self.assertRaisesRegex(ValueError,"^hosted actual per-call usage exceeded the reviewed ceiling$"):
                ht.validate_ledger([row(req,0,11,"rejected")],pol,None)
        with patch.object(ht,"reconstruct",return_value=visible):
            self.assertEqual(ht.validate_ledger([row(req,0,6)],pol,None)[1],[20,12,6])
            with self.assertRaisesRegex(ValueError,"^hosted policy budget exhausted$"):
                ht.validate_ledger([row(req,0,6),row(second,1,6)],pol,None)
            with self.assertRaisesRegex(ValueError,"^hosted policy budget exhausted$"):
                ht.validate_ledger([row(req,0,6)],pol,None,requested=True,next_request=second)
            # Unbound but structurally valid seeded pair with altered tool result.
            spec=ht.importlib.util.spec_from_file_location("context_ledger_fixture",ht.fixture_inventory()[2])
            adapter=ht.importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
            forged=ht.resolved_request({**body(),"tools":adapter.TOOLS,"tool_choice":"auto"},pol)
            msg={"role":"assistant","content":"","reasoning_content":"","tool_calls":[
                {"type":"function","id":"protocol-forged","function":{"name":"list_dir","arguments":'{"path":"."}'}}]}
            assistant,result=ht.fixture_result(forged,msg,pol)
            forged["messages"] += [assistant,{**result,"content":result["content"]+"unbound"}]
            with self.assertRaisesRegex(ValueError,"^hosted context seeded fixture result differs$"):
                ht.validate_ledger([row(forged,0,1)],pol,None)

    def test_context_opening_and_transport_cannot_bypass_receipt_sequence(self):
        pol=self.context_policy()
        ren=type("Renderer",(),{"identity":{},"prompt":lambda self,b:[1]*20})()
        req=ht.resolved_request(body(),pol)
        forged={**body(),"messages":body()["messages"]+[{"role":"assistant","content":"unbound"},
                         {"role":"tool","tool_call_id":"unbound","content":"unbound"}]}
        forbidden=ht.resolved_request(forged,pol)
        with self.assertRaisesRegex(ValueError,"unreceipted assistant/tool"):
            ht.validate_ledger([],pol,ren,requested=True,next_request=forbidden)
        fixture=([1]*20,[2]*12,["gen"]*12,response()["choices"][0]["message"],"stop",
                 ht._completion_extent([2]*12,[2]*12,[],mode="full-native-completion"))
        with tempfile.TemporaryDirectory() as d, patch.object(ht,"reconstruct",return_value=fixture):
            root=Path(d); key=root/"mock-key"
            key.write_text("ProtocolOnlyFakeKeyNotARealSecret");key.chmod(0o600)
            client=ht.HostedClient(ren,root/"cache",identity={},policy=pol,key_file=key,live=True)
            with patch.object(client,"transport",return_value=io.BytesIO(ht.ordered(response()))) as transport:
                with self.assertRaisesRegex(ValueError,"once-only durable attempt"):
                    client.request(req)
                with self.assertRaisesRegex(ValueError,"unreceipted assistant/tool"):
                    client(forged)
                self.assertEqual(transport.call_count,0)
                self.assertEqual(client.records(),[])
                self.assertEqual(client(body())["probe"]["generated"],[2]*12)
                self.assertEqual(client(body())["probe"]["generated"],[2]*12)
                with self.assertRaisesRegex(ValueError,"once-only durable attempt"):
                    client.request(req)
                self.assertEqual(transport.call_count,1)

    def test_context_seal_requires_all_successful_receipts_and_exact_used_index(self):
        """Real receipt/ledger/window seal checks, with only tokenizer/render IO stubbed."""
        import checkpoint_tokenizer
        pol={**self.context_policy(),"max_requests":4,"max_total_completion_tokens":4096,
             "max_total_prompt_tokens":80000,"max_total_microusd":40}
        arm={**q.IDENTITY,**ht.policy_identity(pol),"text_source":"api","endpoint":ht.ENDPOINT,
             "model_id":pol["model_id"],"wire_order":"request","template_kwargs":{"preserve_thinking":True}}
        # Protocol-only ID extents, not model outputs or a reference dataset.
        p0,g0,m0=[1,2],[3,4],["ctx","ctx"]
        p1,g1,m1=[1,2,3,4,5],[6,7],["ctx","gen"]
        spec=ht.importlib.util.spec_from_file_location("seal_fixture_adapter",ht.fixture_inventory()[2])
        adapter=ht.importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
        r0=ht.resolved_request({**body(),"tools":adapter.TOOLS,"tool_choice":"auto"},pol)
        msg={"role":"assistant","content":"","reasoning_content":"","tool_calls":[
            {"type":"function","id":"protocol-seal-call","function":{"name":"list_dir","arguments":'{"path":"."}'}}]}
        assistant,tool_result=ht.fixture_result(r0,msg,pol)
        r1={**r0,"messages":r0["messages"]+[assistant,tool_result]}
        r2=ht.resolved_request({**body(),"messages":[{"role":"user","content":"Independent protocol case."}]},pol)
        r3=ht.resolved_request({**body(),"messages":[{"role":"user","content":"Rejected protocol case."}]},pol)
        extent0={"mode":"structured-tool-context-only","provider_reported_completion_tokens":1,
                 "local_context_tokens":2,"fixture_continuation":{
                     "next_wire_sha256":ht.sha(ht.ordered(r1)),"next_prompt_ids_sha256":ht.digest(p1)}}
        extent1=ht._completion_extent(g1,g1,[],mode="full-native-completion")
        rows=[];turns=[];reconstructed={}
        def row(req,n,p,g,mask,extent,status,message,finish,completion=None):
            raw=response();raw["id"]=str(n);raw["choices"]=[{"finish_reason":finish,"message":message}]
            raw["usage"].update(prompt_tokens=len(p),completion_tokens=completion or len(g),
                                completion_tokens_details={"reasoning_tokens":0})
            a=ht.attempt_record(ht.ordered(req),pol,n)
            rec=ht.response_record(a,ht.ordered(raw))
            key=a["request_sha256"]
            reconstructed[key]=(p,g,mask,message,finish,extent)
            t={"request_sha256":key,"raw_response_sha256":rec["response_sha256"],
               "prompt_ids_sha256":ht.digest(p),"generated_ids_sha256":ht.digest(g),
               "generated_roles_sha256":ht.digest(mask),"prompt_tokens":len(p),
               "generated_tokens":len(g),"reconstruction_extent":extent,"receipt_status":status}
            return {"attempt":a,"response":rec,"resolution":None,"status":status,
                    "accounted":[len(p),completion or len(g),1]},t,raw
        visible={"role":"assistant","content":"Protocol-only text.","reasoning_content":"","tool_calls":[]}
        for args in ((r0,0,p0,g0,m0,extent0,"context-only",msg,"tool_calls",1),
                     (r1,1,p1,g1,m1,extent1,"usable",visible,"stop")):
            record_row,turn,last_raw=row(*args);rows.append(record_row);turns.append(turn)
        extra,t_extra,_=row(r2,2,[8],[9],["gen"],ht._completion_extent([9],[9],[],mode="full-native-completion"),
                            "usable",visible,"stop")
        rejected,_,_=row(r3,2,[10],[11],["gen"],ht._completion_extent([11],[11],[],mode="full-native-completion"),
                         "rejected",visible,"stop")
        reject_key=rejected["attempt"]["request_sha256"]
        gen={**ht.policy_identity(pol),**turns[-1],"provider":last_raw["provider"],
             "response_id":last_raw["id"],"response_model":last_raw["model"],"usage":last_raw["usage"],
             "local_prompt_tokens":len(p1),"local_completion_tokens":len(g1),
             "finish_reason":"stop","date":rows[1]["response"]["utc"]}
        panel={"set_sha256":"protocol-only","generation_arm":arm,"windows":[{
            "id":"abstract","block":"A","tokens":p1+g1,"roles":["ctx"]*6+["gen"],"score_from":2,
            "provenance":{"engine":"api","turns":turns,"scored_end_turn":2,"scored_generated":1,"generation":gen}}]}
        evidence={"schema":ht.evidence_schema(pol),"policy_sha256":ht.digest(pol),
                  "set_sha256":panel["set_sha256"],"records":rows,
                  "used":sorted(t["request_sha256"] for t in turns)}
        def reconstruct_stub(renderer,request,raw,policy):
            key=ht.sha(ht.ordered(request))
            if key==reject_key:
                raise ValueError("protocol-only terminal rejected response")
            return reconstructed[key]

        with tempfile.TemporaryDirectory() as temp:
            tok=Path(temp)/"hosted-tokenizer";tok.mkdir()
            pins={**q.IDENTITY["tokenizer_files"],"config.json":q.IDENTITY["config_sha256"]}
            for name in pins:
                (tok/name).touch() # IO boundary placeholder, never loaded as tokenizer data.
            original_sha=sources.sha256
            def artifact_sha(path):
                path=Path(path)
                return pins[path.name] if path.parent==tok else original_sha(path)
            with patch.object(sources,"sha256",side_effect=artifact_sha), \
                    patch.object(checkpoint_tokenizer,"tokenizer_identity",return_value={"tokenizer_sha256":q.IDENTITY["tokenizer_sha256"]}), \
                    patch.object(checkpoint_tokenizer,"load_tokenizer",return_value=object()), \
                    patch.object(ht,"ChatRenderer",return_value=object()), \
                    patch.object(ht,"reconstruct",side_effect=reconstruct_stub):
                geometry=ht.validate_receipts(temp,panel,pol,evidence)
                self.assertEqual((geometry["hosted_receipt_count"],geometry["hosted_used_count"],
                                  geometry["hosted_context_used_count"],geometry["hosted_visible_used_count"]),(2,2,1,1))
                if self.normalized:
                    self.assertEqual(geometry["hosted_trimmed_length_used_count"],0)
                else:
                    self.assertNotIn("hosted_trimmed_length_used_count",geometry)
                # Extra usable index is deliberately not claimed by the window; removing
                # the completeness guard alone would accept both this and a terminal reject.
                for why,invalid in (
                    ("discarded usable",{**evidence,"records":rows+[extra]}),
                    ("terminal rejected",{**evidence,"records":rows+[rejected]}),
                    ("orphan used",{**evidence,"used":sorted(evidence["used"]+["f"*64])})):
                    with self.subTest(why=why),self.assertRaisesRegex(ValueError,
                            "^hosted context panel requires all successful receipts, no discarded attempts$"):
                        ht.validate_receipts(temp,panel,pol,invalid)
                for key,value in (("schema",ht.EVIDENCE_SCHEMA),("policy_sha256","f"*64),
                                  ("set_sha256","different"),("records",{}),
                                  ("used",evidence["used"]*2),("used",list(reversed(evidence["used"])))):
                    with self.subTest(field=key),self.assertRaisesRegex(ValueError,"^hosted evidence identity differs$"):
                        ht.validate_receipts(temp,panel,pol,{**evidence,key:value})

    def test_context_window_cannot_create_generated_rows_or_reuse_receipts(self):
        # Abstract protocol extents; not a fidelity panel/reference.
        pol = self.context_policy()
        p0,g0,m0 = [1,2],[3,4],["ctx","ctx"]
        p1,g1,m1 = [1,2,3,4,5],[6,7],["ctx","gen"]
        r0,r1 = ht.resolved_request(body(),pol), ht.resolved_request(
            {**body(),"messages":[{"role":"user","content":"second"}]},pol)
        recs=[]; raws=[]; turns=[]; idx={}
        next_key=ht.sha(ht.ordered(r1))
        extent0={"mode":"structured-tool-context-only","provider_reported_completion_tokens":1,
                 "local_context_tokens":2,"fixture_continuation":{
                   "next_wire_sha256":next_key,"next_prompt_ids_sha256":ht.digest(p1)}}
        extent1=ht._completion_extent(g1,g1,[],mode="full-native-completion")
        for n,(p,g,m,r,extent,status) in enumerate(((p0,g0,m0,r0,extent0,"context-only"),
                                                    (p1,g1,m1,r1,extent1,"usable"))):
            raw=response(); raw["id"]=str(n)
            raw["usage"].update(prompt_tokens=len(p),completion_tokens=(1 if n==0 else len(g)))
            rec=record(r,raw,pol); key=rec["request_sha256"]
            t={"request_sha256":key,"raw_response_sha256":rec["response_sha256"],"prompt_ids_sha256":ht.digest(p),
               "generated_ids_sha256":ht.digest(g),"generated_roles_sha256":ht.digest(m),
               "prompt_tokens":len(p),"generated_tokens":len(g),"reconstruction_extent":extent,
               "receipt_status":status}
            turns.append(t); idx[key]=(p,g,m,rec,raw,extent); recs.append(rec); raws.append(raw)
        gen={**ht.policy_identity(pol),**turns[-1],"provider":raws[1]["provider"],"response_id":raws[1]["id"],
             "response_model":raws[1]["model"],"usage":raws[1]["usage"],
             "local_prompt_tokens":len(p1),"local_completion_tokens":len(g1),"finish_reason":"stop","date":recs[1]["utc"]}
        window={"id":"abstract","block":"A","tokens":p1+g1,"roles":["ctx"]*6+["gen"],"score_from":2,
                "provenance":{"engine":"api","turns":turns,"scored_end_turn":2,"scored_generated":1,"generation":gen}}
        used=sorted(idx)
        panel={"windows":[window]}
        ht.validate_window_receipts(panel,pol,idx,used)
        for mutation in (
            lambda p:p["windows"][0]["roles"].__setitem__(2,"gen"),
            lambda p:p["windows"][0]["provenance"]["turns"][0].update(receipt_status="usable"),
            lambda p:p["windows"][0]["provenance"]["turns"][1].update(prompt_ids_sha256="f"*64),
            lambda p:p["windows"][0]["provenance"].update(turns=[turns[0]],scored_end_turn=1),
            lambda p:p["windows"].append(copy.deepcopy(window))):
            bad=copy.deepcopy(panel); mutation(bad)
            with self.assertRaises(ValueError): ht.validate_window_receipts(bad,pol,idx,used)

        # Keep the corrupt role claim and its digest internally consistent.
        # Only the context-mask backstop should refuse, not a mismatched hash.
        bad_idx=copy.deepcopy(idx)
        k0=turns[0]["request_sha256"]
        p0,g0,_,r0,raw0,ex0=bad_idx[k0]
        bad_mask=["gen","ctx"]
        bad_idx[k0]=(p0,g0,bad_mask,r0,raw0,ex0)
        bad=copy.deepcopy(panel)
        bad["windows"][0]["roles"][len(p0)]="gen"
        prov=bad["windows"][0]["provenance"]
        prov["scored_generated"]=2
        prov["turns"][0]["generated_roles_sha256"]=ht.digest(bad_mask)
        with self.assertRaisesRegex(ValueError,"^hosted context receipt must be exact conditioned prefix before visible turn$"):
            ht.validate_window_receipts(bad,pol,bad_idx,used)
        bad=copy.deepcopy(panel)
        bad["windows"][0]["provenance"]["generation"]["local_completion_tokens"]=len(g1)-1
        with self.assertRaisesRegex(ValueError,"^hosted final turn provenance differs$"):
            ht.validate_window_receipts(bad,pol,idx,used)
        bad=copy.deepcopy(panel)
        bad["windows"][0]["provenance"]["generation"]["receipt_status"]="context-only"
        with self.assertRaisesRegex(ValueError,"^hosted final turn provenance differs$"):
            ht.validate_window_receipts(bad,pol,idx,used)
        lone=copy.deepcopy(window)
        lone.update(tokens=p0+g0,roles=["ctx"]*4)
        lone["provenance"].update(turns=[turns[0]],scored_end_turn=1,scored_generated=0)
        with self.assertRaisesRegex(ValueError,"^hosted context receipt must be exact conditioned prefix before visible turn$"):
            ht.validate_window_receipts({"windows":[lone]},pol,idx,used)
        for field in ("next_wire_sha256","next_prompt_ids_sha256"):
            bad=copy.deepcopy(panel);bad_idx=copy.deepcopy(idx)
            ex=bad_idx[k0][5]
            ex["fixture_continuation"][field]="f"*64
            bad["windows"][0]["provenance"]["turns"][0]["reconstruction_extent"]=ex
            with self.assertRaisesRegex(ValueError,"^hosted context receipt must be exact conditioned prefix before visible turn$"):
                ht.validate_window_receipts(bad,pol,bad_idx,used)
        k1=turns[1]["request_sha256"]
        visible=copy.deepcopy(window)
        visible["provenance"].update(turns=[turns[1]],scored_end_turn=1)
        ht.validate_window_receipts({"windows":[visible]},pol,{k1:idx[k1]},[k1])
        duplicate=copy.deepcopy(visible);duplicate["id"]="duplicate-visible"
        with self.assertRaisesRegex(ValueError,"^hosted context window cannot reuse a receipt$"):
            ht.validate_window_receipts({"windows":[visible,duplicate]},pol,{k1:idx[k1]},[k1])
        with self.assertRaisesRegex(ValueError,"^hosted context receipt missing conditioned window$"):
            ht.validate_window_receipts({"windows":[visible]},pol,idx,used)
        extra_key="f"*64
        with self.assertRaisesRegex(ValueError,"^hosted context receipt missing conditioned window$"):
            ht.validate_window_receipts(panel,pol,{**idx,extra_key:idx[k1]},used+[extra_key])
        # Coherent earlier visible receipt whose gen marks were dropped by a
        # hypothetical history rewrite. The two-turn context route specifically
        # forbids this shape, even though masks/digests and final turn still fit.
        bad_idx=copy.deepcopy(idx)
        prior_extent=ht._completion_extent(g0,g0,[],mode="full-native-completion")
        prior_mask=["gen","ctx"]
        pp,pg,_,pr,pr_raw,_=bad_idx[k0]
        bad_idx[k0]=(pp,pg,prior_mask,pr,pr_raw,prior_extent)
        bad=copy.deepcopy(panel)
        bad["windows"][0]["provenance"]["turns"][0].update(
            receipt_status="usable",generated_roles_sha256=ht.digest(prior_mask),reconstruction_extent=prior_extent)
        with self.assertRaisesRegex(ValueError,"^hosted context receipt status differs$"):
            ht.validate_window_receipts(bad,pol,bad_idx,used)
        # Three distinct usable receipts: without the one-continuation shape
        # guard the earlier two nonretained/ctx-only histories could pass.
        req_extra=ht.resolved_request({**body(),"messages":[{"role":"user","content":"Third protocol case."}]},pol)
        raw_extra=response();raw_extra["id"]="third"
        rec_extra=record(req_extra,raw_extra,pol)
        k_extra=rec_extra["request_sha256"]
        p_extra,g_extra,m_extra=[8],[9],["gen"]
        ex_extra=ht._completion_extent(g_extra,g_extra,[],mode="full-native-completion")
        bad_idx[k_extra]=(p_extra,g_extra,m_extra,rec_extra,raw_extra,ex_extra)
        t_extra={"request_sha256":k_extra,"raw_response_sha256":rec_extra["response_sha256"],
                 "prompt_ids_sha256":ht.digest(p_extra),"generated_ids_sha256":ht.digest(g_extra),
                 "generated_roles_sha256":ht.digest(m_extra),"prompt_tokens":1,"generated_tokens":1,
                 "reconstruction_extent":ex_extra,"receipt_status":"usable"}
        bad["windows"][0]["provenance"]["turns"].insert(1,t_extra)
        bad["windows"][0]["provenance"]["scored_end_turn"]=3
        with self.assertRaisesRegex(ValueError,"^hosted context window may contain at most one continuation$"):
            ht.validate_window_receipts(bad,pol,bad_idx,used+[k_extra])

    @unittest.skipUnless(os.getenv("QWEN4_MOE_TEST_HOSTED_TOOL_REJECTED_RECEIPT") and os.getenv("QWEN4_MOE_TEST_SNAPSHOT"),
                         "actual private A01 diagnostic optional")
    def test_actual_saved_tool_context_diagnostic(self):
        from checkpoint_tokenizer import load_tokenizer
        snapshot = Path(os.environ["QWEN4_MOE_TEST_SNAPSHOT"])
        sources.verify_metadata(snapshot)
        renderer = ChatRenderer(load_tokenizer(snapshot, chat=True))
        cache = Path(os.environ["QWEN4_MOE_TEST_HOSTED_TOOL_REJECTED_RECEIPT"])
        old = ht.read_json(cache/"policy.json")
        receipt = ht.read_json(cache/"796be75c60febc577331312d3bc9dea56dc617786f4bc4cd304bbcf1a376cb1e.response.json")
        self.assertEqual(receipt["response_sha256"],"5326f05a5a2db53f695614bed4f98f8936ed4d3d770990db9e51efee75407ac5")
        req, raw = ht.decode_record(receipt, old)
        with self.assertRaisesRegex(ValueError,"provider/local token usage differs"):
            ht.reconstruct(renderer,req,raw,old)
        pol = self.context_policy(old)
        ht.validate_context_opening(req,pol)
        # Never rebind the paid receipt: direct isolated reconstruction
        # diagnostic only, with no ledger record/seal/new receipt.
        with self.assertRaisesRegex(ValueError,"record binding differs"):
            ht.decode_record(receipt,pol)
        p, ids, roles, msg, finish, proof = ht.reconstruct(renderer,req,raw,pol)
        self.assertEqual((len(p),len(ids),finish),(2047,29,"tool_calls"))
        self.assertEqual(roles,["ctx"]*29)
        self.assertEqual(proof["provider_reported_completion_tokens"],28)
        self.assertEqual(proof["local_context_tokens"],29)
        following, expected = ht.context_continuation(renderer,req,msg,pol,p+ids)
        self.assertEqual(proof["fixture_continuation"],expected)
        self.assertEqual(renderer.prompt(following)[:len(p)+len(ids)],p+ids)
        self.assertEqual(expected["next_wire_sha256"],ht.sha(ht.ordered(following)))
        generic={k:copy.deepcopy(v) for k,v in req.items() if k not in ("provider","reasoning")}
        generic["reasoning_effort"]="high"
        self.assertEqual(ht.resolved_request(generic,pol),req)
        # Diagnostic object only; no old attempt/response is copied into the
        # candidate cache; no new receipt, acquisition or live authorization.
        with tempfile.TemporaryDirectory() as temp:
            client=ht.HostedClient(renderer,Path(temp)/"diagnostic",identity=sources.verify_metadata(snapshot),
                                   policy=pol)
            chat={"generation_provenance":{"receipt_status":"context-only","request_sha256":ht.sha(ht.ordered(req)),
                                          "reconstruction_extent":proof},
                  "content":msg["content"],"reasoning":msg["reasoning_content"],"tool_calls":msg["tool_calls"]}
            built=client.fixture_continuation(generic,chat,p+ids)
            self.assertEqual(ht.ordered(ht.resolved_request(built,pol)),ht.ordered(following))
            self.assertEqual(client.records(),[])
        for mutate, why in (
            (lambda r:r["choices"][0].update(finish_reason="stop"),"finish/tool envelope"),
            (lambda r:r["choices"][0]["message"].update(reasoning_details=[{"type":"reasoning.encrypted"}]),"finish/tool envelope"),
            (lambda r:r["usage"].update(prompt_tokens=2048),"provider/local token usage"),
            (lambda r:r["choices"][0]["message"]["tool_calls"][0]["function"].update(arguments='{"path":"../README.md"}'),"canonical and relative"),
            (lambda r:r["choices"][0]["message"]["tool_calls"][0]["function"].update(arguments='{"path":"README.md","path":"README.md"}'),"ambiguous hosted JSON key"),
            (lambda r:r["choices"][0]["message"]["tool_calls"][0]["function"].update(name="run_tests",arguments="{}"),"supported structured read-only")):
            bad=copy.deepcopy(raw); mutate(bad)
            with self.subTest(reason=why), self.assertRaisesRegex(ValueError,why):
                ht.reconstruct(renderer,req,bad,pol)


class HostedNormalizedContextProtocolTests(HostedContextProtocolTests):
    """Every /3 shared context test also runs against exact /4 policy."""
    normalized = True


class HostedNormalizedTrimTests(unittest.TestCase):
    """Always-run protocol geometry tests, never model/reference data."""

    def test_normalized_schema_binding_and_cross_policy_records(self):
        old=tool_context_policy()
        pol=normalized_context_policy()
        ht.validate_policy(pol)
        self.assertEqual(ht.digest(list(ht.TRIM_WHITELIST)),ht.TRIM_WHITELIST_SHA256)
        self.assertNotEqual(ht.digest(old),ht.digest(pol))
        for norm in ({**ht.trim_policy_binding(),"allowed_trailing_bytes":[9.0,10,13,32]},
                     {**ht.trim_policy_binding(),"allowed_trailing_bytes":[32,9,10,13]},
                     {**ht.trim_policy_binding(),"allowed_trailing_bytes":[9,10,13,32,160]},
                     {**ht.trim_policy_binding(),"tail_bound":"arbitrary"}, {},
                     {**ht.trim_policy_binding(),"unknown":True}):
            with self.subTest(norm=norm), self.assertRaisesRegex(ValueError,
                    "^hosted normalized policy requires exact trailing ASCII layout binding$"):
                ht.validate_policy({**pol,"normalization":norm})
        for bad in ({**old,"normalization":ht.trim_policy_binding()},
                    {k:v for k,v in pol.items() if k!="normalization"},
                    {**pol,"usage_matching":ht.CONTEXT_USAGE}):
            with self.assertRaises(ValueError):ht.validate_policy(bad)
        arm={**q.IDENTITY,**ht.policy_identity(pol),"text_source":"api","endpoint":ht.ENDPOINT,
             "model_id":pol["model_id"],"wire_order":"request","template_kwargs":{"preserve_thinking":True}}
        self.assertTrue(ht.valid_arm(arm))
        self.assertEqual(q.stage2_schema({"generation_arm":arm}),"cuteafd.qwen4_moe.stage2-hosted-evidence/3")
        self.assertTrue(q.hosted_panel({"generation_arm":arm}))
        for key in (*ht.TRIM_FIELDS,"generation_route","hosted_usage_matching","generation_identity_schema"):
            with self.subTest(key=key):
                self.assertFalse(ht.valid_arm({**arm,key:"different"}))
        self.assertFalse(ht.valid_arm({**arm,"hosted_trimmed_length_used_count":0}))
        old_arm={**arm,**ht.policy_identity(old)}
        self.assertFalse(ht.valid_arm(old_arm)) # mixed old arm and new fields
        for left,right in ((old,pol),(pol,old),(policy(),pol),(pol,policy())):
            req=ht.resolved_request(body(),left)
            rec=record(req,response(),left)
            with self.assertRaisesRegex(ValueError,"^hosted record binding differs$"):
                ht.decode_record(rec,right)
        root=Path(__file__).resolve().parents[2]
        spec=ht.importlib.util.spec_from_file_location("normalized_package_note",root/"scripts/bench/package-reference-only-fidelity.py")
        pack=ht.importlib.util.module_from_spec(spec);spec.loader.exec_module(pack)
        self.assertTrue(pack.qwen_hosted_panel({"family":"qwen4_moe","generation_arm":arm}))
        self.assertFalse(pack.qwen_hosted_panel({"family":"qwen4_moe","generation_arm":{
            **arm,"generation_identity_schema":"unrecognized"}}))
        note=pack.qwen_hosted_text_note(ht.policy_identity(pol))
        self.assertIn("raw untrimmed visible reasoning/completion counts",note)
        self.assertIn("Discarded trailing ASCII layout whitespace",note)
        self.assertNotIn("raw untrimmed visible reasoning/completion counts",pack.qwen_hosted_text_note(ht.policy_identity(old)))

    @unittest.skipUnless(os.getenv("QWEN4_MOE_TEST_HOSTED_TRIM_REJECTED_RECEIPT") and os.getenv("QWEN4_MOE_TEST_SNAPSHOT"),
                         "actual private B02 diagnostic optional")
    def test_actual_saved_trim_diagnostic_without_rebinding(self):
        from checkpoint_tokenizer import load_tokenizer
        snapshot = Path(os.environ["QWEN4_MOE_TEST_SNAPSHOT"])
        sources.verify_metadata(snapshot)
        renderer = ChatRenderer(load_tokenizer(snapshot, chat=True))
        cache = Path(os.environ["QWEN4_MOE_TEST_HOSTED_TRIM_REJECTED_RECEIPT"])
        old = ht.read_json(cache/"policy.json")
        record = ht.read_json(cache/"c2f97938bfb6bea23b64187342404e141b3e48e0f4099cfb90626dd986520f03.response.json")
        self.assertEqual(record["response_sha256"],"6cb9d38da8f11121e6ba193263ddfb12981efa0ec7ceb703c7456d323bed1fd5")
        self.assertEqual(ht.digest(old),"f20ecc3d90eb8003b8e660111841b3e55bdfd97f5405a4dc033cad389a5e9f11")
        req, raw = ht.decode_record(record, old)
        with self.assertRaisesRegex(ValueError,"provider/local token usage"):
            ht.reconstruct(renderer,req,raw,old)
        pol = normalized_context_policy(old)
        with self.assertRaisesRegex(ValueError,"record binding differs"):
            ht.decode_record(record,pol)
        # Diagnostic on original raw objects only; no receipt creation or
        # reclassification, no attempt/cache or paid authority under /4.
        p, ids, roles, msg, finish, proof = ht.reconstruct(renderer,req,raw,pol)
        self.assertEqual((len(p),len(ids),finish),(12432,1022,"length"))
        self.assertTrue(all(r=="gen" for r in roles))
        self.assertEqual(proof["mode"],ht.NORMALIZED_EXTENT_MODE)
        self.assertEqual(proof["provider_reported_completion_tokens"],1024)
        self.assertEqual(proof["full_local_completion_tokens"],1025)
        self.assertEqual(proof["synthesized_suffix_tokens"],3)
        norm=proof["normalization"]
        for key, count, nbytes, byte_sha, id_sha, bspan, tspan in [
            ("raw",1024,4213,"2edbdc31052e9c956d31dec81c90843f874c5dd31894d83d9d6022fbba2ce903",
             "31687ef7d9a784cbd0cb108bc9410a764f0928847274636a530a5faa51e46e30",[0,4213],[0,1024]),
            ("retained",1022,4205,"5ff6b0c3ca340e7e5e7c52de9b77d28bc8b1957320eb28fa9a898085517eb930",
             "7c420668f2251f343d3db082f3a1115ac472c369b26df257acc692cca4bfab3f",[0,4205],[0,1022]),
            ("trailing_removed",2,8,"f5fb82ddf33e5d20e50a4ee41c076cda10aa8710d931dc4508ee58100b2d7a92",
             "f33e914da53a14d43560b4cc4dbea341c7521715f7ec0927a749c3677f86a76e",[4205,4213],[1022,1024]),
        ]:
            self.assertEqual(norm[key],{"token_count":count,"utf8_bytes":nbytes,"bytes_sha256":byte_sha,
                                        "ids_sha256":id_sha,"byte_span":bspan,"token_span":tspan})
        self.assertEqual(norm["tail_observed_byte_class_counts_sha256"],"afa903016225bd9f49c43e9514e02cd31d92f7e8cc9c4f237a6c7502128234ea")
        self.assertEqual(ht.digest(ids),norm["retained"]["ids_sha256"])
        self.assertEqual(ht.sha(msg["reasoning_content"].encode()),norm["retained"]["bytes_sha256"])
        for mutate in (
            lambda r:r["choices"][0].update(finish_reason="stop"),
            lambda r:r["usage"].update(completion_tokens=1022),
            lambda r:r["usage"]["completion_tokens_details"].update(reasoning_tokens=1022),
            lambda r:r["choices"][0]["message"]["reasoning_details"][0].update(index=False),
        ):
            bad=copy.deepcopy(raw); mutate(bad)
            with self.assertRaises(ValueError):
                ht.reconstruct(renderer,req,bad,pol)

    def test_real_normalized_prefix_collision_whitelist_and_mode_exclusivity(self):
        """Drive the real reconstruct path, including native segment and role proof."""
        module_name="_normalized_trailing_protocol_stub"
        native=ModuleType(module_name)
        native.THINK_C="</think>";native.IM_END="<|im_end|>"
        special={native.THINK_C:0x110001,native.IM_END:0x110002,"<tool>":0x110003}

        class Tokenizer:
            _fidelity_identity={"tokenizer_files":{"encoding_qwen4.py":"protocol-only",
                                                   "tokenization_qwen4.py":"protocol-only"}}
            def tokenize_segment(self,text,*,allow_special=False):
                if not allow_special:
                    return [ord(c) for c in text]
                result=[]
                while text:
                    marker=next((m for m in special if text.startswith(m)),None)
                    if marker:
                        result.append(special[marker]);text=text[len(marker):]
                    else:
                        result.append(ord(text[0]));text=text[1:]
                return result
            def decode(self,ids,*,skip_special_tokens=False):
                return "".join(chr(i) for i in ids)
        class Qwen4ChatEncoder:
            def __init__(self,tokenizer):self.tokenizer=tokenizer
            def encode(self,*args,**kwargs):return copy.deepcopy(self.tokenizer.parts)
        Tokenizer.__module__=Qwen4ChatEncoder.__module__=module_name
        native.Qwen4ChatEncoder=Qwen4ChatEncoder
        pol=normalized_context_policy()
        req=ht.resolved_request(body(),pol)

        def segment(text,tag,allow_special=False,trainable=False):
            return SimpleNamespace(text=text,tag=tag,allow_special=allow_special,trainable=trainable)
        def fixture(reason="x"*1021+" \n ",*,content="",finish="length",completion=1024,reported_reason=None):
            tok=Tokenizer()
            raw=response();msg=raw["choices"][0]["message"]
            msg.update(reasoning=reason,content=content,tool_calls=[])
            raw["choices"][0]["finish_reason"]=finish
            tok.parts=[segment("p","prompt")]
            if reason:
                tok.parts += [segment(reason.strip(),"asst/think",trainable=True),
                              segment(native.THINK_C,"asst/think",True,True)]
            if content:
                tok.parts.append(segment(content.strip(),"asst/content",trainable=True))
            tok.parts.append(segment(native.IM_END,"asst/role",True,True))
            # Protocol geometry models both observed length closure and the
            # two counterfactual content-count collisions; no live output.
            if finish=="length" or reason:
                tok.parts.append(segment("\n","asst/role",True,False))
            def flat():
                return [i for s in tok.parts for i in tok.tokenize_segment(s.text,allow_special=s.allow_special)]
            renderer=SimpleNamespace(tokenizer=tok,prompt=lambda _: [ord("p")],
                                     completion=lambda *_:flat()[1:],template_options=lambda _: {},identity={})
            raw["usage"].update(prompt_tokens=1,completion_tokens=completion,
                         completion_tokens_details={"reasoning_tokens":len(reason) if reported_reason is None else reported_reason})
            return renderer,raw
        def reject(why,mutate=lambda *_:None,*,policy_arg=pol,request=req,**kwargs):
            ren,raw=fixture(**kwargs);mutate(ren,raw)
            with self.assertRaisesRegex(ValueError,"^"+why+"$"):
                ht.reconstruct(ren,request,raw,policy_arg)

        with patch.dict(sys.modules,{module_name:native}):
            ren,raw=fixture()
            self.assertEqual(len(ren.completion(req,{})),1024) # exactly tail3 + closure3 collision
            p,g,m,msg,finish,extent=ht.reconstruct(ren,req,raw,pol)
            self.assertEqual(finish,"length")
            self.assertEqual(extent["mode"],ht.NORMALIZED_EXTENT_MODE)
            self.assertEqual(extent["full_local_completion_tokens"],1024)
            self.assertEqual(extent["retained_local_completion_tokens"],1021)
            self.assertEqual(extent["synthesized_suffix_tokens"],3)
            self.assertEqual(g,[ord("x")]*1021)
            self.assertEqual(m,["gen"]*1021)
            self.assertEqual(msg["reasoning_content"],"x"*1021)
            norm=extent["normalization"]
            self.assertEqual(norm["raw"]["token_count"],1024)
            self.assertEqual(norm["retained"]["token_span"],[0,1021])
            self.assertEqual(norm["trailing_removed"]["token_span"],[1021,1024])
            self.assertEqual(norm["trailing_removed"]["byte_span"],[1021,1024])
            self.assertEqual(norm["tail_observed_byte_class_counts_sha256"],ht.digest(sorted({10:1,32:2}.items())))
            self.assertEqual(norm["raw"]["byte_span"],[0,1024])
            self.assertEqual(norm["allowed_trailing_byte_classes_sha256"],ht.TRIM_WHITELIST_SHA256)
            self.assertEqual(extent["provider_reported_completion_tokens"],1024)
            # Visible duplicate details as actually observed are allowed only
            # when exactly the same raw reasoning; no opaque hidden detail.
            raw["choices"][0]["message"]["reasoning_details"]=[{"type":"reasoning.text",
                "text":raw["choices"][0]["message"]["reasoning"],"format":"unknown","index":0}]
            self.assertEqual(ht.reconstruct(ren,req,raw,pol)[5],extent)
            for older in (policy(),{**policy(),"usage_matching":ht.LENGTH_USAGE},tool_context_policy()):
                reject("hosted provider/local token usage differs",policy_arg=older)
            # No trim => exact existing structural LENGTH mode, not /4 exception.
            ren2,raw2=fixture(reason="x"*1024)
            x=ht.reconstruct(ren2,req,raw2,pol)
            self.assertEqual(x[5]["mode"],"length-reasoning-prefix-local-closure")
            self.assertEqual(x[2],["gen"]*1024)
            ren3,raw3=fixture(reason="x"*1021,reported_reason=1021)
            self.assertEqual(ht.reconstruct(ren3,req,raw3,pol)[5]["mode"],"length-full-native-render-count-match")
            # Exact long-tail may prove one genuine row, never inflate to raw1024.
            long_ren,long_raw=fixture(reason="x"+" "*1023)
            _,long_ids,long_mask,_,_,long_proof=ht.reconstruct(long_ren,req,long_raw,pol)
            self.assertEqual((len(long_ids),long_mask.count("gen")),(1,1))
            self.assertEqual(long_proof["normalization"]["trailing_removed"]["token_count"],1023)
            # Protocol-only count projection: a real reconstructed mask
            # with one retained token cannot meet either >=10k half floor
            # just because raw provider usage was 1024. Isolate the count
            # predicate from unrelated set/window conformance validation.
            from fidelity_split import split
            floor_arm={**q.IDENTITY,**ht.policy_identity(pol),"text_source":"api","endpoint":ht.ENDPOINT,
                       "model_id":pol["model_id"],"wire_order":"request","template_kwargs":{"preserve_thinking":True}}
            floor_panel={"family":"qwen4_moe","checkpoint":sources.CHECKPOINT,
                         "reference_snapshot":q.IDENTITY,"generation_arm":floor_arm,
                         "text_source_declaration":ht.source_declaration(floor_arm),
                         "recipe":{"version":{"id":"own-text-v2"}},"windows":[
                             {"id":wid,"score_from":0,"roles":["ctx"]*511+long_mask}
                             for half in ("decode","prefill") for wid in split()["sealed"][half]]}
            with patch.object(q,"validate_set"), patch.object(q,"validate_panel_layout"):
                with self.assertRaisesRegex(ValueError,"^new Standard-v2 needs >=10000 genuine generated rows in each half$"):
                    q.validate_hosted_own_text(floor_panel)
            # Collisions in content length/stop must not enter full-count path.
            for content,finish in (("y"*1022+" \n","length"),("y"*1023+" ","stop")):
                c_ren,_=fixture(reason="",content=content,finish=finish,reported_reason=0)
                self.assertEqual(len(c_ren.completion(req,{})),1024)
                reject("hosted normalized policy refuses content trimming",reason="",content=content,
                       finish=finish,reported_reason=0)
            geometry="hosted normalized trailing reasoning-prefix geometry differs"
            proof_error="hosted normalized raw/retained/trailing token prefix proof differs"
            reject(geometry,reason=" "+"x"*1023)
            # Leading AND trailing whitespace: rstrip retains the leading
            # token, so this specifically exercises the leading-empty guard,
            # rather than the redundant retained==raw no-trailing check.
            reject(geometry,reason=" "+"x"*1022+" ")
            reject("hosted reasoning usage missing or hidden",reason=" "*1024)
            reject(geometry,finish="stop")
            reject(geometry,content="visible")
            reject(geometry,completion=1023,reported_reason=1023)
            reject(geometry,reported_reason=1023)
            reject(proof_error,reason="x"*1020+" ",reported_reason=1024)
            # Explicit Unicode/C0 classes all native strip recognizes but the
            # independent ASCII whitelist must refuse, even when count matches.
            for ch in ("\x1c","\x1d","\x1e","\x1f","\u0085","\u00a0","\u3000",
                       "\u2028","\u2029","\v","\f","\u2003"):
                with self.subTest(forbidden_class=ord(ch)):
                    reject("hosted normalized trailing bytes are outside ASCII layout whitelist",
                           reason="x"*1023+ch)
            reject("hosted provider/local token usage differs",reason="x"*1022+"\u200b",reported_reason=1024)
            reject("hosted provider/local token usage differs",lambda _,r:r["usage"].update(prompt_tokens=2))
            reject("hosted context finish/tool envelope differs",lambda _,r:r["choices"][0]["message"].update(refusal="refused"))
            for details in ([{"type":"reasoning.encrypted"}],[{"type":"reasoning.text","format":"unknown","index":0,"text":"different"}],
                            [{"type":"reasoning.text","format":"unknown","index":False,"text":"x"*1021+" \n "}],
                            [{"type":"reasoning.text","format":"unknown","index":0,"text":"x"*1021+" \n "},{"type":"reasoning.encrypted"}]):
                reject(geometry,lambda _,r:r["choices"][0]["message"].update(reasoning_details=details))
            # Tool envelope cannot use the trim exception, even with bona fide fixture offer.
            spec=ht.importlib.util.spec_from_file_location("normalized_tool_fixture",ht.fixture_inventory()[2])
            adapter=ht.importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
            tool_req=ht.resolved_request({**body(),"tools":adapter.TOOLS,"tool_choice":"auto"},pol)
            def tool(_,r):
                r["choices"][0]["finish_reason"]="tool_calls"
                r["choices"][0]["message"]["tool_calls"]=[{"type":"function","id":"protocol-trim-tool",
                    "function":{"name":"list_dir","arguments":'{"path":"."}'}}]
            reject(geometry,tool,request=tool_req)
            def merge(ren,r):
                # Stub merged punctuation+LF token: count still matches the
                # provider, but independently encoded pieces do NOT concatenate.
                raw_text=r["choices"][0]["message"]["reasoning"]
                old=ren.tokenizer.tokenize_segment
                def tokenize(text,*,allow_special=False):
                    if text==raw_text:
                        return [ord("x")]*1023+[0x110004]
                    return old(text,allow_special=allow_special)
                ren.tokenizer.tokenize_segment=tokenize
            reject(proof_error,merge,reason="x"*1023+".\n",reported_reason=1024)
            reject(proof_error,lambda ren,_:setattr(ren.tokenizer,"decode",lambda *_a,**_k:"wrong"))
            def crossed(ren,_):
                ren.tokenizer.parts[1].text="p"+ren.tokenizer.parts[1].text
                ren.tokenizer.parts.pop(0)
            reject("hosted normalized prompt crosses native segment boundary",crossed)
            reject("hosted normalized native retained segment differs",lambda ren,_:setattr(ren.tokenizer.parts[1],"tag","asst/content"))
            reject("hosted normalized pinned native closure differs",lambda ren,_:setattr(ren.tokenizer.parts[2],"trainable",False))
            reject("hosted normalized native retained segment geometry differs",lambda ren,_:ren.tokenizer.parts.append(segment("x","extra")))
            for invalid,why in (("\ud83d","hosted visible text is not strictly UTF-8 encodable"),
                                ("\ufffd","hosted visible text contains ambiguous replacement character"),
                                (native.IM_END,"hosted visible text contains literal special markers")):
                reject(why,lambda _,r:r["choices"][0]["message"].update(reasoning="x"*1023+invalid+" "))

            # Real ledger, window and seal count propagation with the exact
            # protocol renderer above; only tokenizer IO is mocked.
            ren,raw=fixture()
            p,g,m,msg,finish,extent=ht.reconstruct(ren,req,raw,pol)
            a=ht.attempt_record(ht.ordered(req),pol,0)
            rec=ht.response_record(a,ht.ordered(raw))
            key=a["request_sha256"]
            row={"attempt":a,"response":rec,"resolution":None,"status":"usable","accounted":[1,1024,1]}
            replay_index,charged=ht.validate_ledger([row],pol,ren)
            self.assertEqual(charged,[1,1024,1])
            self.assertEqual(replay_index[key][0][1],g)
            turn={"request_sha256":key,"raw_response_sha256":rec["response_sha256"],
                  "prompt_ids_sha256":ht.digest(p),"generated_ids_sha256":ht.digest(g),
                  "generated_roles_sha256":ht.digest(m),"prompt_tokens":len(p),"generated_tokens":len(g),
                  "reconstruction_extent":extent,"receipt_status":"usable"}
            gen={**ht.policy_identity(pol),**turn,"provider":raw["provider"],"response_id":raw["id"],
                 "response_model":raw["model"],"usage":raw["usage"],"local_prompt_tokens":len(p),
                 "local_completion_tokens":len(g),"finish_reason":finish,"date":rec["utc"]}
            self.assertEqual(ht.turn_evidence({"probe":{},"generation_provenance":gen})["receipt_status"],"usable")
            arm={**q.IDENTITY,**ht.policy_identity(pol),"text_source":"api","endpoint":ht.ENDPOINT,
                 "model_id":pol["model_id"],"wire_order":"request","template_kwargs":{"preserve_thinking":True}}
            panel={"set_sha256":"protocol-only","generation_arm":arm,"windows":[{
                "id":"abstract","block":"A","tokens":p+g,"roles":["ctx"]*len(p)+m,"score_from":len(p),
                "provenance":{"engine":"api","turns":[turn],"scored_end_turn":1,
                              "scored_generated":len(g),"generation":gen}}]}
            evidence={"schema":ht.NORMALIZED_EVIDENCE_SCHEMA,"policy_sha256":ht.digest(pol),
                      "set_sha256":panel["set_sha256"],"records":[row],"used":[key]}
            import checkpoint_tokenizer
            with tempfile.TemporaryDirectory() as temp:
                tok=Path(temp)/"hosted-tokenizer";tok.mkdir()
                pins={**q.IDENTITY["tokenizer_files"],"config.json":q.IDENTITY["config_sha256"]}
                for name in pins:(tok/name).touch()
                original_sha=sources.sha256
                def artifact_sha(path):
                    path=Path(path);return pins[path.name] if path.parent==tok else original_sha(path)
                with patch.object(sources,"sha256",side_effect=artifact_sha), \
                        patch.object(checkpoint_tokenizer,"tokenizer_identity",return_value={"tokenizer_sha256":q.IDENTITY["tokenizer_sha256"]}), \
                        patch.object(checkpoint_tokenizer,"load_tokenizer",return_value=object()), \
                        patch.object(ht,"ChatRenderer",return_value=ren):
                    geometry=ht.validate_receipts(temp,panel,pol,evidence)
                    self.assertEqual(geometry["hosted_trimmed_length_used_count"],1)
                    self.assertEqual(geometry["hosted_visible_used_count"],1)
                    for field,value in (("local_completion_tokens",1024),("receipt_status","context-only")):
                        bad=copy.deepcopy(panel);bad["windows"][0]["provenance"]["generation"][field]=value
                        with self.assertRaisesRegex(ValueError,"^hosted final turn provenance differs$"):
                            ht.validate_receipts(temp,bad,pol,evidence)
                    for field,value in (("mode","length-full-native-render-count-match"),
                                        ("normalization",{**extent["normalization"],"tail_bound":"wrong"}),
                                        ("provider_reported_completion_tokens",1021)):
                        bad=copy.deepcopy(panel)
                        bad["windows"][0]["provenance"]["turns"][0]["reconstruction_extent"][field]=value
                        with self.assertRaisesRegex(ValueError,"^hosted turn IDs/roles differ from replay$"):
                            ht.validate_receipts(temp,bad,pol,evidence)
                    with self.assertRaisesRegex(ValueError,"^hosted evidence identity differs$"):
                        ht.validate_receipts(temp,panel,pol,{**evidence,"schema":ht.CONTEXT_EVIDENCE_SCHEMA})
            # Final-only is explicit, not inferred from a later generic shape error.
            idx={key:(p,g,m,rec,raw,extent)}
            bad=copy.deepcopy(panel);bad["windows"][0]["provenance"]["turns"].append(copy.deepcopy(turn))
            bad["windows"][0]["provenance"]["scored_end_turn"]=2
            with self.assertRaisesRegex(ValueError,"^hosted normalized receipt must be final visible turn$"):
                ht.validate_window_receipts(bad,pol,idx,[key])
            # Tampering the replayed proof itself (with matching metadata) must
            # still fail the final raw/retained count invariant.
            with self.assertRaisesRegex(ValueError,"^hosted normalized receipt must be final visible turn$"):
                ht.validate_window_receipts(panel,tool_context_policy(),idx,[key])
            def forged_mask(mask,why):
                bad_idx=copy.deepcopy(idx);bad=copy.deepcopy(panel)
                pp,gg,_,rr,raw_,ext=bad_idx[key]
                bad_idx[key]=(pp,gg,mask,rr,raw_,ext)
                w=bad["windows"][0]
                w["roles"]=["ctx"]*len(pp)+mask+["ctx"]*(len(gg)-len(mask))
                prov=w["provenance"];prov["scored_generated"]=mask.count("gen")
                prov["turns"][0]["generated_roles_sha256"]=ht.digest(mask)
                prov["generation"]["generated_roles_sha256"]=ht.digest(mask)
                with self.assertRaisesRegex(ValueError,"^"+why+"$"):
                    ht.validate_window_receipts(bad,pol,bad_idx,[key])
            forged_mask(["ctx"]+m[1:],"hosted normalized receipt must be final visible turn")
            forged_mask(m[:-1],"hosted normalized final raw/retained count proof differs")
            for field,value in (("provider_reported_completion_tokens",1023),("requested_max_tokens",1023),
                                ("retained_ids_sha256","f"*64)):
                bad_idx=copy.deepcopy(idx);bad=copy.deepcopy(panel)
                bad_ex=bad_idx[key][5]
                if field=="retained_ids_sha256":
                    bad_ex["normalization"]["retained"]["ids_sha256"]=value
                else:
                    bad_ex[field]=value
                bad["windows"][0]["provenance"]["turns"][0]["reconstruction_extent"]=bad_ex
                bad["windows"][0]["provenance"]["generation"]["reconstruction_extent"]=bad_ex
                with self.assertRaisesRegex(ValueError,"^hosted normalized final raw/retained count proof differs$"):
                    ht.validate_window_receipts(bad,pol,bad_idx,[key])
            bad_idx=copy.deepcopy(idx);bad=copy.deepcopy(panel)
            bad_ex=bad_idx[key][5];bad_ex["normalization"]["raw"]["token_count"]=1021
            bad["windows"][0]["provenance"]["turns"][0]["reconstruction_extent"]=bad_ex
            bad["windows"][0]["provenance"]["generation"]["reconstruction_extent"]=bad_ex
            with self.assertRaisesRegex(ValueError,"^hosted normalized final raw/retained count proof differs$"):
                ht.validate_window_receipts(bad,pol,bad_idx,[key])



if __name__=="__main__":
    unittest.main()
