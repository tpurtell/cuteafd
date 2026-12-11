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


class HostedContextProtocolTests(unittest.TestCase):
    def test_context_schema_fixture_and_read_only_tool_contract(self):
        pol = tool_context_policy()
        ht.validate_policy(pol)
        ident, files, _ = ht.fixture_inventory()
        self.assertEqual(pol["fixture"], ident)
        arm = {**q.IDENTITY, **ht.policy_identity(pol), "endpoint": ht.ENDPOINT,
               "model_id": pol["model_id"], "text_source": "api", "wire_order": "request",
               "template_kwargs": {"preserve_thinking": True}}
        self.assertTrue(ht.valid_arm(arm))
        self.assertFalse(gi.valid_arm(arm))
        self.assertEqual(q.stage2_schema({"generation_arm": arm}), "cuteafd.qwen4_moe.stage2-hosted-evidence/2")
        self.assertEqual(ht.evidence_schema(pol), ht.CONTEXT_EVIDENCE_SCHEMA)
        self.assertFalse(ht.valid_arm({**arm, "generation_identity_schema": ht.SCHEMA}))
        self.assertFalse(ht.valid_arm({**arm, "hosted_context_turn_limit": True}))
        for bad in ({**pol, "usage_matching": ht.LENGTH_USAGE}, {**pol, "schema": ht.POLICY_SCHEMA},
                    {**pol, "fixture": {**ident, "inventory_sha256": "a"*64}},
                    {**pol, "fixture": {**ident, "max_context_turns": 2}}):
            with self.assertRaises(ValueError): ht.validate_policy(bad)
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
        for invalid in ({**good, "tool_calls": good["tool_calls"]*2},
                        msg("read_file", {"path": file}), msg("read_file", "[]")):
            with self.assertRaises(ValueError): ht.fixture_result(req, invalid, pol)
        for invalid in ({**req, "tools": []}, {**req, "tools": req["tools"]*2},
                        {**req, "messages": req["messages"]+[{"role":"tool", "tool_call_id":"contract-1", "content":"x"}]}):
            with self.assertRaises(ValueError): ht.fixture_result(invalid, good, pol)

    def test_context_ledger_binds_successor_and_stops(self):
        pol = {**tool_context_policy(), "max_requests": 4, "max_total_completion_tokens": 4096,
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

    def test_context_opening_and_transport_cannot_bypass_receipt_sequence(self):
        pol=tool_context_policy()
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

    def test_context_window_cannot_create_generated_rows_or_reuse_receipts(self):
        # Abstract protocol extents; not a fidelity panel/reference.
        pol = tool_context_policy()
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
        pol = tool_context_policy(old)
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


if __name__=="__main__":
    unittest.main()
