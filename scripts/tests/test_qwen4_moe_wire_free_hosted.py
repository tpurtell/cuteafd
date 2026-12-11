"""Hosted /5 CPU protocol tests; mock tokenizer/transport are not reference data."""
import copy
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"python/reference"))
from families.qwen4_moe import hosted_text as ht, qualification as q, sources
from fidelity_generation import ChatRenderer


def policy(deviation_hash="a"*64):
    return {"schema":ht.WIRE_FREE_POLICY_SCHEMA,"endpoint":ht.ENDPOINT,
            "model_id":"qwen/qwen4-35b-a3b","provider_slug":"alibaba","provider":"Alibaba",
            "response_model":"qwen/qwen4-35b-a3b","precision":"unknown","revision":"unknown",
            "reasoning":{"effort":"high"},"max_requests":53,"max_call_prompt_tokens":20000,
            "max_total_prompt_tokens":1060000,"max_total_completion_tokens":53*1024,
            "max_call_microusd":47000,"max_total_microusd":2500000,
            "approval":"protocol-only unapproved fixture","usage_matching":ht.WIRE_FREE_USAGE,
            "fixture":ht.wire_free_fixture_identity(),"normalization":ht.trim_policy_binding(),
            "deviation_manifest_sha256":deviation_hash,
            "recipe_identity_sha256":ht.wire_free_recipe_version(deviation_hash)["sha256"]}


def generic(content="protocol-only input"):
    return {"model":sources.CHECKPOINT,"messages":[{"role":"user","content":content}],
            "temperature":0,"seed":0,"max_tokens":1024,"reasoning_effort":"high","stream":False}


def response(p,r,c,finish,completion,reasoning_count,*,prompt=1,identity="protocol-response"):
    return {"provider":p["provider"],"model":p["response_model"],"id":identity,
            "choices":[{"finish_reason":finish,"message":{"role":"assistant","reasoning":r,"content":c}}],
            "usage":{"prompt_tokens":prompt,"completion_tokens":completion,"cost":0.000001,
                     "completion_tokens_details":{"reasoning_tokens":reasoning_count}}}


class NativeProtocolStub:
    """Protocol segmentation only; no model/reference values."""
    name="_wire_free_native_protocol_stub"
    def __init__(self):
        native=ModuleType(self.name);native.THINK_C="<think-close>";native.IM_END="<turn-end>"
        special={native.THINK_C:0x110001,native.IM_END:0x110002}
        byid={v:k for k,v in special.items()}
        class Tokenizer:
            _fidelity_identity={"tokenizer_files":{"encoding_qwen4.py":"protocol-only","tokenization_qwen4.py":"protocol-only"}}
            def tokenize_segment(self,text,*,allow_special=False):
                if not allow_special:return [ord(c) for c in text]
                result=[]
                while text:
                    marker=next((m for m in special if text.startswith(m)),None)
                    if marker:
                        result.append(special[marker]);text=text[len(marker):]
                    else:result.append(ord(text[0]));text=text[1:]
                return result
            def decode(self,ids,*,skip_special_tokens=False):
                return "".join(byid[i] if i in byid else chr(i) for i in ids)
        class Qwen4ChatEncoder:
            def __init__(self,tok):self.tok=tok
            def encode(self,*args,**kw):return copy.deepcopy(self.tok.parts)
        Tokenizer.__module__=Qwen4ChatEncoder.__module__=self.name
        native.Qwen4ChatEncoder=Qwen4ChatEncoder
        self.native=native;self.tok=Tokenizer()
    @staticmethod
    def seg(text,tag,allow_special=False,trainable=False):
        return SimpleNamespace(text=text,tag=tag,allow_special=allow_special,trainable=trainable)
    def renderer(self,r,c):
        s=self.seg;tok=self.tok
        tok.parts=[s("p","prompt")]
        if r.strip():tok.parts.append(s(r.strip(),"asst/think",trainable=True))
        tok.parts.append(s(self.native.THINK_C,"asst/think",True,True))
        if c.strip():tok.parts.append(s(c.strip(),"asst/content",trainable=True))
        tok.parts.extend([s(self.native.IM_END,"asst/role",True,True),s("\n","asst/role",True,False)])
        return SimpleNamespace(tokenizer=tok,prompt=lambda _: [ord("p")],
            completion=lambda *_:[i for seg in tok.parts for i in tok.tokenize_segment(seg.text,allow_special=seg.allow_special)][1:],
            template_options=lambda _: {},identity={})


class WireFreeProtocolTests(unittest.TestCase):
    def test_policy_and_request_exact_schema(self):
        p=policy()
        ht.validate_policy(p)
        arm={**q.IDENTITY,**ht.policy_identity(p),"text_source":"api","endpoint":ht.ENDPOINT,
             "model_id":p["model_id"],"wire_order":"request","template_kwargs":{"preserve_thinking":True}}
        self.assertTrue(ht.valid_arm(arm))
        self.assertTrue(q.hosted_panel({"generation_arm":arm}))
        self.assertEqual(q.stage2_schema({"generation_arm":arm}),"cuteafd.qwen4_moe.stage2-hosted-evidence/4")
        self.assertEqual(ht.evidence_schema(p),ht.WIRE_FREE_EVIDENCE_SCHEMA)
        for name,value in (("recipe_identity_sha256","b"*64),("deviation_manifest_sha256","b"*64),
                           ("provider","Other"),("max_total_microusd",2500001),("max_requests",54)):
            with self.assertRaises(ValueError):ht.validate_policy({**p,name:value})
        for name in ("tools","tool_choice","response_format"):
            with self.assertRaisesRegex(ValueError,"wire-free request forbids"):
                ht.resolved_request({**generic(),name:None},p)
        with self.assertRaisesRegex(ValueError,"wire-free request forbids"):
            ht.resolved_request({**generic(),"messages":[{"role":"assistant","content":"not permitted"}]},p)
        for name in ht.WIRE_FREE_FIELDS:
            self.assertFalse(ht.valid_arm({**arm,name:"b"*64}))
        self.assertFalse(ht.valid_arm({**arm,"hosted_context_turn_limit":False}))
        self.assertFalse(ht.valid_arm({**arm,"generation_identity_schema":ht.NORMALIZED_SCHEMA}))

    def test_stop_and_mid_content_exact_structural_modes(self):
        p=policy();req=ht.resolved_request(generic(),p)
        stub=NativeProtocolStub()
        with patch.dict(sys.modules,{stub.name:stub.native}):
            r,c="r"*95,"c"*38
            renderer=stub.renderer(r,c)
            raw=response(p,r,c,"stop",135,95)
            _,ids,roles,msg,finish,extent=ht.reconstruct(renderer,req,raw,p)
            self.assertEqual((finish,len(ids),roles.count("gen"),roles.count("ctx")),("stop",136,133,3))
            self.assertEqual(extent["mode"],ht.STOP_NATIVE_MODE)
            self.assertEqual(extent["provider_accounted_native_prefix_tokens"],135)
            self.assertEqual(extent["historical_separator"]["token_span"],[135,136])
            self.assertEqual(roles[-1],"ctx")
            self.assertFalse(extent["provider_native_ids_attested"])
            self.assertEqual(ht.wire_free_visible_split(raw,extent,roles),
                {"provider_reasoning_tokens":95,"visible_reasoning_tokens":95,"visible_content_tokens":38,
                 "generated_tokens":133,"context_tokens":3})
            for count in (134,136,137):
                bad=copy.deepcopy(raw);bad["usage"]["completion_tokens"]=count
                with self.assertRaisesRegex(ValueError,"wire-free stop exact trainable prefix count differs"):
                    ht.reconstruct(renderer,req,bad,p)
            for r,c,why in ((" "+r,c,"provider/local token usage differs"),
                            (r,c+" ","hosted normalized policy refuses content trimming")):
                bad=response(p,r,c,"stop",135,95)
                with self.assertRaises(ValueError):ht.reconstruct(stub.renderer(r,c),req,bad,p)
            r,c="r"*500,"c"*523
            renderer=stub.renderer(r,c)
            raw=response(p,r,c,"length",1024,500)
            _,ids,roles,_,_,extent=ht.reconstruct(renderer,req,raw,p)
            self.assertEqual((len(ids),roles.count("gen"),roles.count("ctx")),(1024,1023,1))
            self.assertEqual(extent["mode"],ht.MID_CONTENT_MODE)
            self.assertEqual(extent["full_local_completion_tokens"],1026)
            self.assertEqual(extent["synthesized_suffix_tokens"],2)
            for count in (1023,1022):
                bad=copy.deepcopy(raw);bad["usage"]["completion_tokens"]=count
                with self.assertRaisesRegex(ValueError,"wire-free mid-content length exact visible prefix count differs"):
                    ht.reconstruct(renderer,req,bad,p)
            for mutation,why in (
                (lambda x:x[0].update(reasoning_details=[{"type":"reasoning.text","format":"unknown","index":False,"text":r}]),
                 "unobservable reasoning details"),
                (lambda x:x[0].update(tool_calls=[{"type":"function","id":"protocol","function":{"name":"list_dir","arguments":"{}"}}]),
                 "tool envelope"),
                (lambda x:x[0].update(content=c+"\n"),"content trimming"),
                (lambda x:x[0].update(content=c+"\ufffd"),"replacement character"),
                (lambda x:x[0].update(reasoning_details=[{"type":"reasoning.encrypted"}]),"unobservable reasoning details"),
            ):
                bad=copy.deepcopy(raw);mutation([bad["choices"][0]["message"]])
                with self.assertRaisesRegex(ValueError,why):ht.reconstruct(renderer,req,bad,p)
            renderer=stub.renderer(r,c)
            renderer.tokenizer.parts[-1].trainable=True
            with self.assertRaisesRegex(ValueError,"wire-free exact native segment bytes/IDs/flags differ"):
                ht.reconstruct(renderer,req,raw,p)
            # Proven old /4 exact reasoning-only + trim modes remain inherited.
            r="x"*1024;raw=response(p,r,"","length",1024,1024)
            self.assertEqual(ht.reconstruct(stub.renderer(r,""),req,raw,p)[5]["mode"],"length-reasoning-prefix-local-closure")
            r="x"*1021+" \n ";raw=response(p,r,"","length",1024,1024)
            a=ht.reconstruct(stub.renderer(r,""),req,raw,p)
            self.assertEqual((a[5]["mode"],len(a[1]),a[2].count("gen")),(ht.NORMALIZED_EXTENT_MODE,1021,1021))

    def capture_fixture(self):
        # Manifest protocol structure and abstract prompts; never reference rows.
        bodies=[generic(wid) for wid in ht.WIRE_FREE_IDS]
        def prompt(req):
            wid=req["messages"][0]["content"]
            n=1024 if not wid.startswith("a") or int(wid[1:])<8 else 4096 if int(wid[1:])<20 else 10240
            return [1]*n
        renderer=SimpleNamespace(prompt=prompt,identity={})
        p=policy();cases=[]
        from fidelity_windows import bucket
        for wid,body in zip(ht.WIRE_FREE_IDS,bodies):
            req=ht.resolved_request(body,p);ids=prompt(req)
            cases.append({"id":wid,"body_sha256":ht.digest(body),"ordered_request_sha256":ht.sha(ht.ordered(req)),
                          "native_prompt_ids_sha256":ht.digest(ids),"native_prompt_tokens":len(ids),"bucket":bucket(len(ids))})
        fixture=ht.wire_free_fixture_identity()
        manifest={"schema":ht.WIRE_FREE_DEVIATION_SCHEMA,"id":ht.WIRE_FREE_RECIPE,
                  "fixture_inventory_sha256":fixture["inventory_sha256"],"fixture_adapter_sha256":fixture["adapter_sha256"],
                  "native_tokenizer_sha256":q.IDENTITY["tokenizer_sha256"],"cases":cases}
        p=policy(ht.digest(manifest))
        ht.validate_deviation_manifest(manifest,p)
        return renderer,p,manifest,bodies

    def test_capture_all_semantic_red_no_retries_and_integrity_halt(self):
        renderer,p,manifest,bodies=self.capture_fixture()
        for failure in ("semantic-only","identity","cost","transport","duplicate-id"):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp);key=root/"protocol-key";key.write_text("protocol-only-key");key.chmod(0o600)
                client=ht.HostedClient(renderer,root/"cache",identity=q.IDENTITY,policy=p,key_file=key,live=True)
                calls=[]
                def transport(request):
                    wire=request.data
                    req=ht.unique_json(wire)
                    calls.append(ht.sha(wire))
                    i=len(calls)
                    r=response(p,"p","q","invalid-semantic-finish",3,1,
                               prompt=len(renderer.prompt(req)),identity=f"protocol-{i}")
                    if failure=="identity" and i==1:r["provider"]="Other"
                    if failure=="cost" and i==1:r["usage"]["cost"]=1
                    if failure=="transport" and i==1:raise OSError("protocol-only injected transport")
                    if failure=="duplicate-id":r["id"]="duplicate"
                    return io.BytesIO(ht.ordered(r))
                with patch.object(client,"transport",side_effect=transport):
                    with self.assertRaisesRegex(ValueError,"exact precommitted capture-all"):
                        client(bodies[0])
                    result=client.capture_precommitted(manifest,bodies)
                    expected={"semantic-only":53,"identity":1,"cost":1,"transport":1,"duplicate-id":2}[failure]
                    self.assertEqual(len(calls),expected)
                    self.assertEqual(calls,[c["ordered_request_sha256"] for c in manifest["cases"][:expected]])
                    self.assertEqual(result["complete"],failure=="semantic-only")
                    self.assertEqual(len(result["rows"]),expected)
                    self.assertTrue((client.directory/"wire-free-precommit.json").is_file())
                    self.assertEqual(ht.read_json(client.directory/"wire-free-capture-ledger.json"),result)
                    with self.assertRaisesRegex(ValueError,"fresh cache"):
                        client.capture_precommitted(manifest,bodies)
                    self.assertEqual(len(calls),expected)
                    if failure=="semantic-only":
                        with self.assertRaisesRegex(ValueError,"semantically invalid receipt"):
                            client.check_usage()
                        offline=ht.HostedClient(renderer,client.directory,identity=q.IDENTITY,policy=p)
                        audit=offline.audit_captured(manifest,bodies)
                        self.assertTrue(audit["complete"])
                        self.assertFalse(audit["qualifies"])
                        self.assertEqual(len(audit["rows"]),53)
                        self.assertTrue(all(r["status"]=="rejected" for r in audit["rows"]))
                        bad=copy.deepcopy(manifest);bad["cases"][0]["bucket"]="2-8K"
                        with self.assertRaises(ValueError):offline.audit_captured(bad,bodies)
                        bad_bodies=copy.deepcopy(bodies);bad_bodies[0]["messages"][0]["content"]="not the plan"
                        with self.assertRaisesRegex(ValueError,"planned bodies differ"):
                            offline.audit_captured(manifest,bad_bodies)
                    if failure=="transport":
                        self.assertEqual(result["accounted"],[20000,1024,47000])
                    if failure=="cost":
                        self.assertEqual(result["accounted"][2],1000000)

    def test_deviation_panel_version_and_recipe_binding(self):
        renderer,p,manifest,bodies=self.capture_fixture()
        version=ht.wire_free_recipe_version(ht.digest(manifest))
        panel={"version":"protocol"+ht.WIRE_FREE_VERSION_SUFFIX,"recipe":{"version":version,"deviation_manifest":manifest}}
        self.assertEqual(ht.validate_wire_free_panel_identity(panel,p),manifest)
        for bad in ({**panel,"version":"old-standard"},
                    {**panel,"recipe":{**panel["recipe"],"version":{**version,"sha256":"b"*64}}},
                    {**panel,"recipe":{**panel["recipe"],"version":{**version,"id":"own-text-v2"}}}):
            with self.assertRaises(ValueError):ht.validate_wire_free_panel_identity(bad,p)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);key=root/"protocol-key";key.write_text("protocol-only-key");key.chmod(0o600)
            client=ht.HostedClient(renderer,root/"cache",identity=q.IDENTITY,policy=p,key_file=key,live=True)
            changed=copy.deepcopy(bodies);changed[-1]["messages"][0]["content"]="changed"
            with patch.object(client,"transport") as mocked:
                with self.assertRaisesRegex(ValueError,"generic body differs"):
                    client.capture_precommitted(manifest,changed)
                mocked.assert_not_called()
            self.assertFalse(list(client.directory.glob("*.attempt")))

    @unittest.skipUnless(os.getenv("QWEN4_MOE_TEST_SNAPSHOT") and os.getenv("QWEN4_MOE_TEST_HOSTED_OBS_STOP"),
                         "authentic private stop observation optional")
    def test_actual_stop_reconstruction_diagnostic_no_rebind(self):
        from checkpoint_tokenizer import load_tokenizer
        snapshot=Path(os.environ["QWEN4_MOE_TEST_SNAPSHOT"])
        sources.verify_metadata(snapshot)
        renderer=ChatRenderer(load_tokenizer(snapshot,chat=True))
        cache=Path(os.environ["QWEN4_MOE_TEST_HOSTED_OBS_STOP"])
        old=ht.read_json(cache/"policy.json");record=ht.read_json(next(cache.glob("*.response.json")))
        req,raw=ht.decode_record(record,old)
        with self.assertRaises(ValueError):ht.reconstruct(renderer,req,raw,old)
        p=policy()
        with self.assertRaisesRegex(ValueError,"record binding"):
            ht.decode_record(record,p)
        prompt,ids,roles,msg,finish,extent=ht.reconstruct(renderer,req,raw,p)
        self.assertEqual((len(prompt),len(ids),roles.count("gen"),roles.count("ctx"),finish),
                         (374,136,133,3,"stop"))
        self.assertEqual(extent["provider_accounted_native_prefix_tokens"],135)
        self.assertEqual(extent["raw_visible_reasoning_tokens"],95)
        self.assertEqual(extent["raw_visible_content_tokens"],38)
        self.assertEqual(extent["historical_separator"]["token_span"],[135,136])
        self.assertEqual(extent["mode"],ht.STOP_NATIVE_MODE)
        # Receipt is never copied into a new policy/cache or claimed as panel text.


if __name__=="__main__":unittest.main()
