"""Always-run /5 protocol E2E, not numerical reference fixtures.

All provider responses are mock transport bytes, all token IDs are an abstract
native-protocol codec, and no model or real credential is involved.  The actual
capture, receipt reconstruction, audit, builder, seal and qualification
validators run without replacement.  Only the tokenizer/metadata IO and the
deterministic recipe-plan producer are test seams; the latter is separately
covered by the real pinned-plan gate.
"""
import copy
import functools
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from test_qwen4_moe_wire_free_hosted import generic, policy, response, ht, q, sources
from test_qwen4_moe_hosted_text import policy as old_policy
from families.qwen4_moe import legacy, wire_free_recipe as recipe
from fidelity_windows import bucket, set_hash
from fidelity_split import standard_half

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("wire_free_e2e_builder", ROOT/"scripts/bench/fidelity-set.py")
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


class NativeProtocolStub:
    """Abstract one-code-point codec and checkpoint-style segment boundary API.

    Special IDs are intentionally in the admissible vocabulary extent.  This is
    an interface test, not evidence about the real tokenizer or any model.
    """
    module = "_wire_free_e2e_native_protocol"

    def __init__(self, *, edge=False):
        native = ModuleType(self.module)
        native.THINK_C = "<think-close>"
        native.IM_END = "<turn-end>"
        special = {native.THINK_C: 248001, native.IM_END: 248002}
        reverse = {v:k for k,v in special.items()}
        self.native = native

        def seg(text, tag, special=False, trainable=False):
            return SimpleNamespace(text=text, tag=tag, allow_special=special, trainable=trainable)

        def opening(messages):
            wid = messages[0]["content"]
            if wid.startswith("a"):
                i = int(wid[1:])
                n = (1536 if edge and i == 0 else 1024) if i < 8 else 4096 if i < 20 else 10240
            elif wid.startswith("b"):
                n = 10240
            elif wid.startswith("d") and int(wid[1:]) % 3 == 2:
                n = 2300
            else:
                n = 1024
            return (wid + " ") * (n//(len(wid)+1)) + "p" * (n%(len(wid)+1))

        class Tokenizer:
            _fidelity_identity = {"tokenizer_files":{"encoding_qwen4.py":"protocol-only",
                                                      "tokenization_qwen4.py":"protocol-only"}}

            @functools.lru_cache(maxsize=512)
            def tokenize_segment(self, text, *, allow_special=False):
                if allow_special and text in special:
                    return [special[text]]
                if allow_special and any(k in text for k in special):
                    raise AssertionError("test fixture does not contain literal native controls")
                return list(map(ord, text))

            def decode(self, ids, *, skip_special_tokens=False):
                return "".join(reverse[i] if i in reverse else chr(i) for i in ids)

        class Qwen4ChatEncoder:
            def __init__(self, tok):
                self.tok = tok

            def encode(self, messages, **kwargs):
                m = messages[-1]
                parts = [seg(opening(messages), "prompt")]
                if m["role"] != "assistant":
                    return parts
                r, c = m.get("reasoning_content", "").strip(), m.get("content", "").strip()
                if r:
                    parts.append(seg(r, "asst/think", trainable=True))
                parts.append(seg(native.THINK_C, "asst/think", True, True))
                if c:
                    parts.append(seg(c, "asst/content", trainable=True))
                return parts + [seg(native.IM_END, "asst/role", True, True),
                                seg("\n", "asst/role", True, False)]

        Tokenizer.__module__ = Qwen4ChatEncoder.__module__ = self.module
        self.tokenizer = Tokenizer()
        native.Qwen4ChatEncoder = Qwen4ChatEncoder
        self.encoder = Qwen4ChatEncoder(self.tokenizer)
        self.identity = {"template_kwargs":{"preserve_thinking":True}}
        self.opening = opening

    def prompt(self, request):
        return self.tokenizer.tokenize_segment(self.opening(request["messages"]))

    def template_options(self, request):
        return {}

    def completion(self, request, message):
        parts = self.encoder.encode(request["messages"]+[message])[1:]
        return [i for s in parts for i in self.tokenizer.tokenize_segment(s.text, allow_special=s.allow_special)]

    def conversation_ids(self, request, messages):
        prefix = self.prompt(request) + self.completion(request, messages[-2])
        # Two short stops exercise both exact native continuation and source
        # text fallback, using the real padding_tail implementation.
        if request["messages"][0]["content"] == "a01":
            prefix = prefix[1:]
        return prefix + self.tokenizer.tokenize_segment(messages[-1]["content"])


class ProtocolPanel:
    def __init__(self, root, *, short_all=False, edge=False, semantic_red=False):
        self.root = root
        self.renderer = NativeProtocolStub(edge=edge)
        r = self.renderer
        bodies = [generic(wid) for wid in ht.WIRE_FREE_IDS]
        cases = []
        p = policy()
        for wid, body in zip(ht.WIRE_FREE_IDS, bodies):
            req = ht.resolved_request(body,p)
            ids = r.prompt(req)
            cases.append({"id":wid,"body_sha256":ht.digest(body),
                          "ordered_request_sha256":ht.sha(ht.public_wire(req)),
                          "native_prompt_ids_sha256":ht.digest(ids),"native_prompt_tokens":len(ids),
                          "bucket":bucket(len(ids))})
        fix = ht.wire_free_fixture_identity()
        manifest = {"schema":ht.WIRE_FREE_DEVIATION_SCHEMA,"id":ht.WIRE_FREE_RECIPE,
                    "fixture_inventory_sha256":fix["inventory_sha256"],
                    "fixture_adapter_sha256":fix["adapter_sha256"],
                    "native_tokenizer_sha256":q.IDENTITY["tokenizer_sha256"],"cases":cases}
        self.p = p = policy(ht.digest(manifest))
        self.plan = {"manifest":manifest, "bodies":bodies}
        self.manifest = manifest
        key = root/"protocol-mock-key"
        key.write_text("protocol-only-key")
        key.chmod(0o600)
        client = ht.HostedClient(r,root/"cache",identity=q.IDENTITY,policy=p,key_file=key,live=True)
        self.calls = []

        def transport(req):
            request = ht.unique_json(req.data)
            wid = request["messages"][0]["content"]
            self.calls.append(ht.sha(req.data))
            reasoning, content, finish = "r"*1024, "", "length"
            if short_all or wid in ("a00","a01","d00","d01","d03"):
                if not (edge and wid == "a00"):
                    reasoning, content, finish = "r"*95, "visible protocol text", "stop"
            if not short_all:
                if wid == "a02":
                    reasoning, content = "r"*500, "c"*523
                elif wid == "a03":
                    reasoning = "r"*1021 + " \n "
                elif wid == "d00":
                    content = '{"fixture":1}'
                elif wid == "d01":
                    content = '{"fixture":'
                elif wid == "d03":
                    content = '```json\n{"name":"list_dir","arguments":{"path":"."}}\n```'
            completion = len(reasoning)+len(content)+(2 if finish=="stop" else int(bool(content)))
            if semantic_red and wid == "e08":
                finish = "invalid-semantic-finish"
            raw = response(p,reasoning,content,finish,completion,len(reasoning),
                           prompt=len(r.prompt(request)),identity="protocol-"+wid)
            return io.BytesIO(ht.ordered(raw))

        with patch.dict(sys.modules,{r.module:r.native}), patch.object(client,"transport",side_effect=transport):
            outcome = client.capture_precommitted(manifest,bodies)
        assert outcome["complete"] and self.calls == [c["ordered_request_sha256"] for c in cases]
        self.client = ht.HostedClient(r,client.directory,identity=q.IDENTITY,policy=p)

    def build(self):
        # Unscored anchor only; use public text through protocol codec. The real
        # immutable anchor file/hash admission is tested separately.
        anchor = {"schema":"cuteafd.bench.reference/1","score_from":1,
                  "tokens":self.renderer.tokenizer.tokenize_segment((ROOT/"README.md").read_text()[:513])}
        with patch.dict(sys.modules,{self.renderer.module:self.renderer.native}), \
                patch.object(recipe,"prepare",return_value=self.plan), \
                patch.object(legacy,"validate_hosted_context",return_value=anchor):
            return builder.build_set(family="qwen4_moe",model=sources.CHECKPOINT,checkpoint=sources.CHECKPOINT,
                version="protocol-only"+ht.WIRE_FREE_VERSION_SUFFIX,arm=self.client.identity,
                tokenizer=self.renderer.tokenizer,probe=self.client,recipe="v2",wire_free_plan=self.plan,
                legacy_context={"protocol-only":True},legacy_provenance={"sha256":"protocol-only"})

    def seal(self, panel):
        import checkpoint_tokenizer
        snapshot = self.root/"protocol-tokenizer-io"
        snapshot.mkdir()
        sealed = self.root/"sealed"
        pins = {**q.IDENTITY["tokenizer_files"],"config.json":q.IDENTITY["config_sha256"]}
        test_bytes = {}
        for name, expected in pins.items():
            data = ("protocol-only tokenizer IO: "+name).encode()
            test_bytes[data] = expected
            (snapshot/name).write_bytes(data)
        original_sha = ht.sha
        original_file_sha = sources.sha256
        def byte_sha(data):
            return test_bytes[data] if data in test_bytes else original_sha(data)
        def file_sha(path):
            path = Path(path)
            if path.parent == sealed/"hosted-tokenizer" and path.name in pins:
                return byte_sha(path.read_bytes())
            return original_file_sha(path)
        # Exact metadata IO seam only; every receipt and every evidence hash
        # uses the real hash function. Actual native pin checks remain separate.
        with patch.dict(sys.modules,{self.renderer.module:self.renderer.native}), \
                patch.object(ht,"sha",side_effect=byte_sha), \
                patch.object(sources,"sha256",side_effect=file_sha), \
                patch.object(checkpoint_tokenizer,"tokenizer_identity",
                             return_value={"tokenizer_sha256":q.IDENTITY["tokenizer_sha256"]}), \
                patch.object(checkpoint_tokenizer,"load_tokenizer",return_value=self.renderer.tokenizer), \
                patch.object(ht,"ChatRenderer",return_value=self.renderer):
            self.client.seal(sealed,panel,snapshot)
            evidence = ht.read_json(sealed/"hosted-generation.json")
            return ht.validate_receipts(sealed,panel,self.p,evidence)


class WireFreeE2E(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.fixture = f = ProtocolPanel(Path(cls.tmp.name))
        cls.native = patch.dict(sys.modules,{f.renderer.module:f.renderer.native})
        cls.native.start()
        cls.addClassCleanup(cls.native.stop)
        cls.audit = f.client.audit_captured(f.manifest,f.plan["bodies"])
        cls.records = f.client.records()
        cls.precommit = ht.read_json(f.client.directory/"wire-free-precommit.json")
        cls.capture = ht.read_json(f.client.directory/"wire-free-capture-ledger.json")
        cls.panel = f.build()
        usable,_ = ht.validate_ledger(cls.records,f.p,f.renderer)
        cls.index = {k:(result[0],result[1],result[2],record,raw,result[5])
                     for k,(result,raw,record) in usable.items()}
        cls.used = sorted(cls.index)

    def window(self, panel, wid):
        return next(w for w in panel["windows"] if w["id"] == wid)

    def check_windows(self,panel,index=None):
        return ht.validate_window_receipts(panel,self.fixture.p,self.index if index is None else index,
                                           self.used,renderer=self.fixture.renderer)

    def test_full_capture_build_seal_qualification(self):
        f = self.fixture
        self.assertTrue(self.audit["complete"])
        self.assertTrue(self.audit["qualifies"])
        self.assertTrue(all(r["status"]=="usable" for r in self.audit["rows"]))
        self.assertEqual(len(self.panel["windows"]),64)
        self.assertEqual(f.client.used,set(self.used))
        self.assertEqual(len(f.calls),53)
        self.assertGreaterEqual(min(q.validate_hosted_own_text(self.panel).values()),10000)
        geometry = f.seal(self.panel)
        self.assertEqual((geometry["hosted_receipt_count"],geometry["hosted_used_count"],
                          geometry["hosted_visible_used_count"],geometry["hosted_context_used_count"],
                          geometry["hosted_trimmed_length_used_count"]),(53,53,53,0,1))
        for wid,kind in (("a00","native user turn"),("a01","raw repository text (renderer rewrites the scored turn)")):
            w = self.window(self.panel,wid)
            self.assertEqual(w["provenance"]["trailing_context"],kind)
            self.assertGreater(w["provenance"]["trailing_ctx"],0)
            self.assertTrue(all(x=="ctx" for x in w["roles"][-w["provenance"]["trailing_ctx"]:]))
        for wid,mode in (("a00",ht.STOP_NATIVE_MODE),("a02",ht.MID_CONTENT_MODE),
                         ("a03",ht.NORMALIZED_EXTENT_MODE),("a04","length-reasoning-prefix-local-closure")):
            self.assertEqual(self.window(self.panel,wid)["provenance"]["generation"]["reconstruction_extent"]["mode"],mode)
        for wid,state,fenced in (("d00","valid",False),("d01","invalid-json",False),("d03","valid",True)):
            self.assertEqual(self.window(self.panel,wid)["provenance"]["hosted_json_validity"],
                             {"status":state,"valid":state=="valid","markdown_fenced":fenced})


    def test_journal_guards(self):
        f = self.fixture
        def check(precommit, capture, records):
            ht._validate_wire_free_capture_journal(f.manifest,f.p,f.renderer,precommit,capture,records)
        # W27: same exact request/response, wrong sequence.
        rows = copy.deepcopy(self.records)
        rows[1]["attempt"]["sequence"] = 0
        with self.assertRaisesRegex(ValueError,"requires every ordered actual response"):
            check(self.precommit,self.capture,rows)
        # W28: unchanged precommit except timestamp after actual attempts.
        pre = {**self.precommit,"created_utc":"9999-01-01T00:00:00+00:00"}
        with self.assertRaisesRegex(ValueError,"precommitted ordered body/wire differs"):
            check(pre,self.capture,self.records)
        # W29: journal must equal the independently rederived ledger.
        cap = copy.deepcopy(self.capture)
        cap["rows"][0]["status"] = "tampered"
        with self.assertRaisesRegex(ValueError,"actual complete capture accounting journal differs"):
            check(self.precommit,cap,self.records)
        # W30: coherent altered ledger, but raw metering disagrees.
        rows = copy.deepcopy(self.records)
        rows[0]["accounted"][2] += 1
        cap = copy.deepcopy(self.capture)
        cap["rows"][0]["accounted"][2] += 1
        cap["accounted"][2] += 1
        with self.assertRaisesRegex(ValueError,"capture journal response identity or metering differs"):
            check(self.precommit,cap,rows)

    def test_ledger_requires_exact_53(self):
        # W32: individually valid ordered actual receipts, one missing.
        with self.assertRaisesRegex(ValueError,"requires every scheduled capture"):
            ht.validate_ledger(self.records[:-1],self.fixture.p,self.fixture.renderer)

    def test_window_one_distinct_turn(self):
        # W33: otherwise coherent top-level turn count.
        panel = copy.deepcopy(self.panel)
        p = self.window(panel,"a00")["provenance"]
        p["turns"].append(copy.deepcopy(p["turns"][0]))
        p["scored_end_turn"] = 2
        with self.assertRaisesRegex(ValueError,"requires one distinct precommitted visible turn"):
            self.check_windows(panel)

    def test_window_last512_geometry(self):
        # W34: keep tokens/roles/padding, shift claimed scoring start.
        panel = copy.deepcopy(self.panel)
        w = self.window(panel,"a00")
        w["score_from"] += 1
        w["provenance"]["scored_generated"] = w["roles"][w["score_from"]:].count("gen")
        with self.assertRaisesRegex(ValueError,"last-512 geometry or role mask differs"):
            self.check_windows(panel)

    def test_window_short_A_boundary(self):
        # W35: bucket(2048) is 0-2K, A00 must be strictly below 2048.
        # Inject a disallowed boundary at test-plan seam; real precommit would
        # reject the worst-case score range already.
        with tempfile.TemporaryDirectory() as tmp:
            f = ProtocolPanel(Path(tmp),edge=True)
            with patch.dict(sys.modules,{f.renderer.module:f.renderer.native}):
                panel = f.build()
                self.assertEqual(self.window(panel,"a00")["score_from"],2048)
                usable,_ = ht.validate_ledger(f.client.records(),f.p,f.renderer)
                index = {k:(result[0],result[1],result[2],record,raw,result[5])
                         for k,(result,raw,record) in usable.items()}
                with self.assertRaisesRegex(ValueError,"last-512 geometry or role mask differs"):
                    ht.validate_window_receipts(panel,f.p,index,sorted(index),renderer=f.renderer)

    def test_window_padding_tokens(self):
        # W36: alter only padded suffix, not visible IDs or roles.
        for wid in ("a00","a01"):
            with self.subTest(wid=wid):
                panel = copy.deepcopy(self.panel)
                self.window(panel,wid)["tokens"][-1] += 1
                with self.assertRaisesRegex(ValueError,"exact native window/padding differs"):
                    self.check_windows(panel)

    def test_window_visible_split(self):
        # W37.
        panel = copy.deepcopy(self.panel)
        self.window(panel,"a02")["provenance"]["hosted_visible_split"]["visible_reasoning_tokens"] += 1
        with self.assertRaisesRegex(ValueError,"actual reasoning/content provenance differs"):
            self.check_windows(panel)

    def test_window_D_json_provenance(self):
        # W38: invalid visible JSON allowed, but may not be labelled valid.
        panel = copy.deepcopy(self.panel)
        self.window(panel,"d01")["provenance"]["hosted_json_validity"] = {
            "status":"valid","valid":True,"markdown_fenced":False}
        with self.assertRaisesRegex(ValueError,"D JSON status differs from raw evidence"):
            self.check_windows(panel)

    def test_final_stop_separator_proof(self):
        # W39: forge zero-width historical separator in index and matching
        # provenance. Direct reader backstop, not a claim that actual
        # reconstruction could emit this extent.
        panel = copy.deepcopy(self.panel)
        index = dict(self.index)
        p = self.window(panel,"a00")["provenance"]
        key = p["turns"][0]["request_sha256"]
        *prefix,extent = index[key]
        extent = copy.deepcopy(extent)
        sep = extent["historical_separator"]
        end = sep["token_span"][1]
        sep.update(token_span=[end,end],ids_sha256=ht.digest([]))
        index[key] = (*prefix,extent)
        p["turns"][0]["reconstruction_extent"] = extent
        p["generation"]["reconstruction_extent"] = extent
        with self.assertRaisesRegex(ValueError,"final stop historical separator proof differs"):
            self.check_windows(panel,index)

    def test_complete_window_inventory(self):
        # W40: preserve all used/index entries, omit one window.
        panel = copy.deepcopy(self.panel)
        panel["windows"] = [w for w in panel["windows"] if w["id"]!="e08"]
        with self.assertRaisesRegex(ValueError,"exact complete window inventory differs"):
            self.check_windows(panel)

    def test_window_case_key(self):
        # W41: exact receipt/native case, forged index alias at direct reader
        # boundary cannot stand in for actual wire.
        panel = copy.deepcopy(self.panel)
        index = dict(self.index)
        p = self.window(panel,"a00")["provenance"]
        key = p["turns"][0]["request_sha256"]
        alias = "f"*64
        self.assertNotIn(alias,index)
        index[alias] = index.pop(key)
        p["turns"][0]["request_sha256"] = alias
        p["generation"]["request_sha256"] = alias
        with self.assertRaisesRegex(ValueError,"window actual receipt differs from case"):
            ht.validate_window_receipts(panel,self.fixture.p,index,sorted(index),renderer=self.fixture.renderer)

    def test_qualification_recipe_binding(self):
        # W42: modified metadata with newly calculated set hash.
        panel = copy.deepcopy(self.panel)
        panel["recipe"]["version"]["sha256"] = "f"*64
        panel["set_sha256"] = set_hash(panel)
        with self.assertRaisesRegex(ValueError,"panel recipe/deviation binding differs"):
            q.validate_hosted_own_text(panel)

    def test_qualification_old_cannot_claim_deviation(self):
        # W43: otherwise admitted old identity/recipe with stray /5 marker.
        panel = copy.deepcopy(self.panel)
        p = old_policy()
        arm = {**q.IDENTITY,**ht.policy_identity(p),"text_source":"api","endpoint":ht.ENDPOINT,
               "model_id":p["model_id"],"wire_order":"request","template_kwargs":{"preserve_thinking":True}}
        self.assertTrue(ht.valid_arm(arm))
        panel.update(generation_arm=arm,text_source_declaration=ht.source_declaration(arm),version="protocol-old")
        panel["recipe"]["version"] = builder.recipe_identity("v2")
        panel["set_sha256"] = set_hash(panel)
        with self.assertRaisesRegex(ValueError,"old hosted recipe cannot claim wire-free deviation"):
            q.validate_hosted_own_text(panel)

    def test_qualification_fixed_64_not_even_B_topups(self):
        # W44: old Standard-v2 admits even B topups, /5 exactly 64 only.
        panel = copy.deepcopy(self.panel)
        for i in (12,13):
            extra = copy.deepcopy(self.window(panel,"b00"))
            extra["id"] = f"b{i:02d}"
            panel["windows"].append(extra)
        panel["recipe"]["blocks"]["B"] += 2
        panel["recipe"]["windows"] += 2
        panel["set_sha256"] = set_hash(panel)
        q.validate_panel_layout(panel)
        with self.assertRaisesRegex(ValueError,"complete unmodified 64-window split"):
            q.validate_hosted_own_text(panel)

    def test_builder_rejects_semantic_red_before_replay(self):
        # W45: full actual mock capture, one semantically invalid. Audit
        # written before any receipt used; no retry, topup or replacement.
        with tempfile.TemporaryDirectory() as tmp:
            f = ProtocolPanel(Path(tmp),semantic_red=True)
            with self.assertRaisesRegex(ValueError,"fixed capture audit RED"):
                f.build()
            self.assertFalse(f.client.used)
            audit = ht.read_json(f.client.directory/"wire-free-panel-audit.json")
            self.assertTrue(audit["complete"])
            self.assertFalse(audit["qualifies"])
            self.assertEqual(audit["rows"][-1]["status"],"rejected")
            self.assertEqual(len(f.calls),53)

    def test_builder_generated_floor_no_topup(self):
        # W46: 53 usable short stops, inadequate genuine scored rows.
        with tempfile.TemporaryDirectory() as tmp:
            f = ProtocolPanel(Path(tmp),short_all=True)
            with self.assertRaisesRegex(ValueError,"fixed panel generated row floor RED"):
                f.build()
            self.assertEqual(len(f.client.used),53)
            self.assertEqual(len(f.calls),53)

    def test_builder_replay_order(self):
        # W47: builder expected sequence disagrees with sealed schedule.
        f = self.fixture
        order = recipe.CASE_IDS
        with patch.object(recipe,"CASE_IDS",(order[1],order[0],*order[2:])), patch.object(f.client,"used",set()):
            with self.assertRaisesRegex(ValueError,"wire-free replay order differs from precommit"):
                f.build()
            self.assertFalse(f.client.used)


class WireFreeDirectGuards(unittest.TestCase):
    def test_manifest_case_ids_A_strata_and_unique_wires(self):
        # W01–03: independent of outer policy digest.
        from test_qwen4_moe_wire_free_hosted import WireFreeProtocolTests
        _,_,manifest,_ = WireFreeProtocolTests().capture_fixture()
        for change,why in (
            (lambda m:m["cases"].reverse(),"exact case inventory differs"),
            (lambda m:m["cases"][0].update(bucket="2-8K"),"precommitted A stratum differs"),
            (lambda m:m["cases"][1].update(ordered_request_sha256=m["cases"][0]["ordered_request_sha256"]),
             "precommit repeats request"),
        ):
            bad = copy.deepcopy(manifest)
            change(bad)
            with self.subTest(why=why),self.assertRaisesRegex(ValueError,why):
                ht.validate_deviation_manifest(bad)

    def test_assistant_history_alongside_user(self):
        # W11: distinct from assistant-only (missing user).
        b = generic()
        b["messages"].append({"role":"assistant","content":"protocol previous turn"})
        with self.assertRaisesRegex(ValueError,"previous assistant/tool turns"):
            ht.resolved_request(b,policy())

    def test_conflicting_reasoning_fields(self):
        # W13: empty vs nonempty, so older truthy-fields check doesn't catch.
        from test_qwen4_moe_wire_free_hosted import NativeProtocolStub as Stub
        p = policy()
        req = ht.resolved_request(generic(),p)
        raw = response(p,"r"*1024,"","length",1024,1024)
        raw["choices"][0]["message"].update(reasoning="",reasoning_content="r"*1024)
        stub = Stub()
        with patch.dict(sys.modules,{stub.name:stub.native}):
            with self.assertRaisesRegex(ValueError,"visible reasoning fields differ"):
                ht.reconstruct(stub.renderer("r"*1024,""),req,raw,p)

    def test_mid_content_length_below_max_even_if_prefix_matches(self):
        # W17: actual visible prefix matches 1000, not the 1024 cap.
        from test_qwen4_moe_wire_free_hosted import NativeProtocolStub as Stub
        stub = Stub()
        p = policy()
        req = ht.resolved_request(generic(),p)
        r,c = "r"*500,"c"*499
        raw = response(p,r,c,"length",1000,500)
        with patch.dict(sys.modules,{stub.name:stub.native}):
            with self.assertRaisesRegex(ValueError,"mid-content length exact visible prefix count differs"):
                ht.reconstruct(stub.renderer(r,c),req,raw,p)

    def test_stop_at_exact_max_preserves_nontrainable_separator(self):
        # W20: cap counts trainable prefix, not LF; controls never gen.
        from test_qwen4_moe_wire_free_hosted import NativeProtocolStub as Stub
        stub = Stub()
        p = policy()
        req = ht.resolved_request(generic(),p)
        r,c = "r"*500,"c"*522
        raw = response(p,r,c,"stop",1024,500)
        with patch.dict(sys.modules,{stub.name:stub.native}):
            _,ids,mask,_,_,extent = ht.reconstruct(stub.renderer(r,c),req,raw,p)
        self.assertEqual((len(ids),mask.count("gen"),mask.count("ctx")),(1025,1022,3))
        self.assertEqual(extent["historical_separator"]["token_span"],[1024,1025])
        self.assertEqual(mask[-1],"ctx")

    def test_refusal_even_with_visible_valid_text(self):
        # W51: refusal field alone is disqualifying.
        p = policy()
        raw = response(p,"r"*95,"visible protocol text","stop",118,95)
        raw["choices"][0]["message"]["refusal"] = "protocol refusal"
        with self.assertRaisesRegex(ValueError,"tool envelope or refusal"):
            ht.validate_response(raw,p)


if __name__ == "__main__":
    unittest.main()
