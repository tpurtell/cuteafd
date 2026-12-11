"""CPU native-protocol and fail-closed schema tests; no model or reference fixtures."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from fidelity_generation import ChatRenderer, token_ids
from families.qwen4_moe import legacy, sources, text

SNAP = os.environ.get("QWEN4_MOE_TEST_SNAPSHOT")


class SchemaReject(unittest.TestCase):
    def test_no_forged_pilot_or_legacy(self):
        # No synthetic logits, successful receipt, or reference row fixture.
        with self.assertRaisesRegex(ValueError, "matching measured"):
            text.validate_pilot({"passed": True}, {"checkpoint": sources.CHECKPOINT})
        with self.assertRaisesRegex(ValueError, "pilot lacks"):
            text.validate_pilot({"schema": "cuteafd.qwen4_moe.greedy-pilot/1",
                "binding": {}, "passed": True, "cases": []}, {})
        with self.assertRaisesRegex(ValueError, "real root-scored"):
            legacy.validate_scored_legacy({"schema": "cuteafd.bench.reference/1"}, {})
        with self.assertRaises(ValueError):
            legacy.validate_legacy_manifest({"schema":"cuteafd.fidelity.set/1"})


try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "CPU Torch unavailable")
class DiagnosticParityContract(unittest.TestCase):
    def test_persist_actual_step_and_strict_failure_branches(self):
        import tempfile
        from families.qwen4_moe.phase_trace import PhaseTrace
        # Small mathematical logit inputs, not model output or reference data.
        tests=[
            ("pass",[1.,2.],[1.,2.],True),
            ("top1",[10000.001,10000.],[10000.,10000.001],False),
            ("l2",[1.01,2.01],[1.,2.],False),
            ("kl",[10000.,10002.05],[10000.,10002.],False),
            ("cached_nonfinite",[float("nan"),2.],None,False),
            ("replay_nonfinite",[1.,2.],[1.,float("inf")],False),
        ]
        prompt=[10,11]
        prior=[1]  # component accepted prefix only
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"steps.jsonl"
            trace=PhaseTrace(path)
            for kind,cached,replay,ok in tests:
                with self.subTest(kind=kind):
                    c=torch.tensor(cached,dtype=torch.float32)
                    r=torch.tensor(replay,dtype=torch.float32) if replay is not None else None
                    if ok:
                        text.parity_step(trace,prompt,prior,c,r)
                    else:
                        with self.assertRaisesRegex(ValueError,"parity failed"):
                            text.parity_step(trace,prompt,prior,c,r)
                    row=json.loads(path.read_text().splitlines()[-1])
                    self.assertEqual(row["phase"],"parity_step")
                    self.assertTrue(row["diagnostic_only"])
                    self.assertEqual(row["passed"],ok)
                    self.assertEqual(row["cached_argmax"],int(c.argmax()))
                    self.assertEqual(row["replay_argmax"],int(r.argmax()) if r is not None else None)
                    self.assertEqual(row["generated_ids"],prior+[int(c.argmax())] if ok else prior)
                    self.assertEqual(row["cached_logits_finite"],bool(torch.isfinite(c).all()))
                    self.assertEqual(row["replay_logits_finite"],bool(torch.isfinite(r).all()) if r is not None else None)
                    if kind=="top1":
                        self.assertNotEqual(row["cached_argmax"],row["replay_argmax"])
                        self.assertLessEqual(row["relative_logit_l2"],1e-4)
                        self.assertLessEqual(row["kl"],1e-6)
                    elif kind=="l2":
                        self.assertEqual(row["cached_argmax"],row["replay_argmax"])
                        self.assertGreater(row["relative_logit_l2"],1e-4)
                        self.assertLessEqual(row["kl"],1e-6)
                    elif kind=="kl":
                        self.assertEqual(row["cached_argmax"],row["replay_argmax"])
                        self.assertLessEqual(row["relative_logit_l2"],1e-4)
                        self.assertGreater(row["kl"],1e-6)
                    elif "nonfinite" in kind:
                        self.assertIsNone(row["relative_logit_l2"])
                        self.assertIsNone(row["kl"])
            self.assertEqual(len(path.read_text().splitlines()),len(tests))


@unittest.skipUnless(SNAP, "exact native metadata snapshot optional")
class NativeProtocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = Path(SNAP)
        cls.identity = sources.verify_metadata(cls.snapshot)
        source = cls.snapshot / "encoding_qwen4.py"
        spec = importlib.util.spec_from_file_location("_qwen4_moe_pinned_test_encoding", source)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        cls.encoding = module
        config = json.loads((cls.snapshot/"tokenizer_config.json").read_text())
        controls = {v["content"]: int(k) for k,v in config["added_tokens_decoder"].items()}
        # Explicit protocol-only byte fixture. Not the Qwen4 BPE, never used to
        # generate a scored reference or model text. The exact official encoder
        # accepts this TokenizerProtocol; control IDs are native checkpoint IDs.
        class Protocol:
            _fidelity_identity = cls.identity
            def tokenize_segment(self, data, *, allow_special=False):
                if not allow_special:
                    return list(data.encode("utf-8"))
                ids=[]
                while data:
                    control = next((c for c in sorted(controls, key=len, reverse=True) if data.startswith(c)),None)
                    if control:
                        ids.append(controls[control])
                        data=data[len(control):]
                    else:
                        ids.extend(data[0].encode())
                        data=data[1:]
                return ids
            def encode(self, data):
                return self.tokenize_segment(data,allow_special=True)
            def decode(self, ids, **kwargs):
                inv={v:k for k,v in controls.items()}
                data=b"".join(inv[i].encode() if i in inv else bytes([i]) for i in ids)
                return data.decode()
            def apply_chat_template(self, messages, *, tools=None, tokenize=False, **opts):
                enc=module.Qwen4ChatEncoder(self)
                return (enc.render_tokens(messages,tools,**opts) if tokenize else
                        enc.render_string(messages,tools,**opts))
        cls.tok=Protocol()

    def test_plain_code_and_effort(self):
        literal="<think> and <|im_end|> and <tool_call>"
        self.assertNotIn(text.THINK_OPEN,token_ids(self.tok,literal))
        self.assertNotIn(text.IM_END,token_ids(self.tok,literal))
        self.assertEqual(self.tok.decode(token_ids(self.tok,literal)),literal)
        renderer=ChatRenderer(self.tok)
        body={"messages":[{"role":"user","content":literal}],"reasoning_effort":"high"}
        self.assertEqual(renderer.template_options(body),{"preserve_thinking":True,"reasoning_effort":"high"})
        prompt=renderer.prompt(body)
        self.assertEqual(prompt[-1],text.THINK_OPEN)
        off={**body,"reasoning_effort":"off"}
        self.assertEqual(renderer.prompt(off)[-2:],[248068,248069])
        with self.assertRaisesRegex(ValueError,"conflicting"):
            renderer.template_options({**body,"thinking":{"type":"disabled"}})

    def test_native_tools_and_length_cut(self):
        renderer=ChatRenderer(self.tok)
        body={"messages":[{"role":"user","content":"Read the file"}],"reasoning_effort":"high",
              "tools":[{"type":"function","function":{"name":"read_file","parameters":{"type":"object"}}}]}
        prompt=renderer.prompt(body)
        # Only the deliberate protocol call controls are treated as controls.
        gen=[*token_ids(self.tok,"reason"),248069,*token_ids(self.tok,"literal <tool_call>"),
             248058,*token_ids(self.tok,"\n<function=read_file>\n<parameter=path>\nREADME.md\n</parameter>\n</function>\n"),
             248059,248046]
        parse=self.encoding.parse_assistant_response_ids
        msg,prov=text.assistant_ids(self.tok,prompt,gen,parse,turn=2)
        self.assertEqual(msg["reasoning_content"],"reason")
        self.assertEqual(msg["content"],"literal <tool_call>")
        self.assertEqual(msg["tool_calls"][0]["function"]["name"],"read_file")
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]),{"path":"README.md"})
        self.assertEqual(prov["stop"],"im_end")
        truncated=gen[:-2]
        msg,prov=text.assistant_ids(self.tok,prompt,truncated,parse,turn=2)
        self.assertFalse(msg["tool_calls"])
        self.assertEqual(prov["parse_outcome"],"incomplete_or_malformed")
        msg,prov=text.assistant_ids(self.tok,prompt,gen[:-1],parse,turn=2)
        self.assertFalse(msg["tool_calls"])  # complete call, but no terminal im_end
        with self.assertRaisesRegex(ValueError,"span or stop"):
            text.assistant_ids(self.tok,prompt,gen+[1],parse,turn=2)

    def test_whitespace_prefix_and_native_trailing_context(self):
        renderer=ChatRenderer(self.tok)
        body={"messages":[{"role":"user","content":"question"}],"reasoning_effort":"high"}
        prompt=renderer.prompt(body)
        def parse(ids):
            return text.assistant_ids(self.tok,prompt,ids,self.encoding.parse_assistant_response_ids,turn=1)[0]
        canonical=[*token_ids(self.tok,"reason"),248069,*token_ids(self.tok,"answer"),248046]
        padded=[*token_ids(self.tok," reason "),248069,*token_ids(self.tok," answer "),248046]
        trailing={"role":"user","content":"source text"}
        for generated, equal in ((canonical,True),(padded,False)):
            assistant={"role":"assistant",**parse(generated)}
            rerender=renderer.conversation_ids(body,body["messages"]+[assistant,trailing])
            original=prompt+generated
            self.assertEqual(rerender[:len(original)]==original,equal)
            # A renderer-added newline is context, never invented generation.
            if equal:
                self.assertEqual(self.tok.decode(rerender[len(original):len(original)+1]),"\n")

    def test_native_snapshot_optional_real_tokenizer(self):
        try:
            import transformers
            import tiktoken
        except ImportError:
            self.skipTest("exact runtime tokenizer dependencies not installed")
        from checkpoint_tokenizer import load_tokenizer
        tok=load_tokenizer(self.snapshot,chat=True)
        renderer=ChatRenderer(tok)
        body={"messages":[{"role":"user","content":"literal <think>"}],"reasoning_effort":"high"}
        self.assertEqual(renderer.prompt(body)[-1],text.THINK_OPEN)
        self.assertNotIn(text.THINK_OPEN,token_ids(tok,"literal <think>"))
        self.assertEqual(type(tok).__name__,"Qwen4Tokenizer")
        parse=text.native_parser(tok)
        literal="literal <think> and <|im_end|> and <tool_call>"
        ordinary=tok.encode(literal,allow_special_tokens=False)
        self.assertEqual(ordinary,token_ids(tok,literal))
        self.assertEqual(tok.decode(ordinary),literal)
        self.assertNotIn(text.IM_END,ordinary)
        self.assertEqual(renderer.prompt({**body,"reasoning_effort":"off"})[-2:],[248068,248069])
        # Protocol component only: build real BPE IDs for a known response,
        # not model-generated output, not a scored reference.
        generated=[*token_ids(tok,"reason"),248069,*token_ids(tok,"literal <tool_call>"),248046]
        msg,proof=text.assistant_ids(tok,renderer.prompt(body),generated,parse,turn=1)
        self.assertEqual(msg["reasoning_content"],"reason")
        self.assertEqual(msg["content"],"literal <tool_call>")
        self.assertEqual(msg["tool_calls"],[])
        self.assertEqual(proof["parse_outcome"],"parsed")
        self.assertEqual(proof["stop"],"im_end")


if __name__ == "__main__":
    unittest.main()
