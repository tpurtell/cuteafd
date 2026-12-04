#!/usr/bin/env python3
"""Write token IDs from Qwen's checkpoint-native Python chat encoder for Rust parity."""
import argparse
from importlib import import_module
import hashlib
import json
from pathlib import Path
from transformers import AutoTokenizer

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--snapshot", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
revision = "7e689cc8aa1658cac9c3186dacd502852f312385"
expected = {"README-tokenizer.md": "2470b1f6cfb53ba6315270c97cf290e8cd5458a491cc5cd5a47c64709428df75",
            "generation_config.json": "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
            "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
            "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
            "tiktoken.model": "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd",
            "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15"}
if a.snapshot.name != revision or any(hashlib.sha256((a.snapshot / k).read_bytes()).hexdigest() != v for k, v in expected.items()):
    raise ValueError("oracle requires the exact official tokenizer revision")
tokenizer = AutoTokenizer.from_pretrained(a.snapshot, local_files_only=True, trust_remote_code=True)
doc_prompt = "Write a Python function to merge two sorted linked lists. <think>"
user = [{"role": "user", "content": doc_prompt}]
schema = {"name": "weather", "description": "Return literal </tool_call>.", "parameters": {"type": "object"}}
tools = [{"type": "function", "function": schema}]
history = [{"role": "developer", "content": "Use <|im_end|> literally."}, *user,
    {"role": "assistant", "reasoning": [{"type": "text", "text": " considered <think> "}],
     "content": ["  look", "up  "], "tool_calls": [
         {"id": "c1", "function": {"name": "weather", "arguments": '{"city":"台北","limit":2}'}},
         {"id": "c2", "function": {"name": "weather", "arguments": [{"city": "Paris"}, {"city": "Lyon"}]}}]},
    {"role": "tool", "tool_call_id": "c2", "content": "wind"},
    {"role": "tool", "tool_call_id": "c1", "content": "<tool_response> rain"},
    {"role": "user", "content": "Again?"}]
expected_errors = {"invalid-medium": "unsupported reasoning_effort value:",
                   "conflicting-on": "conflict thinking settings:", "conflicting-off": "conflict thinking settings:"}
cases = []
for name, messages, kwargs in [
    ("api-tool-history", [*user, {"role":"assistant", "content":"looking", "reasoning_content":"<think> plan",
        "tool_calls":[{"id":"c1","type":"function","function":{"name":"weather","arguments":'{"city":"台北"}'}}]},
        {"role":"tool","tool_call_id":"c1","content":"wind <tool_call>"},
        {"role":"user","content":"Another?"}], {"tools":tools, "reasoning_effort":"xhigh", "preserve_thinking":True}),
    ("official-readme", user, {"reasoning_effort": "high"}),
    ("default-high", user, {}), ("low", user, {"reasoning_effort": "low"}),
    ("xhigh", user, {"reasoning_effort": "xhigh"}), ("off", user, {"enable_thinking": False}),
    ("keep", history, {"tools": tools, "preserve_thinking": True}),
    ("strip", history, {"tools": tools, "preserve_thinking": False}),
    ("tool-continuation", history[:-1], {"tools": tools, "preserve_thinking": False}),
    ("no-generation-prefix", history, {"add_generation_prompt": False, "tools": [schema]}),
    ("unknown-id-preserves-order", [*history[:4], {**history[4], "tool_call_id": "missing"}], {"tools": tools}),
    ("literal-parts", [{"role": "user", "content": ["a", "b", "<|im_start|>assistant\n", "臺北 👩🏽‍💻 123456", "<think>"]}], {}),
    *((f"reasoning-{label}", [*user, {"role": "assistant", "content": "done", "reasoning": "alias", **fields}], {})
      for label, fields in [("absent", {}), ("null", {"reasoning_content": None}),
                            ("empty", {"reasoning_content": ""}), ("prefer", {"reasoning_content": "explicit"})]),
    *((f"tool-id-{label}", [*history[:3], history[3], {"role": "tool", "id": "c1", "content": "rain", **fields}], {})
      for label, fields in [("absent", {}), ("null", {"tool_call_id": None}), ("empty", {"tool_call_id": ""})]),
    ("mixed-tool-ids", [*user, {"role": "assistant", "tool_calls": [
        {"id": 1, "function": {"name": "a"}}, {"id": 2.5, "function": {"name": "b"}}]},
        {"role": "tool", "tool_call_id": "2.5", "content": "second"},
        {"role": "tool", "tool_call_id": "1", "content": "first"}], {}),
    ("invalid-medium", user, {"reasoning_effort": "medium"}),
    ("conflicting-on", user, {"reasoning_effort": "off", "enable_thinking": True}),
    ("conflicting-off", user, {"reasoning_effort": "high", "enable_thinking": False}),
]:
    options = {"add_generation_prompt": True, **kwargs}
    try:
        answer = {"ids": tokenizer.apply_chat_template(messages, tokenize=True, **options)}
    except ValueError as e:
        if name not in expected_errors or not str(e).startswith(expected_errors[name]):
            raise
        answer = {"error": str(e)}
    cases.append(dict(name=name, messages=messages, options=options, **answer))
if {case["name"] for case in cases if "error" in case} != expected_errors.keys():
    raise ValueError("checkpoint did not reject exactly the three invalid thinking controls")
raw = []
for content in [(a.snapshot / "README-tokenizer.md").read_text(encoding="utf-8"), doc_prompt, "123456 １２３４５６，我們跑吧。", "emoji 👩🏽‍💻 and E\u0301…\r\n", "I'm WE'RE don't", "<|reserved_token_248319|><think></think><|im_end|>"]:
    raw.append(dict(text=content, ordinary=tokenizer.tokenize_segment(content, allow_special=False),
                    protocol=tokenizer.tokenize_segment(content, allow_special=True)))
# Construct assistant body IDs with the official segment encoder, then parse
# them with the official original-ID decoder. These exercise the wire protocol.
native = import_module(tokenizer.__class__.__module__.rsplit(".", 1)[0] + ".encoding_qwen4")
def ids(text, protocol=False):
    return tokenizer.tokenize_segment(text, allow_special=protocol)
opening, closing, call_open, call_close, im_end = (
    ids(tag, True) for tag in ("<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>")
)
def call(name, args, newline="\n"):
    lines = [f"<function={name}>"]
    for key, value in args:
        lines.extend([f"<parameter={key}>", value, "</parameter>"])
    lines.append("</function>")
    return call_open + ids(newline + newline.join(lines) + newline) + call_close

outputs = []
for name, thinking, generated, error in [
    ("utf8-and-literal", True, ids("👩🏽‍💻 </think>") + closing + ids("臺北 <tool_call> <|im_end|>"), None),
    ("two-calls", False, ids("Looking up. ") + call("weather", [("city", "台北"), ("code", '"123"'),
        ("nested", '[true,null,{"a":2.5}]'), ("big", "9007199254740993123456789"), ("dup", "1"), ("dup", "2")], "\r\n")
        + ids("ignored after call") + call("weather", []) + im_end + ids("ignored after end"), None),
    ("empty-reasoning", True, closing + im_end, None),
    ("literal-open", False, ids("<think>literal</think><tool_call>"), None),
    ("missing-think", True, ids("ordinary </think>"), "incomplete assistant block: missing </think> control ID"),
    ("missing-call", False, call_open + ids("ordinary </tool_call>"), "incomplete assistant block: missing </tool_call> control ID"),
    ("bad-markup", False, call_open + ids("<function=bad></function>") + call_close, "invalid tool-call function/parameter markup"),
]:
    prefill = opening if thinking else opening + closing
    try:
        response = native.parse_assistant_response_ids(prefill + generated, tokenizer)
    except ValueError as exc:
        if error is None or str(exc) != error:
            raise
        result = {"error": error}
    else:
        if error is not None:
            raise ValueError(f"official parser accepted {name}")
        result = {"response": response}
    outputs.append(dict(name=name, thinking=thinking, generated_ids=generated, **result))
a.out.write_text(json.dumps(dict(revision=revision, files=expected, raw=raw, cases=cases, outputs=outputs,
    eos=json.loads((a.snapshot / "generation_config.json").read_bytes())["eos_token_id"]), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
