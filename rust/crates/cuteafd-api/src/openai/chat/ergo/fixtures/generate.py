"""Prompt bytes from the actual pinned Ergo template, via HF's Jinja2 semantics.

Run with Python/Jinja2 and pass the official BF16 or MXFP4 snapshot directory.
Only metadata is read; no model weights or synthetic fidelity data.
"""
import hashlib
import json
import sys
from pathlib import Path
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

root = Path(sys.argv[1])
path = root / "chat_template.jinja"
digest = hashlib.sha256(path.read_bytes()).hexdigest()
assert digest == "e97f1384e4a5379843a16a329a5eb049e1ee51d4018525bd96685cfe389e871a"
env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                    extensions=["jinja2.ext.loopcontrols"])
def raise_exception(text):
    raise ValueError(text)
env.globals["raise_exception"] = raise_exception
env.filters["tojson"] = lambda value, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
    value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
template = env.from_string(path.read_text())
tool = {"type":"function", "function":{"name":"lookup","description":"Search Ω", "parameters":{
    "properties":{"query":{"type":"string"},"count":{"type":"integer"}}, "required":["query"],
    "additionalProperties":False}}}
tool2 = {"type":"function","function":{"name":"refresh","parameters":{"type":"object"}}}
user = {"role":"user","content":"你好, café 🌱"}
history = [{"role":"system","content":"System instruction."}, {"role":"user","content":"Look up two things."},
    {"role":"assistant","reasoning_content":"Plan. ", "content":"Checking ",
     "tool_calls":[{"id":"call_a","type":"function","function":{"name":"lookup","arguments":"{\"query\": \"a\", \"count\": 2}"}},
                    {"id":"call_b","type":"function","function":{"name":"refresh","arguments":{}}}]},
    {"role":"tool","tool_call_id":"call_b","content":"second result"},
    {"role":"tool","tool_call_id":"call_a","content":"first result"},
    {"role":"user","content":[{"type":"text","text":"Now "},{"type":"text","text":"answer."}]}]
cases = [
    ("default_on",[user],[],True),
    ("default_off",[user],[],False),
    ("developer",[{"role":"developer","content":"Rules."},user,{"role":"system","content":"Late."}],[],True),
    ("tools_default",[user],[tool,tool2],False),
    ("tools_history",history,[tool,tool2],True),
    ("literal_examples",[{"role":"user","content":"Explain <ctrl0> and <ctrl100>."}],[tool],False),
]
tokenizer_path = root / "tokenizer.json"
tokenizer_digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
assert tokenizer_digest == "c93b11a3d64e1cd925d2264178fce1741f31bf44d20ee1f2259ea2bdd01f8282"
tokenizer = Tokenizer.from_file(str(tokenizer_path))
out = []
for name, messages, tools, thinking in cases:
    body = {"messages":messages, "tools":tools}
    prompt = template.render(messages=messages, tools=tools, add_generation_prompt=True, enable_thinking=thinking)
    case = {"name":name,"body":body,"thinking":thinking,"prompt":prompt}
    # Raw added-token encoding is valid for the non-literal cases; API literal
    # examples intentionally bypass the special matcher and are qualified separately.
    if name != "literal_examples":
        case["ids"] = tokenizer.encode(prompt, add_special_tokens=False).ids
    out.append(case)
Path(__file__).with_name("goldens.json").write_text(json.dumps({
    "source": "Amazon-FMR/Ergo-bf16@f47e685ec4b5095a0880e05cc514a4026859f9ed",
    "template_sha256":digest,"tokenizer_sha256":tokenizer_digest,"cases":out}, ensure_ascii=False, indent=2)+"\n")
