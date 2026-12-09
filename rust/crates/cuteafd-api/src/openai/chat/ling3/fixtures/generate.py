#!/usr/bin/env python3
"""CPU-only golden prompt generation against the pinned official standalone Jinja."""
import argparse
import hashlib
import json
from pathlib import Path
from jinja2 import __version__ as jinja_version
from jinja2.sandbox import ImmutableSandboxedEnvironment

REVISION = "e3042e5f03c61d012b1574a0956bb03b16f464fc"
FILES = {
    "chat_template.jinja": "3f0d3cb22b37ffe44b03317f1124d531386f9983a5c7ef41f127f314596d78b5",
    "generation_config.json": "cb4256a3513dc362a0c36a454fe20f716873cf462adcd5ac394f43aec165c395",
    "tokenizer.json": "e4089d45b9ad65634649f4d15733bd7c50cff78b8e2b42dbc150f2d60bebe050",
    "tokenizer_config.json": "3d602f0df2c84027494469b21fbed457b9427729d2da1e2baaf170ee74a66f0b",
    "config.json": "89928926dad988661c68cb24cf4b5e4e5090fc00ca11449d76afa6892e4d62cf",
}
tools = [{"type": "function", "function": {
    "name": "lookup", "description": "Find a location.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "limit": {"type": "integer"},
        "exact": {"type": "boolean"}, "tags": {"type": "array"}
    }},
}}]
user = {"role": "user", "content": "你好, world"}
history = [user, {"role": "assistant", "content": "First answer", "reasoning_content": "First plan"},
           {"role": "user", "content": "Follow up"}]
tool_history = [
    user, {"role": "assistant", "content": None, "reasoning_content": "Find details.",
           "tool_calls": [{"id": "call1", "type": "function", "function": {
               "name": "lookup", "arguments": {"query": "中文 \"raw\"", "limit": 2, "exact": True, "tags": ["x", "y"]}}}]},
    {"role": "tool", "content": "Result one", "tool_call_id": "call1"},
    {"role": "tool", "content": "Result two", "tool_call_id": "call2"}
]
CASES = [
    ("default", [user], {}, []),
    ("thinking_off", [user], {"enable_thinking": False}, []),
    ("existing_instruction", [{"role": "system", "content": "Be concise. detailed thinking off"}, user],
     {"enable_thinking": False}, []),
    ("two_systems", [{"role": "system", "content": "Initial."}, user,
                     {"role": "system", "content": "New."}, user], {}, []),
    ("history_default", history, {}, []),
    ("history_drop", history, {"preserve_thinking": False}, []),
    ("history_inline", [user, {"role": "assistant", "content": "<think>plan</think>answer"}, user], {}, []),
    ("tools", [user], {}, tools),
    ("tool_history", tool_history, {"preserve_thinking": False}, tools),
    ("images", [{"role": "user", "content": [{"type": "text", "text": "Compare"},
                                             {"type": "image"}, {"type": "image"}]}],
     {"add_vision_id": True}, []),
]

def main():
    args = argparse.ArgumentParser()
    args.add_argument("snapshot", type=Path)
    args.add_argument("output", type=Path)
    args = args.parse_args()
    assert args.snapshot.name == REVISION
    for name, digest in FILES.items():
        assert hashlib.sha256((args.snapshot / name).read_bytes()).hexdigest() == digest, name
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=["jinja2.ext.loopcontrols"])
    env.filters["tojson"] = lambda value, **kw: json.dumps(value, **{"ensure_ascii": False, **kw})
    def fail(message):
        raise ValueError(message)
    env.globals["raise_exception"] = fail
    template = env.from_string((args.snapshot / "chat_template.jinja").read_text())
    cases = []
    for name, messages, kwargs, declared in CASES:
        context = {"messages": messages, "tools": declared, "add_generation_prompt": True, **kwargs}
        cases.append({"name": name, "messages": messages, "kwargs": kwargs, "tools": declared,
                      "prompt": template.render(**context)})
    added = {t["content"]: {"id": t["id"], "special": t["special"]}
             for t in json.loads((args.snapshot / "tokenizer.json").read_text())["added_tokens"]}
    required = ["<|startoftext|>", "<|endoftext|>", "<|role_end|>", "<role>", "</role>",
                "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
                "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"]
    result = {"snapshot": REVISION, "files": FILES, "jinja2": jinja_version,
              "generation": json.loads((args.snapshot / "generation_config.json").read_text()),
              "markers": {name: added[name] for name in required}, "cases": cases}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
if __name__ == "__main__":
    main()
