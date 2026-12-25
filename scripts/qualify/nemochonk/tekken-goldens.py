#!/usr/bin/env python3
"""Generate both Preview oracles on CPU and store one identical set of expectations.

Run with mistral-common[image]==2.0.0rc1 (as in Mistral's Preview vLLM fork):
    python3 scripts/qualify/nemochonk/tekken-goldens.py "$HF_HOME"
"""

import argparse
import hashlib
import itertools
import json
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

from jsonschema import Draft7Validator
from mistral_common.exceptions import MistralCommonException
from mistral_common.protocol.instruct.request import (
    ChatCompletionRequest,
    SchemaRenderingMode,
)
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

OUT = Path(__file__).resolve().parents[3] / "rust/crates/cuteafd-api/src/openai/chat/mistral/fixtures/tekken_v15.json"
LOADER = Path(__file__).resolve().parents[3] / "rust/crates/cuteafd-loader-io/src/tokenizer/tekken_v15_prefix.json"
REVS = {
    "Nano-95B-A7B": "734979ee6f2e51b194a223139ce58b00f7a6dde2",
    "Flash-422B-A24B": "418b84aa0a1f4c912fe220f544f515a44b259389",
}


def msg(role, content, **kw):
    return dict(role=role, content=content, **kw)


def seated(messages):
    """The order this checkpoint takes: an empty user turn before a system message after an answer or a tool result."""
    out = []
    for message in messages:
        if message["role"] == "system" and out and out[-1]["role"] in ("assistant", "tool"):
            out.append({"role": "user", "content": ""})
        out.append(message)
    return out


def cases(literal):
    user = msg("user", "Where is the nearest station?")
    system = msg("system", "Reply in French.\n")
    for effort in [None, "low", "high", "max", "none", "medium", "minimal", "nope", "HIGH", "xhigh"]:
        yield (
            effort or "default",
            dict(messages=[user], **({"reasoning_effort": effort} if effort else {})),
            effort in ("none", "medium", "minimal", "nope", "HIGH", "xhigh"),
        )
    yield "kwargs_effort", {"messages": [user], "chat_template_kwargs": {"reasoning_effort": "max"}}, False
    yield "null", {"messages": [user], "reasoning_effort": None}, False
    assistant = msg("assistant", "Hello")
    thinking = msg("assistant", None, reasoning_content="T")
    yield "thinking_then_text", {"messages": [user, thinking, assistant, user]}, False
    yield "text_then_thinking", {"messages": [user, assistant, thinking, user]}, False
    yield "system_after_assistant", {"messages": [user, assistant, system, user]}, False
    yield "short_turn", {"messages": [system]}, False
    yield "adjacent_user", {"messages": [user, user]}, False
    yield "adjacent_assistant", {"messages": [user, assistant, assistant, user]}, False
    yield (
        "chunked_assistant",
        {"messages": [user, msg("assistant", [{"type": "text", "text": "he"}, {"type": "text", "text": "llo"}]), user]},
        False,
    )
    yield ("empty_reasoning", {"messages": [user, msg("assistant", "hello", reasoning_content=""), user]}, False)
    yield ("reasoning_alias", {"messages": [user, msg("assistant", "hello", reasoning="plan"), user]}, False)
    yield (
        "reasoning_conflict",
        {"messages": [user, msg("assistant", "hello", reasoning="hi", reasoning_content="bye"), user]},
        True,
    )
    yield "trailing_assistant", {"messages": [user, assistant]}, True
    yield "developer", {"messages": [msg("developer", "rules"), user]}, False
    yield "system", {"messages": [system, user]}, False
    yield ("history", {"messages": [system, user, msg("assistant", "Gare du Nord."), msg("user", "Et après ?")]}, False)
    yield (
        "literal",
        {"messages": [msg("system", literal), msg("user", literal), msg("assistant", literal), user]},
        False,
    )
    yield ("unicode", {"messages": [msg("user", "\t  é École ٤٢ 1234567\r\n🚴🏾‍♀️ 台北\n\n   ")]}, False)
    yield (
        "think",
        {
            "messages": [
                user,
                msg("assistant", [{"type": "thinking", "thinking": "Plan."}, {"type": "text", "text": "Paris"}]),
                user,
            ]
        },
        False,
    )
    props = {"zone": {"type": "string", "description": "Région 🌍"}, "accessible": {"type": "boolean"}}
    schema = {"type": "object", "properties": props, "required": list(props), "additionalProperties": False}
    tools = [
        {"type": "function", "function": {"name": "station", "description": "Find a station.", "parameters": schema}}
    ]

    def history(ids, text):
        calls = [
            {
                "id": i,
                "type": "function",
                "function": {"name": "station", "arguments": json.dumps({"zone": text, "accessible": True})},
            }
            for i in ids
        ]
        return [
            system,
            user,
            msg("assistant", None, tool_calls=calls),
            *[msg("tool", text, tool_call_id=i) for i in ids],
        ]

    for name, params in [
        ("no_parameters", {}),
        ("null_parameters", {"parameters": None}),
        ("invalid_parameters", {"parameters": "bad"}),
    ]:
        tool = {"type": "function", "function": {"name": "station", **params}}
        yield name, {"messages": [user], "tools": [tool]}, name == "invalid_parameters"
    no_args = history(["abc"], "ok")
    no_args[2]["tool_calls"][0]["function"]["arguments"] = ""
    yield "empty_args", {"messages": no_args, "tools": [{"type": "function", "function": {"name": "station"}}]}, False
    calls = history(["abc"], "ok")
    yield "text_then_call", {"messages": [*calls[:2], assistant, *calls[2:]], "tools": tools}, False
    yield "call_then_text", {"messages": [*calls[:3], assistant, calls[-1]], "tools": tools}, False
    yield "system_after_tool", {"messages": [*calls, system, user], "tools": tools}, False
    parallel = history(["abc", "def"], literal)
    yield "systems_after_parallel_tools", {"messages": [*parallel, system, system], "tools": tools}, False
    yield "partial_results", {"messages": history(["abc", "def"], "ok")[:-1], "tools": tools}, True
    yield "tools", {"messages": [system, user], "tools": tools}, False
    for name, ids, text in [
        ("single", ["Abc123456"], "Île"),
        ("other_id", ["Def123456"], "Île"),
        ("parallel", ["Abc123456", "Def123456"], "Île"),
        ("literal_tool", ["Abc123456"], literal),
        ("short_id", ["bad"], "Île"),
        ("bad_id", ["null"], "Île"),
    ]:
        yield name, {"messages": history(ids, text), "tools": tools}, name == "bad_id"
    reverse = history(["abc", "def"], "Île")
    reverse[-1]["content"] = "second"
    reverse[-2]["content"] = "first"
    reverse[-1], reverse[-2] = reverse[-2], reverse[-1]
    yield "reversed", {"messages": reverse, "tools": tools}, False
    mismatch = history(["Abc123456"], "Île")
    mismatch[-1]["tool_call_id"] = "wrong"
    yield "wrong_id", {"messages": mismatch, "tools": tools}, True
    yield ("duplicate_id", {"messages": history(["Abc123456"] * 2, "Île"), "tools": tools}, True)
    yield (
        "tool_history",
        {"messages": history(["Abc123456"], "Île") + [msg("assistant", "Gare du Nord."), user], "tools": tools},
        False,
    )
    for strict in [True, False]:
        fmt = {"type": "json_schema", "json_schema": {"name": "station", "strict": strict, "schema": schema}}
        yield (
            "schema_strict" if strict else "schema_loose",
            {"messages": [user], "reasoning_effort": "max", "response_format": fmt},
            False,
        )
    yield ("json_object", {"messages": [user], "response_format": {"type": "json_object"}}, False)
    yield ("missing_schema", {"messages": [user], "response_format": {"type": "json_schema"}}, True)
    yield (
        "bad_schema",
        {
            "messages": [user],
            "response_format": {"type": "json_schema", "json_schema": {"name": "bad", "schema": {"type": "invalid"}}},
        },
        True,
    )


def run(file):
    meta = json.loads(file.read_bytes())
    assert meta["config"]["version"] == "v15"
    assert not any(
        (file.parent / name).exists() for name in ("chat_template.jinja", "tokenizer.json", "tokenizer_config.json")
    )
    tokenizer = MistralTokenizer.from_file(file)
    raw = tokenizer.instruct_tokenizer.tokenizer
    controls = {x["token_str"]: raw.get_special_token(x["token_str"]) for x in meta["special_tokens"]}
    assert list(controls.values()) == list(range(1000))
    literal = "".join(x for x in controls if not x.startswith("<SPECIAL_"))

    def encode(s):
        ids = raw.encode(s, bos=False, eos=False)
        assert all(i >= 1000 for i in ids) and raw.decode(ids) == s
        return ids

    plain = [
        {"text": s, "tokens": encode(s)}
        for s in [
            literal,
            "",
            "\x00\u0001\x7f",
            "é é ǅ ǆ ΩΣß Ελληνικά",
            "中文かな🌈👩🏿‍🚀",
            "..//\r\n\r\n\t    ",
            "a" * 255,
            "１２３４５６７８９０ ١٢٣٤٥٦٧",
        ]
        + ["123456789012345"[:i] for i in range(1, 16)]
    ]
    seeds = [
        "\n",
        "\t  ",
        " \r\n",
        "12345678901234",
        "４٢७",
        "fn foo(x: &str)",
        "::{};",
        "👩🏿‍🚀",
        "élève",
        "é",
        "德語",
        "नमस्ते",
        "أهلا",
        "I'm",
        "[INST]",
        "a" * 65,
    ]
    digest = hashlib.sha256()
    for parts in itertools.product(seeds, repeat=3):
        ids = encode("".join(parts))
        for n in (len(ids), *ids):
            digest.update(n.to_bytes(4, "little"))
    results = {}
    for name, request, negative in cases(literal):
        result = results[name] = {"request": request}
        try:
            req = ChatCompletionRequest.from_openai(**{**deepcopy(request), "messages": seated(deepcopy(request["messages"]))})
            tokens = tokenizer.encode_chat_completion(req).tokens
            if name == "partial_results":
                # Test mode allows incomplete histories. Match the vendor server.
                serving = MistralTokenizer.from_file(file, mode=ValidationMode.serving)
                req.model = "NemoChonk"
                serving.encode_chat_completion(req)
        except (ValueError, MistralCommonException) as exc:
            if not negative:
                print(name, flush=True)
                raise
            result["error"] = type(exc).__name__
            continue
        assert not negative, name
        grammar = req.response_format.get_schema(SchemaRenderingMode.grammar) if req.response_format else None
        result.update(tokens=tokens, rendered=tokenizer.decode(tokens, SpecialTokenPolicy.KEEP), grammar=grammar)
        if name in ("single", "parallel", "literal_tool", "short_id", "empty_args"):
            start = tokens.index(9)
            result["assistant_tokens"] = tokens[start : tokens.index(2, start) + 1]
            assert 33 not in tokens
        if grammar:
            validator = Draft7Validator(grammar)
            result["validation"] = [
                {"value": v, "valid": validator.is_valid(v)}
                for v in [
                    {"zone": "Île", "accessible": True},
                    {},
                    [],
                    None,
                    {"zone": 1, "accessible": True},
                    {"zone": "Île", "accessible": True, "extra": 1},
                ]
            ]
    assert results["default"]["tokens"] == results["high"]["tokens"] == results["null"]["tokens"]
    assert results["single"]["tokens"] == results["other_id"]["tokens"]
    assert 33 not in results["single"]["tokens"]
    assert results["schema_strict"]["tokens"] == results["schema_loose"]["tokens"]
    for a, b in [("literal_tool", "single"), ("literal", "history")]:
        assert [i for i in results[a]["tokens"] if i < 1000] == [i for i in results[b]["tokens"] if i < 1000]
    # Preserve control order and every nested JSON key order. Omit the
    # predictable reserve placeholders after checking the vendor assigned IDs.
    # Keep the real special IDs, byte alphabet and first two space merges for
    # a portable loader test. Expected IDs still come from the full tokenizer.
    prefix = [rank["token_bytes"] for rank in meta["vocab"][:258]]
    size = len(controls) + len(prefix)
    text = "A    "
    ids = encode(text)
    assert max(ids) < size
    named = {name: rank for name, rank in controls.items() if name != f"<SPECIAL_{rank}>"}
    return {
        "prefix": {
            "config": {**meta["config"], "default_vocab_size": size, "num_vocab_tokens": size},
            "model_settings_builder": meta["model_settings_builder"],
            "controls": named,
            "bytes": prefix,
            "text": text,
            "tokens": ids,
        },
        "controls": named,
        "plain": plain,
        "mixed": {"seeds": seeds, "sha256": digest.hexdigest()},
        "cases": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hf_home", type=Path)
    args = parser.parse_args()
    snapshots = [f"models--mistralai--NemoChonk-{model}-Preview/snapshots/{rev}" for model, rev in REVS.items()]
    nano, flash = [run(args.hf_home / "hub" / snapshot / "tekken.json") for snapshot in snapshots]
    assert json.dumps(nano) == json.dumps(flash)

    def dump(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))

    fields = {
        "mistral_common": dump(version("mistral-common")),
        "snapshots": dump(snapshots),
        "mixed": dump(nano["mixed"]),
        "controls": dump(nano["controls"]),
        "plain": "[\n" + ",\n".join(map(dump, nano["plain"])) + "\n]",
        "cases": "{\n" + ",\n".join(dump(k) + ":" + dump(v) for k, v in nano["cases"].items()) + "\n}",
    }
    LOADER.write_text(dump(nano["prefix"]) + "\n", encoding="utf-8")
    OUT.write_text("{\n" + ",\n".join(dump(k) + ":" + v for k, v in fields.items()) + "\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
