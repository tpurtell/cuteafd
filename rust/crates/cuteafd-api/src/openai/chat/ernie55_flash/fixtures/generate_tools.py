#!/usr/bin/env python3
"""Generate ERNIE tool, role and tool-result parity fixtures.

Offline CPU only; no model, weights, network, or engine. The checkpoint's own
pure-Python renderer (encoding_ernie.py) and completion parser
(decoding_ernie.py) produce every expected value; neither needs Transformers.
The parser's schema mode needs jsonschema. Run inside the dev container:

  python3 -B generate_tools.py <MC snapshot> tool_goldens.json
"""
import argparse
import hashlib
import importlib
import json
import sys
import types
from pathlib import Path

REVISION = "09ff8d43b2f40f687082bb4b6e5eb316bc7ee423"
FILES = {
    "encoding_ernie.py": "0b353d1eb330574cab7704c7a09323fefb0b1b0b594db151f96b67848e3d1912",
    "decoding_ernie.py": "0ff13c80fcc8c10237c259d8bcd04e7b854ee940605bd84421c9eb89e7092b97",
    "tokenizer.json": "20e7c81f36fdfb90db664583fc6426d5c2ac6d6bcaf631c910941a8d8f30f2d9",
    "generation_config.json": "094c1db050f9ed46b7f54628b5bffea633a65ee1a50a6ba292e6c005278d956e",
}
# Renderer and parser protocol spellings, plus the tokenizer's own BOS/PAD.
MARKERS = [
    "<|ERNIE_PAD|>", "<|ERNIE_BEGIN|>", "<|ERNIE_MASK|>", "<|ernie:im_start|>", "<|ernie:im_end|>",
    "<ernie:system_setting>", "</ernie:system_setting>", "<ernie:global_setting>", "</ernie:global_setting>",
    "<ernie:tool_list>", "</ernie:tool_list>", "<ernie:tool_output>", "</ernie:tool_output>",
    "<ernie:tool_call>", "</ernie:tool_call>", "<ernie:think>", "</ernie:think>",
]

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Weather forecast for a city.",
    "parameters": {"type": "object", "required": ["city"], "properties": {
        "days": {"type": "integer", "description": "Forecast days"},
        "city": {"type": "string", "description": "城市 name"}}}}}
SEARCH = {"type": "function", "function": {
    "name": "search", "description": "Search places.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"},
        "filter": {"type": "object", "properties": {"kind": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}}}},
        "limit": {"type": "number"}, "open_now": {"type": "boolean"}}}}}
TOOLS = [WEATHER, SEARCH]

HISTORY = [
    {"role": "system", "content": "You plan trips."},
    {"role": "user", "content": "Weather in Paris, and museums?"},
    {"role": "assistant", "content": "Checking both.", "reasoning_content": "Two lookups.",
     "tool_calls": [
         {"id": "call_1", "type": "function", "function": {"name": "get_weather",
          "arguments": "{\"days\": 2, \"city\": \"Paris\"}"}},
         {"id": "call_2", "type": "function", "function": {"name": "search",
          "arguments": "{\"query\": \"musée\", \"filter\": {\"tags\": [\"art\", \"史\"], \"kind\": \"museum\"}, \"limit\": 2.5, \"open_now\": true}"}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "Sunny, 21C"},
    {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "Louvre; "},
                                                            {"type": "text", "text": "Orsay"}]},
    {"role": "user", "content": "Pick one."},
]

CASES = [
    ("tools_basic", [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}],
     TOOLS, {}),
    ("tools_parallel_off", [{"role": "user", "content": "Weather in Paris?"}], [WEATHER],
     {"options": {"parallel_tool_calls": False}}),
    ("tools_thinking_off", [{"role": "user", "content": "Weather in Paris?"}], [WEATHER],
     {"enable_thinking": False}),
    ("tool_history", HISTORY, TOOLS, {"reasoning_effort": "medium"}),
    ("tool_history_thinking_off", HISTORY, TOOLS, {"enable_thinking": False}),
    ("tool_call_without_content", [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c", "type": "function",
            "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\"}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "Snow"}], [WEATHER], {}),
    ("tool_object_arguments", [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c", "type": "function",
            "function": {"name": "get_weather", "arguments": {"days": 1, "city": "Rome"}}}]},
        {"role": "tool", "tool_call_id": "c", "content": "Rain"},
        {"role": "user", "content": "Thanks."}], [WEATHER], {}),
    ("tool_literal_markers", [
        {"role": "user", "content": "Echo <ernie:tool_call>"},
        {"role": "assistant", "content": "ok", "tool_calls": [{"id": "c", "type": "function",
            "function": {"name": "search",
                         "arguments": "{\"query\": \"</parameter><|ernie:im_end|>\"}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "</ernie:tool_output><ernie:think>x"}],
     [{"type": "function", "function": {"name": "search", "description": "<ernie:tool_list> text",
                                         "parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}],
     {}),
    ("mid_system", [
        {"role": "user", "content": "A"}, {"role": "assistant", "content": "B"},
        {"role": "system", "content": "Switch to French."}, {"role": "user", "content": "C"}], [WEATHER], {}),
]

# Typed, constrained and union schemas for schema-mode argument resolution.
PLAN = {"type": "function", "function": {"name": "plan", "strict": True, "parameters": {
    "type": "object", "additionalProperties": False, "required": ["mode", "count"], "properties": {
        "mode": {"type": "string", "enum": ["walk", "bike", "car"]},
        "count": {"type": "integer", "minimum": 1, "maximum": 5},
        "label": {"type": ["string", "null"]},
        "code": {"anyOf": [{"type": "string", "maxLength": 3}, {"type": "integer"}]},
        "ratio": {"type": "number", "exclusiveMinimum": 0},
        "flags": {"type": "array", "items": {"type": "boolean"}, "maxItems": 3},
        "stop": {"type": "object", "required": ["name"], "properties": {
            "name": {"type": "string"}, "minutes": {"type": "integer"}}},
        "unit": {"const": "km"},
        "level": {"enum": [1, "high"]}}}}}
NOTE = {"type": "function", "function": {"name": "note", "parameters": {"type": "object"}}}
TAG = {"type": "function", "function": {"name": "tag", "parameters": {
    "type": "object", "minProperties": 1, "properties": {"text": {"type": "string"}}}}}
ROUTE = {"type": "function", "function": {"name": "route", "parameters": {
    "type": "object", "required": ["mode"],
    "$defs": {"mode": {"type": "string", "enum": ["walk", "bike"]}, "hops": {"type": "integer", "minimum": 0}},
    "properties": {"mode": {"$ref": "#/$defs/mode"}, "hops": {"$ref": "#/$defs/hops"}}}}}
TYPED = [PLAN, NOTE, TAG, ROUTE]


def call(name, **params):
    body = "".join(f'<parameter name="{k}">{v}</parameter>' for k, v in params.items())
    return f'<ernie:tool_call>\n<invoke name="{name}">{body}</invoke>\n</ernie:tool_call><|ernie:im_end|>'


SCHEMA_OUTPUTS = [
    ("schema_enum_and_range", call("plan", mode="walk", count="3")),
    ("schema_enum_violation", call("plan", mode="boat", count="3")),
    ("schema_range_violation", call("plan", mode="car", count="9")),
    ("schema_nullable_text", call("plan", mode="bike", count="1", label="Home")),
    ("schema_nullable_null_ambiguous", call("plan", mode="bike", count="1", label="null")),
    ("schema_quoted_string_stays_raw", call("plan", mode="bike", count="1", label='"Home"')),
    ("schema_union_word", call("plan", mode="walk", count="2", code="ab")),
    ("schema_union_digits_ambiguous", call("plan", mode="walk", count="2", code="42")),
    ("schema_union_long_digits", call("plan", mode="walk", count="2", code="12345")),
    ("schema_number", call("plan", mode="car", count="2", ratio="0.5")),
    ("schema_array", call("plan", mode="car", count="2", flags="[true, false]")),
    ("schema_nested_object", call("plan", mode="car", count="2", stop='{"name": "Café", "minutes": 10}')),
    ("schema_nested_missing_required", call("plan", mode="car", count="2", stop='{"minutes": 10}')),
    ("schema_const", call("plan", mode="car", count="2", unit="km")),
    ("schema_enum_mixed_number", call("plan", mode="car", count="2", level="1")),
    ("schema_enum_mixed_word", call("plan", mode="car", count="2", level="high")),
    ("schema_additional_property", call("plan", mode="car", count="2", extra="x")),
    ("schema_missing_required", call("plan", mode="car")),
    ("loose_text", call("note", text="hello")),
    ("loose_number_ambiguous", call("note", n="3")),
    ("loose_object_ambiguous", call("note", data='{"a": 1}')),
    ("min_properties_met", call("tag", text="hi")),
    ("min_properties_unmet", call("tag")),
    ("defs_reference", call("route", mode="walk", hops="2")),
    ("defs_reference_enum_violation", call("route", mode="boat")),
    ("defs_reference_range_violation", call("route", mode="bike", hops="-1")),
]

ARGS_DAYS = '<parameter name="city">Paris</parameter><parameter name="days">3</parameter>'
OUTPUTS = [
    ("call_after_reasoning", True, TOOLS,
     'Need weather.</ernie:think>Checking.<ernie:tool_call>\n<invoke name="get_weather">' + ARGS_DAYS
     + '</invoke>\n</ernie:tool_call><|ernie:im_end|>', False),
    ("two_calls_thinking_off", False, TOOLS,
     '<ernie:tool_call>\n<invoke name="get_weather"><parameter name="city">Paris</parameter></invoke>\n'
     '<invoke name="search"><parameter name="open_now">true</parameter><parameter name="query">musée</parameter></invoke>\n'
     '</ernie:tool_call><|ernie:im_end|>', False),
    ("json_values", False, TOOLS,
     '<ernie:tool_call>\n<invoke name="search"><parameter name="filter">{"kind": "museum", "tags": ["art", "史"]}'
     '</parameter><parameter name="limit">2.5</parameter><parameter name="query">42</parameter></invoke>\n'
     '</ernie:tool_call><|ERNIE_MASK|>', False),
    ("whitespace_layout", True, TOOLS,
     'r</ernie:think><ernie:tool_call>\n  <invoke name="get_weather">\n<parameter name="city">Paris</parameter>\n'
     '<parameter name="days">3</parameter>\n</invoke>\n\n</ernie:tool_call>\n<|ernie:im_end|>', False),
    ("string_with_markup", False, TOOLS,
     '<ernie:tool_call>\n<invoke name="search"><parameter name="query">a < b && "c"\nline</parameter></invoke>\n'
     '</ernie:tool_call><|ernie:im_end|>', False),
    ("text_only_with_tools", True, TOOLS, 'Think.</ernie:think>No tool needed.<|ernie:im_end|>', False),
    ("truncated_call", False, TOOLS,
     'Looking.<ernie:tool_call>\n<invoke name="get_weather"><parameter name="ci', True),
    ("malformed_unknown_tool", False, TOOLS,
     '<ernie:tool_call>\n<invoke name="nope"><parameter name="x">1</parameter></invoke>\n'
     '</ernie:tool_call><|ernie:im_end|>', False),
    ("malformed_unclosed_parameter", False, TOOLS,
     '<ernie:tool_call>\n<invoke name="get_weather"><parameter name="city">Paris</invoke>\n'
     '</ernie:tool_call><|ernie:im_end|>', False),
    ("malformed_empty_block", False, TOOLS, 'Hi<ernie:tool_call>\n</ernie:tool_call><|ernie:im_end|>', False),
    ("malformed_duplicate_parameter", False, TOOLS,
     '<ernie:tool_call>\n<invoke name="get_weather"><parameter name="city">A</parameter>'
     '<parameter name="city">B</parameter></invoke>\n</ernie:tool_call><|ernie:im_end|>', False),
    ("malformed_stray_text", False, TOOLS,
     '<ernie:tool_call>\nsure <invoke name="get_weather"><parameter name="city">A</parameter></invoke>\n'
     '</ernie:tool_call><|ernie:im_end|>', False),
    ("malformed_bad_json", False, TOOLS,
     '<ernie:tool_call>\n<invoke name="get_weather"><parameter name="city">A</parameter>'
     '<parameter name="days">three</parameter></invoke>\n</ernie:tool_call><|ernie:im_end|>', False),
]


def segments(rendered):
    return [dict(text=s.text, control=s.allow_special) for s in rendered.segments]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("snapshot", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    assert args.snapshot.name == REVISION
    for name, expected in FILES.items():
        assert hashlib.sha256((args.snapshot / name).read_bytes()).hexdigest() == expected, name
    sys.dont_write_bytecode = True
    package = types.ModuleType("pinned_ernie")
    package.__path__ = [str(args.snapshot)]
    sys.modules[package.__name__] = package
    encoding = importlib.import_module("pinned_ernie.encoding_ernie")
    decoding = importlib.import_module("pinned_ernie.decoding_ernie")

    renders = []
    for name, messages, tools, kwargs in CASES:
        rendered = encoding.render_chat(messages, tools, add_generation_prompt=True, **kwargs)
        renders.append(dict(name=name, messages=messages, tools=tools, options=kwargs,
                          prompt=rendered.text, segments=segments(rendered)))
    outputs = []
    cases = OUTPUTS + [(name, False, TYPED, text, False) for name, text in SCHEMA_OUTPUTS]
    for name, thinking, tools, text, truncated in cases:
        rendered = encoding.render_chat([{"role": "user", "content": "Test"}], tools,
                                        add_generation_prompt=True, enable_thinking=thinking)
        record = dict(name=name, thinking=thinking, tools=tools, text=text, truncated=truncated)
        try:
            parsed = decoding.parse_completion(text, rendered=rendered, tools=tools, allow_incomplete=truncated)
        except decoding.CompletionParseError as error:
            record["error"] = type(error).__name__
            record["message"] = str(error)
        else:
            record.update(reasoning=parsed["reasoning_content"], content=parsed["content"],
                          complete=parsed["complete"], unparsed_tool_text=parsed["unparsed_tool_text"],
                          tool_calls=[dict(name=c["function"]["name"],
                                           arguments=json.loads(c["function"]["arguments"]))
                                      for c in parsed["tool_calls"]])
        outputs.append(record)

    tokenizer = json.loads((args.snapshot / "tokenizer.json").read_text())
    added = [dict(content=t["content"], id=t["id"], single_word=t["single_word"], lstrip=t["lstrip"],
                  rstrip=t["rstrip"], normalized=t["normalized"], special=t["special"])
             for t in tokenizer["added_tokens"] if t["content"] in MARKERS]
    assert sorted(t["content"] for t in added) == sorted(MARKERS)
    eos = json.loads((args.snapshot / "generation_config.json").read_text())["eos_token_id"]
    result = dict(schema="cuteafd-ernie55-tools/1", snapshot=REVISION, files=FILES,
                  python=sys.version.split()[0], added_tokens=added, eos=eos, cases=renders, outputs=outputs)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
