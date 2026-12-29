"""Ling 3 fidelity text: the pinned chat template renders exactly the documented turns."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from fidelity_generation import ChatRenderer

TEMPLATE = ROOT / "scripts/tests/fixtures/ling3_chat_template.jinja"
# Git blob of chat_template.jinja in inclusionAI/Ling-3.2-flash @ e3042e5f03c61d012b1574a0956bb03b16f464fc.
TEMPLATE_BLOB = "f30ca854c7a089994762e359b5e454a2603c678e"
TOOLS_HEAD = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
              "You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
TOOLS_TAIL = ("\n</tools>\n\nIf none of the functions can be used, point it out. If the given question lacks the "
              "parameters required by the function, also point it out.\nIf you need to use a function, for each "
              "function call, output the function name and arguments within the following XML format:\n"
              "<tool_call>{function-name}\n<arg_key>{arg-key-1}</arg_key>\n<arg_value>{arg-value-1}</arg_value>\n"
              "<arg_key>{arg-key-2}</arg_key>\n<arg_value>{arg-value-2}</arg_value>\n...\n</tool_call>\n")
TOOL = {"type": "function", "function": {"name": "f", "description": "d é",
        "parameters": {"type": "object", "properties": {"a": {"type": "string"}}}}}
TOOL_JSON = json.dumps(TOOL, ensure_ascii=False)
END = "<|role_end|>"


def test_template_fixture_is_the_pinned_upstream_file():
    data = TEMPLATE.read_bytes()
    assert hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() == TEMPLATE_BLOB


def test_family_key_and_template_pins():
    spec = importlib.util.spec_from_file_location("fidelity_set_ling3", ROOT / "scripts/bench/fidelity-set.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    assert "ling33" in builder.FAMILIES
    assert builder.TEMPLATE_KWARGS["ling33"] == {"enable_thinking": True, "preserve_thinking": True}


class Recorder:
    """Records what the renderer hands to the checkpoint template."""
    def get_chat_template(self):
        return "{{ enable_thinking }} {{ preserve_thinking }}"

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        self.kwargs = kwargs
        return ""


def test_renderer_pins_template_variables_without_touching_other_families():
    pinned, plain = Recorder(), Recorder()
    ChatRenderer(pinned, template_kwargs={"enable_thinking": True, "preserve_thinking": True}).render(
        {"messages": [{"role": "user", "content": "x"}]})
    ChatRenderer(plain).render({"messages": [{"role": "user", "content": "x"}]})
    assert pinned.kwargs == {"enable_thinking": True, "preserve_thinking": True} and plain.kwargs == {}
    assert ChatRenderer(Recorder(), template_kwargs={"enable_thinking": True}).identity["template_kwargs"] == {
        "enable_thinking": True}
    assert "template_kwargs" not in ChatRenderer(Recorder()).identity


class JinjaTokenizer:
    """The Hugging Face chat-template environment over the checkpoint template, byte tokens."""
    def __init__(self):
        jinja2 = pytest.importorskip("jinja2")
        from jinja2.sandbox import ImmutableSandboxedEnvironment
        self.source = TEMPLATE.read_text()
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols"])
        env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(
            x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)
        env.globals["raise_exception"] = raise_exception
        self.template = env.from_string(self.source)

    def get_chat_template(self):
        return self.source

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kwargs):
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)

    def encode(self, text, **kwargs):
        return list(text.encode())

    def decode(self, ids, **kwargs):
        return bytes(ids).decode()


KWARGS = {"enable_thinking": True, "preserve_thinking": True}


@pytest.fixture
def renderer():
    return ChatRenderer(JinjaTokenizer(), template_kwargs=KWARGS)


def body(messages, tools=None):
    return {"model": "m", "messages": messages, **({"tools": tools} if tools else {})}


def test_system_user_generation_prompt(renderer):
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert renderer.render(body(messages)) == (
        "<role>SYSTEM</role>S\ndetailed thinking on" + END + "<role>HUMAN</role>U" + END
        + "<role>ASSISTANT</role>\n<think>")
    assert renderer.render(body(messages[1:])) == (
        "<role>SYSTEM</role>detailed thinking on" + END + "<role>HUMAN</role>U" + END + "<role>ASSISTANT</role>\n<think>")
    # An own instruction suppresses the default one and the newline separator.
    own = [{"role": "system", "content": "be brief. detailed thinking off"}, messages[1]]
    assert renderer.render(body(own)).startswith("<role>SYSTEM</role>be brief. detailed thinking off" + END)


def test_thinking_off_closes_the_think_block(renderer):
    off = ChatRenderer(JinjaTokenizer(), template_kwargs={"enable_thinking": False})
    assert off.render(body([{"role": "user", "content": "U"}])) == (
        "<role>SYSTEM</role>detailed thinking off" + END + "<role>HUMAN</role>U" + END + "<role>ASSISTANT</role>\n<think></think>")


def test_reasoning_turn_is_preserved_and_stripped(renderer):
    messages = [{"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A", "reasoning_content": "\nR\n"},
                {"role": "user", "content": "U2"}]
    head = "<role>SYSTEM</role>detailed thinking on" + END + "<role>HUMAN</role>U1" + END
    assert renderer.render(body(messages)) == (head + "<role>ASSISTANT</role>\n<think>R</think>A" + END
        + "<role>HUMAN</role>U2" + END + "<role>ASSISTANT</role>\n<think>")
    dropped = ChatRenderer(JinjaTokenizer(), template_kwargs={**KWARGS, "preserve_thinking": False})
    assert dropped.render(body(messages)) == (head + "<role>ASSISTANT</role>\n<think></think>A" + END
        + "<role>HUMAN</role>U2" + END + "<role>ASSISTANT</role>\n<think>")


def test_completion_round_trip_reasoning_and_content(renderer):
    request = body([{"role": "user", "content": "U"}])
    generated = renderer.completion(request, {"role": "assistant", "content": "A", "reasoning_content": "\nR\n"})
    # The template strips newlines around reasoning, so the span is the stripped re-render.
    assert bytes(generated).decode() == "R</think>A" + END
    assert renderer.prompt(request) == list((renderer.render(request)).encode())
    empty = renderer.completion(request, {"role": "assistant", "content": "A", "reasoning_content": ""})
    assert bytes(empty).decode() == "</think>A" + END  # the open think block is in the prompt


def test_tool_declaration_call_and_response_round_trip(renderer):
    messages = [{"role": "user", "content": "U"}]
    request = body(messages, [TOOL])
    prompt = "<role>SYSTEM</role>" + TOOLS_HEAD + "\n" + TOOL_JSON + TOOLS_TAIL + "detailed thinking on" + END
    assert renderer.render(request) == prompt + "<role>HUMAN</role>U" + END + "<role>ASSISTANT</role>\n<think>"
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": json.dumps({"a": "x", "n": [1, "é"]})}}
    assistant = {"role": "assistant", "content": "", "reasoning_content": "R", "tool_calls": [call, call]}
    calls = ("<tool_call>f\n<arg_key>a</arg_key>\n<arg_value>x</arg_value>\n<arg_key>n</arg_key>\n"
             "<arg_value>[1, \"é\"]</arg_value>\n</tool_call>")
    assert bytes(renderer.completion(request, assistant)).decode() == "R</think>" + calls + "\n" + calls + END
    with_text = {**assistant, "content": "text\n", "tool_calls": [call]}
    assert bytes(renderer.completion(request, with_text)).decode() == "R</think>text\n" + calls + END
    history = messages + [assistant, {"role": "tool", "content": "one"}, {"role": "tool", "content": "two"}]
    assert renderer.render(body(history, [TOOL])) == (
        prompt + "<role>HUMAN</role>U" + END + "<role>ASSISTANT</role>\n<think>R</think>" + calls + "\n" + calls + END
        + "<role>OBSERVATION</role>\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response>" + END
        + "<role>ASSISTANT</role>\n<think>")


def test_provenance_labels_pinned_template_variables_as_local(tmp_path):
    from fidelity_generation import APIClient
    key = tmp_path / "key"
    key.write_text("k")
    key.chmod(0o600)
    pinned = Recorder()
    pinned.encode = lambda text, **kw: list(text.encode())
    pinned.decode = lambda ids, **kw: bytes(ids).decode()
    pinned.apply_chat_template = lambda messages, tools=None, tokenize=False, add_generation_prompt=False, **kw: (
        "".join(m["role"] + ":" + (m.get("content") or "") for m in messages) + ("assistant:" if add_generation_prompt else ""))
    client = APIClient(ChatRenderer(pinned, template_kwargs=KWARGS), tmp_path / "cache", checkpoint="m", family="ling33",
                       base="http://127.0.0.1:1", model="m", key_file=key)
    request = {"model": "m", "messages": [{"role": "user", "content": "x"}], "max_tokens": 8}
    raw = {"id": "r", "model": "m", "provider": "DeepInfra", "choices": [{"finish_reason": "stop",
           "message": {"role": "assistant", "content": "A", "reasoning": "R"}}]}
    client.request = lambda body: raw
    provenance = client(request)["generation_provenance"]
    assert provenance["rendered_reasoning"]["source"] == "local template pin, not sent to the provider"
    assert provenance["rendered_reasoning"]["template_options"] == KWARGS
