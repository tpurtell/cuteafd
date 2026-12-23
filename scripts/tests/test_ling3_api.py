"""Replay SSE captured from cuteafd-api's tools_atomicity_tests::send_scripted_text.

Used profile_with_gateway with ling3::tests::encoding(), characterwise replay of
the requests and wire from installed_ling_streams_constrained_calls_after_reasoning,
and stream_options.include_usage on Chat. No model sampling is involved.
"""
import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

HERE = Path(__file__).parent
SPEC = importlib.util.spec_from_file_location("ling3_api", HERE.parent / "qualify/ling3_api.py")
api = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(api)
EXPECTED = {"code": "007", "count": 2}


def replay(chat, data=None):
    name = "chat" if chat else "responses"
    if data is None:
        data = (HERE / "fixtures" / f"ling3_{name}.sse").read_bytes()
    with patch.object(api.http.client, "HTTPConnection") as connection:
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.headers.get_content_type.return_value = "text/event-stream"
        response.read.return_value = data
        request = api.client("http://127.0.0.1:8080", None)
        return request("chat/completions" if chat else "responses", {"stream": True})


@pytest.mark.parametrize("chat", [True, False])
def test_tool_stream(chat):
    events = replay(chat)
    result = api.tool_stream(events, chat, EXPECTED)
    assert result == {"reasoning_chars": len("Plan."), "arguments": EXPECTED}
    if chat:
        assert events[-1]["choices"] == []
        events = events[:-1]
        assert api.tool_stream(events, chat, EXPECTED) == result
    for broken in (events[:-1], events + [events[-1]]):
        with pytest.raises(ValueError, match="tool completion"):
            api.tool_stream(broken, chat, EXPECTED)


def test_chat_truncated_before_done():
    data = (HERE / "fixtures/ling3_chat.sse").read_bytes()
    with pytest.raises(ValueError, match="incomplete Chat stream"):
        replay(True, data.split(b"data: [DONE]")[0])


def test_chat_rejects_invalid_usage_chunks():
    *events, trailer = replay(True)
    for broken in ([trailer] + events, events + [trailer, trailer],
                   events + [dict(trailer, delta=events[-1]["choices"][0]["delta"])],
                   events + [dict(trailer, usage=dict(trailer["usage"], total_tokens=0))],
                   events + [dict(trailer, usage=None)], events + [dict(trailer, usage={})]):
        with pytest.raises(ValueError, match="Chat usage trailer"):
            api.tool_stream(broken, True, EXPECTED)


@pytest.mark.parametrize("chat", [True, False])
@pytest.mark.parametrize("tag", ["<think>", "</tool_call>"])
def test_reject_leaked_tags(chat, tag):
    events = replay(chat)
    if chat:
        delta = next(e["choices"][0]["delta"] for e in events if e["choices"]
                     and e["choices"][0]["delta"].get("reasoning_content"))
        delta["reasoning_content"] = tag + delta["reasoning_content"]
    else:
        event = next(e for e in events if e["type"] == "response.reasoning_summary_text.delta")
        event["delta"] = tag + event["delta"]
        item = next(i for i in events[-1]["response"]["output"] if i["type"] == "reasoning")
        part = item["summary"][0]
        part["text"] = tag + part["text"]
    with pytest.raises(ValueError, match="unseparated reasoning"):
        api.tool_stream(events, chat, EXPECTED)


@pytest.mark.parametrize("chat", [True, False])
def test_continuation_requires_full_budget_and_one_call(chat):
    # Exercise the length terminal on captured tool deltas. The actual
    # suppressed-stop path needs --stop-controls against a running engine.
    events = replay(chat)
    with pytest.raises(ValueError, match="tool completion"):
        api.tool_stream(events, chat, EXPECTED, length=136)
    if chat:
        events[-2]["choices"][0]["finish_reason"] = "length"
        start = next(e for e in events if e["choices"]
                     and any(c.get("id") for c in e["choices"][0]["delta"].get("tool_calls", [])))
    else:
        events[-1]["type"] = "response.incomplete"
        events[-1]["response"].update(status="incomplete", incomplete_details={"reason": "max_output_tokens"})
        start = next(e for e in events if e["type"] == "response.output_item.added"
                     and e["item"]["type"] == "function_call")
    assert api.tool_stream(events, chat, EXPECTED, length=136)["arguments"] == EXPECTED
    with pytest.raises(ValueError, match="continuation length"):
        api.tool_stream(events, chat, EXPECTED, length=137)
    events.insert(-2, start)
    with pytest.raises(ValueError, match="call identity"):
        api.tool_stream(events, chat, EXPECTED, length=136)
