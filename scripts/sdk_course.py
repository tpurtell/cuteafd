# /// script
# requires-python = ">=3.11"
# dependencies = ["openai==3.76.1", "anthropic==2.25.0", "httpx2==2.18.2", "jsonschema==4.26.0"]
# ///
"""Local Agent API Obstacle Course. From the checkout root, run

  (cd rust && cargo build --locked -p cuteafd-daemon-shared --example sdk_course)
  uv run scripts/sdk_course.py rust/target/debug/examples/sdk_course

Use uv run --offline after caching dependencies. Pass --route messages --case
cut-tool to repeat a single case. Each JSONL row includes a Python repro for
the same SDK stream and fault injection, runnable from the checkout root with
the pinned dependencies installed. Unsupported Messages returns a distinct
status. Any failure or unsupported route exits nonzero.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import select
import subprocess
from pathlib import Path
from threading import Barrier

import anthropic
import httpx2 as http
import jsonschema
import openai

ROUTES = ("chat", "responses", "messages")
CASES = ("text", "tool", "cut-tool", "cancel", "interleave")
SCHEMA = {"type": "object", "required": ["city"], "additionalProperties": False,
          "properties": {"city": {"type": "string"}}}


def check(value, message):
    if not value:
        raise AssertionError(message)


class Cut(http.ReadError):
    """Injected after the first character inside the city argument."""


class Fragments(http.SyncByteStream):
    def __init__(self, stream, case):
        self.stream = stream
        self.case = case
        self.raw = bytearray()

    def __iter__(self):
        for chunk in self.stream:
            for byte in chunk:
                self.raw.append(byte)
                yield bytes([byte])
                if self.case == "cut-tool" and self.raw.endswith("台".encode()):
                    raise Cut("interrupted tool argument")

    def close(self):
        self.stream.close()


class Wire(http.HTTPTransport):
    def __init__(self, port, case):
        super().__init__(trust_env=False)
        self.port, self.case = port, case

    def handle_request(self, request):
        url = request.url
        check((url.scheme, url.host, url.port) == ("http", "127.0.0.1", self.port), "non-local request")
        response = super().handle_request(request)
        if response.is_success:
            check(response.headers["content-type"].startswith("text/event-stream"), "expected SSE")
            self.fragments = Fragments(response.stream, self.case)
            response.stream = self.fragments
        return response


def framing(route, raw):
    data = raw.decode().replace("\r\n", "\n")
    check(data.endswith("\n\n"), "unterminated SSE")
    kinds = []
    for frame in data[:-2].split("\n\n"):
        lines = [line for line in frame.splitlines() if not line.startswith(":")]
        if not lines:
            continue
        payload, = [line[5:].lstrip() for line in lines if line.startswith("data:")]
        if payload == "[DONE]":
            check(route == "chat", "unexpected DONE")
            kinds.append(payload)
            continue
        obj = json.loads(payload)
        if route != "chat":
            event, = [line[6:].strip() for line in lines if line.startswith("event:")]
            check(event == obj["type"], "event/data mismatch")
            kinds.append(event)
        else:
            check(obj["object"] == "chat.completion.chunk", "unexpected chat object")
            kinds.append(obj["object"])
    terminal = dict(chat="[DONE]", messages="message_stop", responses="response.completed")[route]
    check(kinds and kinds[-1] == terminal and kinds.count(terminal) == 1, f"bad termination {kinds}")


def request(client, route, prompt, tool):
    messages = [{"role": "user", "content": prompt}]
    function = dict(name="weather", description="Look up weather", parameters=SCHEMA)
    common = dict(model="course", stream=True)
    if route == "messages":
        tools = [dict(name="weather", description="Look up weather", input_schema=SCHEMA)]
        return client.messages.create(**common, messages=messages, max_tokens=128,
                                      **({"tools": tools} if tool else {}))
    if route == "responses":
        tools = [dict(type="function", **function)]
        return client.responses.create(**common, input=prompt, **({"tools": tools} if tool else {}))
    tools = [dict(type="function", function=function)]
    return client.chat.completions.create(**common, messages=messages,
                                          **({"tools": tools} if tool else {}))


def parts(route, events):
    for event in events:
        if route == "chat":
            for choice in event.choices:
                yield "text", choice.delta.content or ""
                for call in choice.delta.tool_calls or []:
                    if call.id:
                        yield "id", call.id
                    if call.function.name:
                        yield "name", call.function.name
                    yield "args", call.function.arguments or ""
                if choice.finish_reason:
                    yield "stop", choice.finish_reason
        elif route == "responses":
            if event.type == "response.output_text.delta":
                yield "text", event.delta
            elif event.type == "response.output_item.added" and event.item.type == "function_call":
                yield "id", event.item.call_id
                yield "name", event.item.name
            elif event.type == "response.function_call_arguments.delta":
                yield "args", event.delta
            elif event.type == "response.completed":
                yield "stop", event.response.status
        elif event.type == "content_block_start" and event.content_block.type == "tool_use":
            yield "id", event.content_block.id
            yield "name", event.content_block.name
        elif event.type == "content_block_delta":
            if event.delta.type == "text_delta":
                yield "text", event.delta.text
            elif event.delta.type == "input_json_delta":
                yield "args", event.delta.partial_json
        elif event.type == "message_delta":
            yield "stop", event.delta.stop_reason


def run(port, route, case, color="red", barrier=None):
    wire = Wire(port, case)
    root = f"http://127.0.0.1:{port}"
    tool = case in ("tool", "cut-tool")
    scenario = {"tool": "tool", "cut-tool": "cut-tool", "cancel": "cancel",
                "interleave": f"pair-{color}", "text": color}
    prompt = "course-" + scenario[case]
    with http.Client(transport=wire, trust_env=False, timeout=6) as transport:
        opts = dict(api_key="loopback", max_retries=0, http_client=transport, timeout=6)
        client = (anthropic.Anthropic(base_url=root, **opts) if route == "messages"
                  else openai.OpenAI(base_url=root + "/v1", **opts))
        fields = {key: [] for key in ("id", "name", "args", "text", "stop")}
        try:
            with request(client, route, prompt, tool) as stream:
                for key, value in parts(route, stream):
                    if key == "text" and value:
                        if case == "cancel":
                            check("first".startswith(value), "unexpected first token")
                            return
                        if barrier and not fields[key]:
                            barrier.wait(timeout=6)
                    if value:
                        fields[key].append(value)
        except (Cut, openai.APIConnectionError, anthropic.APIConnectionError) as exc:
            if not isinstance(exc, Cut) and not isinstance(exc.__cause__, Cut):
                raise
            partial = "".join(fields["args"])
            check(fields["name"] == ["weather"] and "city" in partial and "}" not in partial, fields)
            check(case == "cut-tool" and not fields["stop"], "unexpected cut")
            return
        check(case not in ("cut-tool", "cancel"), "stream ended before interruption")
        raw = wire.fragments.raw
        framing(route, raw)
        stop = {"chat": "tool_calls" if tool else "stop", "responses": "completed",
                "messages": "tool_use" if tool else "end_turn"}[route]
        check(fields["stop"] == [stop], fields)
        if tool:
            check(fields["name"] == ["weather"] and len(fields["id"]) == 1, fields)
            args = json.loads("".join(fields["args"]))
            jsonschema.validate(args, SCHEMA)
            check(args == {"city": "台北"}, fields)
        else:
            expected = "red🍎" if color == "red" else "sky🌊"
            check("".join(fields["text"]) == expected and not fields["id"], fields)
            check(expected[-1].encode() in raw, "no multibyte split")


def line(server):
    check(select.select([server.stdout], [], [], 12)[0], "server acknowledgement timed out")
    return server.stdout.readline().strip()


def exercise(server, port, route, case):
    if case == "interleave":
        barrier = Barrier(2)
        with ThreadPoolExecutor(2) as pool:
            clients = {color: pool.submit(run, port, route, case, color, barrier)
                       for color in ("red", "blue")}
            failures = [f"{color}: {error!r}" for color, task in clients.items()
                        if (error := task.exception()) is not None]
            check(not failures, "; ".join(failures))
        return
    run(port, route, case)
    if case in ("cancel", "cut-tool"):
        check(line(server) == "cancelled", "engine still connected")
        run(port, route, "tool" if case == "cut-tool" else "text")


def one(server_path, route, case):
    # Apply to imported repros too. Restore the caller's environment on exit.
    hidden = {k: v for k, v in os.environ.items() if k.startswith(("OPENAI_", "ANTHROPIC_", "OTEL_"))}
    try:
        for key in hidden:
            del os.environ[key]
        with subprocess.Popen([server_path], stdout=subprocess.PIPE, text=True) as server:
            try:
                exercise(server, int(line(server)), route, case)
            finally:
                server.terminate()
    finally:
        os.environ.update(hidden)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server", help="path to the sdk_course Rust example")
    parser.add_argument("--route", choices=ROUTES)
    parser.add_argument("--case", choices=CASES)
    args = parser.parse_args()
    failed = False
    for route in ([args.route] if args.route else ROUTES):
        version = anthropic.__version__ if route == "messages" else openai.__version__
        for case in ([args.case] if args.case else CASES):
            row = dict(route=route, version=version, case=case, status="pass")
            row["sdk"] = "anthropic" if route == "messages" else "openai"
            row["repro"] = (f"from scripts.sdk_course import one\n"
                            f"one({str(Path(args.server).resolve())!r}, {route!r}, {case!r})")
            try:
                one(args.server, route, case)
            except Exception as exc:
                unsupported = isinstance(exc, anthropic.NotFoundError) and route == "messages"
                failed = True
                row.update(status="unsupported" if unsupported else "fail",
                           error=f"{type(exc).__name__}: {exc}")
            print(json.dumps(row, ensure_ascii=False), flush=True)
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
