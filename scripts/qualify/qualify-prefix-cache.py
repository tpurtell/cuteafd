#!/usr/bin/env python3
"""Prefix cache qualification over the OpenAI-compatible API (MiMo V2, GLM 5.3 Flash, GLM 5.3, Qwen 3.8, DeepSeek V4, NemoChonk).

  nemo-shared  Untimed after the timed pair, on an idle NemoChonk Spark server with MTP,
             PREFILL_WAVES=2 and prefix caching enabled. Compare 64 generated logit rows
             across an unaligned shared start. Uses the bench API and CUTEAFD_API_KEY if set.
  reference  Run the conversation set on a cache-off server (PREFIX_CACHE_ENTRIES=0) and save
             every greedy reply.
  check      Run the same set on a cache-on server. A repeated prompt must report
             prompt_cache_hit_tokens == prompt_tokens and reply exactly as the first time (an
             exact-length restore takes the retained logits), and a next turn must reuse at
             least the previous prompt. Replies that differ from the cache-off reference are
             reported as informational: restores are byte-exact (mimo-golden --resume-at is that
             gate), but prefilling only the suffix changes chunk boundaries and so FP order,
             which can flip greedy near-ties. Then the torture phase and the idle accounting.
  torture    (part of check, or alone) W workers send prompts that share long prefixes and
             cancel a random fraction during prefill (cold prompts; the connection closes after
             a random delay, so the server parks the prefilled chunks) or during decode (after
             the first output), interleaved with probe requests compared with the reference. Afterwards, idle, /v1/stats must show no
             leaked pages (pages - pages_free == pages_retained) and one mark per entry (none for a
             pages-only family). Check for lost marks and failed cache transfers since the start
             of the run, even if a retry or fresh prefill recovered.

  scripts/qualify/qualify-prefix-cache.py reference --base-url URL --output runs/prefix/ref.json
  scripts/qualify/qualify-prefix-cache.py check --base-url URL --reference runs/prefix/ref.json \\
      --output runs/prefix/check.json

Conversations: a long shared system prompt (the agentic fixture's docs) with a per-conversation
tail, three user turns each, thinking on, temperature 0, reasoning echoed back.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import secrets
import sys
import threading
import time
import urllib.request
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "agentic-repo"
TURNS = [
    "Summarize what this library does in three sentences.",
    "Which module would you change to support a new bank export format, and why?",
    "Write a short Python function that sums a list of Money amounts in one currency.",
]
TOPICS = ["budgets and envelopes", "currency conversion", "CSV quoting", "month-end reporting"]


def system_prompt(topic: str, doc_chars: int = 0) -> str:
    """`doc_chars` > 0 keeps that many characters of the docs: conversations that stay under 2048
    tokens, below the DSA top-k (GLM 5.x), whose selection among exactly tied scores varies run
    to run, so replies there are deterministic."""
    docs = "\n\n".join((FIXTURE / name).read_text() for name in
                       ("README.md", "CONTRIBUTING.md", "docs/architecture.md", "docs/importers.md",
                        "ledger/money.py", "ledger/parser.py", "ledger/journal.py", "ledger/report.py"))
    if doc_chars > 0:
        docs = docs[:doc_chars]
    return f"You are a concise assistant for the ledger project.\n\n{docs}\n\nFocus on {topic}."


def open_request(base: str, body: dict, timeout: float = 1800):
    return urllib.request.urlopen(urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                                         data=json.dumps(body).encode(),
                                                         headers={"Content-Type": "application/json"}), timeout=timeout)


def hang_up(response) -> None:
    """Close the connection under a blocked read (nothing arrives while the server prefills)."""
    import socket
    try:
        response.fp.raw._sock.shutdown(socket.SHUT_RDWR)
    except (AttributeError, OSError):
        response.close()


def stream(base: str, body: dict, cancel_after_s: float | None = None, cancel_on_output: bool = False) -> dict:
    """Stream one reply; with a cancel option the connection is closed early (the result is
    then partial and marked cancelled): `cancel_after_s` hangs up after that long whether or
    not anything arrived (a cancel during prefill), `cancel_on_output` at the first output."""
    result = dict(reasoning="", content="", usage=None, finish_reason=None, cancelled=False)
    # Set before the shutdown that wakes the reader. That read returns while the timer
    # thread is still inside hang_up, so timer.is_alive() cannot mean "we did not hang up".
    hung_up = threading.Event()

    def cancel_prefill(response) -> None:
        hung_up.set()
        hang_up(response)

    transport_error = None
    with open_request(base, dict(body, stream=True, stream_options={"include_usage": True})) as response:
        timer = threading.Timer(cancel_after_s, cancel_prefill, [response]) if cancel_after_s is not None else None
        if timer is not None:
            timer.start()
        try:
            read_events(response, result, cancel_on_output)
        except (OSError, ValueError, http.client.HTTPException) as error:
            transport_error = error
        finally:
            if timer is not None:
                # cancel() skips a callback that has not started. join() returns after
                # one that has, so hung_up is visible before we decide.
                timer.cancel()
                timer.join()
        if transport_error is not None and not hung_up.is_set():
            raise transport_error
        result["cancelled"] = result["cancelled"] or (hung_up.is_set() and result["finish_reason"] is None)
        return result


def read_events(response, result: dict, cancel_on_output: bool) -> None:
    for line in response:
        if not line.startswith(b"data: "):
            continue
        data = line[6:].strip()
        if data == b"[DONE]":
            return
        event = json.loads(data)
        if event.get("error"):
            raise RuntimeError(f"SSE error: {event['error']}")
        if event.get("usage"):
            result["usage"] = event["usage"]
        for choice in event.get("choices", []):
            delta = choice.get("delta") or {}
            result["reasoning"] += delta.get("reasoning_content") or ""
            result["content"] += delta.get("content") or ""
            if choice.get("finish_reason"):
                result["finish_reason"] = choice["finish_reason"]
            if cancel_on_output and (result["reasoning"] or result["content"]):
                result["cancelled"] = True
                return


def body(args, messages: list[dict]) -> dict:
    return dict(model=args.model, messages=messages, temperature=0, max_tokens=args.max_tokens,
                reasoning_effort=args.reasoning_effort)


def conversation(args, index: int, send=stream) -> list[dict]:
    """One conversation's turns: each prompt, reply and usage; the second request of turn 0
    repeats the first prompt exactly (a whole-prompt hit)."""
    messages = [{"role": "system", "content": system_prompt(TOPICS[index % len(TOPICS)], args.doc_chars)}]
    turns = []
    for turn, text in enumerate(TURNS[: args.turns]):
        messages.append({"role": "user", "content": text})
        request = body(args, messages)
        request_sha256 = hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest()
        reply = send(args.base_url, request)
        record = dict(turn=turn, request_sha256=request_sha256,
                      reasoning=reply["reasoning"], content=reply["content"], usage=reply["usage"],
                      finish_reason=reply["finish_reason"])
        if turn == 0:
            again = send(args.base_url, body(args, messages))
            record["repeat"] = dict(reasoning=again["reasoning"], content=again["content"], usage=again["usage"])
        turns.append(record)
        messages.append({"role": "assistant", "content": reply["content"], "reasoning_content": reply["reasoning"]})
    return turns


def compare(reference: list[list[dict]], observed: list[list[dict]]) -> tuple[list[str], list[str]]:
    """(problems, informational differences from the cache-off reference)."""
    problems, notes = [], []
    if not reference or len(reference) != len(observed):
        problems.append("missing or mismatched reference and observed conversations")
    for c, (ref, got) in enumerate(zip(reference, observed)):
        if not ref or len(ref) != len(got):
            problems.append(f"conversation {c}: missing or mismatched turns")
        if not got or "repeat" not in got[0]:
            problems.append(f"conversation {c}: missing repeated prompt")
        first_difference = None
        for r, g in zip(ref, got):
            where = f"conversation {c} turn {g['turn']}"
            for key in ("reasoning", "content"):
                if r[key] != g[key]:
                    at = next((i for i, (x, y) in enumerate(zip(r[key], g[key])) if x != y), min(len(r[key]), len(g[key])))
                    # conversation() echoes both fields, so even equal-length later prompts can differ.
                    if first_difference is None:
                        first_difference = g["turn"]
                    history = ("first differing turn" if first_difference == g["turn"]
                               else f"history differs since turn {first_difference}")
                    request = "request hash unavailable"
                    if r.get("request_sha256") and g.get("request_sha256"):
                        request = "same request" if r["request_sha256"] == g["request_sha256"] else "different request"
                    usage = g["usage"] or {}
                    notes.append(f"{where}: {key} differs from the cache-off reference at character {at} "
                                 f"({history}, {request}, {usage.get('prefix_cache_source', '?')} hit "
                                 f"{usage.get('prompt_cache_hit_tokens', '?')}/{usage.get('prompt_tokens', '?')})")
            if "repeat" in g:
                for key in ("reasoning", "content"):
                    if g["repeat"][key] != g[key]:
                        problems.append(f"{where}: the repeated prompt's {key} differs from its first reply")
                usage = g["repeat"]["usage"] or {}
                tokens = (g["usage"] or {}).get("prompt_tokens")
                if not tokens or usage.get("prompt_tokens") != tokens or usage.get("prompt_cache_hit_tokens") != tokens:
                    problems.append(f"{where}: the repeated prompt hit {usage.get('prompt_cache_hit_tokens')} of "
                                    f"{usage.get('prompt_tokens')} tokens")
    for c, got in enumerate(observed):
        for previous, turn in zip(got, got[1:]):
            hit = (turn["usage"] or {}).get("prompt_cache_hit_tokens") or 0
            if hit < ((previous["usage"] or {}).get("prompt_tokens") or 0):
                problems.append(f"conversation {c} turn {turn['turn']}: hit {hit} is below the previous prompt")
    return problems, notes


def stats(base: str) -> dict:
    with urllib.request.urlopen(base.rstrip("/") + "/v1/stats", timeout=30) as response:
        return json.load(response)


def cache_failures(before: dict, idle: dict) -> list[str]:
    """A retry or eviction can hide a failed restore from final page and mark accounting."""
    problems = []
    for path, start, end, counters in (
        ("prefix_cache", before, idle, ("dead_marks", "restore_failures", "quarantined")),
        ("prefix_cache.host", before.get("host") or {}, idle.get("host") or {},
         ("stores_failed", "store_drain_timeouts", "restore_failures", "restore_timeouts")),
    ):
        for name in counters:
            old, new = start.get(name, 0), end.get(name, 0)
            if new != old:
                problems.append(f"{path}.{name} changed from {old} to {new}")
    # Unlike the monotonic counters, this gauge must be zero at idle.
    if idle.get("marks_lost"):
        problems.append(f"idle prefix_cache.marks_lost = {idle['marks_lost']}")
    return problems


def torture(args, reference: list[list[dict]] | None, send=stream, get_stats=stats, *, before=None) -> dict:
    """Random cancellations and evictions under concurrency, with exactness probes."""
    # CLI check starts accounting before its conversations. Direct calls start here.
    if before is None:
        before = get_stats(args.base_url).get("prefix_cache") or {}
    rng = random.Random(args.seed)
    plan = []
    for i in range(args.torture_requests):
        c = rng.randrange(len(reference) if reference else len(TOPICS))
        turns = rng.randrange(1, min(args.turns, len(TURNS)) + 1)
        mode = rng.choices(["complete", "cancel-prefill", "cancel-decode", "probe"], weights=[3, 3, 3, 2])[0]
        plan.append(dict(conversation=c, turns=turns, mode=mode, delay=rng.uniform(args.cancel_min_s, args.cancel_max_s),
                         index=i))
    results, lock, cursor = [], threading.Lock(), iter(plan)

    def worker():
        while True:
            with lock:
                item = next(cursor, None)
            if item is None:
                return
            system = system_prompt(TOPICS[item["conversation"] % len(TOPICS)], args.doc_chars)
            if item["mode"] == "cancel-prefill":
                # A cold prompt: its prefill spans many chunks, so the hang-up lands inside it.
                system = f"request {item['index']}\n{system}"
            messages = [{"role": "system", "content": system}]
            ref = reference[item["conversation"]] if reference else None
            for t in range(item["turns"]):
                messages.append({"role": "user", "content": TURNS[t]})
                if t + 1 < item["turns"]:
                    if ref is None:
                        break
                    messages.append({"role": "assistant", "content": ref[t]["content"],
                                     "reasoning_content": ref[t]["reasoning"]})
            outcome = dict(item)
            try:
                reply = send(args.base_url, body(args, messages),
                             cancel_after_s=item["delay"] if item["mode"] == "cancel-prefill" else None,
                             cancel_on_output=item["mode"] == "cancel-decode")
                outcome["cancelled"] = reply["cancelled"]
                if item["mode"] == "probe" and ref is not None:
                    expected = ref[item["turns"] - 1]
                    outcome["exact"] = (reply["content"], reply["reasoning"]) == (expected["content"], expected["reasoning"])
            except Exception as error:  # a cancelled stream may surface as a transport error
                outcome["error"] = f"{type(error).__name__}: {error}"
            with lock:
                results.append(outcome)

    threads = [threading.Thread(target=worker) for _ in range(args.workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    time.sleep(args.settle_s)
    idle = get_stats(args.base_url).get("prefix_cache") or {}
    notes = [f"probe {r['index']} (conversation {r['conversation']}, {r['turns']} turns) differs from the reference"
             for r in results if r.get("exact") is False]
    problems = [f"request {r['index']} ({r['mode']}): {r['error']}" for r in results
                if "error" in r and not r["mode"].startswith("cancel")]
    if len(results) != args.torture_requests:
        problems.append(f"completed {len(results)} of {args.torture_requests} pressure requests")
    if idle:
        problems.extend(cache_failures(before, idle))
        if idle.get("pages", 0) - idle.get("pages_free", 0) != idle.get("pages_retained"):
            problems.append(f"idle pages leaked: {idle}")
        # Every retained snapshot of a mark family holds exactly one mark, on the device or, once
        # its host copy landed and the staging slot went back, only on the host (#2582). A
        # pages-only family (GLM 5.3) holds none.
        entries = idle.get("entries_prompt", 0) + idle.get("entries_turn", 0)
        mark_family = idle.get("mark_family", bool(idle.get("mark_slots", 1)))
        marks = idle.get("marks_in_use", 0) + idle.get("marks_on_host", 0)
        if marks != (entries if mark_family else 0) or (not mark_family and idle.get("marks_in_use")):
            problems.append(f"idle marks do not match entries: {idle}")
    else:
        problems.append("/v1/stats has no prefix_cache section")
    return dict(results=results, idle=idle, problems=problems, notes=notes)


def nemo_shared_start(prompt_ids: list[int]) -> int:
    # Both Preview checkpoints use Tekken v15 [INST] = 3 and 64-row KV pages.
    cut = prompt_ids.index(3)
    if cut % 64 == 0:
        raise ValueError(f"shared start at {cut} is page aligned")
    return cut


def nemo_prompts() -> tuple[str, str, str]:
    # Keep a fixed number of decimal tokens but avoid hits from earlier runs.
    docs = system_prompt(TOPICS[0])
    system = f"Review {secrets.randbelow(10**18):018d}.\n{docs}"
    user = f"{TURNS[1]}\nProvide a detailed implementation and tests for the following files.\n{docs}"
    return system, TURNS[0], user


def nemo_rows(probe: dict) -> list[str]:
    """Require every raw f32 vocabulary row, including the prefill prediction."""
    start = len(probe["prompt_ids"])
    if len(probe["generated"]) != 64 or len(probe["rows"]) != 64:
        raise ValueError("need 64 generated tokens and 64 logit rows")
    hashes = []
    for position, row in enumerate(probe["rows"], start):
        if row["position"] != position or not row["finite"] or not re.fullmatch("[0-9a-f]{16}", row["hash"]):
            raise ValueError(f"missing or invalid logit row at position {position}")
        hashes.append(row["hash"])
    return hashes


def nemo_shared(args, report: dict) -> None:
    def request(path, payload=None):
        headers = {"Content-Type": "application/json"}
        if key := os.environ.get("CUTEAFD_API_KEY"):
            headers["Authorization"] = f"Bearer {key}"
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(args.base_url.rstrip("/") + path, data=data, headers=headers)
        with urllib.request.urlopen(req, timeout=1800 if data else 30) as response:
            return json.load(response)

    config = request("/v1/console/snapshot")["config"]
    settings = {s["name"]: s["value"] for s in request("/v1/bench/status")["settings"] if s["source"] == "resolved"}
    if (config["family"] != "nemochonk" or config["extra"]["spark_routed_layers"] <= 0
            or int(settings["mtp"]) <= 0 or int(settings["prefill-waves"]) != 2):
        raise ValueError("need NemoChonk with Spark expert layers, MTP and two prefill waves")
    # Online pulls can change the expert map between the two comparison requests.
    report["expert_swap_boundary"] = settings["expert-swap-boundary"]
    if report["expert_swap_boundary"] not in ("off", "static"):
        raise ValueError("need a fixed expert map (EXPERT_SWAP_BOUNDARY=off or static)")
    unit = int(settings["prefill-rows"])
    if unit <= 0:
        raise ValueError("missing prefill unit size")
    report.update(model=config["model"], mtp=int(settings["mtp"]), waves=2, unit_rows=unit,
                  spark_routed_layers=config["extra"]["spark_routed_layers"])

    def run(label, user, cold=False, count=64):
        messages = [dict(role="system", content=system), dict(role="user", content=user)]
        prompt = dict(body(args, messages), max_tokens=count)
        spec = dict(cold=cold, no_speculation=False, pair_exempt=True, record_rows=count)
        if args.model == "default":
            del prompt["model"]  # The probe defaults to the primary served model.
        before = request("/v1/stats")
        if before["active"] or before["prefilling"]:
            raise ValueError("qualification needs an idle server")
        probe = request("/v1/bench/probe", dict(body=prompt, spec=spec))["probe"]
        if (probe["error"] or probe["engine"] != "nemochonk" or probe["cold"] != cold
                or probe["no_speculation"]):
            raise ValueError(f"{label}: probe failed or flags ignored ({probe['error']})")
        # SSE can finish just before scheduler retirement publishes verify totals.
        deadline = time.monotonic() + 5
        while True:
            after = request("/v1/stats")
            if after["requests"] == before["requests"] + 1 and not after["active"] and not after["prefilling"]:
                break
            if time.monotonic() >= deadline:
                raise ValueError(f"{label}: could not isolate one retired request")
            time.sleep(0.1)
        drafts = after["verify"]["drafted_tokens"] - before["verify"]["drafted_tokens"]
        report[label] = dict(cached_tokens=probe["cached_tokens"], prompt_tokens=len(probe["prompt_ids"]),
                             prefill_steps=probe["prefill_steps"], drafted_tokens=drafts)
        if count > 1:
            if drafts <= 0:
                raise ValueError(f"{label}: no drafts proposed")
            report[label]["hashes"] = nemo_rows(probe)
        return probe

    system, first, user = nemo_prompts()
    seed = run("seed", first, count=1)
    cut = nemo_shared_start(seed["prompt_ids"])
    report["shared_start"] = cut
    if seed["cached_tokens"] or max(seed["prefill_steps"]) <= unit:
        raise ValueError("need a fresh two-wave seed")
    cold = run("cold", user, cold=True)
    warm = run("restored", user)
    if (cold["cached_tokens"] or warm["cached_tokens"] != cut or cold["prompt_ids"] != warm["prompt_ids"]
            or cold["prompt_ids"][:cut + 1] != seed["prompt_ids"][:cut + 1]
            or cold["prompt_ids"] == seed["prompt_ids"]):
        raise ValueError("cold and restored prompts must agree and restore exactly to the first user header")
    steps = warm["prefill_steps"]
    if (max(steps) <= unit or sum(steps) != len(warm["prompt_ids"]) - cut
            or sum(cold["prefill_steps"]) != len(cold["prompt_ids"]) or cold["prefill_steps"][-len(steps):] != steps):
        raise ValueError("need matching two-wave suffix steps after the shared cut")
    for i, (a, b) in enumerate(zip(report["cold"]["hashes"], report["restored"]["hashes"])):
        if a != b or cold["generated"][i] != warm["generated"][i]:
            raise ValueError(f"cold and restored logits or token differ at generated offset {i}")


def _default_base_url(fallback: str = "http://127.0.0.1:8000") -> str:
    import sys
    hw_dir = next((p / "hw" for p in Path(__file__).resolve().parents if (p / "hw" / "peerswarm_resource.py").is_file()), None)
    if hw_dir is not None:
        if str(hw_dir) not in sys.path:
            sys.path.insert(0, str(hw_dir))
        import peerswarm_resource
        return peerswarm_resource.resolve_managed_base_url(default=fallback)
    return fallback


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=["reference", "check", "torture", "nemo-shared"])
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--model", default="default")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--conversations", type=int, default=4)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--doc-chars", type=int, default=0,
                        help="keep this many characters of the system prompt's docs (0: all; GLM 5.x: e.g. 2500 "
                             "keeps conversations below the DSA top-k's 2048 tokens)")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--torture-requests", type=int, default=60)
    parser.add_argument("--settle-s", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=20260930)
    parser.add_argument("--cancel-min-s", type=float, default=0.02, help="prefill cancellations: earliest hang-up")
    parser.add_argument("--cancel-max-s", type=float, default=0.6, help="prefill cancellations: latest hang-up")
    args = parser.parse_args(argv)
    if args.base_url is None:
        args.base_url = _default_base_url()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report: dict = dict(mode=args.mode, base_url=args.base_url, problems=[], notes=[])
    if args.mode == "nemo-shared":
        try:
            nemo_shared(args, report)
        except (ValueError, KeyError, TypeError, OSError, http.client.HTTPException) as error:
            report["problems"].append(f"NemoChonk shared start: {error}")
    reference = json.loads(args.reference.read_text())["conversations"] if args.reference else None
    if args.mode in ("check", "torture"):
        report["prefix_cache_before"] = stats(args.base_url).get("prefix_cache") or {}
    if args.mode in ("reference", "check"):
        report["conversations"] = [conversation(args, c) for c in range(args.conversations)]
    if args.mode == "check":
        if reference is None:
            raise SystemExit("check needs --reference")
        problems, notes = compare(reference, report["conversations"])
        report["problems"] += problems
        report["notes"] += notes
    if args.mode in ("check", "torture") and not report["problems"]:
        report["torture"] = torture(args, reference, before=report["prefix_cache_before"])
        report["problems"] += report["torture"]["problems"]
        report["notes"] += report["torture"]["notes"]
    report["passed"] = not report["problems"]
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    for note in report["notes"]:
        print("INFO", note)
    for problem in report["problems"]:
        print("FAIL", problem)
    print("PASS" if report["passed"] else f"{len(report['problems'])} problem(s)")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
