"""Qwen4 MoE original-root own text. No hosted/API fallback or retokenization.

The cached driver uses exactly the pinned vendor text-only model, with the
same bounded BF16-to-F32 materialization as f32_golden.py. Full recipe use
requires matching measured pilot proof. This module does not run on import.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
from pathlib import Path

from fidelity_generation import TextGenerator, qwen4_native
from fidelity_windows import MAX_TOKENS, canonical
from . import model, sources

THINK_OPEN = 248068
IM_END = 248046
STOP_IDS = (248046, 248044)


def native_parser(tokenizer):
    if not qwen4_native(tokenizer) or type(tokenizer).__name__ != "Qwen4Tokenizer":
        raise ValueError("requires the checkpoint-native Qwen4 tokenizer")
    module = importlib.import_module(type(tokenizer).__module__.rsplit(".", 1)[0] + ".encoding_qwen4")
    if sources.sha256(module.__file__) != sources.METADATA["encoding_qwen4.py"]:
        raise ValueError("native assistant ID parser source differs")
    return module.parse_assistant_response_ids


def assistant_ids(tokenizer, prompt, generated, parse, *, turn):
    """Parse exact generated IDs; no text-based reconstruction of special tokens."""
    if (not generated or len(prompt) + len(generated) > MAX_TOKENS
            or any(type(i) is not int or not 0 <= i < 248320 for i in generated)
            or any(i in STOP_IDS for i in generated[:-1])):
        raise ValueError("invalid generated span or stop extent")
    opening = tokenizer.tokenize_segment("<think>", allow_special=True)
    closing = tokenizer.tokenize_segment("</think>", allow_special=True)
    stop = tokenizer.tokenize_segment("<|im_end|>", allow_special=True)
    if opening != [THINK_OPEN] or len(closing) != 1 or stop != [IM_END]:
        raise ValueError("native Qwen4 control IDs differ")
    if prompt[-1:] == opening:
        prefix = opening
    elif prompt[-2:] == opening + closing:
        prefix = opening + closing
    else:
        raise ValueError("native Qwen4 prompt lacks expected think prefill")
    ended = generated[-1] == IM_END
    # The other vendor stop is endoftext, not a complete assistant tool turn.
    parse_ids = generated[:-1] if generated[-1] == STOP_IDS[1] else generated
    try:
        message = parse(prefix + parse_ids, tokenizer)
        outcome = "parsed"
    except ValueError:
        # Incomplete/malformed tool or thinking block: preserve original IDs,
        # never dispatch a partial call or claim re-encoded output as generation.
        message = {"reasoning_content": "", "content": tokenizer.decode(parse_ids), "tool_calls": []}
        outcome = "incomplete_or_malformed"
    calls = []
    if ended and outcome == "parsed":
        for i, call in enumerate(message.get("tool_calls", [])):
            if not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
                raise ValueError("native parser returned invalid tool call")
            calls.append({"id": f"call_{turn}_{i}", "type": "function", "function": {
                "name": call["name"], "arguments": json.dumps(call["arguments"], ensure_ascii=False)}})
    message["tool_calls"] = calls
    return message, {"parse_outcome": outcome,
                     "stop": "im_end" if ended else "endoftext" if generated[-1] == STOP_IDS[1] else "length",
                     "retokenization": "none: native generated IDs and ID-level parser"}


def runtime_binding(family, device):
    import torch
    from . import f32_golden
    return {**family.provenance(), "tokenizer_sha256": sources.verify_metadata(family.snapshot)["tokenizer_sha256"],
            "generation_adapter_sha256": sources.sha256(__file__),
            "dtype": "float32", "device": device,
            "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
            "harness_sha256": sources.sha256(f32_golden.__file__)}


def parity_step(trace, prompt, generated, cached, replay=None):
    """Record actual diagnostic comparison before any strict parity failure.

    Accepted IDs alone extend the successful prefix. Candidate IDs on failure
    are explicitly separate. No diagnostic row is a qualified reference.
    """
    import torch
    cached_finite = bool(torch.isfinite(cached).all())
    replay_finite = bool(torch.isfinite(replay).all()) if replay is not None else None
    cached_id = int(cached.argmax())
    replay_id = int(replay.argmax()) if replay is not None else None
    l2 = kl = None
    sum_finite = None
    if cached_finite and replay_finite:
        left, right = replay.double(), cached.double()
        l2 = float((left-right).norm() / left.norm().clamp_min(1e-30))
        lp, rp = left.log_softmax(-1), right.log_softmax(-1)
        kl = float((lp.exp() * (lp-rp)).sum())
        sum_finite = math.isfinite(l2+kl)
    l2_finite = math.isfinite(l2) if l2 is not None else None
    kl_finite = math.isfinite(kl) if kl is not None else None
    passed = bool(cached_finite and replay_finite and cached_id == replay_id
                  and l2_finite and kl_finite and sum_finite
                  and l2 <= 1e-4 and kl <= 1e-6)
    trace.emit("record", "parity_step", trace.next_id,
               diagnostic_only=True, step=len(generated),
               prompt_sha256=hashlib.sha256(canonical(prompt)).hexdigest(),
               prefix_sha256=hashlib.sha256(canonical(prompt+generated)).hexdigest(),
               cached_argmax=cached_id, replay_argmax=replay_id,
               cached_logits_finite=cached_finite, replay_logits_finite=replay_finite,
               relative_logit_l2=l2 if l2_finite else None, kl=kl if kl_finite else None,
               l2_finite=l2_finite, kl_finite=kl_finite, sum_finite=sum_finite,
               generated_ids=generated+[cached_id] if passed else list(generated),
               passed=passed)
    trace.next_id += 1
    if not passed:
        raise ValueError("cached/replay F32 generated-token parity failed")
    return cached_id, l2, kl


class CachedGreedy:
    """Native text-only vendor cache path over original F32 promoted weights.

    Instantiate the meta model once, populate exactly verified text layers,
    using demand-only BF16 expert slabs and lazy PLE rows. No vision/MTP or
    native lower-precision kernels, no full expanded resident expert table.
    """
    def __init__(self, family):
        import torch
        self.family = family
        with family.trace.span("greedy_meta_model"), torch.device("meta"):
            text = family.reference.Qwen4MoeTextModel(family.config)
        # Avoid double materialization of each original meta parameter.
        with family.trace.span("greedy_embed_load"):
            family._fill(text.embed_tokens, "weight", family.checkpoint.get(
                model.PREFIX + "embed_tokens.weight", family.device).float())
        for i in range(family.layers):
            text.layers[i] = family.load_layer(i)
            family.checkpoint.close()
        with family.trace.span("greedy_head_load"):
            family.load_final()
            family.checkpoint.close()
        text.hyper_connection_mixer, self.head = family.outer
        family.outer = None
        text.rotary_emb = family.rotary
        if any(p.is_meta or (p.is_floating_point() and p.dtype != torch.float32)
               for p in (*text.parameters(), *text.buffers())):
            raise ValueError("incomplete or non-F32 text generation model")
        self.text = text.eval()

    def row(self, ids, *, cache=None, cached=True, require_finite=True):
        import torch
        import torch.nn.functional as F
        if not ids or not all(type(x) is int and 0 <= x < 248320 for x in ids):
            raise ValueError("invalid native generation IDs")
        value = torch.tensor([ids], dtype=torch.long, device=self.family.device)
        from contextlib import ExitStack
        with torch.inference_mode(), model.geometry(self.family.reference, tiled=False), ExitStack() as hooks:
            for index, layer in enumerate(self.text.layers):
                hooks.enter_context(self.family.observe(layer, index))
            output = self.text(input_ids=value, cache=cache, use_cache=cached)
            if output.last_hidden_state.dtype != torch.float32 or (output.cache is None) == cached:
                raise ValueError("vendor text hidden/cache contract differs")
            logits = F.linear(output.last_hidden_state[:, -1], self.head)[0]
        if (logits.dtype != torch.float32 or tuple(logits.shape) != (248320,)
                or (require_finite and not torch.isfinite(logits).all())):
            raise ValueError("invalid F32 generation row")
        return logits, output.cache

    def generate(self, prompt, limit, *, parity=False, deadline=None):
        import time
        import torch
        if not 1 <= limit <= 1024 or len(prompt) + limit > MAX_TOKENS:
            raise ValueError("generation exceeds fixed recipe extent")
        generated, relative_l2, kl = [], 0.0, 0.0
        cache = None
        cache_seconds = replay_seconds = 0.0
        for _ in range(limit):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("approved greedy diagnostic/recipe wall time expired")
            phase = "cached_prefill" if not generated else "cached_decode"
            with self.family.trace.span(phase, step=len(generated), prompt_tokens=len(prompt)):
                start = time.monotonic()
                row, cache = self.row(prompt if not generated else generated[-1:], cache=cache,
                                      require_finite=not parity)
                next_id = int(row.argmax())
                if parity and not torch.isfinite(row).all():
                    # Stop immediately, without computing a second model row.
                    parity_step(self.family.trace, prompt, generated, row)
                cache_seconds += time.monotonic() - start
            if parity:
                with self.family.trace.span("replay", step=len(generated), prompt_tokens=len(prompt)):
                    start = time.monotonic()
                    replay, _ = self.row(prompt + generated, cached=False, require_finite=False)
                    next_id, l2, error = parity_step(self.family.trace, prompt, generated, row, replay)
                    relative_l2, kl = max(relative_l2, l2), max(kl, error)
                    replay_seconds += time.monotonic() - start
            generated.append(next_id)
            if next_id in STOP_IDS:
                break
        return generated, {"max_relative_logit_l2": relative_l2, "max_kl": kl,
                           "cache_seconds": cache_seconds, "replay_seconds": replay_seconds} if parity else None


def validate_pilot(receipt, binding):
    """Require real measured cached/replay proof before any full recipe.

    Pilot receipt is independently hash-bound by caller; it cannot substitute
    for the exact tiled scoring prefix proof or serve as publication evidence.
    """
    if (receipt.get("schema") != "cuteafd.qwen4_moe.greedy-pilot/1"
            or receipt.get("binding") != binding or receipt.get("passed") is not True):
        raise ValueError("missing matching measured greedy pilot")
    rows = receipt.get("cases", [])
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        raise ValueError("invalid pilot case inventory")
    for r in rows:
        n, ids, limit = r.get("prompt_tokens"), r.get("generated_ids"), r.get("requested_limit")
        if (type(n) is not int or not isinstance(ids, list) or not ids or len(ids) > 1024
                or type(limit) is not int or not 1 <= len(ids) <= limit <= 1024
                or n < 1 or n + limit > MAX_TOKENS
                or (len(ids) < limit and ids[-1] not in STOP_IDS)
                or any(type(i) is not int or not 0 <= i < 248320 for i in ids)
                or r.get("greedy_ids_equal") is not True or
                any(i in STOP_IDS for i in ids[:-1])):
            raise ValueError("invalid pilot row evidence")
        for key, bar in (("max_relative_logit_l2", 1e-4), ("max_kl", 1e-6)):
            v = r.get(key)
            if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= bar:
                raise ValueError("pilot numerical bound failed")
        for key in ("seconds", "cache_seconds", "replay_seconds", "peak_rss_bytes"):
            v = r.get(key)
            if type(v) not in (int, float) or not math.isfinite(v) or v <= 0:
                raise ValueError("pilot measurement missing")
        if r["cache_seconds"] + r["replay_seconds"] > r["seconds"] + 0.01:
            raise ValueError("pilot phase timing exceeds total")
        digest = r.get("prompt_sha256")
        if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError("pilot prompt identity missing")
    if not (any(r["prompt_tokens"] < 2048 and len(r["generated_ids"]) >= 32 for r in rows)
            and any(8192 <= r["prompt_tokens"] < MAX_TOKENS for r in rows)
            and any(r.get("tool_turn") is True for r in rows)
            and {r.get("block") for r in rows} >= {"A","B","D","E"}):
        raise ValueError("pilot lacks short 32-gen, 8–16K, tool-turn and A/B/D/E yield evidence")
    budget = receipt.get("forecast_tokens")
    topup = receipt.get("planned_topup_b")
    forecast = receipt.get("forecast_seconds")
    if (type(topup) is not int or topup < 0 or topup % 2
            or type(budget) is not int or budget < (53 + topup)*1024
            or type(forecast) not in (int, float)
            or not 0 < forecast <= 12*3600
            or not math.isclose(forecast, max(r["cache_seconds"] / len(r["generated_ids"]) for r in rows)*budget,
                                rel_tol=1e-9)):
        raise ValueError("unapproved full generation wall-time forecast")


class Qwen4MoeHFClient(TextGenerator):
    def __init__(self, renderer, cache, *, snapshot, identity, device,
                 lfs_lock, lfs_sha, runtime_lock, runtime_sha, pilot, pilot_sha, topup_b):
        from .f32_golden import Family
        if device != "cuda":
            raise ValueError("full recipe requires separately approved reference GPU venue")
        receipt = sources.sealed_json(pilot, pilot_sha)
        if receipt.get("passed") is not True:
            raise ValueError("pilot is not qualified")
        self.family_model = Family(snapshot, device=device, lfs_lock=lfs_lock, lfs_sha=lfs_sha,
                                   runtime_lock=runtime_lock, runtime_sha=runtime_sha)
        binding = runtime_binding(self.family_model, device)
        validate_pilot(receipt, binding)
        if receipt["planned_topup_b"] != topup_b:
            raise ValueError("reviewed pilot topup plan differs")
        import time
        self.budget, self.used_tokens = receipt["forecast_tokens"], 0
        self.deadline = time.monotonic() + 12*3600
        self.parse = native_parser(renderer.tokenizer)
        self.driver = None
        super().__init__(renderer, cache, checkpoint=sources.CHECKPOINT, family="qwen4_moe",
                         identity={**identity, "text_source": "hf", "dtype": "float32",
                                   "do_sample": False, "greedy_driver": "vendor text.forward(cache=previous.cache)",
                                   "source_pin": binding, "greedy_pilot_sha256": pilot_sha})

    def generate(self, body):
        if body.get("temperature") != 0 or body.get("seed") != 0 or body.get("stream") is not False:
            raise ValueError("requires deterministic fixed v2 greedy request")
        if self.used_tokens + body["max_tokens"] > self.budget:
            raise ValueError("reviewed greedy token budget exhausted; stop before new compute")
        if self.driver is None:
            self.driver = CachedGreedy(self.family_model)
        prompt = self.renderer.prompt(body)
        ids, _ = self.driver.generate(prompt, body["max_tokens"], deadline=self.deadline)
        return {"generated": ids, "prompt_sha256": hashlib.sha256(canonical(prompt)).hexdigest()}

    def __call__(self, body):
        prompt = self.renderer.prompt(body)
        record = self.cache.get(body, lambda: self.generate(body))
        response = record["response"]
        if response.get("prompt_sha256") != hashlib.sha256(canonical(prompt)).hexdigest():
            raise ValueError("cached native prompt differs")
        generated = response["generated"]
        if (len(generated) > body["max_tokens"] or
                (len(generated) < body["max_tokens"] and generated and generated[-1] not in STOP_IDS)
                or self.used_tokens + len(generated) > self.budget):
            raise ValueError("cached generated span exceeds requested or reviewed limit")
        self.used_tokens += len(generated)
        message, provenance = assistant_ids(self.renderer.tokenizer, prompt, generated, self.parse,
                                            turn=len(body["messages"]))
        return self.result(body, generated, message, {**self.identity, **provenance, "date": record["date"],
              "reasoning_content": message.get("reasoning_content") or "",
              "content": message.get("content") or "", "tool_calls": message["tool_calls"],
              "raw_response_sha256": hashlib.sha256(canonical(response)).hexdigest(),
              "recipe_deviations": ["JSON response_format is an instruction, not a constrained decoder"]
                                   if body.get("response_format") else []})


def main(argv=None):
    """Future Stage-2 pilot only; caller must authorize the compute venue."""
    import argparse
    import resource
    import time
    from checkpoint_tokenizer import load_tokenizer
    from fidelity_generation import ChatRenderer
    from .f32_golden import Family
    from .phase_trace import PhaseTrace
    p = argparse.ArgumentParser(description=main.__doc__)
    for name in ("snapshot", "lfs-lock", "runtime-lock", "prompts", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    for name in ("lfs-sha", "runtime-sha", "prompts-sha"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), required=True)
    p.add_argument("--wall-seconds", type=int, required=True, help="explicit approved pilot wall budget; initial diagnostic <=1800")
    p.add_argument("--planned-topup-b", type=int, required=True)
    p.add_argument("--forecast-tokens", type=int, required=True,
                   help="reviewed full-recipe generated token budget (including continuations)")
    a = p.parse_args(argv)
    if (a.out.exists() or not 0 < a.wall_seconds <= 12*3600 or a.planned_topup_b < 0 or a.planned_topup_b % 2
            or a.forecast_tokens < (53 + a.planned_topup_b)*1024):
        p.error("new pilot receipt and reviewed generated-token budget required")
    cases = sources.sealed_json(a.prompts, a.prompts_sha)
    if (cases.get("schema") != "cuteafd.qwen4_moe.pilot-prompts/1"
            or not isinstance(cases.get("cases"), list) or not cases["cases"]):
        p.error("requires pinned Stage-2 prompt fixture manifest")
    trace = PhaseTrace(a.out.with_suffix(a.out.suffix + ".phases.jsonl"))
    with trace.span("native_tokenizer"):
        sources.verify_metadata(a.snapshot)
        renderer = ChatRenderer(load_tokenizer(a.snapshot, chat=True))
    with trace.span("family_init"):
        family = Family(a.snapshot, device=a.device, lfs_lock=a.lfs_lock, lfs_sha=a.lfs_sha,
                        runtime_lock=a.runtime_lock, runtime_sha=a.runtime_sha, trace=trace)
    deadline = time.monotonic() + a.wall_seconds
    with trace.span("greedy_init"):
        driver = CachedGreedy(family)
    measurements = []
    import torch
    for case in cases["cases"]:
        body, limit = case["body"], case["limit"]
        if (case["block"] not in {"A","B","D","E"} or body.get("temperature") != 0 or body.get("seed") != 0
                or body.get("stream") is not False):
            raise ValueError("invalid own-text pilot recipe")
        prompt = renderer.prompt(body)
        start = time.monotonic()
        with trace.span("case", block=case["block"], prompt_tokens=len(prompt), requested_limit=limit):
            ids, metrics = driver.generate(prompt, limit, parity=True, deadline=deadline)
        elapsed = time.monotonic() - start
        measurements.append({"block": case["block"], "requested_limit": limit, "prompt_tokens": len(prompt), "prompt_sha256": hashlib.sha256(canonical(prompt)).hexdigest(),
              "generated_ids": ids, "greedy_ids_equal": True, "tool_turn": bool(body.get("tools")),
              "seconds": elapsed, "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
              "peak_cuda_bytes": torch.cuda.max_memory_allocated() if a.device == "cuda" else 0,
              **metrics})
        partial = a.out.with_suffix(a.out.suffix + ".partial")
        partial.parent.mkdir(parents=True, exist_ok=True)
        staging = partial.with_suffix(partial.suffix+".pending")
        with staging.open("wb") as f:
            f.write(canonical({"schema":"cuteafd.qwen4_moe.greedy-pilot-partial/1",
                "prompts_sha256":a.prompts_sha, "cases":measurements, "passed":False})+b"\n")
            f.flush()
            os.fsync(f.fileno())
        staging.replace(partial)
        trace.emit("complete", "case_receipt", trace.next_id, block=case["block"],
                   emitted_tokens=len(ids), case_seconds=elapsed,
                   partial_sha256=sources.sha256(partial))
        trace.next_id += 1
    # Report parity overhead separately from future cached generation estimate.
    forecast = max(r["cache_seconds"] / len(r["generated_ids"]) for r in measurements) * a.forecast_tokens
    receipt = {"schema": "cuteafd.qwen4_moe.greedy-pilot/1", "binding": runtime_binding(family, a.device),
               "prompts_sha256": a.prompts_sha, "cases": measurements, "forecast_tokens": a.forecast_tokens, "planned_topup_b": a.planned_topup_b,
               "forecast_seconds": forecast, "forecast_method": "max measured cached seconds/emitted token * reviewed budget",
               "passed": True}
    try:
        validate_pilot(receipt, receipt["binding"])
    except ValueError as error:
        receipt["passed"] = False
        receipt["failure"] = str(error)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("xb") as f:
        f.write(canonical(receipt) + b"\n")
    if not receipt["passed"]:
        raise ValueError("pilot stop bar; receipt retained for review")
    print(f"pilot receipt sha256 {sources.sha256(a.out)}")


if __name__ == "__main__":
    main()
