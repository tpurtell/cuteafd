"""Separate hosted own-text provenance. No native generation identity claims.

Callers must supply the exact reviewed provider policy. This route is replay-only
unless an explicitly authorized live acquisition is requested. Local native
tokenization reconstructs visible payload, not provider-emitted token IDs.
"""
from __future__ import annotations

import base64
import copy
from collections import Counter
from contextlib import contextmanager
import fcntl
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import re
import stat
import urllib.request
import urllib.error

from fidelity_generation import APIClient, ChatRenderer, normalized_messages, qwen4_native, valid_arguments
from fidelity_windows import canonical, MAX_TOKENS, validate_public_metadata
from . import sources

SCHEMA = "cuteafd.qwen4_moe.hosted-own-text/1"
POLICY_SCHEMA = "cuteafd.qwen4_moe.hosted-policy/2"
EVIDENCE_SCHEMA = "cuteafd.qwen4_moe.hosted-evidence/2"
ROUTE = "openrouter-visible-text-native-local-render"
CONTEXT_POLICY_SCHEMA = "cuteafd.qwen4_moe.hosted-policy/3"
CONTEXT_SCHEMA = "cuteafd.qwen4_moe.hosted-own-text/2"
CONTEXT_EVIDENCE_SCHEMA = "cuteafd.qwen4_moe.hosted-evidence/3"
CONTEXT_ROUTE = "openrouter-visible-text-native-local-render-with-public-fixture-context"
CONTEXT_USAGE = "exact-visible-and-structured-public-fixture-context-only"
NORMALIZED_POLICY_SCHEMA = "cuteafd.qwen4_moe.hosted-policy/4"
NORMALIZED_SCHEMA = "cuteafd.qwen4_moe.hosted-own-text/3"
NORMALIZED_EVIDENCE_SCHEMA = "cuteafd.qwen4_moe.hosted-evidence/4"
NORMALIZED_ROUTE = "openrouter-visible-text-native-local-render-with-public-fixture-context-and-proved-trailing-whitespace-prefix"
NORMALIZED_USAGE = "exact-visible-and-structured-public-fixture-context-with-proved-trailing-whitespace-prefix"
NORMALIZED_EXTENT_MODE = "length-reasoning-prefix-proved-trailing-whitespace-normalization"
TRIM_RULE = "proved-native-trailing-ascii-layout-prefix"
TRIM_WHITELIST = (9, 10, 13, 32)
TRIM_WHITELIST_SHA256 = "899f8d91f6f0d4cc94d434ea46b94aa3d8e46ab4fb6e459bfbbec16236472772"
TRIM_BOUND = "raw-provider-request-cap-only-nonempty-retained"
TRIM_FIELDS = ("hosted_trim_rule", "hosted_trim_whitelist_sha256", "hosted_trim_bound")


def trim_policy_binding():
    return {"kind": TRIM_RULE, "allowed_trailing_bytes": list(TRIM_WHITELIST),
            "tail_bound": TRIM_BOUND}

CONTEXT_FIELDS = ("hosted_fixture_inventory_sha256", "hosted_fixture_adapter_sha256",
                  "hosted_fixture_tool_policy", "hosted_context_turn_limit")
FIXTURE_TOOL_POLICY = "read-file-list-dir-only-single-call"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
STRICT_USAGE = "exact-local-prompt-completion-visible-reasoning"
LENGTH_USAGE = "exact-local-prompt-completion-visible-reasoning-or-structural-length-reasoning-prefix"
GEN_FIELDS = ("hosted_policy_sha256", "hosted_adapter_sha256", "hosted_reconstruction", "hosted_usage_matching", "hosted_model",
              "hosted_provider", "hosted_response_model", "hosted_revision", "hosted_precision")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(value):
    return sha(canonical(value))


def ordered(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def unique_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("ambiguous hosted JSON key")
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda _: (_ for _ in ()).throw(
        ValueError("nonfinite hosted JSON number")))


def context_policy(policy):
    """Shared context contract: every /3 guard also applies to /4."""
    return policy.get("schema") in (CONTEXT_POLICY_SCHEMA, NORMALIZED_POLICY_SCHEMA)


def normalized_policy(policy):
    return policy.get("schema") == NORMALIZED_POLICY_SCHEMA


def fixture_inventory():
    # This is the checked-in public fixture, never a caller-supplied root.
    root = Path(__file__).resolve().parents[4]
    fixture = root / "scripts/fixtures/agentic-repo"
    adapter = root / "scripts/bench/bench-agentic-session.py"
    files, hashes = {}, {}
    for path in sorted(fixture.rglob("*")):
        relative = path.relative_to(fixture)
        if "__pycache__" in relative.parts:
            continue
        if path.is_symlink():
            raise ValueError("hosted public fixture cannot contain symlinks")
        if path.is_dir():
            continue
        if not path.is_file():
            raise ValueError("hosted public fixture requires regular files")
        raw = path.read_bytes()
        name = relative.as_posix()
        files[name] = raw.decode("utf-8", errors="strict")
        hashes[name] = sha(raw)
    if not files or adapter.is_symlink() or not adapter.is_file():
        raise ValueError("hosted public fixture absent")
    identity = {"inventory_sha256": digest(hashes), "adapter_sha256": sources.sha256(adapter),
                "tool_policy": FIXTURE_TOOL_POLICY, "max_context_turns": 1}
    return identity, files, adapter


def fixture_identity():
    return fixture_inventory()[0]


def context_arm(arm):
    return arm.get("generation_identity_schema") in (CONTEXT_SCHEMA, NORMALIZED_SCHEMA)


def normalized_arm(arm):
    return arm.get("generation_identity_schema") == NORMALIZED_SCHEMA


def _valid_context_arm(arm):
    if not context_arm(arm):
        return (arm.get("generation_identity_schema") == SCHEMA and arm.get("generation_route") == ROUTE
                and arm.get("hosted_usage_matching") in (STRICT_USAGE, LENGTH_USAGE)
                and not any(k in arm for k in CONTEXT_FIELDS + TRIM_FIELDS))
    try:
        fixture = fixture_identity()
    except (OSError, ValueError):
        return False
    if normalized_arm(arm):
        variant = (arm.get("generation_route") == NORMALIZED_ROUTE
                   and arm.get("hosted_usage_matching") == NORMALIZED_USAGE
                   and tuple(arm.get(k) for k in TRIM_FIELDS) ==
                   (TRIM_RULE, TRIM_WHITELIST_SHA256, TRIM_BOUND))
    else:
        variant = (arm.get("generation_route") == CONTEXT_ROUTE
                   and arm.get("hosted_usage_matching") == CONTEXT_USAGE
                   and not any(k in arm for k in TRIM_FIELDS))
    return (variant and tuple(arm.get(k) for k in CONTEXT_FIELDS) ==
                (fixture["inventory_sha256"], fixture["adapter_sha256"], FIXTURE_TOOL_POLICY, 1)
            and type(arm.get("hosted_context_turn_limit")) is int)


def evidence_schema(policy):
    if normalized_policy(policy):
        return NORMALIZED_EVIDENCE_SCHEMA
    return CONTEXT_EVIDENCE_SCHEMA if context_policy(policy) else EVIDENCE_SCHEMA


def validate_policy(policy):
    keys = {"schema", "endpoint", "model_id", "provider_slug", "provider", "response_model",
            "revision", "precision", "reasoning", "max_requests", "max_total_prompt_tokens",
            "max_total_completion_tokens", "max_total_microusd", "max_call_prompt_tokens",
            "max_call_microusd", "approval", "usage_matching"}
    if isinstance(policy, dict) and context_policy(policy):
        keys.add("fixture")
        if normalized_policy(policy):
            keys.add("normalization")
    if (not isinstance(policy, dict) or set(policy) != keys
            or policy["schema"] not in (POLICY_SCHEMA, CONTEXT_POLICY_SCHEMA, NORMALIZED_POLICY_SCHEMA)
            or policy["endpoint"] != ENDPOINT or policy["revision"] != "unknown"
            or policy["precision"] != "unknown"):
        raise ValueError("hosted policy must disclose unknown provider revision/precision")
    for key in ("model_id", "provider_slug", "provider", "response_model", "approval"):
        if not isinstance(policy[key], str) or not policy[key].strip() or len(policy[key]) > 160:
            raise ValueError("hosted provider policy string missing")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_./:-]*", policy["model_id"]) or not re.fullmatch(
            r"[a-z0-9][a-z0-9_-]*", policy["provider_slug"]):
        raise ValueError("hosted model/provider slug differs")
    if context_policy(policy):
        expected_usage = NORMALIZED_USAGE if normalized_policy(policy) else CONTEXT_USAGE
        if (policy["usage_matching"] != expected_usage or policy["fixture"] != fixture_identity()
                or type(policy["fixture"]["max_context_turns"]) is not int):
            raise ValueError("hosted context policy requires exact public fixture identity")
        if normalized_policy(policy):
            norm = policy["normalization"]
            if (norm != trim_policy_binding() or
                    any(type(x) is not int for x in norm["allowed_trailing_bytes"])):
                raise ValueError("hosted normalized policy requires exact trailing ASCII layout binding")
    elif policy["usage_matching"] not in (STRICT_USAGE, LENGTH_USAGE):
        raise ValueError("hosted policy requires exact local usage counts")
    if policy["reasoning"] != {"effort": "high"}:
        raise ValueError("hosted policy must explicitly request high-effort reasoning")
    for key in ("max_requests", "max_total_prompt_tokens", "max_total_completion_tokens", "max_total_microusd",
                "max_call_prompt_tokens", "max_call_microusd"):
        if type(policy[key]) is not int or policy[key] <= 0:
            raise ValueError("hosted policy requires positive bounded usage caps")
    return policy


def policy_identity(policy):
    validate_policy(policy)
    result = {"generation_identity_schema": SCHEMA, "generation_route": ROUTE,
            "hosted_policy_sha256": digest(policy), "hosted_adapter_sha256": sources.sha256(__file__),
            "hosted_reconstruction": "local-visible-text-only",
            "hosted_usage_matching": policy["usage_matching"],
            "hosted_model": policy["model_id"], "hosted_provider": policy["provider"],
            "hosted_response_model": policy["response_model"], "hosted_revision": "unknown",
            "hosted_precision": "unknown"}
    if context_policy(policy):
        f = policy["fixture"]
        result.update(generation_identity_schema=(NORMALIZED_SCHEMA if normalized_policy(policy) else CONTEXT_SCHEMA),
                      generation_route=(NORMALIZED_ROUTE if normalized_policy(policy) else CONTEXT_ROUTE),
                      **dict(zip(CONTEXT_FIELDS, (f["inventory_sha256"], f["adapter_sha256"],
                                                 f["tool_policy"], f["max_context_turns"]))))
        if normalized_policy(policy):
            result.update(zip(TRIM_FIELDS, (TRIM_RULE, TRIM_WHITELIST_SHA256, TRIM_BOUND)))
    return result


def source_declaration(arm):
    if not valid_arm(arm):
        raise ValueError("unverified hosted generation arm")
    return {"scored_checkpoint": arm["checkpoint"], "text_checkpoint": arm["checkpoint"],
            "source_kind": "official_api", "relationship": "hosted_same_model_unverified_revision_precision",
            "evidence": {k: arm[k] for k in ("hosted_policy_sha256", "hosted_model", "hosted_provider",
                                              "hosted_response_model", "hosted_usage_matching")}}


def valid_arm(arm):
    from .qualification import IDENTITY
    from .generation_identity import has_legacy_pilot, Q256_BINDING_FIELDS
    return (isinstance(arm, dict) and arm.get("text_source") == "api"
            and _valid_context_arm(arm)
            and all(arm.get(k) == v for k, v in IDENTITY.items())
            and arm.get("endpoint") == ENDPOINT and arm.get("model_id") == arm.get("hosted_model")
            and arm.get("hosted_reconstruction") == "local-visible-text-only"
            and arm.get("hosted_revision") == arm.get("hosted_precision") == "unknown"
            and arm.get("template_kwargs") == {"preserve_thinking": True}
            and arm.get("wire_order") == "request" and arm.get("hosted_adapter_sha256") == sources.sha256(__file__)
            and sources.digest_is_sha256(arm.get("hosted_policy_sha256"))
            and all(isinstance(arm.get(k), str) and arm[k] for k in
                    ("hosted_model", "hosted_provider", "hosted_response_model"))
            and not has_legacy_pilot(arm)
            and not any(k in arm for k in ("hosted_context_used_count", "hosted_visible_used_count", "hosted_trimmed_length_used_count",
                    "generation_identity_sha256", "source_pin", "dtype",
                    "device", "do_sample", "in_request_cache", *Q256_BINDING_FIELDS)))


def resolved_request(body, policy):
    request = copy.deepcopy(body)
    request["model"] = policy["model_id"]
    request["provider"] = {"only": [policy["provider_slug"]], "allow_fallbacks": False,
                           "require_parameters": True}
    if request.pop("reasoning_effort", "high") != "high" or "reasoning" in body:
        raise ValueError("hosted recipe reasoning request differs")
    request["reasoning"] = copy.deepcopy(policy["reasoning"])
    validate_request(request, policy, preview=request.get("max_tokens") == 1)
    return request


def validate_request(request, policy, *, preview=False):
    allowed = {"model","provider","reasoning","messages","max_tokens","temperature","seed","stream",
               "tools","tool_choice","response_format"}
    if (not isinstance(request, dict) or set(request) - allowed
            or request.get("model") != policy["model_id"]
            or request.get("provider") != {"only": [policy["provider_slug"]], "allow_fallbacks": False,
                                           "require_parameters": True}
            or request.get("reasoning") != policy["reasoning"]
            or type(request.get("temperature")) not in (int, float) or request["temperature"] != 0
            or type(request.get("seed")) is not int or request["seed"] != 0
            or type(request.get("max_tokens")) is not int or request["max_tokens"] != (1 if preview else 1024)
            or request.get("stream") is not False or not isinstance(request.get("messages"), list)
            or not request["messages"] or "reasoning_effort" in request):
        raise ValueError("hosted resolved request differs from reviewed route/recipe")


def validate_response(response, policy):
    if (not isinstance(response, dict) or response.get("error")
            or response.get("model") != policy["response_model"] or response.get("provider") != policy["provider"]
            or not isinstance(response.get("id"), str) or not response["id"]
            or not isinstance(response.get("choices"), list) or len(response["choices"]) != 1):
        raise ValueError("hosted actual provider/model/response identity differs")
    choice = response["choices"][0]
    if not isinstance(choice, dict) or choice.get("finish_reason") not in ("stop", "length", "tool_calls"):
        raise ValueError("hosted incomplete or refused response")
    msg = choice.get("message")
    if not isinstance(msg, dict) or msg.get("role") != "assistant":
        raise ValueError("hosted response has no assistant message")
    if (msg.get("reasoning_content") and msg.get("reasoning")
            and msg["reasoning_content"] != msg["reasoning"]):
        raise ValueError("hosted response reasoning fields disagree")
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    content = msg.get("content") or ""
    calls = msg.get("tool_calls") or []
    if (not isinstance(reasoning, str) or not isinstance(content, str) or not isinstance(calls, list)
            or any(not isinstance(call, dict) or call.get("type") != "function"
                   or not isinstance(call.get("id"), str) or not call["id"]
                   or not isinstance(call.get("function"), dict)
                   or not isinstance(call["function"].get("name"), str)
                   or not valid_arguments(call) for call in calls)
            or not (reasoning or content or calls)):
        raise ValueError("hosted response cannot reconstruct visible text/tool call")
    if choice["finish_reason"] == "length" and calls:
        raise ValueError("hosted cut tool call cannot be labelled or executed")
    usage = response.get("usage", {})
    from decimal import Decimal, InvalidOperation, ROUND_CEILING
    try:
        cost = Decimal(str(usage["cost"]))
    except (KeyError, InvalidOperation, TypeError):
        raise ValueError("hosted response lacks accounted cost") from None
    if (not cost.is_finite() or cost < 0
            or any(type(usage.get(k)) is not int or usage[k] <= 0
                   for k in ("prompt_tokens", "completion_tokens"))
            or usage["completion_tokens"] > 1024):
        raise ValueError("hosted usage invalid")
    details = usage.get("completion_tokens_details")
    if (not isinstance(details, dict) or type(details.get("reasoning_tokens")) is not int
            or not 0 <= details["reasoning_tokens"] <= usage["completion_tokens"]
            or (bool(reasoning.strip()) != bool(details["reasoning_tokens"]))):
        raise ValueError("hosted reasoning usage missing or hidden")
    message = {"role": "assistant", "content": content, "reasoning_content": reasoning, "tool_calls": calls}
    amounts = (usage["prompt_tokens"], usage["completion_tokens"],
               int((cost * 1_000_000).to_integral_value(rounding=ROUND_CEILING)))
    if amounts[0] > policy["max_call_prompt_tokens"] or amounts[2] > policy["max_call_microusd"]:
        raise ValueError("hosted actual per-call usage exceeded the reviewed ceiling")
    return choice, message, amounts


def public_wire(body):
    validate_public_metadata(body)
    wire = ordered(body)
    if re.search(rb"/(?:home|mnt|root|tmp)/|\b(?:raptor|kakapo|cassowary|maxq|ostrich|dodo|emu|kiwi|rhea|moa)\b",
                 wire, re.I):
        raise ValueError("hosted wire contains private-host path or hostname")
    return wire


def fixture_result(request, message, policy):
    """Only the pinned public fixture; never Workspace.execute or subprocesses."""
    identity, files, adapter = fixture_inventory()
    if not context_policy(policy) or policy["fixture"] != identity:
        raise ValueError("hosted public fixture binding differs")
    calls = message["tool_calls"]
    if len(calls) != 1:
        raise ValueError("hosted context requires exactly one tool call")
    call = calls[0]
    function = call["function"]
    name = function["name"]
    if (set(call) not in ({"type", "function", "id"}, {"type", "function", "id", "index"})
            or ("index" in call and (type(call["index"]) is not int or call["index"] != 0))
            or set(function) != {"name", "arguments"}
            or name not in ("read_file", "list_dir") or not isinstance(function["arguments"], str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,160}", call["id"])):
        raise ValueError("hosted context requires one supported structured read-only call")
    spec = importlib.util.spec_from_file_location("_hosted_public_fixture_adapter", adapter)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    offered = [tool for tool in request.get("tools", []) if tool.get("function", {}).get("name") == name]
    if offered != [{"type": "function", "function": {"name": name, **module.TOOL_SCHEMAS[name]}}]:
        raise ValueError("hosted context tool offer differs from pinned fixture schema")
    if any(call["id"] == item.get("tool_call_id") or
           any(call["id"] == prior.get("id") for prior in item.get("tool_calls", []) or [])
           for item in request["messages"]):
        raise ValueError("hosted context duplicate tool identity")
    args = unique_json(function["arguments"])
    if (not isinstance(args, dict) or "path" not in args
            or set(args) - ({"path", "start_line", "end_line"} if name == "read_file" else {"path"})):
        raise ValueError("hosted context fixture argument shape differs")
    path = args["path"]
    if (not isinstance(path, str) or not path or path != path.strip() or "\\" in path
            or (path != "." and any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) or part in (".", "..")
                                     for part in path.split("/")))):
        raise ValueError("hosted context fixture path is not canonical and relative")
    workspace = module.Workspace(files=files)
    if name == "read_file":
        if path not in files:
            raise ValueError("hosted context fixture file absent")
        n = len(files[path].splitlines())
        start, end = args.get("start_line", 1), args.get("end_line", n)
        if type(start) is not int or type(end) is not int or not 1 <= start <= end <= n:
            raise ValueError("hosted context fixture line range differs")
        output = workspace.read_file(**args)
    else:
        if path != "." and not any(file.startswith(path + "/") for file in files):
            raise ValueError("hosted context fixture directory absent")
        output = workspace.list_dir(**args)
    # Preserve the visible raw arguments string, not an invented remote protocol.
    assistant = copy.deepcopy(message)
    # Response transport position is not part of the assistant request schema.
    assistant["tool_calls"][0].pop("index", None)
    result = {"role": "tool", "tool_call_id": call["id"], "content": output}
    return assistant, result


def context_continuation(renderer, request, message, policy, prefix):
    assistant, result = fixture_result(request, message, policy)
    following = copy.deepcopy(request)
    following["messages"] += [assistant, result]
    validate_request(following, policy)
    # Verify public text and literal controls before any caller may send it.
    wire = public_wire(following)
    tokenizer = renderer.tokenizer
    for text in (assistant["tool_calls"][0]["function"]["arguments"], result["content"]):
        if ("\ufffd" in text or list(tokenizer.tokenize_segment(text, allow_special=True)) !=
                list(tokenizer.tokenize_segment(text, allow_special=False))):
            raise ValueError("hosted context fixture text contains ambiguous controls")
    next_prompt = renderer.prompt(following)
    if next_prompt[:len(prefix)] != prefix or len(next_prompt) <= len(prefix):
        raise ValueError("hosted context continuation rewrites native history")
    if (len(next_prompt) > policy["max_call_prompt_tokens"]
            or len(next_prompt) + following["max_tokens"] > MAX_TOKENS):
        raise ValueError("hosted context continuation exceeds bound")
    proof = {"fixture": policy["fixture"], "assistant_sha256": digest(assistant),
             "result_sha256": digest(result), "next_wire_sha256": sha(wire),
             "next_prompt_tokens": len(next_prompt), "next_prompt_ids_sha256": digest(next_prompt)}
    return following, proof


def _completion_extent(full, kept, suffix_spans, *, mode):
    suffix = full[len(kept):]
    return {"mode": mode, "full_local_completion_tokens": len(full),
            "retained_local_completion_tokens": len(kept),
            "synthesized_suffix_tokens": len(suffix),
            "synthesized_suffix_ids_sha256": digest(suffix),
            "synthesized_suffix_segments": [
                {"tag": segment.tag, "allow_special": segment.allow_special,
                 "trainable": segment.trainable, "ownership": "local-synthesized-context",
                 "token_count": len(tokens),
                 "ids_sha256": digest(tokens)}
                for segment, tokens in suffix_spans]}


def _length_reasoning_prefix(tokenizer, encoder, message, usage, request, full, spans):
    """Prove the exact reasoning-only cap-truncated native prefix.

    No count offset or arbitrary trim: the pinned encoder's final nonempty
    segment stream must be one byte-exact returned reasoning data segment,
    followed by precisely its known historical-turn closure controls. The
    controls are local synthesis and are not part of retained generated IDs.
    A length cut after content or within a tool is not this proved geometry.
    """
    reasoning = message["reasoning_content"]
    if (not reasoning or reasoning != reasoning.strip() or message["content"]
            or message["tool_calls"] or len(spans) != 4
            or usage["completion_tokens"] != request["max_tokens"]
            or usage["completion_tokens_details"]["reasoning_tokens"] != usage["completion_tokens"]):
        raise ValueError("hosted length reasoning-prefix geometry differs")
    data, tokens = spans[0]
    visible_ids = list(tokenizer.tokenize_segment(reasoning, allow_special=False))
    if (data.tag != "asst/think" or data.allow_special or not data.trainable
            or data.text != reasoning or tokens != visible_ids
            or tokenizer.decode(visible_ids, skip_special_tokens=False) != reasoning
            or len(visible_ids) != usage["completion_tokens"]):
        raise ValueError("hosted length visible reasoning is not an exact token prefix")
    native = sys.modules[type(encoder).__module__]
    closure = (("asst/think", native.THINK_C, True),
               ("asst/role", native.IM_END, True),
               ("asst/role", "\n", False))
    suffix_spans = spans[1:]
    for (segment, suffix_ids), (tag, text, trainable) in zip(suffix_spans, closure):
        if (segment.tag != tag or segment.text != text or not segment.allow_special
                or segment.trainable != trainable or not suffix_ids
                or suffix_ids != list(tokenizer.tokenize_segment(text, allow_special=True))):
            raise ValueError("hosted length closure controls differ from pinned native suffix")
    suffix = [token for _, segment_ids in suffix_spans for token in segment_ids]
    if full != visible_ids + suffix:
        raise ValueError("hosted length closure is not an exact native suffix")
    return visible_ids, _completion_extent(full, visible_ids, suffix_spans,
                                           mode="length-reasoning-prefix-local-closure")


def _normalized_reasoning_prefix(tokenizer, encoder, choice, message, usage, request, full, spans):
    """Prove raw visible prefix and exact trailing layout-byte deletion.

    Called exclusively for policy/4 when native trim would change reasoning;
    failure never falls through to the ordinary full-count branch.
    """
    raw = message["reasoning_content"]
    retained = raw.rstrip()
    details = choice["message"].get("reasoning_details")
    detail_ok = (details is None or details == [] or
                 (isinstance(details, list) and len(details) == 1 and isinstance(details[0], dict)
                  and set(details[0]) == {"type", "text", "format", "index"}
                  and details[0]["type"] == "reasoning.text" and details[0]["text"] == raw
                  and details[0]["format"] == "unknown" and type(details[0]["index"]) is int
                  and details[0]["index"] == 0))
    if (choice["finish_reason"] != "length" or not raw or not retained or retained == raw
            or raw.lstrip() != raw or message["content"] or message["tool_calls"]
            or choice["message"].get("refusal") or not detail_ok
            or usage["completion_tokens"] != request["max_tokens"]
            or usage["completion_tokens_details"]["reasoning_tokens"] != usage["completion_tokens"]):
        raise ValueError("hosted normalized trailing reasoning-prefix geometry differs")
    trailing = raw[len(retained):]
    raw_b, retained_b, trailing_b = (s.encode("utf-8", errors="strict") for s in (raw, retained, trailing))
    if (not trailing_b or raw_b != retained_b + trailing_b
            or any(byte not in TRIM_WHITELIST for byte in trailing_b)):
        raise ValueError("hosted normalized trailing bytes are outside ASCII layout whitelist")
    visible_ids, retained_ids, trailing_ids = (
        list(tokenizer.tokenize_segment(s, allow_special=False)) for s in (raw, retained, trailing))
    if (len(visible_ids) != usage["completion_tokens"] or not retained_ids or not trailing_ids
            or visible_ids != retained_ids + trailing_ids
            or tokenizer.decode(visible_ids, skip_special_tokens=False) != raw
            or tokenizer.decode(retained_ids, skip_special_tokens=False) != retained
            or tokenizer.decode(trailing_ids, skip_special_tokens=False) != trailing):
        raise ValueError("hosted normalized raw/retained/trailing token prefix proof differs")
    if len(spans) != 4:
        raise ValueError("hosted normalized native retained segment geometry differs")
    data, tokens = spans[0]
    if (data.tag != "asst/think" or data.allow_special or not data.trainable
            or data.text != retained or tokens != retained_ids):
        raise ValueError("hosted normalized native retained segment differs")
    native = sys.modules[type(encoder).__module__]
    closure = (("asst/think", native.THINK_C, True),
               ("asst/role", native.IM_END, True),
               ("asst/role", "\n", False))
    suffix_spans = spans[1:]
    for (segment, suffix_ids), (tag, text, trainable) in zip(suffix_spans, closure):
        if (segment.tag != tag or segment.text != text or not segment.allow_special
                or segment.trainable != trainable or not suffix_ids
                or suffix_ids != list(tokenizer.tokenize_segment(text, allow_special=True))):
            raise ValueError("hosted normalized pinned native closure differs")
    suffix = [token for _, segment_ids in suffix_spans for token in segment_ids]
    if full != retained_ids + suffix:
        raise ValueError("hosted normalized native retained prefix/closure differs")
    def piece(data, ids, byte_span, token_span):
        return {"utf8_bytes": len(data), "bytes_sha256": sha(data),
                "token_count": len(ids), "ids_sha256": digest(ids),
                "byte_span": byte_span, "token_span": token_span}
    extent = _completion_extent(full, retained_ids, suffix_spans, mode=NORMALIZED_EXTENT_MODE)
    extent.update({
        "provider_reported_completion_tokens": usage["completion_tokens"],
        "provider_reported_reasoning_tokens": usage["completion_tokens_details"]["reasoning_tokens"],
        "requested_max_tokens": request["max_tokens"],
        "normalization": {
            "kind": TRIM_RULE, "allowed_trailing_byte_classes_sha256": TRIM_WHITELIST_SHA256,
            "tail_observed_byte_class_counts_sha256": digest(sorted(Counter(trailing_b).items())),
            "tail_bound": TRIM_BOUND, "leading_removed_empty": True,
            "raw": piece(raw_b, visible_ids, [0, len(raw_b)], [0, len(visible_ids)]),
            "retained": piece(retained_b, retained_ids, [0, len(retained_b)], [0, len(retained_ids)]),
            "trailing_removed": piece(trailing_b, trailing_ids, [len(retained_b), len(raw_b)],
                                      [len(retained_ids), len(visible_ids)]),
        },
    })
    return retained_ids, extent, retained


def reconstruct(renderer, request, response, policy):
    """Exact local prefix check; label visible data, never template wrappers/tools."""
    validate_request(request, policy)
    if context_policy(policy):
        public_wire(request)
    choice, message, _ = validate_response(response, policy)
    offered = {tool.get("function", {}).get("name") for tool in request.get("tools", [])}
    if any(call["function"]["name"] not in offered for call in message["tool_calls"]):
        raise ValueError("hosted response called an unoffered tool")
    if context_policy(policy) and choice["finish_reason"] == "tool_calls":
        fixture_result(request, message, policy)
    tokenizer = renderer.tokenizer
    if not qwen4_native(tokenizer):
        raise ValueError("hosted reconstruction requires pinned native tokenizer")
    visible_texts = (message["reasoning_content"], message["content"])
    for text in visible_texts:
        # Python JSON can represent lone UTF-16 surrogates; some tokenizers
        # replace them before encoding. Refuse before either field is tokenized.
        try:
            text.encode("utf-8", errors="strict")
        except UnicodeEncodeError:
            raise ValueError("hosted visible text is not strictly UTF-8 encodable") from None
        # Lossy provider detokenization at a partial UTF-8 boundary can
        # fabricate a replacement-character token with the same token count.
        if "\ufffd" in text:
            raise ValueError("hosted visible text contains ambiguous replacement character")
    for text in visible_texts:
        if (list(tokenizer.tokenize_segment(text, allow_special=True)) !=
                list(tokenizer.tokenize_segment(text, allow_special=False))):
            raise ValueError("hosted visible text contains literal special markers")
    module = sys.modules[type(tokenizer).__module__]
    encoder = module.Qwen4ChatEncoder(tokenizer)
    prompt = renderer.prompt(request)
    full = renderer.completion(request, message)
    reasoning_count = len(tokenizer.tokenize_segment(message["reasoning_content"].strip(), allow_special=False))
    usage = response["usage"]
    # /4 alone permits a proved trailing reasoning trim. Dispatch it before
    # the ordinary count path, even if removed IDs numerically cancel closure.
    normalized = normalized_policy(policy)
    if normalized and message["content"] != message["content"].strip():
        raise ValueError("hosted normalized policy refuses content trimming")
    normalize_reasoning = normalized and message["reasoning_content"] != message["reasoning_content"].strip()
    if (usage["prompt_tokens"] != len(prompt)
            or (not normalize_reasoning and usage["completion_tokens_details"]["reasoning_tokens"] != reasoning_count)):
        raise ValueError("hosted provider/local token usage differs")
    messages = normalized_messages(request["messages"] + [message])
    parts = encoder.encode(messages, tools=request.get("tools"), add_generation_prompt=False,
                           **renderer.template_options(request))
    ids, roles, spans = [], [], []
    prompt_crosses_segment = False
    for segment in parts:
        tokens = list(tokenizer.tokenize_segment(segment.text, allow_special=segment.allow_special))
        start = len(ids)
        ids.extend(tokens)
        if tokens:
            if start >= len(prompt):
                spans.append((segment, tokens))
            elif len(ids) > len(prompt):
                prompt_crosses_segment = True
        # Never infer what the provider emitted for syntax or a normalized tool body.
        visible = (message["reasoning_content"] if segment.tag == "asst/think" else
                   message["content"] if segment.tag == "asst/content" else "")
        gen = (not segment.allow_special and segment.trainable and bool(segment.text)
               and segment.text == visible.strip())
        roles.extend(["gen" if gen else "ctx"] * len(tokens))
    if ids != prompt + full:
        raise ValueError("hosted native segment reconstruction differs")
    is_context = context_policy(policy) and choice["finish_reason"] == "tool_calls"
    if context_policy(policy) and (bool(message["tool_calls"]) != is_context
            or choice["message"].get("refusal") or choice["message"].get("reasoning_details")
            and not message["reasoning_content"]):
        raise ValueError("hosted context finish/tool envelope differs")
    if normalize_reasoning:
        if prompt_crosses_segment:
            raise ValueError("hosted normalized prompt crosses native segment boundary")
        generated, extent, retained = _normalized_reasoning_prefix(
            tokenizer, encoder, choice, message, usage, request, full, spans)
        if roles[len(prompt):len(prompt)+len(generated)] != ["gen"] * len(generated):
            raise ValueError("hosted normalized retained visible roles differ")
        if any(role != "ctx" for role in roles[len(prompt)+len(generated):]):
            raise ValueError("hosted normalized synthesized closure is not context")
        # Only the normalized retained message is available for local history;
        # discarded raw whitespace remains in the immutable raw response.
        message = {**message, "reasoning_content": retained}
    elif is_context:
        if prompt_crosses_segment:
            raise ValueError("hosted context prompt crosses native segment boundary")
        _, continuation = context_continuation(renderer, request, message, policy, prompt + full)
        generated = full
        extent = {**_completion_extent(full, full, [], mode="structured-tool-context-only"),
                  "provider_reported_completion_tokens": usage["completion_tokens"],
                  "local_context_tokens": len(full), "fixture_continuation": continuation}
        # Even observable reasoning coexisting with a structured call is context.
        roles[len(prompt):] = ["ctx"] * len(full)
    elif usage["completion_tokens"] == len(full):
        generated = full
        extent = _completion_extent(full, full, [], mode=(
            "length-full-native-render-count-match" if choice["finish_reason"] == "length"
            else "full-native-completion"))
    elif policy["usage_matching"] in (LENGTH_USAGE, CONTEXT_USAGE, NORMALIZED_USAGE) and choice["finish_reason"] == "length":
        if prompt_crosses_segment:
            raise ValueError("hosted length prompt crosses native segment boundary")
        generated, extent = _length_reasoning_prefix(tokenizer, encoder, message, usage, request, full, spans)
        if roles[len(prompt):len(prompt)+len(generated)] != ["gen"] * len(generated):
            raise ValueError("hosted length visible reasoning roles differ")
        if any(role != "ctx" for role in roles[len(prompt)+len(generated):]):
            raise ValueError("hosted length synthesized closure is not context")
    else:
        raise ValueError("hosted provider/local token usage differs")
    mask = roles[len(prompt):len(prompt)+len(generated)]
    if not generated or len(generated) > request["max_tokens"] or len(prompt)+len(generated) > MAX_TOKENS:
        raise ValueError("hosted reconstruction extent differs")
    if context_policy(policy) and not is_context and "gen" not in mask:
        raise ValueError("hosted context policy requires actual visible generation on non-tool turns")
    return prompt, generated, mask, message, choice["finish_reason"], extent


def decode_record(record, policy, *, require_usable=True):
    if (not isinstance(record, dict) or set(record) != {"policy_sha256", "request_b64", "request_sha256",
            "response_b64", "response_sha256", "utc"} or record["policy_sha256"] != digest(policy)
            or not isinstance(record["utc"], str)):
        raise ValueError("hosted record binding differs")
    request = base64.b64decode(record["request_b64"], validate=True)
    response = base64.b64decode(record["response_b64"], validate=True)
    if sha(request) != record["request_sha256"] or sha(response) != record["response_sha256"]:
        raise ValueError("hosted raw wire digest differs")
    try:
        timestamp = datetime.datetime.fromisoformat(record["utc"])
    except ValueError:
        raise ValueError("hosted raw receipt UTC timestamp invalid") from None
    if timestamp.utcoffset() != datetime.timedelta(0):
        raise ValueError("hosted raw receipt requires UTC")
    body = unique_json(request)
    if ordered(body) != request:
        raise ValueError("hosted ordered wire encoding differs")
    validate_request(body, policy)
    if require_usable:
        raw = unique_json(response)
        validate_response(raw, policy)
        return body, raw
    return body, response


def _write(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as out:
        out.write(canonical(value) + b"\n")
        out.flush()
        os.fsync(out.fileno())
    dir_fd = os.open(Path(path).parent, os.O_DIRECTORY | os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


@contextmanager
def cache_lock(directory):
    with (directory / "hosted.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def read_json(path):
    return unique_json(path.read_bytes())


def attempt_record(wire, policy, sequence):
    return {"sequence": sequence, "policy_sha256": digest(policy),
            "request_sha256": sha(wire), "request_b64": base64.b64encode(wire).decode(),
            "utc": utc_now()}


def response_record(attempt, raw):
    return {**{k: attempt[k] for k in ("policy_sha256", "request_sha256", "request_b64")},
            "response_b64": base64.b64encode(raw).decode(), "response_sha256": sha(raw), "utc": utc_now()}


def attempt_body(attempt, policy):
    if (not isinstance(attempt, dict) or set(attempt) !=
            {"sequence", "policy_sha256", "request_sha256", "request_b64", "utc"}
            or type(attempt["sequence"]) is not int or attempt["sequence"] < 0):
        raise ValueError("hosted attempt binding differs")
    # Reuse strict wire validation, including the UTC timestamp.
    wire, _ = decode_record(response_record(attempt, b"") | {"utc": attempt["utc"]},
                            policy, require_usable=False)
    return wire


def receipt_amounts(raw, policy):
    """Account rejected responses independently of their textual usability.

    Missing/untrusted usage is conservatively charged the approved per-call
    limits. Over-ceiling observed usage is retained and blocks new calls.
    """
    from decimal import Decimal, InvalidOperation, ROUND_CEILING
    cap = [policy["max_call_prompt_tokens"], 1024, policy["max_call_microusd"]]
    try:
        usage = unique_json(raw)["usage"]
        p, c = usage["prompt_tokens"], usage["completion_tokens"]
        cost = Decimal(str(usage["cost"]))
        if (type(p) is not int or type(c) is not int or min(p,c) <= 0
                or not cost.is_finite() or cost < 0):
            return cap
        return [p, c, int((cost * 1_000_000).to_integral_value(rounding=ROUND_CEILING))]
    except (ValueError, KeyError, TypeError, InvalidOperation):
        return cap


def classify_receipt(renderer, attempt, record, resolution, policy):
    request = attempt_body(attempt, policy)
    if resolution is not None:
        if (record is not None or not isinstance(resolution, dict)
                or set(resolution) != {"request_sha256", "approval", "disposition", "utc"}
                or resolution["request_sha256"] != attempt["request_sha256"]
                or resolution["disposition"] != "abandoned-charge-ceilings-no-retry"
                or not isinstance(resolution["approval"], str) or not resolution["approval"].strip()):
            raise ValueError("hosted failed attempt resolution differs")
        # Timestamp validation without implying a response was received.
        attempt_body({**attempt, "utc": resolution["utc"]}, policy)
        return "abandoned", None, receipt_amounts(b"", policy)
    if record is None:
        return "unresolved", None, receipt_amounts(b"", policy)
    body, raw_bytes = decode_record(record, policy, require_usable=False)
    if (ordered(body) != ordered(request) or record["request_sha256"] != attempt["request_sha256"]
            or datetime.datetime.fromisoformat(record["utc"]) < datetime.datetime.fromisoformat(attempt["utc"])):
        raise ValueError("hosted actual attempt/response association differs")
    amounts = receipt_amounts(raw_bytes, policy)
    try:
        raw = unique_json(raw_bytes)
        result = reconstruct(renderer, request, raw, policy)
    except (ValueError, TypeError, KeyError, UnicodeError):
        return "rejected", None, amounts
    status = "context-only" if result[5]["mode"] == "structured-tool-context-only" else "usable"
    return status, (result, raw), amounts


def validate_context_opening(request, policy):
    """Fresh user/fixture input, including one exact seeded public read-only pair.

    The original held-out A01 recipe already has a deterministic fixture
    read_file result in its opening context. This is not a hosted receipt and
    cannot label gen rows. No arbitrary assistant text or fabricated tool
    result is allowed by the context schema.
    """
    messages = request["messages"]
    def initial(m):
        return (isinstance(m, dict) and set(m) == {"role", "content"}
                and m["role"] in ("system", "user") and isinstance(m["content"], str))
    split = next((i for i,m in enumerate(messages) if not initial(m)), len(messages))
    if not any(m["role"] == "user" for m in messages[:split]):
        raise ValueError("hosted context opening cannot supply unreceipted assistant/tool history")
    suffix = messages[split:]
    if not suffix:
        return
    if (len(suffix) != 2 or not isinstance(suffix[0], dict)
            or set(suffix[0]) != {"role", "content", "reasoning_content", "tool_calls"}
            or suffix[0]["role"] != "assistant" or suffix[0]["content"] != ""
            or suffix[0]["reasoning_content"] != "" or not isinstance(suffix[0]["tool_calls"], list)
            or len(suffix[0]["tool_calls"]) != 1):
        raise ValueError("hosted context opening cannot supply unreceipted assistant/tool history")
    prefix = copy.deepcopy(request)
    prefix["messages"] = messages[:split]
    call = suffix[0]["tool_calls"][0]
    if (not isinstance(call, dict) or call.get("type") != "function"
            or not isinstance(call.get("id"), str) or not isinstance(call.get("function"), dict)
            or not isinstance(call["function"].get("name"), str)):
        raise ValueError("hosted context opening cannot supply unreceipted assistant/tool history")
    assistant, result = fixture_result(prefix, suffix[0], policy)
    if suffix != [assistant, result]:
        raise ValueError("hosted context seeded fixture result differs")


def validate_ledger(rows, policy, renderer, *, requested=False, allow_unresolved=False, next_request=None):
    seen, responses, index = set(), set(), {}
    limits_per_call = [policy["max_call_prompt_tokens"], 1024, policy["max_call_microusd"]]
    spent = [0, 0, 0]
    pending, stopped = None, False
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != {"attempt", "response", "resolution", "status", "accounted"}:
            raise ValueError("hosted ledger row differs")
        a = row["attempt"]
        if a["sequence"] != i or a["request_sha256"] in seen:
            raise ValueError("hosted ordered attempts duplicate or incomplete")
        if context_policy(policy):
            if stopped or (pending is not None and a["request_sha256"] != pending):
                raise ValueError("hosted context ledger stopped or continuation wire differs")
            if pending is None:
                validate_context_opening(attempt_body(a, policy), policy)
        seen.add(a["request_sha256"])
        status, usable, amounts = classify_receipt(renderer, a, row["response"], row["resolution"], policy)
        if (row["status"] != status or row["accounted"] != amounts
                or not all(type(x) is int for x in row["accounted"])):
            raise ValueError("hosted receipt classification differs from replay")
        if row["response"] is not None:
            try:
                raw = unique_json(base64.b64decode(row["response"]["response_b64"], validate=True))
                rid = raw.get("id") if isinstance(raw, dict) else None
            except (ValueError, UnicodeError):
                rid = None
            if isinstance(rid, str) and rid:
                if rid in responses:
                    raise ValueError("duplicate hosted response identity")
                responses.add(rid)
        if any(x>lim for x,lim in zip(amounts, limits_per_call)):
            raise ValueError("hosted actual per-call usage exceeded the reviewed ceiling")
        if status == "unresolved" and not allow_unresolved:
            raise ValueError("hosted unresolved attempt; stop, do not retry")
        if context_policy(policy):
            if pending is not None and status == "context-only":
                raise ValueError("hosted context continuation turn limit reached; stop")
            pending = (usable[0][5]["fixture_continuation"]["next_wire_sha256"]
                       if status == "context-only" else None)
            stopped = status in ("rejected", "unresolved", "abandoned")
        if usable is not None:
            index[a["request_sha256"]] = (*usable, row["response"])
        spent = [x+y for x,y in zip(spent, amounts)]
    if context_policy(policy) and requested:
        if stopped or next_request is None or (pending is not None and sha(ordered(next_request)) != pending):
            raise ValueError("hosted context ledger stopped or continuation wire differs")
        if pending is None:
            validate_context_opening(next_request, policy)
    extra = [policy["max_call_prompt_tokens"], 1024, policy["max_call_microusd"]] if requested else [0,0,0]
    limits = [policy["max_total_prompt_tokens"], policy["max_total_completion_tokens"], policy["max_total_microusd"]]
    if (len(rows)+int(requested) > policy["max_requests"]
            or any(x+y > lim for x,y,lim in zip(spent,extra,limits))):
        raise ValueError("hosted policy budget exhausted")
    return index, spent


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class HostedClient(APIClient):
    """Strict policy-bound raw receipt client. Default replay-only."""
    def __init__(self, renderer, cache, *, identity, policy, key_file=None, live=False, timeout=1800):
        validate_policy(policy)
        self.policy = policy
        self.live = live
        if live != (key_file is not None):
            raise ValueError("hosted live acquisition requires an explicit private key file only in live mode")
        self.directory = Path(cache)
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.policy_file = self.directory / "policy.json"
        if self.policy_file.exists():
            if self.policy_file.read_bytes() != canonical(policy) + b"\n":
                raise ValueError("hosted cache policy differs")
        else:
            if any(self.directory.iterdir()):
                raise ValueError("hosted cache requires a dedicated empty directory")
            _write(self.policy_file, policy)
        super().__init__(renderer, cache, checkpoint=sources.CHECKPOINT, family="qwen4_moe",
            base=ENDPOINT.removesuffix("/chat/completions"), model=policy["model_id"],
            key_file=key_file or self.directory/".no-live-key", timeout=timeout, retries=0,
            identity={**identity, **policy_identity(policy)}, wire_order="request")
        self.used = set()
        self._context_live_wire = None

    def resolved_request(self, body):
        return resolved_request(body, self.policy), None

    def wire_bytes(self, body):
        return ordered(body)

    def transport(self, request):
        # No redirects, no automatic retries; only the bound endpoint is used.
        return urllib.request.build_opener(_NoRedirect()).open(request, timeout=self.timeout)

    def public_wire(self, body):
        return public_wire(body)

    def fixture_continuation(self, body, chat, tokens):
        """Build only the exact sealed deterministic continuation, not generic tools."""
        gen = chat["generation_provenance"]
        if not context_policy(self.policy) or gen.get("receipt_status") != "context-only":
            raise ValueError("hosted continuation requires a context-only receipt")
        request, _ = self.resolved_request(body)
        if sha(ordered(request)) != gen["request_sha256"]:
            raise ValueError("hosted context continuation opening wire differs")
        message = {"role": "assistant", "content": chat["content"],
                   "reasoning_content": chat["reasoning"], "tool_calls": chat["tool_calls"]}
        following, proof = context_continuation(self.renderer, request, message, self.policy, tokens)
        if proof != gen["reconstruction_extent"]["fixture_continuation"]:
            raise ValueError("hosted context continuation proof differs")
        # Keep the generic request fields/order for resolved_request.
        generic = copy.deepcopy(body)
        generic["messages"] = following["messages"]
        if ordered(self.resolved_request(generic)[0]) != ordered(following):
            raise ValueError("hosted context continuation resolved wire differs")
        return generic

    def request(self, body):
        if not self.live:
            raise ValueError("hosted replay-only mode")
        validate_request(body, self.policy)
        wire = self.public_wire(body)
        if context_policy(self.policy):
            if self._context_live_wire != sha(wire):
                raise ValueError("hosted context transport requires once-only durable attempt")
            self._context_live_wire = None
        if stat.S_IMODE(self.key_file.stat().st_mode) != 0o600:
            raise ValueError("hosted API key file must have mode 0600")
        key = self.key_file.read_text().strip()
        if not re.fullmatch(r"[A-Za-z0-9._-]+", key) or key.encode() in wire:
            raise ValueError("hosted key missing or present in wire payload")
        request = urllib.request.Request(ENDPOINT, wire,
                    {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        try:
            with self.transport(request) as response:
                raw = response.read()
        except urllib.error.HTTPError as error:
            # An error body is an actual receipt unless it echoes the secret.
            try:
                raw = error.read()
            except Exception:
                raise ValueError("hosted error receipt unavailable; unresolved attempt") from None
            finally:
                error.close()
        except Exception:
            raise ValueError("hosted transport failed; unresolved attempt, no retry") from None
        try:
            decoded = unique_json(raw)
            decoded_text = json.dumps(decoded, ensure_ascii=False)
        except (ValueError, UnicodeError):
            decoded_text = ""
        if key.encode() in raw or key in decoded_text:
            # Never persist an echoed credential. Keep the unresolved attempt
            # and require audited abandonment before any subsequent acquisition.
            raise ValueError("hosted response quarantined for credential echo; unresolved attempt") from None
        return raw

    def records(self):
        attempts = {}
        for path in self.directory.glob("*.attempt"):
            a = read_json(path)
            attempt_body(a, self.policy)
            key = a["request_sha256"]
            if path.name != key+".attempt":
                raise ValueError("hosted cache filename differs from wire identity")
            attempts[key] = a
        for suffix in (".response.json", ".resolution.json"):
            if any(p.name.removesuffix(suffix) not in attempts for p in self.directory.glob("*"+suffix)):
                raise ValueError("hosted receipt without attempt")
        rows = []
        for key, a in sorted(attempts.items(), key=lambda pair: pair[1]["sequence"]):
            path = self.directory/(key+".response.json")
            record = read_json(path) if path.exists() else None
            path = self.directory/(key+".resolution.json")
            resolution = read_json(path) if path.exists() else None
            status, _, amounts = classify_receipt(self.renderer, a, record, resolution, self.policy)
            rows.append({"attempt":a, "response":record, "resolution":resolution,
                         "status":status, "accounted":amounts})
        return rows

    def check_usage(self, *, requested=False, next_request=None):
        return validate_ledger(self.records(), self.policy, self.renderer, requested=requested,
                               next_request=next_request)

    def resolve_abandoned(self, request_sha256, *, approval):
        """Immutable operator-approved abandonment; reserve ceilings, no retry."""
        if not isinstance(approval, str) or not approval.strip():
            raise ValueError("hosted abandonment requires audited approval")
        validate_public_metadata(approval)
        with cache_lock(self.directory):
            rows = self.records()
            row = next((x for x in rows if x["attempt"]["request_sha256"] == request_sha256), None)
            if row is None or row["status"] != "unresolved":
                raise ValueError("hosted attempt is not unresolved")
            _write(self.directory/(request_sha256+".resolution.json"),
                   {"request_sha256":request_sha256, "approval":approval, "utc":utc_now(),
                    "disposition":"abandoned-charge-ceilings-no-retry"})

    def __call__(self, body):
        with cache_lock(self.directory):
            return self._turn(body)

    def _turn(self, body):
        request, _ = self.resolved_request(body)
        wire = self.wire_bytes(request)
        key = sha(wire)
        attempt_path = self.directory/(key+".attempt")
        if not attempt_path.exists():
            if not self.live:
                raise ValueError("missing hosted raw receipt; replay-only mode")
            if len(self.renderer.prompt(request)) > self.policy["max_call_prompt_tokens"]:
                raise ValueError("hosted local prompt exceeds reviewed call ceiling")
            self.public_wire(request)
            self.check_usage(requested=True, next_request=request)
            a = attempt_record(wire, self.policy, len(self.records()))
            _write(attempt_path, a)
            if context_policy(self.policy):
                self._context_live_wire = key
            try:
                raw = self.request(request)
            finally:
                self._context_live_wire = None
            _write(self.directory/(key+".response.json"), response_record(a, raw))
        index, _ = self.check_usage()
        if key not in index:
            raise ValueError("hosted receipt rejected or abandoned; never use or retry")
        result, raw, record = index[key]
        prompt, generated, mask, message, finish, extent = result
        self.used.add(key)
        provenance = {**policy_identity(self.policy), "request_sha256": key,
                      "raw_response_sha256": record["response_sha256"], "response_id": raw["id"],
                      "provider": raw["provider"], "response_model": raw["model"], "usage": raw["usage"],
                      "local_prompt_tokens": len(prompt), "local_completion_tokens": len(generated),
                      "finish_reason": finish, "date": record["utc"],
                      "reconstruction_extent": extent,
                      "prompt_ids_sha256": digest(prompt), "generated_ids_sha256": digest(generated),
                      "generated_roles_sha256": digest(mask)}
        if context_policy(self.policy):
            provenance["receipt_status"] = ("context-only" if extent["mode"] == "structured-tool-context-only"
                                            else "usable")
        result = self.result(request, generated, message, provenance)
        result["probe"]["generated_roles"] = mask
        return result

    def seal(self, directory, panel, snapshot):
        # Seal all actual receipts including rejected and abandoned attempts even
        # if the subsequent qualification fails. No key or transport headers.
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        with cache_lock(self.directory):
            records = self.records()
        _write(directory/"hosted-policy.json", self.policy)
        _write(directory/"hosted-generation.json", {"schema":evidence_schema(self.policy), "set_sha256":panel["set_sha256"],
                  "policy_sha256":digest(self.policy), "records":records, "used":sorted(self.used)})
        tok = directory/"hosted-tokenizer"
        tok.mkdir()
        from .qualification import IDENTITY
        for name, expected in {**IDENTITY["tokenizer_files"], "config.json": IDENTITY["config_sha256"]}.items():
            raw = (Path(snapshot)/name).read_bytes()
            if sha(raw) != expected:
                raise ValueError("hosted reconstruction tokenizer source differs")
            with (tok/name).open("xb") as out:
                out.write(raw)
        validate_receipts(directory, panel, self.policy, read_json(directory/"hosted-generation.json"))


def turn_evidence(chat):
    probe, gen = chat["probe"], chat["generation_provenance"]
    keys = ("request_sha256", "raw_response_sha256", "prompt_ids_sha256",
            "generated_ids_sha256", "generated_roles_sha256", "reconstruction_extent")
    if context_arm(gen):
        keys += ("receipt_status",)
    return {key: gen[key] for key in keys}


def validate_receipts(directory, panel, policy, evidence):
    from checkpoint_tokenizer import load_tokenizer, tokenizer_identity
    from .qualification import IDENTITY
    if (evidence.get("schema") != evidence_schema(policy) or evidence.get("policy_sha256") != digest(policy)
            or evidence.get("set_sha256") != panel["set_sha256"]
            or not isinstance(evidence.get("records"), list)
            or not isinstance(evidence.get("used"), list) or sorted(set(evidence["used"])) != evidence["used"]
            or not valid_arm(panel.get("generation_arm", {}))
            or any(panel["generation_arm"].get(k) != v for k,v in policy_identity(policy).items())):
        raise ValueError("hosted evidence identity differs")
    directory = Path(directory)
    tok = directory/"hosted-tokenizer"
    if (any(not (tok / name).is_file() or sources.sha256(tok/name) != digest
            for name,digest in {**IDENTITY["tokenizer_files"], "config.json": IDENTITY["config_sha256"]}.items())
            or tokenizer_identity(tok)["tokenizer_sha256"] != IDENTITY["tokenizer_sha256"]):
        raise ValueError("hosted evidence native tokenizer differs")
    renderer = ChatRenderer(load_tokenizer(tok, chat=True))
    records = evidence["records"]
    usable, _ = validate_ledger(records, policy, renderer)
    index = {k: (result[0], result[1], result[2], record, raw, result[5])
             for k,(result,raw,record) in usable.items()}
    if context_policy(policy) and (
            any(r["status"] not in ("usable", "context-only") for r in records)
            or set(evidence["used"]) != set(index)):
        raise ValueError("hosted context panel requires all successful receipts, no discarded attempts")
    validate_window_receipts(panel, policy, index, evidence["used"])
    geometry = {"hosted_receipt_count": len(records), "hosted_used_count": len(evidence["used"]),
                **policy_identity(policy)}
    if context_policy(policy):
        context_count = sum(index[k][5]["mode"] == "structured-tool-context-only" for k in evidence["used"])
        geometry.update(hosted_context_used_count=context_count,
                        hosted_visible_used_count=len(evidence["used"]) - context_count)
        if normalized_policy(policy):
            geometry["hosted_trimmed_length_used_count"] = sum(
                index[k][5]["mode"] == NORMALIZED_EXTENT_MODE for k in evidence["used"])
    return geometry


def validate_window_receipts(panel, policy, index, used):
    """Bind mask claims only to the usable receipts surviving exact replay."""
    if any(key not in index for key in used):
        raise ValueError("hosted used receipt absent")
    referenced = set()
    context_referenced = set()
    for window in panel["windows"]:
        claimed = {i for i,r in enumerate(window["roles"]) if r == "gen"}
        if window["id"] == "legacy" or window["block"] == "C":
            if claimed:
                raise ValueError("hosted legacy/plain code rows are context only")
            continue
        p = window.get("provenance", {})
        turns = p.get("turns", [])
        if (p.get("engine") != "api" or not isinstance(turns, list) or not 1 <= len(turns) <= 8
                or p.get("scored_end_turn") != len(turns)
                or p.get("scored_generated") != window["roles"][window["score_from"]:].count("gen")):
            raise ValueError("hosted window turn provenance differs")
        if context_policy(policy) and len(turns) not in (1, 2):
            raise ValueError("hosted context window may contain at most one continuation")
        covered = set()
        for i, t in enumerate(turns):
            key = t.get("request_sha256")
            if key not in index or key not in used:
                raise ValueError("hosted window turn receipt absent")
            if context_policy(policy) and key in referenced:
                raise ValueError("hosted context window cannot reuse a receipt")
            referenced.add(key)
            prompt, generated, mask, record, raw, reconstruction_extent = index[key]
            if (t.get("prompt_tokens") != len(prompt) or t.get("generated_tokens") != len(generated)
                    or t.get("raw_response_sha256") != record["response_sha256"]
                    or t.get("prompt_ids_sha256") != digest(prompt) or t.get("generated_ids_sha256") != digest(generated)
                    or t.get("generated_roles_sha256") != digest(mask)
                    or t.get("reconstruction_extent") != reconstruction_extent):
                raise ValueError("hosted turn IDs/roles differ from replay")
            if reconstruction_extent["mode"] == NORMALIZED_EXTENT_MODE:
                if (not normalized_policy(policy) or i != len(turns)-1
                        or any(r != "gen" for r in mask)):
                    raise ValueError("hosted normalized receipt must be final visible turn")
            if context_policy(policy):
                is_context = reconstruction_extent["mode"] == "structured-tool-context-only"
                if (t.get("receipt_status") != ("context-only" if is_context else "usable")
                        or (len(turns) == 2 and i == 0 and not is_context)):
                    raise ValueError("hosted context receipt status differs")
                if is_context:
                    if (key in context_referenced or i != 0 or len(turns) != 2 or any(r != "ctx" for r in mask)
                            or turns[i+1].get("request_sha256") != reconstruction_extent["fixture_continuation"]["next_wire_sha256"]
                            or turns[i+1].get("prompt_ids_sha256") != reconstruction_extent["fixture_continuation"]["next_prompt_ids_sha256"]
                            or window["tokens"][:len(prompt)+len(generated)] != prompt+generated):
                        raise ValueError("hosted context receipt must be exact conditioned prefix before visible turn")
                    context_referenced.add(key)
            prefix_end = len(prompt) + len(generated)
            retained = window["tokens"][:prefix_end] == prompt + generated
            expected = {len(prompt)+j for j,r in enumerate(mask) if r=="gen"}
            # Earlier rewritten turns cannot establish any gen labels; unchanged
            # turns can lose all labels when an intermediate renderer rewrites history.
            if retained or i == len(turns)-1:
                actual = set(range(len(prompt),prefix_end)) & claimed
                if (not retained or actual & covered
                        or ((actual or i == len(turns)-1) and actual != expected)):
                    raise ValueError("hosted claimed generated role extent differs")
                covered |= actual
        last = turns[-1]["request_sha256"]
        _, retained_ids, retained_mask, record, raw, reconstruction_extent = index[last]
        gen = p.get("generation", {})
        expected_completion = raw["usage"]["completion_tokens"]
        if normalized_policy(policy) and reconstruction_extent["mode"] == NORMALIZED_EXTENT_MODE:
            norm = reconstruction_extent["normalization"]
            if (reconstruction_extent["provider_reported_completion_tokens"] != expected_completion
                    or reconstruction_extent["provider_reported_reasoning_tokens"] != raw["usage"]["completion_tokens_details"]["reasoning_tokens"]
                    or reconstruction_extent["requested_max_tokens"] != expected_completion
                    or norm["raw"]["token_count"] != expected_completion
                    or norm["retained"]["token_count"] != len(retained_ids)
                    or norm["retained"]["ids_sha256"] != digest(retained_ids)
                    or len(retained_mask) != len(retained_ids) or any(r != "gen" for r in retained_mask)):
                raise ValueError("hosted normalized final raw/retained count proof differs")
            expected_completion = len(retained_ids)
        if (covered != claimed or (context_policy(policy) and gen.get("receipt_status") != "usable")
                or gen.get("request_sha256") != last
                or gen.get("raw_response_sha256") != record["response_sha256"]
                or gen.get("provider") != raw["provider"] or gen.get("response_id") != raw["id"]
                or gen.get("response_model") != raw["model"] or gen.get("usage") != raw["usage"]
                or gen.get("local_prompt_tokens") != raw["usage"]["prompt_tokens"]
                or gen.get("local_completion_tokens") != expected_completion
                or gen.get("reconstruction_extent") != reconstruction_extent
                or gen.get("finish_reason") != raw["choices"][0]["finish_reason"]
                or gen.get("date") != record["utc"]
                or any(gen.get(k) != turns[-1].get(k) for k in ("prompt_ids_sha256","generated_ids_sha256","generated_roles_sha256"))
                or any(gen.get(k) != v for k,v in policy_identity(policy).items())):
            raise ValueError("hosted final turn provenance differs")
    if not referenced:
        raise ValueError("hosted generated panel missing actual turn receipts")
    if context_policy(policy):
        # A context-only receipt cannot be used independently of its visible successor.
        if referenced != set(used) or any(index[k][5]["mode"] == "structured-tool-context-only" and k not in context_referenced for k in used):
            raise ValueError("hosted context receipt missing conditioned window")
