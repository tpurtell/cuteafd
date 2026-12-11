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
WIRE_FREE_POLICY_SCHEMA = "cuteafd.qwen4_moe.hosted-policy/5"
WIRE_FREE_SCHEMA = "cuteafd.qwen4_moe.hosted-own-text/4"
WIRE_FREE_EVIDENCE_SCHEMA = "cuteafd.qwen4_moe.hosted-evidence/5"
WIRE_FREE_ROUTE = "openrouter-visible-text-native-local-render-wire-tool-free"
WIRE_FREE_USAGE = "exact-wire-tool-free-visible-native-segments"
WIRE_FREE_TOOL_POLICY = "none-wire-tool-free"
WIRE_FREE_RECIPE = "hosted-wire-tool-free-ad/1"
WIRE_FREE_VERSION_SUFFIX = "-hosted-wire-tool-free-ad-1"
WIRE_FREE_DEVIATION_SCHEMA = "cuteafd.qwen4_moe.hosted-wire-tool-free-deviation/1"
WIRE_FREE_FIELDS = ("hosted_deviation_manifest_sha256", "hosted_recipe_identity_sha256")
WIRE_FREE_IDS = tuple(f"{block}{i:02d}" for block,n in (("a",26),("b",12),("d",6),("e",9)) for i in range(n))
STOP_NATIVE_MODE = "stop-exact-trainable-prefix-local-historical-separator"
MID_CONTENT_MODE = "length-visible-reasoning-content-exact-native-prefix"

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


def wire_free_policy(policy):
    return policy.get("schema") == WIRE_FREE_POLICY_SCHEMA


def normalization_policy(policy):
    return normalized_policy(policy) or wire_free_policy(policy)


def complete_receipt_policy(policy):
    return context_policy(policy) or wire_free_policy(policy)


def wire_free_recipe_version(deviation_hash):
    if not sources.digest_is_sha256(deviation_hash):
        raise ValueError("wire-free deviation digest differs")
    rules = {"id": WIRE_FREE_RECIPE, "max_turns_per_window": 1,
             "wire_tool_policy": WIRE_FREE_TOOL_POLICY, "scored_end": "last-512-native-positions",
             "trailing_context": "standard-v2-exact-context", "json_validity": "provenance-only",
             "deviation_manifest_sha256": deviation_hash}
    return {**rules, "sha256": digest(rules)}


def wire_free_fixture_identity():
    return {**fixture_identity(), "tool_policy": WIRE_FREE_TOOL_POLICY, "max_context_turns": 0}


def validate_deviation_manifest(manifest, policy=None):
    from .qualification import IDENTITY
    required = {"schema", "id", "fixture_inventory_sha256", "fixture_adapter_sha256",
                "native_tokenizer_sha256", "cases"}
    fixture = wire_free_fixture_identity()
    if (not isinstance(manifest, dict) or set(manifest) != required
            or manifest["schema"] != WIRE_FREE_DEVIATION_SCHEMA or manifest["id"] != WIRE_FREE_RECIPE
            or manifest["fixture_inventory_sha256"] != fixture["inventory_sha256"]
            or manifest["fixture_adapter_sha256"] != fixture["adapter_sha256"]
            or manifest["native_tokenizer_sha256"] != IDENTITY["tokenizer_sha256"]
            or not isinstance(manifest["cases"], list)
            or any(not isinstance(c, dict) for c in manifest["cases"])
            or [c.get("id") for c in manifest["cases"]] != list(WIRE_FREE_IDS)):
        raise ValueError("wire-free deviation manifest identity or exact case inventory differs")
    case_fields = {"id", "body_sha256", "ordered_request_sha256", "native_prompt_ids_sha256",
                   "native_prompt_tokens", "bucket"}
    for c in manifest["cases"]:
        if (set(c) != case_fields or any(not sources.digest_is_sha256(c[k]) for k in
                  ("body_sha256", "ordered_request_sha256", "native_prompt_ids_sha256"))
                or type(c["native_prompt_tokens"]) is not int or not 1 <= c["native_prompt_tokens"] <= MAX_TOKENS
                or c["bucket"] not in ("0-2K", "2-8K", "8-16K")):
            raise ValueError("wire-free precommitted case geometry differs")
        if c["id"].startswith("a"):
            i = int(c["id"][1:])
            if c["bucket"] != ("0-2K" if i < 8 else "2-8K" if i < 20 else "8-16K"):
                raise ValueError("wire-free precommitted A stratum differs")
    if len({c["ordered_request_sha256"] for c in manifest["cases"]}) != len(WIRE_FREE_IDS):
        raise ValueError("wire-free precommit repeats request")
    if policy is not None and (not wire_free_policy(policy)
            or digest(manifest) != policy["deviation_manifest_sha256"]
            or wire_free_recipe_version(digest(manifest))["sha256"] != policy["recipe_identity_sha256"]):
        raise ValueError("wire-free deviation manifest differs from policy binding")
    return manifest


def validate_wire_free_panel_identity(panel, policy):
    manifest = validate_deviation_manifest(panel.get("recipe", {}).get("deviation_manifest"), policy)
    if (panel["recipe"].get("version") != wire_free_recipe_version(digest(manifest))
            or not isinstance(panel.get("version"), str)
            or not panel["version"].endswith(WIRE_FREE_VERSION_SUFFIX)):
        raise ValueError("wire-free recipe identity or set version differs")
    return manifest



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


def wire_free_arm(arm):
    return arm.get("generation_identity_schema") == WIRE_FREE_SCHEMA



def _valid_context_arm(arm):
    if wire_free_arm(arm):
        try:
            fixture = wire_free_fixture_identity()
        except (OSError, ValueError):
            return False
        return (arm.get("generation_route") == WIRE_FREE_ROUTE and arm.get("hosted_usage_matching") == WIRE_FREE_USAGE
                and tuple(arm.get(k) for k in CONTEXT_FIELDS) ==
                    (fixture["inventory_sha256"], fixture["adapter_sha256"], WIRE_FREE_TOOL_POLICY, 0)
                and type(arm.get("hosted_context_turn_limit")) is int
                and tuple(arm.get(k) for k in TRIM_FIELDS) == (TRIM_RULE, TRIM_WHITELIST_SHA256, TRIM_BOUND)
                and all(sources.digest_is_sha256(arm.get(k)) for k in WIRE_FREE_FIELDS)
                and arm["hosted_recipe_identity_sha256"] == wire_free_recipe_version(
                    arm["hosted_deviation_manifest_sha256"])["sha256"])
    if any(k in arm for k in WIRE_FREE_FIELDS):
        return False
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
    if wire_free_policy(policy):
        return WIRE_FREE_EVIDENCE_SCHEMA
    if normalized_policy(policy):
        return NORMALIZED_EVIDENCE_SCHEMA
    return CONTEXT_EVIDENCE_SCHEMA if context_policy(policy) else EVIDENCE_SCHEMA


def validate_policy(policy):
    keys = {"schema", "endpoint", "model_id", "provider_slug", "provider", "response_model",
            "revision", "precision", "reasoning", "max_requests", "max_total_prompt_tokens",
            "max_total_completion_tokens", "max_total_microusd", "max_call_prompt_tokens",
            "max_call_microusd", "approval", "usage_matching"}
    if isinstance(policy, dict) and complete_receipt_policy(policy):
        keys.add("fixture")
        if normalization_policy(policy):
            keys.add("normalization")
        if wire_free_policy(policy):
            keys.update(("deviation_manifest_sha256", "recipe_identity_sha256"))
    if (not isinstance(policy, dict) or set(policy) != keys
            or policy["schema"] not in (POLICY_SCHEMA, CONTEXT_POLICY_SCHEMA, NORMALIZED_POLICY_SCHEMA, WIRE_FREE_POLICY_SCHEMA)
            or policy["endpoint"] != ENDPOINT or policy["revision"] != "unknown"
            or policy["precision"] != "unknown"):
        raise ValueError("hosted policy must disclose unknown provider revision/precision")
    for key in ("model_id", "provider_slug", "provider", "response_model", "approval"):
        if not isinstance(policy[key], str) or not policy[key].strip() or len(policy[key]) > 160:
            raise ValueError("hosted provider policy string missing")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_./:-]*", policy["model_id"]) or not re.fullmatch(
            r"[a-z0-9][a-z0-9_-]*", policy["provider_slug"]):
        raise ValueError("hosted model/provider slug differs")
    if wire_free_policy(policy):
        if (policy["usage_matching"] != WIRE_FREE_USAGE or policy["fixture"] != wire_free_fixture_identity()
                or policy["model_id"] != "qwen/qwen4-35b-a3b" or policy["response_model"] != policy["model_id"]
                or policy["provider"] != "Alibaba" or policy["provider_slug"] != "alibaba"
                or type(policy["fixture"]["max_context_turns"]) is not int
                or not sources.digest_is_sha256(policy["deviation_manifest_sha256"])
                or policy["recipe_identity_sha256"] != wire_free_recipe_version(policy["deviation_manifest_sha256"])["sha256"]):
            raise ValueError("wire-free policy requires exact deviation/fixture identity")
        norm = policy["normalization"]
        if norm != trim_policy_binding() or any(type(x) is not int for x in norm["allowed_trailing_bytes"]):
            raise ValueError("wire-free policy requires exact trailing ASCII layout binding")
    elif context_policy(policy):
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
    if wire_free_policy(policy) and (
            policy["max_requests"] != len(WIRE_FREE_IDS)
            or policy["max_total_completion_tokens"] != 1024 * len(WIRE_FREE_IDS)
            or policy["max_call_prompt_tokens"] > 20000
            or policy["max_total_prompt_tokens"] > policy["max_call_prompt_tokens"] * len(WIRE_FREE_IDS)
            or policy["max_total_microusd"] > 2500000
            or policy["max_call_microusd"] * len(WIRE_FREE_IDS) > policy["max_total_microusd"]):
        raise ValueError("wire-free policy requires exact 53-call aggregate ceiling")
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
    if wire_free_policy(policy):
        f = policy["fixture"]
        result.update(generation_identity_schema=WIRE_FREE_SCHEMA, generation_route=WIRE_FREE_ROUTE,
                      **dict(zip(CONTEXT_FIELDS, (f["inventory_sha256"], f["adapter_sha256"],
                                                 WIRE_FREE_TOOL_POLICY, 0))))
        result.update(zip(TRIM_FIELDS, (TRIM_RULE, TRIM_WHITELIST_SHA256, TRIM_BOUND)))
        result.update(zip(WIRE_FREE_FIELDS, (policy["deviation_manifest_sha256"], policy["recipe_identity_sha256"])))
    elif context_policy(policy):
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
    if wire_free_policy(policy):
        if (set(request) != {"model", "provider", "reasoning", "messages", "max_tokens", "temperature", "seed", "stream"}
                or any(not isinstance(m, dict) or set(m) != {"role", "content"}
                       or m["role"] not in ("system", "user") or not isinstance(m["content"], str)
                       for m in request["messages"])
                or not any(m["role"] == "user" for m in request["messages"])):
            raise ValueError("wire-free request forbids wire injections and previous assistant/tool turns")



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
    if wire_free_policy(policy) and (calls or choice["finish_reason"] == "tool_calls"
            or msg.get("refusal") or ("tool_calls" in msg and msg["tool_calls"] not in (None, []))):
        raise ValueError("wire-free response cannot contain tool envelope or refusal")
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
    # Keep separate defenses even where the later native segment, byte
    # concatenation and role-mask checks would also refuse malformed data.
    # These prove empty leading span, exact raw pieces, native ownership and
    # visible extent independently rather than accepting a numeric offset.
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


def _wire_free_details(choice, message):
    """Wire-free accepts only observable visible data, never opaque details."""
    raw = choice["message"]
    for key in ("reasoning", "reasoning_content", "content"):
        if raw.get(key) is not None and not isinstance(raw[key], str):
            raise ValueError("wire-free visible response fields must be text")
    if ("reasoning" in raw and "reasoning_content" in raw
            and raw["reasoning"] is not None and raw["reasoning_content"] is not None
            and raw["reasoning"] != raw["reasoning_content"]):
        raise ValueError("wire-free visible reasoning fields differ")
    details = raw.get("reasoning_details")
    if details is None or details == []:
        return
    if (not isinstance(details, list) or len(details) != 1 or not isinstance(details[0], dict)
            or set(details[0]) != {"type", "text", "format", "index"}
            or details[0]["type"] != "reasoning.text" or details[0]["format"] != "unknown"
            or type(details[0]["index"]) is not int or details[0]["index"] != 0
            or not message["reasoning_content"] or details[0]["text"] != message["reasoning_content"]):
        raise ValueError("wire-free response contains unobservable reasoning details")


def _wire_free_native_completion(tokenizer, encoder, choice, message, usage, request, full, spans):
    """Exact structural reconciliation, no provider-native ID/control claim.

    Observed stop convention (master19166): provider counts the historical
    trainable prefix, not the terminal nontrainable newline. Keep the complete
    local historical rendering including newline, with every control labelled
    ctx. Mid-content length uses the exact visible prefix through content;
    only the terminal historical closure is locally synthesized. That latter
    mode is structural proof-first (not an empirical provider convention).
    No +/- offsets. Any other provider count/trim or native geometry is RED.
    """
    reasoning, content = message["reasoning_content"], message["content"]
    if reasoning != reasoning.strip() or content != content.strip():
        raise ValueError("wire-free stop or mid-content length refuses outer visible trimming")
    native = sys.modules[type(encoder).__module__]
    expected = []
    if reasoning:
        expected.append(("asst/think", reasoning, False, True))
    expected.append(("asst/think", native.THINK_C, True, True))
    if content:
        expected.append(("asst/content", content, False, True))
    expected.extend((("asst/role", native.IM_END, True, True), ("asst/role", "\n", True, False)))
    if len(spans) != len(expected):
        raise ValueError("wire-free exact native segment inventory differs")
    segment_proofs, all_ids, all_roles = [], [], []
    byte_cursor = 0
    for (seg, ids), (tag, text, allowed, trainable) in zip(spans, expected):
        raw_b = text.encode("utf-8", errors="strict")
        expected_ids = list(tokenizer.tokenize_segment(text, allow_special=allowed))
        if ((seg.tag, seg.text, seg.allow_special, seg.trainable) != (tag, text, allowed, trainable)
                or not ids or ids != expected_ids
                or tokenizer.decode(ids, skip_special_tokens=False).encode("utf-8", errors="strict") != raw_b):
            raise ValueError("wire-free exact native segment bytes/IDs/flags differ")
        segment_proofs.append({"tag": tag, "allow_special": allowed, "trainable": trainable,
            "token_span": [len(all_ids), len(all_ids)+len(ids)], "byte_span": [byte_cursor, byte_cursor+len(raw_b)],
            "utf8_bytes": len(raw_b), "bytes_sha256": sha(raw_b), "ids_sha256": digest(ids),
            "ownership": "local-structural-context" if allowed else "visible-data"})
        all_ids.extend(ids)
        all_roles.extend(["ctx" if allowed else "gen"]*len(ids))
        byte_cursor += len(raw_b)
    if all_ids != full:
        raise ValueError("wire-free exact native full completion differs")
    R = list(tokenizer.tokenize_segment(reasoning, allow_special=False))
    C = list(tokenizer.tokenize_segment(content, allow_special=False))
    if usage["completion_tokens_details"]["reasoning_tokens"] != len(R):
        raise ValueError("wire-free raw reasoning count differs")
    finish = choice["finish_reason"]
    if finish == "stop":
        # Trainable flags prove the counted local structural prefix, but do
        # not label the template controls as visible provider-generated data.
        prefix_end = len(full) - len(spans[-1][1])
        if not all(x.trainable for x,_ in spans[:-1]) or spans[-1][0].trainable:
            raise ValueError("wire-free stop historical separator ownership differs")
        if usage["completion_tokens"] != prefix_end:
            raise ValueError("wire-free stop exact trainable prefix count differs")
        kept, roles = full, all_roles
        extent = _completion_extent(full, full, [], mode=STOP_NATIVE_MODE)
        extent["historical_separator"] = segment_proofs[-1]
    elif finish == "length" and content:
        prefix_end = len(full) - sum(len(ids) for _,ids in spans[-2:])
        if usage["completion_tokens"] != request["max_tokens"] or usage["completion_tokens"] != prefix_end:
            raise ValueError("wire-free mid-content length exact visible prefix count differs")
        kept, roles = full[:prefix_end], all_roles[:prefix_end]
        extent = _completion_extent(full, kept, spans[-2:], mode=MID_CONTENT_MODE)
    else:
        raise ValueError("wire-free unsupported native finish geometry")
    extent.update({"provider_reported_completion_tokens": usage["completion_tokens"],
                   "provider_reported_reasoning_tokens": usage["completion_tokens_details"]["reasoning_tokens"],
                   "provider_accounted_native_prefix_tokens": prefix_end,
                   "requested_max_tokens": request["max_tokens"],
                   "raw_visible_reasoning_tokens": len(R), "raw_visible_content_tokens": len(C),
                   "raw_reasoning_bytes_sha256": sha(reasoning.encode()), "raw_content_bytes_sha256": sha(content.encode()),
                   "native_segment_proof": segment_proofs,
                   "provider_native_ids_attested": False})
    return kept, roles, extent


def reconstruct(renderer, request, response, policy):
    """Exact local prefix check; label visible data, never template wrappers/tools."""
    validate_request(request, policy)
    if complete_receipt_policy(policy):
        public_wire(request)
    choice, message, _ = validate_response(response, policy)
    if wire_free_policy(policy):
        _wire_free_details(choice, message)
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
    normalized = normalization_policy(policy)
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
    elif wire_free_policy(policy) and (choice["finish_reason"] == "stop" or message["content"]):
        if prompt_crosses_segment:
            raise ValueError("wire-free native prompt crosses segment boundary")
        generated, expected_mask, extent = _wire_free_native_completion(
            tokenizer, encoder, choice, message, usage, request, full, spans)
        if roles[len(prompt):len(prompt)+len(generated)] != expected_mask:
            raise ValueError("wire-free exact visible/control mask differs")
    elif wire_free_policy(policy):
        if prompt_crosses_segment:
            raise ValueError("wire-free length prompt crosses segment boundary")
        generated, extent = _length_reasoning_prefix(tokenizer, encoder, message, usage, request, full, spans)
        if roles[len(prompt):len(prompt)+len(generated)] != ["gen"]*len(generated):
            raise ValueError("wire-free length visible reasoning roles differ")
        if any(r != "ctx" for r in roles[len(prompt)+len(generated):]):
            raise ValueError("wire-free length synthesized closure is not context")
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
    retained_cap = request["max_tokens"]
    if wire_free_policy(policy) and extent["mode"] == STOP_NATIVE_MODE:
        retained_cap += extent["historical_separator"]["token_span"][1] - extent["historical_separator"]["token_span"][0]
    if not generated or len(generated) > retained_cap or len(prompt)+len(generated) > MAX_TOKENS:
        raise ValueError("hosted reconstruction extent differs")
    if complete_receipt_policy(policy) and not is_context and "gen" not in mask:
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


def wire_free_visible_split(raw, extent, mask):
    provider_r = raw["usage"]["completion_tokens_details"]["reasoning_tokens"]
    if extent["mode"] in (STOP_NATIVE_MODE, MID_CONTENT_MODE):
        reasoning, content = extent["raw_visible_reasoning_tokens"], extent["raw_visible_content_tokens"]
    else:
        reasoning, content = mask.count("gen"), 0
    if reasoning + content != mask.count("gen"):
        raise ValueError("wire-free visible split differs from exact role mask")
    return {"provider_reasoning_tokens": provider_r, "visible_reasoning_tokens": reasoning,
            "visible_content_tokens": content, "generated_tokens": mask.count("gen"),
            "context_tokens": mask.count("ctx")}


def _wire_free_capture_metering(attempt, record, policy):
    """Receipt integrity and spend, independent of semantic usability.

    Capture continues past a semantically rejected response only after these
    exact route/identity/record/usage guards pass. Never call reconstruct()
    or use model output to select another body during capture.
    """
    from decimal import Decimal, InvalidOperation, ROUND_CEILING
    request = attempt_body(attempt, policy)
    body, raw_bytes = decode_record(record, policy, require_usable=False)
    if (ordered(body) != ordered(request) or record["request_sha256"] != attempt["request_sha256"]
            or datetime.datetime.fromisoformat(record["utc"]) < datetime.datetime.fromisoformat(attempt["utc"])):
        raise ValueError("wire-free actual attempt/response association differs")
    raw = unique_json(raw_bytes)
    if (not isinstance(raw, dict) or raw.get("error") or raw.get("provider") != policy["provider"]
            or raw.get("model") != policy["response_model"] or not isinstance(raw.get("id"), str)
            or not raw["id"].strip()):
        raise ValueError("wire-free capture provider/model/response identity differs")
    usage = raw.get("usage")
    if (not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] <= 0
            for k in ("prompt_tokens", "completion_tokens"))):
        raise ValueError("wire-free capture metered usage unavailable")
    try:
        cost = Decimal(str(usage["cost"]))
    except (KeyError, InvalidOperation, TypeError):
        raise ValueError("wire-free capture metered cost unavailable") from None
    if not cost.is_finite() or cost < 0:
        raise ValueError("wire-free capture metered cost invalid")
    amounts = [usage["prompt_tokens"], usage["completion_tokens"],
               int((cost * 1_000_000).to_integral_value(rounding=ROUND_CEILING))]
    if any(n>cap for n,cap in zip(amounts, (policy["max_call_prompt_tokens"],1024,policy["max_call_microusd"]))):
        raise ValueError("wire-free capture per-call ceiling exceeded")
    return raw["id"], amounts


def _wire_free_generic(request):
    # Canonical body hash independent of provider/routing insertion order;
    # ordered resolved wire is separately bound byte-for-byte.
    return {**{k:v for k,v in request.items() if k not in ("provider", "reasoning")},
            "model": sources.CHECKPOINT, "reasoning_effort": "high"}


def _validate_wire_free_case(case, request, renderer, policy):
    from fidelity_windows import bucket
    validate_request(request, policy)
    raw = public_wire(request)
    ids = renderer.prompt(request)
    if (sha(raw) != case["ordered_request_sha256"] or digest(_wire_free_generic(request)) != case["body_sha256"]
            or len(ids) != case["native_prompt_tokens"] or digest(ids) != case["native_prompt_ids_sha256"]):
        raise ValueError("wire-free exact precommitted request/native prompt differs")
    # Real accepted score_from is checked again against the window. The
    # precommit's worst native context includes exact control geometry in
    # the recipe plan; this shared guard independently bounds raw request.
    if len(ids) > policy["max_call_prompt_tokens"] or len(ids)+1024 > MAX_TOKENS:
        raise ValueError("wire-free precommitted prompt exceeds context/call cap")
    if bucket(len(ids)) != case["bucket"]:
        raise ValueError("wire-free precommitted opening stratum differs")
    return ids


def _validate_wire_free_capture_journal(manifest, policy, renderer, precommit, capture, records):
    """Bind complete durable capture to exact scheduled raw bytes before qualification."""
    validate_deviation_manifest(manifest,policy)
    fields = {"schema","policy_sha256","deviation_manifest","ordered_bodies_b64",
              "ordered_wires_b64","created_utc"}
    if (not isinstance(precommit,dict) or set(precommit)!=fields
            or precommit["schema"]!="cuteafd.qwen4_moe.wire-free-capture-precommit/1"
            or precommit["policy_sha256"]!=digest(policy) or precommit["deviation_manifest"]!=manifest
            or not isinstance(precommit["ordered_bodies_b64"],list) or not isinstance(precommit["ordered_wires_b64"],list)
            or len(precommit["ordered_bodies_b64"])!=len(WIRE_FREE_IDS)
            or len(precommit["ordered_wires_b64"])!=len(WIRE_FREE_IDS)
            or len(records)!=len(WIRE_FREE_IDS)):
        raise ValueError("wire-free exact complete capture precommit differs")
    created = datetime.datetime.fromisoformat(precommit["created_utc"])
    if created.tzinfo is None:
        raise ValueError("wire-free capture precommit timestamp differs")
    seen_responses = set()
    for sequence,(case,b64,wb64,row) in enumerate(zip(manifest["cases"],precommit["ordered_bodies_b64"],
                                      precommit["ordered_wires_b64"],records)):
        a,r = row["attempt"],row["response"]
        if r is None or row["resolution"] is not None or a["sequence"]!=sequence:
            raise ValueError("wire-free capture requires every ordered actual response")
        rid,amounts = _wire_free_capture_metering(a,r,policy)
        if rid in seen_responses or amounts!=row["accounted"]:
            raise ValueError("wire-free capture journal response identity or metering differs")
        seen_responses.add(rid)
        body_raw = base64.b64decode(b64,validate=True)
        wire_raw = base64.b64decode(wb64,validate=True)
        body = unique_json(body_raw)
        req = resolved_request(body,policy)
        if (ordered(body)!=body_raw or ordered(req)!=wire_raw or wb64!=a["request_b64"]
                or digest(body)!=case["body_sha256"] or sha(wire_raw)!=case["ordered_request_sha256"]
                or created>datetime.datetime.fromisoformat(a["utc"])):
            raise ValueError("wire-free precommitted ordered body/wire differs from actual attempt")
        _validate_wire_free_case(case,req,renderer,policy)
    expected_rows = [{"id":case["id"],"sequence":i,"request_sha256":r["attempt"]["request_sha256"],
                      "raw_response_sha256":r["response"]["response_sha256"],"accounted":r["accounted"],
                      "status":"captured"} for i,(case,r) in enumerate(zip(manifest["cases"],records))]
    expected = {"schema":"cuteafd.qwen4_moe.wire-free-capture-ledger/1","policy_sha256":digest(policy),
                "deviation_manifest_sha256":digest(manifest),"complete":True,"rows":expected_rows,
                "accounted":[sum(r["accounted"][i] for r in records) for i in range(3)],"halt":None}
    if (capture!=expected or any(actual>cap for actual,cap in zip(expected["accounted"],
            (policy["max_total_prompt_tokens"],policy["max_total_completion_tokens"],policy["max_total_microusd"])))):
        raise ValueError("wire-free actual complete capture accounting journal differs")


def validate_ledger(rows, policy, renderer, *, requested=False, allow_unresolved=False, next_request=None):
    if wire_free_policy(policy) and (requested or allow_unresolved or len(rows) != len(WIRE_FREE_IDS)):
        raise ValueError("wire-free strict offline ledger requires every scheduled capture")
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
        if wire_free_policy(policy):
            if row["response"] is None or row["resolution"] is not None:
                raise ValueError("wire-free strict offline ledger requires actual responses")
            _wire_free_capture_metering(a, row["response"], policy)
        status, usable, amounts = classify_receipt(renderer, a, row["response"], row["resolution"], policy)
        if (row["status"] != status or row["accounted"] != amounts
                or not all(type(x) is int for x in row["accounted"])):
            raise ValueError("hosted receipt classification differs from replay")
        if wire_free_policy(policy) and status != "usable":
            raise ValueError("wire-free captured panel contains semantically invalid receipt")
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
        if complete_receipt_policy(self.policy):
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

    def capture_precommitted(self, manifest, bodies):
        """Once-only acquisition of the 53 bound requests, independent of usability.

        This does not qualify a panel; strict offline replay is a separate
        path. Durable attempt/response and metering journal retained even RED.
        No resuming, retrying or selecting a body from a provider response.
        """
        if not wire_free_policy(self.policy) or not self.live:
            raise ValueError("wire-free capture requires explicit live precommitted policy")
        p = self.policy
        validate_deviation_manifest(manifest, p)
        if not isinstance(bodies, list) or len(bodies) != len(WIRE_FREE_IDS):
            raise ValueError("wire-free precommit requires all 53 fixed bodies before call one")
        requests = []
        for case, body in zip(manifest["cases"], bodies):
            if (not isinstance(body, dict) or body.get("model") != sources.CHECKPOINT
                    or body.get("reasoning_effort") != "high" or digest(body) != case["body_sha256"]):
                raise ValueError("wire-free generic body differs from precommit")
            req, _ = self.resolved_request(body)
            _validate_wire_free_case(case, req, self.renderer, p)
            requests.append(req)
        reserve = [p["max_call_prompt_tokens"],1024,p["max_call_microusd"]]
        limits = [p["max_total_prompt_tokens"],p["max_total_completion_tokens"],p["max_total_microusd"]]
        # All planned calls must have a conservative ceiling reservation.
        if any(cap*len(requests)>limit for cap,limit in zip(reserve,limits)):
            raise ValueError("wire-free precommit cannot reserve all scheduled calls")
        with cache_lock(self.directory):
            if {q.name for q in self.directory.iterdir()} != {"policy.json","hosted.lock"}:
                raise ValueError("wire-free capture requires fresh cache; never resume or retry")
            _write(self.directory/"wire-free-precommit.json", {
                "schema":"cuteafd.qwen4_moe.wire-free-capture-precommit/1",
                "policy_sha256":digest(p), "deviation_manifest":manifest, "created_utc":utc_now(),
                "ordered_bodies_b64":[base64.b64encode(ordered(b)).decode() for b in bodies],
                "ordered_wires_b64":[base64.b64encode(ordered(r)).decode() for r in requests]})
            rows, spent, seen_responses = [], [0,0,0], set()
            halt = None
            for case, req in zip(manifest["cases"], requests):
                if any(x+y>cap for x,y,cap in zip(spent,reserve,limits)):
                    halt = "wire-free aggregate reservation exhausted"
                    break
                wire = public_wire(req)
                a = attempt_record(wire,p,len(rows))
                key = a["request_sha256"]
                _write(self.directory/(key+".attempt"),a)
                r = None
                amounts = reserve.copy()
                try:
                    self._context_live_wire = key
                    raw_bytes = self.request(req)
                    r = response_record(a,raw_bytes)
                    _write(self.directory/(key+".response.json"),r)
                    amounts = receipt_amounts(raw_bytes,p)  # actual or conservative cap
                    rid, checked_amounts = _wire_free_capture_metering(a,r,p)
                    if checked_amounts != amounts or rid in seen_responses:
                        raise ValueError("wire-free duplicate response or metering differs")
                    seen_responses.add(rid)
                except Exception:
                    # No provider text/exception is disclosed. Stop only this
                    # integrity/spend/transport/security failure, never reask.
                    halt = "wire-free capture integrity, spend, transport or security halt"
                finally:
                    self._context_live_wire = None
                spent = [x+y for x,y in zip(spent,amounts)]
                rows.append({"id":case["id"],"sequence":a["sequence"],"request_sha256":key,
                             "raw_response_sha256":r["response_sha256"] if r is not None else None,
                             "accounted":amounts,"status":"captured" if halt is None else "capture-halt"})
                if any(n>cap for n,cap in zip(spent,limits)):
                    halt = "wire-free aggregate observed usage exceeded ceiling"
                if halt:
                    break
            result = {"schema":"cuteafd.qwen4_moe.wire-free-capture-ledger/1",
                      "policy_sha256":digest(p),"deviation_manifest_sha256":digest(manifest),
                      "complete":halt is None and len(rows)==len(requests),"rows":rows,
                      "accounted":spent,"halt":halt}
            _write(self.directory/"wire-free-capture-ledger.json",result)
        return result


    def audit_captured(self, manifest, bodies):
        """Replay all captured semantics, hash/count-only summary; never acquire."""
        if not wire_free_policy(self.policy) or self.live:
            raise ValueError("wire-free offline audit requires replay-only client")
        p = self.policy
        validate_deviation_manifest(manifest,p)
        if not isinstance(bodies,list) or len(bodies)!=len(WIRE_FREE_IDS):
            raise ValueError("wire-free offline audit requires all planned bodies")
        precommit = read_json(self.directory/"wire-free-precommit.json")
        capture = read_json(self.directory/"wire-free-capture-ledger.json")
        if precommit["ordered_bodies_b64"] != [base64.b64encode(ordered(b)).decode() for b in bodies]:
            raise ValueError("wire-free offline planned bodies differ from captured precommit")
        # Classify every receipt before the strict all-good ledger assertion.
        # Partial transport/spend/security captures are terminal RED, never resume.
        records = self.records()
        rows = [{"id":manifest["cases"][i]["id"],"sequence":i,
                 "request_sha256":r["attempt"]["request_sha256"],"status":r["status"],
                 "accounted":r["accounted"],"raw_response_sha256":r["response"]["response_sha256"]
                         if r["response"] is not None else None} for i,r in enumerate(records)]
        complete = capture.get("complete") is True and len(records)==len(WIRE_FREE_IDS)
        qualifies = False
        if complete:
            _validate_wire_free_capture_journal(manifest,p,self.renderer,precommit,capture,records)
            qualifies = all(r["status"]=="usable" for r in records)
            if qualifies:
                validate_ledger(records,p,self.renderer)
        return {"schema":"cuteafd.qwen4_moe.wire-free-offline-audit/1",
                "policy_sha256":digest(p),"deviation_manifest_sha256":digest(manifest),
                "complete":complete,"qualifies":qualifies,"rows":rows,
                "accounted":capture.get("accounted"),"capture_halt":capture.get("halt")}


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
        if wire_free_policy(self.policy) and self.live:
            raise ValueError("wire-free live generation requires exact precommitted capture-all pass")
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
        if wire_free_policy(self.policy):
            provenance["hosted_visible_split"] = wire_free_visible_split(raw,extent,mask)
        if complete_receipt_policy(self.policy):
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
        evidence = {"schema":evidence_schema(self.policy), "set_sha256":panel["set_sha256"],
                    "policy_sha256":digest(self.policy), "records":records, "used":sorted(self.used)}
        if wire_free_policy(self.policy):
            evidence["wire_free_precommit"] = read_json(self.directory/"wire-free-precommit.json")
            evidence["wire_free_capture_ledger"] = read_json(self.directory/"wire-free-capture-ledger.json")
        _write(directory/"hosted-generation.json",evidence)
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
    if context_arm(gen) or wire_free_arm(gen):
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
    if wire_free_policy(policy):
        deviation = validate_wire_free_panel_identity(panel, policy)
        if set(evidence)!={"schema","policy_sha256","set_sha256","records","used",
                           "wire_free_precommit","wire_free_capture_ledger"}:
            raise ValueError("wire-free evidence requires exact complete capture journal")
        _validate_wire_free_capture_journal(deviation,policy,renderer,evidence["wire_free_precommit"],
                                             evidence["wire_free_capture_ledger"],records)
        if len(records) != len(WIRE_FREE_IDS):
            raise ValueError("wire-free panel must contain all 53 actual ordered captures")
        for case,row in zip(deviation["cases"],records):
            request = attempt_body(row["attempt"],policy)
            _validate_wire_free_case(case,request,renderer,policy)
    usable, _ = validate_ledger(records, policy, renderer)
    index = {k: (result[0], result[1], result[2], record, raw, result[5])
             for k,(result,raw,record) in usable.items()}
    if complete_receipt_policy(policy) and (
            any(r["status"] not in ("usable", "context-only") for r in records)
            or set(evidence["used"]) != set(index)):
        raise ValueError("hosted context panel requires all successful receipts, no discarded attempts")
    validate_window_receipts(panel, policy, index, evidence["used"], renderer=renderer)
    geometry = {"hosted_receipt_count": len(records), "hosted_used_count": len(evidence["used"]),
                **policy_identity(policy)}
    if complete_receipt_policy(policy):
        context_count = sum(index[k][5]["mode"] == "structured-tool-context-only" for k in evidence["used"])
        geometry.update(hosted_context_used_count=context_count,
                        hosted_visible_used_count=len(evidence["used"]) - context_count)
        if normalization_policy(policy):
            geometry["hosted_trimmed_length_used_count"] = sum(
                index[k][5]["mode"] == NORMALIZED_EXTENT_MODE for k in evidence["used"])
    return geometry


def validate_window_receipts(panel, policy, index, used, *, renderer=None):
    """Bind mask claims only to the usable receipts surviving exact replay."""
    if any(key not in index for key in used):
        raise ValueError("hosted used receipt absent")
    referenced = set()
    context_referenced = set()
    wire_free = wire_free_policy(policy)
    if wire_free:
        from . import wire_free_recipe
        if renderer is None:
            raise ValueError("wire-free replay needs exact native renderer")
        cases = {c["id"]:c for c in validate_wire_free_panel_identity(panel, policy)["cases"]}
        if set(used) != set(index) or len(used) != len(WIRE_FREE_IDS):
            raise ValueError("wire-free panel must use every one of the 53 precommitted receipts")
    else:
        cases = {}
    seen_windows = set()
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
        if wire_free and (len(turns) != 1 or window["id"] not in cases
                          or window["id"] in seen_windows):
            raise ValueError("wire-free window requires one distinct precommitted visible turn")
        if wire_free:
            seen_windows.add(window["id"])
        if context_policy(policy) and len(turns) not in (1, 2):
            raise ValueError("hosted context window may contain at most one continuation")
        covered = set()
        for i, t in enumerate(turns):
            key = t.get("request_sha256")
            if key not in index or key not in used:
                raise ValueError("hosted window turn receipt absent")
            if complete_receipt_policy(policy) and key in referenced:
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
                if (not normalization_policy(policy) or i != len(turns)-1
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
            if wire_free:
                case = cases[window["id"]]
                req,_ = decode_record(record,policy)
                _validate_wire_free_case(case,req,renderer,policy)
                if (key != case["ordered_request_sha256"] or t.get("receipt_status") != "usable"
                        or reconstruction_extent["mode"] == "structured-tool-context-only"
                        or not mask.count("gen") or len(mask)!=len(generated)):
                    raise ValueError("wire-free window actual receipt differs from case")
                score_from = max(len(prompt),prefix_end-512)
                padding = max(0,score_from+512-prefix_end)
                if (window["score_from"] != score_from or len(window["tokens"]) != score_from+512
                        or p.get("trailing_ctx") != padding or window["bucket"] != case["bucket"]
                        or (window["id"].startswith("a") and int(window["id"][1:])<8 and score_from>=2048)
                        or window["roles"] != ["ctx"]*len(prompt)+mask+["ctx"]*padding):
                    raise ValueError("wire-free standard last-512 geometry or role mask differs")
                expected_tokens = prompt+generated
                if padding:
                    _,msg,_ = validate_response(raw,policy)
                    if reconstruction_extent["mode"] == NORMALIZED_EXTENT_MODE:
                        msg = {**msg,"reasoning_content":msg["reasoning_content"].rstrip()}
                    tail,kind = wire_free_recipe.padding_tail(renderer,req,msg,expected_tokens,padding)
                    expected_tokens = expected_tokens+tail
                    if p.get("trailing_context") != kind:
                        raise ValueError("wire-free trailing native context provenance differs")
                if not padding and p.get("trailing_context") is not None:
                    raise ValueError("wire-free unexpected trailing context provenance")
                if window["tokens"] != expected_tokens:
                    raise ValueError("wire-free exact native window/padding differs")
                if p.get("hosted_visible_split") != wire_free_visible_split(raw,reconstruction_extent,mask):
                    raise ValueError("wire-free actual reasoning/content provenance differs")
                if window["id"].startswith("d"):
                    raw_content = raw["choices"][0]["message"].get("content") or ""
                    if p.get("hosted_json_validity") != wire_free_recipe.json_validity(
                            window["id"],raw_content,wire_free_recipe.tool_schemas()):
                        raise ValueError("wire-free D JSON status differs from raw evidence")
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
        if normalization_policy(policy) and reconstruction_extent["mode"] == NORMALIZED_EXTENT_MODE:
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
        if wire_free and reconstruction_extent["mode"] == STOP_NATIVE_MODE:
            sep = reconstruction_extent["historical_separator"]
            start,end = sep["token_span"]
            if (reconstruction_extent["provider_reported_completion_tokens"] != expected_completion
                    or reconstruction_extent["provider_accounted_native_prefix_tokens"] != expected_completion
                    or reconstruction_extent["provider_reported_reasoning_tokens"] != raw["usage"]["completion_tokens_details"]["reasoning_tokens"]
                    or start != expected_completion or end != len(retained_ids) or end<=start
                    or sep["tag"] != "asst/role" or sep["allow_special"] is not True or sep["trainable"] is not False
                    or sep["ids_sha256"] != digest(retained_ids[start:end])
                    or any(r!="ctx" for r in retained_mask[start:end])):
                raise ValueError("wire-free final stop historical separator proof differs")
            expected_completion = len(retained_ids)
        if wire_free and gen.get("hosted_visible_split") != wire_free_visible_split(raw,reconstruction_extent,retained_mask):
            raise ValueError("wire-free final split provenance differs")
        if (covered != claimed or (complete_receipt_policy(policy) and gen.get("receipt_status") != "usable")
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
    if wire_free and (referenced != set(used) or seen_windows != set(cases)):
        raise ValueError("wire-free exact complete window inventory differs")
    if context_policy(policy):
        # A context-only receipt cannot be used independently of its visible successor.
        if referenced != set(used) or any(index[k][5]["mode"] == "structured-tool-context-only" and k not in context_referenced for k in used):
            raise ValueError("hosted context receipt missing conditioned window")
