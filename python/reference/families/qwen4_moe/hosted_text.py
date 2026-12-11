"""Separate hosted own-text provenance. No native generation identity claims.

Callers must supply the exact reviewed provider policy. This route is replay-only
unless an explicitly authorized live acquisition is requested. Local native
tokenization reconstructs visible payload, not provider-emitted token IDs.
"""
from __future__ import annotations

import base64
import copy
from contextlib import contextmanager
import fcntl
import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import re

from fidelity_generation import APIClient, ChatRenderer, normalized_messages, qwen4_native, valid_arguments
from fidelity_windows import canonical, MAX_TOKENS
from . import sources

SCHEMA = "cuteafd.qwen4_moe.hosted-own-text/1"
POLICY_SCHEMA = "cuteafd.qwen4_moe.hosted-policy/1"
EVIDENCE_SCHEMA = "cuteafd.qwen4_moe.hosted-evidence/1"
ROUTE = "openrouter-visible-text-native-local-render"
ENDPOINT = "https://openrouter.ai/api/v1/chat/completions"
GEN_FIELDS = ("hosted_policy_sha256", "hosted_adapter_sha256", "hosted_reconstruction", "hosted_model",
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


def validate_policy(policy):
    keys = {"schema", "endpoint", "model_id", "provider_slug", "provider", "response_model",
            "revision", "precision", "reasoning", "max_requests", "max_total_prompt_tokens",
            "max_total_completion_tokens", "max_total_microusd", "max_call_prompt_tokens",
            "max_call_microusd", "approval"}
    if (not isinstance(policy, dict) or set(policy) != keys or policy["schema"] != POLICY_SCHEMA
            or policy["endpoint"] != ENDPOINT or policy["revision"] != "unknown"
            or policy["precision"] != "unknown"):
        raise ValueError("hosted policy must disclose unknown provider revision/precision")
    for key in ("model_id", "provider_slug", "provider", "response_model", "approval"):
        if not isinstance(policy[key], str) or not policy[key].strip() or len(policy[key]) > 160:
            raise ValueError("hosted provider policy string missing")
    if not re.fullmatch(r"[a-z0-9][a-z0-9_./:-]*", policy["model_id"]) or not re.fullmatch(
            r"[a-z0-9][a-z0-9_-]*", policy["provider_slug"]):
        raise ValueError("hosted model/provider slug differs")
    if policy["reasoning"] != {"effort": "high"}:
        raise ValueError("hosted policy must explicitly request high-effort reasoning")
    for key in ("max_requests", "max_total_prompt_tokens", "max_total_completion_tokens", "max_total_microusd",
                "max_call_prompt_tokens", "max_call_microusd"):
        if type(policy[key]) is not int or policy[key] <= 0:
            raise ValueError("hosted policy requires positive bounded usage caps")
    return policy


def policy_identity(policy):
    validate_policy(policy)
    return {"generation_identity_schema": SCHEMA, "generation_route": ROUTE,
            "hosted_policy_sha256": digest(policy), "hosted_adapter_sha256": sources.sha256(__file__),
            "hosted_reconstruction": "local-visible-text-only",
            "hosted_model": policy["model_id"], "hosted_provider": policy["provider"],
            "hosted_response_model": policy["response_model"], "hosted_revision": "unknown",
            "hosted_precision": "unknown"}


def valid_arm(arm):
    from .qualification import IDENTITY
    from .generation_identity import has_legacy_pilot, Q256_BINDING_FIELDS
    return (isinstance(arm, dict) and arm.get("text_source") == "api"
            and arm.get("generation_identity_schema") == SCHEMA and arm.get("generation_route") == ROUTE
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
            and not any(k in arm for k in ("generation_identity_sha256", "source_pin", "dtype",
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
    message = {"role": "assistant", "content": content, "reasoning_content": reasoning, "tool_calls": calls}
    amounts = (usage["prompt_tokens"], usage["completion_tokens"],
               int((cost * 1_000_000).to_integral_value(rounding=ROUND_CEILING)))
    if amounts[0] > policy["max_call_prompt_tokens"] or amounts[2] > policy["max_call_microusd"]:
        raise ValueError("hosted actual per-call usage exceeded the reviewed ceiling")
    return choice, message, amounts


def reconstruct(renderer, request, response, policy):
    """Exact local prefix check; label only visible data text, not template wrappers/tools.

    The pinned tokenizer emits each native segment independently. Use that exact
    segment encoder, and verify output against ordinary ChatRenderer completion.
    Canonical tool serialization, added think/stop tags and newline are ctx.
    """
    validate_request(request, policy)
    choice, message, _ = validate_response(response, policy)
    offered = {tool.get("function", {}).get("name") for tool in request.get("tools", [])}
    if any(call["function"]["name"] not in offered for call in message["tool_calls"]):
        raise ValueError("hosted response called an unoffered tool")
    tokenizer = renderer.tokenizer
    if not qwen4_native(tokenizer):
        raise ValueError("hosted reconstruction requires pinned native tokenizer")
    module = sys.modules[type(tokenizer).__module__]
    encoder = module.Qwen4ChatEncoder(tokenizer)
    prompt = renderer.prompt(request)
    full = renderer.completion(request, message)
    messages = normalized_messages(request["messages"] + [message])
    parts = encoder.encode(messages, tools=request.get("tools"), add_generation_prompt=False,
                           **renderer.template_options(request))
    ids, roles = [], []
    for segment in parts:
        tokens = list(tokenizer.tokenize_segment(segment.text, allow_special=segment.allow_special))
        ids.extend(tokens)
        # Never infer what the provider emitted for syntax or a normalized tool body.
        visible = (message["reasoning_content"] if segment.tag == "asst/think" else
                   message["content"] if segment.tag == "asst/content" else "")
        gen = (not segment.allow_special and segment.trainable and bool(segment.text)
               and segment.text == visible.strip())
        roles.extend(["gen" if gen else "ctx"] * len(tokens))
    if ids != prompt + full:
        raise ValueError("hosted native segment reconstruction differs")
    generated = full[:request["max_tokens"]]
    mask = roles[len(prompt):len(prompt)+len(generated)]
    if not generated or len(prompt)+len(generated) > MAX_TOKENS:
        raise ValueError("hosted reconstruction extent differs")
    # A cut local render must not execute tools from the omitted suffix.
    visible = message if len(generated) == len(full) else {**message, "tool_calls": []}
    return prompt, generated, mask, visible, choice["finish_reason"]


def decode_record(record, policy):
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
    raw = unique_json(response)
    validate_response(raw, policy)
    return body, raw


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


class HostedClient(APIClient):
    """Strict policy-bound raw receipt client. Default replay-only."""
    def __init__(self, renderer, cache, *, identity, policy, key_file=None, live=False, timeout=1800):
        validate_policy(policy)
        self.policy = policy
        self.live = live
        if live and key_file is None:
            raise ValueError("consciously authorized live acquisition needs a private key file")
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
            key_file=key_file or self.policy_file, timeout=timeout, retries=0,
            identity={**identity, **policy_identity(policy)}, wire_order="request")
        self.used = set()
        self.raw_response = None

    def resolved_request(self, body):
        return resolved_request(body, self.policy), None

    def decode_response(self, response):
        self.raw_response = response.read()
        return unique_json(self.raw_response)

    def records(self):
        rows = []
        for path in sorted(self.directory.glob("*.response.json")):
            row = json.loads(path.read_bytes())
            decode_record(row, self.policy)
            if path.name != row["request_sha256"] + ".response.json":
                raise ValueError("hosted cache filename differs from wire identity")
            rows.append(row)
        return rows

    def check_usage(self, *, next_prompt=0, next_completion=0, requested=False):
        records = self.records()
        attempts = {}
        for path in self.directory.glob("*.attempt"):
            entry = json.loads(path.read_bytes())
            key = path.name.removesuffix(".attempt")
            if entry != {"request_sha256": key}:
                raise ValueError("hosted raw attempt binding differs")
            attempts[key] = entry
        if set(attempts) != {row["request_sha256"] for row in records}:
            raise ValueError("hosted unresolved attempt; stop, do not retry")
        return validate_usage(records, self.policy, next_prompt=next_prompt,
                              next_completion=next_completion, requested=requested)

    def __call__(self, body):
        with cache_lock(self.directory):
            return self._turn(body)

    def _turn(self, body):
        request, _ = self.resolved_request(body)
        wire = self.wire_bytes(request)
        key = sha(wire)
        path = self.directory / (key + ".response.json")
        if not path.exists():
            if not self.live:
                raise ValueError("missing hosted raw receipt; replay-only mode")
            if len(self.renderer.prompt(request)) > self.policy["max_call_prompt_tokens"]:
                raise ValueError("hosted local prompt exceeds reviewed call ceiling")
            self.check_usage(next_prompt=self.policy["max_call_prompt_tokens"],
                             next_completion=request["max_tokens"], requested=True)
            # Record attempt before request. A lost/failed response can still have
            # consumed paid tokens; never retry automatically on uncertain spend.
            _write(self.directory / (key + ".attempt"), {"request_sha256": key})
            self.raw_response = None
            try:
                self.request(request)
            except Exception:
                if self.raw_response is not None:
                    # Preserve the received bytes even when malformed JSON.
                    fd = os.open(self.directory / (key + ".failed-response"),
                                 os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(fd, "wb") as out:
                        out.write(self.raw_response)
                        out.flush()
                        os.fsync(out.fileno())
                raise
            record = {"policy_sha256": digest(self.policy), "request_b64": base64.b64encode(wire).decode(),
                      "request_sha256": key, "response_b64": base64.b64encode(self.raw_response).decode(),
                      "response_sha256": sha(self.raw_response),
                      "utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}
            _write(path, record)
        record = json.loads(path.read_bytes())
        cached, raw = decode_record(record, self.policy)
        if ordered(cached) != wire:
            raise ValueError("hosted actual ordered request differs")
        self.check_usage()
        prompt, generated, mask, message, finish = reconstruct(self.renderer, request, raw, self.policy)
        self.used.add(key)
        provenance = {**policy_identity(self.policy), "request_sha256": key,
                      "raw_response_sha256": record["response_sha256"], "response_id": raw["id"],
                      "provider": raw["provider"], "response_model": raw["model"], "usage": raw["usage"],
                      "finish_reason": finish, "date": record["utc"],
                      "prompt_ids_sha256": digest(prompt), "generated_ids_sha256": digest(generated),
                      "generated_roles_sha256": digest(mask)}
        result = self.result(request, generated, message, provenance)
        result["probe"]["generated_roles"] = mask
        return result

    def seal(self, directory, panel, snapshot):
        # Seal all actual receipts including unselected/recovery calls, not the
        # private key, transport headers, or payload weights.
        import shutil
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        with cache_lock(self.directory):
            self.check_usage()
            records = self.records()
        _write(directory / "hosted-policy.json", self.policy)
        _write(directory / "hosted-generation.json", {"schema": EVIDENCE_SCHEMA, "set_sha256": panel["set_sha256"],
                  "policy_sha256": digest(self.policy), "records": records, "used": sorted(self.used)})
        tok = directory / "hosted-tokenizer"
        tok.mkdir()
        from .qualification import IDENTITY
        for name, expected in {**IDENTITY["tokenizer_files"], "config.json": IDENTITY["config_sha256"]}.items():
            raw = (Path(snapshot) / name).read_bytes()
            if sha(raw) != expected:
                raise ValueError("hosted reconstruction tokenizer source differs")
            with (tok / name).open("xb") as out:
                out.write(raw)
        validate_receipts(directory, panel, self.policy, json.loads((directory/"hosted-generation.json").read_bytes()))


def validate_usage(records, policy, *, next_prompt=0, next_completion=0, requested=False):
    seen, responses = set(), set()
    spent = [0, 0, 0]
    for row in records:
        _, raw = decode_record(row, policy)
        if row["request_sha256"] in seen or raw["id"] in responses:
            raise ValueError("duplicate hosted request or response identity")
        seen.add(row["request_sha256"])
        responses.add(raw["id"])
        _, _, amounts = validate_response(raw, policy)
        spent = [a + b for a, b in zip(spent, amounts)]
    if (len(records)+int(requested) > policy["max_requests"]
            or spent[0]+next_prompt > policy["max_total_prompt_tokens"]
            or spent[1]+next_completion > policy["max_total_completion_tokens"]
            or spent[2]+(policy["max_call_microusd"] if requested else 0) > policy["max_total_microusd"]):
        raise ValueError("hosted policy budget exhausted")
    # Observed usage is authoritative, not a promise about the next provider
    # charge. Actual paid calls still require separate bounded approval.
    return spent


def turn_evidence(chat):
    probe, gen = chat["probe"], chat["generation_provenance"]
    return {key: gen[key] for key in ("request_sha256", "raw_response_sha256", "prompt_ids_sha256",
                                        "generated_ids_sha256", "generated_roles_sha256")}


def validate_receipts(directory, panel, policy, evidence):
    from checkpoint_tokenizer import load_tokenizer, tokenizer_identity
    from .qualification import IDENTITY
    if (evidence.get("schema") != EVIDENCE_SCHEMA or evidence.get("policy_sha256") != digest(policy)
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
    validate_usage(records, policy)
    index = {}
    for record in records:
        request, raw = decode_record(record, policy)
        prompt, generated, mask, _, _ = reconstruct(renderer, request, raw, policy)
        index[record["request_sha256"]] = (prompt, generated, mask, record, raw)
    if any(key not in index for key in evidence["used"]):
        raise ValueError("hosted used receipt absent")
    referenced = set()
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
        covered = set()
        for i, t in enumerate(turns):
            key = t.get("request_sha256")
            if key not in index or key not in evidence["used"]:
                raise ValueError("hosted window turn receipt absent")
            referenced.add(key)
            prompt, generated, mask, record, raw = index[key]
            if (t.get("prompt_tokens") != len(prompt) or t.get("generated_tokens") != len(generated)
                    or t.get("raw_response_sha256") != record["response_sha256"]
                    or t.get("prompt_ids_sha256") != digest(prompt) or t.get("generated_ids_sha256") != digest(generated)
                    or t.get("generated_roles_sha256") != digest(mask)):
                raise ValueError("hosted turn IDs/roles differ from replay")
            extent = len(prompt) + len(generated)
            retained = window["tokens"][:extent] == prompt + generated
            expected = {len(prompt)+j for j,r in enumerate(mask) if r=="gen"}
            # Earlier rewritten turns cannot establish any gen labels; unchanged
            # turns can lose all labels when an intermediate renderer rewrites history.
            if retained or i == len(turns)-1:
                actual = set(range(len(prompt),extent)) & claimed
                if (not retained or actual & covered
                        or ((actual or i == len(turns)-1) and actual != expected)):
                    raise ValueError("hosted claimed generated role extent differs")
                covered |= actual
        last = turns[-1]["request_sha256"]
        _, _, _, record, raw = index[last]
        gen = p.get("generation", {})
        if (covered != claimed or gen.get("request_sha256") != last
                or gen.get("raw_response_sha256") != record["response_sha256"]
                or gen.get("provider") != raw["provider"] or gen.get("response_id") != raw["id"]
                or gen.get("response_model") != raw["model"] or gen.get("usage") != raw["usage"]
                or gen.get("finish_reason") != raw["choices"][0]["finish_reason"]
                or gen.get("date") != record["utc"]
                or any(gen.get(k) != turns[-1].get(k) for k in ("prompt_ids_sha256","generated_ids_sha256","generated_roles_sha256"))
                or any(gen.get(k) != v for k,v in policy_identity(policy).items())):
            raise ValueError("hosted final turn provenance differs")
    if not referenced:
        raise ValueError("hosted generated panel missing actual turn receipts")
    return {"hosted_receipt_count": len(records), "hosted_used_count": len(evidence["used"]),
            **policy_identity(policy)}
