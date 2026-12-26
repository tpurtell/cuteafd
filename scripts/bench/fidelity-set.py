#!/usr/bin/env python3
"""Pin the deterministic 64-window fidelity recipe using a checkpoint-precision arm.

Requires the authenticated POST /v1/bench/probe endpoint. No external teachers,
local assistant transcripts, or benchmark answers are read. Generation provenance
is an explicit --arm-manifest (checkpoint, head='bf16', activations/kv/state
='bf16' or 'family_native' or 'checkpoint', speculation=false, prefix_cache=false).
This is attestation, not hardware validation; fixed family-native formats stay native.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
import pathlib
import re
import sys
import urllib.error
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python/reference"))
from fidelity_windows import MAX_TOKENS, SET_SCHEMA, TOWER_SCHEMA, bucket, canonical, set_hash, validate_set, validate_tower_panel
from checkpoint_tokenizer import load_tokenizer, tokenizer_identity
from fidelity_generation import token_ids

FAMILIES = ("deepseek_v41", "mimo_v2", "qwen4", "qwen4_moe", "qwen3_5", "glm5_flash", "deepseek_v4", "glm5", "glm54", "step5", "kimi_k3", "kimi_k31",
            "muse_spark", "muse_glimmer", "mistral_large4", "nemochonk", "minimax_m3", "inkling2", "inkling2_mini", "hy4_flash", "hy4", "ernie55_flash", "lfm3", "ergo", "ling3", "ling33")
# Ling's tokenizer_config.json chat_template defaults enable_thinking to false while its
# chat_template.jinja defaults to true; pin the thinking-on, preserved-thinking recipe.
TEMPLATE_KWARGS = {family: {"enable_thinking": True, "preserve_thinking": True}
                   for family in ("ling3", "ling33")}
REPO_FILES = ["rust/crates/cuteafd-api/src/openai/probe.rs", "scripts/bench/bench-agentic-session.py",
              "python/reference/families/deepseek_v41/golden.py", "rust/crates/cuteafd-bench/src/client.rs",
              "scripts/bench/make-fidelity-reference.py", "rust/crates/cuteafd-bench/src/reference.rs",
              "rust/crates/cuteafd-bench/src/panels/agentic.rs", "rust/crates/cuteafd-bench/src/panels/quality.rs",
              "rust/crates/cuteafd-daemon-shared/src/shared/probe.rs", "native/shared/cuda/norm.cu"]
ADDED_TASKS = [
    "Add a focused regression test documenting the tie-breaking rule for negative half-cent scaling; use the tools to inspect and edit the fixture.",
    "Add a CSV regression test for an escaped quote in a description, and confirm the parser handles the case.",
    "Inspect the exchange-rate cache and add tests documenting behavior exactly at the expiry boundary.",
    "Add tests for leap-year February and a December-to-January month transition in the fixture date helpers.",
    "Use the fixture tools to explain how money arithmetic and reporting interact; identify one small safe improvement and test it.",
    "Inspect all fixture importers and propose a minimal patch preserving quoted fields; add tests and run the suite.",
]
MATH = ["Explain and prove why binary search terminates, including the integer boundary cases.",
        "Derive the variance of a paired difference of two Bernoulli outcomes.",
        "Prove an amortized bound for a dynamic array that doubles capacity.",
        "Explain the log-sum-exp identity and derive its numerically stable implementation."]
STRUCTURED = ["Invent a fictional person and describe them.",
              "Create an example e-commerce order with several line items.",
              "Classify this support message: 'My invoice shows a double charge for March and I need a refund before Friday.' Give category, priority, a summary and follow-up actions."]


def load_agentic():
    spec = importlib.util.spec_from_file_location("fidelity_agentic", ROOT / "scripts/bench/bench-agentic-session.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class BucketMismatch(ValueError):
    pass


class ContextCap(ValueError):
    pass


def probe_token(token=None, token_file=None):
    if token_file is not None:
        if token is not None:
            raise ValueError("choose one bench token source")
        try:
            token = pathlib.Path(token_file).read_text().strip()
        except (OSError, UnicodeError):
            raise ValueError("cannot read bench token file") from None
        if not token:
            raise ValueError("bench token file is empty")
    elif token is None:
        token = os.environ.get("CUTEAFD_API_KEY")
    if token and (not token.isascii() or any(ord(c) < 33 or ord(c) == 127 for c in token)):
        raise ValueError("invalid bench token")
    return token


class ProbeClient:
    def __init__(self, base: str, token: str | None, timeout: float):
        self.url, self.token, self.timeout = base.rstrip("/") + "/v1/bench/probe", probe_token(token), timeout

    def redact(self, detail):
        text = str(detail)
        return text.replace(self.token, "[redacted]") if self.token else text

    def __call__(self, body: dict) -> dict:
        spec = {"cold": True, "no_speculation": True, "record_rows": 0, "top_k": 1}
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["x-cuteafd-bench"] = self.token
            headers["Authorization"] = "Bearer " + self.token
        request = urllib.request.Request(self.url, canonical({"body": body, "spec": spec}), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                chat = json.load(response)
        except urllib.error.HTTPError as error:
            detail = self.redact(error.read(4096).decode("utf-8", errors="replace"))
            if error.code == 400 and "prompt of " in detail and "outside 1..16384" in detail:
                raise ContextCap(f"generation probe HTTP {error.code}: {detail}") from None
            raise ValueError(f"generation probe HTTP {error.code}: {detail}") from None
        except urllib.error.URLError as error:
            raise ValueError(f"generation probe transport error: {self.redact(error.reason)}") from None
        record = chat.get("probe")
        if not record or record.get("error") or not record.get("engine"):
            detail = self.redact(record.get("error") if record else "missing probe record")
            raise ValueError(f"server did not honor the generation probe: {detail}")
        if not record.get("cold") or not record.get("no_speculation") or record.get("cached_tokens", 0):
            raise ValueError("generation must be cold, speculation-free")
        if not record.get("prompt_ids") or not record.get("generated"):
            raise ValueError("probe must return prompt_ids and generated token IDs")
        return chat


class NemoChonkProbe(ProbeClient):
    """Render v2 continuations with the same Tekken engine that produces the IDs."""

    identity = {"text_source": "engine", "do_sample": False}

    def __init__(self, base, token, timeout, arm, pin, topup_b):
        if topup_b < 0 or topup_b % 2:
            raise ValueError("NemoChonk v2 requires nonnegative even B topups")
        arm_policy(arm, pin["checkpoint"])
        if (any(arm.get(k) != v for k, v in pin.items()) or arm.get("core_view") != "original"
                or not arm.get("engine_commit")):
            raise ValueError("NemoChonk v2 requires the pinned original engine arm")
        super().__init__(base, token, timeout)
        self.arm = arm
        self.server = None

    def __call__(self, body):
        chat = super().__call__(body)
        server = chat.get("server", {})
        build = server.get("build", {})
        if (server.get("family") != "nemochonk" or server.get("model") != self.arm["checkpoint"]
                or pathlib.Path(server.get("snapshot") or "").name != self.arm["snapshot_revision"]
                or build.get("commit") != self.arm["engine_commit"] or build.get("dirty") is not False
                or (self.server is not None and server != self.server)):
            raise ValueError("NemoChonk probe server differs from pinned generation arm")
        generated = chat["probe"]["generated"]
        if len(generated) > body["max_tokens"]:
            raise ValueError("NemoChonk probe exceeded max_tokens")
        if len(generated) < body["max_tokens"] and generated[-1] != 2:  # pinned Tekken </s>
            raise ValueError("NemoChonk probe stopped before max_tokens without EOS")
        self.server = server
        return chat

    def prompt(self, body):
        # The probe requires generation. Only the prompt participates in rendering.
        chat = self({**body, "max_tokens": 1})
        return {"probe": {"prompt_ids": chat["probe"]["prompt_ids"]}}

    def conversation(self, body, messages, *, provenance):
        # Tekken requires a distinct reply for each call, even when rendering
        # only the unscored suffix. Never execute tools or mutate live history.
        calls = messages[-2].get("tool_calls") or []
        if calls:
            replies = [{"role": "tool", "tool_call_id": call["id"], "content": V2_TOOL_UNAVAILABLE}
                       for call in calls]
            messages = [*messages[:-1], *replies, messages[-1]]
            provenance["trailing_render_tool_replies"] = {
                "count": len(replies), "content": V2_TOOL_UNAVAILABLE, "role": "ctx"}
        return self.prompt({**body, "messages": messages})["probe"]["prompt_ids"]


def arm_policy(arm: dict, checkpoint: str) -> None:
    if arm.get("checkpoint") != checkpoint:
        raise ValueError("arm checkpoint differs from requested checkpoint")
    if arm.get("head") != "bf16" or any(arm.get(k) not in ("bf16", "family_native", "checkpoint") for k in ("activations", "kv", "state")):
        raise ValueError("generation arm requires a BF16 head and checkpoint-precision/native activations/kv/state")
    if arm.get("speculation") is not False or arm.get("prefix_cache") is not False:
        raise ValueError("generation arm must disable speculation and prefix cache")


def source(root: pathlib.Path, path: str) -> dict:
    resolved = (root / path).resolve()
    if pathlib.Path(path).is_absolute() or not resolved.is_relative_to(root.resolve()):
        raise ValueError("source paths must stay inside the repository")
    data = resolved.read_bytes()
    return {"path": path, "sha256": hashlib.sha256(data).hexdigest()}


def legacy_window(reference: dict) -> dict:
    if reference.get("schema") in (SET_SCHEMA, "cuteafd.fidelity.reference/2"):
        # Published sets omit deployment metadata, retaining the original set id.
        # The caller binds these frozen bytes with legacy_provenance.sha256.
        matches = [w for w in reference.get("windows", []) if w.get("id") == "legacy"]
        if len(matches) != 1:
            raise ValueError("schema 2 reference needs exactly one legacy window")
        legacy = matches[0]
    elif reference.get("schema") == "cuteafd.bench.reference/1":
        legacy = reference
    else:
        raise ValueError("unsupported legacy reference schema")
    start, tokens = legacy.get("score_from"), legacy.get("tokens")
    if type(start) is not int or start < 1 or not isinstance(tokens, list):
        raise ValueError("invalid legacy reference tokens/score_from")
    end = start + 512
    if len(tokens) < end or end > MAX_TOKENS:
        raise ValueError("legacy reference has fewer than 512 positions or exceeds the 16K cap")
    if any(type(t) is not int or not 0 <= t <= 2147483647 for t in tokens[:end]):
        raise ValueError("invalid legacy reference token id")
    return {"id": "legacy", "block": "E", "bucket": bucket(start),
            "tokens": tokens[:end], "roles": ["ctx"] * end, "score_from": start}


# Recipe v2 (TJ, 2026-10-31): continue a window's turn through its tool calls until it
# holds 512 generated rows, no tool clause where no tools are declared, and trailing
# context wrapped in a checkpoint-native user turn (#431). v1 stays the default.
RECIPES = ("v1", "v2")
V2_MAX_TURNS = 8
V2_TOOL_UNAVAILABLE = "Tool unavailable in this session; answer directly from the provided text."


def recipe_identity(recipe):
    if recipe == "v1":
        return None
    rules = {"id": "own-text-v2", "continue_until_scored_generated": 512,
             "scored_end": "assistant-turn end maximizing scored generated rows, earliest on ties", "max_turns_per_window": V2_MAX_TURNS,
             "tool_clause": "only when tools are declared", "tool_unavailable_result": V2_TOOL_UNAVAILABLE,
             "trailing_context": "checkpoint-native user turn after the final assistant turn when the renderer keeps "
                                 "the scored turn as an exact token prefix; otherwise v1 raw repository text",
             "earlier_turn_roles": "gen only where the earlier prompt+generation is an exact token prefix",
             "json_mode": "response_format dropped when the provider's JSON mode changes prompt_tokens; "
                          "the window prompt's own JSON instruction remains"}
    return {**rules, "sha256": hashlib.sha256(canonical(rules)).hexdigest()}


ORIGINAL_BLOCKS = {"A": 26, "B": 12, "C": 10, "D": 6, "E": 10}


def allocation_note(windows, ids):
    """Plain metadata: why a set has more windows than the original allocation."""
    from fidelity_split import standard_half
    def strata(selected):
        counts = {}
        for w in selected:
            counts[w["bucket"]] = counts.get(w["bucket"], 0) + 1
        return dict(sorted(counts.items()))
    added = [w for w in windows if w["id"] in ids]
    return {"reason": "8-16K B windows added (2026-10-31) so each standard half reaches the new-set floor of "
                      "10,000 scored generated rows (target 10,200); same B prompt/target rule continued past b11",
            "added_windows": {wid: standard_half(wid) for wid in ids},
            "original_blocks": ORIGINAL_BLOCKS, "original_strata": strata([w for w in windows if w["id"] not in ids]),
            "added_strata": strata(added), "resulting_strata": strata(windows)}


def build_set(*, family: str, model: str, checkpoint: str, version: str, arm: dict,
              tokenizer, probe, root: pathlib.Path = ROOT, recordings: list[dict] | None = None,
              files: list[str] | None = None, legacy_reference: dict | None = None,
              legacy_context: dict | None = None, legacy_provenance: dict | None = None, recipe: str = "v1", topup_b: int = 0,
              wire_free_plan: dict | None = None) -> dict:
    if recipe not in RECIPES:
        raise ValueError("unknown fidelity text recipe")
    wire_free = False
    if family == "qwen4_moe":
        from families.qwen4_moe import sources as qmoe
        from families.qwen4_moe.legacy import validate_hosted_context, validate_scored_legacy
        from families.qwen4_moe.generation_identity import valid_arm
        from families.qwen4_moe import hosted_text
        binding = getattr(probe, "identity", {})
        if (checkpoint != qmoe.CHECKPOINT or model != checkpoint or recipe != "v2"
                or binding.get("checkpoint") != checkpoint
                or not (valid_arm(binding) or hosted_text.valid_arm(binding))
                or topup_b < 0 or topup_b % 2):
            raise ValueError("Qwen4 MoE requires original-root native generation identity and reviewed even topup plan")
        wire_free = hosted_text.wire_free_arm(binding)
        if wire_free:
            from families.qwen4_moe import wire_free_recipe
            if (wire_free_plan is None or topup_b or getattr(probe, "live", False)
                    or files is not None or not version.endswith(wire_free_recipe.VERSION_SUFFIX)):
                raise ValueError("wire-free panel requires sealed 53-case replay, distinct version and no topups or alternate sources")
            verify_wire_free_plan(wire_free_plan, probe.renderer, binding, probe.policy, root=root)
            audit = probe.audit_captured(wire_free_plan["manifest"], wire_free_plan["bodies"])
            # Keep the full offline classification, including any invalid
            # captured window. This cache evidence is immutable, even when the
            # fixed panel cannot qualify. A repeated offline read must agree.
            audit_path = probe.directory / "wire-free-panel-audit.json"
            with hosted_text.cache_lock(probe.directory):
                if audit_path.exists():
                    if hosted_text.read_json(audit_path) != audit:
                        raise ValueError("wire-free offline audit differs from sealed classification")
                else:
                    hosted_text._write(audit_path, audit)
            if audit.get("complete") is not True or audit.get("qualifies") is not True:
                raise ValueError("wire-free fixed capture audit RED; no retry, substitution or topup")
        if hosted_text.valid_arm(binding):
            if legacy_reference is not None:
                raise ValueError("hosted Standard-v2 requires the unscored legacy context")
            legacy_reference = validate_hosted_context(legacy_context or {}, binding, (legacy_provenance or {}).get("sha256"))
        else:
            if legacy_context is not None:
                raise ValueError("unscored legacy context requires hosted Qwen4 Standard-v2")
            validate_scored_legacy(legacy_reference or {}, binding)
    elif legacy_context is not None:
        raise ValueError("unscored legacy context requires hosted Qwen4 Standard-v2")
    if not wire_free and wire_free_plan is not None:
        raise ValueError("wire-free plan requires its exact hosted arm")
    if recipe == "v2" and (getattr(probe, "identity", {}).get("text_source") not in ("api", "hf", "engine") or recordings):
        raise ValueError("recipe v2 is defined for own-text api/hf generation without recordings")
    if getattr(probe, "identity", {}).get("text_source") not in ("api", "hf", "engine"):
        arm_policy(arm, checkpoint)
    elif arm.get("checkpoint") != checkpoint:
        raise ValueError("generation checkpoint differs from requested checkpoint")
    agentic = load_agentic()
    files = files or REPO_FILES
    sources = [source(root, path) for path in files]
    corpus = "\n\n".join(f"File: {path}\n{(root / path).read_text()}" for path in files)
    corpus_ids = token_ids(tokenizer, corpus)
    if len(corpus_ids) < 4096:
        raise ValueError("repository source list needs at least 4096 tokens")
    if (legacy_reference is None) != (legacy_provenance is None):
        raise ValueError("explicit legacy reference requires its provenance")
    if legacy_reference is None:
        raise ValueError("text recipe requires an explicit sealed --legacy-reference")
    if not isinstance(legacy_provenance, dict) or not legacy_provenance.get("sha256"):
        raise ValueError("explicit legacy reference requires a content hash")
    legacy = legacy_window(legacy_reference)
    windows = [{**legacy, "provenance": legacy_provenance}]
    snapshots = []
    for recording in recordings or []:
        if recording.get("model") != model or recording.get("mode") != "record":
            raise ValueError("recordings must be our record runner's output for the selected model")
        for session in recording["sessions"]:
            for turn in session["turns"]:
                snapshots.append((session["messages"][:turn["messages"]], recording.get("tools", agentic.TOOLS)))

    def turn_record(chat):
        prompt, generated = chat["probe"]["prompt_ids"], chat["probe"]["generated"]
        record = {"generated_tokens": len(generated), "prompt_tokens": len(prompt)}
        if family == "qwen4_moe":
            if chat["probe"].get("engine") == "api":
                from families.qwen4_moe.hosted_text import turn_evidence
                record.update(turn_evidence(chat))
            else:
                from families.qwen4_moe.qualification import turn_evidence
                record.update(turn_evidence(prompt, generated, chat["generation_provenance"]))
        return record

    def generated_roles(chat, generated):
        # Only the separate validated hosted route may mark reconstructed
        # template/control/normalized tool syntax as context.
        hosted = False
        if family == "qwen4_moe":
            from families.qwen4_moe import hosted_text
            hosted = hosted_text.valid_arm(getattr(probe, "identity", {}))
        if hosted:
            roles = chat["probe"].get("generated_roles")
            if not isinstance(roles, list) or len(roles) != len(generated) or any(r not in ("ctx", "gen") for r in roles):
                raise ValueError("hosted generation lacks exact local role mask")
            return roles
        if "generated_roles" in chat["probe"]:
            raise ValueError("unrecognized generation role mask")
        return ["gen"] * len(generated)

    tool_context = (family == "qwen4_moe" and
                    hosted_text.context_arm(getattr(probe, "identity", {})))

    prepared = {}
    if wire_free:
        prepared = {row["id"]: (row, body) for row, body in
                    zip(wire_free_plan["manifest"]["cases"], wire_free_plan["bodies"])}
    replayed = []

    def generate_wire_free(name, block):
        # Exactly one immutable prepared body, from the fixed capture ledger.
        # No executor, retries, continuations, response-format or crop route.
        if name != wire_free_recipe.CASE_IDS[len(replayed)]:
            raise ValueError("wire-free replay order differs from precommit")
        row, body = prepared[name]
        request = hosted_text.resolved_request(body, probe.policy)
        if hosted_text.sha(hosted_text.public_wire(request)) != row["ordered_request_sha256"]:
            raise ValueError("wire-free replay wire differs from precommit")
        chat = probe(body)
        sp = chat["probe"]
        prompt, generated = sp["prompt_ids"], sp["generated"]
        if (len(prompt) != row["native_prompt_tokens"] or hosted_text.digest(prompt) != row["native_prompt_ids_sha256"]
                or prompt != probe.renderer.prompt(request) or chat.get("tool_calls")
                or sp.get("engine") != "api"):
            raise ValueError("wire-free actual prompt or turn differs from precommit")
        server = chat.get("server", {})
        if server.get("model", checkpoint) != checkpoint or server.get("family", family) != family:
            raise ValueError("wire-free replay server differs from exact arm")
        gen_roles = generated_roles(chat, generated)
        if not generated or "gen" not in gen_roles:
            raise ValueError("wire-free actual visible generation is absent")
        tokens = prompt + generated
        roles = ["ctx"] * len(prompt) + gen_roles
        start = max(len(prompt), len(tokens) - 512)
        padding = start + 512 - len(tokens)
        trailing = None
        if padding:
            message = {"role": "assistant", "content": chat.get("content") or "",
                       "reasoning_content": chat.get("reasoning") or ""}
            tail, trailing = wire_free_recipe.padding_tail(probe.renderer, request, message, tokens, padding, root=root)
            tokens += tail
            roles += ["ctx"] * padding
        if bucket(start) != row["bucket"] or len(tokens) != start + 512 or len(tokens) > MAX_TOKENS:
            raise ValueError(f"{name}: wire-free actual fixed stratum or extent differs")
        generation = chat["generation_provenance"]
        if generation.get("receipt_status") != "usable":
            raise ValueError("wire-free receipt must be verified visible text")
        provenance = {"prompt_sha256": hashlib.sha256(canonical(body)).hexdigest(),
                      "engine": "api", "server": server, "generated_tokens": len(generated),
                      "trailing_ctx": padding, "turns": [turn_record(chat)], "scored_generated": roles[start:].count("gen"),
                      "scored_end_turn": 1, "turns_generated": 1, "ended_with_tool_calls": False,
                      "earlier_turns_ctx": 0, "tool_errors": 0, "generation": generation,
                      "hosted_visible_split": generation["hosted_visible_split"]}
        if trailing is not None:
            provenance["trailing_context"] = trailing
        if block == "D":
            provenance["hosted_json_validity"] = wire_free_recipe.json_validity(name, chat.get("content") or "", agentic.TOOL_SCHEMAS)
        windows.append({"id": name, "block": block, "bucket": bucket(start), "tokens": tokens,
                        "roles": roles, "score_from": start, "provenance": provenance})
        replayed.append(name)
        print(f"{name}: prompt={len(prompt)} generated={len(generated)}", file=sys.stderr, flush=True)

    def generate(name, block, messages, target, tools=None, extra=None, executor=None, history=None):
        # Size by rendered IDs, never truncate a chat template or original history.
        base = copy.deepcopy(messages)
        clause = ("; think carefully and use the repository tools when appropriate."
                  if recipe == "v1" or tools else "; think carefully.")
        base.insert(0, {"role": "system", "content": f"Fidelity fixture {name}{clause}"})
        count = max(0, target * 3 - len(canonical(base)))
        for attempt in range(8):
            body = {"model": model, "messages": copy.deepcopy(base), "temperature": 0,
                    "seed": 0, "max_tokens": 1, "reasoning_effort": "high", "stream": False}
            if count:
                body["messages"].insert(0, {"role": "system", "content": "Repository context:\n" + (corpus * (count // len(corpus) + 1))[:count]})
            if tools:
                body.update(tools=tools, tool_choice="auto")
            body.update(extra or {})
            leading = []
            while body["messages"] and body["messages"][0]["role"] == "system":
                leading.append(body["messages"].pop(0)["content"])
            if leading:
                body["messages"].insert(0, {"role": "system", "content": "\n\n".join(leading)})
            sample = probe.prompt(body) if hasattr(probe, "prompt") else probe(body)
            n = len(sample["probe"]["prompt_ids"])
            if target <= n < target + 384:
                break
            if not count and n >= target:
                if n + 1024 > MAX_TOKENS:
                    raise ContextCap(f"{name}: original history exceeds 16K cap")
                break
            count = max(0, count + (target + 96 - n) * 3)
        else:
            raise ValueError(f"{name}: could not size rendered prompt to target {target}")
        if n + 1024 > MAX_TOKENS:
            raise ContextCap(f"{name}: rendered prompt plus generation exceeds 16K cap")
        body["max_tokens"] = 1024
        chat = probe(body)
        json_mode = None
        if recipe == "v2" and body.get("response_format") and provider_prompt_offset(chat):
            if tool_context:
                raise ValueError("hosted context policy disallows replacement requests")
            # The provider's JSON mode injects text our checkpoint render lacks; the window's
            # own prompt already asks for JSON, so ask again without the provider switch.
            json_mode = {"dropped_response_format": body.pop("response_format"),
                         "provider_prompt_offset": provider_prompt_offset(chat)}
            sample = probe.prompt({**body, "max_tokens": 1})
            if len(sample["probe"]["prompt_ids"]) + 1024 > MAX_TOKENS:
                raise ContextCap(f"{name}: rendered prompt plus generation exceeds 16K cap")
            chat = probe(body)
        server = chat.get("server", {})
        if server.get("model", checkpoint) != checkpoint or server.get("family", family) != family:
            raise ValueError("probe server checkpoint/family differs from generation manifest")
        settings = server.get("settings", [])
        if family == "deepseek_v41" and isinstance(settings, list):
            for setting in settings:
                if setting.get("name") == "CUTEAFD_V41_FP8_HEAD" and str(setting.get("value")).lower() not in ("off", "false", "0", "none", "bf16"):
                    raise ValueError("server reports an enabled FP8 head, not the checkpoint-precision arm")
        prompt, generated = chat["probe"]["prompt_ids"], chat["probe"]["generated"]
        if (prompt != sample["probe"]["prompt_ids"]
                or (len(generated) > 1024 and getattr(probe, "identity", {}).get("text_source") != "api")):
            raise ValueError("unstable prompt rendering or max_tokens was not honored")
        if len(prompt) + len(generated) > MAX_TOKENS:
            raise ContextCap(f"{name}: reconstructed assistant span exceeds 16K cap")
        tokens = prompt + generated
        roles = ["ctx"] * len(prompt) + generated_roles(chat, generated)
        turns = [turn_record(chat)]
        continuation, final_chat = {}, None
        if recipe == "v2":
            limit = {"A": 2048 if target < 2048 else 8192 if target < 8192 else MAX_TOKENS - 1,
                     "B": MAX_TOKENS - 1}.get(block, MAX_TOKENS - 1)
            tokens, roles, chat, body, turns, continuation, final_chat = continue_window(
                name, body, chat, tokens, roles, turns, executor, history, limit)
            prompt, generated = chat["probe"]["prompt_ids"], chat["probe"]["generated"]
        if recipe == "v2":
            # The last 512 positions of the in-window conversation, never inside the
            # window's fixed opening prompt.
            start = max(turns[0]["prompt_tokens"], len(tokens) - 512)
        else:
            start = len(prompt) + max(0, len(generated) - 512)
        # Short turns remain short: trailing human code supplies ctx rows, not
        # fabricated assistant output. These rows never carry the gen bar.
        padding = max(0, start + 512 - len(tokens))
        trailing = None
        if recipe == "v2" and padding:
            native = native_trailing_context(body, chat, tokens, roles, padding, continuation)
            if native is not None:
                tokens, roles = native
                trailing = "native user turn"
            else:
                # The checkpoint renderer rewrites the scored turn (e.g. drops its reasoning)
                # once a user turn follows; keep exact ids with the v1 raw text instead.
                tokens, roles = tokens + corpus_ids[:padding], roles + ["ctx"] * padding
                trailing = "raw repository text (renderer rewrites the scored turn)"
        elif padding:
            tokens += corpus_ids[:padding]
            roles += ["ctx"] * padding
        expected_bucket = "0-2K" if target < 2048 else "2-8K" if target < 8192 else "8-16K"
        if block in ("A", "B") and bucket(start) != expected_bucket:
            raise BucketMismatch(f"{name}: history lands in {bucket(start)}, expected {expected_bucket}; supply a shorter recording/history")
        windows.append({"id": name, "block": block, "bucket": bucket(start),
                        "tokens": tokens, "roles": roles, "score_from": start,
                        "provenance": {"prompt_sha256": hashlib.sha256(canonical(body)).hexdigest(),
                                       "engine": chat["probe"]["engine"], "server": server,
                                       "generated_tokens": len(generated),
                                       "trailing_ctx": padding}})
        if recipe == "v2":
            windows[-1]["provenance"].update(turns=turns, scored_generated=roles[start:].count("gen"),
                                             **continuation)
            if trailing is not None:
                windows[-1]["provenance"]["trailing_context"] = trailing
            if json_mode is not None:
                windows[-1]["provenance"]["json_mode"] = json_mode
        if "generation_provenance" in chat:
            windows[-1]["provenance"]["generation"] = chat["generation_provenance"]
        print(f"{name}: prompt={len(prompt)} generated={len(generated)}", file=sys.stderr, flush=True)
        # v2: the conversation (and the next fixture window) continues from the last turn.
        return final_chat if recipe == "v2" else chat

    def provider_prompt_offset(chat):
        usage = (chat.get("generation_provenance") or {}).get("usage") or {}
        reported = usage.get("prompt_tokens")
        return 0 if reported is None else reported - len(chat["probe"]["prompt_ids"])

    def continue_window(name, body, chat, tokens, roles, turns, executor, history, limit):
        """v2: answer tool calls in-window and ask again until 512 generated rows."""
        info = {"ended_with_tool_calls": False, "earlier_turns_ctx": 0, "tool_errors": 0}
        opening = turns[0]["prompt_tokens"]
        if tool_context:
            # Separate bounded route: never call the generic executor, never
            # rerun a failed window, and never score a context-only receipt.
            if chat["generation_provenance"]["receipt_status"] == "context-only":
                following = probe.fixture_continuation(body, chat, tokens)
                sample = probe.prompt(following)
                size = len(sample["probe"]["prompt_ids"])
                if size + 1024 > MAX_TOKENS or size + 1024 - 512 > limit:
                    raise ValueError(f"{name}: hosted context continuation outside scheduled stratum")
                next_chat = probe(following)
                prompt, generated = next_chat["probe"]["prompt_ids"], next_chat["probe"]["generated"]
                if (prompt != sample["probe"]["prompt_ids"] or prompt[:len(tokens)] != tokens
                        or next_chat["generation_provenance"]["receipt_status"] != "usable"
                        or next_chat.get("tool_calls")):
                    raise ValueError(f"{name}: hosted context continuation not a visible exact successor")
                roles = roles + ["ctx"] * (len(prompt) - len(tokens)) + generated_roles(next_chat, generated)
                tokens, chat, body = prompt + generated, next_chat, following
                turns.append(turn_record(chat))
            if chat.get("tool_calls") or "gen" not in roles[opening:]:
                raise ValueError(f"{name}: hosted context policy has no visible generation")
            info.update(scored_end_turn=len(turns), turns_generated=len(turns))
            return tokens, roles, chat, body, turns, info, chat
        snapshots = [(tokens, roles, chat, body, len(turns))]
        # Scored rows are the window's last 512 positions; tool results there are ctx.
        while roles[-512:].count("gen") < 512 and chat.get("tool_calls") and len(turns) < V2_MAX_TURNS:
            calls = chat["tool_calls"]
            assistant = {"role": "assistant", "content": chat.get("content", ""),
                         "reasoning_content": chat.get("reasoning", ""), "tool_calls": calls}
            results = []
            for call in calls:
                if executor is None:
                    output = V2_TOOL_UNAVAILABLE
                else:
                    output, error = executor(call["function"]["name"], call["function"]["arguments"])
                    info["tool_errors"] += int(error is not None)
                results.append({"role": "tool", "tool_call_id": call["id"], "content": output})
            following = copy.deepcopy(body)
            following["messages"] += [assistant, *results]
            sample = probe.prompt(following)
            size = len(sample["probe"]["prompt_ids"])
            if size + 1024 > MAX_TOKENS:
                info["ended_at_context_cap"] = True
                break
            if size + 1024 - 512 > limit:
                # Keep the window's scheduled context stratum; stop before it moves.
                info["ended_at_stratum"] = True
                break
            next_chat = probe(following)
            prompt, generated = next_chat["probe"]["prompt_ids"], next_chat["probe"]["generated"]
            if prompt != sample["probe"]["prompt_ids"]:
                raise ValueError(f"{name}: unstable continuation prompt rendering")
            if len(prompt) + len(generated) > MAX_TOKENS:
                info["ended_at_context_cap"] = True
                break
            # Earlier turns keep their gen labels only when their exact ids reappear
            # at the same positions; any template rewrite of history makes them ctx.
            if prompt[:len(tokens)] == tokens:
                carried = roles + ["ctx"] * (len(prompt) - len(tokens))
            else:
                carried = ["ctx"] * len(prompt)
                info["earlier_turns_ctx"] += 1
            tokens, roles = prompt + generated, carried + generated_roles(next_chat, generated)
            if history is not None:
                history += [assistant, *results]
            body, chat = following, next_chat
            turns.append(turn_record(chat))
            snapshots.append((tokens, roles, chat, body, len(turns)))
        info["ended_with_tool_calls"] = bool(chat.get("tool_calls"))
        # The window ends at the assistant-turn end whose last 512 positions hold the
        # most generated rows (earliest on ties); later turns stay out of this window,
        # never relabelled, and the conversation still continues for the next window.
        scored = [r[max(opening, len(r) - 512):].count("gen") for _, r, *_ in snapshots]
        best = scored.index(max(scored))
        tokens, roles, window_chat, body, kept = snapshots[best]
        info.update(scored_end_turn=kept, turns_generated=len(turns))
        return tokens, roles, window_chat, body, turns[:kept], info, chat

    def native_trailing_context(body, chat, tokens, roles, padding, continuation):
        """#431: trailing repository text as a checkpoint-native user turn (all ctx)."""
        if not hasattr(probe, "conversation"):
            raise ValueError("recipe v2 needs the backend's checkpoint chat renderer")
        assistant = {"role": "assistant", "content": chat.get("content", ""),
                     "reasoning_content": chat.get("reasoning", "")}
        if chat.get("tool_calls"):
            assistant["tool_calls"] = chat["tool_calls"]
        text = corpus[:max(4096, padding * 8)]
        messages = body["messages"] + [assistant, {"role": "user", "content": text}]
        if isinstance(probe, NemoChonkProbe):
            rendered = probe.conversation(body, messages, provenance=continuation)
        else:
            rendered = probe.conversation(body, messages)
        if rendered[:len(tokens)] != tokens:
            return None
        suffix = rendered[len(tokens):len(tokens) + padding]
        if len(suffix) != padding:
            raise ValueError("native trailing context is shorter than the required padding")
        return tokens + suffix, roles + ["ctx"] * padding

    def fresh_task(i):
        workspace = agentic.Workspace()
        tasks = [task["prompt"] for task in agentic.TASKS] + ADDED_TASKS
        if i < 8:
            # Tool schemas also consume tokens: the short stratum uses the same
            # fixture instructions and tree, without the bundled README/docs.
            system = agentic.SYSTEM_TEMPLATE.split("Repository layout:")[0].format(nonce="fidelity")
            system += "Repository layout:\n" + agentic.tree(workspace.files)
        else:
            system = agentic.system_prompt(workspace.files)
        return workspace, [{"role": "system", "content": system},
                           {"role": "user", "content": tasks[i % len(tasks)]}]

    def agentic_turn(workspace, messages):
        # v2 answers a window's own tool calls in-window; v1 leaves them to the next window.
        return {"executor": workspace.execute, "history": messages} if recipe == "v2" and not snapshots else {}

    workspace, messages = None, None
    for i in range(26):
        if wire_free:
            generate_wire_free(f"a{i:02d}", "A")
            continue
        if snapshots:
            messages, tools = snapshots[i % len(snapshots)]
        else:
            if messages is None:
                workspace, messages = fresh_task(i)
            tools = agentic.TOOLS
        target = 1024 if i < 8 else 4096 if i < 20 else 10240
        try:
            chat = generate(f"a{i:02d}", "A", messages, target, tools, **agentic_turn(workspace, messages))
        except (BucketMismatch, ContextCap) as error:
            if tool_context:
                raise
            if isinstance(error, ContextCap) and windows:
                windows[-1]["provenance"]["ended_at_context_cap"] = True
            if snapshots:
                raise
            # A growing tool history can leave the scheduled length stratum.
            # Start the next deterministic fixture task instead of truncating it.
            workspace, messages = fresh_task(i)
            chat = generate(f"a{i:02d}", "A", messages, target, tools, **agentic_turn(workspace, messages))
        if tool_context:
            if chat.get("tool_calls"):
                raise ValueError("hosted context route cannot execute generic tools")
            messages = None
        elif not snapshots:
            malformed = 0
            for recovery in range(3):
                calls = chat.get("tool_calls", [])
                assistant = {"role": "assistant", "content": chat.get("content", ""),
                             "reasoning_content": chat.get("reasoning", "")}
                if not calls:
                    messages = None
                    break
                assistant["tool_calls"] = calls
                messages.append(assistant)
                errors = 0
                for call in calls:
                    output, error = workspace.execute(call["function"]["name"], call["function"]["arguments"])
                    errors += int(error is not None)
                    messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})
                malformed += errors
                if not errors:
                    break
                if recovery == 2:
                    # Retain the final actual model turn, but do not carry a stuck
                    # invalid-call loop into the next scheduled fixture window.
                    messages = None
                    break
                prior = windows.pop()
                try:
                    chat = generate(f"a{i:02d}", "A", messages, target, tools, **agentic_turn(workspace, messages))
                except (BucketMismatch, ContextCap) as error:
                    if isinstance(error, ContextCap):
                        prior["provenance"]["ended_at_context_cap"] = True
                    # Error history cannot be truncated to force a length stratum.
                    windows.append(prior)
                    messages = None
                    break
            windows[-1]["provenance"]["malformed_tool_calls"] = malformed
            windows[-1]["provenance"]["tool_error_retries"] = recovery
        windows[-1]["provenance"].setdefault("ended_at_context_cap", False)
    if topup_b and recipe != "v2":
        raise ValueError("top-up windows are defined for recipe v2 sets only")
    for i in range(12 + topup_b):
        if wire_free:
            generate_wire_free(f"b{i:02d}", "B")
            continue
        generate(f"b{i:02d}", "B", [{"role": "user", "content": f"Explain invariants and propose a small safe modification to {files[i % len(files)]}.\n" + (root / files[i % len(files)]).read_text()}], 10240 + (i % 3) * 1024)
    # Hy4's hosted prompts use only the small public fixture repo. Plain-code
    # windows are scored locally and can use the usual longer source files.
    code_files = REPO_FILES if family in ("hy4_flash", "hy4", "ernie55_flash") and probe.identity.get("text_source") == "api" else files
    code_sources = [source(root, path) for path in code_files] if code_files is not files else sources
    for i in range(10):
        ids = token_ids(tokenizer, (root / code_files[i % len(code_files)]).read_text())
        if len(ids) < 1024:
            raise ValueError(f"{code_files[i % len(code_files)]}: plain code needs >=1024 tokens; choose a longer file")
        start = min(len(ids) - 512, 512 + (i % 4) * 512)
        tokens = ids[:start + 512]
        windows.append({"id": f"c{i:02d}", "block": "C", "bucket": bucket(start), "tokens": tokens,
                        "roles": ["ctx"] * len(tokens), "score_from": start, "provenance": code_sources[i % len(code_files)]})
    for i in range(6):
        if wire_free:
            generate_wire_free(f"d{i:02d}", "D")
            continue
        prompt = STRUCTURED[i] + " Reply in JSON." if i < 3 else "Select and call the correct tool to read, search or edit the fixture repository. " + agentic.TASKS[(i - 3) % len(agentic.TASKS)]["prompt"]
        generate(f"d{i:02d}", "D", [{"role": "user", "content": prompt}], 1024 + (i % 3) * 512,
                 agentic.TOOLS if i >= 3 else None,
                 {"response_format": {"type": "json_object"}} if i < 3 else None,
                 executor=agentic.Workspace().execute if i >= 3 else None)
    for i, prompt in enumerate(MATH + [f"Explain the repository design in {files[j]} in detail." for j in range(5)]):
        if wire_free:
            generate_wire_free(f"e{i:02d}", "E")
            continue
        generate(f"e{i:02d}", "E", [{"role": "user", "content": prompt}], 768 + (i % 3) * 512)
    quick = ["legacy", "a00", "a04", "a08", "a12", "a20", "a24", "b00", "b08", "c00", "d00", "e00"]
    servers = [w["provenance"]["server"] for w in windows if "server" in w["provenance"]]
    if servers and any(server != servers[0] for server in servers):
        raise ValueError("server identity/settings changed during set generation")
    manifest = {"schema": SET_SCHEMA, "family": family, "model": model, "checkpoint": checkpoint,
                "version": version, "quick_windows": quick, "generation_arm": arm,
                "generation_server": servers[0] if servers else {}, "precision_policy": "attested; recognized server head setting cross-checked if present",
                "builder_sha256": hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
                "sources": sources + [row for row in code_sources if row not in sources] + [source(root, "scripts/bench/bench-agentic-session.py"),
                    source(root, "rust/crates/cuteafd-bench/src/panels/quality.rs")],
                "recording_sha256": [hashlib.sha256(canonical(r)).hexdigest() for r in recordings or []],
                "recipe": {"windows": 64, "positions_per_window": 512, "max_tokens": 1024,
                    "context_cap": MAX_TOKENS, "temperature": 0, "seed": 0, "reasoning_effort": "high",
                    "blocks": {"A": 26, "B": 12, "C": 10, "D": 6, "E": 10},
                    "prompt_roles": "conditioning history ctx; current assistant span gen"}, "windows": windows}
    if family == "qwen4_moe" and arm.get("text_source") == "api":
        manifest["text_source_declaration"] = hosted_text.source_declaration(arm)
        manifest["precision_policy"] = "hosted revision/precision unknown; independent pinned local arithmetic"
    manifest["recipe"]["blocks"] = {block: sum(w["block"] == block for w in windows) for block in "ABCDE"}
    manifest["recipe"]["windows"] = len(windows)
    if topup_b:
        manifest["allocation_note"] = allocation_note(windows, [f"b{12 + k:02d}" for k in range(topup_b)])
    from fidelity_split import standard_layout, standard_half
    standard_layout(windows)
    if wire_free:
        if tuple(replayed) != wire_free_recipe.CASE_IDS:
            raise ValueError("wire-free panel has incomplete fixed receipt replay")
        counts = {half: sum(w["roles"][w["score_from"]:].count("gen") for w in windows
                            if standard_half(w["id"]) == half) for half in ("decode", "prefill")}
        if min(counts.values()) < 10_000:
            raise ValueError(f"wire-free fixed panel generated row floor RED {counts}; no retry, substitution or topup")
    if recipe == "v2":
        manifest["recipe"]["json_mode_dropped_windows"] = sorted(
            w["id"] for w in windows if "json_mode" in w.get("provenance", {}))
        manifest["recipe"]["trailing_context_windows"] = {
            kind: sum(w.get("provenance", {}).get("trailing_context") == kind for w in windows)
            for kind in ("native user turn", "raw repository text (renderer rewrites the scored turn)")}
        manifest["recipe"].update(version=recipe_identity(recipe),
            prompt_roles="conditioning history and tool results ctx; this window's assistant turns gen")
        if wire_free:
            manifest["recipe"]["version"] = hosted_text.wire_free_recipe_version(hosted_text.digest(wire_free_plan["manifest"]))
            manifest["recipe"]["deviation_manifest"] = wire_free_plan["manifest"]
            manifest["sources"].append(source(root, "python/reference/families/qwen4_moe/wire_free_recipe.py"))
            manifest["recipe"]["prompt_roles"] = "opening and local template controls ctx; only verified visible assistant data gen"
        if tool_context:
            # Versioned hosted route changes conditioning only; record exactly
            # what the builder does rather than imply cross-window histories.
            manifest["recipe"]["hosted_context"] = {
                "A_task_history": "fresh-independent-task-per-window",
                "max_context_only_turns_per_window": 1,
                "continuation": "exact-deterministic-read-only-public-fixture",
                "failure": "stop-no-replacement",
            }
            manifest["recipe"]["prompt_roles"] = (
                "opening, tool results and structured-tool receipt positions ctx; "
                "only verified visible assistant data gen")

    if getattr(probe, "identity", {}).get("text_source") in ("api", "hf", "engine"):
        manifest["reference_snapshot"] = {
            key: arm[key] for key in ("checkpoint", "snapshot_revision", "config_sha256", "tokenizer_sha256")}
        for key in ("tokenizer_kind", "tokenizer_files"):
            if key in arm:
                manifest["reference_snapshot"][key] = arm[key]
        if not (family == "qwen4_moe" and arm.get("text_source") == "api"):
            manifest["precision_policy"] = "own text; generation backend recorded separately from reference arithmetic"
    manifest["set_sha256"] = set_hash(manifest)
    validate_set(manifest)
    return manifest


def real_vision_fixtures(path, destination, snapshot):
    """Admit pinned source bytes and publish reproducible resize cases."""
    import io
    from PIL import Image
    from fidelity_media import HEX, processor_contract, publish_immutable, read_fixture
    contract = processor_contract(snapshot)
    document = json.loads(path.read_bytes())
    images, audio = document.get("images", []), document.get("audio", [])
    if (not isinstance(images, list) or not isinstance(audio, list)
            or not 1 <= len(images) + len(audio) <= 64):
        raise ValueError("vision manifest needs 1..64 pinned image/audio fixtures")
    destination.mkdir(parents=True, exist_ok=True)
    records, sources = [], {}
    for index, item in enumerate(images):
        name = item.get("file")
        if (not isinstance(name, str) or not name or "\\" in name
                or pathlib.Path(name).is_absolute() or any(p in ("", ".", "..") for p in name.split("/"))
                or not isinstance(item.get("sha256"), str) or not HEX.fullmatch(item["sha256"])):
            raise ValueError("vision source requires a relative path and SHA256")
        if name in sources:
            raise ValueError("duplicate vision source file")
        fixture = {"path": name, "sha256": item["sha256"]}
        data = read_fixture(path.parent, {"fixture": fixture})
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("PNG", "JPEG") or image.width * image.height > 16_777_216:
                raise ValueError("vision source exceeds PNG/JPEG pixel admission")
            image.verify()
        target = destination / name
        if not target.resolve().is_relative_to(destination.resolve()):
            raise ValueError("vision destination escapes fixture root")
        target.parent.mkdir(parents=True, exist_ok=True)
        publish_immutable(target, data)
        sources[name] = (data, fixture)
        records.append({"id": f"real_{index:02d}", "fixture": fixture,
            "provenance": {"source": fixture, "kind": item.get("kind", "image")}})
    config = json.loads((snapshot / "processor_config.json").read_bytes()) if (snapshot / "processor_config.json").exists() else json.loads((snapshot / "preprocessor_config.json").read_bytes())
    patch = config.get("image_processor", config)["patch_size"]
    if type(patch) is not int or not 1 <= patch <= 64:
        raise ValueError("invalid checkpoint image patch size")
    cases = document.get("resize", [])
    if (not isinstance(cases, list) or len(cases) > 64
            or any(not isinstance(case, str) for case in cases) or len(set(cases)) != len(cases)):
        raise ValueError("resize cases must be a unique list of at most 64 strings")
    for index, case in enumerate(cases):
        match = re.fullmatch(r"(.+)@([1-9][0-9]{0,3})x([1-9][0-9]{0,3})", case) if isinstance(case, str) else None
        if not match or match[1] not in sources:
            raise ValueError("resize case must name a pinned FILE@GHxGW")
        name, gh, gw = match[1], int(match[2]), int(match[3])
        if (gh % contract["merge"] or gw % contract["merge"]
                or gh * gw * patch * patch > 16_777_216):
            raise ValueError("resize grid exceeds shared processor geometry")
        data, source = sources[name]
        with Image.open(io.BytesIO(data)) as image:
            resized = image.convert("RGB").resize((gw * patch, gh * patch), Image.Resampling.BICUBIC)
            output = io.BytesIO()
            resized.save(output, format="PNG")
        encoded = output.getvalue()
        fixture = {"path": "resize_" + hashlib.sha256(case.encode()).hexdigest()[:20] + ".png",
            "sha256": hashlib.sha256(encoded).hexdigest()}
        publish_immutable(destination / fixture["path"], encoded)
        records.append({"id": f"resize_{index:02d}", "fixture": fixture,
            "provenance": {"source": source, "case": case, "grid": [1, gh, gw],
                "resize": "Pillow RGB bicubic", "derived_sha256": fixture["sha256"]}})
    from fidelity_media import read_pcm_fixture
    for index, item in enumerate(audio):
        name, samples, digest = item.get("file"), item.get("samples"), item.get("pcm_sha256")
        if (not isinstance(name, str) or not name or "\\" in name
                or pathlib.Path(name).is_absolute() or any(p in ("", ".", "..") for p in name.split("/"))
                or name in sources or type(samples) is not int or not 1 <= samples <= 7_200_000
                or not isinstance(digest, str) or not HEX.fullmatch(digest)
                or not isinstance(item.get("sha256"), str) or not HEX.fullmatch(item["sha256"])):
            raise ValueError("audio source requires a unique relative path, sample count and pinned PCM SHA256")
        fixture = {"path": name, "sha256": item["sha256"]}
        span = {"fixture": fixture, "samples": samples, "pcm_sha256": digest}
        read_pcm_fixture(path.parent, span)
        data = read_fixture(path.parent, span)
        target = destination / name
        if not target.resolve().is_relative_to(destination.resolve()):
            raise ValueError("audio destination escapes fixture root")
        target.parent.mkdir(parents=True, exist_ok=True)
        publish_immutable(target, data)
        sources[name] = (data, fixture)
        records.append({"id": f"audio_{index:02d}", "kind": "audio", "fixture": fixture,
            "samples": samples, "pcm_sha256": digest,
            "provenance": {"source": fixture, "kind": "audio", "samples": samples,
                "pcm_sha256": digest, "sampling_rate": 24000}})
    return records, contract


def build_real_vision_set(*, family, model, checkpoint, version, arm, probe, fixtures,
                          tokenizer_sha256, vision_manifest, snapshot, tower_only=False):
    import base64
    from fidelity_media import validate_media, prepared_span
    if tower_only:
        from families.glm54 import tower_panel
        if family != "glm54" or model != checkpoint:
            raise ValueError("tower-only generation requires the GLM-5.4 package model")
        tower_panel.check_snapshot(snapshot, checkpoint, arm, tokenizer_sha256)
    else:
        arm_policy(arm, checkpoint)
    records, contract = real_vision_fixtures(vision_manifest, fixtures, snapshot)
    audio_contract = None
    if any(item.get("kind") == "audio" for item in records):
        parameters = json.loads((snapshot / "processor_config.json").read_bytes())["feature_extractor"]
        stride = parameters.get("samples_per_token")
        if parameters.get("sampling_rate") != 24000 or type(stride) is not int or stride <= 0:
            raise ValueError("audio fixtures require declared 24000 Hz PCM processor geometry")
        audio_contract = {"sampling_rate": 24000, "samples_per_token": stride}
    windows, servers = [], []
    manifest_hash = hashlib.sha256(vision_manifest.read_bytes()).hexdigest()
    for item in [*records, {"id": "text_control"}]:
        text = "Describe the visible content and explain its details carefully. Do not invent unreadable details. Give a detailed answer of at least 800 words."
        content = [{"type": "text", "text": text}]
        if "fixture" in item:
            from fidelity_media import read_fixture
            data = read_fixture(fixtures, {"fixture": item["fixture"]})
            if item.get("kind") == "audio":
                content[0]["text"] = "Describe the audible content faithfully, including speech and sounds. Do not invent inaudible details. Give a detailed answer of at least 800 words."
                content.insert(0, {"type": "input_audio", "input_audio": {
                    "data": base64.b64encode(data).decode(), "format": "wav"}})
            else:
                content.insert(0, {"type": "image_url", "image_url": {
                    "url": "data:image/" + ("png" if data.startswith(b"\x89PNG") else "jpeg") + ";base64," + base64.b64encode(data).decode(), "detail": "auto"}})
        else:
            content[0]["text"] = "Explain how to inspect a document, photograph, diagram, screenshot and chart faithfully, without inventing details. Give a detailed answer of at least 800 words."
        body = {"model": model, "messages": [{"role": "user", "content": content}],
            "max_tokens": 2048, "temperature": 0, "seed": 0, "reasoning_effort": "high", "stream": False}
        chat = probe(body)
        record, server = chat["probe"], chat.get("server", {})
        if server.get("model") != checkpoint or server.get("family") != family:
            raise ValueError("media generation server identity differs from manifest")
        if tower_only:
            tower_panel.check_server(server, arm)
        spans, audio = record.get("media", []), record.get("audio", [])
        is_audio = item.get("kind") == "audio"
        expected = int("fixture" in item)
        if (not isinstance(spans, list) or not isinstance(audio, list)
                or len(audio) != (expected if is_audio else 0)
                or len(spans) != (0 if is_audio else expected)):
            raise ValueError("media probe must bind exactly the requested prepared image/audio")
        if is_audio:
            fields = ("start", "len", "key", "samples", "pcm_sha256")
            spans = [{**{k: span[k] for k in fields}, "kind": "audio", "fixture": item["fixture"]} for span in audio]
            if spans[0]["samples"] != item["samples"] or spans[0]["pcm_sha256"] != item["pcm_sha256"]:
                raise ValueError("prepared audio echo differs from canonical PCM identity")
        else:
            spans = [{**prepared_span(span), "fixture": item["fixture"]} for span in spans]
        if "grid" in item.get("provenance", {}) and spans[0]["grid"] != item["provenance"]["grid"]:
            raise ValueError("prepared resize grid differs from pinned resize case")
        generated, prompt = record["generated"], record["prompt_ids"]
        if len(prompt) + len(generated) > MAX_TOKENS:
            raise ValueError("vision window exceeds context cap")
        if not 576 <= len(generated) <= body["max_tokens"]:
            raise ValueError("vision golden needs at least 576 real generated tokens for prefix qualification")
        tokens, roles = prompt + generated, ["ctx"] * len(prompt) + ["gen"] * len(generated)
        start = len(tokens) - 512
        validate_media(spans, tokens, roles, start, processor=contract, audio_processor=audio_contract)
        windows.append({"id": item["id"], "block": ("audio" if is_audio else "vision") if spans else "E", "bucket": bucket(start),
            "tokens": tokens, "roles": roles, "score_from": start, **({"media": spans} if spans else {}),
            "provenance": {"fixture_manifest_sha256": manifest_hash, **item.get("provenance", {}),
                "prompt_sha256": hashlib.sha256(canonical(body)).hexdigest(), "engine": record["engine"],
                "generated_tokens": len(generated), "server": server}})
        servers.append(server)
    if any(server != servers[0] for server in servers):
        raise ValueError("server changed during media generation")
    result = {"schema": SET_SCHEMA, "family": family, "model": model, "checkpoint": checkpoint,
        "version": version, "generation_arm": arm, "generation_server": servers[0],
        "tokenizer_sha256": tokenizer_sha256, "image_processor": contract,
        "quick_windows": [windows[0]["id"], "text_control"], "fixtures_sha256": manifest_hash,
        "recipe": {"windows": len(windows), "positions_per_window": 512,
            "quick_windows": 2, "prompt_roles": "image/text ctx; actual assistant output gen"}, "windows": windows}
    if audio_contract is not None:
        result["audio_processor"] = audio_contract
        result["recipe"]["prompt_roles"] = "image/audio/text ctx; actual assistant output gen"
    if tower_only:
        result.update(schema=TOWER_SCHEMA, reference_snapshot=tower_panel.reference_snapshot())
    result["set_sha256"] = set_hash(result)
    return validate_tower_panel(result) if tower_only else validate_set(result)


def build_vision_set(*, family, model, checkpoint, version, arm, probe, fixtures, tokenizer_sha256,
                     vision_manifest=None, snapshot=None, tower_only=False):
    """Independent media panel: never rewrite a frozen 64-window text publication."""
    if vision_manifest is not None:
        if snapshot is None:
            raise ValueError("--vision-manifest requires the checkpoint snapshot")
        return build_real_vision_set(family=family, model=model, checkpoint=checkpoint, version=version,
            arm=arm, probe=probe, fixtures=fixtures, tokenizer_sha256=tokenizer_sha256,
            vision_manifest=vision_manifest, snapshot=snapshot, tower_only=tower_only)
    if tower_only:
        raise ValueError("tower-only generation requires a real image manifest")
    import base64
    from fidelity_media import read_fixture, validate_media, prepared_span
    if family not in ("mimo_v2", "qwen4", "glm5_flash"):
        raise ValueError("this family has no supported v2 vision tower")
    arm_policy(arm, checkpoint)
    fixture_manifest = json.loads((fixtures / "fixtures.json").read_text())
    records = fixture_manifest.get("fixtures", [])
    if fixture_manifest.get("schema") != "cuteafd.media.fixtures/1" or len(records) != 8:
        raise ValueError("vision bucket needs eight pinned first-party fixtures")
    coding_tasks = {
        "code": "Transcribe every visible line of code, preserving indentation. Explain each visible "
            "function, input, branch and invariant line by line. Then write a standalone Python "
            "test module with at least eight distinct test cases covering the visible behavior. "
            "Explain each test's purpose and expected result. Mark cropped or unreadable text "
            "as unknown rather than inventing the missing source.",
        "terminal": "Transcribe every visible terminal line exactly. Explain each command and "
            "reported count or exit status. Then write a standalone Python parser for this "
            "transcript and a unittest module with at least eight distinct cases, including "
            "successful runs, failures, malformed lines and contradictory counts. Explain the "
            "expected result of every test; label invented test inputs as synthetic.",
        "chart": "Describe every visible chart element and transcribe all labels and numeric "
            "values. Compute the total and compare the batches. Then write a complete Python "
            "matplotlib program reproducing the visible chart, with comments explaining the "
            "layout and data. Add at least eight unittest cases validating the transcribed "
            "data and calculations, and explain each expected result. Do not invent hidden values.",
        "diagram": "Transcribe every visible node label and describe every arrow in order. "
            "Then write a complete Python program reproducing the diagram and a validator for "
            "the represented pipeline. Add at least eight unittest cases for stage order, "
            "connectivity, missing stages and cycles, explaining each expected result. Label "
            "hypothetical invalid pipelines as synthetic; do not infer unseen stages.",
    }
    windows, servers = [], []
    for item in records:
        fixture = {"path": item["path"], "sha256": item["sha256"]}
        data = read_fixture(fixtures, {"fixture": fixture})
        body = {"model": model, "messages": [{"role": "system", "content": "Inspect the image carefully. Explain only what is visible."},
            {"role": "user", "content": [{"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(data).decode(), "detail": "auto"}},
                {"type": "text", "text": item["question"] + "\n\n" + coding_tasks[item["kind"]]
                    + "\nGive a detailed answer of at least 800 words, including complete code "
                    "and tests rather than placeholders. Separate observed facts from proposed code."}]}],
            "max_tokens": 2048, "temperature": 0, "seed": 0, "reasoning_effort": "high", "stream": False}
        chat = probe(body)
        record, server = chat["probe"], chat.get("server", {})
        if server.get("model") != checkpoint or server.get("family") != family:
            raise ValueError("media generation server identity differs from manifest")
        spans = record.get("media")
        if not isinstance(spans, list) or len(spans) != 1:
            raise ValueError("media probe must return one prepared image span; refusing text-only generation")
        span = prepared_span(spans[0])
        span["fixture"] = fixture
        prompt, generated = record["prompt_ids"], record["generated"]
        if not 576 <= len(generated) <= body["max_tokens"]:
            raise ValueError("vision golden needs at least 576 real generated tokens for prefix qualification")
        tokens, roles = prompt + generated, ["ctx"] * len(prompt) + ["gen"] * len(generated)
        start = len(tokens) - 512
        validate_media([span], tokens, roles, start)
        if len(tokens) > MAX_TOKENS:
            raise ValueError("vision window exceeds context cap")
        windows.append({"id": item["id"], "block": "vision", "bucket": bucket(start),
            "tokens": tokens, "roles": roles, "score_from": start, "media": [span],
            "provenance": {"fixture_manifest_sha256": hashlib.sha256(canonical(fixture_manifest)).hexdigest(),
                "prompt_sha256": hashlib.sha256(canonical(body)).hexdigest(), "engine": record["engine"],
                "generated_tokens": len(generated), "server": server}})
        servers.append(server)
    if any(s != servers[0] for s in servers):
        raise ValueError("server changed during media generation")
    manifest = {"schema": SET_SCHEMA, "family": family, "model": model, "checkpoint": checkpoint,
        "version": version, "generation_arm": arm, "generation_server": servers[0],
        "tokenizer_sha256": tokenizer_sha256, "quick_windows": fixture_manifest["quick_windows"],
        "fixtures_sha256": hashlib.sha256((fixtures / "fixtures.json").read_bytes()).hexdigest(),
        "recipe": {"windows": 8, "positions_per_window": 512, "quick_windows": 2,
                   "prompt_roles": "image/text ctx; actual assistant output gen"}, "windows": windows}
    manifest["set_sha256"] = set_hash(manifest)
    return validate_set(manifest)


def rebind_text_set(source, source_tokenizer, tokenizer, *, family, model, version, arm, source_sha256):
    """Reuse pinned text, never claim its generations came from the new root."""
    from tokenizers import Tokenizer
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_sha256:
        raise ValueError("published text source hash mismatch")
    manifest = json.loads(source.read_text())
    original_set = manifest["set_sha256"]
    source_tokenizer_sha256 = hashlib.sha256(source_tokenizer.read_bytes()).hexdigest()
    if manifest.get("tokenizer_sha256") not in (None, source_tokenizer_sha256):
        raise ValueError("source tokenizer differs from published text")
    # Published windows redact deployment metadata while retaining the source set id.
    # Their immutable publication file hash, not that source id, seals these bytes.
    manifest["set_sha256"] = set_hash(manifest)
    validate_set(manifest)
    if any(w.get("media") for w in manifest["windows"]):
        raise ValueError("pinned text reuse does not support media")
    old, new = (Tokenizer.from_file(str(path)) for path in (source_tokenizer, tokenizer))
    used = sorted({token for w in manifest["windows"] for token in w["tokens"]})
    if any(old.id_to_token(token) is None or old.id_to_token(token) != new.id_to_token(token) for token in used):
        raise ValueError("pinned text token ids differ between tokenizers")
    if any(old.decode(w["tokens"], skip_special_tokens=False) != new.decode(w["tokens"], skip_special_tokens=False)
           for w in manifest["windows"]):
        raise ValueError("pinned text decodes differently")
    manifest["pinned_text_source"] = {"sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "set_sha256": original_set, "family": manifest["family"],
        "tokenizer_sha256": hashlib.sha256(source_tokenizer.read_bytes()).hexdigest(),
        "compatibility": "all used ids and complete decoded windows equal", "used_ids": len(used)}
    manifest.update(family=family, model=model, checkpoint=model, version=version,
                    reference_snapshot=arm, tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest())
    manifest["set_sha256"] = set_hash(manifest)
    return validate_set(manifest)



def decoded_role_spans(tokenizer, tokens, roles):
    """Decode boundaries, refusing byte-fragment or non-prefix tokenizer decodes."""
    text = tokenizer.decode(tokens, skip_special_tokens=False)
    boundaries = [0] + [i for i in range(1, len(tokens)) if roles[i] != roles[i - 1]] + [len(tokens)]
    spans = []
    for first, last in zip(boundaries, boundaries[1:]):
        left = tokenizer.decode(tokens[:first], skip_special_tokens=False)
        right = tokenizer.decode(tokens[:last], skip_special_tokens=False)
        if not text.startswith(left) or not text.startswith(right):
            raise ValueError("lossy source role boundary decode")
        spans.append((len(left), len(right), roles[first]))
    return text, spans


def render_retokenized_window(window, source_tokenizer, tokenizer, *, legacy_source=None):
    """Re-render ChatML messages, carrying payload roles through character spans.

    Chat delimiters are conditioning, not generated content. A new token crossing
    a ctx/gen boundary is conservatively ctx; no partly-context token is scored
    as a generation. Plain-code and legacy windows stay plain text.
    """
    text, spans = decoded_role_spans(source_tokenizer, window["tokens"], window["roles"])
    extension = None
    if (window["id"] == "legacy" and legacy_source is not None
            and len(tokenizer(text, add_special_tokens=False)["input_ids"]) < 513):
        source_text, source_identity = legacy_source
        if set(window["roles"]) != {"ctx"} or not source_text.startswith(text):
            raise ValueError("legacy extension source does not match the original context prefix")
        original_end = len(text)
        for end in range(original_end + 1, len(source_text) + 1):
            candidate = source_text[:end]
            ids = tokenizer(candidate, add_special_tokens=False)["input_ids"]
            if len(ids) >= 513 and tokenizer.decode(ids, skip_special_tokens=False) == candidate:
                text, spans = candidate, [(0, end, "ctx")]
                extension = dict(**source_identity, original_span=[0, original_end], extended_span=[0, end],
                                 span_unit="Unicode characters", reason="extended for tokenizer length",
                                 caveat="Window 0 is not byte-comparable with other families' legacy window.")
                break
        else:
            raise ValueError("legacy source cannot supply a lossless 513-token prefix")
    char_roles = ["ctx"] * len(text)
    for first, last, role in spans:
        char_roles[first:last] = [role] * (last - first)
    matches = list(re.finditer(r"<\|im_start\|>(system|user|assistant|tool)\n", text))
    if not matches:
        if any(role == "gen" for role in window["roles"]):
            raise ValueError("generated text lacks a recoverable chat envelope")
        rendered, mapped = text, char_roles
    else:
        if text[:matches[0].start()].strip():
            raise ValueError("unrecognized source chat prefix")
        messages, payloads, trailing, continuation = [], [], "", False
        for i, match in enumerate(matches):
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            close = text.find("<|im_end|>", match.end(), end)
            stop = close if close >= 0 else end
            body = text[match.end():stop]
            message = dict(role=match.group(1), content=body)
            parts = []
            if message["role"] == "assistant" and "</think>" in body:
                split = body.index("</think>")
                reasoning_start = body.rfind("<think>", 0, split)
                reasoning_start = reasoning_start + len("<think>") if reasoning_start >= 0 else 0
                reason = body[reasoning_start:split].strip("\n")
                content = body[split + len("</think>"):].lstrip("\n")
                message.update(content=content, reasoning_content=reason)
                if reason:
                    pos = body.index(reason, reasoning_start)
                    parts.append((reason, match.end() + pos))
                if content:
                    parts.append((content, match.end() + len(body) - len(content)))
            elif message["role"] == "assistant" and body.startswith("<think>"):
                if close >= 0 or i + 1 != len(matches):
                    raise ValueError("unfinished reasoning is not the final source message")
                reason = body[len("<think>"):]
                message.update(content="", reasoning_content=reason)
                if reason:
                    parts.append((reason, match.end() + len("<think>")))
                continuation = "reasoning_content"
            elif body:
                parts.append((body, match.end()))
            if i + 1 == len(matches) and close < 0 and not continuation:
                continuation = "content"
            messages.append(message)
            payloads.extend(parts)
            if close >= 0:
                suffix = text[close + len("<|im_end|>"):end]
                if i + 1 < len(matches) and suffix.strip():
                    raise ValueError("non-chat text between source messages")
                if i + 1 == len(matches):
                    trailing = suffix
                    trailing_start = close + len("<|im_end|>")
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False,
                                                 preserve_thinking=True, continue_final_message=continuation)
        mapped = ["ctx"] * len(rendered)
        cursor = 0
        for payload, original in payloads:
            found = rendered.find(payload, cursor)
            if found < 0:
                raise ValueError("chat template loses source payload text")
            mapped[found:found + len(payload)] = char_roles[original:original + len(payload)]
            cursor = found + len(payload)
        if trailing:
            rendered += trailing
            mapped += char_roles[trailing_start:]
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    tokens = encoded["input_ids"]
    if tokenizer.decode(tokens, skip_special_tokens=False) != rendered:
        raise ValueError("lossy target tokenizer round trip")
    roles = []
    for first, last in encoded["offset_mapping"]:
        if not 0 <= first < last <= len(rendered):
            raise ValueError("invalid target character offsets")
        roles.append("gen" if all(role == "gen" for role in mapped[first:last]) else "ctx")
    if not 513 <= len(tokens) <= MAX_TOKENS:
        raise ValueError("retokenized window cannot supply 512 scores within the context cap")
    result = copy.deepcopy(window)
    start = len(tokens) - 512
    result.update(tokens=tokens, roles=roles, score_from=start, bucket=bucket(start))
    if extension is not None:
        result["tokenizer_length_extension"] = extension
    return result


def retokenize_text_set(source, source_tokenizer, tokenizer, *, family, model, version, arm,
                        source_sha256, source_tokenizer_sha256, template_sha256, legacy_source=None):
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_sha256:
        raise ValueError("published text source hash mismatch")
    manifest = json.loads(source.read_text())
    source_set = manifest["set_sha256"]
    if manifest.get("tokenizer_sha256") != source_tokenizer_sha256:
        raise ValueError("source tokenizer differs from published text")
    manifest["set_sha256"] = set_hash(manifest)
    validate_set(manifest)
    if any(w.get("media") for w in manifest["windows"]):
        raise ValueError("retokenization does not support media")
    if not tokenizer.chat_template:
        raise ValueError("target checkpoint has no chat template")
    result = copy.deepcopy(manifest)
    result["windows"] = [render_retokenized_window(w, source_tokenizer, tokenizer, legacy_source=legacy_source)
                         for w in manifest["windows"]]
    generation = manifest["generation_arm"]["checkpoint"]
    result["retokenized_text_source"] = dict(
        sha256=source_sha256, set_sha256=source_set, family=manifest["family"],
        generation_checkpoint=generation, chat_template_sha256=template_sha256,
        status="reference-only/provisional; replace with Step-5-generated v2 panel",
        caveat=f"Text from {generation} generations, not Step-5's own greedy path; model-generated-span property does not hold.",
        role_mapping="character spans; chat envelopes and mixed-boundary tokens are ctx")
    result.update(family=family, model=model, checkpoint=model, version=version, reference_snapshot=arm,
                  tokenizer_sha256=arm["tokenizer_sha256"])
    result["set_sha256"] = set_hash(result)
    return validate_set(result)


def verify_wire_free_plan(plan, renderer, native_identity, policy, *, root=ROOT):
    """Require exact CPU-replanned body order plus the actual reviewed /5 policy.

    This method runs before capture and again before any offline reconstruction.
    Neither path can hand an ad-hoc request list to the hosted transport.
    """
    from families.qwen4_moe import hosted_text as ht, wire_free_recipe
    ht.validate_policy(policy)
    ht.validate_deviation_manifest(plan["manifest"], policy)
    expected = wire_free_recipe.prepare(renderer, native_identity, load_agentic(), REPO_FILES,
                                        root, ADDED_TASKS, STRUCTURED, MATH)
    if ht.ordered(plan) != ht.ordered(expected):
        raise ValueError("wire-free sealed plan differs from exact deterministic local recipe")
    for row, body in zip(plan["manifest"]["cases"], plan["bodies"]):
        request = ht.resolved_request(body, policy)
        if ht.sha(ht.public_wire(request)) != row["ordered_request_sha256"]:
            raise ValueError("wire-free actual policy differs from the precommitted request wire")
    return plan


def wire_free_precommit(argv):
    """CPU-only precommit command, deliberately without backend/key/paid options."""
    parser = argparse.ArgumentParser(description="Build the exact Qwen4 BF16 wire-free 53-case local plan; no API client")
    parser.add_argument("--qwen4-moe-wire-free-precommit", required=True, type=pathlib.Path, help="new private plan output")
    parser.add_argument("--snapshot", required=True, type=pathlib.Path, help="pinned original BF16 native tokenizer metadata")
    args = parser.parse_args(argv)
    from families.qwen4_moe import hosted_text as ht, sources as qmoe, wire_free_recipe
    from fidelity_generation import ChatRenderer
    snapshot = qmoe.verify_metadata(args.snapshot)
    renderer = ChatRenderer(load_tokenizer(args.snapshot, chat=True))
    plan = wire_free_recipe.prepare(renderer, snapshot, load_agentic(), REPO_FILES, ROOT, ADDED_TASKS, STRUCTURED, MATH)
    raw = ht.ordered(plan) + b"\n"
    fd = os.open(args.qwen4_moe_wire_free_precommit, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as dest:
        dest.write(raw)
        dest.flush()
        os.fsync(dest.fileno())
    print(f"wire-free CPU-only precommit: 53 cases; plan sha256 {ht.sha(raw)}; deviation sha256 {ht.digest(plan['manifest'])}")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if any(arg == "--qwen4-moe-wire-free-precommit" or arg.startswith("--qwen4-moe-wire-free-precommit=") for arg in argv):
        return wire_free_precommit(argv)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", required=True, choices=FAMILIES)
    legacy_input = p.add_mutually_exclusive_group()
    legacy_input.add_argument("--legacy-context", type=pathlib.Path, help="sealed unscored first-party Qwen4 Standard-v2 input")
    legacy_input.add_argument("--legacy-reference", type=pathlib.Path,
                   help="sealed schema-1 reference or published schema-2 manifest containing the legacy window")
    p.add_argument("--version", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--tokenizer", required=True, type=pathlib.Path)
    p.add_argument("--arm-manifest", required=True, type=pathlib.Path)
    p.add_argument("--retokenize-text", type=pathlib.Path, help="provisional reference-only panel from foreign text")
    p.add_argument("--pinned-text", type=pathlib.Path, help="reuse an existing text set without generation")
    p.add_argument("--source-tokenizer", type=pathlib.Path, help="verify every reused token against this tokenizer")
    p.add_argument("--source-sha256", help="immutable published windows file hash")
    p.add_argument("--legacy-source", type=pathlib.Path, help="pinned public text for a short legacy prefix")
    p.add_argument("--legacy-source-sha256")
    p.add_argument("--legacy-source-revision", help="public source commit for PLAN.md")
    p.add_argument("--recording", action="append", type=pathlib.Path, default=[])
    p.add_argument("--media-fixtures", type=pathlib.Path, help="legacy fixture directory, or destination for --vision-manifest copies")
    p.add_argument("--tower-only", action="store_true", help="GLM-5.4 FITQ encoder swap only, ineligible for text goldens")
    p.add_argument("--vision-manifest", type=pathlib.Path, help="SHA-pinned real images with optional FILE@GHxGW resize cases")
    p.add_argument("--file-list", type=pathlib.Path, help="JSON array of first-party repo-relative paths")
    p.add_argument("--base-url", default=None,
                   help="probe server base URL (default: persisted/derived managed lease ADDR when under PeerSwarm, else http://127.0.0.1:8000)")
    p.add_argument("--backend", choices=("probe", "api", "hf", "engine"), default="probe",
                   help="engine: greedy text from our engine on the official checkpoint, prompts rendered locally")
    p.add_argument("--engine-base", help="engine server base URL for --backend engine")
    p.add_argument("--api-base", help="OpenAI-compatible API base, including /v1 if required")
    p.add_argument("--api-model")
    p.add_argument("--api-key-file", type=pathlib.Path)
    p.add_argument("--api-options", type=pathlib.Path, help="JSON provider controls/deviations, recorded in provenance")
    p.add_argument("--response-cache", type=pathlib.Path, help="required resumable private cache for api/hf")
    p.add_argument("--api-wire-order", choices=("request", "sorted"), default="request",
                   help="JSON key order sent to the provider; 'sorted' only to reuse a verified pre-2026-10-31 cache")
    p.add_argument("--snapshot", type=pathlib.Path, help="local HF checkpoint for generation")
    for name in ("lfs-lock", "runtime-lock", "generation-identity"):
        p.add_argument("--qwen4-moe-" + name, type=pathlib.Path)
    for name in ("lfs-sha", "runtime-sha", "generation-identity-sha", "legacy-sha"):
        p.add_argument("--qwen4-moe-" + name)
    p.add_argument("--qwen4-moe-device", choices=("cuda", "cpu"))
    p.add_argument("--qwen4-moe-generation-dtype", choices=("bfloat16","float32"))
    p.add_argument("--qwen4-moe-wire-free-plan", type=pathlib.Path, help="exact CPU precommit for capture/replay only")
    p.add_argument("--qwen4-moe-wire-free-plan-sha256", help="independently reviewed raw precommit file SHA256")
    p.add_argument("--qwen4-moe-hosted-policy", type=pathlib.Path)
    p.add_argument("--qwen4-moe-hosted-policy-sha256")
    p.add_argument("--qwen4-moe-hosted-evidence", type=pathlib.Path)
    p.add_argument("--qwen4-moe-hosted-live", action="store_true",
                   help="explicitly approved paid acquisition; otherwise exact receipt replay only")
    p.add_argument("--qwen4-moe-attention-route", choices=("eager","q256"),
                   help="explicit reviewed Q256 BF16 long-prefill route or original eager")
    auth = p.add_mutually_exclusive_group()
    auth.add_argument("--bench-token")
    auth.add_argument("--bench-token-file", type=pathlib.Path,
                      help="private bench credential file; defaults to CUTEAFD_API_KEY when neither flag is given")
    p.add_argument("--timeout", type=float, default=1800)
    p.add_argument("--template-date", help="YYYY-MM-DD (UTC) for templates that render the current date; "
                   "every cached response must carry that request date")
    p.add_argument("--topup-b", type=int, default=0,
                   help="append this many 8-16K B windows (b12, ...) to reach the new-set row floor")
    p.add_argument("--recipe", choices=RECIPES, default="v1",
                   help="own-text recipe; v2 continues tool turns in-window and wraps trailing context")
    p.add_argument("--out", type=pathlib.Path)
    a = p.parse_args(argv)
    if a.base_url is None:
        hw_dir = str(ROOT / "scripts" / "hw")
        if hw_dir not in sys.path:
            sys.path.insert(0, hw_dir)
        import peerswarm_resource as _ps_res
        a.base_url = _ps_res.resolve_managed_base_url(None)
    qwen4_moe_args = (a.qwen4_moe_lfs_lock, a.qwen4_moe_lfs_sha, a.qwen4_moe_runtime_lock,
                      a.qwen4_moe_runtime_sha, a.qwen4_moe_generation_identity, a.qwen4_moe_generation_identity_sha,
                      a.qwen4_moe_legacy_sha, a.qwen4_moe_device, a.qwen4_moe_generation_dtype)
    hosted_args = (a.qwen4_moe_hosted_policy, a.qwen4_moe_hosted_policy_sha256, a.qwen4_moe_hosted_evidence)
    hosted = a.family == "qwen4_moe" and a.backend == "api"
    wire_free_args = (a.qwen4_moe_wire_free_plan, a.qwen4_moe_wire_free_plan_sha256)
    wire_free_plan = None
    if bool(a.legacy_context) != hosted:
        p.error("only hosted Qwen4 Standard-v2 requires --legacy-context")
    legacy_path = a.legacy_context or a.legacy_reference
    legacy_input_doc = None
    if a.family == "qwen4_moe":
        from families.qwen4_moe import sources as qmoe
        from families.qwen4_moe.legacy import validate_hosted_context, validate_scored_legacy
        from families.qwen4_moe.generation_identity import identity_contract
        if (a.recipe != "v2" or a.model != qmoe.CHECKPOINT or a.checkpoint != qmoe.CHECKPOINT
                or not a.snapshot or not legacy_path or a.pinned_text or a.retokenize_text
                or a.recording or a.media_fixtures or a.topup_b < 0 or a.topup_b % 2):
            p.error("Qwen4 MoE requires original root recipe v2 and reviewed even B topups")
        if hosted:
            from families.qwen4_moe import hosted_text
            if (not all(hosted_args) or not a.qwen4_moe_legacy_sha or a.api_options or a.api_wire_order != "request"
                    or any(qwen4_moe_args[:6]) or a.qwen4_moe_device or a.qwen4_moe_generation_dtype
                    or a.qwen4_moe_attention_route is not None or a.template_date
                    or a.api_base or a.api_model or (a.qwen4_moe_hosted_live != bool(a.api_key_file))):
                p.error("hosted Qwen4 requires exact reviewed provider policy and raw evidence destination; no HF identity or generic API route")
            policy = hosted_text.validate_policy(qmoe.sealed_json(a.qwen4_moe_hosted_policy,
                                                                   a.qwen4_moe_hosted_policy_sha256))
            if hosted_text.wire_free_policy(policy):
                from families.qwen4_moe import wire_free_recipe
                if (not all(wire_free_args) or a.topup_b or a.file_list
                        or not a.version.endswith(wire_free_recipe.VERSION_SUFFIX)):
                    p.error("wire-free hosted policy requires exact sealed plan, distinct version, original source list and no topups")
                plan_raw = a.qwen4_moe_wire_free_plan.read_bytes()
                if hosted_text.sha(plan_raw) != a.qwen4_moe_wire_free_plan_sha256:
                    p.error("wire-free plan file digest differs")
                wire_free_plan = hosted_text.unique_json(plan_raw)
            elif any(wire_free_args):
                p.error("wire-free plan requires the distinct hosted policy")
            if a.qwen4_moe_hosted_evidence.exists():
                p.error("hosted raw evidence destination must be new")
        else:
            if (a.backend != "hf" or not all(qwen4_moe_args) or a.qwen4_moe_device != "cuda"
                    or any(hosted_args) or any(wire_free_args) or a.qwen4_moe_hosted_live):
                p.error("Qwen4 MoE requires original BF16-root HF own-text v2, explicit generation dtype, reviewed locks/identity/legacy, CUDA venue and even B topups")
            try:
                identity_contract(a.qwen4_moe_generation_dtype, a.qwen4_moe_attention_route or "eager")
            except ValueError as error:
                p.error(str(error))
        pin = qmoe.verify_metadata(a.snapshot)
        legacy_input_doc = qmoe.sealed_json(legacy_path, a.qwen4_moe_legacy_sha)
        if hosted:
            validate_hosted_context(legacy_input_doc, pin, a.qwen4_moe_legacy_sha)
        else:
            validate_scored_legacy(legacy_input_doc, pin)
    elif any(qwen4_moe_args) or any(hosted_args) or any(wire_free_args) or a.qwen4_moe_hosted_live or a.qwen4_moe_attention_route is not None:
        p.error("Qwen4 MoE lock arguments require its exact family")
    if hosted and (a.bench_token or a.bench_token_file):
        p.error("hosted generation cannot use engine bench credentials")
    a.bench_token = probe_token(a.bench_token, a.bench_token_file) if not hosted else None
    if not a.version or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in a.version):
        p.error("version must be a safe directory name")
    if a.file_list:
        import subprocess
        files = json.loads(a.file_list.read_text())
        tracked = set(subprocess.check_output(["git", "-C", str(ROOT), "ls-files"], text=True).splitlines())
        if any(path not in tracked or pathlib.Path(path).suffix not in (".rs", ".py", ".cu", ".cuh") for path in files):
            p.error("--file-list may contain only tracked first-party Rust, Python or CUDA files")
        if any(path.startswith("third_party/") for path in files):
            p.error("third-party sources are not part of the fidelity recipe")
    if a.tower_only and (a.family != "glm54" or not a.vision_manifest or a.backend != "probe"
                         or a.pinned_text or a.retokenize_text or legacy_path):
        p.error("--tower-only requires GLM-5.4 probe generation with --vision-manifest and no text inputs")
    if a.vision_manifest and (not a.media_fixtures or not a.snapshot):
        p.error("--vision-manifest requires --media-fixtures destination and --snapshot")
    if not a.media_fixtures and not legacy_path and not a.pinned_text and not a.retokenize_text:
        p.error("text recipe requires --legacy-reference; use the sealed legacy window from a published manifest")
    if not a.retokenize_text and any((a.legacy_source, a.legacy_source_sha256, a.legacy_source_revision)):
        p.error("legacy extension inputs require --retokenize-text")
    if a.family == "nemochonk":
        from families.nemochonk.sources import CHECKPOINT, identity
        if (a.backend != "probe" or a.checkpoint != CHECKPOINT or a.model != CHECKPOINT
                or not a.legacy_reference or a.media_fixtures or a.pinned_text or a.retokenize_text):
            p.error("NemoChonk requires the official Flash probe and a scored legacy reference")
        pin = identity(a.tokenizer.parent)
        legacy_input_doc = json.loads(a.legacy_reference.read_bytes())
        if (legacy_input_doc.get("schema") != "cuteafd.bench.reference/1"
                or legacy_input_doc.get("tokenizer_sha256") != pin["tokenizer_sha256"]
                or legacy_input_doc.get("source", {}).get("snapshot_identity") != pin):
            p.error("expected a scored legacy reference from the pinned Flash checkpoint")
    if a.retokenize_text:
        from tokenizers import Tokenizer
        if (not a.source_tokenizer or not a.source_sha256 or a.pinned_text or a.media_fixtures
                or a.recording or a.file_list or a.legacy_reference or a.family != "step5"):
            p.error("--retokenize-text requires Step-5, source tokenizer/hash and no generation inputs")
        arm = json.loads(a.arm_manifest.read_text())
        if a.checkpoint != a.model or arm.get("checkpoint") != a.checkpoint:
            p.error("retokenized reference checkpoint must match the requested root and snapshot")
        if arm.get("tokenizer_sha256") != hashlib.sha256(a.tokenizer.read_bytes()).hexdigest():
            p.error("retokenized reference tokenizer differs from the snapshot identity")
        from transformers import PreTrainedTokenizerFast
        template = a.tokenizer.parent / "chat_template.jinja"
        if not template.is_file():
            p.error("retokenization requires the checkpoint's own chat_template.jinja")
        # Match the official inference loader: AutoTokenizer rewrites this BPE
        # into a Llama tokenizer and can silently discard whitespace.
        target = PreTrainedTokenizerFast.from_pretrained(a.tokenizer.parent, local_files_only=True)
        legacy_source = None
        if any((a.legacy_source, a.legacy_source_sha256, a.legacy_source_revision)):
            if (not all((a.legacy_source, a.legacy_source_sha256, a.legacy_source_revision))
                    or not re.fullmatch(r"[0-9a-f]{40}", a.legacy_source_revision)
                    or hashlib.sha256(a.legacy_source.read_bytes()).hexdigest() != a.legacy_source_sha256):
                p.error("legacy extension requires its public revision and matching source hash")
            legacy_source = (a.legacy_source.read_text(), dict(path="PLAN.md", revision=a.legacy_source_revision,
                                                              sha256=a.legacy_source_sha256))
        manifest = retokenize_text_set(a.retokenize_text, Tokenizer.from_file(str(a.source_tokenizer)), target,
            family=a.family, model=a.model, version=a.version, arm=arm,
            source_sha256=a.source_sha256,
            source_tokenizer_sha256=hashlib.sha256(a.source_tokenizer.read_bytes()).hexdigest(),
            template_sha256=hashlib.sha256(template.read_bytes()).hexdigest(), legacy_source=legacy_source)
    elif a.pinned_text:
        if not a.source_tokenizer or not a.source_sha256 or a.media_fixtures or a.recording or a.file_list or a.legacy_reference:
            p.error("--pinned-text requires --source-tokenizer and no generation/media inputs")
        if a.checkpoint != a.model:
            p.error("pinned text reference checkpoint must be the requested root model")
        manifest = rebind_text_set(a.pinned_text, a.source_tokenizer, a.tokenizer, family=a.family,
                                  model=a.model, version=a.version, arm=json.loads(a.arm_manifest.read_text()),
                                  source_sha256=a.source_sha256)
    elif a.media_fixtures:
        if a.recording or a.file_list or a.legacy_reference:
            p.error("--media-fixtures cannot combine with text recipe recordings/files/legacy reference")
        manifest = build_vision_set(family=a.family, model=a.model, checkpoint=a.checkpoint, version=a.version,
            arm=json.loads(a.arm_manifest.read_text()), probe=ProbeClient(a.base_url, a.bench_token, a.timeout),
            fixtures=a.media_fixtures, tokenizer_sha256=hashlib.sha256(a.tokenizer.read_bytes()).hexdigest(),
            vision_manifest=a.vision_manifest, snapshot=a.snapshot, tower_only=a.tower_only)
    else:
        arm = json.loads(a.arm_manifest.read_text())
        if a.family == "nemochonk":
            arm_policy(arm, CHECKPOINT)
            if any(arm.get(k, v) != v for k, v in pin.items()):
                p.error("generation arm differs from the official Flash snapshot")
            arm.update(pin)
        if a.family == "nemochonk" and a.recipe == "v2":
            probe = NemoChonkProbe(a.base_url, a.bench_token, a.timeout, arm, pin, a.topup_b)
            arm.update(probe.identity)
        else:
            probe = ProbeClient(a.base_url, a.bench_token, a.timeout)
        if a.backend != "probe":
            if not a.response_cache or a.checkpoint != a.model:
                p.error("own-text backends require --response-cache and --checkpoint equal to --model")
            from fidelity_generation import APIClient, ChatRenderer, HFClient
            snapshot = a.snapshot or a.tokenizer.parent
            tokenizer_pin = tokenizer_identity(snapshot)
            if tokenizer_identity(a.tokenizer.parent) != tokenizer_pin:
                p.error("--tokenizer must match the generation snapshot")
            config = json.loads((snapshot / "config.json").read_text())
            tokenizer = load_tokenizer(a.tokenizer, chat=True)
            renderer = ChatRenderer(tokenizer, template_date=a.template_date,
                                    template_kwargs=TEMPLATE_KWARGS.get(a.family))
            identity = {**tokenizer_pin,
                        "config_sha256": hashlib.sha256((snapshot / "config.json").read_bytes()).hexdigest(),
                        "snapshot_revision": snapshot.name,
                        "generator_sha256": hashlib.sha256((ROOT / "python/reference/fidelity_generation.py").read_bytes()).hexdigest()}
            if hosted:
                from families.qwen4_moe.hosted_text import HostedClient
                if wire_free_plan is not None:
                    verify_wire_free_plan(wire_free_plan, renderer, identity, policy)
                probe = HostedClient(renderer, a.response_cache, identity=identity, policy=policy,
                    key_file=a.api_key_file, live=a.qwen4_moe_hosted_live, timeout=a.timeout)
                if wire_free_plan is not None and a.qwen4_moe_hosted_live:
                    # Explicit capture-only mode; reconstruct all receipts in a
                    # later invocation without the credential/live switch.
                    result = probe.capture_precommitted(wire_free_plan["manifest"], wire_free_plan["bodies"])
                    if result.get("complete") is not True:
                        raise ValueError("wire-free capture incomplete; ledger retained, no retry")
                    print("Wire-free fixed capture complete; no panel produced. Replay and validate offline.")
                    return
            elif a.backend == "api":
                if not all((a.api_base, a.api_model, a.api_key_file)):
                    p.error("API backend requires --api-base, --api-model and --api-key-file")
                client_class = APIClient
                if a.family == "ergo":
                    from families.ergo.text import MorphTextClient
                    client_class = MorphTextClient
                probe = client_class(renderer, a.response_cache, checkpoint=a.checkpoint, family=a.family,
                    base=a.api_base, model=a.api_model, key_file=a.api_key_file, timeout=a.timeout,
                    extra_body=json.loads(a.api_options.read_text()) if a.api_options else None, identity=identity,
                    wire_order=a.api_wire_order)
            elif a.backend == "engine":
                if not a.engine_base:
                    p.error("engine backend requires --engine-base")
                from fidelity_generation import EngineClient
                probe = EngineClient(renderer, a.response_cache, checkpoint=a.checkpoint, family=a.family,
                                     base=a.engine_base, token=a.bench_token, identity=identity, timeout=a.timeout)
            elif a.family == "qwen4_moe":
                from families.qwen4_moe.generation_identity import IdentityClient
                probe = IdentityClient(renderer, a.response_cache, snapshot=snapshot, identity=identity,
                    device=a.qwen4_moe_device, lfs_lock=a.qwen4_moe_lfs_lock, lfs_sha=a.qwen4_moe_lfs_sha,
                    runtime_lock=a.qwen4_moe_runtime_lock, runtime_sha=a.qwen4_moe_runtime_sha,
                    pilot=a.qwen4_moe_generation_identity, pilot_sha=a.qwen4_moe_generation_identity_sha,
                    topup_b=a.topup_b, precision=a.qwen4_moe_generation_dtype,
                    attention_route=a.qwen4_moe_attention_route or "eager")
            else:
                if a.family not in ("qwen3_5", "lfm3", "muse_glimmer") or config.get("model_type") != a.family:
                    p.error("HF backend requires an official dense Qwen3.5, LFM3 or Muse-Glimmer reference")
                probe = HFClient(renderer, a.response_cache, checkpoint=a.checkpoint, family=a.family,
                                 snapshot=snapshot, identity=identity)
            arm = {"checkpoint": a.checkpoint, **probe.identity,
                   "speculation": False, "prefix_cache": False}
        manifest = build_set(family=a.family, model=a.model, checkpoint=a.checkpoint, version=a.version,
            arm=arm, tokenizer=load_tokenizer(a.tokenizer), probe=probe,
            recordings=[json.loads(path.read_text()) for path in a.recording],
            files=json.loads(a.file_list.read_text()) if a.file_list else None,
            legacy_reference=None if hosted else legacy_input_doc or json.loads(legacy_path.read_bytes()),
            legacy_context=legacy_input_doc if hosted else None, recipe=a.recipe, topup_b=a.topup_b,
            wire_free_plan=wire_free_plan,
            legacy_provenance={"path":legacy_path.name,
                               "sha256":a.qwen4_moe_legacy_sha if a.family == "qwen4_moe" else hashlib.sha256(legacy_path.read_bytes()).hexdigest()})
    manifest["tokenizer_sha256"] = tokenizer_identity(a.tokenizer.parent)["tokenizer_sha256"]
    manifest["set_sha256"] = set_hash(manifest)
    out = a.out or ROOT / "set" / a.family / a.version / "windows.json"
    if out.exists():
        p.error("set versions are immutable; choose a new --version/output")
    out.parent.mkdir(parents=True, exist_ok=True)
    if hosted:
        probe.seal(a.qwen4_moe_hosted_evidence, manifest, a.snapshot)
        with (a.qwen4_moe_hosted_evidence/"legacy-context.json").open("xb") as receipt:
            receipt.write(canonical(legacy_input_doc) + b"\n")
    with out.open("xb") as output:
        output.write(canonical(manifest) + b"\n")
    count = len(manifest["windows"])
    if a.family == "qwen4_moe":
        from fidelity_split import standard_half
        counts = {half: sum(w["roles"][w["score_from"]:].count("gen") for w in manifest["windows"]
                           if standard_half(w["id"]) == half) for half in ("decode", "prefill")}
        print(f"Actual generated rows: {counts}; unscored own-text manifest (not a reference)")
        if min(counts.values()) < 10_000:
            raise ValueError("generated row floor missed; retain manifest/cache, use reviewed even B topup in a new set")
    print(f"{out}: {count} windows, {count * 512} rows, sha256 {manifest['set_sha256']}")


if __name__ == "__main__":
    main()
