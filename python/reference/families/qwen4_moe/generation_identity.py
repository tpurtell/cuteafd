"""Distinct same-route own-text identity; never certifies cached/replay F32 parity.

The authoritative scorer remains f32_golden. BF16 generation uses the pinned
vendor eager text forward and resident native BF16 weights; the huge PLE
embedding is looked up in verified shards, with no change to gathered bits.
"""
from __future__ import annotations

from enum import Enum
import hashlib
import math
import time
from pathlib import Path

from fidelity_windows import MAX_TOKENS, canonical, cuda_allocatable_memory_info
from . import generation_q256 as q256, model, sources, text

SCHEMA = "cuteafd.qwen4_moe.generation-identity/1"
PROMPTS_SCHEMA = "cuteafd.qwen4_moe.generation-identity-prompts/1"
MAX_RECIPE_SECONDS = 12 * 3600


class Precision(str, Enum):
    BF16 = "bfloat16"
    F32 = "float32"

    @property
    def route(self):
        return ("vendor-eager-native-bf16-resident-text-lazy-ple"
                if self is Precision.BF16 else "vendor-eager-ordered-f32-lazy-text")


class AttentionRoute(str, Enum):
    EAGER = "eager"
    Q256 = "q256"


Q256_BINDING_FIELDS = ("attention_q256_sha256", "attention_qtile", "attention_qtile_min_context")


def identity_contract(precision, attention_route=AttentionRoute.EAGER):
    precision, attention_route = Precision(precision), AttentionRoute(attention_route)
    if attention_route is AttentionRoute.Q256:
        if precision is not Precision.BF16:
            raise ValueError("Q256 requires native BF16 generation")
        return q256.SCHEMA, q256.ROUTE
    return SCHEMA, precision.route


def contract_binding(binding, schema, precision):
    """Exact mutually exclusive route versions, not receipt relabeling."""
    if schema == SCHEMA:
        if binding.get("route") != precision.route or any(k in binding for k in Q256_BINDING_FIELDS):
            raise ValueError("generation identity route differs")
        return AttentionRoute.EAGER
    if (schema != q256.SCHEMA or precision is not Precision.BF16 or binding.get("route") != q256.ROUTE
            or type(binding.get("attention_qtile")) is not int or binding["attention_qtile"] != q256.QTILE
            or type(binding.get("attention_qtile_min_context")) is not int
            or binding["attention_qtile_min_context"] != q256.MIN_TILED_Q
            or binding.get("attention_q256_sha256") != sources.sha256(q256.__file__)):
        raise ValueError("generation identity route differs")
    return AttentionRoute.Q256


def q256_source_metadata(binding, schema):
    """Publish explicit geometry/source pin only for the distinct Q256 route."""
    if schema == SCHEMA:
        return {}
    if contract_binding(binding, schema, Precision(binding["dtype"])) != AttentionRoute.Q256:
        raise ValueError("Q256 generation identity binding differs")
    return {key: binding[key] for key in Q256_BINDING_FIELDS}


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def binding_for(family, precision, attention_route=AttentionRoute.EAGER):
    import torch
    precision = Precision(precision)
    schema, route = identity_contract(precision, attention_route)
    binding = {**text.runtime_binding(family, family.device), "dtype": precision.value,
            "generation_adapter_sha256": sources.sha256(__file__),
            "native_text_adapter_sha256": sources.sha256(text.__file__),
            "route": route, "use_cache": True, "prefix_cache": False,
            "do_sample": False, "speculation": False,
            "gpu": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability())}
    if schema == q256.SCHEMA:
        binding.update(attention_q256_sha256=sources.sha256(q256.__file__),
                       attention_qtile=q256.QTILE, attention_qtile_min_context=q256.MIN_TILED_Q)
    return binding


def has_legacy_pilot(value):
    """Reject legacy proof fields anywhere in new identity metadata."""
    if isinstance(value, dict):
        return "greedy_pilot_sha256" in value or any(has_legacy_pilot(v) for v in value.values())
    if isinstance(value, list):
        return any(has_legacy_pilot(v) for v in value)
    return False


def deterministic_request(body):
    return (isinstance(body, dict)
            and type(body.get("temperature")) in (int, float) and body["temperature"] == 0
            and type(body.get("seed")) is int and body["seed"] == 0
            and body.get("stream") is False)


def valid_arm(arm):
    if not isinstance(arm, dict) or not isinstance(arm.get("source_pin"), dict):
        return False
    binding = arm["source_pin"]
    try:
        precision = Precision(arm.get("dtype"))
        schema = arm.get("generation_identity_schema")
        attention_route = contract_binding(binding, schema, precision)
        expected_schema, route = identity_contract(precision, attention_route)
    except ValueError:
        return False
    return (arm.get("text_source") == "hf"
            and schema == expected_schema
            and sources.digest_is_sha256(arm.get("generation_identity_sha256"))
            and not has_legacy_pilot(arm)
            and binding.get("dtype") == precision.value
            and binding.get("route") == route
            and binding.get("use_cache") is True
            and binding.get("prefix_cache") is False
            and binding.get("do_sample") is False
            and binding.get("speculation") is False
            and arm.get("generation_route") == route
            and arm.get("in_request_cache") is True
            and arm.get("do_sample") is False)


def _ids(ids):
    return (isinstance(ids, list) and bool(ids)
            and all(type(i) is int and 0 <= i < 248320 for i in ids))


def _positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def validate_identity(receipt, binding):
    """Validate two independent cold-cache same-route measurements, not replay.

    Raw logit row digests cover native dtype bytes, not F32 rounded summaries.
    The legacy cross-route gate remains separate; native eager /1 and
    Q256 /2 are mutually exclusive typed contracts.
    """
    if (not isinstance(receipt, dict) or receipt.get("schema") not in (SCHEMA, q256.SCHEMA)
            or receipt.get("passed") is not True or receipt.get("binding") != binding
            or not isinstance(binding, dict)
            or has_legacy_pilot(receipt)
            or not sources.digest_is_sha256(receipt.get("prompts_sha256"))):
        raise ValueError("missing matching measured generation identity")
    try:
        precision = Precision(binding.get("dtype"))
    except ValueError as error:
        raise ValueError("unsupported generation dtype") from error
    contract_binding(binding, receipt["schema"], precision)
    capability = binding.get("compute_capability")
    if (not isinstance(capability, list) or len(capability) != 2
            or any(type(x) is not int or x < 0 for x in capability)
            or not isinstance(binding.get("gpu"), str) or not binding["gpu"]
            or binding.get("device") != "cuda"
            or binding.get("use_cache") is not True or binding.get("prefix_cache") is not False
            or binding.get("do_sample") is not False or binding.get("speculation") is not False):
        raise ValueError("generation identity route differs")
    rows = receipt.get("cases")
    if not isinstance(rows, list) or not rows or any(not isinstance(r, dict) for r in rows):
        raise ValueError("missing identity cases")
    seen = set()
    for row in rows:
        prompt, limit, block = row.get("prompt_ids"), row.get("requested_limit"), row.get("block")
        if (not _ids(prompt) or type(limit) is not int or not 1 <= limit <= 1024
                or len(prompt) + limit > MAX_TOKENS or block not in {"A", "B", "D", "E"}
                or row.get("prompt_sha256") != digest(prompt)
                or row["prompt_sha256"] in seen
                or not sources.digest_is_sha256(row.get("request_sha256"))
                or type(row.get("tool_turn")) is not bool):
            raise ValueError("invalid identity prompt provenance")
        seen.add(row["prompt_sha256"])
        arms = row.get("arms")
        if not isinstance(arms, list) or len(arms) != 2 or any(not isinstance(a, dict) for a in arms):
            raise ValueError("requires two independent cold-cache arms")
        for i, arm in enumerate(arms):
            ids, hashes = arm.get("generated_ids"), arm.get("logits_sha256")
            if (type(arm.get("cold_arm")) is not int or arm["cold_arm"] != i
                    or arm.get("initial_cache") != "none" or arm.get("finite") is not True
                    or not _ids(ids) or not 1 <= len(ids) <= limit
                    or any(x in text.STOP_IDS for x in ids[:-1])
                    or (len(ids) < limit and ids[-1] not in text.STOP_IDS)
                    or not isinstance(hashes, list) or len(hashes) != len(ids)
                    or not all(sources.digest_is_sha256(x) for x in hashes)
                    or arm.get("logits_dtype") != precision.value
                    or not _positive(arm.get("seconds"))
                    or not _positive(arm.get("prefill_seconds"))
                    or arm["prefill_seconds"] > arm["seconds"]
                    or not _positive(arm.get("peak_cuda_bytes"))
                    or not _positive(arm.get("peak_rss_bytes"))):
                raise ValueError("invalid cold-arm identity evidence")
        if (arms[0]["generated_ids"] != arms[1]["generated_ids"]
                or arms[0]["logits_sha256"] != arms[1]["logits_sha256"]):
            raise ValueError("same-route native IDs or logit bytes differ")
        parsed = row.get("parse")
        if (not isinstance(parsed, dict) or parsed.get("retokenization") !=
                "none: native generated IDs and ID-level parser"
                or parsed.get("parse_outcome") not in {"parsed", "incomplete_or_malformed"}
                or parsed.get("stop") != ("im_end" if arms[0]["generated_ids"][-1] == text.IM_END
                  else "endoftext" if arms[0]["generated_ids"][-1] == text.STOP_IDS[1] else "length")):
            raise ValueError("missing native parse/stop evidence")
    if not (any(len(r["prompt_ids"]) < 2048 and len(r["arms"][0]["generated_ids"]) >= 32 for r in rows)
            and any(8192 <= len(r["prompt_ids"]) < MAX_TOKENS for r in rows)
            and any(r["tool_turn"] for r in rows)
            and {r["block"] for r in rows} == {"A", "B", "D", "E"}):
        raise ValueError("identity lacks short 32-gen, long, tool and A/B/D/E coverage")
    budget, topup, forecast = (receipt.get(k) for k in
                              ("forecast_tokens", "planned_topup_b", "forecast_seconds"))
    if (type(topup) is not int or topup < 0 or topup % 2 or type(budget) is not int
            or budget < (53 + topup) * 1024 or not _positive(forecast)
            or forecast > MAX_RECIPE_SECONDS
            or not math.isclose(forecast, forecast_seconds(rows, budget), rel_tol=1e-9)):
        raise ValueError("unapproved identity full-recipe wall-time forecast")


def validate_prompt_manifest(receipt, manifest, sha):
    if (receipt.get("prompts_sha256") != sha or not isinstance(manifest, dict)
            or has_legacy_pilot(manifest)
            or manifest.get("schema") != PROMPTS_SCHEMA
            or not isinstance(manifest.get("cases"), list)
            or len(manifest["cases"]) != len(receipt["cases"])):
        raise ValueError("generation identity prompt manifest differs")
    for row, case in zip(receipt["cases"], manifest["cases"]):
        if not isinstance(case, dict) or not isinstance(case.get("body"), dict):
            raise ValueError("invalid identity manifest case")
        body = case["body"]
        if (row["request_sha256"] != digest(body) or row["block"] != case.get("block")
                or type(case.get("limit")) is not int or row["requested_limit"] != case.get("limit")
                or row["tool_turn"] != bool(body.get("tools"))
                or not deterministic_request(body)):
            raise ValueError("generation identity case request differs")


def forecast_seconds(rows, budget):
    return max(a["seconds"] / len(a["generated_ids"]) for r in rows for a in r["arms"]) * budget


def bf16_ple(checkpoint, prefix, rows, dim, device):
    """Exact native BF16 row gather; no resident 41GB PLE table or cast."""
    import torch
    from safetensors import safe_open

    class Table(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("weight", torch.empty(0, dtype=torch.bfloat16, device=device),
                                 persistent=False)

        def forward(self, ids):
            unique, inverse = torch.unique(ids.reshape(-1).cpu(), return_inverse=True)
            if not unique.numel() or int(unique.min()) < 0 or int(unique.max()) >= rows:
                raise ValueError("PLE IDs out of original table range")
            out = torch.empty((unique.numel(), dim), dtype=torch.bfloat16)
            for shard in torch.unique(unique // model.SHARD_ROWS).tolist():
                pick = (unique // model.SHARD_ROWS == shard).nonzero().flatten()
                name = f"{prefix}shard_{shard}.weight"
                with safe_open(str(checkpoint.snapshot / checkpoint.index[name]), framework="pt", device="cpu") as handle:
                    view = handle.get_slice(name)
                    for j in pick.tolist():
                        started = time.monotonic()
                        row = int(unique[j]) - shard * model.SHARD_ROWS
                        value = view[row:row+1]
                        if value.dtype != torch.bfloat16 or tuple(value.shape) != (1, dim):
                            raise ValueError("original BF16 PLE row differs")
                        out[j] = value[0]
                        model.record_demand_read(checkpoint, "ple", value.numel()*value.element_size(),
                                                 time.monotonic()-started)
                    del value, view
            return out[inverse].reshape(*ids.shape, dim).to(ids.device)
    return Table()


def admit_resident_text(cuda, extent, **host_paths):
    """Charge exact stored residency against shared UMA/discrete headroom.

    No workspace claim or arbitrary reserve: actual forward allocations can
    still fail the identity pilot. Shared helper avoids double-counting cache.
    """
    if type(extent) is not int or extent <= 0:
        raise ValueError("invalid BF16 resident text extent")
    cuda.synchronize()
    free, total, measure = cuda_allocatable_memory_info(cuda, **host_paths)
    if (type(free) is not int or type(total) is not int or not 0 <= free <= total
            or total <= 0 or measure not in {"MemAvailable", "cudaMemGetInfo"}):
        raise ValueError("invalid allocatable CUDA memory measurement")
    if extent > free:
        raise ValueError(f"BF16 resident text requires {extent} bytes; allocatable {free} of {total} ({measure})")
    return free, total, measure


class BF16Greedy:
    """Text-only native vendor BF16 without F32 geometry patches or MTP."""

    def __init__(self, family, attention_route=AttentionRoute.EAGER):
        import torch
        self.family = family
        self.attention_route = AttentionRoute(attention_route)
        # The Family constructor verified all payloads and exact text inventory.
        # We intentionally retain native vendor rotary F32 buffers, not promote
        # BF16 parameter tensors. Meta modules allocate no real checkpoint data.
        with family.trace.span("bf16_meta"), torch.device("meta"):
            self.text = family.reference.Qwen4MoeTextModel(family.config)
        self.text.rotary_emb = family.rotary
        # Count actual stored resident bytes (PLE is demand-read), no margin
        # or claims about forward workspace. OOM is a pilot stop, not fallback.
        extent = 0
        for name in family.outer_tensors("final"):
            _, spec = family.checkpoint.descriptor(name)
            extent += spec["data_offsets"][1]-spec["data_offsets"][0]
        for index in range(family.layers):
            for name in family.tensors(index):
                if model.PLE not in name or not name.endswith(".weight"):
                    _, spec = family.checkpoint.descriptor(name)
                    extent += spec["data_offsets"][1]-spec["data_offsets"][0]
        free, total, measure = admit_resident_text(torch.cuda, extent)
        with family.trace.span("bf16_resident_load", resident_bytes=extent,
                               allocatable_bytes=free, device_total_bytes=total,
                               admission_measure=measure):
            def fill(module, local, stored_name):
                stored = family.checkpoint.get(stored_name, family.device)
                family._fill(module, local, stored)
            fill(self.text.embed_tokens, "weight", model.PREFIX + "embed_tokens.weight")
            for index in range(family.layers):
                layer = self.text.layers[index]
                prefix = f"{model.PREFIX}layers.{index}."
                for name, value in list(layer.named_parameters()) + list(layer.named_buffers()):
                    if name == model.PLE + "weight":
                        layer.ple.ple_embedding.ngram_embedding = bf16_ple(
                            family.checkpoint, prefix + model.PLE, value.shape[0], value.shape[1], family.device)
                    else:
                        fill(layer, name, prefix + name)
                family.checkpoint.close()
            for name, _ in self.text.hyper_connection_mixer.named_parameters():
                fill(self.text.hyper_connection_mixer, name, model.PREFIX + "hyper_connection_mixer." + name)
            self.head = family.checkpoint.get("lm_head.weight", family.device)
            family.checkpoint.close()
        if (self.head.dtype != torch.bfloat16 or any(p.is_meta or p.dtype != torch.bfloat16
                for p in self.text.parameters()) or any(b.is_meta for b in self.text.buffers())):
            raise ValueError("incomplete or non-BF16 native text model")
        self.text.eval()

    def row(self, ids, *, cache=None):
        import torch
        import torch.nn.functional as F
        if not _ids(ids):
            raise ValueError("invalid native generation IDs")
        with torch.inference_mode():
            value = torch.tensor([ids], dtype=torch.long, device=self.family.device)
            if self.attention_route is AttentionRoute.Q256 and q256.use_q256(len(ids), cache):
                with q256.long_prefill(self.family.reference, self.text, self.family.trace, torch.cuda):
                    output = self.text(input_ids=value, cache=cache, use_cache=True, output_attentions=False)
            else:
                output = self.text(input_ids=value, cache=cache, use_cache=True)
            if output.last_hidden_state.dtype != torch.bfloat16 or output.cache is None:
                raise ValueError("vendor BF16 hidden/cache contract differs")
            row = F.linear(output.last_hidden_state[:, -1], self.head)[0]
        if row.dtype != torch.bfloat16 or tuple(row.shape) != (248320,) or not torch.isfinite(row).all():
            raise ValueError("invalid BF16 generation row")
        return row, output.cache


def driver_for(family, precision, attention_route=AttentionRoute.EAGER):
    identity_contract(precision, attention_route)
    return (BF16Greedy(family, attention_route=attention_route)
            if Precision(precision) is Precision.BF16 else text.CachedGreedy(family))


def generate(driver, prompt, limit, *, deadline, capture_hashes=False, expected=None):
    """New cache per arm/request; abort immediately on a mismatching second row."""
    import torch
    if not _ids(prompt) or type(limit) is not int or not 1 <= limit <= 1024 or len(prompt) + limit > MAX_TOKENS:
        raise ValueError("generation exceeds fixed recipe extent")
    if expected is not None and not capture_hashes:
        raise ValueError("identity comparison requires exact row hashes")
    ids, hashes, cache = [], [], None
    started = time.monotonic()
    prefill_seconds = None
    for step in range(limit):
        if time.monotonic() >= deadline:
            raise TimeoutError("approved generation wall time expired")
        row, cache = driver.row(prompt if not ids else ids[-1:], cache=cache)
        if not torch.isfinite(row).all() or cache is None:
            raise ValueError("nonfinite or missing cache row")
        next_id = int(row.argmax())
        if capture_hashes:
            hashes.append(hashlib.sha256(row.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest())
        if expected is not None and (step >= len(expected["generated_ids"])
                or next_id != expected["generated_ids"][step] or hashes[-1] != expected["logits_sha256"][step]):
            trace = driver.family.trace
            trace.emit("record", "identity_mismatch", trace.next_id, step=step,
                       prompt_sha256=digest(prompt), prefix_sha256=digest(prompt+ids),
                       actual_id=next_id, actual_logits_sha256=hashes[-1],
                       expected_id=(expected["generated_ids"][step]
                                    if step < len(expected["generated_ids"]) else None),
                       expected_logits_sha256=(expected["logits_sha256"][step]
                                               if step < len(expected["logits_sha256"]) else None),
                       accepted_ids=ids, passed=False)
            trace.next_id += 1
            raise ValueError(f"same-route identity failed at token {step}")
        ids.append(next_id)
        if step == 0:
            prefill_seconds = time.monotonic()-started
        if next_id in text.STOP_IDS:
            break
    if time.monotonic() >= deadline:
        raise TimeoutError("approved generation wall time expired")
    if expected is not None and ids != expected["generated_ids"]:
        raise ValueError("same-route identity length differs")
    return ids, hashes, prefill_seconds, time.monotonic()-started


class IdentityClient(text.Qwen4MoeHFClient):
    def __init__(self, renderer, cache, *, snapshot, identity, device, lfs_lock, lfs_sha,
                 runtime_lock, runtime_sha, pilot, pilot_sha, topup_b, precision,
                 attention_route=AttentionRoute.EAGER):
        from .f32_golden import Family
        precision, attention_route = Precision(precision), AttentionRoute(attention_route)
        schema, route = identity_contract(precision, attention_route)
        receipt = sources.sealed_json(pilot, pilot_sha)
        # Fail before payload/model initialization on wrong schema, dtype or red.
        validate_identity(receipt, receipt.get("binding") if isinstance(receipt, dict) else None)
        if (device != "cuda" or receipt["binding"]["dtype"] != precision.value
                or receipt["schema"] != schema or receipt["binding"].get("route") != route):
            raise ValueError("approved CUDA own-text precision required")
        self.family_model = Family(snapshot, device=device, lfs_lock=lfs_lock, lfs_sha=lfs_sha,
                                   runtime_lock=runtime_lock, runtime_sha=runtime_sha)
        binding = binding_for(self.family_model, precision, attention_route)
        validate_identity(receipt, binding)
        if receipt["planned_topup_b"] != topup_b:
            raise ValueError("reviewed identity topup plan differs")
        self.precision, self.attention_route = precision, attention_route
        self.budget, self.used_tokens = receipt["forecast_tokens"], 0
        self.deadline = time.monotonic() + MAX_RECIPE_SECONDS
        self.parse, self.driver = text.native_parser(renderer.tokenizer), None
        text.TextGenerator.__init__(self, renderer, cache, checkpoint=sources.CHECKPOINT, family="qwen4_moe",
            identity={**identity, "text_source": "hf", "dtype": precision.value,
                "do_sample": False, "generation_identity_schema": schema,
                "generation_identity_sha256": pilot_sha, "generation_route": route,
                "in_request_cache": True, "source_pin": binding})

    def __call__(self, body):
        # Validate before consulting the inherited response cache, too.
        if not deterministic_request(body):
            raise ValueError("requires deterministic fixed v2 greedy request")
        return super().__call__(body)

    def generate(self, body):
        if not deterministic_request(body):
            raise ValueError("requires deterministic fixed v2 greedy request")
        if self.used_tokens + body["max_tokens"] > self.budget:
            raise ValueError("reviewed greedy token budget exhausted")
        if self.driver is None:
            self.driver = driver_for(self.family_model, self.precision, self.attention_route)
        prompt = self.renderer.prompt(body)
        ids, _, _, _ = generate(self.driver, prompt, body["max_tokens"], deadline=self.deadline)
        return {"generated": ids, "prompt_sha256": digest(prompt)}


def main(argv=None):
    """Actual identity pilot only with separately granted CUDA venue."""
    import argparse
    import resource
    from checkpoint_tokenizer import load_tokenizer
    from fidelity_generation import ChatRenderer
    from .f32_golden import Family
    from .phase_trace import PhaseTrace

    p = argparse.ArgumentParser(description=main.__doc__)
    for name in ("snapshot", "lfs-lock", "runtime-lock", "prompts", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    for name in ("lfs-sha", "runtime-sha", "prompts-sha"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--precision", choices=[x.value for x in Precision], required=True)
    p.add_argument("--attention-route", choices=[x.value for x in AttentionRoute], default="eager")
    p.add_argument("--device", choices=["cuda"], required=True)
    p.add_argument("--wall-seconds", type=int, required=True)
    p.add_argument("--forecast-tokens", type=int, required=True)
    p.add_argument("--planned-topup-b", type=int, required=True)
    a = p.parse_args(argv)
    partial = a.out.with_suffix(a.out.suffix+".partial")
    if (a.out.exists() or partial.exists() or not 0 < a.wall_seconds <= MAX_RECIPE_SECONDS
            or a.planned_topup_b < 0 or a.planned_topup_b % 2
            or a.forecast_tokens < (53+a.planned_topup_b)*1024):
        p.error("fresh identity receipt and reviewed wall/token budget required")
    cases = sources.sealed_json(a.prompts, a.prompts_sha)
    if (cases.get("schema") != PROMPTS_SCHEMA or has_legacy_pilot(cases)
            or not isinstance(cases.get("cases"), list) or not cases["cases"]):
        p.error("requires distinct sealed identity-prompt manifest")
    precision, attention_route = Precision(a.precision), AttentionRoute(a.attention_route)
    schema, _ = identity_contract(precision, attention_route)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    trace = PhaseTrace(a.out.with_suffix(a.out.suffix+".phases.jsonl"))
    started = time.monotonic()
    deadline = started+a.wall_seconds
    sources.verify_metadata(a.snapshot)
    renderer = ChatRenderer(load_tokenizer(a.snapshot, chat=True))
    parser = text.native_parser(renderer.tokenizer)
    prepared = []
    for case in cases["cases"]:
        body, limit = case["body"], case["limit"]
        if (case.get("block") not in {"A", "B", "D", "E"} or not deterministic_request(body)
                or type(limit) is not int or not 1 <= limit <= 1024):
            raise ValueError("invalid identity prompt request")
        prompt = renderer.prompt(body)
        if not _ids(prompt) or len(prompt)+limit > MAX_TOKENS:
            raise ValueError("invalid native identity prompt extent")
        prepared.append((case, prompt))
    if ({c["block"] for c, _ in prepared} != {"A","B","D","E"}
            or len({digest(ids) for _, ids in prepared}) != len(prepared)
            or not any(len(ids)<2048 and c["limit"]>=32 for c, ids in prepared)
            or not any(8192<=len(ids)<MAX_TOKENS for _, ids in prepared)
            or not any(c["body"].get("tools") for c, _ in prepared)):
        raise ValueError("identity prompt manifest lacks required distinct strata")
    family = Family(a.snapshot, device=a.device, lfs_lock=a.lfs_lock, lfs_sha=a.lfs_sha,
                    runtime_lock=a.runtime_lock, runtime_sha=a.runtime_sha, trace=trace)
    binding = binding_for(family, precision, attention_route)
    driver = driver_for(family, precision, attention_route)
    import torch
    import os
    measured = []
    receipt = {"schema": schema, "binding": binding, "prompts_sha256": a.prompts_sha,
               "cases": measured, "forecast_tokens": a.forecast_tokens,
               "planned_topup_b": a.planned_topup_b, "passed": False}

    def persist():
        pending = partial.with_suffix(partial.suffix+".pending")
        with pending.open("wb") as f:
            f.write(canonical(receipt)+b"\n")
            f.flush()
            os.fsync(f.fileno())
        pending.replace(partial)

    try:
        for case, prompt in prepared:
            body, limit = case["body"], case["limit"]
            record = {"block": case["block"], "prompt_ids": prompt, "prompt_sha256": digest(prompt),
                      "request_sha256": digest(body), "requested_limit": limit,
                      "tool_turn": bool(body.get("tools")), "arms": []}
            measured.append(record)
            for index in range(2):
                # Prior arm's cache has fallen out of scope. Return only
                # unused allocator blocks, never live weights or state.
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                with trace.span("identity_arm", block=case["block"], cold_arm=index, prompt_tokens=len(prompt)):
                    ids, hashes, prefill, seconds = generate(driver, prompt, limit, deadline=deadline,
                        capture_hashes=True, expected=record["arms"][0] if index else None)
                record["arms"].append({"cold_arm": index, "initial_cache": "none", "generated_ids": ids,
                    "logits_dtype": precision.value, "logits_sha256": hashes, "finite": True,
                    "seconds": seconds, "prefill_seconds": prefill,
                    "peak_cuda_bytes": torch.cuda.max_memory_allocated(),
                    "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024})
                persist()
            _, record["parse"] = text.assistant_ids(renderer.tokenizer, prompt, ids, parser,
                                                   turn=len(body["messages"]))
            persist()
        receipt["forecast_seconds"] = forecast_seconds(measured, a.forecast_tokens)
        receipt["passed"] = True
        validate_identity(receipt, binding)
        validate_prompt_manifest(receipt, cases, a.prompts_sha)
    except Exception as error:
        receipt["passed"] = False
        receipt["failure"] = str(error)
        persist()
        raise
    with a.out.open("xb") as f:
        f.write(canonical(receipt)+b"\n")
        f.flush()
        os.fsync(f.fileno())
    print(f"generation identity receipt sha256 {sources.sha256(a.out)}")


if __name__ == "__main__":
    main()
