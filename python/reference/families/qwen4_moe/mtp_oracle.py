#!/usr/bin/env python3
"""Qwen4-35B MTP header preflight and inputs from the official FP8 target.

The supported HF class skips mtp.*. This module cannot execute an independent
draft forward or certify speculative state. The optional target hooks run only
inside the verified, offline, original FP8 greedy pilot.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "reference-lock.json").read_bytes())
LAYOUT = json.loads((HERE / "mtp-layout.json").read_bytes())
HIDDEN = "model.language_model.hyper_connection_mixer:forward_pre"
CAPTURE = "mtp-target-inputs.safetensors"
SOURCE = "cuteafd.qwen4-moe.official-fp8-mtp-inputs/1"
NO_ORACLE = "independent qwen4_moe MTP forward and state oracle is unavailable"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def expanded_layout():
    tensors = {}
    for key, metadata in LAYOUT["tensor_groups"].items():
        for name in ([key.format(expert=i) for i in range(256)] if "{expert}" in key else [key]):
            tensors[name] = metadata
    return tensors


def audit(snapshot):
    require(snapshot.name == LOCK["snapshot_revision"], "expected official snapshot revision")
    for name in ["config.json", "model.safetensors.index.json"]:
        require(digest(snapshot / name) == LOCK["snapshot_files"][name], f"wrong official {name}")
    config = json.loads((snapshot / "config.json").read_bytes())
    require(config["architectures"] == ["Qwen4MoeForConditionalGeneration"] and config["model_type"] == "qwen4_moe",
            "wrong target architecture")
    index = json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
    expected = expanded_layout()
    shared = {"model.language_model.embed_tokens.weight", "lm_head.weight"}
    require({k for k in index if k.startswith("mtp.")} | shared == set(expected), "wrong MTP inventory")
    require({index[k] for k in expected} == set(LAYOUT["selected_shards"]), "wrong MTP shard mapping")
    counts, payload_bytes, checked = Counter(), Counter(), set()
    for name, identity in LAYOUT["selected_shards"].items():
        shard = snapshot / name
        require(shard.stat().st_size == identity["bytes"], f"unrecognized {name} extent")
        with shard.open("rb") as handle:
            size = int.from_bytes(handle.read(8), "little")
            require(size == identity["header_bytes"], f"wrong {name} header size")
            raw = handle.read(size)
        require(hashlib.sha256(raw).hexdigest() == identity["header_sha256"], f"wrong header digest: {name}")
        header = json.loads(raw)
        for key in expected.keys() & header.keys():
            tensor = header[key]
            require(index[key] == name and key not in checked, f"wrong shard for {key}")
            require(expected[key] == {k: tensor[k] for k in ("dtype", "shape")}, f"wrong geometry: {key}")
            lo, hi = tensor["data_offsets"]
            nbytes = math.prod(tensor["shape"]) * {"F8_E4M3": 1, "F32": 4, "BF16": 2}[tensor["dtype"]]
            require(0 <= lo <= hi <= identity["bytes"] - size - 8 and hi-lo == nbytes, f"wrong extent: {key}")
            checked.add(key)
            if key not in shared:
                counts[tensor["dtype"]] += 1
                payload_bytes[tensor["dtype"]] += nbytes
    require(checked == set(expected), "incomplete MTP inventory")
    return {"checkpoint": LOCK["checkpoint"], "revision": snapshot.name, "mtp_tensor_counts": dict(counts),
            "mtp_stored_bytes": dict(payload_bytes), "shared_target_tensors": sorted(shared),
            "header_bytes_read": sum(8 + s["header_bytes"] for s in LAYOUT["selected_shards"].values()),
            "weight_payload_bytes_read": 0, "weight_payloads_verified": False,
            "independent_mtp_forward": False, "strict_state_verified": False}


@contextmanager
def target_hooks(model):
    """Record actual target prefill and cached decode rows before the final HC mixer."""
    import torch
    text = model.model.language_model
    positions, hidden, input_ids, decisions = [], [], [], []

    def before_text(_module, _args, kwargs):
        ids = kwargs["ple_input_ids"]
        require(ids.dtype == torch.int64 and ids.ndim == 2 and ids.shape[0] == 1,
                "expected actual target text input IDs")
        input_ids.append(ids[0].detach().cpu().clone())

    def after_head(_module, _args, logits):
        require(logits.ndim == 3 and logits.shape[0] == 1 and logits.shape[-1] == 248320,
                "expected full target head for greedy decision")
        decisions.append(logits[0, -1].detach().argmax().cpu())

    def before_rotary(_module, args):
        pos = args[1]
        require(pos.dtype == torch.int64 and pos.ndim == 3 and tuple(pos.shape[:2]) == (3, 1),
                "expected three real text RoPE position lanes")
        positions.append(pos[:, 0].detach().cpu().clone())

    def before_mixer(_module, args):
        value = args[0]
        require(value.dtype == torch.bfloat16 and value.is_cuda and value.ndim == 3
                and value.shape[0] == 1 and value.shape[-1] == 8192, "expected native BF16 target HC row")
        hidden.append(value[0].detach().cpu().contiguous().clone())

    with ExitStack() as stack:
        stack.callback(text.register_forward_pre_hook(before_text, with_kwargs=True).remove)
        stack.callback(model.lm_head.register_forward_hook(after_head).remove)
        stack.callback(text.rotary_emb.register_forward_pre_hook(before_rotary).remove)
        stack.callback(text.hyper_connection_mixer.register_forward_pre_hook(before_mixer).remove)
        yield (positions, hidden, input_ids, decisions)


def write_capture(directory, captured, prompt, continuation):
    import torch
    from safetensors.torch import save_file
    positions, hidden, input_ids, decisions = captured
    steps = [row.shape[0] for row in hidden]
    require(bool(prompt) and bool(continuation), "target capture requires actual prompt and generated tokens")
    require(steps == [len(prompt)] + [1] * (len(continuation) - 1), "unexpected target generation call schedule")
    require(len(positions) == len(steps) and all(p.shape[-1] == n for p, n in zip(positions, steps)),
            "target position hooks do not match HC hooks")
    tokens = prompt + continuation
    require([t.numel() for t in input_ids] == steps, "input ID hooks do not match target steps")
    actual_ids, greedy = torch.cat(input_ids), torch.stack(decisions)
    require(actual_ids.tolist() == tokens[:-1] and greedy.tolist() == continuation,
            "actual target inputs or head argmax differ from greedy pilot")
    pos = torch.cat(positions, dim=1).contiguous()
    require(torch.equal(pos, torch.arange(len(tokens)-1).expand(3, -1)), "unexpected target text positions")
    path = directory / CAPTURE
    save_file({"target_pre_mixer": torch.cat(hidden), "target_mrope": pos,
               "target_token_ids": actual_ids, "next_token_ids": torch.tensor(tokens[1:]),
               "generated_argmax_ids": greedy}, str(path))
    return {"schema": SOURCE, "hook": HIDDEN, "file": CAPTURE, "sha256": digest(path), "steps": steps,
            "first_generated_pair": len(prompt)-1, "rows": len(tokens)-1, "scope": "target-inputs-only"}


def inspect_pilot(directory, expected_digest=None):
    """Consume only a pilot authenticated by an independently sealed receipt."""
    require(bool(expected_digest), "pilot inspection requires a separately sealed receipt")
    payload = (directory / "pilot.json").read_bytes()
    require(hashlib.sha256(payload).hexdigest() == expected_digest,
            "pilot differs from its separately sealed receipt")
    # Parse the exact bytes authenticated above; never reopen pilot.json here.
    return _inspect_pilot_payload(directory, payload)


def _inspect_pilot_payload(directory, payload):
    """Validate authenticated or freshly produced payload; not an attestation."""
    pilot = json.loads(payload)
    ident, source = pilot["snapshot_identity"], pilot["source_pin"]
    require(pilot["mode"] == "local-greedy-diagnostic" and pilot["generation_source"] == LOCK["checkpoint"]
            and pilot["mtp"] is False and pilot["score_geometry"] == "official-full", "wrong pilot source")
    require(ident["checkpoint"] == LOCK["checkpoint"] and ident["snapshot_revision"] == LOCK["snapshot_revision"]
            and ident["weight_payloads_verified"] is True and ident["headers_sha256"] == LOCK["headers_sha256"]
            and ident["config_sha256"] == LOCK["snapshot_files"]["config.json"], "target weights not authenticated")
    require(source["torch"] == LOCK["torch_version"] and source["cuda"] == LOCK["torch_cuda"]
            and source["packages"]["transformers"] == LOCK["transformers_version"], "incorrect vendor runtime")
    for key in ["transformers_revision", "kernel_revision", "kernel_metadata_sha256", "reference_image"]:
        require(source[key] == LOCK[key], f"wrong target source {key}")
    require(source["reference"] == "Qwen4MoeForConditionalGeneration", "wrong target implementation")
    info = pilot.get("mtp_target_inputs")
    require(isinstance(info, dict) and info.get("schema") == SOURCE and info.get("hook") == HIDDEN
            and info.get("file") == CAPTURE and info.get("scope") == "target-inputs-only", "no original target capture")
    prompt, continuation = pilot["prompt_ids"], pilot["generated_ids"]
    require(prompt == LOCK["pilot_input_ids"] and pilot["prompt_source"] == "official README-tokenizer.md text-only example"
            and pilot["reasoning_effort"] == "high" and pilot["preserve_thinking"] is True, "wrong pilot input")
    require(bool(prompt) and bool(continuation) and all(type(v) is int and 0 <= v < 248320 for v in prompt + continuation),
            "invalid target tokens")
    tokens = prompt + continuation
    n = len(tokens)-1
    require(info["steps"] == [len(prompt)] + [1] * (len(continuation)-1) and info["rows"] == n
            and info["first_generated_pair"] == len(prompt)-1, "wrong target row ordering")
    capture = directory / CAPTURE
    require(digest(capture) == info["sha256"], "target capture checksum mismatch")
    # All metadata and the capture hash are checked before requiring vendor
    # runtime dependencies. Invalid or unsealed inputs never reach Torch.
    import torch
    from safetensors import safe_open
    with safe_open(str(capture), framework="pt", device="cpu") as f:
        expected = {"target_pre_mixer": ("BF16", [n,8192]), "target_mrope": ("I64", [3,n]),
                    "target_token_ids": ("I64", [n]), "next_token_ids": ("I64", [n]),
                    "generated_argmax_ids": ("I64", [len(continuation)])}
        require(set(f.keys()) == set(expected), "wrong capture inventory")
        for key, shape in expected.items():
            view = f.get_slice(key)
            require((view.get_dtype(), view.get_shape()) == shape, f"wrong {key} dtype/shape")
        require(f.get_tensor("target_token_ids").tolist() == tokens[:-1]
                and f.get_tensor("next_token_ids").tolist() == tokens[1:]
                and f.get_tensor("generated_argmax_ids").tolist() == continuation, "wrong hidden-to-next-token alignment")
        require(torch.equal(f.get_tensor("target_mrope"), torch.arange(n).expand(3,-1)), "wrong absolute target positions")
    return {"scope": "target-inputs-only", "rows": n, "generated_pairs": len(continuation),
            "pilot_sha256": hashlib.sha256(payload).hexdigest(), "capture_sha256": info["sha256"],
            "independent_mtp_forward": False, "strict_state_verified": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--audit-snapshot", type=Path)
    group.add_argument("--inspect-pilot", type=Path)
    group.add_argument("--require-independent-forward", action="store_true")
    parser.add_argument("--expected-pilot-sha256", help="digest of pilot.json from the independently sealed pilot receipt")
    args = parser.parse_args()
    if args.inspect_pilot and not args.expected_pilot_sha256:
        parser.error("--inspect-pilot requires --expected-pilot-sha256")
    if args.require_independent_forward:
        parser.exit(2, NO_ORACLE + "\n")
    print(json.dumps(audit(args.audit_snapshot) if args.audit_snapshot else inspect_pilot(args.inspect_pilot, args.expected_pilot_sha256),
                     indent=2, sort_keys=True))
