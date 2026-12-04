#!/usr/bin/env python3
"""Probe the real TokenSpeed Qwen4 MoE draft using a caller-owned native context.

An instrumented worker may call teacher_forward() only after recording its
actual source-to-loaded-tensor ledger. The CPU command checks config and
source alone. Neither path certifies MTP numerical or cache equivalence.
"""
import argparse
import json
from pathlib import Path

from mtp_oracle import CAPTURE, HERE, LOCK, audit, digest, expanded_layout, inspect_pilot, require

CANDIDATE = json.loads((HERE / "mtp-candidate.json").read_bytes())


def config(snapshot):
    import tokenspeed
    from transformers import AutoConfig
    from tokenspeed.runtime.configs.qwen4_exp_config import Qwen4MoeTextConfig, qwen4_moe_runtime_config
    audit(snapshot)
    root = Path(tokenspeed.__file__).resolve().parent
    for path, expected in CANDIDATE["source_files"].items():
        require(digest(root/path) == expected, f"unrecognized TokenSpeed source: {path}")
    raw = json.loads((snapshot/"config.json").read_bytes())
    model = qwen4_moe_runtime_config(AutoConfig.from_pretrained(snapshot, local_files_only=True), raw)
    require(isinstance(model.text_config, Qwen4MoeTextConfig), "wrong native candidate config")
    fields = ["hidden_size", "hc_count", "hc_lowrank", "vocab_size", "num_experts", "num_experts_per_tok",
              "moe_intermediate_size", "num_attention_heads", "num_key_value_heads", "head_dim",
              "indexer_head_dim", "indexer_n_heads", "indexer_kv_heads", "indexer_budget",
              "indexer_compress_ratio", "mtp"]
    values = {k: getattr(model.text_config,k) for k in fields}
    require(values == {k: raw["text_config"][k] for k in fields}, "candidate geometry differs from source checkpoint")
    return {"candidate_revision": CANDIDATE["revision"], "config": values, "native_weights_verified": False,
            "forward_executed": False, "strict_state_verified": False}


class TeacherProbe:
    """TP1 native worker hook. Never constructs a context, maps slots, or guesses positions."""

    def __init__(self, snapshot, pilot, pilot_sha256, load_receipt, load_sha256, target, draft):
        import torch
        from safetensors.torch import load_file
        config(snapshot)
        self.pilot = inspect_pilot(pilot, pilot_sha256)
        require(digest(load_receipt) == load_sha256, "runtime load receipt differs from independent seal")
        receipt = json.loads(load_receipt.read_bytes())
        require(receipt["checkpoint"] == LOCK["checkpoint"] and receipt["snapshot_revision"] == LOCK["snapshot_revision"]
                and receipt["candidate_revision"] == CANDIDATE["revision"] and receipt["verified_shard_sha256"] == LOCK["shards"],
                "load ledger is not bound to authenticated official weights")
        require((str(torch.__version__), torch.version.cuda) == (LOCK["torch_version"], LOCK["torch_cuda"]),
                "candidate probe requires the pinned vendor Torch/CUDA")
        expected = expanded_layout()
        destinations = dict(draft.named_parameters())
        torch_types = {"BF16":torch.bfloat16, "F32":torch.float32, "F8_E4M3":torch.float8_e4m3fn}
        # Derived from actual loader callbacks. Include shared target embedding/head alias receipts.
        require(set(receipt["loaded_tensors"]) == set(expected), "MTP load ledger has missing or unexpected tensors")
        for key, spec in expected.items():
            loaded = receipt["loaded_tensors"][key]
            require(loaded["source_shape"] == spec["shape"] and loaded["source_dtype"] == spec["dtype"] and
                    loaded["loaded_dtype"] == spec["dtype"] and loaded["destination"], f"wrong load binding: {key}")
            destination = destinations.get(loaded["destination"])
            require(destination is not None and destination.is_cuda and destination.dtype == torch_types[spec["dtype"]],
                    f"unverified actual loaded representation: {key}")
        from tokenspeed.runtime.models.qwen4_exp_nextn import Qwen4ExpForCausalLMNextN
        from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
        require(type(draft) is Qwen4ExpForCausalLMNextN and type(draft.quant_config) is Fp8Config,
                "required original TokenSpeed draft and FP8 configuration")
        require(draft.moe_quantization == "none" and draft.quant_config.is_checkpoint_fp8_serialized
                and draft.quant_config.activation_scheme == "dynamic" and list(draft.quant_config.weight_block_size) == [128,128],
                "draft weights or activation scheme differ from checkpoint")
        require(draft.config.hc_count == 4 and draft.config.num_hidden_layers == 1 and draft.config.layer_types == ["full_attention"]
                and not draft.config.ple_layer_ids, "incorrect MTP geometry")
        embed, head = draft.get_embed_and_head()
        target_embed, target_head = target.get_embed_and_head()
        for weight, shared in [(embed,target_embed),(head,target_head)]:
            require(weight.is_cuda and weight.dtype == torch.bfloat16 and list(weight.shape) == [248320,2048]
                    and weight.data_ptr() == shared.data_ptr(), "target BF16 embedding/head not shared")
        expert = draft.model.layers[0].mlp.experts
        for key, shape, dtype in [
            ("w13_weight",[256,1024,2048],torch.float8_e4m3fn), ("w2_weight",[256,2048,512],torch.float8_e4m3fn),
            ("w13_weight_scale_inv",[256,8,16],torch.float32), ("w2_weight_scale_inv",[256,16,4],torch.float32),
        ]:
            value = getattr(expert,key)
            require(value.is_cuda and value.dtype == dtype and list(value.shape) == shape, f"unverified TP1 native expert layout: {key}")
        self.data = load_file(str(pilot/CAPTURE), device="cpu")
        self.draft, self.next_row, self.load_sha256 = draft, 0, load_sha256
        self.feedback, self.prediction, self.position, self.recursive_depth = None, None, None, 0

    def teacher_forward(self, ctx, input_ids, positions):
        """Consume a cold, contiguous, single-lane teacher-forced stream on the owner's native scheduler."""
        import torch
        require(self.recursive_depth == 0, "an advanced draft branch cannot consume a teacher row")
        n = input_ids.numel()
        lo, hi = self.next_row, self.next_row + n
        require(n == ctx.bs == 1 and input_ids.ndim == positions.ndim == 1 and positions.numel() == 1
                and hi <= self.pilot["rows"], "probe requires one real row per native call from a cold prefix")
        require(torch.equal(positions.cpu(), self.data["target_mrope"][0,lo:hi]),
                "native frontier-1 draft position differs from the captured target position")
        require(torch.equal(input_ids.cpu(), self.data["next_token_ids"][lo:hi]), "wrong scheduled next-token IDs")
        require(not ctx.forward_mode.is_idle(), "idle context cannot produce a draft reference")
        # Record the native scheduler's actual positions separately from source
        # HC positions: a shifted token alone does not establish a draft KV slot.
        hidden = self.data["target_pre_mixer"][lo:hi].to(device=input_ids.device)
        result = self._forward(ctx,input_ids,positions,hidden)
        self.next_row = hi
        return result, self._row_record("official-target", lo)

    def recursive_forward(self, ctx, input_ids, positions):
        """Follow an actual candidate argmax and its pre-final-mixer feedback by one native step."""
        import torch
        require(self.feedback is not None and ctx.bs == 1 and not ctx.forward_mode.is_idle(),
                "a genuine predecessor and a live single-row context are required")
        require(torch.equal(input_ids,self.prediction) and torch.equal(positions,self.position + 1),
                "recursive input must be the previous actual draft decision at its successor position")
        result = self._forward(ctx,input_ids,positions,self.feedback)
        self.recursive_depth += 1
        return result, self._row_record("previous-candidate-step", self.next_row-1)

    def _forward(self, ctx, ids, positions, hidden):
        import torch
        with torch.inference_mode():
            result = self.draft(ctx, ids, positions, captured_hidden_states=hidden)
        logits, feedback = result.next_token_logits, result.hidden_states
        require(tuple(logits.shape) == (1,248320), "wrong draft logits")
        require(tuple(feedback.shape) == (1,8192) and feedback.dtype == torch.bfloat16,
                "wrong pre-mixer recursive draft feedback")
        self.feedback = feedback.detach().clone()
        self.prediction = logits.detach().argmax(dim=-1)
        self.position = positions.detach().clone()
        return result

    def _row_record(self, source, anchor):
        return {"scope":"candidate-diagnostic", "hidden_source":source, "target_anchor_row":anchor,
                "recursive_depth":self.recursive_depth, "native_draft_position":self.position.item(),
                "draft_argmax":self.prediction.item(), "pilot_sha256":self.pilot["pilot_sha256"],
                "load_receipt_sha256":self.load_sha256, "strict_state_verified":False}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check-config", type=Path, required=True)
    print(json.dumps(config(p.parse_args().check_config), sort_keys=True,indent=2))
