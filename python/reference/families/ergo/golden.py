#!/usr/bin/env python3
"""Layer-streamed official Ergo BF16 decoder reference; metadata-only is safe before download."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.ergo import sources


def expected_source_identity(runtime=None):
    if runtime:
        raise ValueError("Ergo source identity uses pinned installed Transformers, not remote code")
    here = Path(__file__).parent
    return {
        "checkpoint": sources.CHECKPOINT,
        "revision": sources.REVISION,
        "snapshot": sources.METADATA,
        "transformers_version": sources.TRANSFORMERS_VERSION,
        "transformers_revision": sources.TRANSFORMERS_REVISION,
        "transformers_files": sources.TRANSFORMERS_FILES,
        "sources_sha256": sources.digest(here / "sources.py"),
        "runner_sha256": sources.digest(__file__),
        "geometry_sha256": sources.digest(here / "geometry.py"),
        "independent_geometry_sha256": sources.digest(here / "window_reference.py"),
        "independent_proof_sha256": sources.digest(here / "window_proof.py"),
        "attention_probe_sha256": sources.digest(here / "qualify_attention.py"),
        "causal_tiles_sha256": sources.digest(here.parent / "muse_spark/model.py"),
        "shape_invariant_sha256": sources.digest(ROOT / "python/reference/shape_invariant.py"),
        "layer_major_sha256": sources.digest(ROOT / "python/reference/layer_major.py"),
        "checkpoint_reader_sha256": sources.digest(ROOT / "python/reference/families/hy4_common.py"),
    }


# These are the exact checkpoint-to-HF names in Transformers' conversion_mapping.py,
# relative to the DecoderLayer. Only the three documented native input-major
# matrices need transposition; the expert projection stacks are already native.
LAYER_KEYS = {
    "attention.wqkv.weight": "self_attn.qkv_proj.weight",
    "attention.wo.weight": "self_attn.o_proj.weight",
    "attention.q_norm.weight": "self_attn.q_norm.weight",
    "attention.k_norm.weight": "self_attn.k_norm.weight",
    "attention_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "pre_feedforward_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "post_ffn_norm.weight": "post_feedforward_layernorm.weight",
    "post_attention_residual.scale": "attention_residual_gate.weight",
    "post_ffn_residual.scale": "feedforward_residual_gate.weight",
    "feed_forward.up.weight": "mlp.up_proj.weight",
    "feed_forward.down.weight": "mlp.down_proj.weight",
    "feed_forward.up_proj": "mlp.experts.up_proj",
    "feed_forward.down_proj": "mlp.experts.down_proj",
    "feed_forward.gate_kernel": "mlp.gate.linear.weight",
    "feed_forward.router_bias": "mlp.gate.e_score_correction_bias",
    "feed_forward.expert_output_norm.scale": "mlp.experts.post_expert_norm.weight",
    "feed_forward.shared_up_proj": "mlp.shared_experts.up_proj.weight",
    "feed_forward.shared_down_proj": "mlp.shared_experts.down_proj.weight",
    "feed_forward.shared_expert_output_norm.scale": "mlp.shared_experts.norm.weight",
}
TRANSPOSE = {"feed_forward.gate_kernel", "feed_forward.shared_up_proj", "feed_forward.shared_down_proj"}



def native_state_entry(name, tensor):
    """Apply the exact published conversion and preserve the mixed dtype contract."""
    if name in TRANSPOSE:
        tensor = tensor.T.contiguous()
        if name == "feed_forward.gate_kernel":
            tensor = tensor.float()
    return LAYER_KEYS[name], tensor


def verified_vendor():
    import transformers

    if transformers.__version__ != sources.TRANSFORMERS_VERSION:
        raise ValueError("use the pinned Transformers v5.25.0 runtime for Ergo")
    root = Path(transformers.__file__).parent
    for name, sha in sources.TRANSFORMERS_FILES.items():
        if sources.digest(root / name) != sha:
            raise ValueError(f"installed Ergo vendor source differs: {name}")
    from transformers.models.ergo import configuration_ergo, modeling_ergo
    return configuration_ergo.ErgoConfig, modeling_ergo


def configured_vendor(raw_config):
    """Load only pinned installed code and validate the metadata config contract."""
    config_class, vendor = verified_vendor()
    config = config_class.from_dict(raw_config)
    config._attn_implementation = "eager"
    config._experts_implementation = "eager"
    expected = ["full_attention" if (i + 1) % 4 == 0 else "sliding_attention"
                for i in range(sources.LAYERS)]
    if (config.layer_types != expected
            or config.mlp_layer_types != ["dense"] + ["sparse"] * (sources.LAYERS - 1)
            or config.sliding_window != sources.WINDOW
            or config.rope_parameters["full_attention"] is not None):
        raise ValueError("vendor Ergo layer/position contract differs")
    return config, vendor


class Family:
    name = "ergo"
    layers = sources.LAYERS
    compare_official_head = True
    official_geometry = staticmethod(nullcontext)

    def __init__(self, snapshot, device):
        import torch
        from families.hy4_common import Checkpoint

        self.snapshot = Path(snapshot)
        self.raw_config = sources.validate_metadata(self.snapshot)
        self.config, self.vendor = configured_vendor(self.raw_config)
        self.checkpoint = Checkpoint(self.snapshot, device)
        self.device = torch.device(device)
        self.rotary = self.vendor.ErgoRotaryEmbedding(self.config, device="cpu").to(self.device).eval()
        self.outer = None

    def geometry(self):
        from families.ergo.geometry import geometry
        return geometry(self.vendor)

    @staticmethod
    def configure():
        import torch
        torch.set_default_dtype(torch.float32)
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        return {"dtype": "native BF16 branch / FP32 residual and logits",
                "matmul_precision": torch.get_float32_matmul_precision(),
                "torch_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction}

    provenance = staticmethod(expected_source_identity)

    @staticmethod
    def observe(_module, _index):
        return nullcontext({})

    @staticmethod
    def tensors(index):
        return sources.tensor_contract(index)

    def check_layer(self, index):
        self.checkpoint.check(self.tensors(index))

    def check_all(self):
        self.checkpoint.check(sources.outer_contract())
        for index in range(self.layers):
            self.check_layer(index)
        return sources.TENSORS

    def layer_bytes(self, index):
        # Native layer resident on device; include the BF16->F32 router copy and
        # one input-major shared matrix transpose during the load.
        return sources.contract_bytes(self.tensors(index)) + (
            4 * sources.HIDDEN * sources.EXPERTS + 2 * sources.HIDDEN * sources.SHARED
            if index else 0)

    def state_bytes(self, tokens):
        return tokens * sources.HIDDEN * 4

    def work_bytes(self, tokens):
        # The official-full diagnostic additionally admits a quadratic multi-head
        # score buffer in the shared harness. Tiled scoring keeps the causal mask,
        # the repeated K/V and at most 128 query rows of eager scores alive.
        # Account here for route expansion, route outputs/norm/sum and MLP
        # intermediates, Q/K/V, residual/gate and output buffers.
        h, k, i = sources.HIDDEN, sources.TOPK, sources.INTERMEDIATE
        attention = tokens * tokens * 4 + tokens * (128 * sources.HEADS * 12 + 4 * h)
        routed = tokens * (k * h * (2 + 2 + 4 + 4) + k * i * 2)
        dense = tokens * (4 * sources.DENSE + 24 * h + 6 * (sources.HEADS + 2 * sources.KV_HEADS) * sources.HEAD_DIM)
        return attention + routed + dense

    @staticmethod
    def outer_tensors(stage):
        return ("tok_embeddings.weight",) if stage == "embed" else ("norm.weight", "output.weight")

    def embed(self, tokens):
        import torch
        import torch.nn.functional as F
        if self.outer is None:
            self.checkpoint.check({"tok_embeddings.weight": sources.outer_contract()["tok_embeddings.weight"]})
            self.outer = self.checkpoint.load("tok_embeddings.weight", native=True)
        return F.embedding(torch.as_tensor(tokens, dtype=torch.long, device=self.device), self.outer).unsqueeze(0)

    def release_outer(self):
        self.outer = None
        self.checkpoint.close()

    def load_layer(self, index):
        import torch
        # Meta construction prevents allocating uninitialized resident experts.
        # assign=True preserves native storage dtypes; the router is F32 in the
        # official module and casts back to the BF16 branch for its FP32 logits.
        with torch.device("meta"):
            layer = self.vendor.ErgoDecoderLayer(self.config, index)
        state = {}
        prefix = f"layers.{index}."
        for key in self.tensors(index):
            name = key.removeprefix(prefix)
            target, tensor = native_state_entry(name, self.checkpoint.load(key, native=True))
            state[target] = tensor
        layer.load_state_dict(state, strict=True, assign=True)
        return layer.eval()

    def release_layer(self, _module):
        self.checkpoint.close()

    def forward(self, module, index, hidden, carry):
        import torch
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
        # This is deliberately the unchanged official decoder layer, with the
        # same causal masks and rotary embeddings as ErgoModel.forward.
        positions = torch.arange(hidden.shape[1], device=self.device).unsqueeze(0)
        kind = self.config.layer_types[index]
        mask_fn = create_causal_mask if kind == "full_attention" else create_sliding_window_causal_mask
        mask = mask_fn(config=self.config, inputs_embeds=hidden, attention_mask=None, cache=None, position_ids=positions)
        rope = self.rotary(hidden, positions, kind) if kind in self.rotary.rope_type else None
        output = module(hidden, attention_mask=mask, position_embeddings=rope, cache=None, position_ids=positions)
        return output, carry, tuple(carry)

    def load_final(self):
        import torch
        self.checkpoint.check({k: sources.outer_contract()[k] for k in self.outer_tensors("final")})
        with torch.device("meta"):
            norm = self.vendor.ErgoRMSNorm(sources.HIDDEN, self.config.rms_norm_eps)
            head = self.vendor.ErgoLinearWithFP32Output(sources.HIDDEN, sources.VOCAB, cast_input_to_weight_dtype=True)
        norm.load_state_dict({"weight": self.checkpoint.load("norm.weight", native=True)}, strict=True, assign=True)
        head.load_state_dict({"weight": self.checkpoint.load("output.weight", native=True)}, strict=True, assign=True)
        self.outer = norm.eval(), head.eval()

    def official_final(self, hidden):
        norm, head = self.outer
        return head(norm(hidden))

    def final(self, hidden):
        with self.geometry():
            return self.official_final(hidden)

    def release_final(self):
        self.release_outer()

    def golden_meta(self):
        return {"reference": "Pinned official Transformers Ergo BF16 mixed-precision decoder, weight streaming",
                "source_identity_provider": "families.ergo.golden",
                "native_fp32_parameters": "Native FP32 embeddings, norms, residual gates and router state, "
                                          "with BF16 branch weights/activations and FP32 logit output",
                "root_arithmetic": sources.ROOT_ARITHMETIC}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--wait-shards", type=int, default=0)
    parser.add_argument("--geometry", choices=("tiled", "official-full", "independent-windows"), default="tiled")
    parser.add_argument("--attention-receipt", type=Path, help="Kakapo raw-bit head-group qualification")
    parser.add_argument("--official-anchor-state", type=Path, help="retained 512-token native final-state manifest")
    parser.add_argument("--prefix-only", action="store_true")
    parser.add_argument("--pilot-layers", type=int, choices=(2,))
    parser.add_argument("--exits", type=lambda v: [int(x) for x in v.split(",")],
                        help="layers whose BF16 residual exits are written to OUT/exits/<window>/layerNN.bin "
                             "(#530 tap check: 0,1,2,15,16,17,30,31,32,45,46,47,60,61,62)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--metadata-only", action="store_true")
    mode.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.geometry == "independent-windows":
        if args.prefix_only or args.attention_receipt is None or args.official_anchor_state is None:
            parser.error("independent windows require attention and native-state evidence")
    elif args.attention_receipt or args.official_anchor_state:
        parser.error("independent-window evidence requires --geometry independent-windows")
    raw = sources.validate_metadata(args.snapshot)
    if args.metadata_only:
        print(json.dumps({"checkpoint": sources.CHECKPOINT, "revision": sources.REVISION,
                          "architecture": raw["architectures"], "tensors": sources.TENSORS,
                          "shards": sources.SHARDS, "bytes": sources.TOTAL_BYTES,
                          "largest_layer_native_bytes": max(sources.contract_bytes(sources.tensor_contract(i))
                                                             for i in range(sources.LAYERS)),
                          "header_validation": "pending", "vendor": sources.TRANSFORMERS_REVISION}))
        return
    if args.check_only:
        print(f"Ergo header contract: {sources.validate_headers(args.snapshot)} tensors validated; no payload read")
        return
    if not args.check_only and (args.windows is None or args.out is None):
        parser.error("--windows and --out required for scoring")
    sources.validate_headers(args.snapshot)
    family = Family(args.snapshot, args.device)
    import layer_major
    layer_major.DEVICE = args.device
    family.check_all()
    layer_major.run(args, family)


if __name__ == "__main__":
    main()
