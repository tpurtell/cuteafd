#!/usr/bin/env python3
"""GLM-5.4 BF16-root golden, layer-major, strict F32: 106 logical layers, one physical layer resident.

Layers 26-53 run twice. The first pass persists each layer's latent keys/values and
each indexer's selection beside the residual stream; the second pass reads them.
Every logical layer is a resume point. ``--check-only`` validates pins and every
text tensor header (with --media also the tower's) without reading weights.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
import layer_major
import shape_invariant
from families import hy4_common
from families.glm54 import model
from families.mistral_large4 import model as fixed_geometry


class Family:
    name = "glm54"
    compare_official_head = True

    def __init__(self, snapshot, device):
        self.reference, self.full_config = model.load_official(snapshot)
        self.config = self.full_config.text_config
        self.checkpoint = hy4_common.Checkpoint(snapshot, device)
        self.device = self.checkpoint.device
        self.steps = model.plan(self.config)
        self.layers = len(self.steps)
        self.rotary = self.reference.GlmLoopRotaryEmbedding(self.config).to(self.device).eval()
        self.outer = None

    configure = staticmethod(hy4_common.configure_f32)
    observe = staticmethod(layer_major.no_observation)

    def provenance(self):
        return {"checkpoint": model.CHECKPOINT, "revision": model.REVISION, **model.source_identity(),
                "index_sha256": model.sha256(self.checkpoint.snapshot / "model.safetensors.index.json"),
                "golden_sha256": model.sha256(__file__), "layer_major_sha256": model.sha256(layer_major.__file__),
                "shape_invariant_sha256": model.sha256(shape_invariant.__file__),
                "checkpoint_reader_sha256": model.sha256(hy4_common.__file__),
                "fixed_geometry_sha256": model.sha256(fixed_geometry.__file__)}

    def contract(self, index):
        return model.layer_contract(self.reference, self.config, self.steps[index])

    def tensors(self, index):
        return list(self.contract(index))

    def check_layer(self, index):
        self.checkpoint.check(self.contract(index))

    def layer_bytes(self, index):
        return 4 * sum(math.prod(shape) for shape, _ in self.contract(index).values())

    def state_bytes(self, tokens):
        """The most one logical layer writes for a window: stream, anchor, keys/values, selection."""
        c = self.config
        return 4 * tokens * (2 * c.hidden_size + c.kv_lora_rank + c.qk_rope_head_dim + min(tokens, c.index_topk))

    def work_bytes(self, tokens):
        """Live bytes beside the weights in a second-pass layer, the largest case."""
        c = self.config
        heads, width = c.num_attention_heads, c.qk_head_dim + c.v_head_dim
        masks = 22 * tokens * tokens  # causal, window, selection and two-bank masks in F32, plus booleans
        # Both expanded banks, their concatenation, and the tiles' cut of it.
        banks = 4 * heads * (tokens * (2 * (c.qk_nope_head_dim + c.v_head_dim + c.qk_head_dim) + 4 * width)
                             + 2 * model.SPAN * width)
        queries = 4 * tokens * heads * (3 * c.qk_head_dim + 2 * c.v_head_dim)
        tile = 4 * model.ROWS * (tokens + model.SPAN) * (3 * 2 * heads + 3 * c.index_n_heads + 5)
        routed = tokens * (12 * 4 * c.hidden_size + 16 * c.num_experts_per_tok * (c.n_routed_experts + 1))
        return masks + banks + queries + tile + routed

    @staticmethod
    def outer_tensors(stage):
        return [model.EMBED] if stage == "embed" else [model.NORM, model.HEAD]

    def load_outer(self, stage):
        names = self.outer_tensors(stage)
        self.checkpoint.check({name: model.outer_contract(self.config)[name] for name in names})
        self.outer = {name: self.checkpoint.load(name) for name in names}
        self.checkpoint.close()

    def embed(self, tokens):
        import torch
        if self.outer is None:
            self.load_outer("embed")
        ids = torch.tensor([tokens], device=self.device, dtype=torch.long)
        return torch.nn.functional.embedding(ids, self.outer[model.EMBED])

    def release_outer(self):
        self.outer = None

    def initial_carry(self, window):
        """Text needs no positions; a window with images carries its T, H, W table through all layers."""
        return ({"positions": model.rope_index(self.reference, self.full_config, window)}
                if window.get("media") else {})

    def load_layer(self, index):
        return model.load_layer(self.checkpoint, self.reference, self.config, self.steps[index])

    def release_layer(self, module):
        self.checkpoint.close()

    def geometry(self):
        return model.geometry(self.reference)

    def official_geometry(self):
        return model.official_geometry(self.reference)

    def carry_reads(self, index):
        return ("positions", *self.steps[index].reads())

    def forward(self, module, index, hidden, carry):
        hidden, written = model.step_forward(self.reference, self.config, self.steps[index], module, self.rotary,
                                             hidden, carry)
        names = model.live_after(self.steps, index) + (["positions"] if "positions" in carry else [])
        return hidden, {name: written.get(name) for name in names}, tuple(n for n in names if n not in written)

    def load_final(self):
        import torch
        self.load_outer("final")
        with torch.device("meta"):
            norm = self.reference.GlmLoopRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)
        model.set_tensor(norm, "weight", self.outer.pop(model.NORM))
        self.outer["norm"] = norm.eval()

    def official_final(self, hidden):
        import torch.nn.functional as F
        return F.linear(self.outer["norm"](hidden), self.outer[model.HEAD])

    def final(self, hidden):
        with self.geometry():
            return self.official_final(hidden)

    def release_final(self):
        self.outer = None

    def golden_meta(self):
        return {
            "reference": "official transformers#52355 GlmLoopDecoderLayer, 106 logical layers, strict F32; "
                         "fixed-M128 linears and norms, 128-row causal attention and indexer query tiles",
            "index_topk_ties": "exact ties go to the lower position (official topk leaves their order open)",
            "root_arithmetic": {
                "source": f"huggingface/transformers {model.TRANSFORMERS_REVISION} glm_loop (pinned SHA256), "
                          "native BF16 checkpoint tensors",
                "arithmetic": "Reference computed in IEEE F32 from the BF16 checkpoint: every BF16 tensor upcast "
                              "exactly; F32 residual stream, latent keys/values, rotary tables, attention, indexer, "
                              "router, experts, damp gates (rms_norm with the FP32 epsilon) and head, where the "
                              "official BF16 model rounds activations to BF16; one softmax over both key/value banks "
                              "in the second pass; TF32 disabled; MTP layer and cache off.",
                "checkpoint_dtype": "bfloat16", "compute_dtype": "float32",
                "cast_ledger": "python/reference/families/glm54/f32-cast-ledger.json"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--gpu-memory-gib", type=float, default=84,
                        help="torch allocation limit; container limits do not count CUDA memory on a Spark")
    parser.add_argument("--geometry", choices=("tiled", "official-full"), default="tiled")
    parser.add_argument("--wait-shards", type=float, default=0, help="seconds to wait for a layer's shards")
    parser.add_argument("--exits", type=int, nargs="*", default=(),
                        help="logical layers whose BF16 residual exits are kept (53 and 81: after the damp blend)")
    parser.add_argument("--media", action="store_true", help="inject the official bundled tower's features")
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--media-features-out", type=Path)
    parser.add_argument("--tower-dtype", choices=("bf16", "fp32"), default="bf16")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="pins and all text headers, with --media the tower's too; no weights")
    mode.add_argument("--prefix-only", action="store_true", help="qualify the prefix and official arm, then stop")
    mode.add_argument("--pilot-layers", type=int, help="time the first N logical layers (pilot.json), then stop; a full run with the same "
                           "--out, code and image continues after them")
    args = parser.parse_args()
    model.verify_snapshot_pins(args.snapshot)
    family = Family(args.snapshot, "cpu" if args.check_only else args.device)
    if args.check_only:
        print(f"GLM-5.4 headers: {model.check_all(family.checkpoint, family.reference, family.config)} "
              f"text tensors, {family.layers} logical layers", flush=True)
        if args.media:
            import glm54_media
            print(f"GLM-5.4 headers: {glm54_media.check_headers(family.checkpoint)} tower tensors", flush=True)
        return
    if args.windows is None or args.out is None:
        parser.error("--windows and --out are required")
    layer_major.DEVICE = args.device
    model.check_gate_epsilon(args.device)
    if args.device == "cuda":
        import torch
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gib * 2 ** 30 / total))
    media = None
    if args.media:
        import glm54_media as media
    result = layer_major.run(args, family, media_adapter=media)
    if args.pilot_layers is not None:
        layer_major.atomic_json(args.out / "pilot.json", {"layers": result})


if __name__ == "__main__":
    main()
