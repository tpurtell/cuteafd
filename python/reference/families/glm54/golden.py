#!/usr/bin/env python3
"""GLM-5.4 BF16-root golden, layer-major, strict F32: 106 logical layers, one physical layer resident.

Layers 26-53 run twice. The first pass persists each layer's latent keys/values and
each indexer's selection beside the residual stream; the second pass reads them.
Every logical layer is a resume point. ``--check-only`` validates pins and every
text tensor header (with --media also the tower's) without reading weights.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
import layer_major
import shape_invariant
from fidelity_windows import load_set, write_tokens_file
from families import hy4_common
from families.glm54 import model
from families.mistral_large4 import model as fixed_geometry

DRAFTER_TAPS = (82, 88, 94, 100, 106)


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
        self.taps = []  # ids of the windows whose F32 values are kept after every logical layer
        self.produced = {}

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
        if self.taps:
            self.produced = {k: v for k, v in written.items() if k == "unblended" or k.startswith("topk")}
        names = model.live_after(self.steps, index) + (["positions"] if "positions" in carry else [])
        return hidden, {name: written.get(name) for name in names}, tuple(n for n in names if n not in written)

    def tap_names(self, index):
        step = self.steps[index]
        return ["hidden", *(["unblended"] if step.last else []), *(["selection"] if step.selects else [])]

    def tap(self, root, window, index, hidden):
        """Written before the layer is committed, so every completed layer has its files."""
        import torch
        produced, self.produced = self.produced, {}
        if window["id"] not in self.taps:
            return
        folder = root / window["id"]
        folder.mkdir(parents=True, exist_ok=True)
        values = {"hidden": hidden, "unblended": produced.get("unblended"),
                  "selection": produced.get(f"topk{self.steps[index].selector}")}
        for name in self.tap_names(index):
            path = folder / f"layer{index:03d}.{name}.bin"
            value = values[name][0]
            if value.dtype != (torch.int32 if name == "selection" else torch.float32):
                raise ValueError(f"tap {path.name} has dtype {value.dtype}")
            with path.with_suffix(".pending").open("wb") as stream:
                value.cpu().contiguous().numpy().tofile(stream)
                stream.flush()
                os.fsync(stream.fileno())
            path.with_suffix(".pending").replace(path)

    def finish_taps(self, root, manifest):
        """Index of a complete set; a missing or short file fails here."""
        windows = {w["id"]: w for w in manifest["windows"]}
        files = {}
        for wid in self.taps:
            length = len(windows[wid]["tokens"])
            write_tokens_file(root / wid / "tokens.bin", windows[wid]["tokens"])
            for index in range(self.layers):
                for name in self.tap_names(index):
                    path = root / wid / f"layer{index:03d}.{name}.bin"
                    width = min(length, self.config.index_topk) if name == "selection" else self.config.hidden_size
                    if path.stat().st_size != 4 * length * width:
                        raise ValueError(f"incomplete tap {path}")
                    files[f"{wid}/{path.name}"] = {"shape": [length, width], "sha256": model.sha256(path),
                                                   "dtype": "<i4" if name == "selection" else "<f4"}
        first, second = (i for i, step in enumerate(self.steps) if step.last)
        layer_major.atomic_json(root / "index.json", {
            "schema": "cuteafd.glm54.taps/1", "set_sha256": manifest["set_sha256"], "source_pin": self.provenance(),
            "layers": [{"logical": i, "physical": s.physical, "cycle": s.cycle} for i, s in enumerate(self.steps)],
            "hidden": "F32 residual stream after logical layer NNN (0-based); after the damp blend at "
                      f"{first} and {second}. The last one is the final norm's input.",
            "unblended": "the same layer's output before the damp blend",
            "selection": "token positions chosen by the layer's own indexer, one row per token; a row with fewer "
                         "earlier tokens than columns repeats its own position",
            # The drafter counts completed layers, so its tap N is the stream after logical layer N - 1.
            "drafter_taps": {str(n): f"layer{n - 1:03d}.hidden.bin" for n in DRAFTER_TAPS if n <= self.layers},
            "files": files})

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
    parser.add_argument("--taps", nargs="*", default=(), metavar="WINDOW",
                        help="windows whose F32 stream, damp-gate inputs and selections are kept for every layer; "
                             "bound to the saved state, so a pilot and its full run need the same ones")
    parser.add_argument("--media", action="store_true", help="inject the official bundled tower's features")
    parser.add_argument("--media-root", type=Path)
    parser.add_argument("--media-features-out", type=Path)
    parser.add_argument("--tower-dtype", choices=("bf16", "fp32"), default="bf16")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="pins and all text headers, with --media the tower's too; no weights")
    mode.add_argument("--prefix-only", action="store_true", help="qualify the prefix and official arm, then stop")
    mode.add_argument("--pilot-layers", type=int, help="time the first N logical layers (pilot.json), then stop; a full run with the same "
                           "--out, code and image continues after them")
    mode.add_argument("--loop-probe", action="store_true", help="measure the first looped layer in both passes into "
                      "OUT-loop-probe; with a finished pilot in --out, estimate the full run")
    args = parser.parse_args()
    model.verify_snapshot_pins(args.snapshot)
    measuring = args.loop_probe or args.pilot_layers is not None
    if measuring:
        from families.glm54 import pilot
        if args.windows is None or args.out is None:
            parser.error("--windows and --out are required")
        pilot_out = args.out
        if args.loop_probe:
            if args.taps:
                parser.error("the loop probe keeps no taps")
            args.out = args.out.with_name(args.out.name + "-loop-probe")
        family = pilot.Measured(args.snapshot, args.device, args.out, loop_probe=args.loop_probe)
        if args.loop_probe:
            args.pilot_layers = family.layers
    else:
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
    family.taps = sorted(set(args.taps))
    manifest = load_set(args.windows)
    if unknown := set(family.taps) - {w["id"] for w in manifest["windows"]}:
        parser.error(f"--taps names unknown windows: {sorted(unknown)}")
    model.check_gate_epsilon(args.device)
    if args.device == "cuda":
        import torch
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gib * 2 ** 30 / total))
    media = None
    if args.media:
        import glm54_media as media
    result = layer_major.run(args, family, media_adapter=media)
    if measuring:
        rows = pilot.report(family, result)
        layer_major.atomic_json(args.out / "pilot.json", {"layers": rows})
        if not args.loop_probe or not (pilot_out / "pilot.json").exists():
            pilot.show(rows)
            return
        first = json.loads((pilot_out / "pilot.json").read_bytes())["layers"]
        lengths = [len(w["tokens"]) for w in manifest["windows"]]
        layer_major.atomic_json(args.out / "estimate.json", pilot.summarize(
            first, rows, Family(args.snapshot, "cpu"), lengths))
    elif family.taps and not args.prefix_only:
        family.finish_taps(args.out / "taps", manifest)


if __name__ == "__main__":
    main()
