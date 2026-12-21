#!/usr/bin/env python3
"""Muse-Glimmer-1.5-30B BF16 text/vision golden, layer-major, strict F32 (layers 0-51).

The official pinned Transformers decoder layer (families/muse_glimmer/model.py)
runs every window per layer visit; every BF16 checkpoint tensor is upcast
losslessly to IEEE F32. Prefix qualification and an untiled official-geometry
arm precede the full panel. ``--check-only`` performs offline CPU lock, header,
cast-ledger, and tokenizer verification without loading tensor payloads.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
import layer_major
from families.muse_glimmer import model


@contextmanager
def activation_trace(module, index, hidden):
    """Retain one position only when explicitly requested; observe, never replace outputs."""
    position = os.environ.get("CUTEAFD_ACTIVATION_TRACE_POSITION")
    if position is None:
        yield
        return
    position = int(position)
    layer = os.environ.get("CUTEAFD_TRACE_LAYER")
    if position < 0:
        raise ValueError("activation trace position must be nonnegative")
    if position >= hidden.shape[-2] or (layer is not None and index != int(layer)):
        yield
        return
    directory = Path(os.environ["CUTEAFD_ACTIVATION_TRACE_DIR"]) / f"position{position}-prefill"
    directory.mkdir(parents=True, exist_ok=True)
    handles = []

    def save(name, tensor):
        import torch

        row = tensor.detach().reshape(-1, tensor.shape[-1])[position].cpu().contiguous()
        path = directory / f"layer{index}-{name}.bin"
        data = row.to(torch.bfloat16).view(torch.int16).numpy().astype("<i2").tobytes()
        with path.with_suffix(".f32.bin").open("xb") as stream:
            stream.write(row.float().numpy().astype("<f4").tobytes())
        with path.open("xb") as stream:
            stream.write(data)

    try:
        for target, name in (
            (module.post_attention_layernorm, "attn_post_norm"),
            (module.mlp, "mlp_out"),
            (module.post_feedforward_layernorm, "ffn_post_norm"),
            (module, "hidden"),
        ):
            handles.append(target.register_forward_hook(lambda _m, _a, output, name=name: save(name, output)))
        yield
    finally:
        for handle in handles:
            handle.remove()


class Family:
    name = "muse_glimmer"
    compare_official_head = True

    def __init__(self, snapshot, *, full_weights: bool = False, trace_dtype: str = "f32", trace_common_hidden=()):
        import torch

        if trace_dtype not in ("f32", "bf16"):
            raise ValueError("trace dtype must be f32 or bf16")
        if (trace_dtype != "f32" or trace_common_hidden) and os.environ.get("CUTEAFD_ACTIVATION_TRACE_POSITION") is None:
            raise ValueError("trace arithmetic and common-head inputs require activation trace mode")
        self.trace_common_hidden = tuple(trace_common_hidden)
        self.reference, self.config = model.load_official(snapshot, verify_lock=True, full_weights=full_weights)
        self.checkpoint = model.Checkpoint(snapshot)
        self.layers = self.config.num_hidden_layers
        # None preserves native BF16 parameters for activation-trace diagnostics only.
        self.dtype = torch.float32 if trace_dtype == "f32" else None
        self.outer = None
        with torch.device(layer_major.DEVICE):
            self.rotary = self.reference.MuseGlimmerTextRotaryEmbedding(self.config)

    def configure(self):
        return model.configure_f32()

    def provenance(self):
        return {
            "checkpoint": model.CHECKPOINT,
            "revision": model.REVISION,
            "headers_sha256": model.HEADERS_SHA256,
            "config_sha256": model.SNAPSHOT_FILES["config.json"],
            **model.source_identity(),
            "layer_major_sha256": layer_major.digest(layer_major.__file__),
            "shape_invariant_sha256": layer_major.digest(Path(layer_major.__file__).with_name("shape_invariant.py")),
            "golden_sha256": layer_major.digest(__file__),
        }

    def check_layer(self, index: int):
        model.check_layer(self.checkpoint, self.config, index)

    def check_all(self) -> int:
        return model.check_all(self.checkpoint, self.config)

    def tensors(self, index: int) -> list[str]:
        return model.layer_tensor_names(self.checkpoint, index)

    # Alias matching layer_major.py's documented Family protocol name.
    layer_tensors = tensors

    def carry_spec(self, index: int) -> tuple[str, ...]:
        return ()

    def missing(self, index: int) -> list[str]:
        return self.checkpoint.missing(self.tensors(index))

    def layer_bytes(self, index: int) -> int:
        total = 0
        for name in self.tensors(index):
            _, descriptor = self.checkpoint.descriptor(name)
            size = descriptor["data_offsets"][1] - descriptor["data_offsets"][0]
            # Every dense layer BF16 tensor is promoted to F32 (2x stored bytes).
            total += size * 2 if descriptor["dtype"] == "BF16" else size
        return total

    def work_bytes(self, tokens: int) -> int:
        h = self.config.hidden_size
        inter = self.config.intermediate_size
        # Residual, q/k/v/gate/o projections, dense MLP gate+up intermediates,
        # one 128-row tile of [heads, tokens] scores, and the additive [T, T] mask.
        return (
            tokens * h * 4 * 12
            + tokens * inter * 4 * 3
            + model.ROWS * self.config.num_attention_heads * tokens * 4 * 3
            + tokens * tokens * 4
        )

    def state_bytes(self, tokens: int) -> int:
        return tokens * self.config.hidden_size * 4

    def outer_tensors(self, stage: str) -> list[str]:
        return model.outer_tensor_names(stage)

    def embed(self, tokens):
        import torch

        if self.outer is None:
            self.outer = model.load_outer(
                self.checkpoint, self.config, device=layer_major.DEVICE, dtype=self.dtype, head=False
            )
        ids = torch.tensor([tokens], device=layer_major.DEVICE, dtype=torch.long)
        return self.outer["embed"](ids)

    def release_outer(self):
        self.outer = None
        self.checkpoint.close()

    def load_layer(self, index: int):
        return model.load_layer(
            self.checkpoint, self.config, index, device=layer_major.DEVICE, dtype=self.dtype
        )

    def release_layer(self, module):
        self.checkpoint.close()

    def geometry(self):
        return model.geometry(self.reference)

    def official_geometry(self):
        return nullcontext()

    @contextmanager
    def observe(self, module, index: int):
        """Assert live submodule outputs remain strict F32 during F32 reference runs."""
        import torch

        if self.dtype != torch.float32:
            yield None
            return

        def check(_module, _args, result):
            def inspect(value):
                if isinstance(value, torch.Tensor) and value.is_floating_point() and value.dtype != torch.float32:
                    raise ValueError(
                        f"non-F32 floating output ({value.dtype}) in layer {index} {_module.__class__.__name__}"
                    )
                if isinstance(value, (tuple, list)):
                    for child in value:
                        inspect(child)

            inspect(result)

        handles = [child.register_forward_hook(check) for child in module.modules()]
        try:
            yield None
        finally:
            for handle in handles:
                handle.remove()

    def forward(self, module, index: int, hidden, carry):
        with activation_trace(module, index, hidden):
            hidden = model.layer_forward(module, self.config, index, hidden, self.rotary)
        return hidden, {}, ()

    def load_final(self):
        self.outer = model.load_outer(
            self.checkpoint, self.config, device=layer_major.DEVICE, dtype=self.dtype, head=True
        )

    def final(self, hidden):
        import shape_invariant

        with self.geometry():
            return model.logits(
                self.outer["norm"](hidden),
                self.outer["head"],
                self.config,
                linear=shape_invariant.linear,
            )

    def official_final(self, hidden):
        return model.logits(self.outer["norm"](hidden), self.outer["head"], self.config)

    def release_final(self):
        self.outer = None
        self.checkpoint.close()

    def finish_trace(self, hidden, position: int, directory: Path):
        import numpy as np
        import torch

        folder = directory / f"position{position}-prefill"
        selected = hidden[:, position:position + 1]
        self.load_final()
        try:
            self.final(selected).float().cpu().numpy().astype("<f4").tofile(folder / "final-logits.f32.bin")
        finally:
            self.release_final()
        original_dtype = self.dtype
        self.dtype = torch.float32
        try:
            self.load_final()
            inputs = [("self", selected.float())]
            for name, path in getattr(self, "trace_common_hidden", ()):
                if not name or name == "self" or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_-" for c in name):
                    raise ValueError("invalid common-head trace input name")
                path = Path(path)
                if path.name.endswith(".f32.bin"):
                    values = np.fromfile(path, dtype="<f4")
                else:
                    values = (np.fromfile(path, dtype="<u2").astype(np.uint32) << 16).view(np.float32)
                if values.shape != (self.config.hidden_size,) or not np.isfinite(values).all():
                    raise ValueError("common-head trace input must be one finite hidden row")
                inputs.append((name, torch.from_numpy(values.copy()).to(layer_major.DEVICE).reshape(1, 1, -1)))
            for name, value in inputs:
                self.final(value).float().cpu().numpy().astype("<f4").tofile(folder / f"common-head-{name}-logits.f32.bin")
        finally:
            self.release_final()
            self.dtype = original_dtype

    def golden_meta(self):
        return {
            "reference": (
                f"official pinned transformers {model.TRANSFORMERS_VERSION} MuseGlimmerTextDecoderLayer; "
                "fixed-M128 linears and norms; 128-row causal (sliding 2048 / NoPE full) eager tiles"
            ),
            "root_arithmetic": model.ROOT_ARITHMETIC,
        }


def preflight(snapshot: Path, *, full_weights: bool = False) -> dict:
    """Offline CPU lock, header, cast-ledger, layer-plan, and pilot-tokenizer verification."""
    from checkpoint_tokenizer import load_tokenizer
    from fidelity_generation import ChatRenderer

    snapshot = Path(snapshot)
    source = model.source_identity()
    ckpt_identity = model.verify_checkpoint_lock(snapshot, full_weights=full_weights)
    _, config = model.load_official(snapshot, verify_lock=False)
    checkpoint = model.Checkpoint(snapshot)
    text_tensors = model.check_all(checkpoint, config)
    tokenizer = load_tokenizer(snapshot, chat=True)
    renderer = ChatRenderer(tokenizer, template_date=model.LOCK["pilot_template_date"])
    pilot_ids = renderer.prompt({
        "messages": [{"role": "user", "content": model.LOCK["pilot_prompt"]}],
        "reasoning_effort": model.LOCK["pilot_reasoning_effort"],
    })
    if pilot_ids != model.LOCK["pilot_input_ids"]:
        raise ValueError("Muse-Glimmer pilot prompt tokens differ from reference lock")
    return {
        "mode": "cpu-preflight",
        "family": Family.name,
        "snapshot_identity": ckpt_identity,
        "source_pin": source,
        "text_tensors": text_tensors,
        "pilot_tokens": len(pilot_ids),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true",
                        help="verify reference lock, cast ledger, headers, and pilot tokenization on CPU")
    parser.add_argument("--full-weights", action="store_true",
                        help="verify SHA256 of all 12 safetensors shard payloads before running")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--media", action="store_true", help="inject official bundled vision public features")
    parser.add_argument("--media-root", type=Path, help="fixture root (default --windows parent)")
    parser.add_argument("--media-features-out", type=Path, help="immutable BF16 public feature export")
    parser.add_argument("--tower-dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--geometry", choices=("auto", "tiled", "official-full"), default="auto")
    parser.add_argument("--official-state", type=Path,
                        help="require byte-identical final hidden against saved qualification latest.json")
    parser.add_argument("--prefix-only", action="store_true", help="qualify the prefix and official arm, then stop")
    parser.add_argument("--wait-shards", type=float, default=0,
                        help="seconds to wait for a layer's shards to finish downloading")
    parser.add_argument("--exits", type=int, nargs="*", default=(),
                        help="optional residual exit layer indices to capture")
    parser.add_argument("--layers", type=int, default=None)
    parser.add_argument("--trace-dtype", choices=("f32", "bf16"), default="f32",
                        help="activation trace only: native BF16 or the default F32 reference")
    parser.add_argument("--trace-common-hidden", action="append", nargs=2, default=[], metavar=("NAME", "PATH"),
                        help="activation trace only: saved hidden row evaluated by the official F32 common head")
    args = parser.parse_args()
    if args.layers is not None:
        raise ValueError("partial layers cannot qualify a reference")
    if args.check_only:
        print(json.dumps(preflight(args.snapshot, full_weights=args.full_weights), sort_keys=True), flush=True)
        return
    if not args.windows or not args.out:
        parser.error("--windows and --out are required unless --check-only is set")
    layer_major.DEVICE = args.device
    family = Family(
        args.snapshot,
        full_weights=args.full_weights,
        trace_dtype=args.trace_dtype,
        trace_common_hidden=args.trace_common_hidden,
    )
    import muse_glimmer_media

    layer_major.run(args, family, media_adapter=muse_glimmer_media)


if __name__ == "__main__":
    main()
