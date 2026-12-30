"""Layer-major F32 text reference for the official NemoChonk Flash and Nano checkpoints."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import layer_major
import shape_invariant
from families.nemochonk import config, model, ops
from families.nemochonk.sources import CHECKPOINTS, REVISION, identity, root_arithmetic
from fidelity_windows import load_set, validate_text_source, verify_snapshot

EMBED = "tok_embeddings.weight"
HEAD = ("wide_residual_readout.read_logit", "norm.weight", "output.weight")


class Family:
    name = "nemochonk"
    standalone_torch = True
    geometry_comparison = ("NemoChonk reference, untiled versus fixed-M128 linears and head, "
                           "same GDP chunk 64 and sparse MQA geometry")
    compare_official_head = True

    def __init__(self, snapshot, revision=REVISION):
        self.revision = revision
        self.summary = model.verify_checkpoint_headers(snapshot)
        self.checkpoint = model.Checkpoint(snapshot)
        self.checkpoint.index = json.loads((snapshot / "consolidated.safetensors.index.json").read_bytes())["weight_map"]
        self.checkpoint.read_bytes = self.checkpoint.read_seconds = 0
        c = self.checkpoint.config
        # Nano also stores scales for an optional MXFP8 core. The BF16 core never applies them.
        if (c.core_numerics != "bf16" or not c.packed_mxfp4_routed_experts
                or any(b.is_dsa and not b.has_indexer for b in c.blocks)):
            raise ValueError("expected BF16 core, MXFP4 experts and independent DSA indexers")
        # No dynamic activation, indexer or KV rounding in the F32 reference.
        self.config = replace(c, dsa=replace(c.dsa, fp8_indexer=False, fp8_kv_cache=False))
        self.layers = c.num_blocks
        self.metadata = self.checkpoint.header_metadata()
        self.names = []
        for spec in c.blocks:
            prefixes = tuple(f"layers.{i}." for i in (spec.mixer_sublayer_idx, spec.ffn_sublayer_idx) if i is not None)
            self.names.append([k for k in self.metadata if k.startswith(prefixes)])
        self.outer = {}

    def configure(self):
        if ops._linear is not shape_invariant.linear or model._linear is not shape_invariant.linear:
            raise ValueError("NemoChonk requires the fixed-row reference linears")
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        return {"dtype": "float32", "matmul_precision": torch.get_float32_matmul_precision(),
                "torch_matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32": torch.backends.cudnn.allow_tf32}

    def provenance(self):
        return {"checkpoint": CHECKPOINTS[self.revision][0], "revision": self.revision,
                **{Path(p).stem + "_sha256": layer_major.digest(p) for p in
                   (__file__, model.__file__, ops.__file__, config.__file__, layer_major.__file__, shape_invariant.__file__)}}

    def tensors(self, index):
        return self.names[index]

    def block(self, index, device):
        # Reuse the full checkpoint binding code with only this block materialized.
        single = replace(self.config, blocks=(self.config.blocks[index],))
        with torch.device("meta"):
            shell = model.NemoChonkForConditionalGeneration(single, include_mtp=False, include_vision=False)
        layer = shell.language_model.model.layers[0]
        if device != "meta":
            layer.to_empty(device=device)
        bindings = {k: v for k, v in shell.checkpoint_tensor_bindings().items() if k.startswith("layers.")}
        if bindings.keys() != set(self.tensors(index)):
            raise ValueError(f"block {index} binding differs from checkpoint")
        return layer, bindings

    def check_layer(self, index):
        _, bindings = self.block(index, "meta")
        for key, tensor in bindings.items():
            dtype, shape = self.metadata[key]
            if tensor.dtype != model._SAFETENSORS_DTYPES[dtype] or tuple(tensor.shape) != shape:
                raise ValueError(f"checkpoint tensor mismatch: {key}")

    def layer_bytes(self, index):
        import math
        return sum(math.prod(self.metadata[k][1]) * (1 if self.metadata[k][0] == "U8" else 4)
                   for k in self.tensors(index))

    def state_bytes(self, tokens):
        return tokens * self.config.dim * self.config.wide_residual.num_residuals * 4

    def work_bytes(self, tokens):
        # DSA score/relu buffers, sparse K/V gathers, wide streams and projection intermediates.
        c = self.config
        return (4 * tokens * tokens * (2 * c.dsa.n_heads + 3)
                + 4 * 256 * c.dsa.topk * (2 * c.head_dim + 6 * c.n_heads)
                + 12 * self.state_bytes(tokens) + 4 * tokens * c.hidden_dim * 3)

    def outer_tensors(self, stage):
        return [EMBED] if stage == "embed" else HEAD

    def read(self, key):
        return self.checkpoint.read_tensor(key, device=layer_major.DEVICE).float()

    def embed(self, tokens):
        if EMBED not in self.outer:
            self.outer[EMBED] = self.read(EMBED)
        ids = torch.tensor(tokens, device=layer_major.DEVICE, dtype=torch.long)
        return F.embedding(ids, self.outer[EMBED]).repeat(1, self.config.wide_residual.num_residuals)[None]

    def release_outer(self):
        self.outer.clear()

    def load_layer(self, index):
        layer, bindings = self.block(index, layer_major.DEVICE)
        start = time.monotonic()
        self.checkpoint.load_into_bindings(bindings)
        self.checkpoint.read_seconds += time.monotonic() - start
        self.checkpoint.read_bytes += sum(t.numel() * t.element_size() for t in bindings.values())
        return layer.float().eval()

    def release_layer(self, module):
        pass

    def geometry(self):
        return nullcontext()

    @contextmanager
    def official_geometry(self):
        with patch.object(ops, "_linear", F.linear), patch.object(model, "_linear", F.linear):
            yield

    def observe(self, module, index):
        return nullcontext()

    def forward(self, module, index, hidden, carry):
        streams, _ = module(hidden[0], gdp_mode="chunked", routed_act_quant="bf16")
        return streams[None], {}, ()

    def load_final(self):
        self.outer = {k: self.read(k) for k in HEAD}

    def norm(self, hidden):
        return ops.wide_residual_read_normed(hidden, self.outer[HEAD[0]], self.outer[HEAD[1]],
                                             self.config.norm_eps, self.config.wide_residual.num_residuals)

    def final(self, hidden):
        return shape_invariant.linear(self.norm(hidden), self.outer[HEAD[2]])

    def official_final(self, hidden):
        return F.linear(self.norm(hidden), self.outer[HEAD[2]])

    def release_final(self):
        self.outer.clear()

    def golden_meta(self):
        return {"reference": "CuteAFD NemoChonk PyTorch reference, fixed-M128 linears, GDP chunk 64",
                "root_arithmetic": root_arithmetic(self.revision)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--prefix-only", action="store_true")
    a = parser.parse_args()
    pin = identity(a.snapshot)
    checkpoint, _, blocks = CHECKPOINTS[pin["snapshot_revision"]]
    family = Family(a.snapshot, pin["snapshot_revision"])
    if family.layers != blocks:
        parser.error(f"expected all {blocks} blocks of {checkpoint}")
    if a.windows:
        panel = load_set(a.windows, family.name)
        validate_text_source(panel)
        if panel["checkpoint"] != checkpoint or panel["model"] != checkpoint:
            raise ValueError(f"requires the own-text panel of {checkpoint}")
        if (verify_snapshot(panel, a.snapshot) != pin or panel.get("tokenizer_sha256") != pin["tokenizer_sha256"]
                or any(panel.get("reference_snapshot", panel["generation_arm"]).get(k) != v for k, v in pin.items())):
            raise ValueError("panel must bind the exact tokenizer, revision and params")
    if a.check_only:
        family.configure()
        for i in range(family.layers):
            family.check_layer(i)
        print(json.dumps({**family.summary, "largest_layer_bytes": max(map(family.layer_bytes, range(family.layers))),
                          "work_bytes_16k": family.work_bytes(16384), **family.provenance()}))
        return
    if not a.windows or not a.out:
        parser.error("capture requires --windows and --out")
    layer_major.run(a, family)


if __name__ == "__main__":
    main()
