"""Score the frozen Hy4-flash QMLA transforms on the MC K8 core and shared K4 experts.

Run after BF16 calibration with --checkpoint MC_SNAPSHOT --corpus-dir PREPARED
--output CALIBRATION_OUTPUT. Only the recorded test sequences run through the model.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

import torch

from inkling2 import numerical
from qmla.transfer import VIEW, run_view_transfer, summarize_transfer, transfer_records

from . import forward, recipe
from .engram import mc_manifest
from .qmla_capture import Hy4FlashCaptureAdapter
from .qmla_run import load_pinned_qmla_corpus, run_hy4_flash_long_eval

class K8Reader(forward.reference.Checkpoint):
    """Read every executed operand from the verified compact variant index."""

    def __init__(self, checkpoint, device):
        super().__init__(checkpoint, device=device)
        mc = json.loads((self.snapshot / "cuteafd-mc.json").read_bytes())
        mc_manifest.validate(mc, self.snapshot, view=VIEW)
        self.variant = next(view for view in mc["variants"] if view["name"] == VIEW)
        document = json.loads((self.snapshot / self.variant["config"]).read_bytes())
        storage = document.pop("quantization_config")
        if (storage["checkpoint_format"], storage["core_bits"], storage["bits"], storage["codebook"]) != (
            "exl3", 8, 4, "mul1"
        ) or storage["safetensors_index"] != self.variant["index"]:
            raise ValueError("compact config does not specify K8 core and K4 MUL1 experts")
        # The native reference checks the architecture after the MC storage contract is consumed.
        self.config = forward.reference.Config.parse(document)
        self.index = json.loads((self.snapshot / self.variant["index"]).read_bytes())["weight_map"]
        self.core = frozenset(self.variant["core_tensors"])
        self.source = mc["source"]
        if mc["exl3_codebook"] != {"name": "mul1", "multiplier": recipe.MUL1_MULTIPLIER}:
            raise ValueError("K8 replay requires the Hy4 MUL1 codebook")

    def reconstruct(self, module, shape, bits):
        packed = {suffix: self.raw(f"{module}.{suffix}") for suffix in recipe.SUFFIXES}
        if packed["trellis"].shape[-1] != bits * 16:
            raise ValueError(f"wrong bit width for {module}: expected K{bits}")
        return numerical.reconstruct_projection(
            packed, shape, device=str(self.device), dtype=torch.bfloat16, codebook="mul1"
        ).float()

    def load_layer(self, index):
        prefix = f"model.layers.{index}."
        weights = {}
        for name, (shape, _dtype) in forward.reference.tensor_contract(self.config, index).items():
            leaf = name.removeprefix(prefix)
            if leaf in forward.reference.EXPERTS:
                continue  # The MC stores separate, per-expert K4 modules.
            module = name.removesuffix(".weight")
            if name.endswith(".weight") and module + ".trellis" in self.core:
                weights[leaf] = self.reconstruct(module, shape, 8)
            elif leaf == forward.reference.TABLE:
                weights[leaf] = self.raw(name)  # Map large native Engram tables and gather only used rows.
            else:
                weights[leaf] = self.load(name, native=leaf == "engram_layer.lookup_table")
        return forward.Layer(index, prefix, weights)


class K8Model(forward.Model):
    def routed_expert_weights(self, index, latent, layer):
        prefix = layer.prefix + f"mlp.experts.{index}."
        width = latent.shape[-1]
        inner = self.config.moe_intermediate_size
        return (
            self.reader.reconstruct(prefix + "gate_proj", (inner, width), 4),
            self.reader.reconstruct(prefix + "up_proj", (inner, width), 4),
            self.reader.reconstruct(prefix + "down_proj", (width, inner), 4),
        )


def run(checkpoint, corpus_dir, output, device):
    reader = K8Reader(checkpoint, device)
    adapter = Hy4FlashCaptureAdapter(K8Model(reader))
    return run_view_transfer(
        checkpoint, corpus_dir, output, device, repo=recipe.TARGET_REPO, reader=reader,
        load_corpus=load_pinned_qmla_corpus, evaluate=partial(run_hy4_flash_long_eval, adapter),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--corpus-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = run(args.checkpoint.resolve(), args.corpus_dir, args.output, args.device)
    print(json.dumps({"phase": "k8_transfer", "status": "passed", "modes": result["modes"],
                      "transform_fingerprint": result["transform_fingerprint"]}), flush=True)


if __name__ == "__main__":
    main()
