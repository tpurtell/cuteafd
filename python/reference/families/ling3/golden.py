#!/usr/bin/env python3
"""Layer-major Ling-3.2-flash F32 text golden; --check-only validates all 214,358 tensor headers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
import layer_major
from families import hy4_common
from families.ling3 import model, sources, vision


def expected_source_identity(swiglu_mode=sources.DEFAULT_SWIGLU_LIMIT_MODE):
    return {
        "checkpoint": sources.CHECKPOINT,
        "revision": sources.REVISION,
        "config_sha256": sources.CONFIG_SHA256,
        "index_sha256": sources.INDEX_SHA256,
        "modeling_sha256": sources.MODELING_SHA256,
        "vllm_revision": sources.VLLM_REVISION,
        "vllm_files": sources.VLLM_FILES,
        "sglang_revision": sources.SGLANG_REVISION,
        "sglang_files": sources.SGLANG_FILES,
        "swiglu_limit_mode": swiglu_mode,
        "common_sha256": layer_major.digest(hy4_common.__file__),
        "model_sha256": layer_major.digest(model.__file__),
        "golden_sha256": layer_major.digest(__file__),
        "sources_sha256": layer_major.digest(sources.__file__),
        "layer_major_sha256": layer_major.digest(layer_major.__file__),
    }


def full_contract(config):
    """Every tensor of the release: outer, decoder layers, MTP layer, vision tower and projector."""
    contract = model.tensor_contract(config)
    for index in range(config.mtp_index + 1):
        contract.update(model.tensor_contract(config, index))
    contract.update(vision.contract(config.vision, config.hidden_size))
    return contract


class Family:
    name = "ling3"
    compare_official_head = True

    def __init__(self, snapshot, device, *, swiglu_mode=sources.DEFAULT_SWIGLU_LIMIT_MODE):
        snapshot = Path(snapshot)
        if (snapshot.name != sources.REVISION
                or layer_major.digest(snapshot / "config.json") != sources.CONFIG_SHA256
                or layer_major.digest(snapshot / "model.safetensors.index.json") != sources.INDEX_SHA256):
            raise ValueError("Ling-3.2-flash oracle requires the pinned official FP8 snapshot")
        if swiglu_mode not in sources.SWIGLU_LIMIT_MODES:
            raise ValueError(f"unknown SwiGLU limit mode {swiglu_mode!r}")
        self.config = model.load_config(snapshot)
        self.layers = self.config.num_hidden_layers
        self.checkpoint = model.Checkpoint(snapshot, device)
        self.device = self.checkpoint.device
        self.swiglu_mode = swiglu_mode
        self.outer = None

    configure = staticmethod(model.configure_f32)
    observe = staticmethod(layer_major.no_observation)

    def provenance(self):
        return expected_source_identity(self.swiglu_mode)

    def tensors(self, index):
        return model.tensor_contract(self.config, index)

    def check_layer(self, index):
        self.checkpoint.check(self.tensors(index))

    def check_all(self):
        """Exact inventory and per-tensor shape/dtype/extent from the safetensors headers."""
        contract = full_contract(self.config)
        indexed = set(self.checkpoint.index)
        if set(contract) != indexed:
            raise ValueError(f"unexpected Ling tensor inventory: {sorted(indexed ^ set(contract))[:8]}")
        self.checkpoint.check(contract)
        return len(contract)

    def layer_bytes(self, index):
        """Resident bytes: non-expert weights in F32, routed experts packed FP8 + scales."""
        total = 0
        for name, (shape, dtype) in self.tensors(index).items():
            if ".experts." in name:
                total += math.prod(shape) * (1 if dtype == "F8_E4M3" else 4)
            elif not name.endswith("weight_scale_inv"):
                total += math.prod(shape) * 4
        return total

    def state_bytes(self, tokens):
        return tokens * self.config.hidden_size * 4

    def work_bytes(self, tokens):
        c = self.config
        heads, width = c.num_attention_heads, c.num_attention_heads * c.head_dim
        chunk = model.KDA_CHUNK
        return 4 * (tokens * (8 * width + heads * (2 * c.qk_head_dim + c.v_head_dim) + 4 * c.hidden_size)
                    + heads * model.ROWS * tokens * 2
                    + 4 * heads * chunk * chunk * c.head_dim)

    def outer_tensors(self, stage):
        return model.OUTER_NAMES[:1] if stage == "embed" else model.OUTER_NAMES[1:]

    def embed(self, tokens):
        import torch
        import torch.nn.functional as F
        if self.outer is None:
            self.outer = self.checkpoint.weight(model.OUTER_NAMES[0])
            self.checkpoint.close()
        ids = torch.as_tensor(tokens, dtype=torch.long, device=self.device)
        return F.embedding(ids, self.outer).unsqueeze(0)

    def release_outer(self):
        self.outer = None

    def load_layer(self, index):
        weights = self.checkpoint.layer(self.config, index, experts_on_device=self.device.type == "cuda")
        self.checkpoint.close()
        return {"weights": weights}

    def release_layer(self, module):
        module.clear()
        self.checkpoint.close()

    def geometry(self):
        from contextlib import nullcontext
        return nullcontext()

    def official_geometry(self):
        import torch.nn.functional as F

        @contextmanager
        def untiled():
            previous = model.linear
            model.linear = F.linear
            try:
                yield
            finally:
                model.linear = previous
        return untiled()

    def forward(self, module, index, hidden, carry):
        result = model.layer_forward(hidden[0], module["weights"], self.config, index,
                                     swiglu_mode=self.swiglu_mode).unsqueeze(0)
        return result, carry, tuple(carry)

    def load_final(self):
        self.outer = {name: self.checkpoint.weight(name) for name in self.outer_tensors("final")}
        self.checkpoint.close()

    def release_final(self):
        self.release_outer()

    def final(self, hidden):
        return model.lm_head_logits(model.final_hidden(hidden, self.outer, self.config), self.outer, to_cpu=True)

    def official_final(self, hidden):
        with self.official_geometry():
            return self.final(hidden)

    def golden_meta(self):
        return {
            "reference": "Independent Ling-3.2-flash layer-major IEEE F32 text reference",
            "source_identity_provider": "families.ling3.golden",
            "root_arithmetic": sources.ROOT_ARITHMETIC,
            "open_decisions": {"swiglu_limit_mode": self.swiglu_mode,
                               "frozen_by": "L1b #514 authentic tensor comparison"},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--swiglu-limit", choices=sources.SWIGLU_LIMIT_MODES, default=sources.DEFAULT_SWIGLU_LIMIT_MODE,
                        help="D2 switch: 'vllm' clamps layers 64-71 as vLLM/SGLang do; 'none' as the HF remote code")
    parser.add_argument("--wait-shards", type=int, default=0, help="seconds to wait for a layer's shards")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--pilot-layers", type=int, choices=(2,))
    a = parser.parse_args()

    family = Family(a.snapshot, "cpu" if a.check_only else a.device, swiglu_mode=a.swiglu_limit)
    if a.check_only:
        print(f"Native Ling-3.2-flash headers: {family.check_all()} indexed tensors", flush=True)
        return
    if a.out is None or a.windows is None:
        parser.error("--out and --windows are required")
    a.out.mkdir(parents=True, exist_ok=True)
    family.configure()
    layer_major.DEVICE = a.device
    if a.pilot_layers is not None:
        timing = layer_major.run(a, family)
        layer_major.atomic_json(a.out / "pilot.json", {"layers": timing})
        print(json.dumps(timing), flush=True)
        return
    layer_major.run(a, family)


if __name__ == "__main__":
    main()
