#!/usr/bin/env python3
"""Generate Ling-3.3-flash layer-major golden logits from the upstream FP8 snapshot."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
for path in (ROOT / "python/reference", ROOT / "third_party/sparkinfer"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import layer_major
from families.ling3 import golden as base, sources, vision
from families.ling33 import model

ROOT_ARITHMETIC = {
    "source": "Independent PyTorch port of inclusionAI/Ling-3.3-flash dc830a57",
    "arithmetic": "FP8 weights with 128x128 block scales expanded in FP32, 63 KDA and 9 CSA "
                  "layers with BF16 M-RoPE phases and FP32 pooled-key scoring. "
                  "SwiGLU post-activation clamp 10 in layers 64 through 71.",
}
REVISION = "dc830a57e4d00d675978946b7a48f33115a6af6c"
PINS = {
    "config.json": "07e5ab0eed549ee4bb9187ab0abb7e16e205b9ceb536d321abd2f97995095d11",
    "model.safetensors.index.json": "5b10da79a7bea529433bccc164672f62c4e92c66900ded3cbcba74ceb140a7ca",
    "modeling_bailing_moe_v3_3.py": "48b95205f01ce0e95516b6abfc31b387f2d5b99b2d506c8fc0a3f1a4fa10ffa2",
}
NUMERICS = sources.Numerics(kda_conv_round="f32", kda_qk_round="f32", mla_gate_round="f32",
                            rope_phase_round="bf16")


def expected_source_identity(runtime=None):
    files = {**base.arithmetic_files(), "ling33_model_sha256": model.__file__,
             "ling33_golden_sha256": __file__}
    return {
        "checkpoint": "inclusionAI/Ling-3.3-flash",
        "revision": REVISION,
        "upstream": PINS,
        base.NUMERICS_PIN: base.numerics_digest(NUMERICS),
        **{key: layer_major.digest(path) for key, path in files.items()},
    }


class Family(base.Family):
    name = "ling33"

    def __init__(self, snapshot, device):
        snapshot = Path(snapshot)
        if snapshot.name != REVISION or any(layer_major.digest(snapshot / path) != pin
                                            for path, pin in PINS.items()):
            raise ValueError("Expected pinned official Ling-3.3-flash FP8 snapshot")
        self.config = model.Config.parse(json.loads((snapshot / "config.json").read_text()))
        self.layers = self.config.num_hidden_layers
        self.checkpoint = model.Checkpoint(snapshot, device)
        self.device = self.checkpoint.device
        self.numerics = NUMERICS
        self.outer = None

    def provenance(self):
        return expected_source_identity()

    def tensors(self, index):
        return model.contract(self.config, index)

    def check_all(self):
        contract = self.tensors(None)
        for index in range(self.layers):
            contract.update(self.tensors(index))
        contract.update(vision.contract(self.config.vision, self.config.hidden_size))
        diff = set(contract) ^ set(self.checkpoint.index)
        if diff:
            raise ValueError(f"unexpected Ling-3.3 tensor inventory: {sorted(diff)[:8]}")
        self.checkpoint.check(contract)
        return len(contract)

    def forward(self, module, index, hidden, carry):
        result = model.layer_forward(hidden[0], module["weights"], self.config, index,
                                     numerics=self.numerics)
        return result.unsqueeze(0), carry, tuple(carry)

    def golden_meta(self):
        definition = base.reference_definition(self.numerics)
        definition["tile_geometry"]["mla_attention"] = "128-row CSA query tiles"
        return {
            "reference": "Ling-3.3-flash layer-major F32 text reference with BF16 M-RoPE phases",
            "source_identity_provider": "families.ling33.golden",
            "root_arithmetic": ROOT_ARITHMETIC,
            "official_geometry": "Full-M projections, router and head, untiled CSA, 64-token KDA",
            "open_decisions": {"numerics": self.numerics.as_dict(),
                               base.NUMERICS_PIN: base.numerics_digest(self.numerics)},
            "reference_definition": definition,
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--wait-shards", type=int, default=0, help="seconds to wait for a layer's shards")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--pilot-layers", type=int, choices=(2,))
    a = parser.parse_args()

    family = Family(a.snapshot, "cpu" if a.check_only else a.device)
    if a.check_only:
        print(f"Native Ling-3.3-flash headers: {family.check_all()} indexed tensors", flush=True)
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
