#!/usr/bin/env python3
"""Layer-major Ling-3.2-flash F32 text golden; --check-only validates all 214,358 tensor headers."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
for path in (ROOT / "python/reference", ROOT / "third_party/sparkinfer"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
import layer_major
import shape_invariant
from b12x.sequence._shared import kda_math
from families import hy4_common
from families.ling3 import model, sources, vision

NUMERICS_PIN = "numerics_source_sha256"
# The official BF16 model's four rounding points (sources.NUMERICS_DOC). The published reference sets
# them to F32 (maintainer decision, ask #193 option B): exact math, independent of tiling.
ROUNDING_POINTS = ("kda_conv_round", "kda_qk_round", "mla_gate_round", "rope_phase_round")
# The golden CLI's starting point; --numerics applies on top.
REFERENCE_NUMERICS = tuple(f"{name}=f32" for name in ROUNDING_POINTS)


def arithmetic_files():
    """Every reference module whose code runs in the forward, keyed as its source pin."""
    return {"common_sha256": hy4_common.__file__, "shape_invariant_sha256": shape_invariant.__file__,
            "kda_math_sha256": kda_math.__file__, "model_sha256": model.__file__, "vision_sha256": vision.__file__,
            "sources_sha256": sources.__file__, "golden_sha256": __file__, "layer_major_sha256": layer_major.__file__}


def numerics_digest(numerics):
    return hashlib.sha256(json.dumps(numerics.as_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def recorded_numerics(meta):
    """The Numerics a sealed golden ran with, validated against its digests (L3 packaging calls this).

    ``open_decisions.numerics`` must parse as a valid ``sources.Numerics`` (every switch present, no
    unknown key) and hash to both ``open_decisions.numerics_source_sha256`` and the source pin."""
    decisions = meta.get("open_decisions") or {}
    values = decisions.get("numerics")
    if not isinstance(values, dict) or set(values) != set(sources.NUMERICS_DOC):
        raise ValueError("Ling golden meta lacks the full selected numerics")
    numerics = sources.Numerics(**values)
    digest = numerics_digest(numerics)
    if digest != decisions.get(NUMERICS_PIN) or digest != (meta.get("source_pin") or {}).get(NUMERICS_PIN):
        raise ValueError("Ling golden numerics differ from their recorded digest")
    return numerics


def expected_source_identity(runtime=None, *, numerics=None):
    """Source pins for this reference. ``runtime`` is the finalizer's recorded ``*_source_sha256`` subset;
    it must carry the numerics digest the golden ran with (never replaced by the defaults)."""
    recorded = (runtime or {}).get(NUMERICS_PIN)
    if numerics is not None:
        recorded_for_run = numerics_digest(numerics)
        if recorded is not None and recorded != recorded_for_run:
            raise ValueError("recorded Ling numerics differ from the run's numerics")
        recorded = recorded_for_run
    if not isinstance(recorded, str) or len(recorded) != 64 or set(recorded) - set("0123456789abcdef"):
        raise ValueError("Ling source identity needs the run's numerics digest")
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
        NUMERICS_PIN: recorded,
        **{key: layer_major.digest(path) for key, path in arithmetic_files().items()},
    }


def full_contract(config):
    """Every tensor of the release: outer, decoder layers, MTP layer, vision tower and projector."""
    contract = model.tensor_contract(config)
    for index in range(config.mtp_index + 1):
        contract.update(model.tensor_contract(config, index))
    contract.update(vision.contract(config.vision, config.hidden_size))
    return contract


def reference_definition(numerics):
    """Tile geometry and rounding-point arithmetic that define the reference logits."""
    rounding = {name: getattr(numerics, name) for name in ROUNDING_POINTS}
    bf16 = [name for name in ROUNDING_POINTS if rounding[name] == "bf16"]
    if not bf16:
        statement = (
            "Deliberately F32 at the four rounding points where the official BF16 runtime rounds to BF16 "
            "(maintainer decision, ask #193 option B): quantizations are scored against exact F32 math, not "
            "the official runtime's rounding. Without rounding points the logits do not depend on the tiling: "
            "the untiled official geometry agrees with the fixed-M128 tiles to F32 noise.")
    elif len(bf16) == len(ROUNDING_POINTS):
        statement = ("All four official BF16 rounding points kept: F32 tiling noise crosses BF16 rounding "
                     "boundaries, so these logits are defined by the fixed-M128 tile geometry.")
    else:
        statement = (f"Mixed rounding points: {', '.join(bf16)} round to BF16 as in the official runtime, the "
                     "others stay F32; F32 tiling noise crosses those BF16 rounding boundaries, so these "
                     "logits are defined by the fixed-M128 tile geometry.")
    return {
        "tile_geometry": {
            "linear_rows": model.ROWS,
            "linears": "every projection, the routers and the vocabulary head in fixed 128-row M tiles",
            "mla_attention": "128-row causal query tiles",
            "kda": f"{model.KDA_CHUNK}-token chunked WY form",
        },
        "rounding_points": rounding,
        "bf16_rounding_points": bf16,
        "statement": statement,
        "harness_commit": os.environ.get("CUTEAFD_REFERENCE_HARNESS_COMMIT", ""),
        "image": os.environ.get("CUTEAFD_REFERENCE_IMAGE", ""),
        "image_sha256": os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256", ""),
    }


class Family:
    name = "ling3"
    compare_official_head = True

    def __init__(self, snapshot, device, *, numerics=sources.Numerics()):
        snapshot = Path(snapshot)
        if (snapshot.name != sources.REVISION
                or layer_major.digest(snapshot / "config.json") != sources.CONFIG_SHA256
                or layer_major.digest(snapshot / "model.safetensors.index.json") != sources.INDEX_SHA256):
            raise ValueError("Ling-3.2-flash oracle requires the pinned official FP8 snapshot")
        self.config = model.load_config(snapshot)
        self.layers = self.config.num_hidden_layers
        self.checkpoint = model.Checkpoint(snapshot, device)
        self.device = self.checkpoint.device
        self.numerics = numerics
        self.outer = None

    configure = staticmethod(model.configure_f32)
    observe = staticmethod(layer_major.no_observation)

    def provenance(self):
        return expected_source_identity(numerics=self.numerics)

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
            # Full-M projections, router and head and an untiled causal softmax; KDA keeps its
            # 64-token chunk form (the algorithm itself), qualified against the token recurrence.
            previous = model.linear, model.ATTENTION_TILED
            model.linear, model.ATTENTION_TILED = F.linear, False
            try:
                yield
            finally:
                model.linear, model.ATTENTION_TILED = previous
        return untiled()

    def forward(self, module, index, hidden, carry):
        result = model.layer_forward(hidden[0], module["weights"], self.config, index,
                                     numerics=self.numerics).unsqueeze(0)
        return result, carry, tuple(carry)

    def load_final(self):
        self.outer = {name: self.checkpoint.weight(name) for name in self.outer_tensors("final")}
        self.checkpoint.close()

    def release_final(self):
        self.release_outer()

    def final(self, hidden, *, tiled=True):
        features = model.final_hidden(hidden, self.outer, self.config)
        return model.lm_head_logits(features, self.outer, to_cpu=True, tiled=tiled)

    def official_final(self, hidden):
        with self.official_geometry():
            return self.final(hidden, tiled=False)

    def golden_meta(self):
        return {
            "reference": "Independent Ling-3.2-flash layer-major IEEE F32 text reference",
            "source_identity_provider": "families.ling3.golden",
            "root_arithmetic": sources.ROOT_ARITHMETIC,
            "official_geometry": "full-M projections, router and head; untiled causal MLA softmax; "
                                 "KDA in its 64-token chunk form",
            "open_decisions": {"numerics": self.numerics.as_dict(), NUMERICS_PIN: numerics_digest(self.numerics),
                               "frozen_by": "L1b #514 authentic tensor comparison"},
            "reference_definition": reference_definition(self.numerics),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--numerics", action="append", default=[], metavar="KEY=VALUE",
                        help="override one sources.Numerics switch (repeatable) on top of REFERENCE_NUMERICS "
                             "(the four rounding points at f32), e.g. swiglu_limit=none, kda_beta=bf16")
    parser.add_argument("--wait-shards", type=int, default=0, help="seconds to wait for a layer's shards")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--pilot-layers", type=int, choices=(2,))
    a = parser.parse_args()

    numerics = sources.Numerics.parse([*REFERENCE_NUMERICS, *a.numerics])
    family = Family(a.snapshot, "cpu" if a.check_only else a.device, numerics=numerics)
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
