"""Regenerate the MC-FITQ round-trip fixture from the GPTQModel fork's FITQ plugin.

The packed tensors are the fork's FITQ registry goldens
(``tests/data/exl3_codebooks/sm121.safetensors``, cases ``fitq-k4``/``k6``/``k8``:
256 inputs x 128 outputs, quantized by ``codebooks/fitq.py`` on SM121). Each case
becomes one module here, and its ``tensor_storage`` entry is the fork's own
``ExllamaV3Linear.tensor_storage_entry()``. Run in the dev container:

    scripts/build/cuteafd-dev.sh cpu -- python3 \\
        rust/crates/cuteafd-loader/tests/fixtures/mc_fitq/make_fixture.py GPTQMODEL_ROOT

GPTQMODEL_ROOT is an export of the fork at the recorded revision. Only the fork's
device-dispatch constants are stubbed (they need transformers and pcre); the
storage entry and the FITQ validator are the fork's code.
"""
import hashlib
import json
from pathlib import Path
import sys
import types

import torch
from safetensors.torch import load_file, save_file

REVISION = "d927909f4c3b1c2d16018e8847ea7cd940865b22"
GOLDEN = "tests/data/exl3_codebooks/sm121.safetensors"
MODULES = {"fitq-k4": "model.layers.0.self_attn.q_a_proj",
           "fitq-k6": "model.layers.0.self_attn.o_proj",
           "fitq-k8": "model.layers.0.mlp.down_proj"}
SUFFIXES = ("trellis", "suh", "svh", "fitq", "fitq_srow")


def fork(root):
    for name in ("gptqmodel", "gptqmodel.nn_modules", "gptqmodel.models", "gptqmodel.exllamav3",
                 "gptqmodel.exllamav3.modules", "gptqmodel.exllamav3.modules.quant",
                 "gptqmodel.exllamav3.modules.quant.exl3_lib"):
        module = types.ModuleType(name)
        module.__path__ = [str(root / name.replace(".", "/"))]
        sys.modules[name] = module
    const = types.ModuleType("gptqmodel.models._const")
    const.DEVICE = types.SimpleNamespace(CUDA="cuda")
    const.normalize_device = lambda device: device
    sys.modules["gptqmodel.models._const"] = const
    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear
    return ExllamaV3Linear


def main(root, out):
    root, out = Path(root), Path(out)
    linear = fork(root)
    golden = load_file(str(root / GOLDEN))
    tensors, storage = {}, {}
    for case, name in MODULES.items():
        parts = {suffix: golden[f"{case}.{suffix}"] for suffix in SUFFIXES}
        module = linear.from_tensors(in_features=parts["suh"].numel(), out_features=parts["svh"].numel(),
                                     name=name, tensors=parts)
        storage[name] = module.tensor_storage_entry()
        tensors.update({f"{name}.{suffix}": tensor.contiguous() for suffix, tensor in parts.items()})
    save_file(tensors, str(out / "model.safetensors"), metadata={"format": "pt"})
    declaration = dict(quant_method="exl3", method="exl3", format="exl3", checkpoint_format="exl3", bits=4,
                       codebook="fitq", out_scales="auto", group_size=-1, desc_act=False, sym=True,
                       per_module_metadata="quantize_config.json:tensor_storage")
    (out / "quantize_config.json").write_text(json.dumps(dict(declaration, tensor_storage=storage), indent=1) + "\n")
    (out / "config.json").write_text(json.dumps(dict(quantization_config=declaration), indent=1) + "\n")
    provenance = dict(gptqmodel_revision=REVISION, golden=GOLDEN,
                      golden_sha256=hashlib.sha256((root / GOLDEN).read_bytes()).hexdigest(),
                      cases=MODULES, generator="make_fixture.py")
    (out / "provenance.json").write_text(json.dumps(provenance, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else Path(__file__).resolve().parent)
