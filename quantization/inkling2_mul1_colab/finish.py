"""Seal the private raptor package using the committed local HF group receipts."""
from __future__ import annotations

import csv
from copy import deepcopy
import json
from pathlib import Path
import re

import mc_package as package
from core_export import packed_specs
from hy4_flash.export import verify_original_discovery
from kimi_k3.uniform_k2.storage import atomic_json
from . import recipe
from .activation_transfer import real_directory
from .bundle import regular
from .corpus import ASSETS, verify_assets
from .full import TRANSFORMERS_PIN, direct
from .manifest_reader import ACTIVATION
from .source_manifest import canonical, sha
from .storage_plan import group_inventory


def metadata(source, identity):
    experts, core = recipe.reviewed_expert_modules(), recipe.reviewed_core_modules(core_bits=8)
    def entry(n, g):
        tensors = {k: {"shape": shape, "torch_dtype": package.DTYPES[t]}
                   for k, (t, shape) in packed_specs(n, g).items()}
        return package.tensor_storage_entry(g, tensors, side=1, mcg_multiplier=None,
                                           mul1_multiplier=recipe.MUL1_MULTIPLIER)
    expert_storage = {n: entry(n,g) for n,g in experts.items()}
    native = {n: {"dtype": dt, "shape": shape} for n,(dt,shape) in source.specs.items()
              if ".mlp.experts." not in n and n.removesuffix(".weight") not in core}
    patterns = [r"^model\.llm\.layers\.\d+\.mlp\.experts\.\d+\.(?:gate_proj|up_proj|down_proj)$"]
    configs, quantizes = {}, {}
    for view, (index, _, quantize, bits) in package.mc_manifest.FILES.items():
        cfg = deepcopy(source.document)
        decl = {"quant_method":"exl3", "format":"exl3", "codebook":"mul1",
                "codebook_multiplier":recipe.MUL1_MULTIPLIER, "activation_quantization":ACTIVATION,
                "per_module_metadata":quantize+":tensor_storage"}
        cfg["quantization_config"] = decl
        modules = {} if view == "original" else recipe.reviewed_core_modules(core_bits=bits)
        storage = expert_storage | {n:entry(n,g) for n,g in modules.items()}
        retain = dict(native)
        if view == "original":
            retain.update({n+".weight": {"dtype":"BF16","shape":[g["out_features"],g["in_features"]]}
                           for n,g in core.items()})
        meta = package.quantize_config_for_view(decl, tensor_storage=storage, retained_native_tensors=retain,
                             provenance=identity, core_view=view, upstream_activations="k8-compact")
        meta, cfg = package.gptqmodel_mc_view(cfg, meta, bits=4, core_bits=bits if modules else None,
                              module_include=patterns+["^"+re.escape(n)+"$" for n in sorted(modules)], codebook="mul1")
        cfg["quantization_config"]["safetensors_index"] = index
        if modules:
            cfg["quantization_config"].update(head_bits=bits, mtp_bits=bits)
        cfg["text_config"]["quantization_config"] = deepcopy(cfg["quantization_config"])
        meta.update(cfg["quantization_config"])
        configs[view], quantizes[view] = cfg, meta
    return configs, quantizes


def finalize(kit, source, identity, backing, stager):
    run_hash = sha(canonical(identity))
    run_root = real_directory(backing / run_hash)
    writer = direct(run_root / "output", source, identity)
    labels = list(group_inventory(source))
    private = stager.all_groups_verified(labels)
    groups = {}
    for label in labels:
        loc = run_root / "groups" / label
        group = json.loads(regular(loc, "host-group.json").read_bytes())
        ack = json.loads(regular(stager.acks, label + ".json").read_bytes())
        if ack["document"] != stager._document(label, group):
            raise ValueError("verified private group differs from local package receipt")
        groups[label] = group
    writer.state["groups"] = groups
    atomic_json(writer.state_path, writer.state)
    configs, quantizes = metadata(source, identity)
    core = recipe.reviewed_core_modules(core_bits=8)
    extras = kit / "input/package-assets"
    tokenizer = kit / "input" / recipe.BASE_REVISION
    verify_assets(tokenizer, source.cache.manifest)
    assets = {n: regular(tokenizer, n) for n in ASSETS if n != "config.json"}
    assets.update({n:regular(extras,n) for n in ("processor_config.json","special_tokens_map.json",".gitattributes")})
    text = run_root / "README.md"
    text.write_text(f"""---
library_name: cuteafd
license: apache-2.0
base_model: {recipe.BASE_REPO}
datasets:
- wrldsuksgo2mars/agentic-quant-panel-v3
tags:
- exl3
- mixture-of-experts
---

# Inkling 2 Small EXL3 K4 MC MUL1

## What multi-core means

The 48 target layers share K4 routed experts across views. The original view retains native BF16 core and MTP weights. The K8 and K6 compact views include the corresponding encoded head and five MTP layers. Each view retains the source vision tower, embeddings, router, normalization and convolution tensors.

## How it was made

The source revision is `{recipe.BASE_REVISION}`. Calibration used 1,834 records containing 2,135,516 tokens from the agentic, ExLlamaV3 standard and long-context components of the v3 panel. Native long-context lengths are recorded before splitting into consecutive 2,048-token windows with a minimum tail of 256 tokens.

| Recipe | Value |
| --- | --- |
| Codebook | EXL3 MUL1, multiplier `0x83DCD12D` |
| Experts | K4, native MXFP8 activation rounding |
| Core | K8/K6 using the same bounded FP64 covariance accumulation |
| Causal replay | Reconstructed K8 core, K4 experts accumulated in ascending expert order |
| Recovery | Native top 8, rank 9–16 recovery, identity rows for remaining deficit |
| Seed and sigma | 787 and 0.025 |

## Running it

Select `CORE_VIEW=original`, `k8-compact` or `k6-compact` for the indexed variants. CuteAFD can also derive `CORE_VIEW=fp8-compact` at load time from the original BF16 core.

## License

The source model is distributed under Apache-2.0.
""", encoding="utf-8")
    assets["README.md"] = text
    csv_path = run_root / "per-module-errors.csv"
    modules = {(n, 4) for n in recipe.reviewed_expert_modules()}
    modules |= {(n, bits) for n in core for bits in (6, 8)}
    with csv_path.open("w", newline="") as stream:
        writer_csv = csv.writer(stream)
        fields = ("module", "bits", "hessian_weighted_relative_error", "natural_rows",
                  "augmented_rows", "identity_rows")
        writer_csv.writerow(fields)
        for label, group in groups.items():
            if label == "native":
                continue
            raw = regular(run_root / "groups" / label, "metrics.json").read_bytes()
            if sha(raw) != group["metrics_sha256"]:
                raise ValueError("local metric evidence changed")
            for row in json.loads(raw):
                key = (row["module"], row["bits"])
                if key not in modules:
                    raise ValueError("duplicate or unexpected per-module metric")
                modules.remove(key)
                writer_csv.writerow([row.get(k,"") for k in fields])
    if modules:
        raise ValueError("missing per-module metrics")
    assets["per-module-errors.csv"] = csv_path
    shared = {n:[s[0],s[1]] for n,s in source.specs.items()
              if ".mlp.experts." not in n and n.removesuffix(".weight") not in core}
    for n,g in recipe.reviewed_expert_modules().items():
        shared.update({k:[dtype, shape] for k,(dtype,shape) in packed_specs(n,g).items()})
    receipt = writer.finalize(core_selection=core, configs=configs, quantizes=quantizes,
                    expected_payload_bytes=recipe.TARGET_PAYLOAD_BYTES, expected_shared_specs=shared, assets=assets,
                    exl3_codebook={"name":"mul1","multiplier":recipe.MUL1_MULTIPLIER})
    expected = json.loads((writer.output / "model.safetensors.index.json").read_text())["weight_map"]
    discovery = verify_original_discovery(writer.output, expected, model_type=source.document["model_type"],
                                          reference_revision=TRANSFORMERS_PIN)
    atomic_json(run_root / "package-complete.json", {"package":receipt,"discovery":discovery,
                "private_groups":private, "public":False, "metadata_uploaded":False})
    return receipt
