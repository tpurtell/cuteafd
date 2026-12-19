"""A small GLM Flash snapshot with the real config shape, for the MCQ CPU suite.

Five target layers (three dense KDA, one routed MLA, one routed KDA), the MTP
layer, the head and a few vision tensors, in two shards with checkpoint names
and dtypes: fused expert tensors are split per expert and per projection, the
KDA convolution per q/k/v, and the mHC, recurrence and router-bias leaves stay
FP32 as in the published checkpoint.
"""
import argparse
import collections
import inspect
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import fork
from mcq.fork import fork_module

VISION = dict(model_type="glm5_next_vision", depth=2, hidden_size=32, intermediate_size=64, num_heads=2,
              out_hidden_size=128, projection_intermediate_size=64, patch_size=2, image_size=8, in_channels=3,
              spatial_merge_size=2, temporal_patch_size=2, attention_bias=True, hidden_act="silu",
              rms_norm_eps=1e-5, swiglu_limit=10.0, attention_dropout=0.0, initializer_range=0.02)
MULTIPLIERS = {"mcg": 0xCBAC1FED, "mul1": 0x83DCD12D}
# The stand-in quantizer's rounding offset per codebook: each codebook's packed bytes differ.
OFFSETS = {"mul1": 0.1, "mcg": -0.1, "fitq": 0.05}
FITQ_CODES = {4: "fitq_t4", 6: "fitq_q4k6", 8: "fitq_plain8"}

LAYERS, EXPERTS, WIDTH, VOCAB = 5, 32, 128, 64
PROMPTS = [23, 9, 31, 17]
FP32 = ("hc_", "A_log", "dt_bias", "e_score_correction_bias")
PREFIX = "model.language_model."


def text_config():
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    config = Glm5NextTextConfig(
        vocab_size=VOCAB, hidden_size=WIDTH, intermediate_size=256, moe_intermediate_size=128,
        num_hidden_layers=LAYERS, num_attention_heads=2, num_key_value_heads=2, q_lora_rank=128,
        kv_lora_rank=128, qk_nope_head_dim=128, qk_rope_head_dim=0, v_head_dim=128, n_routed_experts=EXPERTS,
        num_experts_per_tok=8, n_group=1, topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5,
        index_n_heads=2, index_head_dim=128, index_topk=8, index_kpool=4, linear_num_heads=2,
        linear_head_dim=128, hc_mult=4, hc_sinkhorn_iters=3, indexer_types=["full"] * LAYERS,
        layer_types=["linear_attention"] * 3 + ["deepseek_sparse_attention", "linear_attention"],
        mlp_layer_types=["dense"] * 3 + ["sparse"] * 2).to_dict()
    return dict(config, num_nextn_predict_layers=1, first_k_dense_replace=3, model_type="glm5_next_text")


def cpu_kda():
    """Checkpoint-native Torch KDA on the host: never FLA's GPU kernels."""
    from transformers.models.glm5_next import modeling_glm5_next as vendor
    flash = fork_module("utils.glm5_flash_core")
    raw = getattr(vendor.chunk_kimi_delta_attention, "_gptqmodel_kda_original", vendor.chunk_kimi_delta_attention)
    vendor.chunk_kimi_delta_attention = flash.bounded_kda(inspect.unwrap(raw))


def _fill(module, generator):
    for key, value in module.state_dict().items():
        if value.ndim >= 2:
            # Uniform matrices: the stand-in quantizer's plain 4-bit grid then meets the K4 held-out bar.
            value.copy_((torch.rand(value.shape, generator=generator) * 2 - 1) * .1)
        elif key.endswith("weight"):
            value.copy_(1 + torch.randn(value.shape, generator=generator) * .05)
        else:
            value.copy_(torch.randn(value.shape, generator=generator) * .1)


def _stored(name, value):
    return value.float() if any(mark in name for mark in FP32) else value.to(torch.bfloat16)


def snapshot_path(directory):
    """An HF cache layout, so the source names its repository and revision."""
    return Path(directory) / "hub/models--test--glm5-flash-tiny/snapshots/0123456789abcdef0123456789abcdef01234567"


_SNAPSHOT_CACHE_DIR = None
_SNAPSHOT_CACHE = {}


def write_snapshot(root, seed=11):
    global _SNAPSHOT_CACHE_DIR
    cache_key = (seed, LAYERS, EXPERTS, WIDTH, VOCAB, json.dumps(VISION, sort_keys=True))
    cached = _SNAPSHOT_CACHE.get(cache_key)
    if cached is not None and cached.is_dir():
        root.mkdir(parents=True)
        for src in cached.iterdir():
            shutil.copyfile(src, root / src.name)
        return root
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextDecoderLayer
    flash, mtp = fork_module("utils.glm5_flash_core"), fork_module("utils.glm5_flash_mtp")
    root.mkdir(parents=True)
    text = text_config()
    document = dict(model_type="glm5_next", architectures=["Glm5NextForConditionalGeneration"], text_config=text,
                    vision_config=VISION)
    (root / "config.json").write_text(json.dumps(document))
    for asset in ("LICENSE", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                  "generation_config.json", "processor_config.json"):
        (root / asset).write_text(json.dumps(dict(asset=asset)))
    g = torch.Generator().manual_seed(seed)
    config = Glm5NextTextConfig.from_dict(text)
    config._attn_implementation, config._experts_implementation = "sdpa", "eager"
    tensors = {PREFIX + "embed_tokens.weight": torch.randn(VOCAB, WIDTH, generator=g) * .5,
               PREFIX + "norm.weight": 1 + torch.randn(WIDTH, generator=g) * .05,
               "lm_head.weight": (torch.rand(VOCAB, WIDTH, generator=g) * 2 - 1) * .1}
    # The vision tower is kept natively: the vendor module's own names and shapes.
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextVisionConfig
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextVisionModel
    visual = torch.Generator().manual_seed(seed + 1)
    with torch.device("meta"):
        tower = Glm5NextVisionModel._from_config(Glm5NextVisionConfig(
            **{key: value for key, value in VISION.items() if key != "model_type"}))
    for key, value in tower.state_dict().items():
        tensors["model.visual." + key] = torch.randn(value.shape, generator=visual)
    for layer in range(LAYERS + 1):
        prefix = f"{PREFIX}layers.{layer}."
        if layer == LAYERS:
            mtp_config = Glm5NextTextConfig.from_dict(dict(
                text, num_hidden_layers=LAYERS + 1, indexer_types=text["indexer_types"] + ["full"],
                layer_types=text["layer_types"] + ["deepseek_sparse_attention"],
                mlp_layer_types=text["mlp_layer_types"] + ["sparse"]))
            mtp_config._attn_implementation, mtp_config._experts_implementation = "sdpa", "eager"
            block = mtp.FlashMTPDecoder(mtp_config, layer)
            for leaf, shape in (("enorm", [WIDTH]), ("hnorm", [WIDTH]), ("shared_head.norm", [WIDTH])):
                tensors[prefix + leaf + ".weight"] = 1 + torch.randn(shape, generator=g) * .05
            tensors[prefix + "eh_proj.weight"] = torch.randn(WIDTH, 2 * WIDTH, generator=g) * .06
        else:
            block = Glm5NextTextDecoderLayer(config, layer)
        _fill(block, g)
        for key, value in block.state_dict().items():
            if key == "mlp.experts.gate_up_proj":
                gate, up = value.chunk(2, dim=1)
                for expert in range(EXPERTS):
                    tensors[f"{prefix}mlp.experts.{expert}.gate_proj.weight"] = gate[expert]
                    tensors[f"{prefix}mlp.experts.{expert}.up_proj.weight"] = up[expert]
            elif key == "mlp.experts.down_proj":
                for expert in range(EXPERTS):
                    tensors[f"{prefix}mlp.experts.{expert}.down_proj.weight"] = value[expert]
            else:
                names = flash.checkpoint_names(key)
                for name, part in zip(names, value.chunk(len(names), dim=0), strict=True):
                    tensors[prefix + name] = part
    tensors = {name: _stored(name, value).contiguous() for name, value in tensors.items()}
    names = sorted(tensors)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    for shard, members in shards.items():
        save_file({name: tensors[name] for name in members}, str(root / shard))
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(
        metadata=dict(total_size=sum(t.numel() * t.element_size() for t in tensors.values())),
        weight_map={name: shard for shard, members in shards.items() for name in members})))
    if _SNAPSHOT_CACHE_DIR is None:
        _SNAPSHOT_CACHE_DIR = tempfile.TemporaryDirectory(prefix="mcq-glm5-tiny-cache-")
    slot = Path(_SNAPSHOT_CACHE_DIR.name) / f"snap-{len(_SNAPSHOT_CACHE)}"
    slot.mkdir(parents=True)
    for src in root.iterdir():
        shutil.copyfile(src, slot / src.name)
    _SNAPSHOT_CACHE[cache_key] = slot
    return root


def prompts(counts=PROMPTS, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (count,), generator=g) for count in counts]


# A stand-in for the fork's quantizer in the EXL3 tensor geometry. The packed bytes depend on the
# weight and on the raw Hessian, so a change in calibration rows, their order or count shows, and on
# the codebook (``OFFSETS``). MCG and MUL1 store their multiplier; FITQ stores its width as its marker
# and a per-row ``fitq_srow``, as the MC format defines them. ``refit_scales`` (not for FITQ, as in the fork) changes
# only ``svh`` and lowers the reported error; ``plain_scales`` also returns the plain tensor and error fields, as the
# fork does. FITQ's ``suh`` holds signs alone. ``CALLS`` counts the encodes.

CALLS = collections.Counter()


def quantize_projection(weight, raw, *, bits, seed, sigma, device, codebook, refit_scales=0, plain_scales=False,
                        rotation=None, fitq_keep=None):
    CALLS[codebook, bits] += 1
    if refit_scales and codebook == "fitq":
        raise ValueError("FITQ always refits its row scales")
    if (codebook == "fitq") != (rotation is not None):
        raise ValueError("FITQ states its rotation; the other codebooks take none")
    if (codebook == "fitq") != (fitq_keep is not None):
        raise ValueError("FITQ states its beam; the other codebooks take none")
    w = weight.float().cpu()
    outputs, inputs = w.shape
    stored, half = (outputs + 127) // 128 * 128, 2 ** (bits - 1)
    scale = (w.abs().amax(dim=1).clamp_min(1e-4) / (half - 1)).to(torch.float16)
    diagonal = raw["H"].diagonal().cpu()
    offset = OFFSETS[codebook] * torch.tanh(diagonal / diagonal.mean())
    q = torch.round(w / scale.float()[:, None] + offset).clamp(-half, half - 1)
    codes = torch.zeros((stored, inputs), dtype=torch.uint8)
    codes[:outputs] = (q + half).to(torch.uint8)
    planes = np.unpackbits(codes.numpy()[..., None], axis=-1)[..., 8 - bits:]
    trellis = torch.from_numpy(np.packbits(planes.reshape(-1)).view("<i2").copy()).reshape(
        inputs // 16, stored // 16, bits * 16)
    svh = torch.zeros(stored, dtype=torch.float16)
    svh[:outputs] = scale
    suh = torch.ones(inputs, dtype=torch.float16)
    packed = dict(trellis=trellis, suh=suh, svh=svh)
    if codebook == "fitq":           # sign records carry the rotation block widths
        packed.update(suh=suh.reshape(-1, rotation[0]), svh=svh.reshape(-1, rotation[1]))
        packed["fitq"] = torch.tensor(bits, dtype=torch.int32)
        packed["fitq_srow"] = torch.ones(stored, dtype=torch.float32)
        packed["fitq_srow"][:outputs] = w.abs().mean(dim=1).float()
    else:
        packed[codebook] = torch.tensor(MULTIPLIERS[codebook], dtype=torch.uint32).view(torch.int32)
    metrics = {"hessian_weighted_relative_error": 1e-4 / bits}
    if refit_scales:
        if plain_scales:
            packed["plain.svh"] = svh.clone()
        packed["svh"] = (svh.float() * (1 + 1 / 256)).to(torch.float16)
        metrics = {"hessian_weighted_relative_error": .9e-4 / bits,
                   "scale_refit": {"iterations": refit_scales, "status": "ok", "plain": dict(metrics)}}
    return packed, metrics, {"hessian_rows": raw["count"]}


def quantize_projections(items, *, bits, seed, sigma, device, codebook, max_batch, **options):
    return [quantize_projection(weight, raw, bits=bits, seed=seed, sigma=sigma, device=device, codebook=codebook,
                                **options) for weight, raw in items]


def reconstruct(packed, shape, *, device="cpu", dtype=torch.bfloat16, codebook="mul1"):
    trellis, svh = packed["trellis"].cpu(), packed["svh"].cpu().flatten()
    bits, inputs, stored = trellis.shape[-1] // 16, trellis.shape[0] * 16, trellis.shape[1] * 16
    planes = np.unpackbits(trellis.contiguous().numpy().view(np.uint8)).reshape(stored, inputs, bits)
    codes = torch.from_numpy((planes * (1 << np.arange(bits - 1, -1, -1))).sum(-1).astype(np.int32))
    values = (codes - 2 ** (bits - 1)).float() * svh.float()[:, None]
    return values[:shape[0]].to(device=device, dtype=dtype)


class Codebook:
    """What the writer and the codec ask of a registry entry: MCG and MUL1 with their multiplier
    marker, FITQ with its own code names, its width marker and its extra tensor."""
    extra_suffixes = ()

    def __init__(self, name):
        self.name = name
        self.marker_suffix = None if name == "3inst" else name
        self.states_rotation = name == "fitq"
        if name == "fitq" and not type(self).extra_suffixes:
            self.extra_suffixes = ("fitq_srow",)

    def supports(self, bits):
        return bits in (4, 6, 8)

    def code(self, bits):
        return FITQ_CODES[bits] if self.name == "fitq" else self.name

    def marker(self, bits):
        return (self.name, bits) if self.name == "fitq" else (self.name, MULTIPLIERS[self.name])


def install(set_attribute=setattr):
    """Encode with the stand-in; every other fork module stays the pinned one."""
    real = fork.fork_module
    stubs = {"utils.glm5_core": SimpleNamespace(quantize_projection=quantize_projection,
                                                quantize_projections=quantize_projections),
             "utils.kimi_k3_core_format": SimpleNamespace(reconstruct_core_projection=reconstruct)}
    set_attribute(fork, "fork_module", lambda name: stubs.get(name) or real(name))
    set_attribute(fork, "codebook", Codebook)


# One recipe and a prepared-corpus stand-in for the CLI: the panel loader needs the published
# dataset and tokenizer, so the suite injects token rows where ``cli._records`` would load them.

PANEL = "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99"
HELDOUT = [40, 12, 21]
BUDGETS = dict(mem_available=64 << 30, container_remaining=None, disk_free=1 << 40)
MANIFEST = dict(dataset=dict(repo_id="wrldsuksgo2mars/agentic-quant-panel-v3", revision=PANEL,
                             sha256sums_sha256="c504793259a6ea0e323e6e4e95d347ecd585d79dc80f67529b4c4b325ea05a7f"),
                components=dict(agentic=dict(count=len(PROMPTS), tokens=sum(PROMPTS))))


def write_recipe(path, snapshot, output, *, codebook="mul1", codebooks=None, minimum=64, refit_scales=0, rotation=None):
    # A codebook name, or a {codebook, expert_bits} table (TOML inline table) for another expert width.
    codebooks = "[" + ", ".join(json.dumps(entry) if isinstance(entry, str) else
                                "{" + ", ".join(f"{key} = {json.dumps(value)}" for key, value in entry.items()) + "}"
                                for entry in (codebooks or [codebook])) + "]"
    path.write_text((f"refit_scales = {refit_scales}\n" if refit_scales else "")
                    + (f"rotation = {json.dumps(rotation)}\n" if rotation is not None else "") + f"""adapter = "glm5_flash"
source = "{snapshot}"
codebooks = {codebooks}
expert_bits = 4
core_widths = [8, 6]
panel_revision = "{PANEL}"
output = "{output}"

[numerics]
covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"
host_class = "gb10"
min_expert_rows = {minimum}
""")
    return path


def records(root, recipe, split):
    rows = prompts() if split == "calibration" else prompts(HELDOUT, seed=8)
    return [dict(id=f"{split}-{i}", input_ids=row.tolist()) for i, row in enumerate(rows)], MANIFEST


def prepare(root, set_attribute=setattr):
    """Stand-ins for the fork quantizer and the panel loader, and the run root's corpus manifest."""
    from mcq import cli
    import reply_ref
    install(set_attribute)
    set_attribute(cli, "_records", records)
    # The suite's read-only checkout has no Git metadata: the reply reference records a fixed producer.
    set_attribute(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
    (Path(root) / "corpus").mkdir(parents=True, exist_ok=True)
    (Path(root) / "corpus/manifest.json").write_text(json.dumps(MANIFEST, sort_keys=True))
    cpu_kda()


def main():
    """Run or resume the small quant through the CLI functions; ``--kill-unit`` dies mid-layer."""
    from mcq import cli
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--kill-unit")
    parser.add_argument("--kill-groups", type=int)
    args = parser.parse_args()
    prepare(args.root)
    recipe = cli.Recipe.load(args.recipe)

    def die(unit, done):
        if (unit, done) == (args.kill_unit, args.kill_groups):
            os._exit(137)      # like SIGKILL: no flush, no cleanup, no handlers
    cli.run(recipe, args.root, device="cpu", workers=args.workers, witness=True, budgets=BUDGETS,
            hooks=dict(group=die))


if __name__ == "__main__":
    main()
