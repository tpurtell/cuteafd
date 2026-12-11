"""A small Qwen4-35B-A3B snapshot with the real config shape, for the qwen4_moe adapter's CPU tests.

Five decoder layers (gated DeltaNet, the PLE layer, gated DeltaNet, QSA-indexed attention, gated
DeltaNet), 32 stacked experts top-8 with a sigmoid-gated shared expert, four hyper-connection
streams, the PLE n-gram table split into four checkpoint shards, the MTP drafter under ``mtp.*``
and a one-block vision tower: every tensor made by the vendor modules' own constructors (the
Transformers 5.26.0 overlay), filled from a seeded generator and written under its checkpoint
name and dtype (BF16; the PLE hash buffers I64). Beside it, the pinned FP8 sibling snapshot holds
the official PLE table scale, as on SparkNest.

Needs the vendor overlay on ``PYTHONPATH`` (see ``test_mcq_qwen4_moe.py``).
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_glm5_flash_tiny as glm_tiny

LAYERS, EXPERTS, WIDTH, VOCAB, EOS = 5, 32, 128, 256, 255
PROMPTS = [23, 9, 31, 17]
HELDOUT = [40, 12, 21]
SHARDS = 4
PREFIX = "model.language_model."
SCALE = 0.005126953125                 # the official FP8 release's PLE table scale (BF16 exact)
FP8 = ("Qwen/Qwen4-35B-A3B-FP8", "96ea0a8503cae69ab63ba4710bce595e50d2998e")   # qwen4_moe.PLE_SCALE_SOURCE
MTP_NAMES = {"e_proj": "fc_embedding", "h_proj": "fc_hidden", "enorm": "pre_fc_norm_embedding",
             "hnorm": "pre_fc_norm_hidden", "hyper_connection_mixer": "hyper_connection_mixer"}
VISION = dict(model_type="qwen4_moe_vision", depth=1, hidden_size=32, intermediate_size=64, num_heads=2,
              num_position_embeddings=16, out_hidden_size=WIDTH, patch_size=2, spatial_merge_size=2,
              temporal_patch_size=2, in_channels=3, hidden_act="gelu_pytorch_tanh", initializer_range=0.02,
              deepstack_visual_indexes=[])


def text_config():
    """The real text_config's keys, at test sizes (core inputs stay multiples of 128)."""
    return dict(
        attention_bias=False, attention_dropout=0.0, bos_token_id=EOS, dtype="bfloat16", eos_token_id=EOS,
        full_attention_interval=4, hc_count=4, hc_lowrank=32, head_dim=64, heads_per_ngram=2, hidden_act="silu",
        hidden_size=WIDTH, indexer_budget=8, indexer_compress_ratio=4, indexer_head_dim=32, indexer_kv_heads=1,
        indexer_n_heads=2, initializer_range=0.02,
        layer_types=["linear_attention"] * 3 + ["full_attention", "linear_attention"],
        linear_conv_kernel_dim=4, linear_key_head_dim=64, linear_num_key_heads=1, linear_num_value_heads=2,
        linear_value_head_dim=64, make_ngram_vocab_size_divisible_by=512, mamba_ssm_dtype="float32",
        max_position_embeddings=4096, model_type="qwen4_moe_text", moe_intermediate_size=128,
        mtp=dict(hybrid=True, layer_types=["full_attention"], mtp_use_hidden_state_from_layer=None,
                 num_hidden_layers=1, rope_theta=10000000),
        mtp_num_hidden_layers=1, mtp_use_dedicated_embeddings=False, ngram_size=3, ngram_vocab_size_base=1000,
        num_attention_heads=2, num_experts=EXPERTS, num_experts_per_tok=8, num_hidden_layers=LAYERS,
        num_key_value_heads=1, output_gate_type="sigmoid", output_router_logits=False, pad_token_id=None,
        partial_rotary_factor=0.25, ple_conv_kernel_size=4, ple_embed_dim=128, ple_layer_ids=[2],
        rms_norm_eps=1e-06,
        rope_parameters=dict(mrope_interleaved=True, mrope_section=[11, 11, 10], partial_rotary_factor=0.25,
                             rope_theta=10000000, rope_type="default"),
        router_aux_loss_coef=0.001, shared_expert_intermediate_size=128, split_ngram_parts=SHARDS,
        tie_word_embeddings=False, use_cache=True, vocab_size=VOCAB)


def document():
    return dict(architectures=["Qwen4MoeForConditionalGeneration"], image_token_id=VOCAB - 6,
                language_model_only=False, model_type="qwen4_moe", text_config=text_config(),
                tie_word_embeddings=False, transformers_version="5.26.0.dev0", video_token_id=VOCAB - 5,
                vision_config=VISION, vision_end_token_id=VOCAB - 7, vision_start_token_id=VOCAB - 8)


def _fill(module, generator):
    """Seeded values in place; the PLE hash buffers keep the vendor's own integers."""
    for key, value in module.state_dict().items():
        if not value.is_floating_point():
            continue
        if value.ndim >= 2:
            # Uniform matrices: the stand-in quantizer's plain 4-bit grid then meets the K4 held-out bar.
            value.copy_((torch.rand(value.shape, generator=generator) * 2 - 1) * .1)
        elif key.endswith("weight"):
            value.copy_(1 + torch.randn(value.shape, generator=generator) * .05)
        else:
            value.copy_(torch.randn(value.shape, generator=generator) * .1)


def snapshot_path(directory):
    """An HF cache layout, so the source names its repository and revision."""
    return Path(directory) / "hub/models--test--qwen4-moe-tiny/snapshots/0123456789abcdef0123456789abcdef01234567"


def fp8_path(snapshot):
    """The pinned official FP8 sibling beside the source (the adapter reads its PLE scale)."""
    repo, revision = FP8
    return Path(snapshot).parents[2] / f"models--{repo.replace('/', '--')}" / "snapshots" / revision


def _save(root, tensors, shards):
    names = sorted(tensors)
    files = {f"model-{i + 1:05d}-of-{shards:05d}.safetensors": names[i::shards] for i in range(shards)}
    for shard, members in files.items():
        save_file({name: tensors[name].contiguous() for name in members}, str(root / shard))
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(
        metadata=dict(total_size=sum(t.numel() * t.element_size() for t in tensors.values())),
        weight_map={name: shard for shard, members in files.items() for name in members})))


def write_snapshot(root, seed=11):
    from transformers.modeling_layers import MtpLayerHC
    from transformers.models.qwen4_moe import modeling_qwen4_moe as vendor
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(document()))
    from mcq.adapters.qwen4_moe import ASSETS
    for asset in ASSETS:
        (root / asset).parent.mkdir(parents=True, exist_ok=True)
        (root / asset).write_text(json.dumps(dict(asset=asset)))
    config = Qwen4MoeConfig.from_dict(document())
    text = config.text_config
    g = torch.Generator().manual_seed(seed)
    tensors = {PREFIX + "embed_tokens.weight": torch.randn(VOCAB, WIDTH, generator=g) * .5,
               "lm_head.weight": (torch.rand(VOCAB, WIDTH, generator=g) * 2 - 1) * .1}

    def add(prefix, module, rename=lambda key: key):
        _fill(module, g)
        for key, value in module.state_dict().items():
            tensors[prefix + rename(key)] = value

    for index in range(LAYERS):
        layer = vendor.Qwen4MoeTextDecoderLayer(text, index)
        _fill(layer, g)
        for key, value in layer.state_dict().items():
            name = f"{PREFIX}layers.{index}.{key}"
            if key.endswith("ngram_embedding.weight"):
                # The checkpoint splits the table into split_ngram_parts shards (vendor Chunk on save).
                for part, rows in enumerate(value.chunk(SHARDS)):
                    tensors[name.replace(".weight", f".shard_{part}.weight")] = rows
            else:
                tensors[name] = value
    add(PREFIX + "hyper_connection_mixer.", vendor.Qwen4MoeTextGatedResidual(text, use_combine=False))
    drafter = copy.deepcopy(text)
    drafter.layer_types, drafter.num_hidden_layers, drafter.ple_layer_ids = list(text.mtp_layer_types), 1, []
    envelope = MtpLayerHC(drafter, vendor.Qwen4MoeTextDecoderLayer, vendor.Qwen4MoeTextRMSNorm,
                          mixer_cls=vendor.Qwen4MoeTextGatedResidual, layer_idx=0)

    def mtp(key):
        head, _, rest = key.partition(".")
        return f"layers.0.{rest}" if head == "mtp_block" else f"{MTP_NAMES[head]}.{rest}"
    add("mtp.", envelope, mtp)
    add("model.visual.", vendor.Qwen4MoeVisionModel._from_config(config.vision_config))
    _save(root, {name: value if not value.is_floating_point() else value.to(torch.bfloat16)
                 for name, value in tensors.items()}, 2)
    sibling = fp8_path(root)
    sibling.mkdir(parents=True)
    _save(sibling, {f"{PREFIX}layers.1.ple.ple_embedding.ngram_embedding.weight_scale":
                    torch.tensor([SCALE], dtype=torch.bfloat16)}, 1)
    return root


def prompts(counts=PROMPTS, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (count,), generator=g) for count in counts]


# The CLI run: the GLM tiny fixture's stand-in quantizer, recipe fields and corpus manifest.

def write_recipe(path, snapshot, output, *, codebooks=("mul1",), minimum=64):
    path.write_text(f"""adapter = "qwen4_moe"
source = "{snapshot}"
codebooks = {json.dumps(list(codebooks))}
expert_bits = 4
core_widths = [8, 6]
panel_revision = "{glm_tiny.PANEL}"
output = "{output}"

[numerics]
covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"
host_class = "gb10"
min_expert_rows = {minimum}
""")
    return path


MANIFEST = dict(glm_tiny.MANIFEST, components=dict(agentic=dict(count=len(PROMPTS), tokens=sum(PROMPTS))))


def records(root, recipe, split):
    rows = prompts() if split == "calibration" else prompts(HELDOUT, seed=8)
    return [dict(id=f"{split}-{i}", input_ids=row.tolist()) for i, row in enumerate(rows)], MANIFEST


def prepare(root, set_attribute=setattr):
    """Stand-ins for the fork quantizer and the panel loader, and the run root's corpus manifest."""
    from mcq import cli
    import reply_ref
    glm_tiny.install(set_attribute)
    set_attribute(cli, "_records", records)
    set_attribute(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
    (Path(root) / "corpus").mkdir(parents=True, exist_ok=True)
    (Path(root) / "corpus/manifest.json").write_text(json.dumps(MANIFEST, sort_keys=True))


def main():
    """Preflight and run the small quant through the CLI functions."""
    from mcq import cli
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.root)
    recipe = cli.Recipe.load(args.recipe)
    if not (args.root / "preflight.json").exists():
        cli.preflight(recipe, args.root, device="cpu")
    print(json.dumps(cli.run(recipe, args.root, device="cpu", workers=1, witness=True, budgets=glm_tiny.BUDGETS),
                     default=str))


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    main()
