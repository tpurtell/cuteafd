"""A small Ling-3.2-flash snapshot with the real config shape, for the MCQ CPU suite.

Six decoder layers (one dense KDA, then routed KDA and gated MLA layers, the last two with a
SwiGLU limit), the MTP layer, the head, a one-block vision tower and the projector, in two
shards with the release's names and stored forms: FP8 E4M3 projections with 128x128 FP32
block scales, BF16 for ``modules_to_not_convert`` (and the MTP router and ``eh_proj``), FP32 for
the KDA gate constants and the router bias. The SwiGLU limit is small enough to clamp here.
"""
import argparse
import json
import os
from pathlib import Path
import struct
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import ling3_ops as ops
from mcq.adapters import ling3
import mcq_glm5_flash_tiny as glm_tiny

LAYERS, EXPERTS, WIDTH, VOCAB, TOP_K = 6, 32, 128, 64, 4
LIMIT = 0.02
PROMPTS = [70, 9, 131, 17]            # two prompts cross the 64-token KDA chunk
HELDOUT = [80, 12, 21]
PANEL = glm_tiny.PANEL
BUDGETS = glm_tiny.BUDGETS
MANIFEST = dict(dataset=dict(repo_id="wrldsuksgo2mars/agentic-quant-panel-v3", revision=PANEL),
                components=dict(agentic=dict(count=len(PROMPTS), tokens=sum(PROMPTS))))
ASSETS = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja",
          "generation_config.json", "preprocessor_config.json")


def document():
    limits = [0, 0, 0, 0, LIMIT, LIMIT]
    text = dict(
        model_type="bailing_hybrid", num_hidden_layers=LAYERS, hidden_size=WIDTH, intermediate_size=256,
        first_k_dense_replace=1, moe_intermediate_size=128, num_experts_per_tok=TOP_K, num_attention_heads=2,
        head_dim=128, q_lora_rank=128, kv_lora_rank=128, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=16,
        num_experts=EXPERTS, num_key_value_heads=2, rope_theta=6000000, mrope_section=[2, 3, 3],
        rms_norm_eps=1e-6, vocab_size=VOCAB, router_dtype="fp32", moe_router_enable_expert_bias=True,
        routed_scaling_factor=2.5, n_group=4, topk_group=2, score_function="sigmoid",
        moe_shared_expert_intermediate_size=128, layer_group_size=3, num_kv_heads_for_linear_attn=0,
        group_norm_size=1, short_conv_kernel_size=4, use_mla_nope=False, use_nGPT=False, scale_router_input=False,
        value_norm=False, up_proj_norm=False, gated_attention_proj_granularity_type="head_wise",
        no_kda_lora=True, use_kda_lora=False, kda_safe_gate=True, kda_lower_bound=-5, norm_topk_prob=True,
        expert_swiglu_limit_list=limits, share_expert_swiglu_limit_list=limits)
    vision = dict(model_type="qwen3_moe_vit", depth=1, hidden_size=32, hidden_act="gelu_pytorch_tanh",
                  intermediate_size=64, num_heads=2, in_channels=3, patch_size=2, spatial_merge_size=2,
                  temporal_patch_size=2, out_hidden_size=128, num_position_embeddings=16,
                  disable_merger_proj=True, deepstack_visual_indexes=[])
    keep = ["linear_proj", "lm_head"]
    for layer in range(LAYERS):
        mla = (layer + 1) % 3 == 0
        keep.append(f"model.layers.{layer}.attention.{'g_proj' if mla else 'b_proj'}")
        if layer >= 1:
            keep.append(f"model.layers.{layer}.mlp.gate")
    keep += ["model.visual", "model.word_embeddings"]
    return dict(model_type="bailing_moe_v3_vl", architectures=["BailingMoeV3VLForConditionalGeneration"],
                tie_word_embeddings=False, text_config=text, vision_config=vision,
                quantization_config=dict(activation_scheme="dynamic", fmt="e4m3", quant_method="fp8",
                                         weight_block_size=[128, 128], modules_to_not_convert=keep))


def fp8(values):
    """An FP8 E4M3 matrix and its per-block FP32 scale, as a block quantizer stores ``values``."""
    rows, columns = values.shape
    blocks = (-(-rows // 128), -(-columns // 128))
    peak = torch.zeros(blocks)
    for i in range(blocks[0]):
        for j in range(blocks[1]):
            peak[i, j] = values[i * 128:(i + 1) * 128, j * 128:(j + 1) * 128].abs().max()
    scale = (peak / 448).clamp_min(1e-8)
    expanded = scale.repeat_interleave(128, 0)[:rows].repeat_interleave(128, 1)[:, :columns]
    return (values / expanded).to(torch.float8_e4m3fn), scale


def _values(name, shape, dtype, g):
    if name.endswith("A_log"):
        return torch.randn(shape, generator=g) * .3
    if name.endswith("dt_bias"):
        return torch.randn(shape, generator=g) * .5
    if name.endswith("expert_bias"):
        return torch.randn(shape, generator=g) * .05
    if name.endswith("mlp.gate.weight"):
        # A skewed router: some experts are cold and need candidate and identity rows.
        return torch.randn(shape, generator=g) * .3 + torch.linspace(.2, -.2, shape[0])[:, None]
    if name.endswith("conv1d.weight"):
        return torch.randn(shape, generator=g) * .3
    if name.endswith("word_embeddings.weight"):
        return torch.randn(shape, generator=g) * .5
    if len(shape) == 1:
        return 1 + torch.randn(shape, generator=g) * .05 if name.endswith("weight") else torch.randn(
            shape, generator=g) * .1
    # Uniform matrices: the stand-in quantizer's plain 4-bit grid then meets the K4 held-out bar.
    return (torch.rand(shape, generator=g) * 2 - 1) * .1


def tensors(seed=23):
    """Every tensor of the contract, in its stored form."""
    c, g = ops.Geometry(document()), torch.Generator().manual_seed(seed)
    contract = {**ling3.tensor_contract(c), **ling3.vision_contract(c)}
    for layer in range(LAYERS + 1):
        contract.update(ling3.tensor_contract(c, layer))
    stored = {}
    for name, (shape, dtype) in contract.items():
        if name.endswith(ling3.SCALE):
            continue
        value = _values(name, shape, dtype, g)
        if dtype == "F8_E4M3":
            stored[name], stored[name + ling3.SCALE] = fp8(value)
        else:
            stored[name] = value.to(torch.bfloat16 if dtype == "BF16" else torch.float32)
    assert stored.keys() == contract.keys()
    return stored


def write_safetensors(path, members):
    header, payload = {}, bytearray()
    codes = {torch.bfloat16: "BF16", torch.float32: "F32", torch.float8_e4m3fn: "F8_E4M3"}
    for name, tensor in members.items():
        raw = tensor.contiguous().view(torch.uint8).numpy().tobytes()
        header[name] = dict(dtype=codes[tensor.dtype], shape=list(tensor.shape),
                            data_offsets=[len(payload), len(payload) + len(raw)])
        payload += raw
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    path.write_bytes(struct.pack("<Q", len(text)) + text + payload)


def snapshot_path(directory):
    """An HF cache layout, so the source names its repository and revision."""
    return Path(directory) / "hub/models--test--ling3-tiny/snapshots/89abcdef0123456789abcdef0123456789abcdef"


def write_snapshot(root, seed=23, extra=None):
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(document()))
    for asset in ASSETS:
        (root / asset).write_text(json.dumps(dict(asset=asset)))
    stored = dict(tensors(seed), **(extra or {}))
    names = sorted(stored)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    for shard, members in shards.items():
        write_safetensors(root / shard, {name: stored[name] for name in members})
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(
        metadata={}, weight_map={name: shard for shard, members in shards.items() for name in members})))
    return root


def prompts(counts=PROMPTS, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (count,), generator=g) for count in counts]


def write_recipe(path, snapshot, output, *, codebook="mul1", codebooks=None, minimum=64, core_widths="[]"):
    # A codebook name, or a {codebook, expert_bits} table (TOML inline table) for another expert width.
    codebooks = "[" + ", ".join(json.dumps(entry) if isinstance(entry, str) else
                                f'{{codebook = "{entry["codebook"]}", expert_bits = {entry["expert_bits"]}}}'
                                for entry in (codebooks or [codebook])) + "]"
    path.write_text(f"""adapter = "ling3"
source = "{snapshot}"
codebooks = {codebooks}
expert_bits = 4
core_widths = {core_widths}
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
    glm_tiny.install(set_attribute)
    set_attribute(cli, "_records", records)
    (Path(root) / "corpus").mkdir(parents=True, exist_ok=True)
    (Path(root) / "corpus/manifest.json").write_text(json.dumps(MANIFEST, sort_keys=True))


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
    if not (args.root / "preflight.json").exists():
        cli.preflight(recipe, args.root, device="cpu")

    def die(unit, done):
        if (unit, done) == (args.kill_unit, args.kill_groups):
            os._exit(137)      # like SIGKILL: no flush, no cleanup, no handlers
    cli.run(recipe, args.root, device="cpu", workers=args.workers, witness=True, budgets=BUDGETS,
            hooks=dict(group=die))


if __name__ == "__main__":
    main()
