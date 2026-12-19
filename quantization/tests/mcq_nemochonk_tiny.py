"""A small NemoChonk Flash snapshot with the real params.json shape, for the MCQ CPU suite.

Five blocks over the Flash schedule's kinds (``M-M*EMEM-``: GDP with a dense FFN, GDP alone, DSA with the latent
MoE, GDP with the latent MoE, GDP with a dense FFN), the MTP block, the head and a two-block vision tower, Mistral
native: ``params.json``, two ``consolidated-*.safetensors`` shards and their index, with the reference's own
checkpoint names and stored forms (MXFP4 routed experts as U8 codes and E8M0 scales, FP32 router biases). Widths
are the smallest the EXL3 geometry takes (128); the DSA head is the engine's 256.
"""
import argparse
import json
import os
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq.adapters import nemochonk
import mcq_glm5_flash_tiny as glm_tiny

PATTERN = "M-M*EMEM-"
BLOCKS, EXPERTS, WIDTH, VOCAB, TOP_K, TOPK = 5, 8, 128, 64, 2, 4
PROMPTS = [23, 9, 31, 17]
HELDOUT = [40, 12, 2050]              # the last reaches the DSA witness: a query block and the top-k, +1 for the drafter
PANEL = glm_tiny.PANEL
BUDGETS = glm_tiny.BUDGETS
MANIFEST = dict(dataset=glm_tiny.MANIFEST["dataset"], components=dict(agentic=dict(count=len(PROMPTS),
                                                                                     tokens=sum(PROMPTS))))


def _dsa(sharing):
    return dict(topk=TOPK, n_heads=8, head_dim=128, rope_head_dim=0, match_nope=True, ssmax_scaling=False,
                norm_eps=1e-6, sharing=sharing, fp8_indexer=True, fp8_kv_cache=sharing is not None)


def params():
    sharing = ",".join("full" if mark == "*" else "off" for mark in PATTERN)
    return dict(
        dim=WIDTH, n_layers=len(PATTERN), head_dim=256, hidden_dim=128, n_heads=1, n_kv_heads=1, rope_theta=10000.0,
        norm_eps=1e-5, vocab_size=VOCAB, tied_embeddings=False, max_position_embeddings=4096, nope="nope",
        dsa=_dsa(sharing),
        moe=dict(expert_parallel=1, expert_model_parallel=1, route_every_n=1, first_k_dense_replace=0,
                 num_experts=EXPERTS, num_experts_per_tok=TOP_K, num_expert_groups=1, num_expert_groups_per_tok=1,
                 routed_scale=3.16, expert_hidden_dim=128, num_shared_experts=1, expert_latent_dim=128,
                 expert_latent_rms_norm=True, shortcut_moe_pos1=True, experts_fake_quant="mxfp4",
                 renorm_strategy="NORMALIZED_SIGMOID", use_load_balancing_bias=True, router_bias_space="logit"),
        vision_encoder=dict(image_token_id=10, image_break_token_id=12, image_end_token_id=13, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=2, mm_projector_id="patch_merge",
                            spatial_merge_size=2, hidden_size=32, num_channels=3, image_size=56, max_image_size=56,
                            patch_size=14, rope_theta=10000.0, add_pre_mm_projector_layer_norm=True,
                            adapter_bias=False, projector_gelu_tanh_approximate=True),
        mtp=dict(n_layers=1, depth=3, ragged_attention=None, target_activation_layers=-1, norm_strategy="megatron",
                 dspark=None, is_moe=True, nope="nope", dsa=_dsa(None)),
        hybrid_layer_pattern=PATTERN, layer_naming_convention="megatron", ffn_type="squared_relu",
        squared_relu_tanh_clamp_scale=16.0, unemb_logits_in_fp32=True,
        gdp=dict(n_qk_heads=1, n_v_heads=1, qk_head_dim=128, v_head_dim=128, conv_kernel_size=4, output_gate="mamba2",
                 decay=dict(activation="softplus", lower_bound=-20.0), num_householder=3),
        residual=dict(residual_discount=None, wide_residual=dict(num_residuals=3, wide_embedding=False,
                                                                 write_init_scale=0.01,
                                                                 retention=dict(init=0.999, max_forget=0.1))),
        converted=dict(PackMxfp4RoutedExperts=True))


def _fill(model, generator):
    """The reference test's initialization, with uniform matrices (the stand-in quantizer's plain 4-bit grid then
    meets the K4 held-out bar). The MXFP4 experts' values are E2M1 codes the stand-in's grid of its row maximum over 7
    mostly holds: 0 and +-6 exactly, +-3 a half step off."""
    ops = nemochonk._reference().ops
    with torch.no_grad():
        for name, value in model.named_parameters():
            if "norm" in name and "bias" not in name:
                value.copy_(1 + .05 * torch.randn(value.shape, generator=generator))
            elif "A_log" in name:
                value.copy_(-1 + .3 * torch.randn(value.shape, generator=generator))
            elif "retention_logit" in name:
                value.copy_(3 + .5 * torch.randn(value.shape, generator=generator))
            elif "router_biases" in name:
                value.copy_(.3 * torch.randn(value.shape, generator=generator))
            elif value.ndim >= 2:
                value.copy_((torch.rand(value.shape, generator=generator) * 2 - 1) * .1)
            else:
                value.copy_(.1 * torch.randn(value.shape, generator=generator))
        for name, value in model.named_buffers():
            if name.endswith(("experts_w1_weight", "experts_w2_weight")):
                scale = getattr(_owner(model, name), name.rsplit(".", 1)[1].replace("_weight", "_scale"))
                levels = torch.tensor([-6., -3., 0., 3., 6.]) / 32
                pick = torch.multinomial(torch.tensor([.3, .05, .3, .05, .3]), value.numel() * 2, replacement=True,
                                         generator=generator)
                dense = levels[pick].reshape(*value.shape[:-1], value.shape[-1] * 2)
                codes, exponents = ops.quantize_mxfp4_e8m0(dense)
                value.copy_(codes.reshape(value.shape))
                scale.copy_(exponents.reshape(scale.shape))


def _owner(model, name):
    module = model
    for part in name.split(".")[:-1]:
        module = getattr(module, part)
    return module


def snapshot_path(directory):
    """An HF cache layout, so the source names its repository and revision."""
    return Path(directory) / "hub/models--test--nemochonk-tiny/snapshots/0123456789abcdef0123456789abcdef01234567"


def write_snapshot(root, seed=11):
    r = nemochonk._reference()
    root.mkdir(parents=True)
    document = params()
    (root / "params.json").write_text(json.dumps(document, indent=2))
    for asset in ("LICENSE.md", "tekken.json"):
        (root / asset).write_text(json.dumps(dict(asset=asset)))
    config = r.config.NemoChonkConfig.from_dict(document)
    model = r.model.NemoChonkForConditionalGeneration(config, include_mtp=True, include_vision=True)
    _fill(model, torch.Generator().manual_seed(seed))
    tensors = {name: value.detach().clone().contiguous() for name, value in model.checkpoint_tensor_bindings().items()}
    expected = config.expected_tensor_contract(include_mtp=True, include_vision=True)
    assert {name: (str(value.dtype), tuple(value.shape)) for name, value in tensors.items()}.keys() == expected.keys()
    names = sorted(tensors)
    shards = {"consolidated-00001-of-00002.safetensors": names[::2],
              "consolidated-00002-of-00002.safetensors": names[1::2]}
    for shard, members in shards.items():
        save_file({name: tensors[name] for name in members}, str(root / shard))
    (root / "consolidated.safetensors.index.json").write_text(json.dumps(dict(
        metadata=dict(total_size=sum(t.numel() * t.element_size() for t in tensors.values())),
        weight_map={name: shard for shard, members in shards.items() for name in members})))
    return root


def prompts(counts=PROMPTS, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (count,), generator=g) for count in counts]


def write_recipe(path, snapshot, output, *, codebook="mul1", codebooks=None, minimum=16, rotation=None):
    codebooks = "[" + ", ".join(json.dumps(entry) if isinstance(entry, str) else
                                "{" + ", ".join(f"{key} = {json.dumps(value)}" for key, value in entry.items()) + "}"
                                for entry in (codebooks or [codebook])) + "]"
    path.write_text((f"rotation = {json.dumps(rotation)}\n" if rotation is not None else "") + f"""adapter = "nemochonk"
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
    from mcq import reply_ref
    glm_tiny.install(set_attribute)
    set_attribute(cli, "_records", records)
    set_attribute(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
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

    def die(unit, done):
        if (unit, done) == (args.kill_unit, args.kill_groups):
            os._exit(137)      # like SIGKILL: no flush, no cleanup, no handlers
    cli.run(recipe, args.root, device="cpu", workers=args.workers, witness=True, budgets=BUDGETS,
            hooks=dict(group=die))


if __name__ == "__main__":
    main()
