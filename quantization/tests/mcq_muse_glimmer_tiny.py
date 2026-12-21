"""A small Muse-Glimmer-1.5-30B snapshot with the real config shape, for the muse_glimmer adapter's CPU tests.

Four dense decoder layers (3:1 ``sliding_attention`` with RoPE theta 500,000 and ``full_attention`` with NoPE,
matching the 30B checkpoint's 3:1 schedule), 8 quantized linear projections per layer (``self_attn.{q,k,v,gate,o}_proj``
and ``mlp.{gate,up,down}_proj`` — all multiples of 128), non-128-multiple ``vocab_size = 192`` (mirroring real
``202,048 % 128 == 64`` so ``lm_head`` stays native BF16), and a 2-layer ``vision_tower`` + ``vision_adapter`` +
``vision_projection``: every tensor made by the pinned Transformers ``MuseGlimmerForConditionalGeneration``
constructor, filled from a seeded generator and saved under its checkpoint name and BF16 dtype.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_glm5_flash_tiny as glm_tiny

LAYERS, WIDTH, INTERMEDIATE = 4, 128, 256
HEADS, KV_HEADS, HEAD_DIM = 2, 2, 64
SLIDING_WINDOW = 16
VOCAB = 192                 # 192 % 128 == 64, mirroring real 202,048 % 128 == 64 (native BF16 lm_head)
BOS, EOS, PAD = 180, 181, 182
VIDEO_ID, IMAGE_ID = 188, 189
PROMPTS = [24, 12, 36, 20]
HELDOUT = [44, 16, 24]
PREFIX = "model.language_model."
PANEL = glm_tiny.PANEL
BUDGETS = glm_tiny.BUDGETS
SOURCE_README = (
    "---\nlibrary_name: transformers\nlicense: apache-2.0\npipeline_tag: image-text-to-text\n---\n\n"
    "# Muse-Glimmer Tiny\n"
)


def text_config():
    """The real ``text_config`` keys at CPU test sizes (every core projection is a multiple of 128)."""
    return dict(
        attention_bias=False,
        attention_dropout=0.0,
        bos_token_id=BOS,
        eos_token_id=EOS,
        final_logit_softcapping=20.0,
        head_dim=HEAD_DIM,
        hidden_activation="silu",
        hidden_size=WIDTH,
        initializer_range=0.02,
        intermediate_size=INTERMEDIATE,
        layer_rope_theta=[500000.0, 500000.0, 500000.0, 0],
        layer_types=["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
        max_position_embeddings=4096,
        model_type="muse_glimmer_text",
        num_attention_heads=HEADS,
        num_hidden_layers=LAYERS,
        num_key_value_heads=KV_HEADS,
        output_multiplier=0.19611613513818404,
        pad_token_id=PAD,
        post_norm_eps=1e-08,
        qk_scale_factor=3.87,
        rms_norm_eps=1e-05,
        rope_parameters=dict(rope_theta=500000.0, rope_type="default"),
        sliding_window=SLIDING_WINDOW,
        tie_word_embeddings=False,
        use_cache=True,
        vocab_size=VOCAB,
    )


def vision_config():
    return dict(
        hidden_act="gelu",
        hidden_size=32,
        intermediate_size=64,
        layer_norm_eps=1e-05,
        layer_types=["window_attention", "full_attention"],
        max_position_embeddings=16,
        merge_size=2,
        model_type="muse_glimmer_vision",
        num_attention_heads=2,
        num_hidden_layers=2,
        patch_size=2,
        patch_temporal=2,
        pos_emb_height=4,
        pos_emb_width=4,
        rope_parameters=dict(rope_theta=10000.0, rope_type="default"),
        use_ij_pos_encoding=True,
        video_compression_ratio=4,
    )


def document():
    return dict(
        architectures=["MuseGlimmerForConditionalGeneration"],
        dtype="bfloat16",
        image_token_id=IMAGE_ID,
        model_type="muse_glimmer",
        out_hidden_size=WIDTH,
        projector_hidden_act="gelu",
        projector_hidden_size=64,
        text_config=text_config(),
        transformers_version="5.15.0.dev0",
        video_token_id=VIDEO_ID,
        vision_config=vision_config(),
    )


def snapshot_path(directory):
    """An HF cache layout, so the source names its repository and revision."""
    return Path(directory) / "hub/models--test--muse-glimmer-tiny/snapshots/0123456789abcdef0123456789abcdef01234567"


def _fill(model, generator):
    """Seeded non-zero values matching real BF16 weight ranges (never zeros)."""
    with torch.no_grad():
        for name, value in model.state_dict().items():
            if not value.is_floating_point():
                continue
            if value.ndim >= 2:
                scale = 0.5 if name.endswith("embed_tokens.weight") else 0.1
                value.copy_((torch.rand(value.shape, generator=generator) * 2 - 1) * scale)
            elif "norm" in name and name.endswith(".weight"):
                # Centered RMSNorm weights (1 + weight): small values around 0.
                value.copy_(torch.randn(value.shape, generator=generator) * 0.05)
            else:
                value.copy_(torch.randn(value.shape, generator=generator) * 0.1)


def _save(root, tensors, shards=2):
    names = sorted(tensors)
    files = {f"model-{i + 1:05d}-of-{shards:05d}.safetensors": names[i::shards] for i in range(shards)}
    for shard, members in files.items():
        save_file({name: tensors[name].contiguous() for name in members}, str(root / shard))
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(
        metadata=dict(total_size=sum(t.numel() * t.element_size() for t in tensors.values())),
        weight_map={name: shard for shard, members in files.items() for name in members},
    )))


def write_snapshot(root, seed=17):
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerForConditionalGeneration
    from mcq.adapters.muse_glimmer import ASSETS

    root = Path(root)
    root.mkdir(parents=True)
    doc = document()
    (root / "config.json").write_text(json.dumps(doc, indent=2))
    (root / "README.md").write_text(SOURCE_README)
    for asset in ASSETS:
        (root / asset).write_text("Apache-2.0\n" if asset == "LICENSE" else json.dumps(dict(asset=asset)))
    config = MuseGlimmerConfig.from_dict(doc)
    model = MuseGlimmerForConditionalGeneration(config)
    _fill(model, torch.Generator().manual_seed(seed))
    tensors = {
        name: (value.to(torch.bfloat16) if value.is_floating_point() else value)
        for name, value in model.state_dict().items()
    }
    _save(root, tensors, shards=2)
    return root


def prompts(counts=PROMPTS, seed=5):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, BOS, (count,), generator=g) for count in counts]


MANIFEST = dict(glm_tiny.MANIFEST, components=dict(agentic=dict(count=len(PROMPTS), tokens=sum(PROMPTS))))


def records(root, recipe, split):
    rows = prompts() if split == "calibration" else prompts(HELDOUT, seed=9)
    return [dict(id=f"{split}-{i}", input_ids=row.tolist()) for i, row in enumerate(rows)], MANIFEST


def write_recipe(path, snapshot, output, *, core_code="fq6", expert_bits=None):
    lines = [
        'adapter = "muse_glimmer"',
        f'source = "{snapshot}"',
        'codebooks = ["fitq2"]',
        f'core_code = "{core_code}"',
        "core_widths = []",
        f'panel_revision = "{PANEL}"',
        f'output = "{output}"',
    ]
    if expert_bits is not None:
        lines.append(f"expert_bits = {expert_bits}")
    lines += [
        "",
        "[numerics]",
        'covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"',
        'host_class = "gb10"',
        "min_expert_rows = 64",
        "",
    ]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))
    return path


def prepare(root, set_attribute=setattr):
    """Stand-ins for the panel loader and corpus manifest."""
    from mcq import cli
    set_attribute(cli, "_records", records)
    (Path(root) / "corpus").mkdir(parents=True, exist_ok=True)
    (Path(root) / "corpus/manifest.json").write_text(json.dumps(MANIFEST, sort_keys=True))
