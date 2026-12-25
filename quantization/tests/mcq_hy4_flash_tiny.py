"""A small random Hy4-flash snapshot with the real config shape, for the MCQ CPU suite.

Five decoder layers, one of every kind the release has: indexed attention with the dense FFN, indexed and sliding attention
with routed experts, each with and without an Engram table. The drafter follows either release's contract (``new``: the
one of Hy4.1-flash, whose config also turns the FP8 rounding of the Engram rows off). The vision tower keeps its
structure at a fraction of its size. The SwiGLU limit is small enough to act.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, cli, naming, panel_corpus
from mcq.source import SnapshotSource
from mcq.adapters import hy4_flash
from mcq.adapters.hy4_flash import dfly, reference, vision
import mcq_glm54_tiny as glm54_tiny

INDEXED, SLIDING = hy4_flash.common.SPARSE, reference.SLIDING
LAYER_TYPES = [INDEXED, INDEXED, SLIDING, INDEXED, SLIDING]
ENGRAM = [2, 5]                       # one-based layer ids, as the config names them
LAYERS, WIDTH, EXPERTS, TOP_K, VOCAB = 5, 128, 8, 4, 128
BUDGET = 16                           # tokens the indexed attention reads whole
READ_RECORDS = cli._records
# Panel v5's shape: whole records, one of them many query blocks long; some stay below the budget and the sliding window.
PROMPTS = [70, 9, 131, 17, 700, 40, 12, 21]
BUDGETS = glm54_tiny.BUDGETS
VISION = dict(HIDDEN=32, HEADS=2, HEAD_DIM=16, INTER=64, LAYERS=1, PATCH=2, OUT=WIDTH, EDGE=4)


def small_vision(set_attribute=setattr):
    """The tower's constants are the release's; the snapshot has a small one."""
    for name, value in VISION.items():
        set_attribute(vision, name, value)


def document(*, new=False, engram_fp8=None):
    rope = dict(rope_type="default", mrope_interleaved=True, mrope_section=[12, 10, 10])
    text = dict(
        model_type="hy_v4_flash", num_hidden_layers=LAYERS, hidden_size=WIDTH, intermediate_size=256, vocab_size=VOCAB,
        hidden_act="silu", attention_bias=False, enable_ihc=True, use_mla=True, gated_mla=True, enable_lm_head_fp32=True,
        hc_mult=4, hc_eps=1e-6, hc_magnitude=2.0, rms_norm_eps=1e-5, layer_types=LAYER_TYPES,
        mlp_layer_types=["dense"] + ["sparse"] * (LAYERS - 1),
        q_lora_rank=128, kv_lora_rank=128, num_attention_heads=2, qk_nope_head_dim=64, qk_rope_head_dim=64, v_head_dim=64,
        swa_num_attention_heads=4, swa_qk_nope_head_dim=64, swa_qk_rope_head_dim=64, swa_v_head_dim=64, sliding_window=6,
        rope_parameters={INDEXED: dict(rope, rope_theta=10000000), SLIDING: dict(rope, rope_theta=10000)},
        dsa_skip_attn_post_norm=False, compressed_indexer_key_pooling="gated", compressed_indexer_skip_fine_select=True,
        compressed_indexer_candidate_topk=BUDGET, compressed_indexer_group_topk=BUDGET // 4,
        compressed_indexer_compress_ratio=4, compressed_indexer_head_dim=128, compressed_indexer_num_attention_heads=2,
        moe_router_enable_expert_bias=True, moe_router_use_sigmoid=True, n_group=1, topk_group=1, norm_topk_prob=True,
        n_routed_experts=EXPERTS, num_experts_per_tok=TOP_K, n_shared_experts=1, moe_intermediate_size=128,
        routed_expert_hidden_size=128, routed_scaling_factor=3.998, swiglu_limit=0.05,
        engram_layer_ids=ENGRAM, engram_layer_head_vocab_sizes={str(i): [[31, 37], [41, 43]] for i in ENGRAM},
        engram_n_embed_per_ngram=192, engram_n_head_per_ngram=2, engram_max_ngram_size=3, engram_seed=0,
        engram_pad_id=122, engram_lookup_table_size=124, engram_fp8_embedding=not new if engram_fp8 is None else engram_fp8)
    drafter = dict(dfly_num_hidden_layers=2, dfly_target_kv_layers=[1, 3], dfly_target_index_layer=[1, 3],
                   dfly_target_index_topk=BUDGET, dfly_mask_token_id=119)
    if new:
        drafter.update(dfly_enable_logit_correction=True, dfly_enable_hidden_correction=False,
                       dfly_logit_correction_rank=8, dfly_logit_correction_num_slots=7, dfly_use_mtp_fuse012=True,
                       dfly_mtp_fusion="fuse012", dfly_sample_from_anchor=True, dfly_enable_confidence_head=True,
                       dfly_confidence_head_with_lc=True, dfly_block_size=8, dfly_intermediate_size=192)
    else:
        drafter.update(dfly_enable_hidden_correction=True, speculative_config=dict(num_speculative_tokens=5))
    v = VISION
    return dict(
        model_type="hy_v4_flash", architectures=["HYV4FlashForConditionalGeneration"], tie_word_embeddings=False,
        image_token_id=120, video_token_id=121, text_config=text, **drafter,
        vision_config=dict(hidden_size=v["HIDDEN"], intermediate_size=v["INTER"], num_attention_heads=v["HEADS"],
                           num_key_value_heads=v["HEADS"], num_hidden_layers=v["LAYERS"], patch_size=v["PATCH"],
                           spatial_merge_size=vision.MERGE, out_hidden_size=v["OUT"], max_image_size=2048,
                           rms_norm_eps=vision.EPS, hidden_act="gelu", interpolate_mode="bilinear",
                           projector_type="rmsnorm_mlp_adapter", cat_extra_token=0, temporal_patch_size=1, num_channels=3,
                           perceive_post_norm=False))


def contract(config):
    """Every tensor the config implies: name -> (shape, stored dtype)."""
    c = reference.Config.parse(config)
    tensors = {}
    for index in (None, *range(LAYERS)):
        tensors.update(reference.tensor_contract(c, index))
    tensors.update({name: (shape, "BF16") for name, shape in vision.contract().items()})
    drafter = dfly.Drafter.parse(config, c)
    tensors.update({dfly.PREFIX + name: (list(shape), "BF16") for name, shape in dfly.tensor_contract(drafter, c).items()})
    return tensors


def _value(name, shape, dtype, g):
    if dtype == "I32":
        return torch.randint(0, 90, shape, generator=g, dtype=torch.int32)      # several tokens share one id
    if name.endswith("e_score_correction_bias"):
        value = torch.randn(shape, generator=g) * .05
    elif name.endswith("mlp.gate.weight"):
        value = torch.randn(shape, generator=g) * .3 + torch.linspace(.2, -.2, shape[0])[:, None]      # cold experts
    elif name.endswith((reference.TABLE, "embed_tokens.weight")):
        value = torch.randn(shape, generator=g) * .5
    elif "norm" in name.rsplit(".", 2)[-2] or name.endswith(("unified_pre_gamma", "hc_scale")):
        value = 1 + torch.randn(shape, generator=g) * .05
    elif len(shape) == 1:
        value = torch.randn(shape, generator=g) * .1
    else:
        value = (torch.rand(shape, generator=g) * 2 - 1) * .1
    return value.to(torch.bfloat16 if dtype == "BF16" else torch.float32)


def snapshot_path(directory, name="hy4-flash-tiny"):
    """An HF cache layout, so the source names its repository and revision."""
    return Path(directory) / f"hub/models--test--{name}/snapshots/0123456789abcdef0123456789abcdef01234567"


def write_snapshot(root, *, seed=23, **options):
    root.mkdir(parents=True)
    config = document(**options)
    (root / "config.json").write_text(json.dumps(config))
    for asset in hy4_flash.ASSETS:
        (root / asset).write_text(json.dumps(dict(asset=asset)))
    g = torch.Generator().manual_seed(seed)
    stored = {name: _value(name, tuple(shape), dtype, g).contiguous()
              for name, (shape, dtype) in sorted(contract(config).items())}
    names = sorted(stored)
    shards = {"model-00001-of-00002.safetensors": names[::2], "model-00002-of-00002.safetensors": names[1::2]}
    for shard, members in shards.items():
        save_file({name: stored[name] for name in members}, str(root / shard))
    (root / "model.safetensors.index.json").write_text(json.dumps(dict(
        metadata={}, weight_map={name: shard for shard, members in shards.items() for name in members})))
    return root


def prompts(counts=PROMPTS, seed=3):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (count,), generator=g) for count in counts]


def write_corpus(root, snapshot, order=None):
    """The prompts as ``mcq corpus`` prepares Panel v5, one record per component; ``order`` puts them in another one.
    Returns the manifest's SHA-256."""
    directory = Path(root) / "corpus"
    shutil.rmtree(directory, ignore_errors=True)
    directory.mkdir(parents=True)
    rows = prompts() if order is None else [prompts()[index] for index in order]
    offsets = [0, *itertools.accumulate(map(len, rows))]
    path = directory / "calibration.safetensors"
    save_file(dict(input_ids=torch.cat(rows), offsets=torch.tensor(offsets)), str(path))
    source = SnapshotSource(snapshot)
    content = json.dumps(dict(
        schema=panel_corpus.V5_PREPARED_SCHEMA, status="passed", reasoning_effort_rows=dict(high=len(rows)),
        checkpoint=source.repo, revision=source.revision,
        tokenizer=dict(vocab_size=VOCAB, files={}), tokens=offsets[-1], sha256=panel_corpus.sha256_file(path),
        records=[dict(id=f"record-{i}", component=component, offset=offset, tokens=len(row),
                      input_ids_sha256=panel_corpus.ids_sha256(row.tolist()))
                 for i, (component, offset, row) in enumerate(zip(sorted(panel_corpus.V5_COMPONENTS), offsets, rows))]))
    (directory / "manifest.json").write_text(content)
    return hashlib.sha256(content.encode()).hexdigest()


def write_recipe(path, snapshot, output):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        pin = write_corpus(directory, snapshot)
    path.write_text(f"""adapter = "hy4_flash"
source = "{snapshot}"
codebooks = ["fitq2"]
expert_bits = 4
core_widths = []
panel_revision = "{naming.PANEL_V5_REVISION}"
panel_manifest_sha256 = "{pin}"
output = "{output}"
long_context = "full"

[numerics]
covariance = "{calibrate.K128}"
host_class = "gb10"
min_expert_rows = 64
""")
    return path


def prepare(root, snapshot, patch=None):
    """GLM-5.4's encoder stand-in with this family's records. ``patch``: a MonkeyPatch, or None in a
    process of its own."""
    glm54_tiny.prepare_fitq2(root) if patch is None else glm54_tiny.prepare_fitq2_patch(root, patch)
    set_attribute = setattr if patch is None else patch.setattr
    set_attribute(cli, "_records", READ_RECORDS)      # the CLI's own, which the borrowed stand-in replaced
    write_corpus(root, snapshot)
    small_vision(set_attribute)


def main():
    """Run or resume the small quant; ``--kill-unit`` dies as that unit seals."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--kill-unit")
    parser.add_argument("--part-bytes", required=True, type=int)
    args = parser.parse_args()
    recipe = cli.Recipe.load(args.recipe)
    prepare(args.root, recipe.source)
    hy4_flash.TABLE_PART_BYTES = args.part_bytes
    late = hy4_flash.Adapter.late_stages

    def die(self, module, context, combined):
        if context.unit == args.kill_unit:
            os._exit(137)      # like SIGKILL, after the experts and before the last core matrix
        return late(self, module, context, combined)
    hy4_flash.Adapter.late_stages = die
    cli.run(recipe, args.root, device="cpu", workers=1, witness=True, budgets=BUDGETS)


if __name__ == "__main__":
    main()
