"""A seeded random tiny GLM-5.4 (``glm_loop``) snapshot with the real config schema for MCQ CPU tests.

Six physical decoder layers -> eight logical layers:
- Prelude (2): ``layer-00`` (dense, full indexer), ``layer-01`` (sparse, shared indexer)
- Loop (2, 2 cycles): ``layer-02`` (sparse, full indexer), ``layer-03`` (sparse, shared indexer)
- Coda (2): ``layer-04`` (sparse, full indexer), ``layer-05`` (sparse, shared indexer)
- Bundled MTP drafter: ``layer-06`` (sparse, full indexer)
Plus ``loop_region_gate_1_{0,1}.{weight,bias}`` and a 2-block ``GlmLoopVisionModel`` tower.
Every weight, norm, bias, router bias, and damp gate is seeded random (never ``zeros``).
"""
from __future__ import annotations

import argparse
import hashlib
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
from mcq.adapters import glm54

PREFIX = glm54.PREFIX
LAYERS = 6
PRELUDE = 2
LOOP_LAYERS = 2
CODA = 2
EXPERTS = 16
WIDTH = 128
INTERMEDIATE = 256
MOE_INTERMEDIATE = 128
VOCAB = 128
INDEX_TOPK = 8
LOOP_SWA_WINDOW = 6

# Mix of prompts both longer than (20, 14, 11 > 8) and shorter than (6 <= 8) index_topk & SWA window.
PROMPTS = [20, 6, 14, 11]
HELDOUT = [36, 10, 18]

PANEL = "e3ac6ee6126f469e37ddf879a6cb2dccc10c6c99"
BUDGETS = dict(mem_available=64 << 30, container_remaining=None, disk_free=1 << 40)
MANIFEST = dict(
    dataset=dict(
        repo_id="wrldsuksgo2mars/agentic-quant-panel-v3",
        revision=PANEL,
        sha256sums_sha256="c504793259a6ea0e323e6e4e95d347ecd585d79dc80f67529b4c4b325ea05a7f",
    ),
    components=dict(agentic=dict(count=len(PROMPTS), tokens=sum(PROMPTS))),
)

VISION = dict(
    model_type="glm_loop_vision",
    depth=2,
    hidden_size=128,
    intermediate_size=256,
    num_heads=4,
    out_hidden_size=128,
    projection_intermediate_size=256,
    patch_size=2,
    image_size=8,
    in_channels=3,
    spatial_merge_size=2,
    temporal_patch_size=2,
    attention_bias=True,
    hidden_act="silu",
    rms_norm_eps=1e-5,
    attention_dropout=0.0,
    initializer_range=0.02,
)


def text_config(*, all_dense: bool = False, has_mtp: bool = True) -> dict:
    mlp_types = ["dense"] * LAYERS if all_dense else ["dense", "sparse", "sparse", "sparse", "sparse", "sparse"]
    return dict(
        model_type="glm_loop_text",
        attention_bias=False,
        attention_dropout=0.0,
        dtype="bfloat16",
        eos_token_id=[120, 121, 122],
        first_k_dense_replace=LAYERS if all_dense else 1,
        hidden_act="silu",
        hidden_size=WIDTH,
        index_head_dim=128,
        index_n_heads=2,
        index_share_for_mtp_iteration=True,
        index_topk=INDEX_TOPK,
        indexer_rope_interleave=True,
        indexer_types=["full", "shared", "full", "shared", "full", "shared"],
        intermediate_size=INTERMEDIATE,
        kv_lora_rank=128,
        layer_types=["indexed_attention"] * LAYERS,
        loop_coda_layers=CODA,
        loop_cycles=2,
        loop_layers=LOOP_LAYERS,
        loop_prelude_layers=PRELUDE,
        loop_swa_window=LOOP_SWA_WINDOW,
        max_position_embeddings=4096,
        mlp_layer_types=mlp_types,
        moe_intermediate_size=MOE_INTERMEDIATE,
        moe_router_dtype="float32",
        n_group=1,
        n_routed_experts=EXPERTS,
        n_shared_experts=1,
        norm_topk_prob=True,
        num_attention_heads=2,
        num_experts_per_tok=8,
        num_hidden_layers=LAYERS,
        num_key_value_heads=2,
        num_nextn_predict_layers=1 if has_mtp else 0,
        pad_token_id=120,
        q_lora_rank=128,
        qk_head_dim=128,
        qk_nope_head_dim=64,
        qk_rope_head_dim=64,
        rms_norm_eps=1e-5,
        rope_interleave=True,
        rope_parameters=dict(
            mrope_section=[8, 12, 12],
            partial_rotary_factor=1.0,
            rope_theta=8000000,
            rope_type="default",
        ),
        routed_scaling_factor=2.5,
        scoring_func="sigmoid",
        tie_word_embeddings=False,
        topk_group=1,
        topk_method="noaux_tc",
        v_head_dim=64,
        vocab_size=VOCAB,
    )


def snapshot_path(directory, name: str = "glm54-tiny") -> Path:
    return Path(directory) / f"hub/models--test--{name}/snapshots/0123456789abcdef0123456789abcdef01234567"


_SNAPSHOT_CACHE_DIR = None
_SNAPSHOT_CACHE = {}


def _seeded_tensor(name: str, shape: tuple[int, ...], dtype: str, gen: torch.Generator) -> torch.Tensor:
    if dtype == "F32":
        return (torch.randn(shape, generator=gen) * 0.1).to(torch.float32)
    if name.endswith(".bias") and "loop_region_gate_" in name:
        return (torch.randn(shape, generator=gen) * 0.4 + 0.1).to(torch.bfloat16)
    if name.endswith("layernorm.weight") or name.endswith("norm.weight") or name.endswith("norm1.weight") \
            or name.endswith("norm2.weight") or name.endswith("enorm.weight") or name.endswith("hnorm.weight"):
        return (1.0 + torch.randn(shape, generator=gen) * 0.05).to(torch.bfloat16)
    if name == glm54.EMBEDDING:
        return (torch.randn(shape, generator=gen) * 0.5).to(torch.bfloat16)
    if len(shape) >= 2:
        scale = 0.08 if "eh_proj" in name or "loop_region_gate_" in name else 0.1
        return ((torch.rand(shape, generator=gen) * 2.0 - 1.0) * scale).to(torch.bfloat16)
    return (torch.randn(shape, generator=gen) * 0.1).to(torch.bfloat16)


def write_snapshot(root: Path, *, seed: int = 23, all_dense: bool = False, has_mtp: bool = True) -> Path:
    global _SNAPSHOT_CACHE_DIR
    cache_key = (seed, all_dense, has_mtp)
    cached = _SNAPSHOT_CACHE.get(cache_key)
    if cached is not None and cached.is_dir():
        root.mkdir(parents=True, exist_ok=True)
        for src in cached.iterdir():
            shutil.copyfile(src, root / src.name)
        return root

    root.mkdir(parents=True, exist_ok=True)
    text = text_config(all_dense=all_dense, has_mtp=has_mtp)
    document = dict(
        model_type="glm_loop",
        architectures=["GlmLoopForConditionalGeneration"],
        eos_token_id=[120, 121, 122],
        image_start_token_id=123,
        image_end_token_id=124,
        image_token_id=125,
        video_start_token_id=126,
        video_end_token_id=127,
        video_token_id=125,
        tie_word_embeddings=False,
        text_config=text,
        vision_config=VISION,
    )
    (root / "config.json").write_text(json.dumps(document, indent=2))
    for asset in glm54.ASSETS:
        (root / asset).write_text(json.dumps(dict(asset=asset)))

    contract = dict(glm54.outer_tensor_contract(text))
    for index in range(LAYERS):
        contract.update(glm54.layer_tensor_contract(text, index, is_mtp=False))
    if has_mtp:
        contract.update(glm54.layer_tensor_contract(text, LAYERS, is_mtp=True))
    contract.update(glm54.vision_tensor_contract(VISION))

    gen = torch.Generator().manual_seed(seed)
    tensors = {
        name: _seeded_tensor(name, shape, dtype, gen).contiguous()
        for name, (shape, dtype) in sorted(contract.items())
    }
    names = sorted(tensors)
    shards = {
        "model-00001-of-00002.safetensors": names[::2],
        "model-00002-of-00002.safetensors": names[1::2],
    }
    for shard, members in shards.items():
        save_file({name: tensors[name] for name in members}, str(root / shard))
    (root / "model.safetensors.index.json").write_text(
        json.dumps(
            dict(
                metadata=dict(total_size=sum(t.numel() * t.element_size() for t in tensors.values())),
                weight_map={name: shard for shard, members in shards.items() for name in members},
            )
        )
    )
    if _SNAPSHOT_CACHE_DIR is None:
        _SNAPSHOT_CACHE_DIR = tempfile.TemporaryDirectory(prefix="mcq-glm54-tiny-cache-")
    slot = Path(_SNAPSHOT_CACHE_DIR.name) / f"snap-{len(_SNAPSHOT_CACHE)}"
    slot.mkdir(parents=True)
    for src in root.iterdir():
        shutil.copyfile(src, slot / src.name)
    _SNAPSHOT_CACHE[cache_key] = slot
    return root


def prompts(counts=PROMPTS, seed: int = 7) -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return [torch.randint(0, VOCAB, (count,), generator=gen) for count in counts]


def records(root, recipe, split):
    rows = prompts() if split == "calibration" else prompts(HELDOUT, seed=13)
    return [dict(id=f"{split}-{i}", input_ids=row.tolist()) for i, row in enumerate(rows)], MANIFEST


REAL_FITQ2 = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq2")


def fake_fitq2_encode(weight, H_data, code, *, seed=787, sigma_reg=0.025, device=None, keep=None, sign_in_key=None, **_):
    """Deterministic FITQ 2.0 record depending on weight, Hessian diagonal, and code."""
    real = REAL_FITQ2
    n, k = weight.shape
    w = weight.float().cpu()
    h_diag = H_data["H"].diagonal().float().cpu()
    digest = hashlib.sha256(w.numpy().tobytes() + h_diag.numpy().tobytes() + code.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    s_row = np.maximum(w.abs().mean(dim=1).numpy(), 1e-3).astype("<f4")
    out_signs = real.pack_signs(np.where(w.sum(dim=1).numpy() < 0, -1.0, 1.0))
    sign_in = real.pack_signs(real.derive_sign_in(sign_in_key, k, seed=seed))
    words = real.V2_CODES[code]["words"]
    streams = None if code == "plain8" else rng.integers(0, 2 ** 32, (k // 16, n // 16, words), dtype=np.uint32)
    q = rng.integers(0, 256, (n, k), dtype=np.uint8) if code == "plain8" else None
    record = real.LinearRecord(
        code, (n, k), s_row, sign_in, out_signs, streams=streams, q=q, unit=real.unit_value(code), effort="stand-in"
    )
    metrics = dict(
        quantizer_path="hessian_ldlq",
        hessian_metric_status="ok",
        hessian_sample_count=int(H_data["count"]),
        hessian_transform_compute_dtype="torch.float64",
        hessian_weighted_relative_error=1e-4 / real.V2_CODES[code]["bits"],
    )
    return record, metrics


def fake_fitq2_encode_many(specs, *, device=None, max_batch=None, **_):
    return [
        fake_fitq2_encode(spec["weight"], spec["H_data"], spec["code"], seed=spec["seed"], sign_in_key=spec["sign_in_key"])
        for spec in specs
    ]


def prepare_fitq2(root: Path):
    """Install fast deterministic FITQ 2.0 encoder stub, corpus stand-in, and commit pin."""
    from mcq import cli, encode, probe, reply_ref

    real = fork.fork_module
    stub = SimpleNamespace(
        encode_projection=fake_fitq2_encode,
        encode_projections=fake_fitq2_encode_many,
        reconstruct_rotated=REAL_FITQ2.reconstruct_rotated,
    )
    fork.fork_module = lambda name: stub if name == "exllamav3.modules.quant.exl3_lib.fitq2" else real(name)
    cli._records = records
    reply_ref.producer_commit = lambda commit=None: commit or "0" * 40
    probe.ROUNDS = 1
    probe.EXPERT_ROUNDS = 1
    for bits in list(encode.ERROR_BARS):
        encode.ERROR_BARS[bits] = 1e9
    (Path(root) / "corpus").mkdir(parents=True, exist_ok=True)
    (Path(root) / "corpus/manifest.json").write_text(json.dumps(MANIFEST, sort_keys=True))


def prepare_fitq2_patch(root: Path, patch):
    """MonkeyPatch-safe setup that restores ``encode.ERROR_BARS`` after each test."""
    from mcq import cli, encode, probe, reply_ref

    real = fork.fork_module
    stub = SimpleNamespace(
        encode_projection=fake_fitq2_encode,
        encode_projections=fake_fitq2_encode_many,
        reconstruct_rotated=REAL_FITQ2.reconstruct_rotated,
    )
    patch.setattr(fork, "fork_module", lambda name: stub if name == "exllamav3.modules.quant.exl3_lib.fitq2" else real(name))
    patch.setattr(cli, "_records", records)
    patch.setattr(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
    patch.setattr(probe, "ROUNDS", 1)
    patch.setattr(probe, "EXPERT_ROUNDS", 1)
    for bits in list(encode.ERROR_BARS):
        patch.setitem(encode.ERROR_BARS, bits, 1e9)
    (Path(root) / "corpus").mkdir(parents=True, exist_ok=True)
    (Path(root) / "corpus/manifest.json").write_text(json.dumps(MANIFEST, sort_keys=True))


def write_fitq2_recipe(path: Path, snapshot: Path, output: Path, *, core_code: str = "fq6", expert_bits: int = 4,
                       minimum: int = 32, width_map: Path | None = None,
                       expert_widths: list | None = None, expert_target: list | int | float | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        'adapter = "glm54"',
        f'source = "{snapshot}"',
        'codebooks = ["fitq2"]',
        "core_widths = []",
        f'panel_revision = "{PANEL}"',
        f'output = "{output}"',
    ]
    if width_map is not None:
        lines.append(f'width_map = "{width_map}"')
    else:
        lines.append(f"expert_bits = {expert_bits}")
        lines.append(f'core_code = "{core_code}"')
        if expert_widths is not None:
            lines.append(f"expert_widths = {json.dumps(expert_widths)}")
        if expert_target is not None:
            lines.append(f"expert_target = {json.dumps(expert_target)}")
    lines.extend([
        "",
        "[numerics]",
        'covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"',
        'host_class = "gb10"',
        f"min_expert_rows = {minimum}",
        "",
    ])
    path.write_text("\n".join(lines))
    return path


def main():
    """Subprocess driver for kill-and-resume tests (``os._exit(137)`` mid-unit, post-seal, or between packages)."""
    from mcq import cli, fitq2

    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--kill-unit")
    parser.add_argument("--kill-groups", type=int)
    parser.add_argument("--kill-before-on-sealed")
    parser.add_argument("--kill-between-pkg-experts")
    parser.add_argument("--kill-between-pkg-seal")
    parser.add_argument("--output-sum-cap", type=int)
    args = parser.parse_args()
    prepare_fitq2(args.root)
    if args.output_sum_cap is not None:
        glm54.OUTPUT_SUM_CAP_BYTES = args.output_sum_cap
    recipe = cli.Recipe.load(args.recipe)

    if args.kill_before_on_sealed:
        orig_on_sealed = glm54.Adapter.on_sealed

        def kill_on_sealed(self, unit, context):
            if unit == args.kill_before_on_sealed:
                os._exit(137)
            return orig_on_sealed(self, unit, context)

        glm54.Adapter.on_sealed = kill_on_sealed

    if args.kill_between_pkg_experts:
        orig_experts = fitq2.Writer.experts
        seen_dirs: set[str] = set()

        def kill_between_experts(self, unit, group, packed, metrics):
            orig_experts(self, unit, group, packed, metrics)
            if unit == args.kill_between_pkg_experts:
                seen_dirs.add(self.directory)
                # Exit strictly after Package A wrote its group and BEFORE Package B writes the same group!
                if len(seen_dirs) == 1:
                    os._exit(137)

        fitq2.Writer.experts = kill_between_experts

    if args.kill_between_pkg_seal:
        orig_seal = fitq2.Writer.seal
        seen_seal_dirs: set[str] = set()

        def kill_between_seal(self, unit):
            orig_seal(self, unit)
            if unit == args.kill_between_pkg_seal:
                seen_seal_dirs.add(self.directory)
                # Exit strictly after Package A sealed this unit and BEFORE Package B seals it!
                if len(seen_seal_dirs) == 1:
                    os._exit(137)

        fitq2.Writer.seal = kill_between_seal

    def die(unit, done):
        if (unit, done) == (args.kill_unit, args.kill_groups):
            os._exit(137)

    cli.run(recipe, args.root, device="cpu", workers=args.workers, witness=True, budgets=BUDGETS, hooks=dict(group=die))


if __name__ == "__main__":
    main()
