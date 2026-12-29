#!/usr/bin/env python3
"""Emit genuine BF16 post-`split_linear` captures (`split.2`, `split.19`, `split.37`, shape `[T, 16, 512]`,
`T >= 129`) directly from real `DAGroup-PKU/RBA-MAGI-2-NVFP4` Shard 1 (`model-00001-of-00037.safetensors`)
for Codex's `exp/magi2/tools/oracle_moe.py` single-head W4A4 CUDA oracle!

Streams ONLY the required tensors from Shard 1 via `safetensors.safe_open` (never loads the full
35 GiB shard into RAM):
- `pre_adapter.{video,audio,text}_embedder.{weight,bias}`
- `block.layers.{0,1}.*` (full boundary mm_layers 0..1 forward!)
- `block.layers.{2,19,37}.{mhc_mlp,mlp.pre_norm,mlp.split_linear}.*`
"""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from oracle_dit_layer import (
    apply_partial_rope_96_128_torch,
    bidirectional_gqa_with_sinks_torch,
    compute_fourier_rope_96_torch,
    grouped_linear_torch,
    mhc_post_torch,
    mhc_pre_factored_torch,
    swiglu7_torch,
)

TARGET_LAYERS = (2, 19, 37)


def _rms_norm_grouped(
    x_bf16: torch.Tensor,
    weight_f32: torch.Tensor,
    sizes: Tuple[int, int, int],
    eps: float = 1e-6,
) -> torch.Tensor:
    dim = x_bf16.shape[-1]
    if weight_f32.numel() == dim:
        xf = x_bf16.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (xf * inv * weight_f32.view(1, dim)).to(torch.bfloat16)
    w_chunks = weight_f32.view(3, dim)
    outs = []
    for i, c in enumerate(torch.split(x_bf16, list(sizes), dim=0)):
        if c.shape[0] == 0:
            continue
        cf = c.float()
        inv = torch.rsqrt(cf.pow(2).mean(dim=-1, keepdim=True) + eps)
        outs.append((cf * inv * w_chunks[i].view(1, dim)).to(torch.bfloat16))
    return torch.cat(outs, dim=0)


def _rms_norm_per_head_f32(
    x_bf16: torch.Tensor,  # [T, H, D]
    weight_f32: torch.Tensor,
    sizes: Tuple[int, int, int],
    eps: float = 1e-6,
) -> torch.Tensor:
    d = x_bf16.shape[-1]
    if weight_f32.numel() == d:
        xf = x_bf16.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return xf * inv * weight_f32.view(1, 1, d)
    w_chunks = weight_f32.view(3, d)
    outs = []
    for i, c in enumerate(torch.split(x_bf16, list(sizes), dim=0)):
        if c.shape[0] == 0:
            continue
        cf = c.float()
        inv = torch.rsqrt(cf.pow(2).mean(dim=-1, keepdim=True) + eps)
        outs.append(cf * inv * w_chunks[i].view(1, 1, d))
    return torch.cat(outs, dim=0)


def _sinusoidal_time_64(raw_t: torch.Tensor) -> torch.Tensor:
    pos = raw_t.float() * 1000.0
    k = torch.arange(32, dtype=torch.float32, device=raw_t.device)
    freqs = torch.exp(-math.log(10_000.0) * k / 32.0)
    ang = pos[:, None] * freqs[None, :]
    return torch.cat([ang.cos(), ang.sin()], dim=-1).to(torch.bfloat16)


def _mhc_pre_grouped(
    streams_bf16: torch.Tensor,  # [T, 4, 6144]
    proj_f32: torch.Tensor,  # [M*24, 24576]
    bias_f32: torch.Tensor,  # [24]
    sizes: Tuple[int, int, int],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if proj_f32.shape[0] == 24:
        return mhc_pre_factored_torch(streams_bf16, proj_f32, bias_f32)
    inps, hps, hrs = [], [], []
    w_chunks = proj_f32.view(3, 24, -1)
    for i, chunk in enumerate(torch.split(streams_bf16, list(sizes), dim=0)):
        if chunk.shape[0] == 0:
            continue
        inp, hp, hr = mhc_pre_factored_torch(chunk, w_chunks[i], bias_f32)
        inps.append(inp)
        hps.append(hp)
        hrs.append(hr)
    return torch.cat(inps, dim=0), torch.cat(hps, dim=0), torch.cat(hrs, dim=0)


def _run_mm_layer(
    shard1,
    layer_idx: int,
    streams_bf16: torch.Tensor,
    rope96: torch.Tensor,
    sizes: Tuple[int, int, int],
    device: str,
) -> torch.Tensor:
    p = f"block.layers.{layer_idx}"
    def load(name: str) -> torch.Tensor:
        return shard1.get_tensor(f"{p}.{name}").to(device=device)

    # 1. Attention inside 3-modality mHC
    inp, hp, hr = _mhc_pre_grouped(
        streams_bf16, load("mhc_attn.proj.weight").float(), load("mhc_attn.bias").float(), sizes
    )
    x = _rms_norm_grouped(inp, load("attention.pre_norm.weight").float(), sizes)
    g = grouped_linear_torch(x.float(), load("attention.linear_g.weight").float(), sizes)
    qkv = grouped_linear_torch(x, load("attention.linear_qkv.weight").to(torch.bfloat16), sizes)
    q, k, v = torch.split(qkv, [8192, 1024, 1024], dim=-1)
    q = _rms_norm_per_head_f32(q.view(-1, 64, 128), load("attention.q_norm.weight").float(), sizes)
    k = _rms_norm_per_head_f32(k.view(-1, 8, 128), load("attention.k_norm.weight").float(), sizes)
    q = apply_partial_rope_96_128_torch(q, rope96)
    k = apply_partial_rope_96_128_torch(k, rope96)
    v = v.view(-1, 8, 128)
    sinks = load("attention.sinks").float()
    attn = bidirectional_gqa_with_sinks_torch(q, k, v, sinks, valid_rows=streams_bf16.shape[0], online_sink=True)
    gated = (attn.float() * torch.sigmoid(g).unsqueeze(-1)).reshape(streams_bf16.shape[0], 8192).to(torch.bfloat16)
    attn_out = grouped_linear_torch(gated, load("attention.linear_proj.weight").to(torch.bfloat16), sizes)
    streams_bf16 = mhc_post_torch(streams_bf16, attn_out, hp, hr)

    # 2. Dense 3-modality SwiGLU MLP inside 3-modality mHC
    inp, hp, hr = _mhc_pre_grouped(
        streams_bf16, load("mhc_mlp.proj.weight").float(), load("mhc_mlp.bias").float(), sizes
    )
    x = _rms_norm_grouped(inp, load("mlp.pre_norm.weight").float(), sizes)
    gu = grouped_linear_torch(x, load("mlp.gate_up_proj.weight").to(torch.bfloat16), sizes)
    act = swiglu7_torch(gu)
    mlp_out = grouped_linear_torch(act, load("mlp.down_proj.weight").to(torch.bfloat16), sizes)
    return mhc_post_torch(streams_bf16, mlp_out, hp, hr)


@torch.inference_mode()
def capture_splits_from_shard1(
    rba_dir: Path,
    out_path: Path,
    num_tokens: int = 160,
    seed: int = 42,
    device: str = "cpu",
) -> Dict[str, Tuple[int, ...]]:
    """Generates genuine BF16 `split.2`, `split.19`, `split.37` `[T, 16, 512]` captures from
    real Shard 1 weights (`T >= 129`, video+audio+text rows) and writes them to `out_path`."""
    if num_tokens < 129:
        raise ValueError(f"num_tokens must be >= 129 for oracle_moe.py, got {num_tokens}")
    shard1_path = rba_dir / "model-00001-of-00037.safetensors"
    if not shard1_path.exists():
        raise FileNotFoundError(f"Shard 1 not found: {shard1_path}")

    n_video = num_tokens - 32
    n_audio = 16
    n_text = 16
    sizes = (n_video, n_audio, n_text)

    gen = torch.Generator(device="cpu").manual_seed(seed)
    x_vid = torch.randn(n_video, 48, generator=gen, dtype=torch.float32).to(device)
    x_aud = torch.randn(n_audio, 64, generator=gen, dtype=torch.float32).to(device)
    x_txt = torch.randn(n_text, 5120, generator=gen, dtype=torch.float32).to(device) * 0.5

    # Build simple valid 4-axis coords matching generated video + audio + text
    coords = torch.zeros(num_tokens, 10, dtype=torch.float32, device=device)
    for i in range(n_video):
        coords[i] = torch.tensor([0.0, float(i // 32), float((i // 8) % 4), float(i % 8), 4.0, 4.0, 8.0, 4.0, 4.0, 8.0])
    for i in range(n_audio):
        coords[n_video + i] = torch.tensor([1.0, float(i) * 0.25, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    for i in range(n_text):
        coords[n_video + n_audio + i] = torch.tensor([float(2 + i), 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    rope96 = compute_fourier_rope_96_torch(coords)

    raw_t = torch.cat([
        torch.full((n_video,), 0.875, device=device),
        torch.full((n_audio,), 0.75, device=device),
        torch.zeros((n_text,), device=device),
    ])

    captures: Dict[str, torch.Tensor] = {}
    with safe_open(str(shard1_path), framework="pt", device="cpu") as f:
        # 1. Exact PreAdapter + time feature overwrite
        h_v = F.linear(x_vid, f.get_tensor("pre_adapter.video_embedder.weight").to(device).float(),
                       f.get_tensor("pre_adapter.video_embedder.bias").to(device).float()).to(torch.bfloat16)
        h_a = F.linear(x_aud, f.get_tensor("pre_adapter.audio_embedder.weight").to(device).float(),
                       f.get_tensor("pre_adapter.audio_embedder.bias").to(device).float()).to(torch.bfloat16)
        h_t = F.linear(x_txt, f.get_tensor("pre_adapter.text_embedder.weight").to(device).float(),
                       f.get_tensor("pre_adapter.text_embedder.bias").to(device).float()).to(torch.bfloat16)
        hidden = torch.cat([h_v, h_a, h_t], dim=0)
        hidden[:, :64] = _sinusoidal_time_64(raw_t)
        streams = hidden.view(num_tokens, 4, 6144).contiguous()

        # 2. Exact boundary mm_layers 0 and 1 (real Shard 1 weights!)
        streams = _run_mm_layer(f, 0, streams, rope96, sizes, device)
        streams = _run_mm_layer(f, 1, streams, rope96, sizes, device)

        # 3. Extract post-split BF16 [T, 16, 512] for layers 2, 19, 37 using each layer's real
        #    mhc_mlp, 3-modality mlp.pre_norm, and mlp.split_linear weights!
        for layer in TARGET_LAYERS:
            p = f"block.layers.{layer}"
            inp, _, _ = _mhc_pre_grouped(
                streams,
                f.get_tensor(f"{p}.mhc_mlp.proj.weight").to(device).float(),
                f.get_tensor(f"{p}.mhc_mlp.bias").to(device).float(),
                sizes,
            )
            normed = _rms_norm_grouped(
                inp, f.get_tensor(f"{p}.mlp.pre_norm.weight").to(device).float(), sizes
            )
            split_w = f.get_tensor(f"{p}.mlp.split_linear.weight").to(device).to(torch.bfloat16)
            split = F.linear(normed, split_w).view(num_tokens, 16, 512).to(torch.bfloat16).contiguous()
            captures[f"split.{layer}"] = split.cpu()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(captures, str(out_path))
    return {k: tuple(v.shape) for k, v in captures.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture real Shard-1 BF16 split.{2,19,37} activations for oracle_moe.py")
    ap.add_argument("--rba", type=Path, required=True, help="Path to RBA-MAGI-2-NVFP4 snapshot dir")
    ap.add_argument("--out", type=Path, required=True, help="Output .safetensors path")
    ap.add_argument("--rows", type=int, default=160, help="Number of rows T (>= 129)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    shapes = capture_splits_from_shard1(args.rba, args.out, num_tokens=args.rows, seed=args.seed, device=args.device)
    sha = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    print(f"wrote {args.out} (sha256={sha}...) shapes={shapes}")


if __name__ == "__main__":
    main()
