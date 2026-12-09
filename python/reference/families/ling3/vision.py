"""Independent F32 Ling-3.2-flash vision tower (``model.visual``) and ``linear_proj`` projector.

Qwen3-VL ViT without DeepStack (HF modeling L496-850): conv3d patch embed as one linear,
bilinear-interpolated learned position table, 2-D split-half rotary, LayerNorm blocks with
per-frame full attention, merger LayerNorm only (``disable_merger_proj``) and a 2x2 merge,
then ``linear_proj`` = Linear + exact GELU + Linear (L2122-2140). Pixel rows arrive in the
processor's merge-block order, ``[patches, C * temporal * patch * patch]``.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from shape_invariant import linear
from families.hy4_common import rotate_split_half
from families.ling3.model import _tap

PREFIX = "model.visual."
PROJECTOR = ("linear_proj.0", "linear_proj.2")
LN_EPS = 1e-6


def contract(vc: dict, text_hidden: int) -> dict:
    """Exact tower + projector names -> (shape, dtype); every tensor is BF16."""
    h, inter, ch = vc["hidden_size"], vc["intermediate_size"], vc["in_channels"]
    t, p, merge = vc["temporal_patch_size"], vc["patch_size"], vc["spatial_merge_size"]
    items = {
        PREFIX + "patch_embed.proj.weight": [h, ch, t, p, p],
        PREFIX + "patch_embed.proj.bias": [h],
        PREFIX + "pos_embed.weight": [vc["num_position_embeddings"], h],
        PREFIX + "merger.norm.weight": [h],
        PREFIX + "merger.norm.bias": [h],
        PROJECTOR[0] + ".weight": [text_hidden, h * merge * merge],
        PROJECTOR[0] + ".bias": [text_hidden],
        PROJECTOR[1] + ".weight": [text_hidden, text_hidden],
        PROJECTOR[1] + ".bias": [text_hidden],
    }
    for b in range(vc["depth"]):
        q = f"{PREFIX}blocks.{b}."
        items.update({q + "norm1.weight": [h], q + "norm1.bias": [h], q + "norm2.weight": [h], q + "norm2.bias": [h],
                      q + "attn.qkv.weight": [3 * h, h], q + "attn.qkv.bias": [3 * h],
                      q + "attn.proj.weight": [h, h], q + "attn.proj.bias": [h],
                      q + "mlp.linear_fc1.weight": [inter, h], q + "mlp.linear_fc1.bias": [inter],
                      q + "mlp.linear_fc2.weight": [h, inter], q + "mlp.linear_fc2.bias": [h]})
    return {name: (shape, "BF16") for name, shape in items.items()}


def _grids(grid_thw):
    return [tuple(int(v) for v in row) for row in torch.as_tensor(grid_thw).tolist()]


def position_embeddings(table: torch.Tensor, grid_thw, merge: int) -> torch.Tensor:
    """``fast_pos_embed_interpolate``: bilinear rows of the learned square table, merge-block order."""
    side = int(table.shape[0] ** 0.5)
    out = []
    for t, h, w in _grids(grid_thw):
        hi, wi = torch.linspace(0, side - 1, h), torch.linspace(0, side - 1, w)
        hf, wf = hi.int(), wi.int()
        hc, wc = (hf + 1).clip(max=side - 1), (wf + 1).clip(max=side - 1)
        dh, dw = hi - hf, wi - wf
        corners = ((hf, wf, (1 - dh)[:, None] * (1 - dw)[None]), (hf, wc, (1 - dh)[:, None] * dw[None]),
                   (hc, wf, dh[:, None] * (1 - dw)[None]), (hc, wc, dh[:, None] * dw[None]))
        value = None
        for rows, cols, weight in corners:
            index = (rows[:, None] * side + cols[None]).flatten().to(table.device)
            term = table[index] * weight.flatten().to(table.device)[:, None]
            value = term if value is None else value + term
        value = value.repeat(t, 1).view(t, h // merge, merge, w // merge, merge, -1)
        out.append(value.permute(0, 1, 3, 2, 4, 5).flatten(0, 4))
    return torch.cat(out)


def rotary(grid_thw, head_dim: int, merge: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """2-D rotary cos/sin ``[patches, 1, head_dim]`` (row then column frequencies, split-half)."""
    dim = head_dim // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    coords = []
    for t, h, w in _grids(grid_thw):
        rows = (torch.arange(h // merge)[:, None, None, None] * merge + torch.arange(merge)[None, None, :, None])
        cols = (torch.arange(w // merge)[None, :, None, None] * merge + torch.arange(merge)[None, None, None, :])
        shape = (h // merge, w // merge, merge, merge)
        pair = torch.stack((rows.expand(shape).reshape(-1), cols.expand(shape).reshape(-1)), dim=-1)
        coords.append(pair.repeat(t, 1))
    coords = torch.cat(coords)
    table = torch.outer(torch.arange(int(coords.max()) + 1, dtype=torch.float), inv)
    emb = table[coords].flatten(1)
    emb = torch.cat((emb, emb), dim=-1).to(device)
    return emb.cos().unsqueeze(1), emb.sin().unsqueeze(1)


def _attention(x, w, q, heads, cos, sin, frames):
    rows, width = x.shape
    qkv = linear(x, w[q + "attn.qkv.weight"], w[q + "attn.qkv.bias"]).reshape(rows, 3, heads, -1)
    query, key, value = qkv.unbind(1)
    query, key = rotate_split_half(query, cos, sin), rotate_split_half(key, cos, sin)
    scale = (width // heads) ** -0.5
    out, start = [], 0
    for length in frames:
        qs, ks, vs = (t[start:start + length].transpose(0, 1) for t in (query, key, value))
        probs = ((qs @ ks.transpose(-1, -2)) * scale).softmax(-1)
        out.append((probs @ vs).transpose(0, 1).reshape(length, width))
        start += length
    return linear(torch.cat(out), w[q + "attn.proj.weight"], w[q + "attn.proj.bias"])


def block(x: torch.Tensor, w: dict, index: int, vc: dict, cos, sin, frames) -> torch.Tensor:
    """One pre-norm tower block: per-frame attention, then the tanh-GELU MLP."""
    h, q = vc["hidden_size"], f"{PREFIX}blocks.{index}."
    y = F.layer_norm(x, (h,), w[q + "norm1.weight"], w[q + "norm1.bias"], LN_EPS)
    x = x + _attention(y, w, q, vc["num_heads"], cos, sin, frames)
    y = F.layer_norm(x, (h,), w[q + "norm2.weight"], w[q + "norm2.bias"], LN_EPS)
    y = F.gelu(linear(y, w[q + "mlp.linear_fc1.weight"], w[q + "mlp.linear_fc1.bias"]), approximate="tanh")
    return x + linear(y, w[q + "mlp.linear_fc2.weight"], w[q + "mlp.linear_fc2.bias"])


def block_inputs(grid_thw, vc: dict, device):
    """(cos, sin, frames) shared by every block of one tower call."""
    cos, sin = rotary(grid_thw, vc["hidden_size"] // vc["num_heads"], vc["spatial_merge_size"], device)
    return cos, sin, [hh * ww for t, hh, ww in _grids(grid_thw) for _ in range(t)]


def merge(x: torch.Tensor, w: dict, vc: dict) -> torch.Tensor:
    """The norm-only merger: LayerNorm, then each 2x2 group of patches concatenated."""
    h = vc["hidden_size"]
    x = F.layer_norm(x, (h,), w[PREFIX + "merger.norm.weight"], w[PREFIX + "merger.norm.bias"], LN_EPS)
    return x.reshape(-1, h * vc["spatial_merge_size"] ** 2)


def encode(w: dict, pixels: torch.Tensor, grid_thw, vc: dict) -> torch.Tensor:
    """Tower output ``[patches / merge^2, hidden * merge^2]`` (after the norm-only merger)."""
    h = vc["hidden_size"]
    patch = w[PREFIX + "patch_embed.proj.weight"]
    x = _tap("vision.patch", linear(pixels.float(), patch.reshape(h, -1), w[PREFIX + "patch_embed.proj.bias"]))
    x = x + position_embeddings(w[PREFIX + "pos_embed.weight"], grid_thw, vc["spatial_merge_size"])
    cos, sin, frames = block_inputs(grid_thw, vc, x.device)
    for b in range(vc["depth"]):
        x = _tap(f"vision.block.{b}", block(x, w, b, vc, cos, sin, frames))
    return merge(x, w, vc)


def project(w: dict, features: torch.Tensor) -> torch.Tensor:
    """``linear_proj``: Linear(4608, 4096) + exact GELU + Linear(4096, 4096), with biases."""
    x = F.gelu(linear(features, w[PROJECTOR[0] + ".weight"], w[PROJECTOR[0] + ".bias"]))
    return linear(x, w[PROJECTOR[1] + ".weight"], w[PROJECTOR[1] + ".bias"])


def image_features(w: dict, pixels: torch.Tensor, grid_thw, vc: dict) -> list[torch.Tensor]:
    """Projected embeddings split per image/video (HF ``get_image_features`` with the projector)."""
    merged = project(w, encode(w, pixels, grid_thw, vc))
    sizes = [t * h * w_ // vc["spatial_merge_size"] ** 2 for t, h, w_ in _grids(grid_thw)]
    return list(merged.split(sizes))
