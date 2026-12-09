"""Independent IEEE-F32 reference for inclusionAI/Ling-3.2-flash: text decoder, MTP layer and M-RoPE.

Zero engine imports, no upstream code imported or run. Arithmetic and line references are in
``sources.SEMANTICS``; the two open numerical questions are explicit switches:
``numerics`` (``sources.Numerics``: D2 and the L1b-1..L1b-10 questions of the attention audit, each
defaulting to the upstream modeling code with a file:line citation) and the media position ``mode``
(D3, ``sources.POSITION_MODES``, frozen as ``sources.POSITION_MODE``); the defaults are frozen by L1b (#514).

Weights: FP8 E4M3 tensors carry 128x128 FP32 ``weight_scale_inv`` blocks and are dequantized to
F32 here; BF16 and F32 tensors are used as stored. Which form a tensor has is read from the
safetensors header; ``tensor_contract`` states the release's exact inventory.

Layouts: hidden states are ``[T, hidden]``; KDA tensors ``[T, heads, 128]``; recurrent KDA state
``[heads, key 128, value 128]``; positions ``[3, T]`` (T, H, W axes) or ``[T]`` for text.
"""
from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
import os
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from shape_invariant import ROWS, linear
from b12x.sequence._shared.kda_math import kda_beta, kda_log_decay, l2_normalize
from families.hy4_common import (
    Checkpoint as _BaseCheckpoint,
    configure_f32,
    native_routes,
    inverse_rms,
    norm,
    rotate,
    rotate_split_half,
    rotate_tail,
    routing_scores,
    tiled_sink_attention,
)
from families.ling3.sources import NUMERICS_DOC, POSITION_MODES, Numerics

DEFAULT_NUMERICS = Numerics()

OUTER_NAMES = ("model.word_embeddings.weight", "model.norm.weight", "lm_head.weight")
MTP_NAMES = ("enorm.weight", "hnorm.weight", "eh_proj.weight", "final_layernorm.weight")
BLOCK = 128
KDA_CHUNK = 64
_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1}
_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn}


@dataclass(frozen=True)
class Config:
    """``text_config`` fields as attributes; ``vision`` and ``top`` keep the other sections."""
    raw: dict
    vision: dict
    top: dict

    @classmethod
    def parse(cls, top: dict) -> "Config":
        text = dict(top.get("text_config") or {})
        vision = dict(top.get("vision_config") or {})
        defaults = {"hidden_act": "silu", "use_qkv_bias": False, "use_bias": False, "num_shared_experts": 1,
                    "rope_interleave": True, "rope_scaling": None, "num_nextn_predict_layers": 0}
        for key, value in defaults.items():
            text.setdefault(key, value)
        mrope = list(text.get("mrope_section") or [])
        layers = int(text["num_hidden_layers"])
        if (top.get("model_type") != "bailing_moe_v3_vl" or text.get("model_type") != "bailing_hybrid"
                or top.get("tie_word_embeddings") or text.get("tie_word_embeddings")
                or text["hidden_act"] != "silu" or text["use_qkv_bias"] or text["use_bias"]
                or not text["rope_interleave"] or text["rope_scaling"] is not None
                or not text.get("no_kda_lora") or text.get("use_kda_lora") or not text.get("kda_safe_gate")
                or text.get("gated_attention_proj_granularity_type") != "head_wise"
                or text.get("score_function") != "sigmoid" or text.get("router_dtype") != "fp32"
                or not text.get("moe_router_enable_expert_bias") or not text.get("norm_topk_prob")
                or text.get("num_kv_heads_for_linear_attn", 0) != 0 or text.get("group_norm_size", 1) != 1
                or text.get("use_nGPT") or text.get("value_norm") or text.get("up_proj_norm")
                or text.get("scale_router_input") or text.get("use_mla_nope")
                or text["num_experts"] % text["n_group"] or text["topk_group"] > text["n_group"]
                or len(mrope) != 3 or mrope[1] != mrope[2] or 2 * sum(mrope) != text["qk_rope_head_dim"]
                or len(text.get("expert_swiglu_limit_list", [])) != layers
                or len(text.get("share_expert_swiglu_limit_list", [])) != layers
                or text["num_key_value_heads"] != text["num_attention_heads"]
                or not -5.0 <= float(text["kda_lower_bound"]) < 0.0):
            raise ValueError("unsupported Ling-3.2-flash config")
        quant = top.get("quantization_config") or {}
        if (quant.get("quant_method") != "fp8" or quant.get("fmt") != "e4m3"
                or quant.get("weight_block_size") != [BLOCK, BLOCK]
                or quant.get("activation_scheme", "dynamic") != "dynamic"):
            raise ValueError("unsupported Ling-3.2-flash quantization config")
        if (vision.get("model_type") != "qwen3_moe_vit" or not vision.get("disable_merger_proj")
                or vision.get("deepstack_visual_indexes") or vision.get("hidden_act") != "gelu_pytorch_tanh"):
            raise ValueError("unsupported Ling-3.2-flash vision config")
        return cls(text, vision, dict(top))

    def __getattr__(self, name):
        try:
            return self.raw[name]
        except KeyError as error:
            raise AttributeError(name) from error

    @property
    def mtp_index(self) -> int:
        return self.num_hidden_layers

    @property
    def qk_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    def is_mla(self, index: int) -> bool:
        """The HF decoder rule (modeling L1368-1373); the MTP layer is gated MLA too."""
        group = self.layer_group_size
        return (index >= self.num_hidden_layers or (index + 1) % group == 0
                or index >= self.num_hidden_layers // group * group)

    def is_moe(self, index: int) -> bool:
        return index >= self.first_k_dense_replace

    def swiglu_limits(self, index: int, mode: str) -> tuple[float | None, float | None]:
        """(routed, shared) limits for one layer; vLLM's rule: 0, None or out of range means no clamp."""
        modes = NUMERICS_DOC["swiglu_limit"][1]
        if mode not in modes:
            raise ValueError(f"unknown SwiGLU limit mode {mode!r}; expected one of {modes}")
        if mode == "none":
            return None, None

        def pick(values):
            value = values[index] if 0 <= index < len(values) else None
            return float(value) if value else None
        return pick(self.expert_swiglu_limit_list), pick(self.share_expert_swiglu_limit_list)

    def fp8_module(self, module: str) -> bool:
        """``quantization_config``: every Linear is FP8 except ``modules_to_not_convert``.

        The list names the routers of layers 4-71 only; the release also keeps the MTP router and
        the MTP ``eh_proj`` in BF16 without a scale (index: no ``weight_scale_inv`` for either)."""
        skip = self.top["quantization_config"]["modules_to_not_convert"]
        if module.endswith((".eh_proj", ".mlp.gate")):
            return False
        return not any(module == entry or module.startswith(entry + ".") for entry in skip)


def _fp8(add, c: Config, module: str, out_features: int, in_features: int) -> None:
    if c.fp8_module(module):
        add(module + ".weight", out_features, in_features, dtype="F8_E4M3")
        add(module + ".weight_scale_inv", -(-out_features // BLOCK), -(-in_features // BLOCK), dtype="F32")
    else:
        add(module + ".weight", out_features, in_features)


def _mla_contract(add, c: Config, p: str) -> None:
    h, heads = c.hidden_size, c.num_attention_heads
    _fp8(add, c, p + "attention.q_a_proj", c.q_lora_rank, h)
    add(p + "attention.q_a_layernorm.weight", c.q_lora_rank)
    _fp8(add, c, p + "attention.q_b_proj", heads * c.qk_head_dim, c.q_lora_rank)
    _fp8(add, c, p + "attention.kv_a_proj_with_mqa", c.kv_lora_rank + c.qk_rope_head_dim, h)
    add(p + "attention.kv_a_layernorm.weight", c.kv_lora_rank)
    _fp8(add, c, p + "attention.kv_b_proj", heads * (c.qk_nope_head_dim + c.v_head_dim), c.kv_lora_rank)
    _fp8(add, c, p + "attention.g_proj", heads, h)
    _fp8(add, c, p + "attention.dense", h, heads * c.v_head_dim)


def _kda_contract(add, c: Config, p: str) -> None:
    h, width = c.hidden_size, c.num_attention_heads * c.head_dim
    for name in ("q_proj", "k_proj", "v_proj", "f_proj", "g_proj"):
        _fp8(add, c, p + "attention." + name, width, h)
    for name in ("q_conv1d", "k_conv1d", "v_conv1d"):
        add(p + f"attention.{name}.weight", width, 1, c.short_conv_kernel_size)
    add(p + "attention.A_log", c.num_attention_heads, dtype="F32")
    add(p + "attention.dt_bias", width, dtype="F32")
    _fp8(add, c, p + "attention.b_proj", c.num_attention_heads, h)
    add(p + "attention.o_norm.weight", c.head_dim)
    _fp8(add, c, p + "attention.o_proj", h, width)


def _mlp_contract(add, c: Config, p: str, inter: int) -> None:
    _fp8(add, c, p + "gate_proj", inter, c.hidden_size)
    _fp8(add, c, p + "up_proj", inter, c.hidden_size)
    _fp8(add, c, p + "down_proj", c.hidden_size, inter)


def tensor_contract(c: Config, index: int | None = None, *, include_experts: bool = True) -> dict:
    """Exact names -> (shape, storage dtype): outer tensors (``index=None``) or one layer (72 = MTP)."""
    items: dict[str, tuple[list[int], str]] = {}

    def add(name, *shape, dtype="BF16"):
        items[name] = (list(shape), dtype)

    h = c.hidden_size
    if index is None:
        add(OUTER_NAMES[0], c.vocab_size, h)
        add(OUTER_NAMES[1], h)
        add(OUTER_NAMES[2], c.vocab_size, h)
        return items
    if not 0 <= index <= c.mtp_index:
        raise ValueError(f"layer {index} outside 0..{c.mtp_index}")
    p = f"model.layers.{index}."
    add(p + "input_layernorm.weight", h)
    add(p + "post_attention_layernorm.weight", h)
    if index == c.mtp_index:
        for name in ("enorm", "hnorm", "final_layernorm"):
            add(p + name + ".weight", h)
        _fp8(add, c, p + "eh_proj", h, 2 * h)
    (_mla_contract if c.is_mla(index) else _kda_contract)(add, c, p)
    if not c.is_moe(index):
        _mlp_contract(add, c, p + "mlp.", c.intermediate_size)
        return items
    _fp8(add, c, p + "mlp.gate", c.num_experts, h)
    add(p + "mlp.gate.expert_bias", c.num_experts, dtype="F32")
    _mlp_contract(add, c, p + "mlp.shared_experts.", c.moe_shared_expert_intermediate_size * c.num_shared_experts)
    if include_experts:
        for e in range(c.num_experts):
            _mlp_contract(add, c, p + f"mlp.experts.{e}.", c.moe_intermediate_size)
    return items


def contract_bytes(contract: dict) -> int:
    return sum(math.prod(shape) * _BYTES[dtype] for shape, dtype in contract.values())


def dequant_fp8(weight: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """F32 value of a 128x128 block-scaled FP8 matrix (partial edge blocks included)."""
    rows, cols = weight.shape
    blocks = (-(-rows // BLOCK), -(-cols // BLOCK))
    if tuple(scale_inv.shape) != blocks:
        raise ValueError(f"FP8 block scale shape {tuple(scale_inv.shape)} differs from {blocks}")
    scale = scale_inv.float().repeat_interleave(BLOCK, 0)[:rows].repeat_interleave(BLOCK, 1)[:, :cols]
    value = weight.float() * scale
    if not torch.isfinite(value).all():
        raise ValueError("non-finite FP8 block dequantization")
    return value


class FP8ExpertStore:
    """One layer's routed experts kept in FP8 (about 8 GB) and dequantized to F32 one expert at a time."""

    def __init__(self, gate, up, down, gate_scale, up_scale, down_scale):
        self.parts = ((gate, gate_scale), (up, up_scale), (down, down_scale))

    def get(self, expert: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return tuple(dequant_fp8(w[expert].to(device), s[expert].to(device)) for w, s in self.parts)


class DictExpertStore:
    """F32 expert matrices from a name -> tensor map (tests and extracted modules)."""

    def __init__(self, weights: dict, prefix: str = "mlp.experts."):
        self.weights, self.prefix = weights, prefix

    def get(self, expert: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        p = f"{self.prefix}{expert}."
        return tuple(self.weights[p + n + ".weight"].to(device, torch.float32)
                     for n in ("gate_proj", "up_proj", "down_proj"))


class Checkpoint(_BaseCheckpoint):
    """Header-checked pread reader that also reads FP8 E4M3 tensors and dequantizes block-scaled linears."""

    def check(self, contract):
        for name, (shape, dtype) in contract.items():
            d = self.descriptor(name)
            first, last = d["data_offsets"]
            if (d["shape"] != shape or d["dtype"] != dtype or first < 0
                    or last - first != math.prod(shape) * _BYTES[dtype]):
                raise ValueError(f"wrong Ling tensor shape, dtype or extent: {name}: {d}")

    def read_tensor(self, name):
        d = self.descriptor(name)
        shard = self.index[name]
        first, last = d["data_offsets"]
        tensor = torch.empty(d["shape"], dtype=_DTYPES[d["dtype"]])
        view = memoryview(tensor.view(torch.uint8).numpy().reshape(-1))
        base, size, done = self.header_offsets[shard] + first, last - first, 0
        tick = time.monotonic()
        descriptor = os.open(self.snapshot / shard, os.O_RDONLY)
        try:
            while done < size:
                chunk = os.pread(descriptor, min(16 * 2**20, size - done), base + done)
                if not chunk:
                    raise ValueError(f"short read on {name}")
                view[done:done + len(chunk)] = chunk
                done += len(chunk)
        finally:
            os.close(descriptor)
        self.read_bytes += size
        self.read_seconds += time.monotonic() - tick
        return tensor

    def weight(self, name: str) -> torch.Tensor:
        """F32 value of a stored tensor; FP8 ``*.weight`` is multiplied by its block scale."""
        value = self.read_tensor(name)
        if value.dtype == torch.float8_e4m3fn:
            scale = self.read_tensor(name.removesuffix("weight") + "weight_scale_inv")
            return dequant_fp8(value.to(self.device), scale.to(self.device))
        return value.to(self.device, torch.float32)

    def layer(self, c: Config, index: int, *, experts_on_device: bool = True) -> dict:
        """One layer's tensors keyed without ``model.layers.N.``: F32 values plus ``experts`` (MoE)."""
        prefix = f"model.layers.{index}."
        result = {}
        for name in tensor_contract(c, index, include_experts=False):
            if not name.endswith("weight_scale_inv"):
                result[name.removeprefix(prefix)] = self.weight(name)
        if c.is_moe(index):
            device = self.device if experts_on_device else torch.device("cpu")
            result["experts"] = self.packed_experts(c, prefix, device)
        return result

    def packed_experts(self, c: Config, prefix: str, device) -> FP8ExpertStore:
        """Stack the layer's FP8 experts and scales, one expert copied at a time (no second full copy)."""
        parts = []
        for name in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight", "weight_scale_inv"):
                packed = None
                for e in range(c.num_experts):
                    value = self.read_tensor(f"{prefix}mlp.experts.{e}.{name}.{suffix}")
                    if packed is None:
                        packed = torch.empty((c.num_experts, *value.shape), dtype=value.dtype, device=device)
                    packed[e].copy_(value)
                parts.append(packed)
        gate, gate_scale, up, up_scale, down, down_scale = parts
        return FP8ExpertStore(gate, up, down, gate_scale, up_scale, down_scale)


# --- positions and rotary -------------------------------------------------------------------------

def text_positions(length: int, start: int = 0, device=None) -> torch.Tensor:
    return torch.arange(start, start + length, device=device, dtype=torch.long).expand(3, -1)


def _runs(token_types):
    """(type, start, stop) runs of equal token types (0 text, 1 image, 2 video)."""
    out, start = [], 0
    for kind, group in itertools.groupby(token_types):
        n = len(list(group))
        out.append((int(kind), start, start + n))
        start += n
    return out


def hf_mrope_positions(token_types, image_grids=(), video_grids=(), merge: int = 2) -> torch.Tensor:
    """HF ``get_rope_index`` (modeling L1914-1977) for one unpadded sequence.

    Videos are split into one-frame grids; every image/video run consumes one grid, gets
    T = start, H = start + row, W = start + col and advances the start by max(h, w) // merge."""
    grids = {1: iter([tuple(g) for g in image_grids]),
             2: iter([(1, h, w) for t, h, w in video_grids for _ in range(t)])}
    blocks, current = [], 0
    for kind, start, stop in _runs(token_types):
        if kind == 0:
            blocks.append(torch.arange(stop - start).expand(3, -1) + current)
            current += stop - start
            continue
        t, h, w = next(grids[kind])
        gh, gw = h // merge, w // merge
        if stop - start != t * gh * gw:
            raise ValueError("HF M-RoPE: vision run length does not match its grid")
        width = torch.arange(current, current + gw).repeat(gh * t)
        height = torch.arange(current, current + gh).repeat_interleave(gw * t)
        blocks.append(torch.stack((torch.full_like(width, current), height, width)))
        current += max(h, w) // merge
    for kind in grids:
        if next(grids[kind], None) is not None:
            raise ValueError("HF M-RoPE: unused vision grid")
    return torch.cat(blocks, dim=1) if blocks else torch.empty(3, 0, dtype=torch.long)


def vllm_mrope_positions(token_types, image_grids=(), video_grids=(), merge: int = 2) -> torch.Tensor:
    """vLLM ``_get_bailing_mrope_positions`` (bailing_moe_v3_vl.py:85-150) for one sequence.

    Each image and each video frame is a segment: T = 2 * t_index + start, H/W centred on T
    (row - (h - 1) // 2, col - (w - 1) // 2); the next start is the previous block's max T + 1."""
    images = iter([tuple(g) for g in image_grids])
    frames = iter([(h, w) for t, h, w in video_grids for _ in range(t)])
    segments = []
    for kind, start, stop in _runs(token_types):
        if kind == 1:
            t, h, w = next(images)
            if stop - start != t * (h // merge) * (w // merge):
                raise ValueError("vLLM M-RoPE: image run length does not match its grid")
            segments.append((start, t, h, w))
        elif kind == 2:
            offset = start
            while offset < stop:
                h, w = next(frames)
                segments.append((offset, 1, h, w))
                offset += (h // merge) * (w // merge)
            if offset != stop:
                raise ValueError("vLLM M-RoPE: video run is not whole frames")
    if next(images, None) is not None or next(frames, None) is not None:
        raise ValueError("vLLM M-RoPE: unused vision grid")
    blocks, consumed = [], 0

    def next_start():
        return int(blocks[-1][0].max()) + 1 if blocks else 0

    for offset, t, h, w in segments:
        text, start = offset - consumed, next_start()
        blocks.append(torch.arange(text).expand(3, -1) + start)
        gh, gw = h // merge, w // merge
        grid = torch.stack(torch.meshgrid(torch.arange(t), torch.arange(gh), torch.arange(gw),
                                          indexing="ij")).reshape(3, -1).clone()
        grid[0] = grid[0] * 2 + text + start
        grid[1] += grid[0] - (gh - 1) // 2
        grid[2] += grid[0] - (gw - 1) // 2
        blocks.append(grid)
        consumed = offset + t * gh * gw
    if consumed < len(token_types):
        blocks.append(torch.arange(len(token_types) - consumed).expand(3, -1) + next_start())
    return torch.cat(blocks, dim=1) if blocks else torch.empty(3, 0, dtype=torch.long)


def mrope_positions(mode: str, token_types, image_grids=(), video_grids=(), merge: int = 2) -> torch.Tensor:
    """Media positions under an explicit D3 mode (``sources.POSITION_MODE`` is the frozen one)."""
    if mode not in POSITION_MODES:
        raise ValueError(f"unknown M-RoPE position mode {mode!r}; expected one of {POSITION_MODES}")
    function = hf_mrope_positions if mode == "hf" else vllm_mrope_positions
    return function(token_types, image_grids, video_grids, merge)


def mrope_axes(c: Config, layout: str = DEFAULT_NUMERICS.mrope_layout) -> list[int]:
    """Position axis (0 T, 1 H, 2 W) of each frequency slot (``Numerics.mrope_layout``)."""
    t, hgt, wid = c.mrope_section
    if layout == "sections":
        return [0] * t + [1] * hgt + [2] * wid
    return [1 if k % 2 == 0 else 2 for k in range(hgt + wid)] + [0] * t


def inv_freq(c: Config) -> torch.Tensor:
    """Default RoPE inverse frequencies over the 64 rope dims, computed in F32 on the host like HF/vLLM."""
    dim = c.qk_rope_head_dim
    return 1.0 / (float(c.rope_theta) ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))


def mrope_phase(positions: torch.Tensor, c: Config, numerics: Numerics = DEFAULT_NUMERICS):
    """cos/sin ``[T, 1, 64]``. Interleaved (GPT-J): pair (2k, 2k+1) rotates by slot k's axis position;
    ``rope_pairing="half"``: pair (k, k + 32). ``rope_phase_round="bf16"`` rounds the cos/sin table."""
    if positions.ndim == 1:
        positions = positions.expand(3, -1)
    axes = torch.tensor(mrope_axes(c, numerics.mrope_layout), device=positions.device)
    freq = positions[axes].transpose(0, 1).float() * inv_freq(c).to(positions.device)
    cos, sin = (_round(f(freq), numerics.rope_phase_round) for f in (torch.cos, torch.sin))
    if numerics.rope_pairing == "half":
        return cos.repeat(1, 2).unsqueeze(1), sin.repeat(1, 2).unsqueeze(1)
    return cos.repeat_interleave(2, dim=-1).unsqueeze(1), sin.repeat_interleave(2, dim=-1).unsqueeze(1)


# Optional observer for L1b-style comparisons: ``TAPS(name, tensor)`` is called at operator boundaries.
# None (the default) costs one global read per boundary; ``observing`` installs a collector.
TAPS = None


def _tap(name: str, value: torch.Tensor) -> torch.Tensor:
    if TAPS is not None:
        TAPS(name, value)
    return value


class observing:
    """Context manager collecting this module's operator taps into ``self.taps`` (name -> CPU F32 copy)."""

    def __init__(self):
        self.taps: dict = {}

    def __call__(self, name, value):
        self.taps[name] = value.detach().to("cpu", copy=True)

    def __enter__(self):
        global TAPS
        self._previous, TAPS = TAPS, self
        return self.taps

    def __exit__(self, *exc):
        global TAPS
        TAPS = self._previous
        return False


def bf16(x: torch.Tensor) -> torch.Tensor:
    """Round an F32 value to BF16 and back (one explicit rounding point)."""
    return x.to(torch.bfloat16).float()


def _round(x: torch.Tensor, choice: str) -> torch.Tensor:
    return bf16(x) if choice == "bf16" else x


# --- operators ------------------------------------------------------------------------------------

def swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float | None) -> torch.Tensor:
    if limit is None:
        return F.silu(gate) * up
    return F.silu(gate).clamp(max=limit) * up.clamp(-limit, limit)


def mlp(x, w, prefix, limit=None):
    return linear(swiglu(linear(x, w[prefix + "gate_proj.weight"]), linear(x, w[prefix + "up_proj.weight"]), limit),
                  w[prefix + "down_proj.weight"])


def short_conv(x: torch.Tensor, weight: torch.Tensor, tail: torch.Tensor | None = None):
    """SiLU(causal depthwise conv) over ``x [T, C]`` with ``weight [C, 1, K]``; returns (y, last K-1 inputs)."""
    channels, _, width = weight.shape
    if tail is None:
        tail = x.new_zeros(width - 1, channels)
    padded = torch.cat((tail, x))
    taps = weight.reshape(channels, width)
    y = padded[:len(x)] * taps[:, 0]
    for j in range(1, width):
        y = y + padded[j:j + len(x)] * taps[:, j]
    return F.silu(y), padded[len(padded) - (width - 1):]


def kda_recurrent(q, k, v, g, beta, state=None):
    """Token-by-token delta rule with per-key-channel decay: the ground truth for ``kda_chunked``.

    ``q`` (normalized and scaled), ``k`` (normalized), ``v``, ``g`` (log decay): ``[T, H, D]``;
    ``beta [T, H]``; ``state [H, K, V]``. Returns (o ``[T, H, V]``, final state)."""
    heads, kdim, vdim = q.shape[1], q.shape[2], v.shape[2]
    s = q.new_zeros(heads, kdim, vdim) if state is None else state.clone()
    out = []
    for t in range(len(q)):
        s = s * g[t].exp()[:, :, None]
        delta = v[t] - torch.einsum("hk,hkv->hv", k[t], s)
        s = s + (beta[t][:, None] * k[t])[:, :, None] * delta[:, None, :]
        out.append(torch.einsum("hk,hkv->hv", q[t], s))
    return torch.stack(out) if out else v.new_zeros(0, heads, vdim), s


def kda_chunked(q, k, v, g, beta, state=None, chunk: int = KDA_CHUNK):
    """``kda_recurrent`` in 64-token chunks (WY form, safe pairwise decay), same layouts.

    Chunks start at token 0 and the tail chunk is zero-padded, so every token's output depends
    only on earlier tokens at a fixed geometry (prefix-invariant)."""
    length, heads, kdim = q.shape
    vdim = v.shape[2]
    pad = (-length) % chunk
    q, k, v, g = (F.pad(x, (0, 0, 0, 0, 0, pad)).transpose(0, 1) for x in (q, k, v, g))
    beta = F.pad(beta, (0, 0, 0, pad)).transpose(0, 1)
    s = q.new_zeros(heads, kdim, vdim) if state is None else state.clone()
    eye = torch.eye(chunk, device=q.device)
    later = torch.triu(torch.ones(chunk, chunk, dtype=torch.bool, device=q.device), diagonal=1)
    out = []
    for start in range(0, length + pad, chunk):
        qc, kc, vc, bc = (x[:, start:start + chunk] for x in (q, k, v, beta))
        cum = g[:, start:start + chunk].cumsum(dim=1)
        diff = (cum[:, :, None, :] - cum[:, None, :, :]).masked_fill(later[None, :, :, None], float("-inf"))
        decay = diff.exp()                                               # [H, i, j, K], 0 where j > i
        kk = (kc[:, :, None, :] * kc[:, None, :, :] * decay).sum(-1)
        qk = (qc[:, :, None, :] * kc[:, None, :, :] * decay).sum(-1)     # inclusive j <= i
        system = eye + (bc[:, :, None] * kk).masked_fill(~later.transpose(0, 1), 0.0)   # I + strictly lower
        u = torch.linalg.solve_triangular(system, bc[..., None] * vc, upper=False, unitriangular=True)
        w = torch.linalg.solve_triangular(system, bc[..., None] * kc * cum.exp(), upper=False, unitriangular=True)
        fresh = u - w @ s
        out.append((qc * cum.exp()) @ s + qk @ fresh)
        last = cum[:, -1:, :]
        s = s * last.transpose(1, 2).exp() + (kc * (last - cum).exp()).transpose(1, 2) @ fresh
    o = torch.cat(out, dim=1)[:, :length].transpose(0, 1) if out else v.new_zeros(0, heads, vdim)
    return o, s


def kda_decay(raw_g, dt_bias, a_log, c, numerics: Numerics = DEFAULT_NUMERICS):
    """Per-channel log decay ``[T, H, D]`` (``Numerics.kda_gate``)."""
    if numerics.kda_gate == "lower_bound":
        return kda_log_decay(raw_g, dt_bias, a_log, c.kda_lower_bound)
    return -a_log.float().exp()[:, None] * F.softplus(raw_g + dt_bias)


def kda_beta_gate(logits, numerics: Numerics = DEFAULT_NUMERICS):
    """``beta = sigmoid(b_proj(x))`` in F32 (``Numerics.kda_beta`` rounds it to BF16)."""
    return _round(kda_beta(logits), numerics.kda_beta)


def kda_normalize(q, k, c, numerics: Numerics = DEFAULT_NUMERICS):
    """The kernel's preparation: L2-normalized q and k (``Numerics.kda_qk_round`` rounds them to BF16),
    q then scaled by head_dim^-0.5."""
    q, k = (_round(l2_normalize(x, numerics.kda_l2_eps), numerics.kda_qk_round) for x in (q, k))
    return q * c.head_dim ** -0.5, k


def kda_inputs(x, w, c, state=None, numerics: Numerics = DEFAULT_NUMERICS):
    """KDA operator inputs: (q, k, v, g, beta, conv tails); q is L2-normalized and scaled."""
    p, heads, dim = "attention.", c.num_attention_heads, c.head_dim
    tails = state["conv"] if state else (None, None, None)
    q, tq = short_conv(linear(x, w[p + "q_proj.weight"]), w[p + "q_conv1d.weight"], tails[0])
    k, tk = short_conv(linear(x, w[p + "k_proj.weight"]), w[p + "k_conv1d.weight"], tails[1])
    v, tv = short_conv(linear(x, w[p + "v_proj.weight"]), w[p + "v_conv1d.weight"], tails[2])
    q, k, v = (_tap(f"kda.{n}_conv", _round(t, numerics.kda_conv_round)).reshape(len(x), heads, dim)
               for n, t in (("q", q), ("k", k), ("v", v)))
    raw_g = linear(x, w[p + "f_proj.weight"]).reshape(len(x), heads, dim)
    g = _tap("kda.g", kda_decay(raw_g, w[p + "dt_bias"].reshape(heads, dim), w[p + "A_log"], c, numerics))
    beta = _tap("kda.beta", kda_beta_gate(linear(x, w[p + "b_proj.weight"]), numerics))
    q, k = kda_normalize(q, k, c, numerics)
    return q, k, v, g, beta, (tq, tk, tv)


def kda_gated_norm(o, gate_logits, weight, c, numerics: Numerics = DEFAULT_NUMERICS):
    """FusedRMSNormGated: ``rmsnorm(o) * o_norm * act(g)`` per head (``o``, ``gate_logits``: [T, H, D])."""
    eps = c.rms_norm_eps if numerics.kda_onorm_eps == "config" else numerics.kda_onorm_eps
    gate = gate_logits.sigmoid() if numerics.kda_onorm_gate == "sigmoid" else F.silu(gate_logits)
    return norm(o, weight, eps) * gate


def kda_output(o, x, w, c, numerics: Numerics = DEFAULT_NUMERICS):
    """FusedRMSNormGated(o_norm) with the full-rank output gate, then o_proj."""
    p, heads, dim = "attention.", c.num_attention_heads, c.head_dim
    gate = linear(x, w[p + "g_proj.weight"]).reshape(len(x), heads, dim)
    o = _tap("kda.gated", kda_gated_norm(_tap("kda.core", o), gate, w[p + "o_norm.weight"], c, numerics))
    return linear(o.reshape(len(x), heads * dim), w[p + "o_proj.weight"])


def kda_attention(x, w, c, state=None, *, recurrent=False, numerics: Numerics = DEFAULT_NUMERICS):
    """One KDA block: returns (output ``[T, hidden]``, state {"recurrent": [H, K, V], "conv": tails})."""
    q, k, v, g, beta, tails = kda_inputs(x, w, c, state, numerics)
    kernel = kda_recurrent if recurrent else kda_chunked
    o, s = kernel(q, k, v, g, beta, state["recurrent"] if state else None)
    return kda_output(o, x, w, c, numerics), {"recurrent": s, "conv": tails}


def latent_norm(x, weight, eps, numerics: Numerics = DEFAULT_NUMERICS):
    """q_a/kv_a RMSNorm; ``mla_norm_round="bf16"`` rounds the normalized value before the weight (HF L175)."""
    if numerics.mla_norm_round == "bf16":
        return weight * bf16(x * inverse_rms(x, eps))
    return norm(x, weight, eps)


def mla_gate(logits, numerics: Numerics = DEFAULT_NUMERICS):
    """Head gate ``sigmoid(g_proj(x))`` [T, H] (``Numerics.mla_gate_round`` rounds it to BF16)."""
    return _round(logits.sigmoid(), numerics.mla_gate_round)


def mla_expand_kv(latent, k_rope, kv_b_weight, c):
    """Per-head keys [T, H, nope + rope] and values [T, H, V] from the normalized latent and rotated k_rope."""
    heads = c.num_attention_heads
    k_nope, v = linear(latent, kv_b_weight).reshape(len(latent), heads, c.qk_nope_head_dim + c.v_head_dim).split(
        [c.qk_nope_head_dim, c.v_head_dim], -1)
    return torch.cat((k_nope, k_rope.expand(-1, heads, -1)), dim=-1), v


def mla_qkv(x, w, c, cos, sin, gate_input=None, numerics: Numerics = DEFAULT_NUMERICS):
    """Gated MLA q, k, v ``[T, H, *]`` after M-RoPE, and the head gate ``[T, H, 1]``.

    Interleaved pairs stay interleaved (HF de-interleaves both q and k first; scores are identical).
    ``gate_input`` defaults to ``x`` (``Numerics.mla_gate_input``)."""
    p, heads, eps = "attention.", c.num_attention_heads, c.rms_norm_eps
    turn = rotate if numerics.rope_pairing == "interleaved" else rotate_split_half
    q_latent = _tap("mla.q_latent", latent_norm(linear(x, w[p + "q_a_proj.weight"]), w[p + "q_a_layernorm.weight"],
                                                eps, numerics))
    q = linear(q_latent, w[p + "q_b_proj.weight"])
    q = _tap("mla.q", rotate_tail(q.reshape(len(x), heads, c.qk_head_dim), cos, sin, rotate_fn=turn))
    latent, k_rope = linear(x, w[p + "kv_a_proj_with_mqa.weight"]).split([c.kv_lora_rank, c.qk_rope_head_dim], -1)
    latent = _tap("mla.kv_latent", latent_norm(latent, w[p + "kv_a_layernorm.weight"], eps, numerics))
    k_rope = _tap("mla.k_rope", turn(k_rope[:, None], cos, sin))
    k, v = mla_expand_kv(latent, k_rope, w[p + "kv_b_proj.weight"], c)
    gate = mla_gate(linear(x if gate_input is None else gate_input, w[p + "g_proj.weight"]), numerics)
    return q, k, v, _tap("mla.gate", gate)[:, :, None]


# The golden's official arm clears this for an untiled full-length causal softmax (short windows only).
ATTENTION_TILED = True


def causal_attention(q, k, v, gate, scale):
    """Untiled causal softmax attention ``[T, H, D] -> [T, H * V]`` with the head gate applied."""
    scores = torch.einsum("thd,shd->hts", q, k) * scale
    future = torch.triu(torch.ones(len(q), len(q), dtype=torch.bool, device=q.device), diagonal=1)
    probs = scores.masked_fill(future, float("-inf")).softmax(-1)
    return (torch.einsum("hts,shd->thd", probs, v) * gate).reshape(len(q), -1)


def mla_softmax_scale(c, numerics: Numerics = DEFAULT_NUMERICS) -> float:
    if numerics.mla_softmax_scale == "qk_head_dim":
        return c.qk_head_dim ** -0.5
    return float(numerics.mla_softmax_scale)


def mla_attention(x, w, c, positions, residual=None, numerics: Numerics = DEFAULT_NUMERICS):
    """Gated MLA block output; ``residual`` (the pre-norm hidden) feeds the gate only when
    ``Numerics.mla_gate_input == "residual"``."""
    gate_input = residual if numerics.mla_gate_input == "residual" else x
    q, k, v, gate = mla_qkv(x, w, c, *mrope_phase(positions, c, numerics), gate_input, numerics)
    if not ATTENTION_TILED:
        out = causal_attention(q, k, v, gate, mla_softmax_scale(c, numerics))
        return linear(_tap("mla.gated", out), w["attention.dense.weight"])
    # No attention sink: a -inf sink column is an exact zero in the shared tiled softmax.
    sink = torch.full((c.num_attention_heads, 1, 1), float("-inf"), device=x.device)
    out = tiled_sink_attention(q, k, v, gate, sink, mla_softmax_scale(c, numerics))
    return linear(_tap("mla.gated", out), w["attention.dense.weight"])


def route_logits(logits, expert_bias, c):
    """Group-limited sigmoid routing from F32 router logits: (ids ``[T, 8]``, weights ``[T, 8]``)."""
    gate = {"mlp.gate.weight": None, "mlp.gate.e_score_correction_bias": expert_bias}
    return native_routes(*routing_scores(logits, gate, c, matmul=lambda rows, _: rows), c)


def route(x, w, c):
    """Router: F32 logits from the BF16 gate weight, then ``route_logits``."""
    # ``linear`` is looked up at call time, so the official arm's untiled matmul reaches the router too.
    return route_logits(linear(x, w["mlp.gate.weight"]), w["mlp.gate.expert_bias"], c)


def routed_experts(x, ids, probs, experts, c, limit):
    """Sum of routed expert outputs; expert-major, token-sorted within an expert (prefix-invariant tiles)."""
    routed = torch.zeros_like(x)
    flat = ids.flatten()
    order = torch.argsort(flat, stable=True)
    counts = torch.bincount(flat, minlength=c.num_experts).tolist()
    start = 0
    for expert, count in enumerate(counts):
        if not count:
            continue
        slots = order[start:start + count]
        tokens = slots // ids.shape[1]
        gate_w, up_w, down_w = experts.get(expert, x.device)
        rows = x[tokens]
        down = linear(swiglu(linear(rows, gate_w), linear(rows, up_w), limit), down_w)
        routed[tokens] = routed[tokens] + down * probs.flatten()[slots, None]
        start += count
    return routed


def moe(x, w, c, index, numerics: Numerics = DEFAULT_NUMERICS):
    routed_limit, shared_limit = c.swiglu_limits(index, numerics.swiglu_limit)
    ids, probs = route(x, w, c)
    _tap("moe.ids", ids), _tap("moe.weights", probs)
    routed = _tap("moe.routed", routed_experts(x, ids, probs, w["experts"], c, routed_limit))
    return routed + _tap("moe.shared", mlp(x, w, "mlp.shared_experts.", shared_limit))


def block_forward(hidden, w, c, index, positions=None, *, numerics: Numerics = DEFAULT_NUMERICS, kda_state=None):
    """Pre-norm residual block (decoder layer body; also the MTP layer's body). Returns (hidden, KDA state)."""
    if positions is None:
        positions = text_positions(len(hidden), device=hidden.device)
    x = _tap("attn.x", norm(hidden, w["input_layernorm.weight"], c.rms_norm_eps))
    state = None
    if c.is_mla(index):
        attended = mla_attention(x, w, c, positions, hidden, numerics)
    else:
        attended, state = kda_attention(x, w, c, kda_state, numerics=numerics)
    hidden = hidden + _tap("attn.out", attended)
    x = _tap("mlp.x", norm(hidden, w["post_attention_layernorm.weight"], c.rms_norm_eps))
    update = moe(x, w, c, index, numerics) if c.is_moe(index) else mlp(x, w, "mlp.")
    return _tap("layer.out", hidden + _tap("mlp.out", update)), state


def layer_forward(hidden, w, c, index, positions=None, *, numerics: Numerics = DEFAULT_NUMERICS):
    """One decoder layer ``[T, hidden] -> [T, hidden]`` from a zero KDA state."""
    if index >= c.num_hidden_layers:
        raise ValueError("layer_forward runs decoder layers; use mtp_forward for the MTP layer")
    return block_forward(hidden, w, c, index, positions, numerics=numerics)[0]


def final_hidden(hidden, outer, c):
    """``model.norm`` output: the input of both the LM head and the MTP layer."""
    return norm(hidden, outer[OUTER_NAMES[1]], c.rms_norm_eps)


def lm_head_logits(features, outer, *, to_cpu=False, tiled=True):
    """Untied F32 head over already-normalized features: 128 rows at a time, or one full-M GEMM."""
    tiles = features.split(ROWS) if tiled else (features,)
    chunks = [linear(tile, outer[OUTER_NAMES[2]]) for tile in tiles]
    return torch.cat([chunk.cpu() for chunk in chunks] if to_cpu else chunks, dim=0)


def mtp_mix(embedded, main_hidden, w, c, numerics: Numerics = DEFAULT_NUMERICS):
    """``eh_proj`` input: enorm(embedding) and hnorm(hidden) concatenated (``Numerics.mtp_concat`` order)."""
    parts = (norm(embedded, w["enorm.weight"], c.rms_norm_eps), norm(main_hidden, w["hnorm.weight"], c.rms_norm_eps))
    return torch.cat(parts if numerics.mtp_concat == "embed_first" else parts[::-1], -1)


def mtp_forward(main_hidden, next_tokens, w, outer, c, positions=None, *, numerics: Numerics = DEFAULT_NUMERICS):
    """NextN layer 72 for a teacher-forced sequence: row t sees the target's hidden t and token t + 1.

    ``main_hidden`` is the last decoder layer's output; ``Numerics.mtp_main_hidden`` selects whether
    ``model.norm`` is applied first. Returns (features after ``final_layernorm``, logits)."""
    if numerics.mtp_main_hidden == "final_norm":
        main_hidden = final_hidden(main_hidden, outer, c)
    embedded = F.embedding(torch.as_tensor(next_tokens, device=main_hidden.device), outer[OUTER_NAMES[0]])
    mixed = _tap("mtp.mixed", mtp_mix(embedded, main_hidden, w, c, numerics))
    hidden, _ = block_forward(_tap("mtp.eh", linear(mixed, w["eh_proj.weight"])), w, c, c.mtp_index, positions,
                              numerics=numerics)
    features = _tap("mtp.features", norm(hidden, w["final_layernorm.weight"], c.rms_norm_eps))
    return features, lm_head_logits(features, outer)


def load_config(snapshot) -> Config:
    import json
    return Config.parse(json.loads((Path(snapshot) / "config.json").read_bytes()))


__all__ = [
    "BLOCK", "Checkpoint", "Config", "DEFAULT_NUMERICS", "DictExpertStore", "FP8ExpertStore", "KDA_CHUNK", "MTP_NAMES", "OUTER_NAMES",
    "ROWS", "block_forward", "configure_f32", "contract_bytes", "dequant_fp8", "final_hidden", "hf_mrope_positions",
    "causal_attention", "inv_freq", "kda_attention", "kda_beta_gate", "kda_decay", "kda_gated_norm", "kda_normalize", "kda_output", "mla_expand_kv", "mla_gate", "mtp_mix", "observing", "latent_norm", "mla_softmax_scale", "kda_chunked", "kda_inputs", "kda_recurrent", "layer_forward", "linear",
    "lm_head_logits", "load_config", "mla_attention", "mla_qkv", "mlp", "moe", "mrope_axes", "mrope_phase",
    "mrope_positions", "mtp_forward", "route", "route_logits", "routed_experts", "short_conv", "swiglu", "tensor_contract",
    "text_positions", "vllm_mrope_positions",
]
