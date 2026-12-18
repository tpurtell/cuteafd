"""Exact standalone PyTorch reference model for Mistral 5 NemoChonk (Nano-95B-A7B & Flash-422B-A24B).

Zero engine imports. Supports both `NemoChonk-Nano-95B-A7B-Preview` and
`NemoChonk-Flash-422B-A24B-Preview` directly from Mistral consolidated `params.json` +
`consolidated-*.safetensors`:
  - Hybrid sublayer blocks (`M` GDP, `*` DSA Sparse MQA, `-` Dense ClampedReLU2, `E` Latent MXFP4 Shortcut MoE)
  - 3-stream Wide Residual (`WideResidualConnection`, `WideResidualReadout`)
  - Rank-3 Householder GDP linear attention (recurrent decode & exact WY chunked prefill + prefix snapshot)
  - DSA Sparse MQA + FP8 indexer + 528-byte FP8 KV cache + `sharing` (`full` / `shared`)
  - Latent MXFP4 Shortcut MoE (`shortcut_moe_pos1`, `score` vs `logit` bias space, `routed_expert_norm` post-combine)
  - Nano MXFP8 core conversion (`BF16` + `F32` `qscale_weight` -> E4M3 + UE8M0 block-32)
  - Native 1-layer MoE MTP (`depth=3`, `shortcut_moe` on Nano vs absent on Flash, FP32 logits)
  - Pixtral 30L Vision tower (`patch_conv`, `ln_pre`, 2D RoPE ViT, `pre_mm_projector_norm`, `patch_merger`, GELU-tanh adapter)
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import glob
import json
from pathlib import Path
import struct
from typing import Any, Literal

import torch
from torch import nn
import torch.nn.functional as F

from .config import (
    BlockSpec,
    CoreNumerics,
    DSAConfig,
    GDPConfig,
    MTPConfig,
    MoEConfig,
    NemoChonkConfig,
    RoutedActQuant,
    VisionConfig,
    validate_core_numerics,
    validate_routed_act_quant,
)
from .ops import (
    FP8_KV_ROW_BYTES,
    _linear,
    apply_pixtral_rotary_2d,
    causal_conv1d_silu,
    clamped_relu2,
    compute_gdp_log_decay,
    dense_mqa_attention,
    dequantize_fp8_kv_rows,
    dequantize_mxfp4_e8m0,
    dequantize_mxfp8_activations,
    dsa_indexer_scores,
    gdp_chunked,
    gdp_recurrent,
    layer_norm,
    mxfp8_linear,
    pixtral_freqs_cis_2d,
    pixtral_patch_merge,
    quantize_fp8_kv_rows,
    rms_norm,
    rms_norm_gated,
    sigmoid_bias_keys,
    sigmoid_bias_routing,
    sparse_mqa_attention,
    stable_topk_indices,
    wide_residual_read_normed,
    wide_residual_write,
)

_SAFETENSORS_DTYPES: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
    "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn,
}


# ---------------------------------------------------------------------------
# Metadata-only & Lazy Consolidated Safetensors Checkpoint Reader
# ---------------------------------------------------------------------------

class Checkpoint:
    """Lazy reader for Mistral consolidated safetensors snapshots (0 bytes read until tensor access)."""

    def __init__(self, snapshot: str | Path) -> None:
        self.snapshot = Path(snapshot)
        self.config = NemoChonkConfig.from_file(self.snapshot / "params.json")
        self._shard_headers: dict[str, tuple[int, dict[str, Any]]] = {}
        self._weight_map: dict[str, str] = {}
        self._load_index()

    def _load_index(self) -> None:
        index_path = self.snapshot / "consolidated.safetensors.index.json"
        if index_path.is_file():
            raw = json.loads(index_path.read_text())
            self._weight_map = dict(raw["weight_map"])
            shards = sorted(set(self._weight_map.values()))
        else:
            shards = sorted(Path(p).name for p in glob.glob(str(self.snapshot / "*.safetensors")))
            if not shards:
                raise FileNotFoundError(f"No safetensors shards found in {self.snapshot}")
        for shard in shards:
            self._read_shard_header(shard)
        if not self._weight_map:
            for shard, (_, hdr) in self._shard_headers.items():
                for key in hdr:
                    if key != "__metadata__":
                        self._weight_map[key] = shard

    def _read_shard_header(self, shard: str) -> tuple[int, dict[str, Any]]:
        if shard not in self._shard_headers:
            with (self.snapshot / shard).open("rb") as fp:
                hdr_len = struct.unpack("<Q", fp.read(8))[0]
                hdr = json.loads(fp.read(hdr_len))
            self._shard_headers[shard] = (8 + hdr_len, hdr)
        return self._shard_headers[shard]

    def header_metadata(self) -> dict[str, tuple[str, tuple[int, ...]]]:
        """Return `{key: (dtype_str, shape_tuple)}` for every tensor across all shards (0 payload bytes read)."""
        out: dict[str, tuple[str, tuple[int, ...]]] = {}
        for _, (_, hdr) in self._shard_headers.items():
            for key, info in hdr.items():
                if key == "__metadata__":
                    continue
                out[key] = (str(info["dtype"]), tuple(int(d) for d in info["shape"]))
        return out

    def keys(self) -> set[str]:
        return set(self._weight_map.keys())

    def read_tensor(self, name: str, *, device: torch.device | str = "cpu") -> torch.Tensor:
        """Read one tensor from its shard by exact byte offset."""
        shard = self._weight_map[name]
        data_offset, hdr = self._read_shard_header(shard)
        info = hdr[name]
        dtype = _SAFETENSORS_DTYPES[info["dtype"]]
        shape = tuple(int(d) for d in info["shape"])
        start, end = info["data_offsets"]
        nbytes = end - start
        with (self.snapshot / shard).open("rb") as fp:
            fp.seek(data_offset + start)
            buf = bytearray(fp.read(nbytes))
        if len(buf) != nbytes:
            raise EOFError(f"Short read for {name} in {shard}: {len(buf)} != {nbytes}")
        t = torch.frombuffer(buf, dtype=dtype).reshape(shape).clone()
        return t.to(device) if str(device) != "cpu" else t

    def load_into_bindings(
        self,
        bindings: dict[str, torch.Tensor],
    ) -> None:
        """Load all bound tensors grouped by shard in ascending byte-offset order."""
        by_shard: dict[str, list[tuple[int, str, torch.Tensor]]] = {}
        for name, target in bindings.items():
            shard = self._weight_map[name]
            _, hdr = self._read_shard_header(shard)
            start = int(hdr[name]["data_offsets"][0])
            by_shard.setdefault(shard, []).append((start, name, target))

        with torch.no_grad():
            for shard, entries in by_shard.items():
                data_offset, hdr = self._read_shard_header(shard)
                entries.sort(key=lambda item: item[0])
                with (self.snapshot / shard).open("rb") as fp:
                    for start, name, target in entries:
                        info = hdr[name]
                        dtype = _SAFETENSORS_DTYPES[info["dtype"]]
                        shape = tuple(int(d) for d in info["shape"])
                        if shape != tuple(target.shape) or dtype != target.dtype:
                            raise ValueError(
                                f"Tensor mismatch for {name}: ckpt=({dtype}, {shape}) "
                                f"vs model=({target.dtype}, {tuple(target.shape)})"
                            )
                        end = int(info["data_offsets"][1])
                        nbytes = end - start
                        fp.seek(data_offset + start)
                        buf = bytearray(fp.read(nbytes))
                        if len(buf) != nbytes:
                            raise EOFError(f"Short read for {name} in {shard}: {len(buf)} != {nbytes}")
                        src = torch.frombuffer(buf, dtype=dtype).reshape(shape)
                        target.copy_(src)


def verify_checkpoint_headers(
    snapshot: str | Path,
    *,
    include_mtp: bool = True,
    include_vision: bool = True,
) -> dict[str, Any]:
    """Verify 100% key, dtype, and shape coverage of a real NemoChonk checkpoint (metadata-only).

    Raises `ValueError` if any checkpoint key is unmapped, missing, or has mismatched dtype/shape.
    Returns summary stats (`total_keys`, `blocks`, `has_mxfp8_core`, `mtp_shortcut_moe`, etc.).
    """
    ckpt = Checkpoint(snapshot)
    actual = ckpt.header_metadata()
    expected = ckpt.config.expected_tensor_contract(
        include_mtp=include_mtp,
        include_vision=include_vision,
    )
    if include_mtp and include_vision:
        excluded_known_keys: set[str] = set()
    else:
        full_expected = ckpt.config.expected_tensor_contract(
            include_mtp=True,
            include_vision=True,
        )
        excluded_known_keys = set(full_expected.keys()) - set(expected.keys())
    actual_keys = set(actual.keys()) - excluded_known_keys
    expected_keys = set(expected.keys())
    unmapped = sorted(actual_keys - expected_keys)
    missing = sorted(expected_keys - actual_keys)
    mismatched: list[str] = []
    for key in sorted(actual_keys & expected_keys):
        if actual[key] != expected[key]:
            mismatched.append(f"{key}: actual={actual[key]} expected={expected[key]}")
    if unmapped or missing or mismatched:
        parts = []
        if unmapped:
            parts.append(f"unmapped ({len(unmapped)}): {unmapped[:8]}")
        if missing:
            parts.append(f"missing ({len(missing)}): {missing[:8]}")
        if mismatched:
            parts.append(f"mismatched ({len(mismatched)}): {mismatched[:8]}")
        raise ValueError(f"Checkpoint header verification failed for {snapshot}: " + "; ".join(parts))
    return {
        "snapshot": str(snapshot),
        "total_keys": len(actual_keys),
        "n_sublayers": ckpt.config.n_sublayers,
        "num_blocks": ckpt.config.num_blocks,
        "num_gdp_blocks": sum(b.is_gdp for b in ckpt.config.blocks),
        "num_dsa_blocks": sum(b.is_dsa for b in ckpt.config.blocks),
        "num_moe_blocks": sum(b.is_moe for b in ckpt.config.blocks),
        "num_dense_blocks": sum(b.is_dense_ffn for b in ckpt.config.blocks),
        "has_mxfp8_core": ckpt.config.has_mxfp8_core,
        "router_bias_space": ckpt.config.moe.router_bias_space,
        "decay_lower_bound": ckpt.config.gdp.decay_lower_bound,
        "mtp_shortcut_moe": bool(ckpt.config.mtp and ckpt.config.mtp.shortcut_moe),
    }


# ---------------------------------------------------------------------------
# Stateful Prefix-Cache / Incremental Decode Containers
# ---------------------------------------------------------------------------

@dataclass
class GDPState:
    """Exact prefix-cacheable state of one GDP layer."""

    conv_state: torch.Tensor  # [conv_dim, conv_kernel_size - 1]
    ssm_state: torch.Tensor   # [n_v_heads, v_head_dim, qk_head_dim] FP32

    def clone(self) -> "GDPState":
        return GDPState(conv_state=self.conv_state.clone(), ssm_state=self.ssm_state.clone())


@dataclass
class SparseMQAState:
    """Exact prefix-cacheable state of one DSA Sparse MQA layer."""

    kv_fp8: torch.Tensor | None = None           # [T_cached, 528] uint8 when fp8_kv_cache=True
    k_bf16: torch.Tensor | None = None           # [T_cached, head_dim] when fp8_kv_cache=False
    v_bf16: torch.Tensor | None = None           # [T_cached, head_dim] when fp8_kv_cache=False
    idx_k_fp8: torch.Tensor | None = None        # [T_cached, idx_dim] float8_e4m3fn
    idx_k_scale: torch.Tensor | None = None      # [T_cached] float32
    idx_k_bf16: torch.Tensor | None = None       # [T_cached, idx_dim] when fp8_indexer=False

    @property
    def seq_len(self) -> int:
        if self.kv_fp8 is not None:
            return int(self.kv_fp8.shape[0])
        if self.k_bf16 is not None:
            return int(self.k_bf16.shape[0])
        return 0

    def clone(self) -> "SparseMQAState":
        return SparseMQAState(
            kv_fp8=None if self.kv_fp8 is None else self.kv_fp8.clone(),
            k_bf16=None if self.k_bf16 is None else self.k_bf16.clone(),
            v_bf16=None if self.v_bf16 is None else self.v_bf16.clone(),
            idx_k_fp8=None if self.idx_k_fp8 is None else self.idx_k_fp8.clone(),
            idx_k_scale=None if self.idx_k_scale is None else self.idx_k_scale.clone(),
            idx_k_bf16=None if self.idx_k_bf16 is None else self.idx_k_bf16.clone(),
        )


@dataclass
class NemoChonkKVCache:
    """Unified trunk cache holding GDP states + DSA Sparse MQA states (snapshot-cloneable)."""

    gdp_states: dict[int, GDPState] = field(default_factory=dict)
    mqa_states: dict[int, SparseMQAState] = field(default_factory=dict)

    def clone(self) -> "NemoChonkKVCache":
        return NemoChonkKVCache(
            gdp_states={k: v.clone() for k, v in self.gdp_states.items()},
            mqa_states={k: v.clone() for k, v in self.mqa_states.items()},
        )


@dataclass
class MTPState:
    """Exact prefix-cacheable KV + indexer state for the 1-layer MTP head."""

    layer_states: dict[int, SparseMQAState] = field(default_factory=dict)

    def clone(self) -> "MTPState":
        return MTPState(layer_states={k: v.clone() for k, v in self.layer_states.items()})


# ---------------------------------------------------------------------------
# Building-Block Modules
# ---------------------------------------------------------------------------

def _resolve_core_numerics(
    config: NemoChonkConfig,
    default_core_numerics: CoreNumerics,
    core_numerics: CoreNumerics | None,
    quantize_act: bool | None,
) -> tuple[CoreNumerics, bool]:
    """Resolve fail-closed `(core_numerics, use_quantize_act)` for a forward pass.

    - In `'bf16'` mode: completely suppresses `qscale_weight` weight rounding AND
      MXFP8 dynamic activation quantization (`use_quantize_act=False`).
    - In `'mxfp8_w8a8'` mode: applies `qscale_weight` MXFP8 weight conversion +
      dynamic MXFP8 activation quantization (`config.quantization_qdynamic_act`
      by default when `quantize_act is None`) on `qscale_weight`-paired layers.
    """
    mode = validate_core_numerics(default_core_numerics if core_numerics is None else core_numerics)
    if mode == "bf16":
        return mode, False
    use_quantize_act = config.quantization_qdynamic_act if quantize_act is None else bool(quantize_act)
    return mode, use_quantize_act


class ScaledLinear(nn.Module):
    """Unbiased linear projection supporting optional Nano MXFP8 `qscale_weight`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        has_qscale: bool = False,
        block_size_in: int = 32,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty((out_features, in_features), dtype=dtype), requires_grad=False)
        if has_qscale:
            self.register_buffer(
                "qscale_weight",
                torch.ones((out_features, in_features // block_size_in), dtype=torch.float32),
            )
        else:
            self.qscale_weight: torch.Tensor | None = None

    def forward(
        self,
        x: torch.Tensor,
        *,
        core_numerics: CoreNumerics = "bf16",
        quantize_act: bool | None = None,
    ) -> torch.Tensor:
        return mxfp8_linear(
            x,
            self.weight,
            self.qscale_weight,
            core_numerics=core_numerics,
            quantize_act=quantize_act,
        )


class WideResidualReadout(nn.Module):
    """Readout mixing `num_residuals` wide streams via `sigmoid(read_logit)`."""

    def __init__(self, num_residuals: int, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.num_residuals = num_residuals
        self.read_logit = nn.Parameter(torch.zeros(num_residuals, dtype=dtype), requires_grad=False)

    def read_normed(self, streams: torch.Tensor, norm_weight: torch.Tensor, eps: float) -> torch.Tensor:
        return wide_residual_read_normed(streams, self.read_logit, norm_weight, eps, self.num_residuals)


class WideResidualConnection(WideResidualReadout):
    """3-stream wide residual reader + writer with learned retention and write gates."""

    def __init__(
        self, num_residuals: int, max_forget: float, dtype: torch.dtype = torch.bfloat16
    ) -> None:
        super().__init__(num_residuals, dtype=dtype)
        self.max_forget = float(max_forget)
        self.write_logit = nn.Parameter(torch.zeros(num_residuals, dtype=dtype), requires_grad=False)
        self.retention_logit = nn.Parameter(torch.zeros(num_residuals, dtype=dtype), requires_grad=False)

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        return wide_residual_write(
            streams,
            update,
            self.write_logit,
            self.retention_logit,
            self.max_forget,
            self.num_residuals,
        )


class GDPAttention(nn.Module):
    """Rank-H Householder Gated Delta Product linear-attention mixer."""

    def __init__(self, dim: int, gdp: GDPConfig, norm_eps: float, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self.dim = dim
        self.gdp = gdp
        self.norm_eps = norm_eps
        self.q_dim = gdp.n_qk_heads * gdp.qk_head_dim
        self.k_dim = gdp.n_qk_heads * gdp.num_householder * gdp.qk_head_dim
        self.v_dim = gdp.n_v_heads * gdp.num_householder * gdp.v_head_dim
        self.o_dim = gdp.n_v_heads * gdp.v_head_dim

        self.wq = ScaledLinear(dim, self.q_dim, has_qscale=False, dtype=dtype)
        self.wk = ScaledLinear(dim, self.k_dim, has_qscale=False, dtype=dtype)
        self.wv = ScaledLinear(dim, self.v_dim, has_qscale=False, dtype=dtype)
        self.wo_gate = ScaledLinear(dim, self.o_dim, has_qscale=False, dtype=dtype)
        self.wo = ScaledLinear(self.o_dim, dim, has_qscale=False, dtype=dtype)
        self.w_decay = ScaledLinear(dim, gdp.n_v_heads, has_qscale=False, dtype=dtype)
        self.w_beta = ScaledLinear(dim, gdp.n_v_heads * gdp.num_householder, has_qscale=False, dtype=dtype)

        self.q_conv1d = nn.Parameter(torch.empty((self.q_dim, gdp.conv_kernel_size), dtype=dtype), requires_grad=False)
        self.k_conv1d = nn.Parameter(torch.empty((self.k_dim, gdp.conv_kernel_size), dtype=dtype), requires_grad=False)
        self.v_conv1d = nn.Parameter(torch.empty((self.v_dim, gdp.conv_kernel_size), dtype=dtype), requires_grad=False)
        self.A_log = nn.Parameter(torch.zeros(gdp.n_v_heads, dtype=dtype), requires_grad=False)
        self.dt_bias = nn.Parameter(torch.zeros(gdp.n_v_heads, dtype=dtype), requires_grad=False)
        self.o_norm_weight = nn.Parameter(torch.ones(self.o_dim, dtype=dtype), requires_grad=False)

    def forward(
        self,
        normed: torch.Tensor,
        *,
        state: GDPState | None = None,
        mode: Literal["recurrent", "chunked"] = "recurrent",
        chunk_size: int = 64,
    ) -> tuple[torch.Tensor, GDPState]:
        t_len = normed.shape[0]
        g = self.gdp

        q_raw = self.wq(normed)
        k_raw = self.wk(normed)
        v_raw = self.wv(normed)
        gate = self.wo_gate(normed)
        decay_logits = self.w_decay(normed)
        beta_logits = self.w_beta(normed).reshape(t_len, g.n_v_heads, g.num_householder)

        mixed_qkv = torch.cat([q_raw, k_raw, v_raw], dim=-1)
        conv_weight = torch.cat([self.q_conv1d, self.k_conv1d, self.v_conv1d], dim=0)
        prev_conv = None if state is None else state.conv_state
        conv_out, new_conv_state = causal_conv1d_silu(mixed_qkv, conv_weight, prev_conv)

        q_c, k_c, v_c = conv_out.split([self.q_dim, self.k_dim, self.v_dim], dim=-1)
        q = q_c.reshape(t_len, g.n_qk_heads, g.qk_head_dim)
        k = k_c.reshape(t_len, g.n_qk_heads, g.num_householder, g.qk_head_dim)
        v = v_c.reshape(t_len, g.n_v_heads, g.num_householder, g.v_head_dim)

        log_decay = compute_gdp_log_decay(self.A_log, decay_logits, self.dt_bias, g.decay_lower_bound)
        beta = torch.sigmoid(beta_logits.float())

        prev_ssm = None if state is None else state.ssm_state
        if mode == "chunked":
            core_out, new_ssm_state = gdp_chunked(q, k, v, log_decay, beta, prev_ssm, chunk_size=chunk_size)
        elif mode == "recurrent":
            core_out, new_ssm_state = gdp_recurrent(q, k, v, log_decay, beta, prev_ssm)
        else:
            raise ValueError(f"Unsupported GDP mode={mode!r}")

        core_flat = core_out.reshape(t_len, self.o_dim)
        gated = rms_norm_gated(
            core_flat,
            gate,
            self.o_norm_weight,
            self.norm_eps,
            group_size=g.v_head_dim,
            norm_before_gate=False,
            activation="silu",
        )
        out = self.wo(gated)
        return out, GDPState(conv_state=new_conv_state, ssm_state=new_ssm_state)


class DSAIndexer(nn.Module):
    """DSA Lightning Indexer (NoPE, FP8 or BF16 key cache)."""

    def __init__(
        self,
        dim: int,
        dsa: DSAConfig,
        *,
        scale_wq_b: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.dsa = dsa
        self.q_input_norm_weight = nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False)
        self.q_input_norm_bias = nn.Parameter(torch.zeros(dim, dtype=dtype), requires_grad=False)
        self.wq_b = ScaledLinear(dim, dsa.n_heads * dsa.head_dim, has_qscale=scale_wq_b, dtype=dtype)
        self.wk = ScaledLinear(dim, dsa.head_dim, has_qscale=False, dtype=dtype)
        self.weights_proj = ScaledLinear(dim, dsa.n_heads, has_qscale=False, dtype=dtype)
        self.k_norm_weight = nn.Parameter(torch.ones(dsa.head_dim, dtype=dtype), requires_grad=False)
        self.k_norm_bias = nn.Parameter(torch.zeros(dsa.head_dim, dtype=dtype), requires_grad=False)

    def forward(
        self,
        normed: torch.Tensor,
        *,
        state: SparseMQAState | None = None,
        core_numerics: CoreNumerics = "bf16",
        quantize_act: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        scores, k_fp8, k_scale, k_bf16 = dsa_indexer_scores(
            normed,
            self.q_input_norm_weight,
            self.q_input_norm_bias,
            self.wq_b.weight,
            self.wk.weight,
            self.k_norm_weight,
            self.k_norm_bias,
            self.weights_proj.weight,
            n_heads=self.dsa.n_heads,
            head_dim=self.dsa.head_dim,
            eps=self.dsa.norm_eps,
            fp8_indexer=self.dsa.fp8_indexer,
            q_amax_floor=self.dsa.fp8_indexer_q_amax_floor,
            k_amax_floor=self.dsa.fp8_indexer_k_amax_floor,
            wq_b_qscale=self.wq_b.qscale_weight,
            core_numerics=core_numerics,
            quantize_act=quantize_act,
            past_k_fp8=None if state is None else state.idx_k_fp8,
            past_k_scale=None if state is None else state.idx_k_scale,
            past_k_bf16=None if state is None else state.idx_k_bf16,
        )
        topk_indices = stable_topk_indices(scores, self.dsa.topk)
        return topk_indices, k_fp8, k_scale, k_bf16


class SparseMQAAttention(nn.Module):
    """DSA Sparse / Dense Causal MQA Attention (`nope="nope"`, `n_kv_heads=1`, `head_dim=256`)."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        dsa: DSAConfig,
        *,
        use_sparse: bool = True,
        has_indexer: bool = True,
        scale_attn: bool = False,
        scale_indexer_q: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if n_kv_heads != 1:
            raise ValueError(f"Sparse MQA requires n_kv_heads=1, got {n_kv_heads}")
        if not use_sparse and has_indexer:
            raise ValueError("SparseMQAAttention requires use_sparse=True when has_indexer=True")
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.dsa = dsa
        self.use_sparse = use_sparse
        self.has_indexer = has_indexer

        self.wq = ScaledLinear(dim, n_heads * head_dim, has_qscale=scale_attn, dtype=dtype)
        self.wk = ScaledLinear(dim, head_dim, has_qscale=scale_attn, dtype=dtype)
        self.wv = ScaledLinear(dim, head_dim, has_qscale=scale_attn, dtype=dtype)
        self.wo = ScaledLinear(n_heads * head_dim, dim, has_qscale=scale_attn, dtype=dtype)
        self.indexer: DSAIndexer | None = (
            DSAIndexer(dim, dsa, scale_wq_b=scale_indexer_q, dtype=dtype) if has_indexer else None
        )

    def forward(
        self,
        normed: torch.Tensor,
        *,
        state: SparseMQAState | None = None,
        shared_topk_indices: torch.Tensor | None = None,
        core_numerics: CoreNumerics = "bf16",
        quantize_act: bool | None = None,
        fp8_kv_cache: bool | None = None,
    ) -> tuple[torch.Tensor, SparseMQAState, torch.Tensor | None]:
        mode = validate_core_numerics(core_numerics)
        t_q = normed.shape[0]
        q = self.wq(normed, core_numerics=mode, quantize_act=quantize_act).reshape(t_q, self.n_heads, self.head_dim)
        k_new = self.wk(normed, core_numerics=mode, quantize_act=quantize_act).reshape(t_q, self.head_dim)
        v_new = self.wv(normed, core_numerics=mode, quantize_act=quantize_act).reshape(t_q, self.head_dim)

        # Compute or reuse top-k indices (`sharing="full"` vs `"shared"`), or run dense causal MQA (`"off"`).
        topk_indices: torch.Tensor | None
        if self.use_sparse:
            if self.indexer is not None:
                topk_indices, idx_k_fp8, idx_k_scale, idx_k_bf16 = self.indexer(
                    normed, state=state, core_numerics=mode, quantize_act=quantize_act
                )
            else:
                if shared_topk_indices is None:
                    raise ValueError(
                        "SparseMQAAttention with use_sparse=True and has_indexer=False requires shared_topk_indices"
                    )
                topk_indices = shared_topk_indices
                idx_k_fp8 = idx_k_scale = idx_k_bf16 = None
        else:
            topk_indices = None
            idx_k_fp8 = idx_k_scale = idx_k_bf16 = None

        # Update KV cache (528-byte FP8 rows when enabled, else BF16).
        use_fp8_kv = self.dsa.fp8_kv_cache if fp8_kv_cache is None else bool(fp8_kv_cache)
        if use_fp8_kv:
            packed_new = quantize_fp8_kv_rows(k_new, v_new, scale_floor=self.dsa.fp8_kv_cache_scale_floor)
            if state is not None and state.kv_fp8 is not None and state.kv_fp8.shape[0] > 0:
                kv_fp8_all = torch.cat([state.kv_fp8, packed_new], dim=0)
            else:
                kv_fp8_all = packed_new
            k_all, v_all = dequantize_fp8_kv_rows(kv_fp8_all, out_dtype=normed.dtype)
            new_state = SparseMQAState(
                kv_fp8=kv_fp8_all,
                idx_k_fp8=idx_k_fp8,
                idx_k_scale=idx_k_scale,
                idx_k_bf16=idx_k_bf16,
            )
        else:
            if state is not None and state.k_bf16 is not None and state.k_bf16.shape[0] > 0:
                assert state.v_bf16 is not None
                k_all = torch.cat([state.k_bf16, k_new], dim=0)
                v_all = torch.cat([state.v_bf16, v_new], dim=0)
            else:
                k_all = k_new
                v_all = v_new
            new_state = SparseMQAState(
                k_bf16=k_all,
                v_bf16=v_all,
                idx_k_fp8=idx_k_fp8,
                idx_k_scale=idx_k_scale,
                idx_k_bf16=idx_k_bf16,
            )

        if self.use_sparse:
            assert topk_indices is not None
            attn_out = sparse_mqa_attention(q, k_all, v_all, topk_indices, sm_scale=self.head_dim ** -0.5)
        else:
            attn_out = dense_mqa_attention(q, k_all, v_all, sm_scale=self.head_dim ** -0.5)
        out = self.wo(
            attn_out.reshape(t_q, self.n_heads * self.head_dim),
            core_numerics=mode,
            quantize_act=quantize_act,
        )
        return out, new_state, topk_indices


class ClampedReLU2FeedForward(nn.Module):
    """Non-gated clamped squared-ReLU FFN (dense `-` layers and MoE shared experts)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        clamp_scale: float = 16.0,
        *,
        has_qscale: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.clamp_scale = float(clamp_scale)
        self.w1 = ScaledLinear(hidden_size, intermediate_size, has_qscale=has_qscale, dtype=dtype)
        self.w2 = ScaledLinear(intermediate_size, hidden_size, has_qscale=has_qscale, dtype=dtype)

    def forward(
        self,
        x: torch.Tensor,
        *,
        core_numerics: CoreNumerics = "bf16",
        quantize_act: bool | None = None,
    ) -> torch.Tensor:
        mode = validate_core_numerics(core_numerics)
        h = self.w1(x, core_numerics=mode, quantize_act=quantize_act)
        # Matches `mlp.py:33-35` (`_clamped_relu2_kernel`): square in FP32, then cast to x.dtype.
        h = clamped_relu2(h, self.clamp_scale, round_before_relu=False)
        return self.w2(h, core_numerics=mode, quantize_act=quantize_act)


class LatentShortcutMoE(nn.Module):
    """Latent MXFP4 Shortcut MoE with `NORMALIZED_SIGMOID` routing & post-combine RMSNorm.

    Stores routed experts natively in packed MXFP4 E2M1 (`U8`) + UE8M0 (`U8`) when
    `packed_mxfp4=True` (or BF16 when `packed_mxfp4=False`), never retaining dense
    dequantized expert caches across calls.
    """

    def __init__(
        self,
        dim: int,
        moe: MoEConfig,
        norm_eps: float,
        clamp_scale: float,
        *,
        uses_wide_residual: bool = True,
        num_residuals: int = 3,
        has_shortcut_norm: bool = True,
        packed_mxfp4: bool = True,
        scale_shared: bool = False,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.moe = moe
        self.norm_eps = norm_eps
        self.clamp_scale = float(clamp_scale)
        self.packed_mxfp4 = packed_mxfp4
        self.has_shortcut_norm = has_shortcut_norm

        self.shortcut_wide_residual: WideResidualReadout | None = (
            WideResidualReadout(num_residuals, dtype=dtype) if uses_wide_residual else None
        )
        self.shortcut_norm_weight: nn.Parameter | None = (
            nn.Parameter(torch.ones(dim, dtype=dtype), requires_grad=False) if has_shortcut_norm else None
        )

        ne = moe.num_experts
        latent = moe.expert_latent_dim
        inter = moe.expert_hidden_dim
        shared_inter = inter * moe.num_shared_experts

        self.gate = ScaledLinear(dim, ne, has_qscale=False, dtype=dtype)
        self.router_biases: nn.Parameter | None = (
            nn.Parameter(torch.zeros(ne, dtype=torch.float32), requires_grad=False)
            if moe.use_load_balancing_bias
            else None
        )
        self.routed_expert_down_proj = ScaledLinear(dim, latent, has_qscale=False, dtype=dtype)
        self.routed_expert_norm_weight = nn.Parameter(torch.ones(latent, dtype=dtype), requires_grad=False)
        self.routed_expert_up_proj = ScaledLinear(latent, dim, has_qscale=False, dtype=dtype)

        if packed_mxfp4:
            self.register_buffer("experts_w1_weight", torch.zeros((ne, inter, latent // 2), dtype=torch.uint8))
            self.register_buffer("experts_w1_scale", torch.full((ne, inter, latent // 32), 127, dtype=torch.uint8))
            self.register_buffer("experts_w2_weight", torch.zeros((ne, latent, inter // 2), dtype=torch.uint8))
            self.register_buffer("experts_w2_scale", torch.full((ne, latent, inter // 32), 127, dtype=torch.uint8))
        else:
            self.register_buffer("experts_w1_weight", torch.zeros((ne, inter, latent), dtype=dtype))
            self.register_buffer("experts_w2_weight", torch.zeros((ne, latent, inter), dtype=dtype))
            self.experts_w1_scale = None
            self.experts_w2_scale = None

        self.shared_experts = ClampedReLU2FeedForward(
            dim, shared_inter, clamp_scale=clamp_scale, has_qscale=scale_shared, dtype=dtype
        )

    def _expert_w1_w2(self, expert_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """On-the-fly temporary dequantization for one active expert (no persistent dense cache)."""
        if self.packed_mxfp4:
            w1 = dequantize_mxfp4_e8m0(
                self.experts_w1_weight[expert_id],
                self.experts_w1_scale[expert_id],
                out_dtype=torch.float32,
            )
            w2 = dequantize_mxfp4_e8m0(
                self.experts_w2_weight[expert_id],
                self.experts_w2_scale[expert_id],
                out_dtype=torch.float32,
            )
            return w1, w2
        return self.experts_w1_weight[expert_id].float(), self.experts_w2_weight[expert_id].float()

    def route(
        self, routed_input_normed: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """`(router_logits FP32, ranking_key, topk_weights, topk_ids)` of the routed input.

        The router computes in FP32 (`moe.py:307-313`: GateLinear force_fp32_compute=True). The
        ranking key is what `sigmoid_bias_routing` selects the top-k by (`sigmoid_bias_keys`).
        """
        router_logits = _linear(routed_input_normed.float(), self.gate.weight.float())
        _, ranking_key = sigmoid_bias_keys(router_logits, self.router_biases, self.moe.router_bias_space)
        topk_weights, topk_ids = sigmoid_bias_routing(
            router_logits,
            self.router_biases,
            self.moe.num_experts_per_tok,
            self.moe.routed_scale,
            self.moe.router_bias_space,
        )
        return router_logits, ranking_key, topk_weights, topk_ids

    def latent_input(
        self,
        routed_input_normed: torch.Tensor,
        *,
        routed_act_quant: RoutedActQuant = "mxfp8",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`(latent_in, latent_in_eff)`: the latent down-projection (768 on Nano, 1536 on Flash) and
        the FP32 expert input (block-32 MXFP8 in `"mxfp8"` mode)."""
        routed_mode = validate_routed_act_quant(routed_act_quant)
        latent_in = self.routed_expert_down_proj(routed_input_normed)  # [T, latent]
        latent_in_eff = (
            dequantize_mxfp8_activations(latent_in) if routed_mode == "mxfp8" else latent_in.float()
        )
        return latent_in, latent_in_eff

    def expert_activation(
        self,
        x_eff: torch.Tensor,
        w1: torch.Tensor,
        *,
        dtype: torch.dtype,
        routed_act_quant: RoutedActQuant = "mxfp8",
    ) -> torch.Tensor:
        """One expert's FC2 input from its FP32 rows `x_eff` and FP32 `w1`; `dtype` is the latent dtype."""
        routed_mode = validate_routed_act_quant(routed_act_quant)
        h = _linear(x_eff, w1).to(dtype)
        # Matches `humming/activation.py:101-105` & `moe.py:197-199`: round tanh-clamped
        # output to BF16 before ReLU, then square in FP32 directly into MXFP8 activation quant.
        h_act = clamped_relu2(
            h,
            self.clamp_scale,
            round_before_relu=True,
            out_dtype=torch.float32 if routed_mode == "mxfp8" else dtype,
        )
        return dequantize_mxfp8_activations(h_act) if routed_mode == "mxfp8" else h_act.float()

    @staticmethod
    def expert_output(h_eff: torch.Tensor, w2: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        """One expert's latent output in `dtype` from its FP32 FC2 input and FP32 `w2`."""
        return _linear(h_eff, w2).to(dtype)

    def expert_forward(
        self,
        x_eff: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        *,
        dtype: torch.dtype,
        routed_act_quant: RoutedActQuant = "mxfp8",
    ) -> torch.Tensor:
        """One expert's latent output `[M_e, latent]` in `dtype` (unweighted)."""
        h_eff = self.expert_activation(x_eff, w1, dtype=dtype, routed_act_quant=routed_act_quant)
        return self.expert_output(h_eff, w2, dtype=dtype)

    def finish_routed(self, combined: torch.Tensor, *, dtype: torch.dtype) -> torch.Tensor:
        """Post-combine latent RMSNorm of the FP32 routed sum in `dtype`, then up-project to model dim."""
        routed_latent = rms_norm(combined.to(dtype), self.routed_expert_norm_weight, self.norm_eps)
        return self.routed_expert_up_proj(routed_latent)

    def forward_routed(
        self,
        routed_input_normed: torch.Tensor,
        *,
        routed_act_quant: RoutedActQuant = "mxfp8",
    ) -> torch.Tensor:
        """Execute routed branch independently (can legally launch in parallel with attention/GDP).

        `routed_act_quant="mxfp8"` (default, Ask #301 W4A8 baseline) dynamically quantizes
        both FC1 input and post-`clamped_relu2` FC2 input via block-32 MXFP8 E4M3 + UE8M0.
        `routed_act_quant="bf16"` executes W4A16 (BF16 activations into MXFP4 expert weights).
        """
        routed_mode = validate_routed_act_quant(routed_act_quant)
        t_len = routed_input_normed.shape[0]
        _, _, topk_weights, topk_ids = self.route(routed_input_normed)
        latent_in, latent_in_eff = self.latent_input(routed_input_normed, routed_act_quant=routed_mode)

        # Sparse dispatch only over active experts in this batch, in ascending expert order.
        combined = torch.zeros((t_len, self.moe.expert_latent_dim), dtype=torch.float32, device=latent_in.device)
        active_experts = torch.unique(topk_ids).tolist()
        for eid in active_experts:
            if eid < 0:
                continue
            tok_idx, slot_idx = torch.where(topk_ids == eid)
            w1, w2 = self._expert_w1_w2(eid)
            y_e = self.expert_forward(
                latent_in_eff[tok_idx], w1, w2, dtype=latent_in.dtype, routed_act_quant=routed_mode
            ).float()  # [M_e, latent]
            w_tok = topk_weights[tok_idx, slot_idx].unsqueeze(-1)
            combined.index_add_(0, tok_idx, y_e * w_tok)
        return self.finish_routed(combined, dtype=latent_in.dtype)

    def forward_shared(
        self,
        ffn_input: torch.Tensor,
        *,
        core_numerics: CoreNumerics = "bf16",
        quantize_act: bool | None = None,
    ) -> torch.Tensor:
        return self.shared_experts(ffn_input, core_numerics=core_numerics, quantize_act=quantize_act)

    def forward(
        self,
        ffn_input: torch.Tensor,
        routed_input_normed: torch.Tensor,
        *,
        core_numerics: CoreNumerics = "bf16",
        quantize_act: bool | None = None,
        routed_act_quant: RoutedActQuant = "mxfp8",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return (
            self.forward_routed(routed_input_normed, routed_act_quant=routed_act_quant),
            self.forward_shared(ffn_input, core_numerics=core_numerics, quantize_act=quantize_act),
        )


class NemoChonkDecoderLayer(nn.Module):
    """One fused ML5 wide-residual decoder block (GDP or DSA mixer + optional Dense/MoE FFN)."""

    def __init__(
        self,
        config: NemoChonkConfig,
        spec: BlockSpec,
        dtype: torch.dtype = torch.bfloat16,
        *,
        core_numerics: CoreNumerics | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.spec = spec
        self.core_numerics: CoreNumerics = validate_core_numerics(
            config.core_numerics if core_numerics is None else core_numerics
        )
        d = config.dim
        s = config.wide_residual.num_residuals
        mf = config.wide_residual.max_forget
        mxfp8 = config.has_mxfp8_core
        scale_attn = mxfp8 and bool(config.quantization and config.quantization.quantize_attn_projections)
        scale_idx_q = mxfp8 and bool(config.quantization and config.quantization.quantize_indexer_q_projection)

        self.attention_norm_weight = nn.Parameter(torch.ones(d, dtype=dtype), requires_grad=False)
        self.attention_wide_residual = WideResidualConnection(s, mf, dtype=dtype)

        if spec.is_gdp:
            self.mixer: GDPAttention | SparseMQAAttention = GDPAttention(d, config.gdp, config.norm_eps, dtype=dtype)
        else:
            self.mixer = SparseMQAAttention(
                d,
                config.n_heads,
                config.n_kv_heads,
                config.head_dim,
                config.dsa,
                use_sparse=spec.use_sparse,
                has_indexer=spec.has_indexer,
                scale_attn=scale_attn,
                scale_indexer_q=scale_idx_q,
                dtype=dtype,
            )

        self.ffn_norm_weight: nn.Parameter | None = None
        self.ffn_wide_residual: WideResidualConnection | None = None
        self.mlp: ClampedReLU2FeedForward | LatentShortcutMoE | None = None
        if spec.has_ffn:
            self.ffn_norm_weight = nn.Parameter(torch.ones(d, dtype=dtype), requires_grad=False)
            self.ffn_wide_residual = WideResidualConnection(s, mf, dtype=dtype)
            if spec.is_moe:
                self.mlp = LatentShortcutMoE(
                    d,
                    config.moe,
                    config.norm_eps,
                    config.squared_relu_tanh_clamp_scale,
                    uses_wide_residual=True,
                    num_residuals=s,
                    has_shortcut_norm=True,
                    packed_mxfp4=config.packed_mxfp4_routed_experts,
                    scale_shared=mxfp8,
                    dtype=dtype,
                )
            else:
                self.mlp = ClampedReLU2FeedForward(
                    d,
                    config.hidden_dim,
                    clamp_scale=config.squared_relu_tanh_clamp_scale,
                    has_qscale=mxfp8,
                    dtype=dtype,
                )

    def forward(
        self,
        residual_streams: torch.Tensor,
        *,
        cache: NemoChonkKVCache | None = None,
        shared_topk_indices: torch.Tensor | None = None,
        gdp_mode: Literal["recurrent", "chunked"] = "recurrent",
        gdp_chunk_size: int = 64,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
        routed_first: bool = False,
        routed_act_quant: RoutedActQuant = "mxfp8",
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one decoder block: `forward_mixer`, the routed branch, then `forward_ffn`.

        `routed_first=True` explicitly executes `shortcut_moe` BEFORE the mixer using the
        pre-attention `residual_streams`, proving mathematical equivalence to sequential order.
        """
        core_mode, use_quantize_act = _resolve_core_numerics(
            self.config, self.core_numerics, core_numerics, quantize_act
        )
        routed_mode = validate_routed_act_quant(routed_act_quant)

        # Both mixer and shortcut MoE read pre-attention residual_streams!
        shortcut_in = self.shortcut_input(residual_streams)
        routed_out: torch.Tensor | None = None
        if routed_first and shortcut_in is not None:
            assert isinstance(self.mlp, LatentShortcutMoE)
            routed_out = self.mlp.forward_routed(shortcut_in, routed_act_quant=routed_mode)

        residual_streams, next_topk = self.forward_mixer(
            residual_streams,
            cache=cache,
            shared_topk_indices=shared_topk_indices,
            gdp_mode=gdp_mode,
            gdp_chunk_size=gdp_chunk_size,
            core_numerics=core_mode,
            quantize_act=use_quantize_act,
        )
        ffn_in = self.ffn_input(residual_streams)
        if shortcut_in is not None and routed_out is None:
            assert isinstance(self.mlp, LatentShortcutMoE)
            routed_out = self.mlp.forward_routed(shortcut_in, routed_act_quant=routed_mode)
        residual_streams = self.forward_ffn(
            residual_streams, ffn_in, routed_out, core_numerics=core_mode, quantize_act=use_quantize_act
        )
        return residual_streams, next_topk

    def shortcut_input(self, residual_streams: torch.Tensor) -> torch.Tensor | None:
        """The shortcut latent MoE's routed input, read from the pre-attention streams; None without one."""
        if not isinstance(self.mlp, LatentShortcutMoE):
            return None
        assert self.mlp.shortcut_wide_residual is not None
        assert self.mlp.shortcut_norm_weight is not None
        return self.mlp.shortcut_wide_residual.read_normed(
            residual_streams, self.mlp.shortcut_norm_weight, self.config.norm_eps
        )

    def forward_mixer(
        self,
        residual_streams: torch.Tensor,
        *,
        cache: NemoChonkKVCache | None = None,
        shared_topk_indices: torch.Tensor | None = None,
        gdp_mode: Literal["recurrent", "chunked"] = "recurrent",
        gdp_chunk_size: int = 64,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The mixer (GDP or DSA Sparse / Dense MQA) and its wide-residual write: `(streams, next_topk)`."""
        core_mode, use_quantize_act = _resolve_core_numerics(
            self.config, self.core_numerics, core_numerics, quantize_act
        )
        attn_in = self.attention_wide_residual.read_normed(
            residual_streams, self.attention_norm_weight, self.config.norm_eps
        )
        next_topk = shared_topk_indices
        if isinstance(self.mixer, GDPAttention):
            prev_gdp = None if cache is None else cache.gdp_states.get(self.spec.block_idx)
            mixer_out, new_gdp = self.mixer(
                attn_in, state=prev_gdp, mode=gdp_mode, chunk_size=gdp_chunk_size
            )
            if cache is not None:
                cache.gdp_states[self.spec.block_idx] = new_gdp
        else:
            prev_mqa = None if cache is None else cache.mqa_states.get(self.spec.block_idx)
            mixer_out, new_mqa, topk_out = self.mixer(
                attn_in,
                state=prev_mqa,
                shared_topk_indices=shared_topk_indices,
                core_numerics=core_mode,
                quantize_act=use_quantize_act,
            )
            if cache is not None:
                cache.mqa_states[self.spec.block_idx] = new_mqa
            if topk_out is not None:
                next_topk = topk_out
        return self.attention_wide_residual.write(residual_streams, mixer_out), next_topk

    def ffn_input(self, residual_streams: torch.Tensor) -> torch.Tensor | None:
        """The FFN input read from the post-mixer streams; None for a block without an FFN."""
        if self.mlp is None:
            return None
        assert self.ffn_wide_residual is not None and self.ffn_norm_weight is not None
        return self.ffn_wide_residual.read_normed(residual_streams, self.ffn_norm_weight, self.config.norm_eps)

    def forward_ffn(
        self,
        residual_streams: torch.Tensor,
        ffn_in: torch.Tensor | None,
        routed_out: torch.Tensor | None = None,
        *,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
    ) -> torch.Tensor:
        """The optional FFN (Dense, or Shortcut Latent MoE with its routed output given) and its write."""
        if self.mlp is None:
            return residual_streams
        assert self.ffn_wide_residual is not None and ffn_in is not None
        core_mode, use_quantize_act = _resolve_core_numerics(
            self.config, self.core_numerics, core_numerics, quantize_act
        )
        if isinstance(self.mlp, LatentShortcutMoE):
            if routed_out is None:
                raise ValueError("a latent MoE block's forward_ffn needs its routed output")
            shared_out = self.mlp.forward_shared(ffn_in, core_numerics=core_mode, quantize_act=use_quantize_act)
            # Match `wide_residual.py:165-173`: accumulate routed + shared in FP32 before write.
            ffn_out = routed_out.float() + shared_out.float()
        else:
            ffn_out = self.mlp(ffn_in, core_numerics=core_mode, quantize_act=use_quantize_act)
        return self.ffn_wide_residual.write(residual_streams, ffn_out)


class NemoChonkModel(nn.Module):
    """NemoChonk decoder trunk (embeddings -> 3-stream wide residual blocks -> readout + norm)."""

    def __init__(
        self,
        config: NemoChonkConfig,
        dtype: torch.dtype = torch.bfloat16,
        *,
        core_numerics: CoreNumerics | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.core_numerics: CoreNumerics = validate_core_numerics(
            config.core_numerics if core_numerics is None else core_numerics
        )
        self.embed_tokens = nn.Parameter(torch.empty((config.vocab_size, config.dim), dtype=dtype), requires_grad=False)
        self.layers = nn.ModuleList(
            [
                NemoChonkDecoderLayer(config, spec, dtype=dtype, core_numerics=self.core_numerics)
                for spec in config.blocks
            ]
        )
        self.wide_residual_readout = WideResidualReadout(config.wide_residual.num_residuals, dtype=dtype)
        self.norm_weight = nn.Parameter(torch.ones(config.dim, dtype=dtype), requires_grad=False)

    def embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids.long(), self.embed_tokens)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        cache: NemoChonkKVCache | None = None,
        gdp_mode: Literal["recurrent", "chunked"] = "recurrent",
        gdp_chunk_size: int = 64,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
        routed_first: bool = False,
        routed_act_quant: RoutedActQuant = "mxfp8",
        return_block_outputs: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:
        if inputs_embeds is None:
            if input_ids is None:
                raise ValueError("Provide either input_ids or inputs_embeds")
            hidden = self.embed(input_ids)
        else:
            hidden = inputs_embeds
        core_mode, use_quantize_act = _resolve_core_numerics(
            self.config, self.core_numerics, core_numerics, quantize_act
        )
        routed_mode = validate_routed_act_quant(routed_act_quant)
        streams = hidden.repeat(1, self.config.wide_residual.num_residuals)
        shared_topk: torch.Tensor | None = None
        block_outputs: list[torch.Tensor] | None = [] if return_block_outputs else None
        for layer in self.layers:
            streams, shared_topk = layer(
                streams,
                cache=cache,
                shared_topk_indices=shared_topk,
                gdp_mode=gdp_mode,
                gdp_chunk_size=gdp_chunk_size,
                core_numerics=core_mode,
                quantize_act=use_quantize_act,
                routed_first=routed_first,
                routed_act_quant=routed_mode,
            )
            if block_outputs is not None:
                block_outputs.append(streams.detach().clone())
        out = self.wide_residual_readout.read_normed(streams, self.norm_weight, self.config.norm_eps)
        if block_outputs is not None:
            return out, block_outputs
        return out


class NemoChonkForCausalLM(nn.Module):
    """Text-only NemoChonk CausalLM with exact FP32 unembedding (`unemb_logits_in_fp32`)."""

    def __init__(
        self,
        config: NemoChonkConfig,
        dtype: torch.dtype = torch.bfloat16,
        *,
        core_numerics: CoreNumerics | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.core_numerics: CoreNumerics = validate_core_numerics(
            config.core_numerics if core_numerics is None else core_numerics
        )
        self.model = NemoChonkModel(config, dtype=dtype, core_numerics=self.core_numerics)
        if config.tied_embeddings:
            self.lm_head_weight = self.model.embed_tokens
        else:
            self.lm_head_weight = nn.Parameter(
                torch.empty((config.vocab_size, config.dim), dtype=dtype), requires_grad=False
            )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.config.unemb_logits_in_fp32:
            return _linear(hidden_states.float(), self.lm_head_weight.float())
        return _linear(hidden_states, self.lm_head_weight)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        inputs_embeds: torch.Tensor | None = None,
        cache: NemoChonkKVCache | None = None,
        gdp_mode: Literal["recurrent", "chunked"] = "recurrent",
        gdp_chunk_size: int = 64,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
        routed_first: bool = False,
        routed_act_quant: RoutedActQuant = "mxfp8",
        return_hidden_states: bool = False,
        return_block_outputs: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, list[torch.Tensor]]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        core_mode, use_quantize_act = _resolve_core_numerics(
            self.config, self.core_numerics, core_numerics, quantize_act
        )
        routed_mode = validate_routed_act_quant(routed_act_quant)
        model_out = self.model(
            input_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            gdp_mode=gdp_mode,
            gdp_chunk_size=gdp_chunk_size,
            core_numerics=core_mode,
            quantize_act=use_quantize_act,
            routed_first=routed_first,
            routed_act_quant=routed_mode,
            return_block_outputs=return_block_outputs,
        )
        if return_block_outputs:
            assert isinstance(model_out, tuple)
            hidden, block_outputs = model_out
        else:
            assert isinstance(model_out, torch.Tensor)
            hidden = model_out
            block_outputs = None
        logits = self.compute_logits(hidden)
        if return_hidden_states and block_outputs is not None:
            return logits, hidden, block_outputs
        if return_hidden_states:
            return logits, hidden
        if block_outputs is not None:
            return logits, block_outputs
        return logits

    @classmethod
    def from_checkpoint(
        cls,
        snapshot: str | Path,
        *,
        device: torch.device | str = "cpu",
        core_numerics: CoreNumerics = "bf16",
    ) -> "NemoChonkForCausalLM":
        """Load the text CausalLM trunk directly from `params.json` + consolidated safetensors."""
        return NemoChonkForConditionalGeneration.from_checkpoint(
            snapshot,
            include_mtp=False,
            include_vision=False,
            device=device,
            core_numerics=core_numerics,
        ).language_model


# ---------------------------------------------------------------------------
# Native 1-Layer MoE MTP (`depth=3`)
# ---------------------------------------------------------------------------

class NemoChonkMTPDecoderLayer(nn.Module):
    """Single-residual-stream Sparse MQA + Latent MoE/Dense decoder block for ML5 MTP."""

    def __init__(
        self,
        config: NemoChonkConfig,
        mtp: MTPConfig,
        dtype: torch.dtype = torch.bfloat16,
        *,
        core_numerics: CoreNumerics | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.mtp = mtp
        self.core_numerics: CoreNumerics = validate_core_numerics(
            config.core_numerics if core_numerics is None else core_numerics
        )
        d = config.dim
        mxfp8 = config.has_mxfp8_core
        scale_attn = mxfp8 and bool(config.quantization and config.quantization.quantize_attn_projections)
        scale_idx_q = mxfp8 and bool(config.quantization and config.quantization.quantize_indexer_q_projection)
        if mtp.dsa is None:
            raise ValueError("NemoChonk MTP requires mtp.dsa config")

        self.attention_norm_weight = nn.Parameter(torch.ones(d, dtype=dtype), requires_grad=False)
        self.ffn_norm_weight = nn.Parameter(torch.ones(d, dtype=dtype), requires_grad=False)
        self.self_attn = SparseMQAAttention(
            d,
            config.n_heads,
            config.n_kv_heads,
            config.head_dim,
            mtp.dsa,
            use_sparse=True,
            has_indexer=True,
            scale_attn=scale_attn,
            scale_indexer_q=scale_idx_q,
            dtype=dtype,
        )
        self.has_shortcut = mtp.shortcut_moe
        if mtp.is_moe:
            self.mlp: LatentShortcutMoE | ClampedReLU2FeedForward = LatentShortcutMoE(
                d,
                config.moe,
                config.norm_eps,
                config.squared_relu_tanh_clamp_scale,
                uses_wide_residual=False,
                has_shortcut_norm=mtp.shortcut_moe,
                packed_mxfp4=config.packed_mxfp4_routed_experts,
                scale_shared=mxfp8,
                dtype=dtype,
            )
        else:
            self.mlp = ClampedReLU2FeedForward(
                d,
                config.hidden_dim,
                clamp_scale=config.squared_relu_tanh_clamp_scale,
                has_qscale=mxfp8,
                dtype=dtype,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        state: SparseMQAState | None = None,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
        routed_act_quant: RoutedActQuant = "mxfp8",
        fp8_kv_cache: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, SparseMQAState]:
        """One MTP block: `forward_mixer`, the routed branch, then `forward_ffn`: `(ffn_out, residual, state)`."""
        core_mode, use_quantize_act = _resolve_core_numerics(
            self.config, self.core_numerics, core_numerics, quantize_act
        )
        routed_mode = validate_routed_act_quant(routed_act_quant)
        residual, routed_in, new_state = self.forward_mixer(
            hidden_states,
            residual,
            state=state,
            core_numerics=core_mode,
            quantize_act=use_quantize_act,
            fp8_kv_cache=fp8_kv_cache,
        )
        routed_out = None
        if routed_in is not None:
            assert isinstance(self.mlp, LatentShortcutMoE)
            routed_out = self.mlp.forward_routed(routed_in, routed_act_quant=routed_mode)
        ffn_out = self.forward_ffn(residual, routed_out, core_numerics=core_mode, quantize_act=use_quantize_act)
        return ffn_out, residual, new_state

    def forward_mixer(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None = None,
        *,
        state: SparseMQAState | None = None,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
        fp8_kv_cache: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, SparseMQAState]:
        """Attention and its residual add: `(residual, routed MoE input or None, state)`."""
        eps = self.config.norm_eps
        core_mode, use_quantize_act = _resolve_core_numerics(
            self.config, self.core_numerics, core_numerics, quantize_act
        )
        if residual is None:
            residual = hidden_states
            normed_attn = rms_norm(hidden_states, self.attention_norm_weight, eps)
        else:
            residual = (hidden_states.float() + residual.float()).to(hidden_states.dtype)
            normed_attn = rms_norm(residual, self.attention_norm_weight, eps)

        shortcut_in = residual if self.has_shortcut else None
        attn_out, new_state, _ = self.self_attn(
            normed_attn,
            state=state,
            core_numerics=core_mode,
            quantize_act=use_quantize_act,
            fp8_kv_cache=fp8_kv_cache,
        )
        residual = (attn_out.float() + residual.float()).to(hidden_states.dtype)

        routed_in: torch.Tensor | None = None
        if isinstance(self.mlp, LatentShortcutMoE):
            if self.has_shortcut:
                assert shortcut_in is not None and self.mlp.shortcut_norm_weight is not None
                routed_in = rms_norm(shortcut_in, self.mlp.shortcut_norm_weight, eps)
            else:
                routed_in = self.ffn_input(residual)
        return residual, routed_in, new_state

    def ffn_input(self, residual: torch.Tensor) -> torch.Tensor:
        """The FFN input of the post-attention residual."""
        return rms_norm(residual, self.ffn_norm_weight, self.config.norm_eps)

    def forward_ffn(
        self,
        residual: torch.Tensor,
        routed_out: torch.Tensor | None = None,
        *,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
    ) -> torch.Tensor:
        """The FFN output (shared + given routed output for a latent MoE) in the residual's dtype."""
        core_mode, use_quantize_act = _resolve_core_numerics(
            self.config, self.core_numerics, core_numerics, quantize_act
        )
        normed_ffn = self.ffn_input(residual)
        if isinstance(self.mlp, LatentShortcutMoE):
            if routed_out is None:
                raise ValueError("a latent MoE MTP block's forward_ffn needs its routed output")
            shared_out = self.mlp.forward_shared(normed_ffn, core_numerics=core_mode, quantize_act=use_quantize_act)
            return (routed_out.float() + shared_out.float()).to(residual.dtype)
        return self.mlp(normed_ffn, core_numerics=core_mode, quantize_act=use_quantize_act)


class NemoChonkMTP(nn.Module):
    """Native sequential MTP drafter (`n_layers=1`, `depth=3`, shared embed/lm_head)."""

    def __init__(
        self,
        config: NemoChonkConfig,
        dtype: torch.dtype = torch.bfloat16,
        *,
        core_numerics: CoreNumerics | None = None,
    ) -> None:
        super().__init__()
        if config.mtp is None:
            raise ValueError("Config has no mtp block")
        self.config = config
        self.mtp = config.mtp
        self.core_numerics: CoreNumerics = validate_core_numerics(
            config.core_numerics if core_numerics is None else core_numerics
        )
        d = config.dim

        if self.mtp.norm_strategy == "megatron":
            self.norm_e_weight: nn.Parameter | None = nn.Parameter(torch.ones(d, dtype=dtype), requires_grad=False)
            self.norm_h_weight: nn.Parameter | None = nn.Parameter(torch.ones(d, dtype=dtype), requires_grad=False)
        else:
            self.norm_e_weight = None
            self.norm_h_weight = None

        self.mtp_linear = ScaledLinear(2 * d, d, has_qscale=config.has_mxfp8_core, dtype=dtype)
        self.layers = nn.ModuleList(
            [
                NemoChonkMTPDecoderLayer(config, self.mtp, dtype=dtype, core_numerics=self.core_numerics)
                for _ in range(self.mtp.n_layers)
            ]
        )
        self.mtp_norm_weight = nn.Parameter(torch.ones(d, dtype=dtype), requires_grad=False)

    def forward(
        self,
        inputs_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        state: MTPState | None = None,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
        routed_act_quant: RoutedActQuant = "mxfp8",
        fp8_kv_cache: bool | None = None,
    ) -> torch.Tensor:
        """One sequential MTP pass producing the next hidden state `[T, D]`."""
        eps = self.config.norm_eps
        core_mode, use_quantize_act = _resolve_core_numerics(
            self.config, self.core_numerics, core_numerics, quantize_act
        )
        routed_mode = validate_routed_act_quant(routed_act_quant)
        e = inputs_embeds
        h = hidden_states
        if self.norm_e_weight is not None:
            assert self.norm_h_weight is not None
            e = rms_norm(e, self.norm_e_weight, eps)
            h = rms_norm(h, self.norm_h_weight, eps)
        x = self.mtp_linear(
            torch.cat([e, h], dim=-1), core_numerics=core_mode, quantize_act=use_quantize_act
        )
        residual: torch.Tensor | None = None
        for idx, layer in enumerate(self.layers):
            prev = None if state is None else state.layer_states.get(idx)
            x, residual, new_layer_state = layer(
                x,
                residual,
                state=prev,
                core_numerics=core_mode,
                quantize_act=use_quantize_act,
                routed_act_quant=routed_mode,
                fp8_kv_cache=fp8_kv_cache,
            )
            if state is not None:
                state.layer_states[idx] = new_layer_state
        if residual is not None:
            x = (x.float() + residual.float()).to(x.dtype)
        return rms_norm(x, self.mtp_norm_weight, eps)

    def draft_rollout(
        self,
        lm: NemoChonkForCausalLM,
        last_hidden: torch.Tensor,
        next_token_id: torch.Tensor,
        *,
        steps: int | None = None,
        state: MTPState | None = None,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
        routed_act_quant: RoutedActQuant = "mxfp8",
        fp8_kv_cache: bool | None = None,
    ) -> tuple[list[int], list[torch.Tensor]]:
        """Greedy sequential rollout of `steps` (default `mtp.depth = 3`) draft tokens."""
        n_steps = self.mtp.depth if steps is None else steps
        rollout_state = MTPState() if state is None else state
        cur_h = last_hidden.reshape(1, -1)
        cur_tok = next_token_id.reshape(1)
        draft_ids: list[int] = []
        draft_logits: list[torch.Tensor] = []
        for _ in range(n_steps):
            emb = lm.model.embed(cur_tok)
            cur_h = self.forward(
                emb,
                cur_h,
                state=rollout_state,
                core_numerics=core_numerics,
                quantize_act=quantize_act,
                routed_act_quant=routed_act_quant,
                fp8_kv_cache=fp8_kv_cache,
            )
            logits = lm.compute_logits(cur_h)
            tok = int(logits.argmax(dim=-1).item())
            draft_ids.append(tok)
            draft_logits.append(logits[0])
            cur_tok = torch.tensor([tok], dtype=torch.long, device=cur_h.device)
        return draft_ids, draft_logits


# ---------------------------------------------------------------------------
# Pixtral 30L Vision Tower + Patch Merger + GELU-tanh Adapter
# ---------------------------------------------------------------------------

class PixtralVisionBlock(nn.Module):
    """One Pixtral ViT transformer block (2D RoPE full attention + SwiGLU FFN, RMSNorm eps=1e-5)."""

    def __init__(self, v: VisionConfig, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        vh = v.hidden_size
        vi = v.intermediate_size
        self.num_heads = v.num_attention_heads
        self.head_dim = vh // v.num_attention_heads
        self.eps = 1e-5

        self.attention_norm_weight = nn.Parameter(torch.ones(vh, dtype=dtype), requires_grad=False)
        self.wq = nn.Parameter(torch.empty((vh, vh), dtype=dtype), requires_grad=False)
        self.wk = nn.Parameter(torch.empty((vh, vh), dtype=dtype), requires_grad=False)
        self.wv = nn.Parameter(torch.empty((vh, vh), dtype=dtype), requires_grad=False)
        self.wo = nn.Parameter(torch.empty((vh, vh), dtype=dtype), requires_grad=False)

        self.ffn_norm_weight = nn.Parameter(torch.ones(vh, dtype=dtype), requires_grad=False)
        self.w1 = nn.Parameter(torch.empty((vi, vh), dtype=dtype), requires_grad=False)
        self.w2 = nn.Parameter(torch.empty((vh, vi), dtype=dtype), requires_grad=False)
        self.w3 = nn.Parameter(torch.empty((vi, vh), dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        # x: [1, N, vh], freqs_cis: [N, head_dim // 2, 2]
        n = x.shape[1]
        h = rms_norm(x, self.attention_norm_weight, self.eps)
        q = F.linear(h.float(), self.wq.float()).to(x.dtype).reshape(1, n, self.num_heads, self.head_dim)
        k = F.linear(h.float(), self.wk.float()).to(x.dtype).reshape(1, n, self.num_heads, self.head_dim)
        v = F.linear(h.float(), self.wv.float()).to(x.dtype).reshape(1, n, self.num_heads, self.head_dim)
        q, k = apply_pixtral_rotary_2d(q, k, freqs_cis)
        # Full bidirectional attention per image.
        scale = self.head_dim ** -0.5
        scores = torch.einsum("bnhd,bmhd->bhnm", q.float(), k.float()) * scale
        probs = torch.softmax(scores, dim=-1)
        attn_out = torch.einsum("bhnm,bmhd->bnhd", probs, v.float()).to(x.dtype).reshape(1, n, -1)
        x = (x.float() + F.linear(attn_out.float(), self.wo.float())).to(x.dtype)

        h2 = rms_norm(x, self.ffn_norm_weight, self.eps)
        gate = F.silu(F.linear(h2.float(), self.w1.float()))
        up = F.linear(h2.float(), self.w3.float())
        ffn_out = F.linear((gate * up).to(x.dtype).float(), self.w2.float())
        return (x.float() + ffn_out).to(x.dtype)


class PixtralVisionEncoder(nn.Module):
    """Pixtral 30L Vision tower + pre-projector RMSNorm + 2x2 patch merger + GELU-tanh adapter.

    Exact delta vs CuteAFD's `mistral_large4` Pixtral tower:
      1. Text projection output dim `d` is `3072` (Nano) or `5632` (Flash), not `6144` (ML4).
      2. `vision_language_adapter` uses `GELU(approximate="tanh")` (`projector_gelu_tanh_approximate=True`).
      3. `pre_mm_projector_norm` uses `text_config.norm_eps` (`1e-5`, matching `model.py:1249-1252`).
    """

    def __init__(
        self,
        vision: VisionConfig,
        text_dim: int,
        text_norm_eps: float = 1e-5,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.vision = vision
        self.text_dim = text_dim
        self.text_norm_eps = text_norm_eps
        vh = vision.hidden_size
        merge = vision.spatial_merge_size

        self.patch_conv = nn.Parameter(
            torch.empty((vh, vision.num_channels, vision.patch_size, vision.patch_size), dtype=dtype),
            requires_grad=False,
        )
        self.ln_pre_weight = nn.Parameter(torch.ones(vh, dtype=dtype), requires_grad=False)
        self.layers = nn.ModuleList([PixtralVisionBlock(vision, dtype=dtype) for _ in range(vision.num_hidden_layers)])
        self.pre_mm_projector_norm_weight: nn.Parameter | None = (
            nn.Parameter(torch.ones(vh, dtype=dtype), requires_grad=False)
            if vision.add_pre_mm_projector_layer_norm
            else None
        )
        self.patch_merger_weight = nn.Parameter(torch.empty((vh, vh * merge * merge), dtype=dtype), requires_grad=False)
        self.adapter_w_in = nn.Parameter(torch.empty((text_dim, vh), dtype=dtype), requires_grad=False)
        self.adapter_w_out = nn.Parameter(torch.empty((text_dim, text_dim), dtype=dtype), requires_grad=False)
        if vision.adapter_bias:
            self.adapter_w_in_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(text_dim, dtype=dtype), requires_grad=False
            )
            self.adapter_w_out_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(text_dim, dtype=dtype), requires_grad=False
            )
        else:
            self.adapter_w_in_bias = None
            self.adapter_w_out_bias = None

    def forward(self, images: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Encode a sequence of `[C, H, W]` images into `[H_m * W_m, text_dim]` embeddings."""
        ps = self.vision.patch_size
        head_dim = self.vision.hidden_size // self.vision.num_attention_heads
        gelu_approx = "tanh" if self.vision.projector_gelu_tanh_approximate else "none"
        b_in = None if self.adapter_w_in_bias is None else self.adapter_w_in_bias.float()
        b_out = None if self.adapter_w_out_bias is None else self.adapter_w_out_bias.float()
        outputs: list[torch.Tensor] = []

        for img in images:
            if img.ndim != 3 or img.shape[0] != self.vision.num_channels:
                raise ValueError(f"Expected image [C, H, W], got {tuple(img.shape)}")
            patches = F.conv2d(
                img.unsqueeze(0).float(), self.patch_conv.float(), stride=ps
            ).to(self.patch_conv.dtype)  # [1, vh, H_p, W_p]
            _, vh, hp, wp = patches.shape
            seq = patches.flatten(2).transpose(1, 2)  # [1, hp*wp, vh]
            seq = rms_norm(seq, self.ln_pre_weight, 1e-5)

            freqs = pixtral_freqs_cis_2d(head_dim, hp, wp, theta=self.vision.rope_theta, device=img.device)
            freqs_flat = freqs.reshape(hp * wp, head_dim // 2, 2)
            for layer in self.layers:
                seq = layer(seq, freqs_flat)

            feats = seq.squeeze(0)  # [hp*wp, vh]
            if self.pre_mm_projector_norm_weight is not None:
                feats = rms_norm(feats, self.pre_mm_projector_norm_weight, self.text_norm_eps)
            merged = pixtral_patch_merge(feats, [(hp, wp)], spatial_merge_size=self.vision.spatial_merge_size)
            merged = F.linear(merged.float(), self.patch_merger_weight.float()).to(feats.dtype)
            proj = F.linear(merged.float(), self.adapter_w_in.float(), b_in)
            proj = F.gelu(proj, approximate=gelu_approx).to(feats.dtype)
            proj = F.linear(proj.float(), self.adapter_w_out.float(), b_out).to(feats.dtype)
            outputs.append(proj)
        return outputs


# ---------------------------------------------------------------------------
# Top-Level Multimodal + MTP Wrapper + Consolidated Checkpoint Loader
# ---------------------------------------------------------------------------

class NemoChonkForConditionalGeneration(nn.Module):
    """Complete NemoChonk reference (Text CausalLM + Native MTP + Pixtral 30L Vision)."""

    def __init__(
        self,
        config: NemoChonkConfig,
        *,
        include_mtp: bool = True,
        include_vision: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        core_numerics: CoreNumerics | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.core_numerics: CoreNumerics = validate_core_numerics(
            config.core_numerics if core_numerics is None else core_numerics
        )
        self.language_model = NemoChonkForCausalLM(
            config, dtype=dtype, core_numerics=self.core_numerics
        )
        self.mtp: NemoChonkMTP | None = (
            NemoChonkMTP(config, dtype=dtype, core_numerics=self.core_numerics)
            if include_mtp and config.mtp is not None
            else None
        )
        self.vision_encoder: PixtralVisionEncoder | None = (
            PixtralVisionEncoder(config.vision, config.dim, config.norm_eps, dtype=dtype)
            if include_vision and config.vision is not None
            else None
        )

    def embed_multimodal(self, images: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Encode `[C, H, W]` images into `[H_m * W_m, dim]` embeddings."""
        if isinstance(images, torch.Tensor):
            raise TypeError("images must be a sequence of [C, H, W] tensors, not a single Tensor")
        if self.vision_encoder is None:
            raise ValueError("Cannot encode images: vision_encoder is not enabled on this model")
        return self.vision_encoder(images)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor | None = None,
        *,
        images: Sequence[torch.Tensor] | None = None,
        inputs_embeds: torch.Tensor | None = None,
        cache: NemoChonkKVCache | None = None,
        gdp_mode: Literal["recurrent", "chunked"] = "recurrent",
        gdp_chunk_size: int = 64,
        core_numerics: CoreNumerics | None = None,
        quantize_act: bool | None = None,
        routed_first: bool = False,
        routed_act_quant: RoutedActQuant = "mxfp8",
        return_hidden_states: bool = False,
        return_block_outputs: bool = False,
    ) -> (
        torch.Tensor
        | tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, list[torch.Tensor]]
        | tuple[torch.Tensor, torch.Tensor, list[torch.Tensor]]
    ):
        """Run text-only or multimodal conditional generation forward pass.

        When `images` is `None`, delegates directly to `self.language_model`.
        When `images` is provided, encodes each `[C, H, W]` image via `PixtralVisionEncoder`
        and splices the resulting embeddings into token embeddings at validated
        `config.vision.image_token_id` placeholder positions.
        """
        effective_core_numerics = validate_core_numerics(
            self.core_numerics if core_numerics is None else core_numerics
        )
        if images is None:
            return self.language_model(
                input_ids,
                inputs_embeds=inputs_embeds,
                cache=cache,
                gdp_mode=gdp_mode,
                gdp_chunk_size=gdp_chunk_size,
                core_numerics=effective_core_numerics,
                quantize_act=quantize_act,
                routed_first=routed_first,
                routed_act_quant=routed_act_quant,
                return_hidden_states=return_hidden_states,
                return_block_outputs=return_block_outputs,
            )

        if isinstance(images, torch.Tensor):
            raise TypeError("images must be a sequence of [C, H, W] tensors, not a single Tensor")

        if len(images) == 0:
            if input_ids is not None and self.config.vision is not None:
                image_token_id = self.config.vision.image_token_id
                num_placeholders = int((input_ids == image_token_id).sum().item())
                if num_placeholders != 0:
                    raise ValueError(
                        f"Image placeholder count mismatch: found {num_placeholders} "
                        f"image_token_id ({image_token_id}) positions in input_ids, but 0 images were passed"
                    )
            return self.language_model(
                input_ids,
                inputs_embeds=inputs_embeds,
                cache=cache,
                gdp_mode=gdp_mode,
                gdp_chunk_size=gdp_chunk_size,
                core_numerics=effective_core_numerics,
                quantize_act=quantize_act,
                routed_first=routed_first,
                routed_act_quant=routed_act_quant,
                return_hidden_states=return_hidden_states,
                return_block_outputs=return_block_outputs,
            )

        if self.vision_encoder is None or self.config.vision is None:
            raise ValueError("images were passed, but vision_encoder is not enabled on this model")
        if input_ids is None:
            raise ValueError(
                "input_ids is required when images are passed so image_token_id placeholders can be located"
            )
        if input_ids.ndim != 1:
            raise ValueError(f"Expected 1D input_ids [T], got shape {tuple(input_ids.shape)}")

        image_token_id = self.config.vision.image_token_id
        mask = input_ids == image_token_id
        num_placeholders = int(mask.sum().item())
        encoded_images = self.vision_encoder(images)
        img_embeds = torch.cat(encoded_images, dim=0)
        num_img_tokens = int(img_embeds.shape[0])
        if num_placeholders != num_img_tokens:
            raise ValueError(
                f"Image placeholder count mismatch: found {num_placeholders} "
                f"image_token_id ({image_token_id}) positions in input_ids, "
                f"but encoded images produced {num_img_tokens} embeddings"
            )

        if inputs_embeds is None:
            merged_embeds = self.language_model.model.embed(input_ids).clone()
        else:
            if inputs_embeds.shape != (input_ids.shape[0], self.config.dim):
                raise ValueError(
                    f"Expected inputs_embeds shape {(input_ids.shape[0], self.config.dim)}, "
                    f"got {tuple(inputs_embeds.shape)}"
                )
            merged_embeds = inputs_embeds.clone()
        merged_embeds[mask] = img_embeds.to(device=merged_embeds.device, dtype=merged_embeds.dtype)

        return self.language_model(
            None,
            inputs_embeds=merged_embeds,
            cache=cache,
            gdp_mode=gdp_mode,
            gdp_chunk_size=gdp_chunk_size,
            core_numerics=effective_core_numerics,
            quantize_act=quantize_act,
            routed_first=routed_first,
            routed_act_quant=routed_act_quant,
            return_hidden_states=return_hidden_states,
            return_block_outputs=return_block_outputs,
        )

    def checkpoint_tensor_bindings(self) -> dict[str, torch.Tensor]:
        """Map every consolidated checkpoint tensor name to its live Parameter/Buffer tensor."""
        bindings: dict[str, torch.Tensor] = {}

        def bind(name: str, tensor: torch.Tensor) -> None:
            if name in bindings:
                raise ValueError(f"Duplicate binding for {name}")
            bindings[name] = tensor

        def bind_linear(prefix: str, mod: ScaledLinear) -> None:
            bind(f"{prefix}.weight", mod.weight)
            if mod.qscale_weight is not None:
                bind(f"{prefix}.qscale_weight", mod.qscale_weight)

        def bind_wide_conn(prefix: str, conn: WideResidualConnection) -> None:
            bind(f"{prefix}.reader.read_logit", conn.read_logit)
            bind(f"{prefix}.writer.write_logit", conn.write_logit)
            bind(f"{prefix}.writer.discount.retention_logit", conn.retention_logit)

        def bind_indexer(prefix: str, idx: DSAIndexer) -> None:
            bind(f"{prefix}.q_input_norm.weight", idx.q_input_norm_weight)
            bind(f"{prefix}.q_input_norm.bias", idx.q_input_norm_bias)
            bind_linear(f"{prefix}.wq_b", idx.wq_b)
            bind_linear(f"{prefix}.wk", idx.wk)
            bind_linear(f"{prefix}.weights_proj", idx.weights_proj)
            bind(f"{prefix}.k_norm.weight", idx.k_norm_weight)
            bind(f"{prefix}.k_norm.bias", idx.k_norm_bias)

        def bind_moe(prefix: str, moe: LatentShortcutMoE, ffn_norm_w: torch.Tensor, ffn_wr: WideResidualConnection | None) -> None:
            bind(f"{prefix}.ffn_norm.weight", ffn_norm_w)
            if ffn_wr is not None:
                bind_wide_conn(f"{prefix}.ffn_connection", ffn_wr)
            if moe.shortcut_wide_residual is not None:
                bind(f"{prefix}.shortcut_moe_reader.read_logit", moe.shortcut_wide_residual.read_logit)
            if moe.shortcut_norm_weight is not None:
                bind(f"{prefix}.shortcut_moe_pre_norm.weight", moe.shortcut_norm_weight)
            bind_linear(f"{prefix}.gate", moe.gate)
            if moe.router_biases is not None:
                bind(f"{prefix}.router_biases", moe.router_biases)
            bind_linear(f"{prefix}.routed_expert_down_proj", moe.routed_expert_down_proj)
            bind(f"{prefix}.routed_expert_norm.weight", moe.routed_expert_norm_weight)
            bind_linear(f"{prefix}.routed_expert_up_proj", moe.routed_expert_up_proj)
            bind_linear(f"{prefix}.shared_experts.w1", moe.shared_experts.w1)
            bind_linear(f"{prefix}.shared_experts.w2", moe.shared_experts.w2)
            for e in range(moe.moe.num_experts):
                bind(f"{prefix}.experts.{e}.w1.weight", moe.experts_w1_weight[e])
                bind(f"{prefix}.experts.{e}.w2.weight", moe.experts_w2_weight[e])
                if moe.packed_mxfp4:
                    assert moe.experts_w1_scale is not None and moe.experts_w2_scale is not None
                    bind(f"{prefix}.experts.{e}.w1.weight_scale", moe.experts_w1_scale[e])
                    bind(f"{prefix}.experts.{e}.w2.weight_scale", moe.experts_w2_scale[e])

        lm = self.language_model
        bind("tok_embeddings.weight", lm.model.embed_tokens)
        bind("wide_residual_readout.read_logit", lm.model.wide_residual_readout.read_logit)
        bind("norm.weight", lm.model.norm_weight)
        if not self.config.tied_embeddings:
            bind("output.weight", lm.lm_head_weight)

        for layer in lm.model.layers:
            assert isinstance(layer, NemoChonkDecoderLayer)
            spec = layer.spec
            mp = f"layers.{spec.mixer_sublayer_idx}"
            bind(f"{mp}.attention_norm.weight", layer.attention_norm_weight)
            bind_wide_conn(f"{mp}.attention_connection", layer.attention_wide_residual)
            if isinstance(layer.mixer, GDPAttention):
                m = layer.mixer
                bind_linear(f"{mp}.attention.wq", m.wq)
                bind_linear(f"{mp}.attention.wk", m.wk)
                bind_linear(f"{mp}.attention.wv", m.wv)
                bind_linear(f"{mp}.attention.wo_gate", m.wo_gate)
                bind_linear(f"{mp}.attention.wo", m.wo)
                bind_linear(f"{mp}.attention.w_decay", m.w_decay)
                bind_linear(f"{mp}.attention.w_beta", m.w_beta)
                bind(f"{mp}.attention.q_conv1d.weight", m.q_conv1d)
                bind(f"{mp}.attention.k_conv1d.weight", m.k_conv1d)
                bind(f"{mp}.attention.v_conv1d.weight", m.v_conv1d)
                bind(f"{mp}.attention.decay.A_log", m.A_log)
                bind(f"{mp}.attention.decay.dt_bias", m.dt_bias)
                bind(f"{mp}.attention.o_norm.weight", m.o_norm_weight)
            else:
                m = layer.mixer
                bind_linear(f"{mp}.attention.wq", m.wq)
                bind_linear(f"{mp}.attention.wk", m.wk)
                bind_linear(f"{mp}.attention.wv", m.wv)
                bind_linear(f"{mp}.attention.wo", m.wo)
                if m.indexer is not None:
                    bind_indexer(f"{mp}.attention.indexer", m.indexer)

            if isinstance(layer.mlp, LatentShortcutMoE):
                assert layer.ffn_norm_weight is not None
                bind_moe(mp, layer.mlp, layer.ffn_norm_weight, layer.ffn_wide_residual)
            elif isinstance(layer.mlp, ClampedReLU2FeedForward):
                assert spec.ffn_sublayer_idx is not None
                assert layer.ffn_norm_weight is not None and layer.ffn_wide_residual is not None
                fp = f"layers.{spec.ffn_sublayer_idx}"
                bind(f"{fp}.ffn_norm.weight", layer.ffn_norm_weight)
                bind_wide_conn(f"{fp}.ffn_connection", layer.ffn_wide_residual)
                bind_linear(f"{fp}.ffn.ffn.w1", layer.mlp.w1)
                bind_linear(f"{fp}.ffn.ffn.w2", layer.mlp.w2)

        if self.mtp is not None:
            if self.mtp.norm_e_weight is not None:
                assert self.mtp.norm_h_weight is not None
                bind("mtp_norm_e.weight", self.mtp.norm_e_weight)
                bind("mtp_norm_h.weight", self.mtp.norm_h_weight)
            bind_linear("mtp_linear", self.mtp.mtp_linear)
            bind("mtp_norm.weight", self.mtp.mtp_norm_weight)
            for idx, layer in enumerate(self.mtp.layers):
                assert isinstance(layer, NemoChonkMTPDecoderLayer)
                p = f"mtp_layers.{idx}"
                bind(f"{p}.attention_norm.weight", layer.attention_norm_weight)
                bind_linear(f"{p}.attention.wq", layer.self_attn.wq)
                bind_linear(f"{p}.attention.wk", layer.self_attn.wk)
                bind_linear(f"{p}.attention.wv", layer.self_attn.wv)
                bind_linear(f"{p}.attention.wo", layer.self_attn.wo)
                if layer.self_attn.indexer is not None:
                    bind_indexer(f"{p}.attention.indexer", layer.self_attn.indexer)
                if isinstance(layer.mlp, LatentShortcutMoE):
                    bind_moe(p, layer.mlp, layer.ffn_norm_weight, None)
                else:
                    bind(f"{p}.ffn_norm.weight", layer.ffn_norm_weight)
                    bind_linear(f"{p}.ffn.ffn.w1", layer.mlp.w1)
                    bind_linear(f"{p}.ffn.ffn.w2", layer.mlp.w2)

        if self.vision_encoder is not None:
            ve = self.vision_encoder
            bind("vision_encoder.patch_conv.weight", ve.patch_conv)
            bind("vision_encoder.ln_pre.weight", ve.ln_pre_weight)
            for idx, blk in enumerate(ve.layers):
                assert isinstance(blk, PixtralVisionBlock)
                vp = f"vision_encoder.transformer.layers.{idx}"
                bind(f"{vp}.attention_norm.weight", blk.attention_norm_weight)
                bind(f"{vp}.attention.wq.weight", blk.wq)
                bind(f"{vp}.attention.wk.weight", blk.wk)
                bind(f"{vp}.attention.wv.weight", blk.wv)
                bind(f"{vp}.attention.wo.weight", blk.wo)
                bind(f"{vp}.ffn_norm.weight", blk.ffn_norm_weight)
                bind(f"{vp}.feed_forward.w1.weight", blk.w1)
                bind(f"{vp}.feed_forward.w2.weight", blk.w2)
                bind(f"{vp}.feed_forward.w3.weight", blk.w3)
            if ve.pre_mm_projector_norm_weight is not None:
                bind("pre_mm_projector_norm.weight", ve.pre_mm_projector_norm_weight)
            bind("patch_merger.merging_layer.weight", ve.patch_merger_weight)
            bind("vision_language_adapter.w_in.weight", ve.adapter_w_in)
            bind("vision_language_adapter.w_out.weight", ve.adapter_w_out)
            if ve.adapter_w_in_bias is not None:
                assert ve.adapter_w_out_bias is not None
                bind("vision_language_adapter.w_in.bias", ve.adapter_w_in_bias)
                bind("vision_language_adapter.w_out.bias", ve.adapter_w_out_bias)

        return bindings

    @classmethod
    def from_checkpoint(
        cls,
        snapshot: str | Path,
        *,
        include_mtp: bool = True,
        include_vision: bool = True,
        device: torch.device | str = "cpu",
        core_numerics: CoreNumerics = "bf16",
    ) -> "NemoChonkForConditionalGeneration":
        """Load a full NemoChonk checkpoint directly from `params.json` + consolidated safetensors."""
        validated_mode = validate_core_numerics(core_numerics)
        ckpt = Checkpoint(snapshot)
        cfg = NemoChonkConfig.from_file(Path(snapshot) / "params.json", core_numerics=validated_mode)
        with torch.device(device):
            model = cls(
                cfg,
                include_mtp=include_mtp,
                include_vision=include_vision,
                core_numerics=validated_mode,
            )
        bindings = model.checkpoint_tensor_bindings()
        actual_keys = ckpt.keys()
        expected_keys = set(bindings.keys())
        missing = sorted(expected_keys - actual_keys)
        if missing:
            raise KeyError(f"Checkpoint {snapshot} missing {len(missing)} expected keys: {missing[:8]}")
        ckpt.load_into_bindings(bindings)
        return model
