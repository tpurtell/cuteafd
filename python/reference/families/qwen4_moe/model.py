"""Pinned Qwen4 MoE F32 source adapter. No serving or checkpoint conversion.

The official text classes are loaded layer-by-layer; only geometry and ordered
expert reduction are adapted. Live sparse and full-model proofs are Stage 2,
not implied by the component contract tests.
"""
from __future__ import annotations

from contextlib import contextmanager
import os

from . import sources

PREFIX = "model.language_model."
PLE = "ple.ple_embedding.ngram_embedding."
EXPERTS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
SHARD_ROWS = 1_250_028
ROWS = 128


def configure_f32():
    # Set before any CUDA context; a conflicting pre-existing value is unsafe.
    if os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8") != ":4096:8":
        raise ValueError("conflicting cuBLAS determinism configuration")
    if os.environ.setdefault("USE_HUB_KERNELS", "0") != "0":
        raise ValueError("reference requires vendor eager fallbacks, not hub kernels")
    import torch
    if torch.is_autocast_enabled("cpu") or torch.is_autocast_enabled("cuda"):
        raise ValueError("reference cannot run under autocast")
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return {"dtype": "float32", "matmul_precision": "highest", "torch_matmul_tf32": False,
            "cudnn_tf32": False, "deterministic_algorithms": True, "cudnn_deterministic": True,
            "cudnn_benchmark": False, "cublas_workspace_config": ":4096:8"}


def ordered_experts(experts, hidden_states, top_k_index, top_k_weights):
    """Official expert math; each routed token has one contribution per expert."""
    import torch
    import torch.nn.functional as F
    if hidden_states.dtype != torch.float32 or top_k_weights.dtype != torch.float32:
        raise ValueError("non-F32 routed expert arithmetic")
    result = torch.zeros_like(hidden_states)
    for expert in range(experts.num_experts):
        token, slot = torch.where(top_k_index == expert)
        if not token.numel():
            continue
        if token.unique().numel() != token.numel():
            raise ValueError("duplicate expert route for one token")
        gate, up = F.linear(hidden_states[token], experts.gate_up_proj[expert]).chunk(2, dim=-1)
        value = F.linear(experts.act_fn(gate) * up, experts.down_proj[expert])
        # Unique token indices, sequential expert ID order; no atomic index_add.
        result[token] = result[token] + value * top_k_weights[token, slot, None]
    return result


def record_demand_read(checkpoint, owner, count, seconds):
    """Aggregate exact requested bytes, not file-cache residency or I/O estimates."""
    checkpoint.read_bytes += count
    checkpoint.read_seconds += seconds
    if not hasattr(checkpoint, "qwen4_demand_reads"):
        checkpoint.qwen4_demand_reads = {}
    row = checkpoint.qwen4_demand_reads.setdefault(owner, {"bytes": 0, "seconds": 0.0, "reads": 0})
    row["bytes"] += count
    row["seconds"] += seconds
    row["reads"] += 1


class LazyExperts:
    """Read one routed BF16 slab; own only its promoted F32 result.

    Keep no full-stack tensor or mmap handle across expert calls. Closing a
    mapping releases our ownership, not the shared backing inode's page cache.
    """

    def __init__(self, checkpoint, name, device):
        shard, descriptor = checkpoint.descriptor(name)
        self.shape = tuple(descriptor["shape"])
        if len(self.shape) != 3 or descriptor["dtype"] != "BF16":
            raise ValueError("expected original BF16 expert stack")
        self.path = checkpoint.snapshot / shard
        self.name, self.device, self.checkpoint = name, device, checkpoint

    def __getitem__(self, index):
        import time
        import torch
        from safetensors import safe_open
        if type(index) is not int or not 0 <= index < self.shape[0]:
            raise IndexError("expert index out of range")
        start = time.monotonic()
        with safe_open(str(self.path), framework="pt", device="cpu") as handle:
            view = handle.get_slice(self.name)
            stored = view[index:index + 1]
            if stored.dtype != torch.bfloat16 or tuple(stored.shape) != (1, *self.shape[1:]):
                raise ValueError("original BF16 routed slab differs")
            read_bytes = stored.numel() * stored.element_size()
            # Same CPU BF16 -> F32 promotion then device transfer as prior
            # MuseLazyExperts. No precision or reduction-order change.
            value = stored[0].to(torch.float32)
            del stored, view
        value = value.to(self.device)
        record_demand_read(self.checkpoint, "expert", read_bytes, time.monotonic() - start)
        return value


def lazy_ple(checkpoint, prefix, rows, dim, device):
    """Qwen3.8's LazyNgramTable pattern, with exact Qwen4 BF16 shard geometry.

    Only gathered native IDs are read, no shared-cache eviction, and no FP8
    scale or intermediate BF16 rounding beyond the stored values.
    """
    import torch
    from safetensors import safe_open

    class Table(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.empty(0, device=device, dtype=torch.float32)

        def forward(self, ids):
            import time
            unique, inverse = torch.unique(ids.reshape(-1).cpu(), return_inverse=True)
            if not unique.numel() or int(unique.min()) < 0 or int(unique.max()) >= rows:
                raise ValueError("PLE IDs out of original table range")
            out = torch.empty((unique.numel(), dim), dtype=torch.float32)
            for shard in torch.unique(unique // SHARD_ROWS).tolist():
                pick = (unique // SHARD_ROWS == shard).nonzero().flatten()
                name = f"{prefix}shard_{shard}.weight"
                with safe_open(str(checkpoint.snapshot / checkpoint.index[name]), framework="pt", device="cpu") as handle:
                    view = handle.get_slice(name)
                    for j in pick.tolist():
                        row = int(unique[j]) - shard * SHARD_ROWS
                        started = time.monotonic()
                        value = view[row:row + 1]
                        if value.dtype != torch.bfloat16:
                            raise ValueError("BF16 PLE table required")
                        out[j] = value[0].float()
                        record_demand_read(checkpoint, "ple", value.numel() * value.element_size(),
                                           time.monotonic() - started)
                    del value, view
            return out[inverse].reshape(*ids.shape, dim).to(ids.device)

    return Table()


def fixed_conv(official):
    """Causal depthwise K=4 (including d=3 PLE) over equal-sized row tiles."""
    def forward(hidden, weight, bias=None, activation=None, dilation=1, **kwargs):
        import torch
        import torch.nn.functional as F
        history = (weight.shape[-1] - 1) * dilation
        padded = F.pad(hidden, (history, 0))
        result = []
        for start in range(0, hidden.shape[-1], ROWS):
            count = min(ROWS, hidden.shape[-1] - start)
            source = padded[..., start:start + history + count]
            source = F.pad(source, (0, ROWS - count))
            value = official(source, weight, bias, activation=activation, dilation=dilation, **kwargs)
            result.append(value[..., history:history + count])
        return torch.cat(result, dim=-1)
    return forward


def fixed_chunk(official):
    """Run the vendor UT transform in single fixed chunks, scanning its state."""
    def forward(query, key, value, g, beta, chunk_size=64, initial_state=None,
                output_final_state=False, use_qk_l2norm_in_kernel=False, **kwargs):
        import torch
        if chunk_size != 64 or initial_state is not None:
            raise ValueError("fixed scoring GDN only supports the native uncached chunk path")
        result, state = [], None
        for start in range(0, query.shape[1], chunk_size):
            args = [tensor[:, start:start + chunk_size] for tensor in (query, key, value, g, beta)]
            out, state = official(*args, chunk_size=chunk_size, initial_state=state,
                                  output_final_state=True, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                                  **kwargs)
            result.append(out)
        return torch.cat(result, dim=1), state if output_final_state else None
    return forward


def fixed_qsa(reference):
    """Pinned vendor already vectorizes the compression pool; tile group scores.

    Text-only, one unpadded causal sequence, no cache. Fixed query/key extents
    and deterministic top-k in the surrounding geometry context. Retain the
    exact vendor group mean/norm/RoPE and selection/mask arithmetic.
    """
    def forward(self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs):
        import math
        import torch
        import torch.nn.functional as F
        b, length, _ = hidden_states.shape
        group = self.compress_ratio
        if (cache is not None or b != 1 or ROWS % group or self.index_kv_heads != 1
                or not torch.equal(attention_mask.reshape(-1), torch.arange(length + 1, device=hidden_states.device))):
            raise ValueError("fixed QSA requires a single unpadded uncached text window")
        cos, sin = position_embeddings
        q, k = self.index_qk_proj(hidden_states).split(
            (self.index_n_heads * self.index_head_dim, self.index_head_dim), dim=-1)
        q = self.q_layernorm(q.reshape(b, length, -1, self.index_head_dim))
        q = reference.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        states = torch.cat((k, cos.expand(b, -1, -1), sin.expand(b, -1, -1)), dim=-1)
        groups, _ = reference.prepare_compression_groups(states, attention_mask, group_size=group)
        keys, cos_groups, sin_groups = groups.split((self.index_head_dim, cos.shape[-1], sin.shape[-1]), dim=-1)
        k = self.k_layernorm(keys.float().mean(dim=2))
        k = reference.apply_rotary_pos_emb(k.unsqueeze(2), cos=cos_groups[:, :, 0],
                                             sin=sin_groups[:, :, 0], unsqueeze_dim=2).squeeze(2)
        results = []
        for start in range(0, length, ROWS):
            count = min(ROWS, length - start)
            extent = start + ROWS
            q_tile = F.pad(q[:, start:start + count], (0, 0, 0, 0, 0, ROWS - count))
            k_tile = k[:, :extent // group]
            k_tile = F.pad(k_tile, (0, 0, 0, extent // group - k_tile.shape[1]))
            scores = torch.matmul(q_tile.float(), k_tile.transpose(-1, -2).float().unsqueeze(1))
            scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)
            # The vendor maps valid-token ranks using cumulative counts. Pad terminal
            # count (zero increments) so no incomplete/masked group becomes legal.
            mask = attention_mask[..., :extent + 1]
            mask = F.pad(mask, (0, extent + 1 - mask.shape[-1]), value=length)
            indices = reference.select_compression_indices(scores, mask, self.token_budget, group_size=group)
            results.append(indices[:, :count])
        return torch.cat(results, dim=1)
    return forward


@contextmanager
def geometry(reference, *, tiled):
    """Restore all module/global monkeypatches even after a failed gate."""
    import torch
    import torch.nn.functional as F
    from families.muse_spark.model import causal_tiles
    from shape_invariant import linear, fixed_index_topk
    changes = []

    def patch(owner, name, value):
        changes.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    def topk(scores, budget, deterministic=False):
        top = fixed_index_topk(scores, budget)
        return top.indices.masked_fill(top.values == -float("inf"), -1)

    try:
        patch(reference.Qwen4MoeTextExperts, "forward", ordered_experts)
        # Canonical deterministic tie-break for both geometries; the actual sparse
        # proof must separately verify unadapted vendor selection on real rows.
        patch(reference, "select_topk_indices", topk)
        if tiled:
            patch(F, "linear", linear)
            patch(reference, "eager_attention_forward", causal_tiles(reference.eager_attention_forward))
            patch(reference, "causal_conv1d_fn", fixed_conv(reference.causal_conv1d_fn))
            patch(reference, "torch_chunk_gated_delta_rule", fixed_chunk(reference.torch_chunk_gated_delta_rule))
            patch(reference.Qwen4MoeTextQSAIndexer, "forward", fixed_qsa(reference))
        yield
    finally:
        for owner, name, original in reversed(changes):
            setattr(owner, name, original)
