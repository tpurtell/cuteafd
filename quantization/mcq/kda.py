"""The vendor reference chunked KDA, with its two decay-weighted pair sums fused: same bits, no
[.., 64, 64, 128] decay mask.

The pinned Transformers ``chunk_kimi_delta_attention`` (the FLA kernels are not used: their
arithmetic differs) spends almost all its time materializing ``decay[i, j, d] = exp(g[i, d] -
g[j, d])`` for every chunk and summing two products over it, which is memory bound: about 330 s of
a GLM Flash KDA layer's calibration forward on GB10. ``pair_sums`` computes those two sums in one
Triton kernel that keeps ATen's arithmetic exactly: the same IEEE products in the same order,
libdevice ``expf``, no FMA contraction, and ATen's reduction order for a contiguous last dimension
of 128 (``Reduce.cuh``: 32 lanes of one 4-wide vector, the 4 accumulators combined in order, then
the intra-warp ``shfl_down`` tree with offsets 16, 8, 4, 2, 1). A self check on each device compares
it bitwise with the ATen ops before it is trusted; anything else (CPU, other shapes, a failed check)
runs the previous path: the fork's 4-head ``bounded_kda`` over the vendor function.

Everything else in ``chunk_kda`` is the vendor function's code, verbatim. With the decay mask gone
it runs all heads in one call (the vendor function gives the same bits at every head-slice width).

The operator inputs of a projected KDA (no decay LoRA: the gate input is one full-rank projection)
are here too, in FP32: the lower-bound and softplus decay gates, the FLA query/key L2 norm and the
causal depthwise short convolution. A family whose vendor module cannot be imported composes them
around ``chunk_kda`` (``adapters/ling3.py``).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

CHUNK, DIM, PAIRS = 64, 128, 32

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice
except ImportError:      # CPU-only environments run the vendor path
    triton = None

if triton is not None:
    @triton.jit
    def _halve(x, BLOCK: tl.constexpr, HALF: tl.constexpr):
        # Lane c combines with lane c + HALF (ATen's shfl_down at offset HALF).
        a, b = tl.split(tl.permute(tl.reshape(x, [BLOCK, 2, HALF]), (0, 2, 1)))
        return a + b

    @triton.jit
    def _pair_sums(left_ptr, key_ptr, g_ptr, out_ptr, NEGATE: tl.constexpr, STRICT: tl.constexpr,
                   BLOCK: tl.constexpr):
        """BLOCK (i, j) pairs of one [64, 128] chunk: sum_d (left[i, d] * key[j, d]) * exp(g[i, d] -
        g[j, d]) (exp(-inf) for j > i), masked to 0 where j >= i (j > i when STRICT), then negated."""
        chunk = tl.program_id(0).to(tl.int64)
        first = tl.program_id(1) * BLOCK
        pair = first + tl.arange(0, BLOCK)
        i, j = pair // 64, pair % 64
        # A block lies in one row (BLOCK divides 64); a wholly masked one is the masked constant.
        if (first % 64 > first // 64) if STRICT else (first % 64 >= first // 64):
            total = tl.zeros([BLOCK], dtype=tl.float32)
        else:
            base = chunk * 64 * 128
            d = tl.arange(0, 128)
            rows_i, rows_j = base + i[:, None] * 128 + d[None, :], base + j[:, None] * 128 + d[None, :]
            left = tl.load(left_ptr + rows_i)
            key = tl.load(key_ptr + rows_j)
            diff = tl.load(g_ptr + rows_i) - tl.load(g_ptr + rows_j)
            diff = tl.where((j > i)[:, None], float("-inf"), diff)
            product = (left * key) * libdevice.exp(diff)
            even, odd = tl.split(tl.reshape(product, [BLOCK, 32, 2, 2]))
            x0, x2 = tl.split(even)
            x1, x3 = tl.split(odd)
            lane = (((0.0 + x0) + (0.0 + x1)) + (0.0 + x2)) + (0.0 + x3)
            lane = _halve(lane, BLOCK, 16)
            lane = _halve(lane, BLOCK, 8)
            lane = _halve(lane, BLOCK, 4)
            lane = _halve(lane, BLOCK, 2)
            a, b = tl.split(tl.reshape(lane, [BLOCK, 1, 2]))
            total = tl.reshape(a + b, [BLOCK])
            masked = (j > i) if STRICT else (j >= i)
            total = tl.where(masked, 0.0, total)
        if NEGATE:
            total = total * -1.0      # a sign flip (unary minus lowers to 0 - x, which loses -0)
        tl.store(out_ptr + chunk * 4096 + pair, total)


def reference_pair_sums(left, key, g, *, negate, strict):
    """The vendor's ATen ops for one of the two sums, on [B, H, nc, 64, 128] FP32."""
    upper = torch.triu(torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=g.device), diagonal=1 if strict else 0)
    strict_mask = torch.triu(torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=g.device), diagonal=1)
    decay_mask = (g.unsqueeze(-2) - g.unsqueeze(-3)).masked_fill(strict_mask[..., None], float("-inf")).exp().float()
    total = (left.unsqueeze(-2) * key.unsqueeze(-3) * decay_mask).sum(dim=-1).masked_fill(upper, 0)
    return -total if negate else total


def pair_sums(left, key, g, *, negate, strict):
    """``reference_pair_sums`` by the fused kernel: [B, H, nc, 64, 128] contiguous FP32 CUDA."""
    shape = left.shape[:-2]
    out = torch.empty((*shape, CHUNK, CHUNK), device=left.device, dtype=torch.float32)
    chunks = out.numel() // (CHUNK * CHUNK)
    if chunks:
        with torch.cuda.device(left.device):
            _pair_sums[(chunks, CHUNK * CHUNK // PAIRS)](
                left, key, g, out, NEGATE=negate, STRICT=strict, BLOCK=PAIRS, enable_fp_fusion=False)
    return out


def lower_bound_decay(raw, dt_bias, a_log, lower_bound):
    """The log decay per key channel of a lower-bound gate, in ``[lower_bound, 0)``:
    ``lower_bound * sigmoid(exp(A_log[h]) * (raw + dt_bias))`` (FLA ``kda`` gate with a lower bound).

    ``raw`` is the gate projection ``[..., heads, dim]`` (no LoRA), ``dt_bias`` ``[heads, dim]``,
    ``a_log`` ``[heads]``."""
    return float(lower_bound) * torch.sigmoid(a_log.float().exp()[:, None] * (raw.float() + dt_bias.float()))


def softplus_decay(raw, dt_bias, a_log):
    """FLA's unbounded gate, ``-exp(A_log[h]) * softplus(raw + dt_bias)``, in the same layout."""
    return -a_log.float().exp()[:, None] * F.softplus(raw.float() + dt_bias.float())


def l2_normalize(x, eps=1e-6):
    """FLA's in-kernel query/key norm: ``x * rsqrt(sum(x^2) + eps)`` over the last axis."""
    return x * torch.rsqrt(x.square().sum(dim=-1, keepdim=True) + float(eps))


def short_conv(x, weight):
    """SiLU of a causal depthwise convolution over ``x [T, C]`` from a zero history; ``weight`` is
    ``[C, 1, K]`` and its last tap multiplies the current token. Taps are added oldest first."""
    channels, _, taps = weight.shape
    padded = torch.cat((x.new_zeros(taps - 1, channels), x))
    kernel = weight.reshape(channels, taps).to(x.dtype)
    y = padded[:len(x)] * kernel[:, 0]
    for tap in range(1, taps):
        y = y + padded[tap:tap + len(x)] * kernel[:, tap]
    return F.silu(y)


_trusted, _errors = {}, {}


def trusted(device):
    """Whether the fused sums equal the ATen ops bit for bit on ``device`` (checked once)."""
    device = torch.device(device)
    if triton is None or device.type != "cuda":
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _trusted:
        generator = torch.Generator(device=device).manual_seed(477)
        shape = (1, 4, 3, CHUNK, DIM)
        key = F.normalize(torch.randn(shape, generator=generator, device=device), dim=-1)
        left = key * torch.rand(shape[:-1], generator=generator, device=device)[..., None]
        g = (-torch.rand(shape, generator=generator, device=device)).cumsum(dim=-2)
        try:
            same = all(torch.equal(pair_sums(left, key, g, negate=negate, strict=strict).view(torch.int32),
                                   reference_pair_sums(left, key, g, negate=negate, strict=strict).view(torch.int32))
                       for negate, strict in ((True, False), (False, True)))
        except Exception as error:   # noqa: BLE001 - no compiler or no kernel: the vendor path is used
            same, _errors[index] = False, error
        _trusted[index] = same
    return _trusted[index]


def _vendor():
    from transformers.models.glm5_next import modeling_glm5_next as native
    current = native.chunk_kimi_delta_attention
    original = getattr(current, "_mcq_kda_original", None) or getattr(current, "_gptqmodel_kda_original", None) \
        or current
    return native, original


def chunk_kda(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
              use_qk_l2norm_in_kernel=False, **kwargs):
    """The vendor ``chunk_kimi_delta_attention``; its two decay sums fused where trusted."""
    if chunk_size != CHUNK or query.shape[-1] != DIM or key.shape[-1] != DIM or not trusted(query.device):
        from .fork import fork_module
        return fork_module("utils.glm5_flash_core").bounded_kda(_vendor()[1])(
            query, key, value, g, beta, chunk_size=chunk_size, initial_state=initial_state,
            output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel, **kwargs)
    from transformers.models.glm5_next.modeling_glm5_next import l2norm
    # From here on: the vendor function's code, with ``decay_mask`` and its two sums replaced.
    initial_dtype = query.dtype

    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]

    if use_qk_l2norm_in_kernel:
        query = l2norm(query, dim=-1, eps=1e-6)
        key = l2norm(key, dim=-1, eps=1e-6)

    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    total_sequence_length = sequence_length + pad_size

    query = F.pad(query, (0, 0, 0, pad_size)) * scale
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    g = F.pad(g, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)

    query, key, value, g, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, g, k_beta, v_beta)
    ]
    beta = beta.reshape(beta.shape[0], beta.shape[1], -1, chunk_size)

    g = g.cumsum(dim=-2)
    attn = pair_sums(k_beta, key, g, negate=True, strict=False)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)

    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp())

    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    intra = pair_sums(query, key, g, negate=False, strict=True)

    for i in range(total_sequence_length // chunk_size):
        q_i = query[:, :, i]
        k_i = key[:, :, i]
        v_i = value[:, :, i]
        g_i = g[:, :, i]

        attn_inter = (q_i * g_i.exp()) @ last_recurrent_state
        attn_intra = intra[:, :, i]
        v_prime = k_cumdecay[:, :, i] @ last_recurrent_state
        v_new = v_i - v_prime

        core_attn_out[:, :, i] = attn_inter + attn_intra @ v_new
        last_recurrent_state = (
            last_recurrent_state * g_i[:, :, -1].exp().unsqueeze(-1)
            + (k_i * (g_i[:, :, -1:] - g_i).exp()).transpose(-1, -2) @ v_new
        )

    if not output_final_state:
        last_recurrent_state = None

    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)

    return core_attn_out, last_recurrent_state


def install():
    """Make ``chunk_kda`` the decoder's chunked KDA. It carries the fork's bounded marker, so the
    fork's own ``install_bounded_kda`` leaves it in place."""
    native, original = _vendor()
    if getattr(native.chunk_kimi_delta_attention, "_mcq_kda_original", None) is None:
        function = lambda *args, **kwargs: chunk_kda(*args, **kwargs)   # noqa: E731 - a fresh marked object
        function._mcq_kda_original = original
        function._gptqmodel_kda_original = original
        function._gptqmodel_bounded_heads = 64
        native.chunk_kimi_delta_attention = function
