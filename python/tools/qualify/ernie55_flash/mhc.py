"""Checkpoint-backed mHC qualification. run() accepts precompiled AOT launches."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "reference"))
from families.ernie55_flash import model, sources
from families.hy4_common import norm
from shape_invariant import linear

# First eight tokens of ERNIE's published fidelity window a02, windows.json
# sha256 b59e556d44915261408763b5e7a4ff67e567cb2801a97098c38b003d55c5171f.
_TOKENS = (2, 7, 18492, 1401, 9, 1401, 18060, 5522)


def _check(actual, expected):
    assert torch.isfinite(actual).all() and torch.count_nonzero(expected), "invalid mHC output"
    expected = expected.to(actual.dtype)
    if actual.dtype == torch.bfloat16:
        # One BF16 ULP, with an absolute F32 reduction allowance at cancellation.
        torch.testing.assert_close(actual.float(), expected.float(), rtol=1 / 128,
                                   atol=2e-6 * expected.float().abs().max().item())
    else:
        torch.testing.assert_close(actual, expected, rtol=3e-5, atol=3e-6)
    return (actual.float() - expected.float()).abs().max().item()


def _run_pre(program, r, weights, prefix, norm_name, c):
    rows, _, h = r.shape
    fn = weights[prefix + ".mapping_proj.weight"]
    bias = weights[prefix + ".bias"]
    scale = torch.cat([weights[prefix + "." + key] for key in ("alpha_pre", "alpha_post", "alpha_res")])
    g = weights[norm_name].bfloat16()
    post = torch.full((rows, 4), torch.nan, device=r.device)
    comb = torch.full((rows, 4, 4), torch.nan, device=r.device)
    y = torch.full((rows, h), torch.nan, dtype=r.dtype, device=r.device)
    scratch_size = program.scratch_bytes(rows)["scratch"] // 4
    assert scratch_size == rows * 64 * 25
    scratch = torch.full((scratch_size + 4,), torch.nan, device=r.device)
    scratch[-4:] = 17
    batch = (post, comb, y)
    args = (fn, scale, bias, g)
    program.launch(r, *args, *batch, scratch, scalars=(rows,))

    expected = model.mhc_pre(r.float(), weights, prefix, g.float(), c)
    error = [_check(value, ref) for value, ref in zip(batch, (expected[0].squeeze(-1), *expected[1:]), strict=True)]
    # An erroneous inside-sqrt projection changes the F32 post gate, even
    # where both candidates happen to round to the same BF16 layer input.
    flat = r.float().flatten(1)
    inside = linear(flat, fn.t()) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + c.rms_norm_eps)
    wrong_post = 2 * torch.sigmoid(inside[:, 4:8] * scale[1] + bias[4:8])
    wrong_error = (post - wrong_post).abs().max().item()
    assert torch.all(scratch[-4:] == 17)
    for row in range(rows):
        single = tuple(torch.full_like(value[row:row + 1], torch.nan) for value in batch)
        program.launch(r[row:row + 1], *args, *single, scratch, scalars=(1,))
        for actual, batched in zip(single, batch, strict=True):
            assert torch.equal(actual.view(torch.uint8), batched[row:row + 1].view(torch.uint8)), f"mHC pre row {row} changed with batch"
    return expected, {"max_abs_post_comb_y": error, "wrong_eps_post_max_abs": wrong_error}


def _run_head(program, r, checkpoint, c):
    rows, _, h = r.shape
    fn, bias, scale, g = (checkpoint.load(name, native=True) for name in model.OUTER_NAMES[1:5])
    collapsed = torch.full((rows, h), torch.nan, device=r.device, dtype=r.dtype)
    out = torch.full_like(collapsed, torch.nan)
    weights = (fn, scale, bias, g)
    program.launch(r, *weights, collapsed, out, scalars=(rows,))
    ref = model.hc_head_pre_norm(r.float(), fn, bias, scale, c)
    alternate = model.hc_head_pre_norm(r.float(), fn, bias, scale, c, eps_outside_sqrt=True)
    error = _check(collapsed, ref)
    # vLLM's terminal head writes BF16 before model.norm.
    norm_error = _check(out, norm(ref.bfloat16().float(), g.float(), c.rms_norm_eps))
    for row in range(rows):
        single = tuple(torch.full_like(collapsed[:1], torch.nan) for _ in range(2))
        program.launch(r[row:row + 1], *weights, *single, scalars=(1,))
        for actual, batched in zip(single, (collapsed, out), strict=True):
            assert torch.equal(actual.view(torch.uint8), batched[row:row + 1].view(torch.uint8))
    return {
        "max_abs_collapsed_out": [error, norm_error],
        "correct_eps_bf16_differences": (collapsed != ref.bfloat16()).sum().item(),
        "wrong_eps_bf16_differences": (collapsed != alternate.bfloat16()).sum().item(),
    }


@torch.no_grad()
def run(snapshot: Path, pre, head):
    """Check real layer-0 attention and MLP streams, final head, and N=1 vs N=8."""
    snapshot = Path(snapshot)
    assert snapshot.name == sources.REVISION, "expected pinned upstream BF16 snapshot"
    model.configure_f32()
    c = model.Config.parse(json.loads((snapshot / "config.json").read_bytes()))
    ck = model.Checkpoint(snapshot, "cuda")
    emb = model.OUTER_NAMES[0]
    with safe_open(snapshot / ck.index[emb], framework="pt", device="cpu") as file:
        view = file.get_slice(emb)
        embedding = torch.cat([view[token:token + 1] for token in _TOKENS]).cuda()
    stream = embedding[:, None].expand(-1, c.hc_mult, -1).contiguous()
    layer = "model.layers.0."
    weights = {
        key.removeprefix(layer): ck.load(key)
        for key in model.tensor_contract(c, 0)
        if not key.startswith(layer + "mlp.") and ".compressor." not in key
    }
    (post, comb, y), attn = _run_pre(
        pre, stream, weights, "self_attention_hyper_connection", "input_layernorm.weight", c,
    )
    head_init = _run_head(head, stream, ck, c)
    pos = torch.arange(len(_TOKENS), device=stream.device)
    delta = model.hca_attention(y, weights, c, pos)
    updated = model.mhc_post(delta, stream.float(), post, comb).bfloat16()
    assert not torch.equal(updated[:, 0], updated[:, 1]), "stream orientation case is degenerate"
    _, mlp = _run_pre(
        pre, updated, weights, "mlp_hyper_connection", "post_attention_layernorm.weight", c,
    )
    head_unequal = _run_head(head, updated, ck, c)
    assert any(case["wrong_eps_post_max_abs"] > 4 * case["max_abs_post_comb_y"][0]
               for case in (attn, mlp)), "test did not distinguish pre RMS epsilon placement"
    assert any(case["wrong_eps_bf16_differences"] > 4 * case["correct_eps_bf16_differences"]
               for case in (head_init, head_unequal)), "test did not distinguish head RMS epsilon placement"
    return {"prefix": "a02[:8]", "attention_pre": attn, "mlp_pre": mlp,
            "head_on_embeddings": head_init, "head_on_updated_streams": head_unequal}
