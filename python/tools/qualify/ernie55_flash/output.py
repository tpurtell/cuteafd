"""Output and routing gates using ERNIE BF16 checkpoint weights and corpus token rows."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from safetensors import safe_open
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.ernie55_flash import model, sources


def _bits(a, b):
    assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _vha(programs, o, u, v, heads, pos, table):
    rows, _, dim = o.shape
    partial = programs[f"vha_partial_{heads}_{dim}"]
    apply = programs[f"vha_apply_{heads}_{dim}"]
    shards = []
    for start in range(0, 64, heads):
        local = o[:, start:start + heads].contiguous()
        z = torch.empty((rows, 16, dim), device=o.device)
        partial.launch(local, u[start:start + heads], z, scalars=(rows,))
        shards.append((local, v[start:start + heads], z))
    # Single-device arithmetic gate of the two-rank ABI. The transport is E3.
    z = shards[0][2] if heads == 64 else shards[0][2] + shards[1][2]
    merged = []
    for local, local_v, _ in shards:
        out = torch.empty_like(local)
        rotary = (pos, table) if dim == 512 else ()
        apply.launch(local, local_v, z, *rotary, out, scalars=(rows,))
        merged.append(out)
    return torch.cat(merged, dim=1), z


def _check_attention(ck, c, x, mode, positions, programs):
    rows = len(x)
    layer = {"target": "model.layers.0.", "draft": "model.mtp.0.", "mla": "model.layers.7."}[mode]
    weights = {name.removeprefix(layer): ck.load(name) for name in ck.index
               if name.startswith(layer + "self_attn.") and ".indexer." not in name and ".compressor." not in name}
    captured = {}
    oracle = model.vha_postmix

    def capture(o, u, v):
        captured["o"] = o.bfloat16().contiguous()
        return oracle(o, u, v)

    # Drive the independent attention implementation to obtain real pre-mix head values.
    with patch.object(model, "vha_postmix", capture):
        if mode == "mla":
            model.mla_dsa_attention(x, weights, c, positions)
        else:
            model.hca_attention(x, weights, c, positions, non_causal=mode == "draft",
                                rope_mode="plain" if mode == "draft" else "yarn")
    o = captured["o"]
    u, v = [weights["self_attn.vha_postmix_" + k].bfloat16() for k in ("U", "V")]
    ref = oracle(o.float(), u.float(), v.float())
    strict = oracle(o, u, v).float()
    table = None
    if mode != "mla":
        extent = int(positions.max()) + 1
        table = torch.full((extent, 64), torch.nan, device=x.device)
        programs["phase_" + mode].launch(table, scalars=(extent,))
        cos, sin = model.hca_phase(positions, c, rope_mode="plain" if mode == "draft" else "yarn")
        expected_phase = torch.cat((cos[:, 0, ::2], sin[:, 0, ::2]), dim=1)
        torch.testing.assert_close(table[positions.long()], expected_phase, rtol=0, atol=2e-5)
        ref = model.rotate_tail(ref, cos, -sin)
        strict = model.rotate_tail(strict, cos, -sin).bfloat16().float()
    strict_rmse = (strict - ref).square().mean(dim=(1, 2)).sqrt()
    errors = {"strict_bf16_rmse_max": strict_rmse.max().item()}
    for heads in (64, 32):
        packed, z = _vha(programs, o, u, v, heads, positions, table)
        assert torch.isfinite(packed).all() and packed.count_nonzero()
        # Allow one BF16 ULP at a rounding midpoint and F32 re-association near cancellation.
        torch.testing.assert_close(packed.float(), ref.bfloat16().float(), rtol=1/128,
                                   atol=3e-6 * ref.abs().max().item())
        for row in range(rows):
            single, partial = _vha(programs, o[row:row+1], u, v, heads, positions[row:row+1].clone(), table)
            _bits(packed[row:row+1], single)
            _bits(z[row:row+1], partial)
        rmse = (packed.float() - ref).square().mean(dim=(1, 2)).sqrt()
        assert torch.all(rmse <= strict_rmse + 2e-7), (mode, heads, rmse, strict_rmse)
        errors[f"tp{64 // heads}_rmse_max"] = rmse.max().item()
        errors[f"tp{64 // heads}_max_abs"] = (packed.float() - ref).abs().max().item()
    if mode == "mla":
        z = ref.reshape(rows, -1).bfloat16()
        q = model.norm(model.linear(x, weights["self_attn.q_a_proj.weight"]),
                       weights["self_attn.q_a_layernorm.weight"], c.rms_norm_eps)
    else:
        grouped = weights["self_attn.linear_o_group_proj"].reshape(8, 1024, 4096)
        rg = ref.reshape(rows, 8, 4096)
        z = torch.cat([model.linear(rg[:, i], grouped[i]) for i in range(8)], -1).bfloat16()
        q = model.norm(model.linear(x, weights["self_attn.linear_q_down_proj.weight"]),
                       weights["self_attn.q_layernorm.weight"], c.rms_norm_eps)
    g = model.linear(q, weights["self_attn.gate_proj.weight"]).bfloat16()
    for width in (z.shape[1], z.shape[1] // 2):
        operand, logits = z[:, :width].contiguous(), g[:, :width].contiguous()
        out = torch.empty_like(operand)
        program = programs[f"gate{width}"]
        program.launch(operand, logits, out, scalars=(rows,))
        expected = (operand.float() * logits.float().sigmoid()).bfloat16()
        torch.testing.assert_close(out.float(), expected.float(), rtol=1/128, atol=1e-7)
        for row in range(rows):
            one = torch.empty_like(out[:1])
            program.launch(operand[row:row+1], logits[row:row+1], one, scalars=(1,))
            _bits(one, out[row:row+1])
    return errors


def _router(ck, c, x, program):
    names = ("gate.weight", "gate.weight_1", "e_score_correction_bias", "gate.routed_scaling_factor_param")
    prefix = "block_sparse_moe."
    w = {prefix + name: ck.load("model.layers.1." + prefix + name) for name in names}
    x = x.bfloat16()
    expected_ids, expected_prob = model.moe_routing(x.float(), w, c)
    args = list(w.values())
    def route(inp):
        rows = len(inp)
        ids = torch.empty((rows, 10), dtype=torch.int32, device=x.device)
        probs = torch.empty_like(ids, dtype=torch.float32)
        scratch = torch.empty(program.scratch_bytes(rows)["scratch"] // 4, device=x.device)
        program.launch(inp, *args, ids, probs, scratch, scalars=(rows,))
        return ids, probs
    ids, probs = route(x)
    order = ids.argsort(-1)
    expected_order = expected_ids.argsort(-1)
    assert torch.equal(ids.gather(1, order), expected_ids.gather(1, expected_order))
    actual = probs.gather(1, order)
    expected = expected_prob.gather(1, expected_order)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-7)
    for i in range(len(x)):
        single_ids, single_probs = route(x[i:i+1])
        _bits(ids[i:i+1], single_ids)
        _bits(probs[i:i+1], single_probs)
    return {"matched_ids": ids.numel(), "max_abs_weight": (actual - expected).abs().max().item()}


def _multimax(ck, x, toks, program):
    logits = model.linear(x, ck.load(model.OUTER_NAMES[5]))
    r, t = [ck.load(k, native=True) for k in model.OUTER_NAMES[6:]]
    markov = ck.load(model.MTP_AUX_NAMES[6]).T[toks]
    bias = model.linear(markov, ck.load(model.MTP_AUX_NAMES[7]))
    for raw in (logits, logits + bias):
        actual = raw.clone()
        program.launch(actual, r, t, actual, scalars=(len(x),))
        expected = model.multimax(raw, r, t)
        _bits(actual, expected)
        assert torch.isfinite(actual).all() and not torch.equal(actual, raw)
        for i in range(len(raw)):
            one = raw[i:i+1].clone()
            program.launch(one, r, t, one, scalars=(1,))
            _bits(actual[i:i+1], one)
    assert not torch.equal(actual, model.multimax(logits, r, t) + bias)
    return {"target_and_markov_rows": 2 * len(x), "bitwise_f32": True}


@torch.inference_mode()
def run(snapshot, programs):
    snapshot = Path(snapshot)
    assert snapshot.name == sources.REVISION
    model.configure_f32()
    c = model.Config.parse(json.loads((snapshot / "config.json").read_bytes()))
    ck = model.Checkpoint(snapshot, device="cuda")
    corpus = (ROOT / "rust/crates/cuteafd-bench/assets/corpus/prose.txt").read_text()
    toks = Tokenizer.from_file(str(snapshot / "tokenizer.json")).encode(corpus, add_special_tokens=False).ids[:8]
    name = model.OUTER_NAMES[0]
    with safe_open(snapshot / ck.index[name], framework="pt", device="cpu") as tensors:
        view = tensors.get_slice(name)
        embedding = torch.cat([view[i:i+1] for i in toks]).cuda().float()
    prefix = "model.layers.0."
    norm = "input_layernorm.weight"
    w = {k.removeprefix(prefix): ck.load(k) for k in ck.index
         if k.startswith(prefix + "self_attention_hyper_connection.") or k == prefix + norm}
    _, _, x = model.mhc_pre(embedding[:, None].expand(-1, 4, -1), w,
                             "self_attention_hyper_connection", w[norm], c)
    pos = torch.tensor([0, 1, 127, 128, 2175, 2177, 131072, c.max_position_embeddings - 1], dtype=torch.int32, device=x.device)
    report = {m: _check_attention(ck, c, x, m, pos, programs) for m in ("target", "draft", "mla")}
    report["router"] = _router(ck, c, x, programs["router"])
    report["multimax"] = _multimax(ck, x, toks, programs["multimax"])
    return report
