"""Check target HCA on layer-0 checkpoint activations from the release text corpus.

run(snapshot, hca) accepts the standalone AOT attention program. Build the query,
window and compressed keys with the checkpoint's reference mHC, projections and
YaRN. Quantize each key once, then compare the production attention on the
physical bytes against dense F32 attention on the corresponding decoded values.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
from families.ernie55_flash import model
from tokenizers import Tokenizer


def _physical(rows):
    """Return 584 logical bytes (payload then scales) and the exact decoded values."""
    blocks = rows[:, :448].reshape(-1, 7, 64)
    power = (blocks.abs().amax(dim=-1).clamp_min(1e-4) / 448.0).log2().ceil()
    scale = power.exp2().unsqueeze(-1)
    fp8 = (blocks / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
    rope = rows[:, 448:].to(torch.bfloat16).contiguous()
    scale_bytes = torch.nn.functional.pad((power + 127).to(torch.uint8), (0, 1))
    record = torch.cat((fp8.view(torch.uint8).flatten(1), rope.view(torch.uint8), scale_bytes), 1)
    decoded = torch.cat(((fp8.float() * scale).flatten(1), rope.float()), 1)
    return record, decoded


def _weights(checkpoint, cfg):
    prefix = "model.layers.0."
    wanted = ("input_layernorm.weight", "self_attention_hyper_connection.",
              "self_attn.linear_q_", "self_attn.q_layernorm.", "self_attn.linear_kv_",
              "self_attn.kv_layernorm.", "self_attn.core_attention.")
    return {name.removeprefix(prefix): checkpoint.load(name)
            for name in model.tensor_contract(cfg, 0) if name.removeprefix(prefix).startswith(wanted)}


def _activations(embedding, ids, weights, cfg, positions):
    device = weights["input_layernorm.weight"].device
    x = embedding[torch.tensor(ids, device="cpu")].to(device=device, dtype=torch.float32)
    _, _, x = model.mhc_pre(x[:, None].expand(-1, cfg.hc_mult, -1), weights,
                             "self_attention_hyper_connection", weights["input_layernorm.weight"], cfg)
    all_pos = torch.arange(len(x), device=device)
    cos, sin = model.hca_phase(all_pos, cfg)
    q_rows = torch.tensor(positions, device=device)
    attn = "self_attn."
    q = model.linear(x[q_rows], weights[attn + "linear_q_down_proj.weight"])
    q = model.norm(q, weights[attn + "q_layernorm.weight"], cfg.rms_norm_eps)
    q = model.linear(q, weights[attn + "linear_q_up_proj.weight"]).view(-1, cfg.num_attention_heads, 512)
    q = model.rotate_tail(q * model.inverse_rms(q, cfg.rms_norm_eps), cos[q_rows], sin[q_rows])
    kv = model.linear(x, weights[attn + "linear_kv_proj.weight"])
    kv = model.norm(kv, weights[attn + "kv_layernorm.weight"], cfg.rms_norm_eps)
    kv = model.rotate_tail(kv[:, None], cos, sin).squeeze(1)
    cp = attn + "core_attention.compressor."
    chunks = len(x) // 128
    xc = x[:chunks * 128]
    raw = model.linear(xc, weights[cp + "linear_wkv.weight"]).view(chunks, 128, 512)
    gate = model.linear(xc, weights[cp + "linear_wgate.weight"]).view(chunks, 128, 512)
    comp = ((gate + weights[cp + "ape"]).softmax(1) * raw).sum(1)
    comp = model.norm(comp, weights[cp + "norm.weight"], cfg.rms_norm_eps)
    starts = torch.arange(chunks, device=device) * 128
    comp = model.rotate_tail(comp[:, None], cos[starts], sin[starts]).squeeze(1)
    return q.bfloat16(), _physical(kv), _physical(comp)


@torch.inference_mode()
def run(snapshot: Path, hca):
    model.configure_f32()
    device = torch.device("cuda")
    snapshot = Path(snapshot)
    cfg = model.Config.parse(json.loads((snapshot / "config.json").read_bytes()))
    assert cfg.is_hca_layer(0)
    checkpoint = model.Checkpoint(snapshot, device=device)
    weights = _weights(checkpoint, cfg)
    embedding = checkpoint.read_tensor("model.embed_tokens.weight")
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    samples = ((126, 127, 128, 129, 2174, 2175, 2176, 2177), (0, 127, 255))
    traces = []
    for corpus, positions in zip(("prose", "code"), samples):
        text = (ROOT / f"rust/crates/cuteafd-bench/assets/corpus/{corpus}.txt").read_text()
        ids = tokenizer.encode(text, add_special_tokens=False).ids[:max(positions) + 1]
        assert len(ids) == max(positions) + 1
        traces.append(_activations(embedding, ids, weights, cfg, positions))
    del embedding
    checkpoint.close()

    # Park every live record above a signed 32-bit byte offset in each pool.
    first_page = (2**31 // 1728) + 1
    first_slot = (2**31 // 584) + 1
    page_stride = max((len(trace[2][0]) + 1) // 2 for trace in traces)
    compressed_cache = torch.empty((first_page + len(traces) * page_stride, 1728),
                                   dtype=torch.uint8, device=device)
    swa_cache = torch.empty((first_slot + sum(len(trace[1][0]) for trace in traces), 584),
                            dtype=torch.uint8, device=device)
    page_table = torch.arange(len(traces) * page_stride, device=device,
                              dtype=torch.int32).flip(0).view(len(traces), page_stride) + first_page
    window_slots, seqs, pos, queries, expected, bf16, logsum = [], [], [], [], [], [], []
    sink = weights["self_attn.core_attention.attn_sink"]
    # Keep local head count part of the oracle contract for TP2 exports.
    heads = hca.geometry["heads"]
    sink = sink[:heads].contiguous()
    for seq, (trace, positions) in enumerate(zip(traces, samples)):
        q, (swa_records, swa), (compressed_records, compressed) = trace
        seq_slots = first_slot + torch.arange(len(swa), device=device, dtype=torch.int64).flip(0)
        swa_cache[seq_slots] = swa_records
        first_slot += len(swa)
        for chunk, record in enumerate(compressed_records):
            page = page_table[seq, chunk // 2].long()
            offset = chunk % 2
            compressed_cache[page, offset * 576:(offset + 1) * 576] = record[:576]
            compressed_cache[page, 1152 + offset * 8:1152 + (offset + 1) * 8] = record[576:]
        for i, position in enumerate(positions):
            first = max(0, position + 1 - 128)
            slots = seq_slots[first:position + 1].int()
            window_slots.append(torch.nn.functional.pad(slots, (0, 128 - len(slots)), value=-1))
            keys = torch.cat((compressed[:(position + 1) // 128], swa[first:position + 1]))
            query = q[i, :heads]
            scores = (query.float() @ keys.T) * (512 ** -0.5)
            scores = torch.cat((scores, sink[:, None]), dim=1)
            prob = scores.softmax(-1)[:, :-1]
            expected.append(prob @ keys)
            logsum.append(scores.logsumexp(-1))
            bf_scores = ((query @ keys.bfloat16().T).float() * (512 ** -0.5))
            bf_prob = torch.cat((bf_scores, sink[:, None]), dim=1).softmax(-1)[:, :-1]
            bf16.append((bf_prob.bfloat16() @ keys.bfloat16()).float())
            queries.append(query)
            seqs.append(seq)
            pos.append(position)

    def launch(ids):
        qi = torch.stack([queries[i] for i in ids])
        pi = torch.tensor([pos[i] for i in ids], dtype=torch.int32, device=device)
        si = torch.tensor([seqs[i] for i in ids], dtype=torch.int32, device=device)
        wi = torch.stack([window_slots[i] for i in ids])
        out = torch.empty_like(qi)
        lse = torch.empty(qi.shape[:2], dtype=torch.float32, device=device)
        hca.launch(qi, pi, si, page_table, compressed_cache, wi, swa_cache, sink, out, lse,
                   scalars=(len(ids), page_stride))
        return out, lse

    out, lse = launch(range(len(queries)))
    ref, ref_bf16, ref_lse = (torch.stack(values) for values in (expected, bf16, logsum))
    assert torch.isfinite(out).all() and out.count_nonzero() and torch.isfinite(ref_bf16).all()
    rmse = (out.float() - ref).square().mean(dim=(1, 2)).sqrt()
    bf_rmse = (ref_bf16 - ref).square().mean(dim=(1, 2)).sqrt()
    assert torch.all(rmse <= bf_rmse + 2e-7), (rmse, bf_rmse)
    torch.testing.assert_close(lse, ref_lse, rtol=2e-6, atol=2e-5)
    for i in range(len(queries)):
        single, single_lse = launch([i])
        assert torch.equal(single[0], out[i]) and torch.equal(single_lse[0], lse[i]), (seqs[i], pos[i])
    return {"positions": pos, "sequences": seqs, "heads": heads, "rmse": rmse.tolist(),
            "bf16_rmse": bf_rmse.tolist(), "max_abs_lse": (lse - ref_lse).abs().max().item(),
            "single_vs_mixed_bitwise": True}
