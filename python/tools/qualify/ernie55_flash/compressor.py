"""Validate C128 cache writers and pending-state transactions on ERNIE layer 0."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hca_attention import ROOT, _physical, _weights, model


def _check_records(records, reference):
    expected, rounded = _physical(reference)
    assert torch.equal(records[:, 576:], expected[:, 576:]), "incorrect UE8M0 scale/pad"
    scale = torch.exp2(records[:, 576:583].float() - 127).unsqueeze(-1)
    nope = (records[:, :448].contiguous().view(torch.float8_e4m3fn).float()
            .reshape(-1, 7, 64) * scale).flatten(1)
    rope = records[:, 448:576].contiguous().view(torch.bfloat16).float()
    actual = torch.cat((nope, rope), dim=1)
    assert torch.isfinite(actual).all() and actual.count_nonzero()
    # F32 reductions/FMA may cross a rounding midpoint. The distance from the
    # oracle must still equal the distance to its nearest representable value.
    error = (reference - actual).abs()
    ideal = (reference - rounded).abs()
    torch.testing.assert_close(error, ideal, rtol=5e-4, atol=2e-5)
    return {"byte_differences": int((records != expected).sum()),
            "max_rounding_error_above_nearest": float((error - ideal).max())}


def _packed_rows(pages, slots):
    return torch.stack([torch.cat((pages[s // 2, (s % 2) * 576:(s % 2 + 1) * 576],
                                   pages[s // 2, 1152 + (s % 2) * 8:1152 + (s % 2 + 1) * 8]))
                        for s in slots])


@torch.inference_mode()
def run(snapshot: Path, swa_write, compressor_pool, compressor_commit):
    """Launch exported writers and compare speculative, prefill and decode row histories."""
    model.configure_f32()
    snapshot = Path(snapshot)
    cfg = model.Config.parse(json.loads((snapshot / "config.json").read_bytes()))
    checkpoint = model.Checkpoint(snapshot, device="cuda")
    w = _weights(checkpoint, cfg)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    lengths = (2178, 261)
    X = []
    kv_embed = checkpoint.read_tensor("model.embed_tokens.weight")
    for genre, length in zip(("prose", "code"), lengths):
        text = (ROOT / f"rust/crates/cuteafd-bench/assets/corpus/{genre}.txt").read_text()
        tokens = tokenizer.encode(text, add_special_tokens=False).ids[:length]
        assert len(tokens) == length
        embed = kv_embed[tokens].to("cuda", dtype=torch.float32)
        _, _, x = model.mhc_pre(embed[:, None].expand(-1, cfg.hc_mult, -1), w,
                                "self_attention_hyper_connection", w["input_layernorm.weight"], cfg)
        X.append(x)
    del kv_embed
    checkpoint.close()

    cp = "self_attn.core_attention.compressor."
    kv = [model.linear(x, w[cp + "linear_wkv.weight"]).bfloat16() for x in X]
    gate = [model.linear(x, w[cp + "linear_wgate.weight"]).bfloat16() for x in X]
    raw_swa = [model.linear(x, w["self_attn.linear_kv_proj.weight"]).bfloat16() for x in X]
    ape = w[cp + "ape"]
    norm = w[cp + "norm.weight"].bfloat16()
    swa_norm = w["self_attn.kv_layernorm.weight"].bfloat16()
    positions = torch.arange(max(lengths), device="cuda", dtype=torch.int32)
    cos, sin = model.hca_phase(positions, cfg)
    phase = torch.cat((cos[:, 0, ::2], sin[:, 0, ::2]), dim=-1).contiguous()

    # Recycled slots above 2 GiB byte displacement exercise signed-64-bit
    # addressing. Only the live tails of these test slabs need initialization.
    first_slot = 2**31 // 584 + 1
    n = sum(lengths)
    swa = torch.empty((first_slot + n + 1, 584), device="cuda", dtype=torch.uint8)
    swa[first_slot:].fill_(0xA5)
    slots = torch.arange(first_slot + n - 1, first_slot - 1, -1, device="cuda", dtype=torch.int32)
    pos = torch.cat([positions[:length] for length in lengths])
    def write_swa(raw, position, dest):
        swa_write.launch(raw, swa_norm, phase, position.contiguous(), dest.contiguous(), swa,
                         scalars=(len(raw),))
    write_swa(torch.cat(raw_swa), pos, slots)
    ref = model.norm(torch.cat(raw_swa).float(), swa_norm.float(), cfg.rms_norm_eps)
    ref = model.rotate_tail(ref[:, None], cos[pos.long()], sin[pos.long()]).squeeze(1)
    actual = swa[slots.long()]
    swa_metrics = _check_records(actual, ref)
    probes = (126, 127, 128, 129, 2174, 2175, 2176, 2177)
    replay_slot = torch.tensor([first_slot + n], device="cuda", dtype=torch.int32)
    for p in probes:
        write_swa(raw_swa[0][p:p + 1], positions[p:p + 1], replay_slot)
        assert torch.equal(swa[-1], actual[p]), f"SWA row {p} changes with launch width"
    del swa

    first_page = 2**31 // 1728 + 1
    per_seq = (lengths[0] // 128 + 1) // 2
    live_pages = 2 * per_seq
    pages = torch.empty((first_page + live_pages, 1728), device="cuda", dtype=torch.uint8)
    pages[first_page:].fill_(0xA5)
    def new_state():
        # Poison all rows. A stale read at a boundary must be visible.
        return [torch.full((2, 256, 512), poison, device="cuda") for poison in (-13.5, 27.25)]

    def slot(s, pos):
        return (first_page + s * per_seq) * 2 + pos // 128

    def batch(spans, state, *, emit=True, accept=None):
        # spans: list of (sequence, absolute start, absolute exclusive end).
        meta, v, g = [], [], []
        for s, start, end in spans:
            first = len(meta)
            count = end - start
            accepted = count if accept is None else accept[s]
            meta.extend((p, s, first, first + accepted, slot(s, p) if p % 128 == 127 else -1)
                        for p in range(start, end))
            v.append(kv[s][start:end])
            g.append(gate[s][start:end])
        meta = torch.tensor(meta, dtype=torch.int32, device="cuda")
        v, g = torch.cat(v), torch.cat(g)
        if emit:
            compressor_pool.launch(v, g, ape, norm, phase, meta, *state, pages, scalars=(len(v),))
        compressor_commit.launch(v, g, ape, meta, *state, scalars=(len(v),))

    dense = new_state()
    batch([(s, 0, n) for s, n in enumerate(lengths)], dense)
    all_pages = pages[first_page:].clone()
    records, refs = [], []
    for s, n in enumerate(lengths):
        # Both pending planes retain precisely the latest 256 physical rows.
        p = torch.arange(n - 256, n, device="cuda")
        assert torch.equal(dense[0][s, p % 256], kv[s][p].float())
        assert torch.equal(dense[1][s, p % 256], gate[s][p].float() + ape[p % 128])
        groups = n // 128
        v = kv[s][:groups * 128].float().reshape(groups, 128, 512)
        g = gate[s][:groups * 128].float().reshape_as(v)
        pooled = (v * (g + ape).softmax(1)).sum(1)
        pooled = model.norm(pooled, norm.float(), cfg.rms_norm_eps)
        p = torch.arange(groups, device="cuda") * 128
        refs.append(model.rotate_tail(pooled[:, None], cos[p], sin[p]).squeeze(1))
        records.append(_packed_rows(pages, [slot(s, i * 128) for i in range(groups)]))
    comp_metrics = _check_records(torch.cat(records), torch.cat(refs))
    assert torch.all(all_pages[:, 1168:] == 0xA5), "compressed page padding was overwritten"

    # At each disputed boundary, compare each individual decode append with
    # one verify/mixed-sequence submit on the same committed prefix.
    pages[first_page:].fill_(0xA5)
    sequential = new_state()
    batch([(0, 0, 126), (1, 0, 124)], sequential)
    prefix_state = [t.clone() for t in sequential]
    prefix_cache = pages[first_page:].clone()
    for d in range(4):
        batch([(0, 126 + d, 127 + d), (1, 124 + d, 125 + d)], sequential)
    short_state = [t.clone() for t in sequential]
    short_cache = pages[first_page:].clone()
    for t, saved in zip(sequential, prefix_state):
        t.copy_(saved)
    pages[first_page:].copy_(prefix_cache)
    # Verify through 129 but accept only positions 126 and 124-125. The
    # emitted group is private, so discard it and retry from the accepted state.
    batch([(0, 126, 130), (1, 124, 128)], sequential, accept={0: 1, 1: 2})
    pages[first_page:].copy_(prefix_cache)
    accepted = [t.clone() for t in prefix_state]
    batch([(0, 126, 127), (1, 124, 126)], accepted)
    assert all(torch.equal(x, y) for x, y in zip(accepted, sequential))
    assert torch.equal(prefix_cache, pages[first_page:])
    batch([(1, 126, 128), (0, 127, 130)], sequential)
    assert all(torch.equal(x, y) for x, y in zip(short_state, sequential))
    assert torch.equal(short_cache, pages[first_page:])
    batch([(0, 130, 2174), (1, 128, 261)], sequential)
    for p in range(2174, 2178):
        batch([(0, p, p + 1)], sequential)
    assert all(torch.equal(x, y) for x, y in zip(dense, sequential))
    assert torch.equal(all_pages, pages[first_page:])
    return {"swa": swa_metrics, "compressed": comp_metrics, "tested_positions": list(probes),
            "mixed_lengths": list(lengths), "exact_decode_verify_prefill": True,
            "restored_pending_and_replayed": True}
