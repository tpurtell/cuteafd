"""Layer-major, single-request CSA reference for Ling-3.3-flash.

The vendor's modeling_bailing_moe_v3_3.py:1009-1100,1180-1216 specifies
the block budget and absorbed MLA. All attention math is FP32 except the
BF16 phase table. Reuse the independent Ling KDA, FP8 reader and MoE.
"""
import torch
import torch.nn.functional as F

from families.ling3 import model as ling


class Config(ling.Config):
    def is_mla(self, index):
        return self.layer_group_size[index] == 0


def contract(c, index=None, *, include_experts=True):
    result = ling.tensor_contract(c, index, include_experts=include_experts)
    if index is None or not c.is_mla(index):
        return result
    prefix = f"model.layers.{index}.attention."
    # The compressed release stores absorbed K/V matrices, no kv_b projection.
    del result[prefix + "kv_b_proj.weight"]
    result.pop(prefix + "kv_b_proj.weight_scale_inv", None)
    h, d = c.hidden_size, c.index_head_dim
    for key, shape in {
        "w_kc": [c.num_attention_heads, c.qk_nope_head_dim, c.kv_lora_rank],
        "w_vc": [c.num_attention_heads, c.kv_lora_rank, c.v_head_dim],
        "indexer.wq_b.weight": [c.index_n_heads * d, c.q_lora_rank],
        "indexer.wk.weight": [d, h],
        "indexer.wk_gate.weight": [d, h],
        "indexer.wk_gate_ape": [c.index_compress_ratio, d],
        "indexer.weights_proj.weight": [c.index_n_heads, h],
        "indexer.k_norm.weight": [d],
        "indexer.k_norm.bias": [d],
    }.items():
        result[prefix + key] = (shape, "BF16")
    return result


class Checkpoint(ling.Checkpoint):
    def layer(self, c, index, *, experts_on_device=True):
        if not c.is_mla(index):
            return super().layer(c, index, experts_on_device=experts_on_device)
        prefix = f"model.layers.{index}."
        result = {name.removeprefix(prefix): self.weight(name)
                  for name in contract(c, index, include_experts=False)
                  if not name.endswith("weight_scale_inv")}
        device = self.device if experts_on_device else torch.device("cpu")
        result["experts"] = self.packed_experts(c, prefix, device)
        return result


def rotate_front(x, cos, sin):
    front, rest = x.split([cos.size(-1), x.size(-1) - cos.size(-1)], -1)
    return torch.cat((ling.rotate(front, cos, sin), rest), -1)


def index_features(x, q_low, cos, sin, w, c):
    r, d = c.index_compress_ratio, c.index_head_dim
    end = len(x) // r * r
    if end <= c.index_topk:
        return None
    prefix = "attention.indexer."

    def project(name, inputs):
        return ling.linear(inputs, w[prefix + name + ".weight"])

    raw = project("wk", x[:end]).view(-1, r, d)
    gates = project("wk_gate", x[:end]).view(-1, r, d) + w[prefix + "wk_gate_ape"]
    pooled = (raw * gates.softmax(1)).sum(1)
    keys = F.layer_norm(pooled, (d,), w[prefix + "k_norm.weight"],
                        w[prefix + "k_norm.bias"], c.index_k_norm_eps)
    keys = rotate_front(keys[:, None], cos[:end:r], sin[:end:r])[:, 0]
    queries = project("wq_b", q_low).view(-1, c.index_n_heads, d)
    return rotate_front(queries, cos, sin), keys, project("weights_proj", x)


def sparse_mask(start, stop, features, c, device, *, width=None):
    """Only complete blocks compete. A partial block retains its causal prefix."""
    width = stop if width is None else width
    rows = torch.arange(start, width, device=device)[:, None]
    cols = torch.arange(width, device=device)
    visible = (cols <= rows) & (cols < stop)
    r = c.index_compress_ratio
    valid_k = stop // r
    if valid_k * r <= c.index_topk:
        return visible
    count = width // r
    queries, keys, weights = features
    pad_q = width - stop
    pad_k = count - valid_k
    q_tile = F.pad(queries[start:stop], (0, 0, 0, 0, 0, pad_q)) if pad_q else queries[start:stop]
    k_tile = F.pad(keys[:valid_k], (0, 0, 0, pad_k)) if pad_k else keys[:valid_k]
    w_tile = F.pad(weights[start:stop], (0, 0, 0, pad_q)) if pad_q else weights[start:stop]
    scores = q_tile @ k_tile.T
    scores = (scores.relu() * w_tile[:, :, None]).sum(1)
    block_end = torch.arange(1, count + 1, device=device) * r
    complete = (block_end <= rows + 1) & (block_end <= stop)
    best = scores.masked_fill(~complete, -torch.inf).topk(c.index_topk // r).indices
    keep = (~complete).scatter(1, best, True)
    visible[:, :count * r] &= keep.repeat_interleave(r, dim=1)
    return visible


def attention(x, w, c, positions, numerics):
    cos, sin = ling.mrope_phase(positions, c, numerics)
    heads, rank = c.num_attention_heads, c.kv_lora_rank

    def project(name, inputs):
        return ling.linear(inputs, w["attention." + name + ".weight"])

    def norm(name, inputs):
        return ling.latent_norm(inputs, w["attention." + name + "_layernorm.weight"],
                                c.rms_norm_eps, numerics)

    q_low = norm("q_a", project("q_a_proj", x))
    features = index_features(x, q_low, cos, sin, w, c)
    q = project("q_b_proj", q_low).view(len(x), heads, c.qk_head_dim)
    kv = project("kv_a_proj_with_mqa", x)
    latent = norm("kv_a", kv[:, :rank])
    key = torch.cat((latent, ling.rotate(kv[:, None, rank:], cos, sin)[:, 0]), -1)
    gate = ling.mla_gate(project("g_proj", x), numerics)
    tile = ling.ROWS if ling.ATTENTION_TILED else len(x)
    output = []
    for start in range(0, len(x), tile):
        stop = min(start + tile, len(x))
        valid = stop - start
        width = start + tile
        plain, rot = q[start:stop].split([c.qk_nope_head_dim, c.qk_rope_head_dim], -1)
        rot = ling.rotate(rot, cos[start:stop], sin[start:stop])
        pad_q = tile - valid
        pad_k = width - stop
        if pad_q:
            plain = F.pad(plain, (0, 0, 0, 0, 0, pad_q))
            rot = F.pad(rot, (0, 0, 0, 0, 0, pad_q))
        absorbed = torch.einsum("thd,hdr->thr", plain, w["attention.w_kc"])
        query = torch.cat((absorbed, rot), -1)
        key_tile = F.pad(key[:stop], (0, 0, 0, pad_k)) if pad_k else key[:stop]
        latent_tile = F.pad(latent[:stop], (0, 0, 0, pad_k)) if pad_k else latent[:stop]
        scores = (query @ key_tile.T) * c.qk_head_dim ** -0.5
        keep = sparse_mask(start, stop, features, c, x.device, width=width)
        probs = scores.masked_fill_(~keep[:, None], -torch.inf).softmax(-1)
        context = probs @ latent_tile
        values = torch.einsum("thr,hrd->thd", context, w["attention.w_vc"])
        output.append(values[:valid] * gate[start:stop, :, None])
    return project("dense", torch.cat(output).flatten(1))


def layer_forward(hidden, w, c, index, positions=None, *, numerics):
    if not c.is_mla(index):
        return ling.layer_forward(hidden, w, c, index, positions, numerics=numerics)
    if positions is None:
        positions = ling.text_positions(len(hidden), device=hidden.device)
    x = ling.norm(hidden, w["input_layernorm.weight"], c.rms_norm_eps)
    hidden = hidden + attention(x, w, c, positions, numerics)
    x = ling.norm(hidden, w["post_attention_layernorm.weight"], c.rms_norm_eps)
    return hidden + ling.moe(x, w, c, index, numerics)
