#!/usr/bin/env python3
"""DFlash2 drafters for GLM 5.3 (incoai/GLM-5.3-DFlash2), GLM 5.3 Flash
(incoai/GLM-5.3-Flash-DFlash2) and LFM3 (LiquidAI/LFM3-1.7B-DFlash2, driven by
families/lfm3/dflash2.py) in plain PyTorch.

The oracle the engine's drafter is compared with. Semantics are those of the
upstream DFlash2DraftModel as glmrt reproduced them bit for bit
(python/reference/glmrt_reference/{dspark_update,dspark_body,dflash_head}_capture.py
in ../glmrt-release), written as BF16 torch statements:

  context  fused = RMSNorm(fc(concat(target layer outputs, target_layer_ids)))
           (GLM 5.3 Flash: each output is the BF16 mean of the four mHC
           streams, the golden's layerNN.bin [T, 4, hidden])
           per draft layer: K = rope(k_norm(k_proj(fused))), V = v_proj(fused)
  block    [anchor, mask x 7] embeddings at positions p..p+7; per layer:
           n = RMSNorm(h); dyn = attention_conv.kernel_projection(n)
           qkv(conv0(n)) -> q/k norm, rope; non-causal attention over the
           last <= 2048 context entries and the whole block (with
           --row-window, the Flash default, block row r at p + r sees only
           context positions q with p + r - q < 2048, upstream's sliding
           window); o_proj;
           h += conv1(o); n = RMSNorm(h); the MLP likewise with mlp_conv.
           conv_s(x)[r] = base[s,0]*x[r] + dyn[r,s,0]*x[r] + base[s,1]*x[r-1]
           + dyn[r,s,1]*x[r-1] (per 16-channel group, x[-1] = 0 in the block),
           each term accumulated in BF16 as upstream does.
  head     logits = lm_head(norm(h))[1:8]; top-16 per row; the selector walks
           the rows greedily: score_k = unary_k + ((pred_cb[prev] * proj(h)) .
           succ_cb[cand_k]) in BF16, prev = anchor, then each chosen token.

Writes, for every anchor position p in --positions (context = golden taps of
rows 0..p-1, anchor = tokens[p]):
  drafts.bin    u32 [N, 7]
  features.bin  f32 [N, 7, 4]  margin, best probability, entropy, rank among the 16
  hidden.bin    bf16 [N, 8, hidden] final-norm output
  meta.json

  reference.py --draft SNAP --target SNAP --golden DIR --positions 64:1500:16 --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from reference_precision import configure_reference_precision  # noqa: E402

EPS = 1e-5


def rms(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Qwen3RMSNorm: the unit-RMS value is rounded to BF16 before the weight."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def rope(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """rotate_half RoPE on [n, heads, dim] with BF16 cos/sin, as transformers."""
    dim = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.int64).float() / dim))
    freqs = positions.float()[:, None] * inv[None]
    emb = torch.cat([freqs, freqs], -1)
    cos, sin = emb.cos().to(x.dtype)[:, None], emb.sin().to(x.dtype)[:, None]
    half = dim // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], -1)
    return x * cos + rotated * sin


def rope_interleaved(x: torch.Tensor, positions: torch.Tensor, theta: float) -> torch.Tensor:
    """RoPE on the pairs (2i, 2i + 1) of [n, heads, dim] (rope_is_neox_style false), BF16 cos/sin."""
    dim = x.shape[-1]
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=x.device, dtype=torch.int64).float() / dim))
    freqs = positions.float()[:, None] * inv[None]
    cos = freqs.cos().repeat_interleave(2, -1).to(x.dtype)[:, None]
    sin = freqs.sin().repeat_interleave(2, -1).to(x.dtype)[:, None]
    rotated = torch.stack([-x[..., 1::2], x[..., 0::2]], -1).flatten(-2)
    return x * cos + rotated * sin


# Tensor names of the native DFlash2 layout (config.json without dflash_config: LFM3) by the Qwen3-style name.
NATIVE_NAMES = {"k_norm": "k_layernorm", "q_norm": "q_layernorm", "o_proj": "out_proj",
                "gate_proj": "w1", "up_proj": "w3", "down_proj": "w2"}


def conv(x: torch.Tensor, dyn: torch.Tensor, base: torch.Tensor, side: int, group: int) -> torch.Tensor:
    """Two-tap grouped dynamic convolution over block rows ([B, H], row 0 has no predecessor)."""
    groups = x.shape[-1] // group
    d0 = dyn[:, side * 2 * groups:side * 2 * groups + groups].repeat_interleave(group, -1)
    d1 = dyn[:, side * 2 * groups + groups:(side + 1) * 2 * groups].repeat_interleave(group, -1)
    prev = torch.zeros_like(x)
    prev[1:] = x[:-1]
    out = base[side, 0] * x
    out = torch.addcmul(out, d0, x)
    out = out + base[side, 1] * prev
    return torch.addcmul(out, d1, prev)


class Drafter:
    def __init__(self, draft: Path, target: Path, device: str):
        self.cfg = json.loads((draft / "config.json").read_text())
        target_cfg = json.loads((target / "config.json").read_text())
        # Native layout: the DFlash2 keys are top-level, the block is masked with the target's pad
        # token (lfm3-metal: "this engine masks the block with <|pad|>"), every context row is visible.
        self.native = "dflash_config" not in self.cfg
        dc = self.cfg if self.native else self.cfg["dflash_config"]
        self.block, self.taps = dc["block_size"], dc["target_layer_ids"]
        self.mask = target_cfg["pad_token_id"] if self.native else dc["mask_token_id"]
        self.group, self.topk = dc["conv_group_size"], dc["selector_top_k"]
        self.heads, self.kv_heads = self.cfg["num_attention_heads"], self.cfg["num_key_value_heads"]
        self.head_dim = self.cfg["head_dim"]
        self.theta = float(self.cfg["rope_theta"] if self.native else self.cfg["rope_parameters"]["rope_theta"])
        self.window, self.layers = self.cfg.get("sliding_window"), self.cfg["num_hidden_layers"]
        self.device = device
        self.eps = self.cfg["norm_eps" if self.native else "rms_norm_eps"]
        self.rope = rope if self.cfg.get("rope_is_neox_style", True) else rope_interleaved
        self.post_softcap = dc.get("final_logit_softcapping") if dc.get("selector_softcap_mode") == "after_correction" else None
        f = safe_open(str(draft / "model.safetensors"), framework="pt", device=device)
        self.w = {k: f.get_tensor(k) for k in f.keys()}
        if self.native:
            for ours, theirs in NATIVE_NAMES.items():
                for k in [k for k in self.w if k.endswith(f".{theirs}.weight")]:
                    self.w[k.removesuffix(f"{theirs}.weight") + f"{ours}.weight"] = self.w.pop(k)
        index_path = target / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())["weight_map"] if index_path.exists() else None
        self.target_files = {}

        def target_tensor(name: str) -> torch.Tensor:
            shard = index[name] if index else "model.safetensors"
            if shard not in self.target_files:
                self.target_files[shard] = safe_open(str(target / shard), framework="pt", device="cpu")
            return self.target_files[shard].get_tensor(name)

        self.mhc = target_cfg.get("model_type") == "glm5_next"
        prefix = "model.language_model." if self.mhc else "model."
        self.inkling = target_cfg.get("model_type") == "inkling2_loop"
        if self.inkling:
            self.embed = target_tensor("model.llm.embed.weight")
            self.embed_norm = target_tensor("model.llm.embed_norm.weight").to(device)
            self.embed_eps = target_cfg["text_config"]["rms_norm_eps"]
            self.lm_head = target_tensor("model.llm.unembed.weight").to(device)
            self.valid_vocab = target_cfg["text_config"]["unpadded_vocab_size"]
        else:
            self.embed = target_tensor(prefix + "embed_tokens.weight")
            tied = target_cfg.get("tie_word_embeddings", False)
            self.lm_head = (self.embed if tied else target_tensor("lm_head.weight")).to(device)
            self.valid_vocab = self.cfg["vocab_size"]

    def context(self, taps: torch.Tensor, positions: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Per-layer context K (roped) and V for tap rows [n, 6 * hidden]."""
        fused = rms(F.linear(taps, self.w["fc.weight"]), self.w["hidden_norm.weight"], self.eps)
        out = []
        for l in range(self.layers):
            p = f"layers.{l}.self_attn."
            k = F.linear(fused, self.w[p + "k_proj.weight"]).view(-1, self.kv_heads, self.head_dim)
            v = F.linear(fused, self.w[p + "v_proj.weight"]).view(-1, self.kv_heads, self.head_dim)
            out.append((self.rope(rms(k, self.w[p + "k_norm.weight"], self.eps), positions, self.theta), v))
        return out

    def block_embeddings(self, anchor: int) -> torch.Tensor:
        tokens = torch.tensor([anchor] + [self.mask] * (self.block - 1))
        h = self.embed[tokens].to(self.device)
        if self.inkling:
            # SGLang TP1 calls Inkling's get_input_embeddings callable, not .weight.
            xf = h.float()
            h = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + self.embed_eps)
                 * self.embed_norm.float()).to(h.dtype)
        return h

    def body(self, anchor: int, position: int, ctx: list[tuple[torch.Tensor, torch.Tensor]],
             row_window: bool = False) -> torch.Tensor:
        """Final-norm output [block, hidden] of one block at `position` (the
        context holds positions position - len(ctx) .. position - 1)."""
        mask = None
        if row_window:
            n = ctx[0][0].shape[0]
            q = torch.arange(position, position + self.block, device=self.device)[:, None]
            k = torch.cat([torch.arange(position - n, position, device=self.device),
                           torch.arange(position, position + self.block, device=self.device)])[None]
            mask = (q - k).abs() < self.window
        h = self.block_embeddings(anchor)
        positions = torch.arange(position, position + self.block, device=self.device)
        n = rms(h, self.w["layers.0.input_layernorm.weight"], self.eps)
        for l in range(self.layers):
            p = f"layers.{l}."
            dyn = F.linear(n, self.w[p + "attention_conv.kernel_projection.weight"])
            base = self.w[p + "attention_conv.base_kernel"]
            x = conv(n, dyn, base, 0, self.group)
            a = p + "self_attn."
            q = F.linear(x, self.w[a + "q_proj.weight"]).view(self.block, self.heads, self.head_dim)
            k = F.linear(x, self.w[a + "k_proj.weight"]).view(self.block, self.kv_heads, self.head_dim)
            v = F.linear(x, self.w[a + "v_proj.weight"]).view(self.block, self.kv_heads, self.head_dim)
            q = self.rope(rms(q, self.w[a + "q_norm.weight"], self.eps), positions, self.theta)
            k = self.rope(rms(k, self.w[a + "k_norm.weight"], self.eps), positions, self.theta)
            kc, vc = ctx[l]
            keys, values = torch.cat([kc, k]), torch.cat([vc, v])
            attn = F.scaled_dot_product_attention(q.transpose(0, 1)[None], keys.transpose(0, 1)[None],
                values.transpose(0, 1)[None], attn_mask=mask, is_causal=False, enable_gqa=True,
                scale=1.0 / math.sqrt(self.head_dim))
            attn = attn[0].transpose(0, 1).reshape(self.block, -1)
            o = F.linear(attn, self.w[a + "o_proj.weight"])
            h = h + conv(o, dyn, base, 1, self.group)
            n = rms(h, self.w[p + "post_attention_layernorm.weight"], self.eps)
            dyn = F.linear(n, self.w[p + "mlp_conv.kernel_projection.weight"])
            base = self.w[p + "mlp_conv.base_kernel"]
            x = conv(n, dyn, base, 0, self.group)
            m = p + "mlp."
            act = F.silu(F.linear(x, self.w[m + "gate_proj.weight"])) * F.linear(x, self.w[m + "up_proj.weight"])
            d = F.linear(act, self.w[m + "down_proj.weight"])
            h = h + conv(d, dyn, base, 1, self.group)
            last = l + 1 == self.layers
            n = rms(h, self.w["norm.weight" if last else f"layers.{l + 1}.input_layernorm.weight"], self.eps)
        return n

    def select(self, anchor: int, hidden: torch.Tensor) -> tuple[list[int], list[list[float]]]:
        """Greedy candidate path over rows 1.. of the block."""
        rows = hidden[1:]
        logits = F.linear(rows, self.lm_head[:self.valid_vocab])
        unary, candidates = torch.topk(logits, self.topk, dim=-1)
        projected = F.linear(rows, self.w["candidate_selector.hidden_projection.weight"])
        pred_cb = self.w["candidate_selector.predecessor_codebook"]
        succ_cb = self.w["candidate_selector.successor_codebook"]
        previous, tokens, features = anchor, [], []
        for i in range(rows.shape[0]):
            conditioned = pred_cb[previous] * projected[i]
            transition = torch.einsum("r,kr->k", conditioned, succ_cb[candidates[i]])
            scores = unary[i] + transition
            if self.post_softcap is not None:
                scores = self.post_softcap * torch.tanh(scores / self.post_softcap)
            scores = scores.float()
            best = scores.max()
            index = int((scores == best).nonzero()[0])
            runner = torch.where(torch.arange(self.topk, device=scores.device) == index,
                torch.tensor(-math.inf, device=scores.device), scores).max()
            shifted = scores - best
            mass = shifted.exp()
            total = mass.sum()
            entropy = total.log() - (mass * shifted).sum() / total
            features.append([float(best - runner), float(1.0 / total), float(entropy), float(index)])
            previous = int(candidates[i, index])
            tokens.append(previous)
        return tokens, features


def mini_fixture(draft: Path, target: Path, out: Path, device: str):
    """Real checkpoint oracle on deterministic, fixed BF16 context inputs."""
    precision = configure_reference_precision()
    model = Drafter(draft, target, device)
    assert model.inkling
    out.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.inference_mode():
        rows = 1031
        width = len(model.taps) * model.cfg["hidden_size"]
        taps = ((torch.arange(rows * width, device=device, dtype=torch.int64) * 17 % 251).float() / 128 - 1).reshape(rows, width).bfloat16()
        taps.cpu().view(torch.int16).numpy().tofile(out / "taps.bin")
        ctx = model.context(taps, torch.arange(rows, device=device))
        result = []
        for anchor in (101, 501, 1013, 200006):
            h = model.body(anchor, rows, ctx, True)
            tokens, features = model.select(anchor, h)
            logits = F.linear(h[1:], model.lm_head[:model.valid_vocab]).float()
            logits.cpu().numpy().tofile(out / f"logits-{anchor}.bin")
            result.append(dict(anchor=anchor, tokens=tokens, features=features))
        (out / "meta.json").write_text(json.dumps(dict(rows=rows, results=result, precision=precision)))


def parse_positions(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if ":" in part:
            a, b, *s = (int(x) for x in part.split(":"))
            out.extend(range(a, b, s[0] if s else 1))
        else:
            out.append(int(part))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--golden", type=Path)
    parser.add_argument("--mini-fixture", action="store_true")
    parser.add_argument("--positions", help="anchor positions, e.g. 64:1500:16,1510")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--row-window", type=int, choices=(0, 1), help="per-row sliding window (default: 1 for a "
                        "glm5_next target, else 0)")
    args = parser.parse_args()
    if args.mini_fixture:
        return mini_fixture(args.draft, args.target, args.out, args.device)
    if args.golden is None or args.positions is None:
        parser.error("--golden and --positions are required without --mini-fixture")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    precision = configure_reference_precision()
    drafter = Drafter(args.draft, args.target, args.device)
    tokens = torch.frombuffer(bytearray((args.golden / "tokens.bin").read_bytes()), dtype=torch.int32)
    hidden_size = drafter.cfg["hidden_size"]
    taps = []
    for layer in drafter.taps:
        raw = torch.frombuffer(bytearray((args.golden / f"layer{layer:02d}.bin").read_bytes()), dtype=torch.bfloat16)
        if drafter.mhc:
            # FP32 sum of the four streams in order, then the division, rounded to BF16.
            streams = raw.view(-1, 4, hidden_size).float()
            raw = (((streams[:, 0] + streams[:, 1]) + streams[:, 2]) + streams[:, 3]) / 4
            raw = raw.to(torch.bfloat16)
        taps.append(raw.view(-1, hidden_size))
    taps = torch.cat(taps, -1).to(args.device)
    positions = parse_positions(args.positions)
    rows = torch.arange(taps.shape[0], device=args.device)
    row_window = bool((drafter.mhc or drafter.inkling) if args.row_window is None else args.row_window)
    with torch.no_grad():
        ctx = drafter.context(taps, rows)
        drafts, features, hidden = [], [], []
        for p in positions:
            first = max(0, p - drafter.window)
            window = [(k[first:p], v[first:p]) for k, v in ctx]
            h = drafter.body(int(tokens[p]), p, window, row_window)
            t, f = drafter.select(int(tokens[p]), h)
            drafts.append(t)
            features.append(f)
            hidden.append(h.cpu())
    args.out.mkdir(parents=True, exist_ok=True)
    torch.tensor(drafts, dtype=torch.int32).numpy().tofile(args.out / "drafts.bin")
    torch.tensor(features, dtype=torch.float32).numpy().tofile(args.out / "features.bin")
    torch.stack(hidden).view(torch.int16).numpy().tofile(args.out / "hidden.bin")
    truth = [[int(tokens[p + 1 + i]) if p + 1 + i < len(tokens) else -1 for i in range(drafter.block - 1)]
             for p in positions]
    accepted = [next((i for i, (d, t) in enumerate(zip(ds, ts)) if d != t), len(ds)) for ds, ts in zip(drafts, truth)]
    (args.out / "meta.json").write_text(json.dumps({"precision": precision, "positions": positions, "accepted_vs_tokens": accepted,
        "mean_accepted": sum(accepted) / len(accepted)}, indent=1))
    print(f"{len(positions)} anchors, mean accepted prefix vs golden tokens {sum(accepted) / len(accepted):.2f}")


if __name__ == "__main__":
    main()
