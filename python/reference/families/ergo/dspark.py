"""Pinned Amazon-FMR/Ergo-dspark drafter semantics over the shared block oracle (#530).

Nothing is inferred from the checkpoint. The wrapper asserts the pinned config and
passes every semantic parameter to the shared oracle
(families/glm5_flash/dspark/reference.py) explicitly.

Mask. SpecForge DSparkDraftModel attention is non-causal inside the block. HF's SDPA
and eager paths ignore `sliding_window`, so the reference semantics would depend on
the attention backend; this pins the FlashAttention rule of
third_party/transformers@62d7ebd7de, modeling_flash_attention_utils.py:650-655:
window_size=(W-1, W-1), applied only when the key length is above W. FlashAttention
aligns query i of a q_len x k_len problem with key i + k_len - q_len, so block row r at
absolute position p + r sees the context keys at positions >= p + r - W + 1 and every
block key (their distance is at most block - 1 < W). That is the native kernel's
`lowest = end + row - W + 1`.

Taps. LayerExit(1, 16, 31, 46, 61) of the target: Ergo's F32 residual after each
layer's final reduction, cast to BF16 (round to nearest even), concatenated in
projector order. Head: the target vocabulary head (BF16 original view).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = "Amazon-FMR/Ergo-dspark"
REVISION = "dd6ea892381880c614a3b6167efb37ebd6dc781f"
CONFIG_SHA256 = "38942926d974e23d70d97892c3dfe293933fd0e74dbf83cade0ac8252110c5c7"
WINDOW = 32768
CAUSAL = False
TAPS = (1, 16, 31, 46, 61)
BLOCK = 8
MASK_TOKEN = 4

# Every config field the reference semantics depend on, as pinned.
CONFIG = {
    "architectures": ["DSparkDraftModel"],
    "block_size": BLOCK,
    "hidden_size": 8192,
    "num_hidden_layers": 5,
    "num_attention_heads": 64,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 16384,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-12,
    "vocab_size": 262144,
    "draft_vocab_size": 262144,
    "num_target_layers": 64,
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": WINDOW,
    "use_sliding_window": True,
    "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
    "markov_head_type": "vanilla",
    "markov_rank": 256,
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
}
DFLASH_CONFIG = {
    "attention_mode": "gqa",
    "projector_type": "dspark",
    "mask_token_id": MASK_TOKEN,
    "target_layer_ids": list(TAPS),
    "markov_head_type": "vanilla",
    "markov_rank": 256,
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
}
# Dialect markers that would change the semantics if a revision added them.
ABSENT = ("speculators_model_type", "sliding_window_non_causal", "is_causal")


def check_config(cfg: dict) -> None:
    """Raise unless `cfg` is the pinned SpecForge sliding-window config."""
    differs = {key: (cfg.get(key), value) for key, value in CONFIG.items() if cfg.get(key) != value}
    dflash = cfg.get("dflash_config") or {}
    differs.update({f"dflash_config.{key}": (dflash.get(key), value)
                    for key, value in DFLASH_CONFIG.items() if dflash.get(key) != value})
    present = [key for key in ABSENT if key in cfg]
    if differs or present:
        raise ValueError(f"{REPO}@{REVISION} config differs: {differs}, unexpected keys {present}")


def check_snapshot(snapshot: Path) -> dict:
    """The pinned revision's snapshot folder and config bytes; returns the config."""
    snapshot = Path(snapshot)
    expected = "models--" + REPO.replace("/", "--")
    if (snapshot.name, snapshot.parent.name, snapshot.parent.parent.name) != (REVISION, "snapshots", expected):
        raise ValueError(f"{snapshot} is not {REPO}@{REVISION}")
    raw = (snapshot / "config.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA256:
        raise ValueError(f"{snapshot}/config.json differs from the pinned bytes")
    cfg = json.loads(raw)
    check_config(cfg)
    return cfg


def visible(query_position: int, key_position: int, key_length: int, window: int = WINDOW) -> bool:
    """The pinned FlashAttention rule for one non-causal query/key pair."""
    if key_length <= window:
        return True
    return query_position - (window - 1) <= key_position <= query_position + (window - 1)


def pinned_mask(position: int, context: int, block: int = BLOCK, window: int = WINDOW):
    """[block, context + block] visibility of the block at absolute `position` over
    context keys position - context .. position - 1 and the block itself."""
    import torch

    keys = torch.arange(position - context, position + block)
    queries = torch.arange(position, position + block)
    if context + block <= window:
        return torch.ones(block, context + block, dtype=torch.bool)
    distance = keys[None, :] - queries[:, None]
    return (distance >= -(window - 1)) & (distance <= window - 1)


def tap_rows(residuals):
    """[rows, 5 * hidden] BF16 drafter context input from the five F32 LayerExit
    residuals, in TAPS order. The cast is PyTorch's round to nearest even."""
    import torch

    if len(residuals) != len(TAPS):
        raise ValueError(f"expected {len(TAPS)} tap residuals")
    shape = residuals[0].shape
    if any(r.dtype != torch.float32 or r.shape != shape or r.shape[-1] != CONFIG["hidden_size"]
           for r in residuals):
        raise ValueError("tap residuals must be F32 [rows, hidden] of one shape")
    return torch.cat([r.to(torch.bfloat16) for r in residuals], -1)


def load_drafter(snapshot: Path, device: str, target: Path):
    """The shared oracle bound to the pin, with window and causality set explicitly."""
    check_snapshot(snapshot)
    from families.glm5_flash.dspark import reference as oracle

    drafter = oracle.Drafter(Path(snapshot), device, causal=CAUSAL, target=Path(target))
    drafter.window, drafter.causal = WINDOW, CAUSAL
    if (tuple(drafter.taps), drafter.block, drafter.mask) != (TAPS, BLOCK, MASK_TOKEN):
        raise ValueError("shared oracle disagrees with the pinned taps, block or mask token")
    return drafter


def oracle_argv(snapshot, taps, target, positions, out, kv_cache="bf16", device="cuda"):
    """The shared oracle's golden-replay arguments with every semantic parameter pinned
    (#530 drafter oracle): dense taps (`--streams 1`), non-causal, window W. The shared
    replay limits context to the last W keys (`p - W`); the pinned per-row rule differs
    only past W keys, so oracle windows stay below W tokens."""
    return ["--draft", str(snapshot), "--golden", str(taps), "--target", str(target), "--streams", "1",
            "--causal", str(int(CAUSAL)), "--context-window", str(WINDOW), "--positions", str(positions),
            "--out", str(out), "--kv-cache", kv_cache, "--device", device]


def main(argv=None):
    """Drafter oracle on engine taps (`ergo-golden --dump-taps` output, layerNN.bin + tokens.bin):
    writes drafts.bin, confidence.bin, hidden.bin and meta.json for `ergo-golden --draft-oracle`."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--draft", type=Path, required=True, help=f"{REPO}@{REVISION} snapshot")
    parser.add_argument("--taps", type=Path, required=True, help="ergo-golden --dump-taps directory")
    parser.add_argument("--target", type=Path, required=True, help="Ergo snapshot with the BF16 embedding and head")
    parser.add_argument("--positions", required=True, help="anchor positions, e.g. 64:2000:16")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kv-cache", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    check_snapshot(args.draft)
    tokens = (args.taps / "tokens.bin").stat().st_size // 4
    if tokens >= WINDOW:
        parser.error(f"oracle windows stay below the {WINDOW}-key window")
    from families.glm5_flash.dspark import reference as oracle

    saved = sys.argv
    sys.argv = ["reference.py", *oracle_argv(args.draft, args.taps, args.target, args.positions, args.out,
                                             args.kv_cache, args.device)]
    try:
        oracle.main()
    finally:
        sys.argv = saved


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    main()
