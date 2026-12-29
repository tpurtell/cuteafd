#!/usr/bin/env python3
"""GPU Qualification Audit: `Qwen/Qwen3.5-27B-FP8` vs `BF16` Layer-61 Suffix Feature Parity.

Measures exact cosine similarity and relative L2 error on layer-61 suffix hidden states
(`[L_suffix, 5120]` BF16, cuDNN SDPA pinned, `use_cache=False`, exact MAGI-2 Chinese RULES prompt
with non-merging `\\n`/prompt BPE rebuild) against the BF16 baseline across canonical test prompts.

Gate threshold (RFC System §2.1 & Unified §1): `cosine >= 0.998`.
Ready to run once a GPU is acquired under `peerswarm resource exec`.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import torch

from magi2_companion.prompt_builder import (
    build_magi2_prompt,
    rebuild_input_ids_without_newline_merge,
)
from magi2_companion.qwen35_loader import PrunedQwen35Encoder

DEFAULT_PROMPTS: Dict[str, str] = {
    "sample_000": (
        "A cinematic tracking shot of a red vintage steam locomotive crossing a snow-covered "
        "stone viaduct at dusk, warm lantern light glowing from the windows, crisp whistle and "
        "rhythmic chugging echoing across the mountain valley."
    ),
    "sample_001": (
        "Close-up of a violinist playing an expressive solo on a rain-slicked cobblestone plaza "
        "at night, neon reflections rippling in puddles, soft rain patter blending with warm "
        "acoustic strings."
    ),
    "sample_enhanced_t2v": (
        "Camera: slow handheld push-in. Subject: an artisan pouring glowing molten glass into a "
        "graphite mold inside a dim workshop. Lighting: dramatic orange rim light with drifting "
        "sparks. Audio: deep furnace roar, crisp metallic clink, and soft sizzling steam."
    ),
}

COSINE_GATE = 0.998


def compute_feature_metrics(a: torch.Tensor, b: torch.Tensor) -> Dict[str, float]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())
    rel_l2 = float((torch.linalg.vector_norm(af - bf) / torch.linalg.vector_norm(bf).clamp_min(1e-12)).item())
    max_abs = float((af - bf).abs().max().item())
    return {"cosine": cos, "rel_l2": rel_l2, "max_abs": max_abs}


def run_audit(fp8_dir: Path, bf16_dir: Path, device: str, out_json: Path | None) -> int:
    fp8_enc = PrunedQwen35Encoder(fp8_dir, device=device)
    bf16_enc = PrunedQwen35Encoder(bf16_dir, device=device)

    fp8_plan = fp8_enc.load()
    fp8_feats: Dict[str, torch.Tensor] = {}
    for name, prompt in DEFAULT_PROMPTS.items():
        built = build_magi2_prompt(prompt)
        rebuilt = rebuild_input_ids_without_newline_merge(
            built, lambda s: fp8_enc.tokenizer.encode(s, add_special_tokens=False)
        )
        fp8_feats[name] = fp8_enc.encode_suffix_l61(rebuilt.input_ids, rebuilt.prompt_start).cpu()
    del fp8_enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    bf16_plan = bf16_enc.load()
    results: List[Dict[str, object]] = []
    all_pass = True
    for name, prompt in DEFAULT_PROMPTS.items():
        built = build_magi2_prompt(prompt)
        rebuilt = rebuild_input_ids_without_newline_merge(
            built, lambda s: bf16_enc.tokenizer.encode(s, add_special_tokens=False)
        )
        ref = bf16_enc.encode_suffix_l61(rebuilt.input_ids, rebuilt.prompt_start).cpu()
        metrics = compute_feature_metrics(fp8_feats[name], ref)
        passed = metrics["cosine"] >= COSINE_GATE
        all_pass = all_pass and passed
        results.append(
            {
                "prompt_id": name,
                "suffix_tokens": int(ref.shape[0]),
                "pass": passed,
                **metrics,
            }
        )

    report = {
        "fp8_model": str(fp8_dir),
        "bf16_model": str(bf16_dir),
        "cosine_gate": COSINE_GATE,
        "fp8_kept_tensors": len(fp8_plan.kept_tensors),
        "fp8_dropped_tensors": len(fp8_plan.dropped_tensors),
        "bf16_kept_tensors": len(bf16_plan.kept_tensors),
        "all_pass": all_pass,
        "prompts": results,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if out_json is not None:
        out_json.write_text(text + "\n", encoding="utf-8")
    return 0 if all_pass else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Qwen3.5-27B-FP8 vs BF16 layer-61 suffix cosine")
    ap.add_argument("--fp8-dir", type=Path, required=True)
    ap.add_argument("--bf16-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    sys.exit(run_audit(args.fp8_dir, args.bf16_dir, args.device, args.out_json))


if __name__ == "__main__":
    main()
