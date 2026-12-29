#!/usr/bin/env python3
"""GPU Qualification Audit: `Qwen/Qwen3.5-27B-FP8` Layer-61 Pruning & BF16 Parity.

Supports two qualification modes:
1. `--fp8-dir <path>` only (Self-Prune Audit):
   Compares pruned `Qwen3_5Model` (`embed_tokens + visual + layers[0..61]`, dropping
   `layers[62..63]`, `lm_head`, `norm`, and `mtp`) against the unpruned 64-layer
   `Qwen3_5ForConditionalGeneration` (`layers[0..63] + lm_head`, tapping layer 61 /
   `hidden_states[-3]`) on exact MAGI-2 Chinese RULES prompts with non-merging `\\n`/prompt
   BPE rebuild, measuring exact cosine, rel L2, max abs, bitwise match, resident VRAM GiB,
   and per-prompt latency.
2. `--fp8-dir <path> --bf16-dir <path>` (Cross-Precision Audit):
   Compares pruned FP8 vs pruned BF16 layer-61 suffix hidden states (`cosine >= 0.998`).
"""

from __future__ import annotations

import argparse
import gc
import json
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch

from magi2_companion.prompt_builder import (
    build_magi2_prompt,
    rebuild_input_ids_without_newline_merge,
)
from magi2_companion.qwen35_loader import (
    PRUNED_KEEP_LAST_LAYER,
    PrunedQwen35Encoder,
    ensure_offline_finegrained_fp8_fallback,
    should_keep_qwen35_tensor,
)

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
GIB = 1024.0**3


def compute_feature_metrics(a: torch.Tensor, b: torch.Tensor) -> Dict[str, object]:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0).item())
    rel_l2 = float(
        (torch.linalg.vector_norm(af - bf) / torch.linalg.vector_norm(bf).clamp_min(1e-12)).item()
    )
    max_abs = float((af - bf).abs().max().item())
    bitwise_exact = bool(torch.equal(a, b))
    finite = bool(torch.isfinite(a).all().item() and torch.isfinite(b).all().item())
    nonzero = bool((a.abs().sum().item() > 0.0) and (b.abs().sum().item() > 0.0))
    return {
        "cosine": cos,
        "rel_l2": rel_l2,
        "max_abs": max_abs,
        "bitwise_exact": bitwise_exact,
        "finite": finite,
        "nonzero": nonzero,
    }


def inspect_checkpoint_weight_bytes(model_dir: Path, keep_last_layer: int = PRUNED_KEEP_LAST_LAYER) -> Dict[str, object]:
    idx_path = model_dir / "model.safetensors.index.json"
    with idx_path.open("r", encoding="utf-8") as f:
        weight_map: Dict[str, str] = json.load(f)["weight_map"]
    shard_headers: Dict[str, Dict[str, object]] = {}
    for shard in sorted(set(weight_map.values())):
        p = model_dir / shard
        with p.open("rb") as sf:
            hlen = struct.unpack("<Q", sf.read(8))[0]
            shard_headers[shard] = json.loads(sf.read(hlen))

    full_bytes = 0
    kept_bytes = 0
    dropped_bytes = 0
    dropped_by_cat = {"lm_head": 0, "layers_62_63": 0, "mtp": 0, "final_norm": 0, "other": 0}
    for key, shard in weight_map.items():
        meta = shard_headers[shard][key]
        lo, hi = meta["data_offsets"]
        nbytes = int(hi) - int(lo)
        full_bytes += nbytes
        if should_keep_qwen35_tensor(key, keep_last_layer):
            kept_bytes += nbytes
        else:
            dropped_bytes += nbytes
            if key.startswith("lm_head"):
                dropped_by_cat["lm_head"] += nbytes
            elif "mtp" in key:
                dropped_by_cat["mtp"] += nbytes
            elif "layers.62." in key or "layers.63." in key:
                dropped_by_cat["layers_62_63"] += nbytes
            elif key.endswith("norm.weight"):
                dropped_by_cat["final_norm"] += nbytes
            else:
                dropped_by_cat["other"] += nbytes
    return {
        "full_weight_bytes": full_bytes,
        "full_weight_gib": round(full_bytes / GIB, 4),
        "full_weight_gb_decimal": round(full_bytes / 1e9, 4),
        "pruned_weight_bytes": kept_bytes,
        "pruned_weight_gib": round(kept_bytes / GIB, 4),
        "dropped_weight_bytes": dropped_bytes,
        "dropped_weight_gib": round(dropped_bytes / GIB, 4),
        "dropped_breakdown_gib": {k: round(v / GIB, 4) for k, v in dropped_by_cat.items()},
    }


def _sync_cuda(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _gpu_mem_gib(device: str) -> Dict[str, float]:
    if not (str(device).startswith("cuda") and torch.cuda.is_available()):
        return {"allocated_gib": 0.0, "reserved_gib": 0.0, "peak_allocated_gib": 0.0}
    dev = torch.device(device)
    torch.cuda.init()
    return {
        "allocated_gib": round(torch.cuda.memory_allocated(dev) / GIB, 4),
        "reserved_gib": round(torch.cuda.memory_reserved(dev) / GIB, 4),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(dev) / GIB, 4),
    }


def _clear_cuda(device: str) -> None:
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device)
        torch.cuda.init()
        _tmp = torch.empty(1, device=dev)
        del _tmp
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)


def run_self_prune_audit(fp8_dir: Path, device: str, out_json: Optional[Path]) -> int:
    offline_fp8_fallback = ensure_offline_finegrained_fp8_fallback()
    ckpt_stats = inspect_checkpoint_weight_bytes(fp8_dir, PRUNED_KEEP_LAST_LAYER)

    # Phase 1: Pruned L0..61 encoder (`PrunedQwen35Encoder`)
    _clear_cuda(device)
    t0 = time.perf_counter()
    pruned_enc = PrunedQwen35Encoder(fp8_dir, device=device, keep_last_layer=PRUNED_KEEP_LAST_LAYER)
    pruned_plan = pruned_enc.load()
    _sync_cuda(device)
    pruned_load_s = time.perf_counter() - t0
    pruned_mem_after_load = _gpu_mem_gib(device)

    pruned_feats: Dict[str, torch.Tensor] = {}
    pruned_lat_ms: Dict[str, float] = {}
    pruned_param_sig: Dict[str, tuple] = {}
    for pname, pval in pruned_enc.model.language_model.named_parameters():
        pruned_param_sig[pname] = (
            str(pval.dtype),
            tuple(pval.shape),
            float(pval.float().abs().sum().item()),
        )
    rebuilt_map: Dict[str, object] = {}
    head_dim = int(getattr(getattr(pruned_enc.model.config, "text_config", pruned_enc.model.config), "head_dim", 128))
    sdpa_mode = "cudnn" if head_dim <= 128 else "sdpa_flash_efficient_math (head_dim=256 > cuDNN 128 limit)"

    # Also check same-model repeatability on sample_000
    pruned_repeat_bitwise = False
    for idx, (name, prompt) in enumerate(DEFAULT_PROMPTS.items()):
        built = build_magi2_prompt(prompt)
        rebuilt = rebuild_input_ids_without_newline_merge(
            built, lambda s: pruned_enc.tokenizer.encode(s, add_special_tokens=False)
        )
        rebuilt_map[name] = rebuilt
        if idx == 0:
            warm = pruned_enc.encode_suffix_l61(rebuilt.input_ids, rebuilt.prompt_start, pin_cudnn_sdpa=True)
            _sync_cuda(device)
        ts = time.perf_counter()
        feat = pruned_enc.encode_suffix_l61(
            rebuilt.input_ids, rebuilt.prompt_start, pin_cudnn_sdpa=True
        )
        _sync_cuda(device)
        pruned_lat_ms[name] = round((time.perf_counter() - ts) * 1000.0, 2)
        if idx == 0:
            pruned_repeat_bitwise = bool(torch.equal(warm.cpu(), feat.cpu()))
        pruned_feats[name] = feat.cpu()

    pruned_mem_peak = _gpu_mem_gib(device)
    del pruned_enc
    _clear_cuda(device)

    # Phase 2: Full unpruned 64-layer `Qwen3_5Model` (L0..63, matching upstream SandAI-org/MAGI-2
    # `JointTextEncoder`, tapping both `layers[61]` hook and `hidden_states[-3]`)
    t1 = time.perf_counter()
    full_enc = PrunedQwen35Encoder(fp8_dir, device=device, keep_last_layer=63)
    full_enc.load()
    _sync_cuda(device)
    full_load_s = time.perf_counter() - t1
    full_mem_after_load = _gpu_mem_gib(device)
    full_model = full_enc.model
    tokenizer = full_enc.tokenizer

    # Compare every L0..61 parameter signature (dtype, shape, sum_abs) between pruned and full!
    param_diffs: List[Dict[str, object]] = []
    for pname, pval in full_model.language_model.named_parameters():
        if pname in pruned_param_sig:
            fsig = (str(pval.dtype), tuple(pval.shape), float(pval.float().abs().sum().item()))
            psig = pruned_param_sig[pname]
            if psig[0] != fsig[0] or psig[1] != fsig[1] or abs(psig[2] - fsig[2]) > 1e-3 * max(1.0, abs(fsig[2])):
                param_diffs.append({"name": pname, "pruned": psig, "full": fsig})
    if param_diffs:
        print(f"DIAGNOSTIC PARAM DIFFS (count={len(param_diffs)}):", param_diffs[:10], flush=True)

    # Tap layer 61 directly AND cross-verify against `hidden_states[-3]`!
    results: List[Dict[str, object]] = []
    all_pass = True
    layers = full_model.language_model.layers
    assert len(layers) == 64, f"expected 64 layers in full model, got {len(layers)}"

    for idx, (name, prompt) in enumerate(DEFAULT_PROMPTS.items()):
        built = build_magi2_prompt(prompt)
        rebuilt = rebuild_input_ids_without_newline_merge(
            built, lambda s: tokenizer.encode(s, add_special_tokens=False)
        )
        ids_t = torch.tensor([list(rebuilt.input_ids)], dtype=torch.long, device=device)
        attn_mask = torch.ones_like(ids_t)

        def _run_full() -> tuple[torch.Tensor, torch.Tensor]:
            captured = {}

            def _hook(_m, _inp, out):
                captured["l61"] = (out[0] if isinstance(out, tuple) else out).detach()

            h = layers[PRUNED_KEEP_LAST_LAYER].register_forward_hook(_hook)
            try:
                with torch.inference_mode():
                    if hasattr(torch.nn.attention, "sdpa_kernel"):
                        from torch.nn.attention import SDPBackend, sdpa_kernel

                        backends = (
                            [SDPBackend.CUDNN_ATTENTION]
                            if head_dim <= 128
                            else [
                                SDPBackend.FLASH_ATTENTION,
                                SDPBackend.EFFICIENT_ATTENTION,
                                SDPBackend.MATH,
                            ]
                        )
                        with sdpa_kernel(backends):
                            res = full_model(
                                input_ids=ids_t,
                                attention_mask=attn_mask,
                                use_cache=False,
                                output_hidden_states=True,
                                return_dict=True,
                            )
                    else:
                        res = full_model(
                            input_ids=ids_t,
                            attention_mask=attn_mask,
                            use_cache=False,
                            output_hidden_states=True,
                            return_dict=True,
                        )
            finally:
                h.remove()
            hook_out = captured["l61"][0, rebuilt.prompt_start :, :].to(torch.bfloat16).contiguous()
            hs_m3 = res.hidden_states[-3][0, rebuilt.prompt_start :, :].to(torch.bfloat16).contiguous()
            return hook_out, hs_m3

        if idx == 0:
            _ = _run_full()
            _sync_cuda(device)

        ts = time.perf_counter()
        full_hook_l61, full_hs_m3 = _run_full()
        _sync_cuda(device)
        full_lat_ms = round((time.perf_counter() - ts) * 1000.0, 2)

        hook_vs_hs_m3_exact = bool(torch.equal(full_hook_l61.cpu(), full_hs_m3.cpu()))
        metrics = compute_feature_metrics(pruned_feats[name], full_hs_m3.cpu())
        passed = bool(
            metrics["finite"]
            and metrics["nonzero"]
            and float(metrics["cosine"]) >= COSINE_GATE
            and hook_vs_hs_m3_exact
        )
        all_pass = all_pass and passed
        results.append(
            {
                "prompt_id": name,
                "total_tokens": len(rebuilt.input_ids),
                "prompt_start": int(rebuilt.prompt_start),
                "suffix_tokens": int(full_hs_m3.shape[0]),
                "hidden_dim": int(full_hs_m3.shape[1]),
                "hook_l61_equals_hidden_states_m3": hook_vs_hs_m3_exact,
                "pruned_latency_ms": pruned_lat_ms[name],
                "full_latency_ms": full_lat_ms,
                "pass": passed,
                **metrics,
            }
        )

    full_mem_peak = _gpu_mem_gib(device)
    del full_model, full_enc
    _clear_cuda(device)

    report = {
        "mode": "self_prune_fp8_l0_61_vs_full_l0_63",
        "fp8_model": str(fp8_dir),
        "device": device,
        "sdpa_backend": sdpa_mode,
        "offline_fp8_block128_fallback": offline_fp8_fallback,
        "pruned_repeat_bitwise_exact": pruned_repeat_bitwise,
        "l0_61_param_diff_count": len(param_diffs),
        "l0_61_param_diffs_sample": param_diffs[:5],
        "cosine_gate": COSINE_GATE,
        "checkpoint_weight_bytes": ckpt_stats,
        "pruned_kept_tensors": len(pruned_plan.kept_tensors),
        "pruned_dropped_tensors": len(pruned_plan.dropped_tensors),
        "pruned_load_s": round(pruned_load_s, 3),
        "pruned_vram_after_load": pruned_mem_after_load,
        "pruned_vram_peak": pruned_mem_peak,
        "full_load_s": round(full_load_s, 3),
        "full_vram_after_load": full_mem_after_load,
        "full_vram_peak": full_mem_peak,
        "vram_saved_gib": round(
            full_mem_after_load["allocated_gib"] - pruned_mem_after_load["allocated_gib"], 4
        ),
        "all_pass": all_pass,
        "prompts": results,
    }
    text = json.dumps(report, indent=2)
    print(text)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(text + "\n", encoding="utf-8")
    return 0 if all_pass else 1


def run_audit(fp8_dir: Path, bf16_dir: Optional[Path], device: str, out_json: Optional[Path]) -> int:
    if bf16_dir is None:
        return run_self_prune_audit(fp8_dir, device, out_json)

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
    _clear_cuda(device)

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
        passed = bool(metrics["finite"] and metrics["nonzero"] and float(metrics["cosine"]) >= COSINE_GATE)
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
        "mode": "fp8_vs_bf16_l61",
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
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(text + "\n", encoding="utf-8")
    return 0 if all_pass else 1


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Audit Qwen3.5-27B-FP8 L0..61 pruning invariance (and optional FP8 vs BF16 parity)"
    )
    ap.add_argument("--fp8-dir", type=Path, required=True)
    ap.add_argument("--bf16-dir", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    sys.exit(run_audit(args.fp8_dir, args.bf16_dir, args.device, args.out_json))


if __name__ == "__main__":
    main()
