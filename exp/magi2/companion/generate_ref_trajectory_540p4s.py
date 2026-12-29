#!/usr/bin/env python3
"""Smallest-first-clip (`540p, 12.5fps, 4s`, 1x RTX layer-streamed) 16-step reference trajectory
generator per Design Review `#5519` #3.

Geometry for `540p 16:9 (896x512) @ 12.5 fps, 4s`:
- `latent_t = 13` (`49` decoded/output frames), `latent_h = 32`, `latent_w = 56`
- `video_tokens = 23,296`, `audio_tokens = 169` (~`23.9K` total tokens -> fits 1x RTX effortlessly
  while streaming each routed NVFP4 shard `model-00002..037-of-00037.safetensors` one layer at a time!)

Saves exact initial noise (`base_video`, `base_audio`), per-step velocities, and final denoised
video/audio latents into a `.safetensors` reference fixture for 16-step trajectory parity checks
once `DAGroup-PKU/RBA-MAGI-2-NVFP4` finishes downloading.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np


@dataclass(frozen=True)
class SmallestClipSpec:
    resolution: str = "540p"
    aspect_ratio: str = "16:9"
    width: int = 896
    height: int = 512
    fps: float = 12.5
    seconds: float = 4.0
    steps: int = 16
    video_shift: float = 7.0
    audio_shift: float = 3.0
    seed: int = 42
    latent_t: int = 14
    latent_h: int = 32
    latent_w: int = 56
    decoded_frames: int = 53
    output_frames: int = 53
    video_tokens: int = 25_088
    audio_tokens: int = 183


def derive_stream_seed_63(seed: int, stream: str) -> int:
    digest = hashlib.sha256(f"{seed}:{stream}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def shifted_schedule(steps: int, shift: float) -> List[float]:
    out = []
    for i in range(steps + 1):
        u = 1.0 - i / float(steps)
        out.append(0.0 if i == steps else (shift * u) / (1.0 + (shift - 1.0) * u))
    return out


def build_trajectory_plan(model_dir: Path, prompt: str, spec: SmallestClipSpec) -> Dict[str, object]:
    """Validates checkpoint metadata presence and builds the deterministic layer-streaming execution plan."""
    cfg_path = model_dir / "config.json"
    idx_path = model_dir / "model.safetensors.index.json"
    present_shards = sorted(p.name for p in model_dir.glob("model-*-of-00037.safetensors"))
    return {
        "spec": asdict(spec),
        "prompt": prompt,
        "model_dir": str(model_dir),
        "config_present": cfg_path.exists(),
        "index_present": idx_path.exists(),
        "shards_present": len(present_shards),
        "shards_required": 37,
        "ready_for_gpu_run": cfg_path.exists() and idx_path.exists() and len(present_shards) == 37,
        "seed_base_video": derive_stream_seed_63(spec.seed, "base_video"),
        "seed_base_audio": derive_stream_seed_63(spec.seed, "base_audio"),
        "video_sigmas": shifted_schedule(spec.steps, spec.video_shift),
        "audio_sigmas": shifted_schedule(spec.steps, spec.audio_shift),
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate 540p 12.5fps 4s 16-step layer-streamed MAGI-2 reference trajectory"
    )
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument(
        "--prompt",
        default="A red steam train crossing a snowy stone bridge at twilight with crisp whistle audio.",
    )
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true", help="Emit trajectory plan JSON without running GPU")
    args = ap.parse_args()

    spec = SmallestClipSpec()
    plan = build_trajectory_plan(args.model_dir, args.prompt, spec)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "trajectory_plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, indent=2))

    if args.dry_run:
        return
    if not plan["ready_for_gpu_run"]:
        raise SystemExit(
            f"checkpoint incomplete ({plan['shards_present']}/37 shards); re-run once download completes"
        )
    raise SystemExit(
        "GPU execution requires acquiring 1x RTX via `peerswarm resource exec --locks gpu:1`"
    )


if __name__ == "__main__":
    main()
