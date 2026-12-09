#!/usr/bin/env python3
"""Capture plan for L1b (#514): Ling-3.2-flash on the pinned vLLM image, as layer windows and fixed probes.

Stdlib only. The plan is the input of ``python/tools/upstream_capture/launch.py``; the capture itself
runs upstream code and therefore only inside that launcher's container.

    upstream_plan.py --windows-json <L2 windows.json> --out plan.json [--window-layers 8]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "python/reference") not in sys.path:
    sys.path.insert(0, str(ROOT / "python/reference"))
from families.ling3 import sources

PLAN_SCHEMA = "cuteafd.upstream-capture.plan.v1"
LAYERS, MTP_LAYER = 72, 72
# Real images already in the repository (no synthetic fixtures): the launcher copies them to input/.
IMAGES = {"logo.png": "assets/brand/cuteafd-logo.png",
          "card.png": "benchmarks/qwen4/2026-10-31-smoke-qwen3-8-flash-next-exl3-k4-25-ple-fp8-v1-1rtx-qwen38-exl3-min/card.png"}
ENGINE = {"max_model_len": 4096, "max_num_batched_tokens": 4096, "limit_mm_per_prompt": {"image": 2, "video": 0},
          "kv_cache_memory_bytes": 8 << 30, "gpu_memory_utilization": 0.8,
          # Cap images at 512 x 512 pixels (256 merged tokens) so every tap of every layer stays storable.
          "mm_processor_kwargs": {"max_pixels": 512 * 512}}


def text_probe(windows: list, window_id: str, tokens: int) -> list[int]:
    """The first ``tokens`` ids of one L2 fidelity window (real text; the prefix is a causal sub-problem)."""
    for window in windows:
        if window["id"] == window_id:
            if len(window["tokens"]) < tokens:
                raise ValueError(f"window {window_id} has only {len(window['tokens'])} tokens")
            return [int(token) for token in window["tokens"][:tokens]]
    raise ValueError(f"no L2 window {window_id!r}")


def image(name: str) -> dict:
    return {"type": "image", "path": f"input/{name}"}


def text(value: str) -> dict:
    return {"type": "text", "text": value}


def probes(l2: dict) -> list[dict]:
    """Text (two lengths, one not a multiple of the 64-token KDA chunk), one image with text after it,
    and two images with text between and after them (D3: text, multi-image and after-image positions)."""
    windows = l2["windows"]
    second = next(w["id"] for w in windows if w["id"] != "legacy" and len(w["tokens"]) >= 100)
    return [
        {"id": "text-a", "token_ids": text_probe(windows, "legacy", 257), "source": "L2 window legacy[:257]"},
        {"id": "text-b", "token_ids": text_probe(windows, second, 100), "source": f"L2 window {second}[:100]"},
        {"id": "image-one", "messages": [{"role": "user", "content": [
            image("logo.png"), text("What does this logo say? Answer in one short sentence.")]}]},
        {"id": "image-two", "messages": [{"role": "user", "content": [
            text("Here is a logo:"), image("logo.png"), text("and here is a benchmark card:"), image("card.png"),
            text("Which of the two images contains a table of numbers? Answer briefly.")]}]},
    ]


def windows(width: int) -> list[dict]:
    """Layer windows of ``width`` decoder layers, then one window that also loads the MTP layer (72)."""
    result = [{"id": f"w{start:02d}", "layers": [start, min(start + width, LAYERS)]} for start in range(0, LAYERS, width)]
    # The drafter reads the target's final hidden state, so it runs with the last window's layers again.
    # The release config carries no num_nextn_predict_layers, which the pinned backend reads as zero MTP
    # layers and refuses; these attributes declare the one MTP layer the checkpoint ships (layer 72) on the
    # target's and the drafter's config (n_predict is the backend's own copy of the same count).
    result.append({"id": "mtp", "layers": list(result[-1]["layers"]), "mtp_layer": MTP_LAYER, "max_tokens": 1,
                   "engine": {"speculative_config": {"method": "mtp", "num_speculative_tokens": 1}},
                   "config_attributes": {"num_nextn_predict_layers": 1, "n_predict": 1}})
    return result


def build(l2: dict, *, width: int, engine: dict | None = None, image_file: str, expect: dict,
          chunked_prefill: int | None = None) -> dict:
    """The capture plan. ``chunked_prefill=N`` builds the self-consistency control instead: the same probes
    and windows with the engine prefilling N tokens per forward and only the window boundaries and logits
    recorded, to measure how far the backend drifts from its own single-forward run."""
    plan = _build(l2, width=width, engine=engine, image_file=image_file, expect=expect)
    if chunked_prefill is not None:
        plan["windows"] = [window for window in plan["windows"] if "mtp_layer" not in window]
        plan["engine"]["max_num_batched_tokens"] = int(chunked_prefill)
        plan.update(prefill="chunked", taps="boundary")
    return plan


def _build(l2: dict, *, width: int, engine: dict | None, image_file: str, expect: dict) -> dict:
    return {
        "schema": PLAN_SCHEMA,
        "family": "vllm_ling3",
        "item": 514,
        "model": {"dir": "/model", "revision": sources.REVISION, "checkpoint": sources.CHECKPOINT},
        "total_layers": LAYERS,
        "image": image_file,
        "expect_files": expect,
        "engine": {**ENGINE, **(engine or {})},
        "windows": windows(width),
        "probes": probes(l2),
        "inputs": dict(IMAGES),
        "l2_set_sha256": l2.get("set_sha256"),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--windows-json", type=Path, required=True, help="L2 fidelity windows.json (#498)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--window-layers", type=int, default=8)
    parser.add_argument("--engine", type=json.loads, default={}, help="JSON overrides for the engine arguments")
    parser.add_argument("--chunked-prefill", type=int, metavar="TOKENS",
                        help="build the self-consistency control: prefill TOKENS per forward, boundary taps only")
    a = parser.parse_args(argv)
    plan = build(json.loads(a.windows_json.read_text()), width=a.window_layers, engine=a.engine,
                 image_file=sources.VLLM_IMAGE, expect=sources.VLLM_IMAGE_FILES, chunked_prefill=a.chunked_prefill)
    a.out.write_text(json.dumps(plan, indent=1, sort_keys=True) + "\n")
    print(f"{a.out}: {len(plan['windows'])} windows, {len(plan['probes'])} probes", flush=True)
    for name, source in IMAGES.items():
        print(f"--input {ROOT / source}:{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
