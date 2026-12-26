#!/usr/bin/env python3
"""Export official BF16/FP32 media features for G4/G2 probes, without the LM."""
from __future__ import annotations

import argparse
from pathlib import Path
import time

from reference_precision import configure_reference_precision

from fidelity_media import media_families, official_media_adapter, require_media_flag
from fidelity_windows import TOWER_SCHEMA, canonical, load_set, verify_snapshot


def family_features(family):
    """Only implemented official tower adapters can export reference features."""
    return official_media_adapter(family).window_features


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--family", choices=media_families(), default="mimo_v2")
    p.add_argument("--snapshot", required=True, type=Path)
    p.add_argument("--windows", required=True, type=Path)
    p.add_argument("--media-root", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--tower-dtype", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--tower-only", action="store_true", help="read an isolated encoder-swap panel")
    p.add_argument("--device", type=int, default=0)
    a = p.parse_args()
    if a.tower_only:
        from families.glm54.model import verify_snapshot_pins
        manifest = load_set(a.windows, a.family, allow_tower=True)
        if manifest["schema"] != TOWER_SCHEMA or a.tower_dtype != "bf16":
            p.error("--tower-only requires an encoder-swap panel and the official BF16 tower")
        verify_snapshot_pins(a.snapshot)
    else:
        manifest = load_set(a.windows, a.family)
    require_media_flag(manifest, True, a.family, implemented_families=media_families())
    identity = verify_snapshot(manifest, a.snapshot)
    window_features = family_features(a.family)
    import torch
    precision = configure_reference_precision()
    torch.cuda.set_device(a.device)
    a.media_features_out = a.out
    started = time.monotonic()
    features, media_identity = window_features(a, manifest)
    result = {"schema": "cuteafd.media.export/1", "set_sha256": manifest["set_sha256"],
        **({"family": a.family} if a.family != "mimo_v2" else {}),
        "checkpoint": manifest["checkpoint"], "snapshot_identity": {**identity, **media_identity},
        "precision": precision, "tower_dtype": a.tower_dtype, "feature_shapes": {key: list(value.shape) for key, value in features.items()},
        "seconds": time.monotonic() - started, "scope": "tower only; not an LM prefix qualification"}
    (a.out / "export.json").write_bytes(canonical(result) + b"\n")
    print(f"{a.out}: {len(features)} feature arrays ({a.tower_dtype}), {result['seconds']:.3f}s")


if __name__ == "__main__":
    main()
