"""Pinned official GLM-5.4 vision tower features for the F32 reference, never the LM.

The tower is GLM-5.3-Flash's with a 6144-wide merger and no SwiGLU limit, and the
checkpoint uses the same image processor, so loading, encoding and publishing are
shared with ``glm_flash_media``; only classes, pins and the 8000-token limit differ.
"""
from __future__ import annotations

import json
from pathlib import Path

from families.glm54 import model as text
from fidelity_media import read_fixture
from glm_flash_media import PREFIX, encode_windows, fill_tower, validate_image_markers

SOURCE_PINS = {
    "models/glm5_next/image_processing_pil_glm5_next.py":
        "018845c70e948be10d8d140e738a4e72afc7fa1553dc88819439998c9babacf2",
    "vision_utils.py": "bcecd5a92b3266b9926272a549d2b1a0f1fe7646c698c0fa19bd96f976085356",
    "integrations/sdpa_attention.py": "3459958b5609c45a835ea44224d816281807b375a89f9d6e8dee693136fdd782",
}


def image_processor_config(snapshot):
    config = dict(json.loads((Path(snapshot) / "processor_config.json").read_bytes())["image_processor"])
    if config.pop("image_processor_type", None) not in ("Glm5NextImageProcessor", "Glm5NextImageProcessorPil"):
        raise ValueError("GLM-5.4 media requires the checkpoint's Glm5Next image processor")
    return config


def validate_spans(manifest, snapshot):
    config = json.loads((Path(snapshot) / "config.json").read_bytes())
    if config.get("model_type") != "glm_loop":
        raise ValueError("GLM-5.4 media requires a glm_loop checkpoint")
    validate_image_markers(manifest, config, max_tokens=image_processor_config(snapshot)["max_image_tokens"])


def snapshot_identity(snapshot):
    import transformers
    root = Path(transformers.__file__).resolve().parent
    for name, expected in SOURCE_PINS.items():
        if text.sha256(root / name) != expected:
            raise ValueError(f"GLM-5.4 media source differs from its pin: {name}")
    files = {"config": "config.json", "tokenizer": "tokenizer.json", "preprocessor": "processor_config.json",
             "index": "model.safetensors.index.json"}
    return {"snapshot_revision": Path(snapshot).name, **text.source_identity(),
            **{Path(name).stem + "_sha256": value for name, value in SOURCE_PINS.items()},
            "media_adapter_sha256": text.sha256(__file__),
            "tower_helpers_sha256": text.sha256(Path(__file__).with_name("glm_flash_media.py")),
            **{key + "_sha256": text.sha256(Path(snapshot) / name) for key, name in files.items()}}


def provenance(args, manifest):
    """Bind tower arithmetic and fixture bytes before any resume."""
    root = args.media_root or args.windows.parent
    fixtures = {}
    for window in manifest["windows"]:
        for span in window.get("media", []):
            read_fixture(root, span)
            fixtures[span["fixture"]["path"]] = span["fixture"]["sha256"]
    return {"snapshot": snapshot_identity(args.snapshot), "tower_dtype": args.tower_dtype, "fixtures": fixtures}


def build_tower(snapshot):
    import torch
    reference, config = text.load_official(snapshot)
    vision = config.vision_config
    if vision.out_hidden_size != config.text_config.hidden_size:
        raise ValueError("GLM-5.4 tower and LM widths differ")
    vision._attn_implementation = "sdpa"
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        return reference.GlmLoopVisionModel(vision)
    finally:
        torch.set_default_dtype(default)


def load_tower(snapshot, dtype="bf16"):
    if dtype not in ("bf16", "fp32"):
        raise ValueError("unsupported official tower precision")
    return fill_tower(build_tower(snapshot), Path(snapshot), dtype)


def check_headers(checkpoint):
    """Every tower tensor's name, shape and dtype, without reading weights."""
    import torch
    snapshot_identity(checkpoint.snapshot)
    image_processor_config(checkpoint.snapshot)
    with torch.device("meta"):
        expected = {PREFIX + n: (list(p.shape), "BF16") for n, p in build_tower(checkpoint.snapshot).named_parameters()}
    present = {name for name in checkpoint.index if name.startswith(PREFIX)}
    if present != set(expected):
        raise ValueError(f"unexpected GLM-5.4 tower inventory: {sorted(present ^ set(expected))[:6]}")
    checkpoint.check(expected)
    return len(expected)


def processor(snapshot):
    from transformers.models.glm5_next.image_processing_pil_glm5_next import Glm5NextImageProcessorPil
    return Glm5NextImageProcessorPil(**image_processor_config(snapshot))


def window_features(args, manifest):
    validate_spans(manifest, args.snapshot)
    identity = snapshot_identity(args.snapshot)
    return encode_windows(args, manifest, lambda dtype: load_tower(args.snapshot, dtype),
                          lambda: processor(args.snapshot), identity), identity
