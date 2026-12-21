"""Pinned bundled Muse-Glimmer vision tower at the official public feature boundary, no LM."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from fidelity_media import processor_contract, publish_immutable, read_fixture, validate_media, write_features
from families.muse_glimmer import model as text

SOURCE_PINS = {
    name: text.TRANSFORMERS_FILES[name]
    for name in (
        "models/muse_glimmer/processing_muse_glimmer.py",
        "models/muse_glimmer/image_processing_muse_glimmer.py",
        "models/muse_glimmer/video_processing_muse_glimmer.py",
        "image_processing_backends.py",
        "vision_utils.py",
    )
}


def video_contract(snapshot: Path | str) -> dict:
    """Validate Muse-Glimmer video processor geometry against vision_config."""
    snapshot = Path(snapshot)
    config = json.loads((snapshot / "config.json").read_bytes())
    vision = config.get("vision_config", {})
    processor = json.loads((snapshot / "processor_config.json").read_bytes()).get("video_processor")
    if not isinstance(processor, dict) or processor.get("video_processor_type") != "MuseGlimmerVideoProcessor":
        raise ValueError("Muse-Glimmer requires declared MuseGlimmerVideoProcessor")
    for proc_field, vis_field in (
        ("merge_size", "merge_size"),
        ("patch_size", "patch_size"),
        ("temporal_patch_size", "patch_temporal"),
        ("video_compression_ratio", "video_compression_ratio"),
    ):
        if processor.get(proc_field) != vision.get(vis_field):
            raise ValueError(
                f"video_processor.{proc_field}={processor.get(proc_field)} "
                f"disagrees with vision_config.{vis_field}={vision.get(vis_field)}"
            )
    if processor.get("resample") != 1:
        raise ValueError("Muse-Glimmer official video processor requires declared LANCZOS filter")
    return {
        "merge": processor["merge_size"],
        "patch_size": processor["patch_size"],
        "temporal_patch_size": processor["temporal_patch_size"],
        "max_video_frame_tokens": processor["max_video_frame_tokens"],
        "num_frames": processor["num_frames"],
        "fps": processor["fps"],
        "video_compression_ratio": processor["video_compression_ratio"],
    }


def validate_spans(manifest: dict, snapshot: Path | str) -> None:
    """Validate pinned image spans against Muse-Glimmer markers (<|image_start|>, <|patch|>, <|image_end|>)."""
    from tokenizers import Tokenizer

    snapshot = Path(snapshot)
    config = json.loads((snapshot / "config.json").read_bytes())
    if config.get("model_type") != "muse_glimmer":
        raise ValueError("Muse-Glimmer media requires its own bundled checkpoint vision tower")
    image = processor_contract(snapshot)
    video_contract(snapshot)
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    start_id = tokenizer.token_to_id("<|image_start|>")
    end_id = tokenizer.token_to_id("<|image_end|>")
    patch_id = config["image_token_id"]
    if tokenizer.token_to_id("<|patch|>") != patch_id:
        raise ValueError("Muse-Glimmer image_token_id differs from tokenizer <|patch|> token")
    for window in manifest["windows"]:
        validate_media(window.get("media", []), window["tokens"], window["roles"], window["score_from"],
                       processor=image)
        covered: set[int] = set()
        for span in window.get("media", []):
            if span["kind"] != "image":
                raise ValueError(f"Muse-Glimmer has no {span['kind']} tower; only image spans are supported")
            start, end = span["start"], span["start"] + span["len"]
            if (start < 1 or end >= len(window["tokens"])
                    or window["tokens"][start - 1] != start_id
                    or window["tokens"][end] != end_id
                    or window["tokens"][start:end] != [patch_id] * span["len"]):
                raise ValueError("Muse-Glimmer image span differs from checkpoint <|image_start|>/<|patch|>/<|image_end|> markers")
            covered.update(range(start, end))
        if {i for i, token in enumerate(window["tokens"]) if token == patch_id} != covered:
            raise ValueError("Muse-Glimmer <|patch|> placeholder coverage differs from pinned image spans")


def _require_cpu_lanczos():
    """Refuse silent BICUBIC fallback inside transformers TorchvisionBackend.resize."""
    import torchvision
    from packaging.version import Version
    from transformers.utils.import_utils import is_torchvision_greater_or_equal

    if Version(torchvision.__version__.split("+")[0]) < Version("0.27") or not is_torchvision_greater_or_equal("0.27"):
        raise ValueError(
            f"official CPU LANCZOS requires final torchvision >=0.27.0 (got {torchvision.__version__}); "
            "refusing silent BICUBIC fallback in image_processing_backends.py"
        )
    return torchvision.__version__


def provenance(args, manifest: dict) -> dict:
    import transformers

    root = Path(transformers.__file__).resolve().parent
    identity = text.source_identity()
    actual = {}
    for name in SOURCE_PINS:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Muse-Glimmer media source missing: {name}")
        actual[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != SOURCE_PINS:
        raise ValueError("Muse-Glimmer media processor source differs from pinned official release")
    image = any(s["kind"] == "image" for w in manifest["windows"] for s in w.get("media", []))
    tv_version = _require_cpu_lanczos() if image else __import__("torchvision").__version__
    processor = json.loads((args.snapshot / "processor_config.json").read_bytes())
    if image and processor["image_processor"].get("resample") != 1:
        raise ValueError("Muse-Glimmer official image processor requires declared LANCZOS filter")
    return {
        **identity,
        "media_sources_sha256": actual,
        "snapshot_revision": args.snapshot.name,
        "media_adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "torchvision": tv_version,
        "processor_device": "cpu",
        "resample": "LANCZOS",
        "public_boundary": "MuseGlimmerModel.get_image_features",
        **{
            name + "_sha256": hashlib.sha256((args.snapshot / filename).read_bytes()).hexdigest()
            for name, filename in (
                ("config", "config.json"),
                ("processor", "processor_config.json"),
                ("tokenizer", "tokenizer.json"),
                ("index", "model.safetensors.index.json"),
            )
        },
    }


@contextmanager
def official_arithmetic():
    import torch
    import torch.nn.functional as functional

    invariant = sys.modules.get("shape_invariant")
    linear, einsum = functional.linear, torch.einsum
    if invariant is not None:
        functional.linear, torch.einsum = invariant._linear, invariant._einsum
    try:
        yield
    finally:
        functional.linear, torch.einsum = linear, einsum


def _target_device(device: str | None) -> str:
    if device is not None:
        return device
    import layer_major

    return layer_major.DEVICE


def load_modules(snapshot: Path | str, dtype, *, device: str | None = None):
    """Build MuseGlimmerVisionModel + Adapter + Projection from checkpoint BF16 weights."""
    import torch
    from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
    from transformers.models.muse_glimmer.modeling_muse_glimmer import (
        MuseGlimmerVisionAdapter,
        MuseGlimmerVisionModel,
    )

    device = _target_device(device)
    config = MuseGlimmerConfig.from_pretrained(snapshot, local_files_only=True)
    config.vision_config._attn_implementation = "sdpa" if device == "cuda" else "eager"
    with torch.device("meta"):
        modules = [
            (MuseGlimmerVisionModel(config.vision_config), "model.vision_tower."),
            (MuseGlimmerVisionAdapter(config), "model.vision_adapter."),
            (torch.nn.Linear(config.projector_hidden_size, config.text_config.hidden_size, bias=False),
             "model.vision_projection."),
        ]
    checkpoint = text.Checkpoint(snapshot)
    try:
        for module, prefix in modules:
            expected = module.state_dict()
            names = {name.removeprefix(prefix) for name in checkpoint.index if name.startswith(prefix)}
            if names != set(expected):
                raise ValueError(f"official Muse-Glimmer vision tensor inventory differs: {prefix}")
            state = {}
            for name, parameter in expected.items():
                value = checkpoint.get(prefix + name)
                if value.dtype != torch.bfloat16 or value.shape != parameter.shape:
                    raise ValueError(f"official Muse-Glimmer vision tensor shape/dtype differs: {prefix}{name}")
                state[name] = value.to(device=device, dtype=dtype)
            module.load_state_dict(state, strict=True, assign=True)
            module.eval()
    finally:
        checkpoint.close()
    tower = modules[0][0]
    inv, _ = tower.rotary_emb.compute_axial_rope_parameters(config.vision_config)
    inv = inv.to(device)
    tower.rotary_emb.inv_freq, tower.rotary_emb.original_inv_freq = inv, inv.clone()
    return [module for module, _ in modules], config


def encode_span(modules, config, snapshot: Path | str, root: Path, span: dict, dtype, *, device: str | None = None):
    """Run official CPU MuseGlimmerImageProcessor + MuseGlimmerModel.get_image_features."""
    import torch
    from PIL import Image
    from transformers.image_utils import load_image
    from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModel, MuseGlimmerRMSNorm

    if span["kind"] != "image":
        raise ValueError(f"Muse-Glimmer media span kind must be 'image', got {span['kind']!r}")
    device = _target_device(device)
    config.return_dict = True
    norm = MuseGlimmerRMSNorm(eps=config.text_config.rms_norm_eps, with_scale=False)
    parameters = json.loads((Path(snapshot) / "processor_config.json").read_bytes())["image_processor"]
    processor = MuseGlimmerImageProcessor(**{k: v for k, v in parameters.items() if k != "image_processor_type"})
    with Image.open(io.BytesIO(read_fixture(root, span))) as image:
        prepared = processor(images=load_image(image), return_tensors="pt", device="cpu")
    if prepared["image_grid_thw"].tolist() != [span["grid"]]:
        raise ValueError("official Muse-Glimmer image processor grid differs from pinned span")
    owner = SimpleNamespace(
        config=config,
        vision_tower=modules[0],
        vision_adapter=modules[1],
        vision_projection=modules[2],
        perception_emb_norm=norm,
    )
    result = MuseGlimmerModel.get_image_features(
        owner,
        pixel_values=prepared["pixel_values"].to(device, dtype),
        image_grid_thw=prepared["image_grid_thw"].to(device),
        return_dict=True,
    )
    value = torch.cat(result.pooler_output).float().cpu()
    if value.shape != (span["len"], config.text_config.hidden_size) or not torch.isfinite(value).all():
        raise ValueError("official Muse-Glimmer public image features have invalid shape/values")
    return value


def encode_video(modules, config, snapshot: Path | str, videos, video_metadata, dtype, *, device: str | None = None):
    """Run official CPU MuseGlimmerVideoProcessor + MuseGlimmerModel.get_video_features."""
    import torch
    from transformers.models.muse_glimmer.modeling_muse_glimmer import MuseGlimmerModel, MuseGlimmerRMSNorm
    from transformers.models.muse_glimmer.video_processing_muse_glimmer import MuseGlimmerVideoProcessor

    device = _target_device(device)
    config.return_dict = True
    norm = MuseGlimmerRMSNorm(eps=config.text_config.rms_norm_eps, with_scale=False)
    parameters = json.loads((Path(snapshot) / "processor_config.json").read_bytes())["video_processor"]
    processor = MuseGlimmerVideoProcessor(**{
        k: v for k, v in parameters.items()
        if k not in ("video_processor_type", "video_compression_ratio")
    })
    prepared = processor(videos=videos, video_metadata=video_metadata, return_tensors="pt", device="cpu")
    owner = SimpleNamespace(
        config=config,
        vision_tower=modules[0],
        vision_adapter=modules[1],
        vision_projection=modules[2],
        perception_emb_norm=norm,
    )
    owner.get_image_features = lambda pv, grid, **kw: MuseGlimmerModel.get_image_features(owner, pv, grid, **kw)
    result = MuseGlimmerModel.get_video_features(
        owner,
        pixel_values_videos=prepared["pixel_values_videos"].to(device, dtype),
        video_grid_thw=prepared["video_grid_thw"].to(device),
        return_dict=True,
    )
    features = [chunk.float().cpu() for chunk in result.pooler_output]
    if any(not torch.isfinite(chunk).all() or chunk.shape[-1] != config.text_config.hidden_size for chunk in features):
        raise ValueError("official Muse-Glimmer public video features have invalid shape/values")
    return features, prepared["video_grid_thw"].tolist()


def window_features(args, manifest: dict):
    import torch
    from fidelity_windows import canonical

    validate_spans(manifest, args.snapshot)
    identity = provenance(args, manifest)
    root = args.media_root or args.windows.parent
    dtype_name = getattr(args, "tower_dtype", "bf16")
    if dtype_name not in ("bf16", "fp32"):
        raise ValueError("unsupported Muse-Glimmer tower precision")
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    device = _target_device(None)
    features, bindings, entries = {}, {}, []
    spans = [s for w in manifest["windows"] for s in w.get("media", []) if s["kind"] == "image"]
    if spans:
        with official_arithmetic(), torch.inference_mode():
            modules, config = load_modules(args.snapshot, dtype, device=device)
            try:
                for span in spans:
                    binding = canonical({key: value for key, value in span.items() if key != "start"})
                    if span["key"] in features:
                        if bindings[span["key"]] != binding:
                            raise ValueError("one Muse-Glimmer key binds different media fixtures/geometry")
                        continue
                    value = encode_span(modules, config, args.snapshot, root, span, dtype, device=device)
                    features[span["key"]], bindings[span["key"]] = value, binding
                    if args.media_features_out and not getattr(args, "_prefix_probe", False):
                        entries.append(
                            write_features(
                                args.media_features_out,
                                span,
                                value.bfloat16().contiguous().view(torch.uint16).numpy(),
                                tower_dtype=dtype_name,
                                identity=identity,
                            )
                        )
            finally:
                if device == "cuda":
                    torch.cuda.synchronize()
                del modules
                if device == "cuda":
                    torch.cuda.empty_cache()
    if args.media_features_out and not getattr(args, "_prefix_probe", False):
        index = {
            "schema": "cuteafd.media.features.index/1",
            "family": manifest["family"],
            "checkpoint": manifest["checkpoint"],
            "tokenizer_sha256": identity["tokenizer_sha256"],
            "set_sha256": manifest["set_sha256"],
            "features": [entry["key"] for entry in entries],
        }
        publish_immutable(args.media_features_out / "features.json", canonical(index) + b"\n")
    return features, identity
