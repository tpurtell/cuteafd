"""Vendor oracle for the private Ling clip hardware test.

Run scripts/build/cuteafd-dev.sh cpu -- python3 scripts/qualify/media/ling-clip.py DIR
for the CPU diagnostic. Prefix python3 with env LING_CLIP_VERSION=3.3 for Ling-3.3.
Use qualify-ling-clip.sh for formal CUDA parity.
The dev image has
torch but no transformers. Load the pinned vendor vision definitions and selected
processor methods without importing the language model or loading its weights.
Keep CPU execution single-threaded. A four-thread regeneration on torch
2.12.0a0+5aff3928d8.nv26.05 exited 139 before reporting features. The
failing operation was not isolated.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import itertools
import json
import os
from pathlib import Path
from types import SimpleNamespace

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--backend", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--pan-rgb", type=Path, help="verified apple.jpg pan from decode_file_pan")
    args = parser.parse_args()
    if args.backend == "cpu":
        from cpu_reference import disable_thp
        disable_thp()

import numpy as np
from PIL import Image
from safetensors import safe_open
from tokenizers import Tokenizer
import torch
from torch import nn
from torchvision.transforms import functional as tv

VERSION = os.environ.get("LING_CLIP_VERSION", "3.2")
REV, MODEL, MODEL_DIGEST, PROCESSOR_DIGEST = {
    "3.2": ("e3042e5f03c61d012b1574a0956bb03b16f464fc", "modeling_bailing_moe_v3_vl.py",
            "7f6599cc435175ec768569d638fe9b75c0fe1cf6641e6f58eda6bcd3c1fab69d",
            "97c1ace460a3178b81a9224d9a57959f89ad5a0eec7bfd9897e65ac3b4219cae"),
    "3.3": ("dc830a57e4d00d675978946b7a48f33115a6af6c", "modeling_bailing_moe_v3_3.py",
            "48b95205f01ce0e95516b6abfc31b387f2d5b99b2d506c8fc0a3f1a4fa10ffa2",
            "202cce80b18538f02f43d4bc6561bdef89f76efbf2c7938635e91cd13e8bcfe7"),
}[VERSION]
ROOT = Path(os.environ["HF_HOME"]) / f"hub/models--inclusionAI--Ling-{VERSION}-flash/snapshots" / REV
IMAGE = "image_processing_bailingmm2.py"
PROCESSOR = "processing_bailingmm2.py"
DIGESTS = {
    MODEL: MODEL_DIGEST,
    IMAGE: "8a9d98a542b8173cb5cf35922e0724cb9cc40a4094b3cae170e3c48508bdc051",
    PROCESSOR: PROCESSOR_DIGEST,
}


def vendor(file, names, **env):
    source = (ROOT / file).read_bytes()
    if hashlib.sha256(source).hexdigest() != DIGESTS[file]:
        raise ValueError(f"unexpected vendor code in {file}")
    nodes = [n for n in ast.walk(ast.parse(source))
             if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
    if len(nodes) != len(names):
        raise ValueError(f"missing or ambiguous vendor definitions in {file}")
    env.update(torch=torch, nn=nn, itertools=itertools)
    exec(compile(ast.Module(nodes, []), file, "exec"), env)
    return SimpleNamespace(**env)


class VisionBase(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config


def load_tower(config):
    # Use the uncompiled reference and the vendor SDPA fallback for 3.3.
    helpers = ({"_conv3d_patch_embed_linear", "_bailing_vision_apply_rotary_pos_emb"}
               if VERSION == "3.3" else {"eager_attention_forward", "repeat_kv2"})
    model = vendor(MODEL, helpers | {
        "Qwen3VLMoeVisionMLP", "Qwen3VLMoeVisionPatchEmbed", "Qwen3VLMoeVisionRotaryEmbedding",
        "Qwen3VLMoeVisionPatchMerger", "Qwen3VLMoeVisionAttention", "Qwen3VLMoeVisionBlock",
        "BailingMoeV3VLVisionModel", "rotate_half", "apply_rotary_pos_emb_vision",
    }, _compile_for_vision_rope=lambda fn: fn, _flash_attn_varlen_func=None,
        PreTrainedModel=VisionBase, GradientCheckpointingLayer=nn.Module, F=nn.functional,
        Qwen3VLMoeVisionConfig=SimpleNamespace, ACT2FN={"gelu_pytorch_tanh": nn.GELU(approximate="tanh")})
    vision = SimpleNamespace(**config["vision_config"], _attn_implementation="eager")
    # BailingMoeV3VLForConditionalGeneration owns the projector outside visual.
    hidden = config["text_config"]["hidden_size"]
    visual = model.BailingMoeV3VLVisionModel(vision)
    projector = nn.Sequential(nn.Linear(vision.out_hidden_size, hidden), nn.GELU(), nn.Linear(hidden, hidden))
    index = json.loads((ROOT / "model.safetensors.index.json").read_text())["weight_map"]
    for prefix, module in [("model.visual.", visual), ("linear_proj.", projector)]:
        files = {v for k, v in index.items() if k.startswith(prefix)}
        weights = {}
        for shard in files:
            with safe_open(ROOT / shard, framework="pt") as f:
                weights.update({k[len(prefix):]: f.get_tensor(k) for k in f.keys() if k.startswith(prefix)})
        module.load_state_dict(weights, strict=True, assign=True)
        module.eval()
    return visual, projector


@torch.inference_mode()
def main(out, backend, pan_rgb=None):
    torch.set_num_threads(1)
    config = json.loads((ROOT / "config.json").read_text())
    prep = json.loads((ROOT / "preprocessor_config.json").read_text())
    tokenizer = Tokenizer.from_file(str(ROOT / "tokenizer.json"))
    image = vendor(
        IMAGE, {"preprocess", "_preprocess_torch", "rescale_torchvision", "normalize_torchvision",
                "make_batched_videos_torch"},
        F=tv, np=np, ChannelDimension=SimpleNamespace(FIRST="first", LAST="last"),
        get_image_size=lambda x, **kwargs: x.shape[:2], is_valid_image=torch.is_tensor,
        validate_preprocess_arguments=lambda **kwargs: None,
        BatchFeature=lambda data, tensor_type: data,
    )
    if pan_rgb is not None:
        # decode_file_pan verifies this same independent OpenCV digest.
        raw = pan_rgb.read_bytes()
        if hashlib.sha256(raw).hexdigest() != "9625ad2f3600cd9c99748b4ffd2dd705a1b41665dcb6d9f63ead572909234f45":
            raise ValueError("unexpected apple.jpg V1 pan")
        rgb = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(3, 192, 256, 3)
        timestamps = [0., 0.5, 1.]
    else:
        # Three photographs from the pinned Transformers fixtures. Only the
        # vendor's reshape needs a padded fourth frame.
        photos = Path("third_party/transformers/tests/fixtures/tests_samples/COCO")
        rgb = torch.stack([
            tv.pil_to_tensor(Image.open(photos / name).convert("RGB").resize((128, 96)))
            for name in ("000000004016.png", "000000039769.png", "apple.jpg")
        ]).permute(0, 2, 3, 1)
        timestamps = [0., 1., 2.]
    # bailingmm_utils_video pads the odd tail before preprocess. Let the
    # pinned image processor align the padded timestamps with temporal grids.
    frame_factor = int(os.environ.get("FRAME_FACTOR", 2))
    if frame_factor != prep["temporal_patch_size"] or (-len(rgb)) % frame_factor != 1:
        raise ValueError("expected one repeated frame for the odd Ling clip")
    processor_config = SimpleNamespace(**prep)
    processor_config._preprocess_torch = image._preprocess_torch.__get__(processor_config)
    video = image.preprocess(
        processor_config, images=None, videos=torch.cat([rgb, rgb[-1:]]),
        videos_timestamps_seconds=[timestamps + timestamps[-1:]], input_data_format="last",
        do_resize=False, resample=Image.Resampling.BICUBIC, do_convert_rgb=False,
        do_rescale=True, rescale_factor=1/255, do_normalize=True,
    )
    patches = torch.from_numpy(video["pixel_values_videos"])
    grid = torch.from_numpy(video["video_grid_thw"])
    reference = vendor(MODEL, {"get_vision_position_ids", "get_rope_index"})
    processor = vendor(PROCESSOR, {"_expand_video_tokens"})
    owner = SimpleNamespace(image_processor=SimpleNamespace(**prep),
                            _vl_config=SimpleNamespace(vision_config=SimpleNamespace(**config["vision_config"])))
    if VERSION == "3.3":
        owner._vl_config.text_config = SimpleNamespace(**config["text_config"])
        for key in ("image_token_id", "video_token_id", "vision_start_token_id", "video_start_token_id"):
            setattr(owner._vl_config, key, config[key])
    owner.get_vision_position_ids = reference.get_vision_position_ids.__get__(owner)
    for name in ("vision_start_token", "vision_end_token", "video_token", "video_start_token", "video_end_token"):
        setattr(owner, name, tokenizer.id_to_token(config[name + "_id"]))
    prompt = "Before" + owner.video_start_token + owner.video_token + owner.video_end_token + "After"
    expanded = processor._expand_video_tokens(owner, [prompt], dict(
        video_grid_thw=grid, video_timestamps_seconds=video["video_timestamps_seconds"]))[0]
    ids = torch.tensor([tokenizer.encode(expanded, add_special_tokens=False).ids])
    positions, delta = reference.get_rope_index(
        owner, ids, (ids == config["video_token_id"]).long()*2, video_grid_thw=grid)
    visual, projector = load_tower(config)
    patches = patches.bfloat16()
    device = torch.device("cuda:0" if backend == "cuda" else "cpu")
    if backend == "cuda":
        if torch.__version__ != "2.12.0a0+5aff3928d8.nv26.05":
            raise ValueError(f"unexpected vendor torch {torch.__version__}")
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (12, 0):
            raise ValueError("Ling clip qualification requires one visible SM120")
        print("SM120", torch.cuda.get_device_name(0), "CUDA", torch.version.cuda,
              "cuDNN", torch.backends.cudnn.version(), "BF16 reduced precision reduction",
              torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction)
    scale = 2 if pan_rgb is not None else 1
    if grid.tolist() != [[2, 6 * scale, 8 * scale]] or not isinstance(visual.patch_embed.proj, nn.Conv3d):
        raise ValueError("unexpected Ling grid or patch embedding")
    if visual.config._attn_implementation != "eager" or any(
        p.dtype != torch.bfloat16 for m in (visual, projector) for p in m.parameters()
    ):
        raise ValueError("expected eager attention configuration and BF16 vendor tower and projector")
    patch_hash = hashlib.sha256(patches.view(torch.int16).numpy().tobytes()).hexdigest()
    print(f"{backend} BF16 patches sha256={patch_hash}")
    visual.to(device)
    projector.to(device)
    features = projector(visual(patches.to(device), grid.to(device)))
    if features.device != device or features.shape != (24 * scale**2, 4096):
        raise ValueError("unexpected vendor feature device or shape")
    if not torch.isfinite(features).all() or features.dtype != torch.bfloat16:
        raise ValueError("invalid vendor features")
    out.mkdir(parents=True)
    (out / "clip.rgb").write_bytes(rgb.numpy().tobytes())
    (out / "projected.bf16").write_bytes(features.cpu().view(torch.int16).numpy().astype("<i2").tobytes())
    (out / "clip.json").write_text(json.dumps(dict(
        revision=REV, backend=backend, patch_sha256=patch_hash, prompt=prompt, video_token=config["video_token_id"],
        tokens=ids[0].tolist(), positions=positions[:, 0].T.flatten().tolist(),
        delta=delta.item(), timestamps=timestamps, frames_hw=list(rgb.shape[:3]))))
    print(f"Ling {REV} torch={torch.__version__} grid={grid.tolist()} features={features.shape} delta={delta.item()}")


if __name__ == "__main__":
    main(args.output, args.backend, args.pan_rgb)
