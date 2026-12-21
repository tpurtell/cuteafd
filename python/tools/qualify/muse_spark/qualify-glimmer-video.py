#!/usr/bin/env python3
"""Glimmer moving COCO clip from glimmer_video_checkpoint_mixed_media.

Run inside the dev container with --snapshot SNAPSHOT --library LIB --output JSON.
Use --rgb all.rgb for an already decoded eight-frame RGB24 clip, or generate
it here with FFmpeg. --reference-only exercises the vendor and packing on CPU.
"""
import argparse
import ctypes as C
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "third_party/transformers/src"))
import muse_glimmer_media as media
from transformers.models.muse_glimmer.video_processing_muse_glimmer import MuseGlimmerVideoProcessor
from transformers.video_utils import VideoMetadata

spec = importlib.util.spec_from_file_location("muse", Path(__file__).with_name("qualify-vision.py"))
muse = importlib.util.module_from_spec(spec)
spec.loader.exec_module(muse)


def clip():
    photo = ROOT / "third_party/transformers/tests/fixtures/tests_samples/COCO/apple.jpg"
    with tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / "apple.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-loop", "1", "-framerate", "4", "-i", photo,
                        "-vf", "scale=168:84,crop=112:84:6*n:0", "-frames:v", "8", "-c:v", "mpeg4", video],
                       check=True)
        return subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i", video,
                                        "-filter_threads", "1", "-threads", "1", "-pix_fmt", "rgb24",
                                        "-f", "rawvideo", "pipe:1"])


def metadata():
    return VideoMetadata(total_num_frames=8, fps=4, width=112, height=84)


def reference(snapshot, frames, dtype, device):
    modules, cfg = media.load_modules(snapshot, dtype, device=device)
    features, grids = media.encode_video(modules, cfg, snapshot, [frames], [metadata()], dtype, device=device)
    if grids != [[2, 6, 8]] or len(features) != 1 or features[0].shape != (24, 6656):
        raise ValueError(f"unexpected public video features for {grids}")
    return features[0].numpy().reshape(2, 12, 6656)


def encode(library, tower, blob, pairs, patches):
    lib, cudart, check = muse.native_api(library)
    ledger, owner = muse.create_owner(lib, check, tower)
    try:
        check(lib.cuteafd_vision_upload(owner, 0, blob, len(blob)))
        lut = np.tile((np.arange(256) / 255.).astype(np.float32) * 2 - 1, (3, 1))
        output = np.empty((2, 12, 6656), np.uint16)
        observed = []

        @muse.OBSERVER
        def observe(ctx, stage, ptr, rows, width, order):
            if stage != -1:
                return 0
            if (rows, width, order) != (48, 1176, 0):
                return 1
            data = np.empty((rows, width), np.uint16)
            observed.append(data)
            return cudart.cudaMemcpy(data.ctypes.data, ptr, data.nbytes, 2)

        for step, i in enumerate((0, 1, 1, 0)):
            rgb = pairs[i]
            dst = np.empty_like(output[i])
            cb = observe if step < 2 else muse.OBSERVER()
            check(lib.cuteafd_vision_encode(owner, rgb.ctypes.data, rgb.nbytes, lut.ctypes.data, 6, 8,
                                            dst.ctypes.data, dst.nbytes, cb, None))
            if step < 2:
                output[i] = dst
            elif not np.array_equal(output[i], dst):
                raise AssertionError(f"non-repeatable group {i}")
        np.testing.assert_array_equal(np.stack(observed), patches)
        check(lib.cuteafd_vision_get_ledger(owner, C.byref(ledger)))
        if ledger.device_allocations != 2 or ledger.encodes != 4:
            raise AssertionError(ledger.as_dict())
        return (output.astype(np.uint32) << 16).view(np.float32), ledger.as_dict()
    finally:
        check(lib.cuteafd_vision_destroy(owner))


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    media.text.verify_checkpoint_lock(args.snapshot)
    identity = media.provenance(args, {"windows": []})
    identity["public_boundary"] = "MuseGlimmerModel.get_video_features"
    media.video_contract(args.snapshot)
    raw = args.rgb.read_bytes() if args.rgb else clip()
    frames = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(8, 84, 112, 3)
    cfg = json.loads((args.snapshot / "processor_config.json").read_text())["video_processor"]
    processor = MuseGlimmerVideoProcessor(**cfg)
    indices = processor.sample_frames(metadata(), temporal_patch_size=2).tolist()
    pairs = frames[indices].numpy().reshape(2, 2, 84, 112, 3)
    if indices != [0, 2, 4, 7] or len(set(map(bytes, pairs.reshape(4, -1)))) != 4:
        raise ValueError("expected four distinct sampled frames")
    frames = frames.permute(0, 3, 1, 2)
    prepared = processor(videos=[frames], video_metadata=[metadata()], return_tensors="pt", device="cpu")
    patches = prepared["pixel_values_videos"].bfloat16().view(torch.uint16).numpy().reshape(2, 48, 1176)
    # This fixture already has the target dimensions. Even if torchvision
    # substitutes a resize filter, every BF16 pixel must match unresized RGB.
    sampled = frames[indices].float() / 255 * 2 - 1
    unresized = processor.patchify(sampled[None], 14, 2)[0].bfloat16().view(torch.uint16)
    np.testing.assert_array_equal(patches, unresized.numpy().reshape(patches.shape))
    device = "cpu" if args.reference_only else "cuda"
    bf16 = reference(args.snapshot, frames, torch.bfloat16, device)
    fp32 = reference(args.snapshot, frames, torch.float32, device)
    if np.array_equal(bf16[0], bf16[1]):
        raise AssertionError("moving clip produced indistinguishable temporal groups")
    tower, blob = muse.pack_spec(json.loads((args.snapshot / "config.json").read_text()), muse.read_visual(args.snapshot))
    if tower.geometry_reserved != 1 or tower.weight_bytes != 3843691616:
        raise ValueError("unexpected Glimmer tower layout")
    result = dict(reference=identity, rgb_sha256=hashlib.sha256(raw).hexdigest(), indices=indices,
                  grid=[2, 6, 8], device=device, gate_pass=None, unresized_patches_exact=True,
                  reference_sha256={name: hashlib.sha256(data.tobytes()).hexdigest()
                                    for name, data in (("bf16", bf16), ("fp32", fp32))})
    if not args.reference_only:
        actual, result["ledger"] = encode(args.library, tower, blob, pairs, patches)
        result.update(library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
                      gpu=torch.cuda.get_device_name(), patches_exact=True, byte_repeatable=True)
        result["groups"] = [dict(strict_bf16=muse.common.metrics(a, b),
                                 fp32_yardstick=muse.stage_metrics(a, b, f))
                            for a, b, f in zip(actual, bf16, fp32)]
        result["gate_pass"] = all(g["fp32_yardstick"]["passed"] for g in result["groups"])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return int(result["gate_pass"] is False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--rgb", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--library", type=Path)
    mode.add_argument("--reference-only", action="store_true")
    sys.exit(run(parser.parse_args()))
