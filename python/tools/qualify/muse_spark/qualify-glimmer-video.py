#!/usr/bin/env python3
"""Glimmer moving COCO clip from glimmer_video_checkpoint_mixed_media.

Run inside the dev container with --snapshot SNAPSHOT --library LIB --output JSON.
Use --rgb all.rgb for an already decoded eight-frame RGB24 clip, or generate
it here with FFmpeg. Repeat --rgb (8 x 112x84 RGB24 at 4 fps each) or pass
--coco-suite for three COCO pans. Each temporal group must pass independently.
Add --time-projection with --library to compare compensated and AOT
projection including position on each group's actual patches (CUDA events).
--reference-only exercises the vendor and packing on CPU.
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


COCO = ("apple.jpg", "000000004016.png", "000000039769.png")


def clip(name):
    photo = ROOT / "third_party/transformers/tests/fixtures/tests_samples/COCO" / name
    with tempfile.TemporaryDirectory() as folder:
        video = Path(folder) / "clip.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-loop", "1", "-framerate", "4", "-i", photo,
                        "-vf", "scale=168:84,crop=112:84:6*n:0", "-frames:v", "8", "-c:v", "mpeg4", video],
                       check=True)
        return subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i", video,
                                        "-filter_threads", "1", "-threads", "1", "-pix_fmt", "rgb24",
                                        "-f", "rawvideo", "pipe:1"])


def metadata():
    return VideoMetadata(total_num_frames=8, fps=4, width=112, height=84)


def references(snapshot, inputs, dtype, device):
    # Keep each forward identical to a single-clip invocation. Share only weights.
    modules, cfg = media.load_modules(snapshot, dtype, device=device)
    return [reference(modules, cfg, snapshot, frames, dtype, device)
            for frames, _, _ in inputs]


def reference(modules, cfg, snapshot, frames, dtype, device):
    features, grids = media.encode_video(modules, cfg, snapshot, [frames], [metadata()], dtype, device=device)
    if grids != [[2, 6, 8]] or len(features) != 1 or features[0].shape != (24, 6656):
        raise ValueError(f"unexpected public video features for {grids}")
    return features[0].numpy().reshape(2, 12, 6656)


def projection_report(samples):
    if not np.isfinite(samples).all() or (samples <= 0).any():
        raise ValueError("invalid projection event times")
    aot, compensated = samples.T
    return dict(scope="projection_and_position", timer="cuda_event", iterations_per_batch=32,
                warmup_batches=1, first_arm="alternating_from_aot",
                aot_us=aot.tolist(), compensated_us=compensated.tolist(),
                median_aot_us=float(np.median(aot)), median_compensated_us=float(np.median(compensated)),
                median_paired_delta_us=float(np.median(compensated - aot)),
                median_paired_ratio=float(np.median(compensated / aot)))


def encode(library, tower, blob, pairs, patches, time_projection):
    lib, cudart, check = muse.native_api(library)
    timings = []
    if time_projection:
        timed_encode = lib.cuteafd_vision_time_glimmer_pair
        timed_encode.argtypes = [*lib.cuteafd_vision_encode.argtypes, C.POINTER(C.c_float)]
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
            args = (owner, rgb.ctypes.data, rgb.nbytes, lut.ctypes.data, 6, 8,
                    dst.ctypes.data, dst.nbytes, cb, None)
            if time_projection and step < 2:
                samples = np.full((6, 2), np.nan, dtype=np.float32)
                check(timed_encode(*args, samples.ctypes.data_as(C.POINTER(C.c_float))))
                timings.append(projection_report(samples))
            else:
                check(lib.cuteafd_vision_encode(*args))
            if step < 2:
                output[i] = dst
            elif not np.array_equal(output[i], dst):
                raise AssertionError(f"non-repeatable group {i}")
        np.testing.assert_array_equal(np.stack(observed), patches)
        check(lib.cuteafd_vision_get_ledger(owner, C.byref(ledger)))
        if ledger.device_allocations != 2 or ledger.encodes != 4:
            raise AssertionError(ledger.as_dict())
        return (output.astype(np.uint32) << 16).view(np.float32), ledger.as_dict(), timings
    finally:
        check(lib.cuteafd_vision_destroy(owner))


def prepare(processor, indices, name, raw):
    if len(raw) != 8 * 84 * 112 * 3:
        raise ValueError(f"{name}: expected 225792 bytes of RGB24, got {len(raw)}")
    frames = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(8, 84, 112, 3)
    pairs = frames[indices].numpy().reshape(2, 2, 84, 112, 3)
    if indices != [0, 2, 4, 7] or len(set(map(bytes, pairs.reshape(4, -1)))) != 4:
        raise ValueError(f"{name}: expected four distinct sampled frames at [0, 2, 4, 7]")
    frames = frames.permute(0, 3, 1, 2)
    prepared = processor(videos=[frames], video_metadata=[metadata()], return_tensors="pt", device="cpu")
    patches = prepared["pixel_values_videos"].bfloat16().view(torch.uint16).numpy().reshape(2, 48, 1176)
    # This fixture already has the target dimensions. Even if torchvision
    # substitutes a resize filter, every BF16 pixel must match unresized RGB.
    sampled = frames[indices].float() / 255 * 2 - 1
    unresized = processor.patchify(sampled[None], 14, 2)[0].bfloat16().view(torch.uint16)
    np.testing.assert_array_equal(patches, unresized.numpy().reshape(patches.shape))
    return frames, pairs, patches


def summarize(results):
    if len(results) == 1:
        return results[0]
    report = dict(clips=results, gate_pass=None)
    if results[0]["gate_pass"] is not None:
        report["gate_pass"] = all(r["gate_pass"] for r in results)
        report["worst_group"] = max(
            (dict(clip=i, group=j, error_ratio=g["fp32_yardstick"]["error_ratio"])
             for i, r in enumerate(results) for j, g in enumerate(r["groups"])),
            key=lambda g: g["error_ratio"])
    return report


@torch.inference_mode()
def run(args):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    media.text.verify_checkpoint_lock(args.snapshot)
    identity = media.provenance(args, {"windows": []})
    identity["public_boundary"] = "MuseGlimmerModel.get_video_features"
    media.video_contract(args.snapshot)
    cfg = json.loads((args.snapshot / "processor_config.json").read_text())["video_processor"]
    processor = MuseGlimmerVideoProcessor(**cfg)
    indices = processor.sample_frames(metadata(), temporal_patch_size=2).tolist()
    if args.rgb:
        sources = ((path.name, path.read_bytes()) for path in args.rgb)
    else:
        sources = ((name, clip(name)) for name in (COCO if args.coco_suite else COCO[:1]))
    inputs, clips = [], []
    seen = set()
    for name, raw in sources:
        frames, pairs, patches = prepare(processor, indices, name, raw)
        digest = hashlib.sha256(pairs).hexdigest()
        if digest in seen:
            raise ValueError(f"{name}: duplicate sampled RGB clip")
        seen.add(digest)
        inputs.append((frames, pairs, patches))
        clips.append(dict(source=name, rgb_sha256=hashlib.sha256(raw).hexdigest()))
    device = "cpu" if args.reference_only else "cuda"
    bf16_refs = references(args.snapshot, inputs, torch.bfloat16, device)
    fp32_refs = references(args.snapshot, inputs, torch.float32, device)
    tower, blob = muse.pack_spec(json.loads((args.snapshot / "config.json").read_text()), muse.read_visual(args.snapshot))
    if tower.geometry_reserved != 1 or tower.weight_bytes != 3843691616:
        raise ValueError("unexpected Glimmer tower layout")
    if not args.reference_only:
        with args.library.open("rb") as library:
            library_sha256 = hashlib.file_digest(library, "sha256").hexdigest()
        gpu = torch.cuda.get_device_name()
    for result, (_, pairs, patches), bf16, fp32 in zip(clips, inputs, bf16_refs, fp32_refs, strict=True):
        if np.array_equal(bf16[0], bf16[1]):
            raise AssertionError(f"{result['source']}: indistinguishable temporal groups")
        result.update(reference=identity, indices=indices,
                      grid=[2, 6, 8], device=device, gate_pass=None, unresized_patches_exact=True,
                      reference_sha256={name: hashlib.sha256(data.tobytes()).hexdigest()
                                        for name, data in (("bf16", bf16), ("fp32", fp32))})
        if not args.reference_only:
            actual, result["ledger"], timings = encode(args.library, tower, blob, pairs, patches,
                                                        args.time_projection)
            result.update(library_sha256=library_sha256, gpu=gpu, patches_exact=True, byte_repeatable=True)
            result["groups"] = [dict(strict_bf16=muse.common.metrics(a, b),
                                     fp32_yardstick=muse.stage_metrics(a, b, f))
                                for a, b, f in zip(actual, bf16, fp32)]
            if args.time_projection:
                for group, timing in zip(result["groups"], timings, strict=True):
                    group["projection_timing"] = timing
            result["gate_pass"] = all(g["fp32_yardstick"]["passed"] for g in result["groups"])
    result = summarize(clips)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return int(result["gate_pass"] is False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--rgb", type=Path, action="append")
    source.add_argument("--coco-suite", action="store_true")
    parser.add_argument("--output", required=True, type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--library", type=Path)
    mode.add_argument("--reference-only", action="store_true")
    parser.add_argument("--time-projection", action="store_true")
    args = parser.parse_args()
    if args.time_projection and args.reference_only:
        parser.error("--time-projection requires --library")
    sys.exit(run(args))
