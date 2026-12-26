"""Independent Ling-3.3 V1 preprocessor for decoded RGB images and video frames.

The frame reader is external. Pass the sampled frames in sequence order and
the effective sample rate, as in bailingmm_utils_video.py:90-121,308-315.
"""
import math

import numpy as np
from PIL import Image
import torch

from families.ling3 import vision


def video_samples(total_frames, fps):
    """Default 2 fps sampling, including the vendor's even upper bound."""
    if total_frames < 1 or not math.isfinite(fps) or fps <= 0:
        raise ValueError("Expected a nonempty video and finite positive frame rate")
    limit = max(1, min(512, total_frames) // 2 * 2)
    count = int(min(limit, max(1, total_frames * 2 / fps)))
    return np.linspace(0, total_frames - 1, count, dtype=int), count * fps / total_frames


def resize_shape(height, width, *, frames=None):
    if min(height, width) <= 0 or max(height, width) > 200 * min(height, width):
        raise ValueError("Invalid media aspect ratio")
    if frames is None:
        low, high = 4096, 4194304
    else:
        if not 1 <= frames <= 512:
            raise ValueError("Expected 1 to 512 sampled frames")
        # V1 file input uses the dynamic total budget per temporal pair.
        # The frame-list input has a separate static cap.
        low = 131072
        high = max(33554432 * 2 / frames, int(low * 1.05))
    size = (height, width)
    h, w = (max(32 if frames else 0, round(v / 32) * 32) for v in size)
    if h * w > high:
        beta = math.sqrt(height * width / high)
        h, w = (max(32, math.floor(v / beta / 32) * 32) for v in size)
    elif h * w < low:
        beta = math.sqrt(low / (height * width))
        h, w = (math.ceil(v * beta / 32) * 32 for v in size)
    return h, w


def patches(rgb):
    """Pixel order [temporal group, merge block, patch, channel, frame, y, x]."""
    n, height, width, channels = rgb.shape
    if n % 2 or height % 32 or width % 32 or channels != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected paired uint8 RGB frames aligned to merge blocks")
    x = torch.from_numpy(rgb).float() * (1 / 255)
    x.sub_(x.new_tensor([0.48145466, 0.4578275, 0.40821073]))
    x.div_(x.new_tensor([0.26862954, 0.26130258, 0.27577711]))
    grid = (n // 2, height // 16, width // 16)
    x = x.reshape(n // 2, 2, height // 32, 2, 16, width // 32, 2, 16, 3)
    return x.permute(0, 2, 5, 3, 6, 8, 1, 4, 7).reshape(-1, 1536), grid


def image_pixels(image):
    h, w = resize_shape(image.height, image.width)
    rgb = image.convert("RGB").resize((w, h), Image.Resampling.BICUBIC)
    return patches(np.stack([rgb, rgb]))


def video_pixels(frames, sample_fps):
    """OpenCV cubic interpolation and paired timestamps from V1 file input."""
    import cv2

    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Expected positive sampling rate")
    n, height, width, _ = frames.shape
    h, w = resize_shape(height, width, frames=n)
    rgb = [cv2.resize(frame, (w, h), interpolation=cv2.INTER_CUBIC) for frame in frames]
    if n % 2:
        rgb.append(rgb[-1])
    times = [(i + min(i + 1, n - 1)) / (2 * sample_fps) for i in range(0, n, 2)]
    pixels, grid = patches(np.stack(rgb))
    return pixels, grid, times


def encode(family, pixels, grid):
    """Apply the official 27-block ViT and its BF16 projector in FP32."""
    config = family.config
    ckpt = family.checkpoint
    contract = vision.contract(config.vision, config.hidden_size)
    ckpt.check(contract)
    try:
        weights = {name: ckpt.weight(name) for name in contract}
    finally:
        ckpt.close()
    return vision.image_features(weights, pixels.to(family.device), [grid], config.vision)[0]
