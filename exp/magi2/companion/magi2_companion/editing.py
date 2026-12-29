"""Native masked video & audio editing (`StreamEdit`, causal temporal `amax` mask pooling,
`RestoreSource` inner Euclidean feathering + `alpha` matte + exact zero-mask pixel/PCM restore,
and aspect-bucketed `EditRegion` crop magnification).

Contracts attributed to `vllm-project/vllm-omni` (`editing.py`, `region_editing.py`)
(see `exp/magi2/NOTICE`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

MAGI2_SIZES_BY_RESOLUTION: Dict[str, Dict[str, Tuple[int, int]]] = {
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}

AUDIO_HOP_SAMPLES = 1024


def validate_mask_array(raw: Any, name: str = "mask") -> np.ndarray:
    """Strictly validates mask values in `[0.0, 1.0]`, rejecting booleans, NaN, Inf, or out-of-range."""
    if isinstance(raw, bool):
        raise ValueError(f"{name} cannot be boolean")
    arr = np.asarray(raw)
    if arr.dtype == np.bool_:
        raise ValueError(f"{name} cannot contain boolean values")
    arr = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values")
    if np.any(arr < 0.0) or np.any(arr > 1.0):
        raise ValueError(f"{name} values must lie in [0.0, 1.0]")
    return arr


def quantize_edit_strength(r: np.ndarray) -> np.ndarray:
    """Exact 1/256-quantized model-input weight: `w = ceil(256 * r) / 256`."""
    return (np.ceil(256.0 * r) / 256.0).astype(np.float32)


def stream_edit_prepare(
    x_clean: np.ndarray,
    x_state: np.ndarray,
    r_mask: np.ndarray,
    sigma_i: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Prepares `(x_tilde, t_tok)` before DiT forward at schedule noise `sigma_i`.

    `x_clean` and `x_state` have shape `[..., C]`; `r_mask` broadcasts over `C` (`[..., 1]`).
    """
    r = validate_mask_array(r_mask, "r_mask")
    w = quantize_edit_strength(r)
    w_exp = w[..., None]
    x_tilde = np.where(
        w_exp == 0.0,
        x_clean,
        np.where(w_exp == 1.0, x_state, x_clean + w_exp * (x_state - x_clean)),
    ).astype(np.float32)
    t_tok = (w * np.float32(sigma_i)).astype(np.float32)
    return x_tilde, t_tok


def stream_edit_advance(
    x_clean: np.ndarray,
    x_state: np.ndarray,
    x_tilde: np.ndarray,
    velocity: np.ndarray,
    r_mask: np.ndarray,
    sigma_i: float,
    delta_sigma: float,
) -> np.ndarray:
    """Advances persistent ODE state `x_state` with exact `r=0` and `r=1` endpoint guards."""
    r = validate_mask_array(r_mask, "r_mask")
    w = quantize_edit_strength(r)
    r_exp = r[..., None]
    w_exp = w[..., None]

    x0_hat = x_tilde - velocity * (w_exp * np.float32(sigma_i))
    x0_blend = x_clean + r_exp * (x0_hat - x_clean)
    step_frac = np.float32(delta_sigma / sigma_i) if sigma_i > 0.0 else np.float32(0.0)
    mid = x_state + step_frac * (x0_blend - x_state)
    euler = x_state - velocity * np.float32(delta_sigma)

    out = np.where(r_exp == 0.0, x_clean, np.where(r_exp == 1.0, euler, mid))
    return out.astype(np.float32)


def pool_video_mask_causal_amax(
    frame_mask: np.ndarray,
    latent_t: int,
    latent_h: int,
    latent_w: int,
    has_tail_frame: bool,
) -> np.ndarray:
    """Causal temporal `amax` pooling from `[F, h, w]` to `[latent_t, latent_h, latent_w]`.

    Matches `vllm-omni` `editing.py:48-87`: area-resizes spatially when `(h, w) != (latent_h, latent_w)`,
    pads short masks by repeating the last frame, takes frame 0 -> latent 0, groups frames
    `1..4(T-1)` in blocks of 4 with `amax`, and folds any 25 fps tail frame into `latent[-1]`.
    """
    fm = validate_mask_array(frame_mask, "frame_mask")
    if fm.ndim == 2:
        fm = fm[None, :, :]
    if fm.ndim != 3 or fm.shape[0] == 0:
        raise ValueError(f"frame_mask must be [F, h, w] or [h, w], got {fm.shape}")

    f_in, h_in, w_in = fm.shape
    if (h_in, w_in) != (latent_h, latent_w):
        fm = _area_resize_batch(fm, latent_h, latent_w)

    decoded_frames = 1 + 4 * (latent_t - 1)
    target_frames = decoded_frames + (1 if has_tail_frame else 0)
    if f_in < target_frames:
        pad = np.repeat(fm[-1:], target_frames - f_in, axis=0)
        fm = np.concatenate([fm, pad], axis=0)
    else:
        fm = fm[:target_frames]

    out = np.zeros((latent_t, latent_h, latent_w), dtype=np.float32)
    out[0] = fm[0]
    for t in range(1, latent_t):
        s = 1 + 4 * (t - 1)
        out[t] = np.max(fm[s : s + 4], axis=0)
    if has_tail_frame and target_frames > decoded_frames:
        out[-1] = np.maximum(out[-1], fm[decoded_frames])
    return out


def _area_resize_batch(arr: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Exact pure-NumPy area-averaging spatial resize for `[F, H, W]` masks."""
    f, in_h, in_w = arr.shape
    out = np.zeros((f, out_h, out_w), dtype=np.float32)
    scale_y = in_h / out_h
    scale_x = in_w / out_w
    for oy in range(out_h):
        y0 = int(math.floor(oy * scale_y))
        y1 = max(y0 + 1, int(math.ceil((oy + 1) * scale_y)))
        y1 = min(y1, in_h)
        for ox in range(out_w):
            x0 = int(math.floor(ox * scale_x))
            x1 = max(x0 + 1, int(math.ceil((ox + 1) * scale_x)))
            x1 = min(x1, in_w)
            out[:, oy, ox] = arr[:, y0:y1, x0:x1].mean(axis=(1, 2))
    return out


def euclidean_distance_transform_2d(binary_mask: np.ndarray) -> np.ndarray:
    """Exact 2D Euclidean distance transform to the nearest `False`/zero pixel (including border).

    Uses `scipy.ndimage.distance_transform_edt` when installed, or an exact separable
    Felzenszwalb-Huttenlocher squared-distance transform in pure NumPy so CPU tests work anywhere!
    """
    mask = np.asarray(binary_mask, dtype=bool)
    try:
        from scipy.ndimage import distance_transform_edt  # type: ignore

        return distance_transform_edt(mask).astype(np.float32)
    except ImportError:
        pass

    h, w = mask.shape
    inf = float(h * h + w * w + 1)
    # 1D squared EDT helper (Meijster / Felzenszwalb exact O(N))
    g = np.where(mask, inf, 0.0)

    def _edt_1d(f: np.ndarray) -> np.ndarray:
        n = f.shape[0]
        v = np.zeros(n, dtype=np.int64)
        z = np.zeros(n + 1, dtype=np.float64)
        k = 0
        v[0] = 0
        z[0] = -math.inf
        z[1] = math.inf
        for q in range(1, n):
            while True:
                r = v[k]
                s = ((f[q] + q * q) - (f[r] + r * r)) / (2.0 * (q - r))
                if s <= z[k]:
                    k -= 1
                else:
                    break
            k += 1
            v[k] = q
            z[k] = s
            z[k + 1] = math.inf
        out = np.empty(n, dtype=np.float64)
        k = 0
        for q in range(n):
            while z[k + 1] < q:
                k += 1
            r = v[k]
            out[q] = (q - r) * (q - r) + f[r]
        return out

    # Pass along rows then columns
    for y in range(h):
        g[y, :] = _edt_1d(g[y, :])
    for x in range(w):
        g[:, x] = _edt_1d(g[:, x])
    return np.sqrt(g).astype(np.float32)


def inner_feather_alpha(
    active_mask: np.ndarray,
    alpha: np.ndarray,
    feather_px: int,
) -> np.ndarray:
    """Applies inner-only Euclidean distance Hermite smoothstep feathering:
    `d = edt(active > 0)`, `w = min(1, d / (radius + 1))`, `alpha <- alpha * w^2 * (3 - 2w)`.
    Zero-mask pixels (`active == 0`) are strictly forced to `alpha = 0` (zero bleed outside mask!).
    """
    act = validate_mask_array(active_mask, "active_mask")
    alp = validate_mask_array(alpha, "alpha").copy()
    alp = np.where(act == 0.0, 0.0, alp)
    if feather_px <= 0:
        return alp.astype(np.float32)

    if alp.ndim == 2:
        d = euclidean_distance_transform_2d(act > 0.0)
        w = np.clip(d / float(feather_px + 1), 0.0, 1.0)
        smooth = w * w * (3.0 - 2.0 * w)
        return (alp * smooth).astype(np.float32)

    out = np.empty_like(alp, dtype=np.float32)
    for fi in range(alp.shape[0]):
        d = euclidean_distance_transform_2d(act[fi] > 0.0)
        w = np.clip(d / float(feather_px + 1), 0.0, 1.0)
        smooth = w * w * (3.0 - 2.0 * w)
        out[fi] = alp[fi] * smooth
    return out


def restore_source_video_rgb(
    src_rgb_u8: np.ndarray,
    gen_rgb_u8: np.ndarray,
    noise_mask_fhw: np.ndarray,
    alpha_mask_fhw: Optional[np.ndarray] = None,
    feather_px: int = 0,
) -> np.ndarray:
    """Pixel-exact `RestoreSource` video compositing:
    - Zero-mask pixels (`noise == 0` or `alpha == 0`) are copied verbatim from `src_rgb_u8`
    - Active pixels blend `rint(src + alpha * (gen - src))` with inner-only feathering.
    """
    if src_rgb_u8.shape != gen_rgb_u8.shape or src_rgb_u8.ndim != 4 or src_rgb_u8.shape[-1] != 3:
        raise ValueError(f"expected matching [F, H, W, 3] RGB arrays, got {src_rgb_u8.shape} vs {gen_rgb_u8.shape}")
    noise = validate_mask_array(noise_mask_fhw, "noise_mask_fhw")
    if noise.ndim == 2:
        noise = np.broadcast_to(noise[None, :, :], src_rgb_u8.shape[:3]).copy()
    alpha = (
        np.where(noise > 0.0, 1.0, 0.0).astype(np.float32)
        if alpha_mask_fhw is None
        else validate_mask_array(alpha_mask_fhw, "alpha_mask_fhw")
    )
    if alpha.ndim == 2:
        alpha = np.broadcast_to(alpha[None, :, :], src_rgb_u8.shape[:3]).copy()

    eff_alpha = inner_feather_alpha(noise, alpha, feather_px)
    eff_exp = eff_alpha[..., None]
    src_f = src_rgb_u8.astype(np.float32)
    gen_f = gen_rgb_u8.astype(np.float32)
    blended = np.rint(src_f + eff_exp * (gen_f - src_f)).clip(0, 255).astype(np.uint8)
    # Guarantee bitwise exact copy wherever eff_alpha == 0
    return np.where(eff_exp == 0.0, src_rgb_u8, blended)


def restore_source_audio_pcm(
    src_pcm_f32: np.ndarray,
    gen_pcm_f32: np.ndarray,
    audio_hop_mask: np.ndarray,
    hop_samples: int = AUDIO_HOP_SAMPLES,
) -> np.ndarray:
    """Sample-exact `RestoreSource` audio compositing: zero-mask hops (`hop_mask == 0`, expanded
    × `1024` stereo samples) are copied verbatim from raw `src_pcm_f32`!"""
    if src_pcm_f32.shape != gen_pcm_f32.shape:
        raise ValueError(f"audio PCM shape mismatch: {src_pcm_f32.shape} vs {gen_pcm_f32.shape}")
    mask = validate_mask_array(audio_hop_mask, "audio_hop_mask")
    if mask.ndim != 1:
        raise ValueError("audio_hop_mask must be 1D [A]")
    out = gen_pcm_f32.copy()
    n_samples = out.shape[-1]
    for hop, val in enumerate(mask):
        if val == 0.0:
            s0 = hop * hop_samples
            s1 = min(n_samples, s0 + hop_samples)
            if s0 < n_samples:
                out[..., s0:s1] = src_pcm_f32[..., s0:s1]
    return out


@dataclass(frozen=True)
class EditRegionPlan:
    x: int
    y: int
    width: int
    height: int
    bucket_aspect: str
    bucket_width: int
    bucket_height: int
    content_width: int
    content_height: int
    pad_right: int
    pad_bottom: int


def plan_edit_region(
    roi: Sequence[int],
    canvas_width: int,
    canvas_height: int,
    resolution: str = "720p",
) -> EditRegionPlan:
    """Maps integer ROI `[x, y, w, h]` to the nearest native MAGI-2 aspect bucket and aligns
    content to 16 px VAE cells with replicate edge padding (`region_editing.py`)."""
    if len(roi) != 4:
        raise ValueError("edit_region must be [x, y, width, height]")
    x, y, w, h = [int(v) for v in roi]
    if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > canvas_width or y + h > canvas_height:
        raise ValueError(
            f"edit_region {[x, y, w, h]} out of bounds for canvas ({canvas_width}, {canvas_height})"
        )
    buckets = MAGI2_SIZES_BY_RESOLUTION.get(resolution)
    if buckets is None:
        raise ValueError(f"unsupported resolution {resolution!r}")

    roi_ar = w / h
    best_name = ""
    best_size = (0, 0)
    best_dist = math.inf
    for name, (bw, bh) in buckets.items():
        dist = abs(math.log((bw / bh) / roi_ar))
        if dist < best_dist:
            best_dist = dist
            best_name = name
            best_size = (bw, bh)

    bw, bh = best_size
    scale = min(bw / w, bh / h)
    cw = max(16, min(bw, int(round(w * scale / 16.0)) * 16))
    ch = max(16, min(bh, int(round(h * scale / 16.0)) * 16))
    return EditRegionPlan(
        x=x,
        y=y,
        width=w,
        height=h,
        bucket_aspect=best_name,
        bucket_width=bw,
        bucket_height=bh,
        content_width=cw,
        content_height=ch,
        pad_right=bw - cw,
        pad_bottom=bh - ch,
    )
