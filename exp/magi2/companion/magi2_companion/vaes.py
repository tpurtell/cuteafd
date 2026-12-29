"""VAE wrappers (`Wan2.2_VAE` encoder, `MAGI-2-TurboVAED` BF16 chunked decoder, `EAR_VAE`
44.1 kHz stereo encoder/decoder + `audio_latent_stats.safetensors`) and `ffmpeg` H.264+AAC MP4 muxer.

Audio normalization contract:
- Reference audio (`ref_audio`): RMS-normalized to `-31 dB` before `EAR_VAE` encode.
- Edit source audio (`source_audio`): skips `-31 dB` RMS normalization (`apply_rms_norm=False`)
  so unmasked audio hops match verbatim PCM upon `RestoreSource`!
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

AUDIO_SAMPLE_RATE = 44_100
AUDIO_HOP_LENGTH = 1024
AUDIO_CHANNELS = 2
AUDIO_LATENT_DIM = 64
VIDEO_LATENT_DIM = 48
REF_AUDIO_TARGET_DBFS = -31.0

TURBO_VAE_FIRST_CHUNK = 7
TURBO_VAE_STEP_SIZE = 7
TURBO_VAE_OVERLAP_LATENTS = 1


@dataclass(frozen=True)
class AudioLatentStats:
    mean: np.ndarray  # [64] float32
    std: np.ndarray  # [64] float32

    @classmethod
    def from_safetensors(cls, path: Path) -> "AudioLatentStats":
        from safetensors.numpy import load_file

        tensors = load_file(str(path))
        mean = tensors["mean"].astype(np.float32)
        std = tensors["std"].astype(np.float32)
        if mean.shape != (AUDIO_LATENT_DIM,) or std.shape != (AUDIO_LATENT_DIM,):
            raise ValueError(f"invalid audio_latent_stats shapes: {mean.shape}, {std.shape}")
        return cls(mean=mean, std=std)

    def normalize(self, z: np.ndarray) -> np.ndarray:
        """Normalizes EAR_VAE latents `[..., 64]` to unit-variance DiT space."""
        return ((z - self.mean) / self.std).astype(np.float32)

    def denormalize(self, z_norm: np.ndarray) -> np.ndarray:
        """Denormalizes DiT audio latents `[..., 64]` back to EAR_VAE decode space."""
        return (z_norm * self.std + self.mean).astype(np.float32)


def normalize_ref_audio_rms(
    pcm_stereo_f32: np.ndarray,
    target_dbfs: float = REF_AUDIO_TARGET_DBFS,
    apply_rms_norm: bool = True,
) -> np.ndarray:
    """Applies `-31 dB` RMS normalization for reference audio, or passes through untouched
    when `apply_rms_norm=False` (MANDATORY for `source_audio` masked edits!)."""
    if not apply_rms_norm:
        return pcm_stereo_f32.astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(np.square(pcm_stereo_f32, dtype=np.float64))))
    if rms < 1e-8:
        return pcm_stereo_f32.astype(np.float32, copy=False)
    target_rms = 10.0 ** (target_dbfs / 20.0)
    gain = target_rms / rms
    return np.clip(pcm_stereo_f32 * gain, -1.0, 1.0).astype(np.float32)


def plan_turbo_vaed_chunks(
    latent_t: int,
    first_chunk_size: int = TURBO_VAE_FIRST_CHUNK,
    step_size: int = TURBO_VAE_STEP_SIZE,
    overlap: int = TURBO_VAE_OVERLAP_LATENTS,
) -> List[Tuple[int, int, int]]:
    """Computes `(start_latent, end_latent, drop_leading_decoded_frames)` tuples for
    `MAGI-2-TurboVAED` chunked decoding (`first_chunk_size=7, step_size=7`, 1-latent = 4-frame overlap).
    """
    if latent_t <= 0:
        raise ValueError("latent_t must be positive")
    if latent_t <= first_chunk_size:
        return [(0, latent_t, 0)]
    chunks: List[Tuple[int, int, int]] = [(0, first_chunk_size, 0)]
    cur = first_chunk_size
    while cur < latent_t:
        start = max(0, cur - overlap)
        end = min(latent_t, cur + step_size)
        # Dropping 1 overlapping latent corresponds to dropping 4 decoded frames (stride=4)
        drop_frames = (cur - start) * 4
        chunks.append((start, end, drop_frames))
        cur = end
    return chunks


def append_25fps_tail_frame(frames_u8: np.ndarray, fps: float) -> np.ndarray:
    """Duplicates the last decoded RGB frame once when `fps == 25.0` (`output_frames = decoded + 1`)."""
    if abs(fps - 25.0) < 1e-6 and frames_u8.shape[0] > 0:
        return np.concatenate([frames_u8, frames_u8[-1:]], axis=0)
    return frames_u8


def decode_audio_ffmpeg(
    media_path: Path,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    channels: int = AUDIO_CHANNELS,
) -> np.ndarray:
    """Decodes raw stereo `f32le` 44.1 kHz PCM via `ffmpeg` without modifying RMS level."""
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(media_path),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-",
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True)
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    n_frames = pcm.size // channels
    return pcm[: n_frames * channels].reshape(n_frames, channels).T.copy()  # [2, N]


def mux_rgb_and_pcm_to_mp4(
    frames_rgb_u8: np.ndarray,  # [F, H, W, 3] uint8
    pcm_stereo_f32: np.ndarray,  # [2, N] float32 @ 44.1 kHz
    fps: float,
    output_mp4_path: Path,
    crf: str = "17",
    preset: str = "medium",
) -> int:
    """Muxes RGB uint8 frames + 44.1 kHz stereo f32 PCM into H.264 (`yuv420p`) + AAC MP4
    using atomic rename so callers never observe partial files."""
    if frames_rgb_u8.ndim != 4 or frames_rgb_u8.shape[-1] != 3:
        raise ValueError(f"expected [F, H, W, 3] RGB uint8 frames, got {frames_rgb_u8.shape}")
    if pcm_stereo_f32.ndim != 2 or pcm_stereo_f32.shape[0] != 2:
        raise ValueError(f"expected [2, N] stereo f32 PCM, got {pcm_stereo_f32.shape}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg binary not found on PATH")

    _, height, width, _ = frames_rgb_u8.shape
    output_mp4_path = Path(output_mp4_path)
    output_mp4_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = output_mp4_path.with_suffix(".tmp.mp4")

    interleaved_pcm = np.ascontiguousarray(pcm_stereo_f32.T, dtype="<f4")
    with tempfile.NamedTemporaryFile(suffix=".raw", delete=True) as vid_f, tempfile.NamedTemporaryFile(
        suffix=".f32", delete=True
    ) as aud_f:
        vid_f.write(np.ascontiguousarray(frames_rgb_u8, dtype=np.uint8).tobytes())
        vid_f.flush()
        aud_f.write(interleaved_pcm.tobytes())
        aud_f.flush()

        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            f"{fps}",
            "-i",
            vid_f.name,
            "-f",
            "f32le",
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-ac",
            str(AUDIO_CHANNELS),
            "-i",
            aud_f.name,
            "-c:v",
            "libx264",
            "-preset",
            preset,
            "-crf",
            crf,
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(tmp_mp4),
        ]
        subprocess.run(cmd, check=True, capture_output=True)

    tmp_mp4.replace(output_mp4_path)
    return output_mp4_path.stat().st_size


class Magi2VaeBundle:
    """Spark-1 VAE container (`Wan2.2_VAE` FP32 + `MAGI-2-TurboVAED` BF16 + `EAR_VAE` FP32).

    Loads checkpoints lazily on CUDA when real paths are provided, or runs a deterministic
    CPU mock projection in `--mock-backend` mode for unit/IPC integration tests.
    """

    def __init__(
        self,
        wan_vae_path: Optional[Path] = None,
        turbo_vae_dir: Optional[Path] = None,
        ear_vae_dir: Optional[Path] = None,
        audio_stats_path: Optional[Path] = None,
        device: str = "cuda:0",
        mock: bool = False,
    ) -> None:
        self.wan_vae_path = wan_vae_path
        self.turbo_vae_dir = turbo_vae_dir
        self.ear_vae_dir = ear_vae_dir
        self.audio_stats_path = audio_stats_path
        self.device = device
        self.mock = mock
        self.audio_stats: Optional[AudioLatentStats] = None
        self.wan_vae = None
        self.turbo_vaed = None
        self.ear_vae = None

    def load(self) -> None:
        if self.audio_stats_path and Path(self.audio_stats_path).exists():
            self.audio_stats = AudioLatentStats.from_safetensors(Path(self.audio_stats_path))
        elif self.mock:
            self.audio_stats = AudioLatentStats(
                mean=np.zeros(AUDIO_LATENT_DIM, dtype=np.float32),
                std=np.ones(AUDIO_LATENT_DIM, dtype=np.float32),
            )
        if self.mock:
            return

        import torch

        if self.wan_vae_path is not None:
            from .wan22_vae import get_vae2_2

            self.wan_vae = get_vae2_2(
                str(self.wan_vae_path), device=self.device, weight_dtype=torch.float32
            )
        if self.turbo_vae_dir is not None:
            from .turbo_vaed import get_turbo_vaed

            turbo_dtype = torch.bfloat16 if str(self.device).startswith("cuda") else torch.float32
            self.turbo_vaed = get_turbo_vaed(
                str(self.turbo_vae_dir), device=self.device, weight_dtype=turbo_dtype
            )
        if self.ear_vae_dir is not None:
            if self.audio_stats_path is None:
                raise ValueError("ear_vae_dir requires audio_stats_path")
            from .ear_vae import AudioVAE

            self.ear_vae = AudioVAE(
                str(self.ear_vae_dir), str(self.audio_stats_path), torch.device(self.device)
            )

    def encode_video(self, video_rgb_m1_1_f32: np.ndarray) -> np.ndarray:
        """Encodes `[3, F, H, W]` FP32 RGB in `[-1, 1]` -> `[48, T, H/16, W/16]` FP32 normalized latents."""
        if self.wan_vae is None:
            raise RuntimeError("Wan2.2_VAE not loaded")
        import torch

        with torch.inference_mode():
            vid = torch.from_numpy(np.ascontiguousarray(video_rgb_m1_1_f32, dtype=np.float32))
            vid = vid.unsqueeze(0).to(self.device, dtype=torch.float32)
            z = self.wan_vae.encode(vid)
            return z[0].float().cpu().numpy()

    def decode_video_wan(self, video_latents_f32: np.ndarray, fps: float) -> np.ndarray:
        """Decodes `[48, T, H, W]` FP32 latents via `Wan2.2_VAE` decoder -> `[F_out, H*16, W*16, 3]` RGB uint8."""
        if self.wan_vae is None:
            raise RuntimeError("Wan2.2_VAE not loaded")
        import torch

        with torch.inference_mode():
            z = torch.from_numpy(np.ascontiguousarray(video_latents_f32, dtype=np.float32))
            z = z.unsqueeze(0).to(self.device, dtype=torch.float32)
            rgb = self.wan_vae.decode(z)[0]  # [3, F, H, W] in [-1, 1]
            u8 = ((rgb.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
            frames = u8.permute(1, 2, 3, 0).contiguous().cpu().numpy()
        return append_25fps_tail_frame(frames, fps)

    def decode_video_turbo(self, video_latents_f32: np.ndarray, fps: float) -> np.ndarray:
        """Decodes `[48, T, H, W]` FP32 latents via `MAGI-2-TurboVAED` (BF16 sliding window)
        -> `[F_out, H*16, W*16, 3]` RGB uint8."""
        if self.turbo_vaed is None:
            raise RuntimeError("MAGI-2-TurboVAED not loaded")
        import torch

        dtype = next(self.turbo_vaed.parameters()).dtype
        with torch.inference_mode():
            z = torch.from_numpy(np.array(video_latents_f32, dtype=np.float32, copy=True))
            z = z.unsqueeze(0).to(self.device, dtype=dtype)
            rgb = self.turbo_vaed.decode(z)[0].float()  # [3, F, H, W] in [-1, 1]
            u8 = ((rgb.clamp(-1.0, 1.0) * 0.5 + 0.5) * 255.0).round().to(torch.uint8)
            frames = u8.permute(1, 2, 3, 0).contiguous().cpu().numpy()
        return append_25fps_tail_frame(frames, fps)

    def encode_audio(
        self, pcm_stereo_f32: np.ndarray, apply_rms_norm: bool = True
    ) -> np.ndarray:
        """Encodes `[2, S]` 44.1 kHz stereo PCM -> `[S/1024, 64]` FP32 normalized audio latents."""
        if self.ear_vae is None:
            raise RuntimeError("EAR_VAE not loaded")
        import torch

        wav = normalize_ref_audio_rms(pcm_stereo_f32, apply_rms_norm=apply_rms_norm)
        with torch.inference_mode():
            z = self.ear_vae.encode(torch.from_numpy(np.array(wav, dtype=np.float32, copy=True)))
            return z.float().cpu().numpy()

    def decode_audio(self, audio_latents_f32: np.ndarray) -> np.ndarray:
        """Decodes `[A, 64]` FP32 normalized audio latents -> `[2, A*1024]` stereo 44.1 kHz PCM."""
        if self.ear_vae is None:
            raise RuntimeError("EAR_VAE not loaded")
        import torch

        with torch.inference_mode():
            z = torch.from_numpy(np.array(audio_latents_f32, dtype=np.float32, copy=True))
            pcm = self.ear_vae.decode(z)
            return pcm.float().clamp(-1.0, 1.0).cpu().numpy()

    def decode_video_latents_mock(
        self,
        video_latents_f32: np.ndarray,  # [C, T, H, W]
        width: int,
        height: int,
        fps: float,
    ) -> np.ndarray:
        _, t, _, _ = video_latents_f32.shape
        decoded_frames = 1 + 4 * max(0, t - 1)
        mean_val = float(np.clip((video_latents_f32.mean() * 0.5 + 0.5) * 255.0, 0, 255))
        frames = np.full((decoded_frames, height, width, 3), int(round(mean_val)), dtype=np.uint8)
        return append_25fps_tail_frame(frames, fps)

    def decode_audio_latents_mock(self, audio_latents_f32: np.ndarray) -> np.ndarray:
        a = audio_latents_f32.shape[0]
        n_samples = a * AUDIO_HOP_LENGTH
        z = (
            self.audio_stats.denormalize(audio_latents_f32)
            if (
                self.audio_stats is not None
                and audio_latents_f32.shape[-1] == self.audio_stats.mean.shape[0]
            )
            else audio_latents_f32
        )
        amp = float(np.clip(np.abs(z).mean() * 0.05, 0.0, 0.25))
        t = np.arange(n_samples, dtype=np.float32) / float(AUDIO_SAMPLE_RATE)
        tone = (amp * np.sin(2.0 * math.pi * 440.0 * t)).astype(np.float32)
        return np.stack([tone, tone], axis=0)
