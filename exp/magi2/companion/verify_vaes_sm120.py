#!/usr/bin/env python3
"""Real SM120 GPU Smoke for MAGI-2 VAEs (`Wan2.2_VAE`, `MAGI-2-TurboVAED`, `EAR_VAE`)
+ `ffmpeg` H.264+AAC MP4 mux + Live Rust (`cuteafd-magi2`) <-> Python (`magi2-companion`) M2CP Bridge!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from magi2_companion.protocol import (
    KIND_DECODE,
    KIND_ENCODE,
    KIND_PING,
    KIND_REPLY_FLAG,
    KIND_SHUTDOWN,
    decode_frame,
    encode_frame,
)
from magi2_companion.server import CompanionWorker, serve_forever
from magi2_companion.vaes import (
    AUDIO_SAMPLE_RATE,
    Magi2VaeBundle,
    mux_rgb_and_pcm_to_mp4,
)

GIB = 1024.0**3


def _sync(device: str) -> None:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _vram_gib(device: str) -> Dict[str, float]:
    if not (str(device).startswith("cuda") and torch.cuda.is_available()):
        return {"allocated_gib": 0.0, "reserved_gib": 0.0, "peak_allocated_gib": 0.0}
    dev = torch.device(device)
    torch.cuda.init()
    return {
        "allocated_gib": round(torch.cuda.memory_allocated(dev) / GIB, 4),
        "reserved_gib": round(torch.cuda.memory_reserved(dev) / GIB, 4),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated(dev) / GIB, 4),
    }


def make_structured_rgb_video(num_frames: int, height: int, width: int) -> np.ndarray:
    """Generates a smooth, non-degenerate `[3, F, H, W]` FP32 moving color pattern in `[-1, 1]`."""
    t = np.linspace(0.0, 2.0 * math.pi, num_frames, dtype=np.float32)[:, None, None]
    y = np.linspace(-1.0, 1.0, height, dtype=np.float32)[None, :, None]
    x = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, None, :]
    r = 0.7 * np.sin(2.0 * x + t) * np.cos(1.5 * y)
    g = 0.7 * np.cos(2.0 * y - 0.5 * t) * np.sin(1.2 * x + 0.3)
    b = 0.6 * np.sin(1.5 * (x + y) + 0.8 * t)
    vid = np.stack([r, g, b], axis=0).astype(np.float32)  # [3, F, H, W]
    return np.clip(vid, -1.0, 1.0)


def make_stereo_music_pcm(duration_s: float = 2.0) -> np.ndarray:
    """Generates a 44.1 kHz stereo musical chord waveform `[2, N]` FP32 aligned to hop 1024."""
    n = int(round(duration_s * AUDIO_SAMPLE_RATE))
    n = (n // 1024) * 1024
    t = np.arange(n, dtype=np.float32) / float(AUDIO_SAMPLE_RATE)
    env = 0.5 * (1.0 - np.cos(2.0 * math.pi * t / (n / AUDIO_SAMPLE_RATE)))
    left = env * (0.25 * np.sin(2 * math.pi * 220.0 * t) + 0.18 * np.sin(2 * math.pi * 330.0 * t))
    right = env * (0.25 * np.sin(2 * math.pi * 277.18 * t) + 0.18 * np.sin(2 * math.pi * 440.0 * t))
    return np.stack([left, right], axis=0).astype(np.float32)


def psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    if mse <= 1e-12:
        return 99.0
    return 10.0 * math.log10((255.0**2) / mse)


def cosine_np(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    if denom <= 1e-12:
        return 0.0
    return float(np.dot(af, bf) / denom)


def ffprobe_mp4(path: Path) -> Dict[str, object]:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration,size:stream=codec_type,codec_name,width,height,nb_frames,sample_rate,channels",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def m2cp_rpc(sock_path: str, kind: int, meta: Dict[str, object], payload: bytes = b""):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.connect(sock_path)
        s.sendall(encode_frame(kind, meta, payload))
        return decode_frame(s)


def run_smoke(
    wan_vae_path: Path,
    turbo_vae_dir: Path,
    ear_vae_dir: Path,
    audio_stats_path: Path,
    qwen_dir: Optional[Path],
    rust_cli: Optional[Path],
    device: str,
    out_dir: Path,
    out_json: Optional[Path],
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    gc.collect()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        dev = torch.device(device)
        torch.cuda.init()
        # Ensure CUDA caching allocator is initialized before reset_peak_memory_stats
        _ = torch.empty(1, device=dev)
        del _
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

    # 1. Load all 3 VAEs on SM120 GPU and measure exact VRAM
    t0 = time.perf_counter()
    bundle = Magi2VaeBundle(
        wan_vae_path=wan_vae_path,
        turbo_vae_dir=turbo_vae_dir,
        ear_vae_dir=ear_vae_dir,
        audio_stats_path=audio_stats_path,
        device=device,
        mock=False,
    )
    bundle.load()
    _sync(device)
    vae_load_s = time.perf_counter() - t0
    vram_after_vae_load = _vram_gib(device)

    # 2. Video VAE round-trip: 29 frames -> latent_t=8 (> first_chunk_size=7, exercises multi-chunk TurboVAED!)
    fps = 12.5
    num_frames, height, width = 29, 256, 448
    src_vid = make_structured_rgb_video(num_frames, height, width)  # [3, 29, 256, 448]
    src_u8 = np.clip(np.round((src_vid * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    src_u8 = np.transpose(src_u8, (1, 2, 3, 0))  # [29, 256, 448, 3]

    # Warmup + timed Wan2.2_VAE encode
    _ = bundle.encode_video(src_vid)
    _sync(device)
    ts = time.perf_counter()
    vid_lat = bundle.encode_video(src_vid)
    _sync(device)
    wan_enc_ms = (time.perf_counter() - ts) * 1000.0

    # Warmup + timed MAGI-2-TurboVAED BF16 chunked decode
    _ = bundle.decode_video_turbo(vid_lat, fps=fps)
    _sync(device)
    ts = time.perf_counter()
    turbo_frames = bundle.decode_video_turbo(vid_lat, fps=fps)
    _sync(device)
    turbo_dec_ms = (time.perf_counter() - ts) * 1000.0

    # Timed Wan2.2_VAE FP32 decode (for direct TurboVAED vs Wan2.2 cross-check!)
    ts = time.perf_counter()
    wan_frames = bundle.decode_video_wan(vid_lat, fps=fps)
    _sync(device)
    wan_dec_ms = (time.perf_counter() - ts) * 1000.0

    vid_lat_finite = bool(np.isfinite(vid_lat).all())
    vid_lat_nonzero = bool(np.abs(vid_lat).sum() > 0.0)
    turbo_psnr_vs_src = psnr_u8(turbo_frames, src_u8)
    wan_psnr_vs_src = psnr_u8(wan_frames, src_u8)
    turbo_psnr_vs_wan = psnr_u8(turbo_frames, wan_frames)
    turbo_cos_vs_wan = cosine_np(turbo_frames, wan_frames)

    # 3. Audio VAE round-trip: 44.1 kHz stereo chord -> EAR_VAE encode + audio_latent_stats + decode
    src_pcm = make_stereo_music_pcm(duration_s=2.0)  # [2, 88064] -> 86 latents
    _ = bundle.encode_audio(src_pcm, apply_rms_norm=False)
    _sync(device)
    ts = time.perf_counter()
    aud_lat = bundle.encode_audio(src_pcm, apply_rms_norm=False)
    _sync(device)
    ear_enc_ms = (time.perf_counter() - ts) * 1000.0

    _ = bundle.decode_audio(aud_lat)
    _sync(device)
    ts = time.perf_counter()
    dec_pcm = bundle.decode_audio(aud_lat)
    _sync(device)
    ear_dec_ms = (time.perf_counter() - ts) * 1000.0

    aud_lat_finite = bool(np.isfinite(aud_lat).all())
    aud_lat_nonzero = bool(np.abs(aud_lat).sum() > 0.0)
    dec_pcm_finite = bool(np.isfinite(dec_pcm).all())
    dec_pcm_nonzero = bool(np.abs(dec_pcm).sum() > 0.0)
    aud_rms_src = float(np.sqrt(np.mean(src_pcm.astype(np.float64) ** 2)))
    aud_rms_dec = float(np.sqrt(np.mean(dec_pcm.astype(np.float64) ** 2)))
    # Spectral magnitude correlation (phase-invariant perceptual check for VAE-GAN audio)
    fft_src = np.abs(np.fft.rfft(src_pcm, axis=-1))
    fft_dec = np.abs(np.fft.rfft(dec_pcm[:, : src_pcm.shape[1]], axis=-1))
    aud_spec_cos = cosine_np(fft_src, fft_dec)

    # 4. Direct mux into H.264 + AAC MP4 and validate via ffprobe
    direct_mp4 = out_dir / "vae_smoke_direct.mp4"
    mp4_bytes = mux_rgb_and_pcm_to_mp4(turbo_frames, dec_pcm, fps, direct_mp4)
    probe_direct = ffprobe_mp4(direct_mp4)
    vram_peak_vae = _vram_gib(device)

    # 5. Live M2CP v1 Companion Bridge (UNIX socket) driving REAL GPU VAEs (+ Rust CLI ping/check!)
    bridge_mp4 = out_dir / "vae_smoke_m2cp_bridge.mp4"
    bridge_info: Dict[str, object] = {}
    with tempfile.TemporaryDirectory(prefix="magi2_m2cp_") as td:
        sock_path = str(Path(td) / "companion.sock")
        worker = CompanionWorker(
            qwen_dir=None,
            wan_vae_path=None,
            turbo_vae_dir=None,
            ear_vae_dir=None,
            audio_stats_path=audio_stats_path,
            device=device,
            mock_backend=False,
        )
        # Reuse already-loaded real GPU VAEs so zero duplicate VRAM!
        worker.vaes = bundle
        srv_thread = threading.Thread(
            target=serve_forever, kwargs={"worker": worker, "unix_socket": sock_path}, daemon=True
        )
        srv_thread.start()
        for _ in range(100):
            if Path(sock_path).exists():
                break
            time.sleep(0.02)

        # PING over M2CP
        pk, pm, _ = m2cp_rpc(sock_path, KIND_PING, {})
        assert pk == (KIND_PING | KIND_REPLY_FLAG) and pm.get("mock") is False, (pk, pm)

        # DECODE over M2CP with real Wan2.2 video latents + real EAR_VAE audio latents
        v_raw = np.ascontiguousarray(vid_lat, dtype="<f4").tobytes()
        a_raw = np.ascontiguousarray(aud_lat, dtype="<f4").tobytes()
        dk, dm, _ = m2cp_rpc(
            sock_path,
            KIND_DECODE,
            {
                "output_mp4_path": str(bridge_mp4),
                "width": width,
                "height": height,
                "fps": fps,
                "video_latent_shape": list(vid_lat.shape),
                "audio_latent_shape": list(aud_lat.shape),
                "video_bytes": len(v_raw),
                "audio_bytes": len(a_raw),
            },
            v_raw + a_raw,
        )
        assert dk == (KIND_DECODE | KIND_REPLY_FLAG), (dk, dm)
        probe_bridge = ffprobe_mp4(bridge_mp4)
        bridge_info["m2cp_ping"] = pm
        bridge_info["m2cp_decode_reply"] = dm
        bridge_info["m2cp_mp4_streams"] = probe_bridge.get("streams", [])

        # If Rust CLI binary is provided, verify Rust CompanionClient live handshake against GPU server!
        if rust_cli is not None and rust_cli.exists():
            rproc = subprocess.run(
                [
                    str(rust_cli),
                    "generate",
                    "--prompt",
                    "sm120 bridge ping",
                    "--output",
                    str(out_dir / "rust_ping.mp4"),
                    "--companion-endpoint",
                    f"unix://{sock_path}",
                ],
                capture_output=True,
                text=True,
            )
            # In full production mode (without --mock-cpu-smoke), `cuteafd-magi2 generate` connects,
            # runs live M2CP PING, prints `companion reachable ({ping})`, and stops cleanly before Track 1A MoE.
            combined = (rproc.stdout + "\n" + rproc.stderr).strip()
            bridge_info["rust_cli_ping_verified"] = (
                "companion reachable" in combined and '"mock":false' in combined.replace(" ", "")
            )
            bridge_info["rust_cli_output"] = combined[-400:]

        # Clean shutdown
        sk, sm_rep, _ = m2cp_rpc(sock_path, KIND_SHUTDOWN, {})
        assert sk == (KIND_SHUTDOWN | KIND_REPLY_FLAG), (sk, sm_rep)
        srv_thread.join(timeout=5.0)

    # Free VAEs cleanly before optional Qwen3.5 M2CP ENCODE bridge check
    del bundle
    gc.collect()
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()

    if qwen_dir is not None and qwen_dir.exists():
        with tempfile.TemporaryDirectory(prefix="magi2_m2cp_qwen_") as td:
            sock_path = str(Path(td) / "qwen_companion.sock")
            worker = CompanionWorker(qwen_dir=qwen_dir, device=device, mock_backend=False)
            worker.load()
            srv_thread = threading.Thread(
                target=serve_forever, kwargs={"worker": worker, "unix_socket": sock_path}, daemon=True
            )
            srv_thread.start()
            for _ in range(100):
                if Path(sock_path).exists():
                    break
                time.sleep(0.02)
            ek, em, epayload = m2cp_rpc(
                sock_path,
                KIND_ENCODE,
                {
                    "prompt": "A red vintage steam locomotive crossing a snowy viaduct.",
                    "mode": "t2v",
                    "width": 960,
                    "height": 544,
                    "fps": 12.5,
                    "seconds": 4.0,
                },
            )
            assert ek == (KIND_ENCODE | KIND_REPLY_FLAG), (ek, em)
            txt_arr = np.frombuffer(epayload, dtype="<f4").reshape(em["text_tokens"], em["text_dim"])
            bridge_info["m2cp_qwen_encode"] = {
                "text_tokens": em["text_tokens"],
                "text_dim": em["text_dim"],
                "payload_bytes": len(epayload),
                "finite": bool(np.isfinite(txt_arr).all()),
                "nonzero": bool(np.abs(txt_arr).sum() > 0.0),
                "l2_norm": round(float(np.linalg.norm(txt_arr)), 4),
            }
            m2cp_rpc(sock_path, KIND_SHUTDOWN, {})
            srv_thread.join(timeout=5.0)
            del worker
            gc.collect()
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()

    stream_types = {s.get("codec_type") for s in probe_direct.get("streams", [])}
    all_pass = bool(
        vid_lat_finite
        and vid_lat_nonzero
        and list(vid_lat.shape) == [48, 8, height // 16, width // 16]
        and list(turbo_frames.shape) == [num_frames, height, width, 3]
        and turbo_psnr_vs_src >= 24.0
        and wan_psnr_vs_src >= 24.0
        and turbo_psnr_vs_wan >= 25.0
        and turbo_cos_vs_wan >= 0.99
        and aud_lat_finite
        and aud_lat_nonzero
        and dec_pcm_finite
        and dec_pcm_nonzero
        and aud_spec_cos >= 0.90
        and mp4_bytes > 4096
        and stream_types == {"video", "audio"}
        and bridge_info.get("m2cp_decode_reply", {}).get("bytes_written", 0) > 4096
        and bridge_info.get("rust_cli_ping_verified", True)
        and bridge_info.get("m2cp_qwen_encode", {"finite": True, "nonzero": True})["finite"]
        and bridge_info.get("m2cp_qwen_encode", {"finite": True, "nonzero": True})["nonzero"]
    )

    report = {
        "device": device,
        "gpu_name": torch.cuda.get_device_name(device) if torch.cuda.is_available() else "cpu",
        "vae_load_s": round(vae_load_s, 3),
        "vram_after_vae_load": vram_after_vae_load,
        "vram_peak_vae": vram_peak_vae,
        "video_vae": {
            "input_shape_cfhw": list(src_vid.shape),
            "latent_shape_cthw": list(vid_lat.shape),
            "decoded_shape_fhwc": list(turbo_frames.shape),
            "latent_finite": vid_lat_finite,
            "latent_nonzero": vid_lat_nonzero,
            "wan_encode_ms": round(wan_enc_ms, 2),
            "turbo_vaed_decode_bf16_ms": round(turbo_dec_ms, 2),
            "wan_vae_decode_fp32_ms": round(wan_dec_ms, 2),
            "turbo_speedup_vs_wan": round(wan_dec_ms / max(turbo_dec_ms, 1e-3), 2),
            "turbo_psnr_vs_src_db": round(turbo_psnr_vs_src, 3),
            "wan_psnr_vs_src_db": round(wan_psnr_vs_src, 3),
            "turbo_psnr_vs_wan_db": round(turbo_psnr_vs_wan, 3),
            "turbo_cosine_vs_wan": round(turbo_cos_vs_wan, 6),
        },
        "audio_vae": {
            "input_pcm_shape": list(src_pcm.shape),
            "latent_shape": list(aud_lat.shape),
            "decoded_pcm_shape": list(dec_pcm.shape),
            "latent_finite": aud_lat_finite,
            "latent_nonzero": aud_lat_nonzero,
            "decoded_finite": dec_pcm_finite,
            "decoded_nonzero": dec_pcm_nonzero,
            "ear_encode_ms": round(ear_enc_ms, 2),
            "ear_decode_ms": round(ear_dec_ms, 2),
            "src_rms": round(aud_rms_src, 5),
            "dec_rms": round(aud_rms_dec, 5),
            "spectral_magnitude_cosine": round(aud_spec_cos, 6),
        },
        "mp4_mux": {
            "direct_mp4_path": str(direct_mp4),
            "direct_mp4_bytes": mp4_bytes,
            "ffprobe_streams": probe_direct.get("streams", []),
            "ffprobe_format": probe_direct.get("format", {}),
        },
        "m2cp_bridge": bridge_info,
        "all_pass": all_pass,
    }
    txt = json.dumps(report, indent=2)
    print(txt)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(txt + "\n", encoding="utf-8")
    return 0 if all_pass else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Real SM120 GPU smoke for MAGI-2 VAEs and M2CP bridge")
    ap.add_argument("--wan-vae", type=Path, required=True)
    ap.add_argument("--turbo-vae-dir", type=Path, required=True)
    ap.add_argument("--ear-vae-dir", type=Path, required=True)
    ap.add_argument("--audio-stats", type=Path, required=True)
    ap.add_argument("--qwen-dir", type=Path, default=None)
    ap.add_argument("--rust-cli", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    sys.exit(
        run_smoke(
            wan_vae_path=args.wan_vae,
            turbo_vae_dir=args.turbo_vae_dir,
            ear_vae_dir=args.ear_vae_dir,
            audio_stats_path=args.audio_stats,
            qwen_dir=args.qwen_dir,
            rust_cli=args.rust_cli,
            device=args.device,
            out_dir=args.out_dir,
            out_json=args.out_json,
        )
    )


if __name__ == "__main__":
    main()
