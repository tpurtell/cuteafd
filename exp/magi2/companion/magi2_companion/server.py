"""Standalone `magi2-companion` IPC server (`M2CP` v1 over UNIX domain socket or TCP).

Supports Spark 0/1 permanent residency (zero RTX VRAM tax) as well as `--mock-backend` for
fast end-to-end Rust (`cuteafd-magi2`) <-> Python (`magi2-companion`) IPC verification on CPU.
"""

from __future__ import annotations

import argparse
import os
import socket
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

from .prompt_builder import (
    ReferenceMediaSlot,
    build_magi2_prompt,
    rebuild_input_ids_without_newline_merge,
)
from .protocol import (
    KIND_DECODE,
    KIND_ENCODE,
    KIND_ERROR,
    KIND_PING,
    KIND_REPLY_FLAG,
    KIND_SHUTDOWN,
    decode_frame,
    encode_frame,
)
from .qwen35_loader import QWEN35_HIDDEN_DIM, PrunedQwen35Encoder
from .vaes import (
    AUDIO_LATENT_DIM,
    VIDEO_LATENT_DIM,
    Magi2VaeBundle,
    mux_rgb_and_pcm_to_mp4,
)


def _compute_latent_geometry(
    width: int, height: int, fps: float, seconds: float
) -> Tuple[int, int, int, int, int]:
    tail = 1 if abs(fps - 25.0) < 1e-6 else 0
    snapped = int(round(seconds * fps))
    latent_t = 1 if snapped <= 1 + tail else ((snapped - 1 - tail) + 3) // 4 + 1
    decoded_frames = 1 + 4 * (latent_t - 1)
    output_frames = decoded_frames + tail
    clip_sec = output_frames / fps
    audio_len = max(1, int(np.ceil(clip_sec * 44_100.0 / 1024.0)))
    return latent_t, height // 16, width // 16, audio_len, output_frames


class CompanionWorker:
    def __init__(
        self,
        qwen_dir: Optional[Path] = None,
        wan_vae_path: Optional[Path] = None,
        turbo_vae_dir: Optional[Path] = None,
        ear_vae_dir: Optional[Path] = None,
        audio_stats_path: Optional[Path] = None,
        device: str = "cuda:0",
        mock_backend: bool = False,
    ) -> None:
        self.mock_backend = mock_backend
        self.device = device
        self.qwen = (
            PrunedQwen35Encoder(qwen_dir, device=device)
            if (qwen_dir is not None and not mock_backend)
            else None
        )
        self.vaes = Magi2VaeBundle(
            wan_vae_path=wan_vae_path,
            turbo_vae_dir=turbo_vae_dir,
            ear_vae_dir=ear_vae_dir,
            audio_stats_path=audio_stats_path,
            device=device,
            mock=mock_backend,
        )

    def load(self) -> None:
        self.vaes.load()
        if self.qwen is not None:
            self.qwen.load()

    def handle_request(
        self, kind: int, meta: Dict[str, Any], payload: bytes
    ) -> Tuple[int, Dict[str, Any], bytes, bool]:
        if kind == KIND_PING:
            return (
                KIND_PING | KIND_REPLY_FLAG,
                {"status": "ok", "mock": self.mock_backend, "device": self.device},
                b"",
                False,
            )
        if kind == KIND_SHUTDOWN:
            return (KIND_SHUTDOWN | KIND_REPLY_FLAG, {"status": "shutting_down"}, b"", True)
        if kind == KIND_ENCODE:
            return self._handle_encode(meta)
        if kind == KIND_DECODE:
            return self._handle_decode(meta, payload)
        return (KIND_ERROR, {"error": f"unsupported M2CP kind {kind}"}, b"", False)

    def _handle_encode(self, meta: Dict[str, Any]) -> Tuple[int, Dict[str, Any], bytes, bool]:
        prompt = str(meta["prompt"])
        width = int(meta["width"])
        height = int(meta["height"])
        fps = float(meta["fps"])
        seconds = float(meta["seconds"])
        has_ff = bool(meta.get("first_frame_path"))

        slots = []
        idx = 1
        for _ in meta.get("ref_image_paths", []):
            slots.append(ReferenceMediaSlot(idx, "image"))
            idx += 1
        for _ in meta.get("ref_video_paths", []):
            slots.append(ReferenceMediaSlot(idx, "video"))
            idx += 1
        for _ in meta.get("ref_audio_paths", []):
            slots.append(ReferenceMediaSlot(idx, "audio"))
            idx += 1
        built = build_magi2_prompt(prompt, ref_slots=slots, has_first_frame=has_ff)

        lt, lh, lw, a_len, _ = _compute_latent_geometry(width, height, fps, seconds)

        if self.mock_backend:
            tok_count = max(4, min(64, len(built.user_prompt.split()) + 2))
            rng = np.random.default_rng(abs(hash(built.full_text)) % (2**32))
            txt_embeds = rng.standard_normal((tok_count, QWEN35_HIDDEN_DIM)).astype("<f4")
            sections = [txt_embeds.tobytes()]
            has_edit_v = bool(meta.get("source_video_path"))
            has_edit_a = bool(meta.get("source_audio_path"))
            if has_ff or has_edit_v or has_edit_a:
                ff_bytes = (
                    rng.standard_normal((lh * lw * VIDEO_LATENT_DIM,)).astype("<f4").tobytes()
                    if has_ff
                    else b""
                )
                ev_bytes = (
                    rng.standard_normal((lt * lh * lw * VIDEO_LATENT_DIM,)).astype("<f4").tobytes()
                    if has_edit_v
                    else b""
                )
                ea_bytes = (
                    rng.standard_normal((a_len * AUDIO_LATENT_DIM,)).astype("<f4").tobytes()
                    if has_edit_a
                    else b""
                )
                sections.extend([ff_bytes, ev_bytes, b"", ea_bytes, b""])
            blob = b"".join(sections)
            rep = {
                "text_tokens": tok_count,
                "text_dim": QWEN35_HIDDEN_DIM,
                "has_first_frame": has_ff,
                "has_edit_video": has_edit_v,
                "has_edit_audio": has_edit_a,
                "video_latent_shape": [VIDEO_LATENT_DIM, lt, lh, lw],
                "audio_latent_shape": [a_len, AUDIO_LATENT_DIM],
                "section_byte_lengths": [len(s) for s in sections],
            }
            return (KIND_ENCODE | KIND_REPLY_FLAG, rep, blob, False)

        if self.qwen is None:
            raise RuntimeError(
                "live GPU Qwen3.5+VAE encode requires loaded checkpoints (--qwen-dir)"
            )
        rebuilt = rebuild_input_ids_without_newline_merge(
            built, lambda s: self.qwen.tokenizer.encode(s, add_special_tokens=False)
        )
        try:
            feats = self.qwen.encode_suffix_l61(
                rebuilt.input_ids, rebuilt.prompt_start, pin_cudnn_sdpa=True
            )
        except RuntimeError:
            feats = self.qwen.encode_suffix_l61(
                rebuilt.input_ids, rebuilt.prompt_start, pin_cudnn_sdpa=False
            )
        txt_embeds = np.ascontiguousarray(feats.float().cpu().numpy(), dtype="<f4")
        if not np.isfinite(txt_embeds).all():
            raise RuntimeError("Qwen3.5 layer-61 suffix features contain non-finite values")
        txt_rms = float(np.sqrt(np.mean(np.square(txt_embeds, dtype=np.float64))))
        print(
            f"[magi2-companion] encoded prompt: total_ids={len(rebuilt.input_ids)} "
            f"prompt_start={rebuilt.prompt_start} suffix_shape={txt_embeds.shape} "
            f"rms={txt_rms:.4f}",
            flush=True,
        )
        txt_bytes = txt_embeds.tobytes()
        rep = {
            "text_tokens": int(txt_embeds.shape[0]),
            "text_dim": int(txt_embeds.shape[1]),
            "has_first_frame": has_ff,
            "has_edit_video": bool(meta.get("source_video_path")),
            "has_edit_audio": bool(meta.get("source_audio_path")),
            "video_latent_shape": [VIDEO_LATENT_DIM, lt, lh, lw],
            "audio_latent_shape": [a_len, AUDIO_LATENT_DIM],
            "section_byte_lengths": [len(txt_bytes)],
        }
        return (KIND_ENCODE | KIND_REPLY_FLAG, rep, txt_bytes, False)

    def _handle_decode(
        self, meta: Dict[str, Any], payload: bytes
    ) -> Tuple[int, Dict[str, Any], bytes, bool]:
        out_path = Path(meta["output_mp4_path"])
        width = int(meta["width"])
        height = int(meta["height"])
        fps = float(meta["fps"])
        v_shape = tuple(int(x) for x in meta["video_latent_shape"])
        a_shape = tuple(int(x) for x in meta["audio_latent_shape"])
        v_bytes = int(meta["video_bytes"])
        a_bytes = int(meta["audio_bytes"])

        if len(payload) != v_bytes + a_bytes:
            return (
                KIND_ERROR,
                {"error": f"decode payload len {len(payload)} != {v_bytes + a_bytes}"},
                b"",
                False,
            )

        vid_lat = np.frombuffer(payload[:v_bytes], dtype="<f4").reshape(v_shape)
        aud_lat = np.frombuffer(payload[v_bytes:], dtype="<f4").reshape(a_shape)

        if self.mock_backend:
            frames = self.vaes.decode_video_latents_mock(vid_lat, width, height, fps)
            pcm = self.vaes.decode_audio_latents_mock(aud_lat)
            decoded_frames = 1 + 4 * max(0, v_shape[1] - 1)
            output_frames = int(frames.shape[0])
            # Write minimal valid ISO-BMFF MP4 (`ftyp` + `mdat`) if ffmpeg isn't present
            try:
                written = mux_rgb_and_pcm_to_mp4(frames, pcm, fps, out_path)
            except RuntimeError:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                sample = frames.tobytes()[:256]
                ftyp = (24).to_bytes(4, "big") + b"ftypisom\x00\x00\x02\x00isommp41"
                mdat = (8 + len(sample)).to_bytes(4, "big") + b"mdat" + sample
                raw = ftyp + mdat
                out_path.write_bytes(raw)
                written = len(raw)
            rep = {
                "output_mp4_path": str(out_path),
                "decoded_frames": decoded_frames,
                "output_frames": output_frames,
                "duration_s": output_frames / fps,
                "bytes_written": int(written),
            }
            return (KIND_DECODE | KIND_REPLY_FLAG, rep, b"", False)

        if self.vaes.turbo_vaed is not None:
            frames = self.vaes.decode_video_turbo(vid_lat, fps)
        elif self.vaes.wan_vae is not None:
            frames = self.vaes.decode_video_wan(vid_lat, fps)
        else:
            raise RuntimeError("live GPU decode requires --turbo-vae-dir or --wan-vae")
        if self.vaes.ear_vae is not None:
            pcm = self.vaes.decode_audio(aud_lat)
        else:
            raise RuntimeError("live GPU decode requires --ear-vae-dir and --audio-stats")

        decoded_frames = 1 + 4 * max(0, v_shape[1] - 1)
        output_frames = int(frames.shape[0])
        pcm_rms = float(np.sqrt(np.mean(np.square(pcm, dtype=np.float64))))
        pcm_peak = float(np.max(np.abs(pcm)))
        print(
            f"[magi2-companion] decoded video={frames.shape} rgb_mean={frames.mean():.2f} "
            f"rgb_std={frames.std():.2f} | audio={pcm.shape} rms={pcm_rms:.5f} peak={pcm_peak:.5f} "
            f"-> {out_path}",
            flush=True,
        )
        written = mux_rgb_and_pcm_to_mp4(frames, pcm, fps, out_path)
        rep = {
            "output_mp4_path": str(out_path),
            "decoded_frames": decoded_frames,
            "output_frames": output_frames,
            "duration_s": output_frames / fps,
            "bytes_written": int(written),
        }
        return (KIND_DECODE | KIND_REPLY_FLAG, rep, b"", False)


def serve_forever(
    worker: CompanionWorker,
    unix_socket: Optional[str] = None,
    tcp_host: str = "127.0.0.1",
    tcp_port: int = 7799,
) -> None:
    if unix_socket:
        if os.path.exists(unix_socket):
            os.unlink(unix_socket)
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(unix_socket)
    else:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((tcp_host, tcp_port))
    srv.listen(8)

    try:
        while True:
            conn, _ = srv.accept()
            with conn:
                try:
                    kind, meta, payload = decode_frame(conn)
                    rep_kind, rep_meta, rep_payload, stop = worker.handle_request(
                        kind, meta, payload
                    )
                except Exception as exc:  # noqa: BLE001
                    rep_kind, rep_meta, rep_payload, stop = (
                        KIND_ERROR,
                        {"error": str(exc)},
                        b"",
                        False,
                    )
                conn.sendall(encode_frame(rep_kind, rep_meta, rep_payload))
                if stop:
                    break
    finally:
        srv.close()
        if unix_socket and os.path.exists(unix_socket):
            os.unlink(unix_socket)


def main() -> None:
    ap = argparse.ArgumentParser(description="MAGI-2 isolated companion worker (M2CP v1 IPC)")
    ap.add_argument("--socket", help="UNIX domain socket path (preferred for local IPC)")
    ap.add_argument("--host", default="127.0.0.1", help="TCP bind host (Spark 0/1 remote IPC)")
    ap.add_argument("--port", type=int, default=7799, help="TCP bind port")
    ap.add_argument("--qwen-dir", type=Path)
    ap.add_argument("--wan-vae", type=Path)
    ap.add_argument("--turbo-vae-dir", type=Path)
    ap.add_argument("--ear-vae-dir", type=Path)
    ap.add_argument("--audio-stats", type=Path)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mock-backend", action="store_true")
    args = ap.parse_args()

    worker = CompanionWorker(
        qwen_dir=args.qwen_dir,
        wan_vae_path=args.wan_vae,
        turbo_vae_dir=args.turbo_vae_dir,
        ear_vae_dir=args.ear_vae_dir,
        audio_stats_path=args.audio_stats,
        device=args.device,
        mock_backend=args.mock_backend,
    )
    worker.load()
    serve_forever(worker, unix_socket=args.socket, tcp_host=args.host, tcp_port=args.port)


if __name__ == "__main__":
    main()
