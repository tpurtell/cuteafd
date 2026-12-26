#!/usr/bin/env python3
"""Standalone GPU Oracle, Memory-Safety (compute-sanitizer + VMM PROT_NONE Guard Pages),
Multi-Rate WER, and Hallucination Qualification Harness for `#1292` PR 1 (`Qwen/Qwen3-ASR-0.6B`).

Run ONLY via `peerswarm job run` + `peerswarm resource exec` on a granted RTX GPU (`raptor`/`maxq`).

Modes:
  --mode oracle       Standalone Torch AuT + Qwen3-0.6B decoder oracle (strict IEEE-754 FP32
                      and Torch BF16 with explicit 104-token block-diagonal AuT window
                      attention), across T=1,99,100,101,799,800,801,3000,6000,30000,
                      multi-chunk 60 s & 300 s decoder prefill/rollout, page-table bounds
                      checks, and all-4-row bitwise decode_batch_1 == decode_batch_4.
  --mode stage-qk     Compare eager and captured decode against direct GQA and
                      time eager C1 (no checkpoint needed).
  --mode guard-pages  Unmapped CUDA VMM PROT_NONE guard-page checks for the four shared
                      standalone ASR CUDA kernels (qknorm_neox_rope_kv_store_bf16,
                      gqa_bf16_paged, silu_mul_split_bf16, argmax_f32) across odd/tail
                      shapes, staged decode GQA at 1024 and 12288 tokens,
                      and big-pid (> 2^31 / page_stride) 64-bit KV addressing test.
                      Owner-internal kernels (audio STFT/Mel/CNN/AuT and decoder embed/
                      inject/RMSNorm/LM-head) are verified via `compute-sanitizer --tool
                      memcheck` on `--mode oracle` owner runs.
  --mode wer          Multi-rate (8, 24, 44.1, 48 kHz) LibriSpeech/FLEURS WER gate
                      (<= +0.1 WER pts vs official QwenLM/Qwen3-ASR) + silence/noise/music
                      hallucination & truncation checks (auto + forced English).
  --mode all          Runs guard-pages, untimed stage-qk parity, oracle, and
                      (if --audio-manifest is provided) wer.
"""
from __future__ import annotations

import argparse
import ctypes
import io
import json
import math
import os
import struct
import sys
import wave
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np


def _load_wav_stdlib_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    """Load PCM (8/16/24/32-bit) or IEEE float (32/64-bit) WAV to mono float32 using stdlib + numpy."""
    raw = path.read_bytes()
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Not a RIFF/WAVE file: {path}")
    pos = 12
    fmt_tag: int | None = None
    channels = 0
    sample_rate = 0
    bits_per_sample = 0
    data_bytes: bytes | None = None
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        clen = struct.unpack_from("<I", raw, pos + 4)[0]
        body_start = pos + 8
        body_end = min(len(raw), body_start + clen)
        if cid == b"fmt " and clen >= 16:
            fmt_tag, channels, sample_rate, _br, _ba, bits_per_sample = struct.unpack_from(
                "<HHIIHH", raw, body_start
            )
            if fmt_tag == 0xFFFE and clen >= 40:
                sub_tag = struct.unpack_from("<H", raw, body_start + 24)[0]
                fmt_tag = sub_tag
        elif cid == b"data":
            data_bytes = raw[body_start:body_end]
        pos = body_start + clen + (clen & 1)
    if fmt_tag is None or data_bytes is None or channels <= 0 or sample_rate <= 0:
        raise ValueError(f"Incomplete WAV chunks in {path}")

    if fmt_tag == 1:
        # Use stdlib wave validation for standard PCM when possible, then decode cleanly.
        with wave.open(str(path), "rb") as wf:
            assert wf.getframerate() == sample_rate and wf.getnchannels() == channels
            frames = wf.readframes(wf.getnframes())
            sw = wf.getsampwidth()
        if sw == 1:
            pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif sw == 2:
            pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 3:
            b = np.frombuffer(frames, dtype=np.uint8).reshape(-1, 3)
            vals = (
                b[:, 0].astype(np.int32)
                | (b[:, 1].astype(np.int32) << 8)
                | (b[:, 2].astype(np.int32) << 16)
            )
            vals = np.where((vals & 0x800000) != 0, vals - 0x1000000, vals)
            pcm = vals.astype(np.float32) / 8388608.0
        elif sw == 4:
            pcm = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported PCM sample width {sw} in {path}")
    elif fmt_tag == 3:
        if bits_per_sample == 32:
            pcm = np.frombuffer(data_bytes, dtype="<f4").astype(np.float32, copy=True)
        elif bits_per_sample == 64:
            pcm = np.frombuffer(data_bytes, dtype="<f8").astype(np.float32)
        else:
            raise ValueError(f"Unsupported IEEE float bit depth {bits_per_sample} in {path}")
    else:
        raise ValueError(f"Unsupported WAV format tag {fmt_tag:#x} in {path}")

    if channels > 1:
        n_frames = pcm.size // channels
        pcm = pcm[: n_frames * channels].reshape(n_frames, channels).mean(axis=1, dtype=np.float32)
    return np.ascontiguousarray(pcm, dtype=np.float32), sample_rate


def _load_audio_mono_f32(path: Path) -> tuple[np.ndarray, int]:
    """Load WAV via stdlib+numpy (zero external deps); fall back to soundfile only for non-WAV."""
    if path.suffix.lower() == ".wav":
        return _load_wav_stdlib_mono_f32(path)
    try:
        import soundfile as sf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Non-WAV audio {path} requires optional `soundfile`; pass a .wav file inside minimal containers"
        ) from exc
    wav_np, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if wav_np.ndim > 1:
        wav_np = wav_np.mean(axis=-1).astype(np.float32)
    return np.ascontiguousarray(wav_np, dtype=np.float32), int(sr)


def _encode_wav_float32_stdlib(samples: np.ndarray, sr: int) -> bytes:
    """Encode mono float32 samples into an IEEE float32 RIFF/WAVE payload using stdlib+numpy."""
    pcm = np.ascontiguousarray(samples, dtype="<f4")
    data = pcm.tobytes()
    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", 36 + len(data)))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<IHHIIHH", 16, 3, 1, sr, sr * 4, 4, 32))
    buf.write(b"data")
    buf.write(struct.pack("<I", len(data)))
    buf.write(data)
    return buf.getvalue()


def _resample_mono_f32(pcm: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample mono float32 audio using optional librosa/scipy or pure-numpy windowed-sinc."""
    if orig_sr == target_sr or pcm.size == 0:
        return np.ascontiguousarray(pcm, dtype=np.float32)
    try:
        import librosa  # type: ignore[import-not-found]
        return np.ascontiguousarray(librosa.resample(pcm, orig_sr=orig_sr, target_sr=target_sr), dtype=np.float32)
    except ImportError:
        pass
    try:
        from scipy.signal import resample_poly  # type: ignore[import-not-found]
        g = math.gcd(orig_sr, target_sr)
        return np.ascontiguousarray(resample_poly(pcm, target_sr // g, orig_sr // g), dtype=np.float32)
    except ImportError:
        pass

    # Pure-numpy band-limited Hann-windowed sinc resampler (zero external dependencies).
    ratio = float(target_sr) / float(orig_sr)
    out_len = max(1, int(round(pcm.size * ratio)))
    cutoff = min(1.0, ratio)
    half_width = int(math.ceil(16.0 / cutoff))
    src_pos = np.arange(out_len, dtype=np.float64) / ratio
    center = np.floor(src_pos).astype(np.int64)
    offsets = np.arange(-half_width, half_width + 1, dtype=np.int64)
    out = np.empty(out_len, dtype=np.float32)
    block = 8192
    for start in range(0, out_len, block):
        end = min(out_len, start + block)
        idx = center[start:end, None] + offsets[None, :]
        dt = src_pos[start:end, None] - idx.astype(np.float64)
        valid = (idx >= 0) & (idx < pcm.size)
        safe_idx = np.clip(idx, 0, pcm.size - 1)
        win = np.where(np.abs(dt) <= half_width, 0.5 * (1.0 + np.cos(math.pi * dt / half_width)), 0.0)
        kernel = cutoff * np.sinc(cutoff * dt) * win * valid
        denom = kernel.sum(axis=1)
        num = (pcm[safe_idx].astype(np.float64) * kernel).sum(axis=1)
        out[start:end] = np.where(denom > 1e-12, num / denom, 0.0).astype(np.float32)
    return out


def _slaney_mel_filterbank_f64() -> np.ndarray:
    """Exact HuggingFace WhisperFeatureExtractor Slaney mel filterbank [128, 201]."""
    def hz_to_mel(f: float) -> float:
        if f >= 1000.0:
            return 15.0 + math.log(f / 1000.0) * (27.0 / math.log(6.4))
        return 3.0 * f / 200.0

    def mel_to_hz(m: float) -> float:
        if m >= 15.0:
            return 1000.0 * math.exp((math.log(6.4) / 27.0) * (m - 15.0))
        return 200.0 * m / 3.0

    m_min, m_max = hz_to_mel(0.0), hz_to_mel(8000.0)
    f_pts = [mel_to_hz(m_min + (m_max - m_min) * i / 129.0) for i in range(130)]
    fft_freqs = np.linspace(0.0, 8000.0, 201, dtype=np.float64)
    fb = np.zeros((128, 201), dtype=np.float64)
    for m in range(128):
        fl, fc, fr = f_pts[m], f_pts[m + 1], f_pts[m + 2]
        down = (fft_freqs - fl) / (fc - fl)
        up = (fr - fft_freqs) / (fr - fc)
        fb[m] = np.maximum(0.0, np.minimum(down, up)) * (2.0 / (fr - fl))
    return fb


def _cosine_f64(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity strictly in float64 to avoid float32 dot/norm rounding noise."""
    a64 = np.ascontiguousarray(a, dtype=np.float64).ravel()
    b64 = np.ascontiguousarray(b, dtype=np.float64).ravel()
    denom = float(np.linalg.norm(a64) * np.linalg.norm(b64))
    if denom == 0.0:
        return 1.0 if float(np.max(np.abs(a64 - b64))) == 0.0 else 0.0
    return float(np.dot(a64, b64) / denom)


def _format_top_mismatches(native: np.ndarray, oracle: np.ndarray, axis_names: tuple[str, str], k: int = 3) -> str:
    diff = np.abs(native.astype(np.float64) - oracle.astype(np.float64))
    flat_idx = np.argsort(diff.ravel())[::-1][:k]
    parts = []
    for fi in flat_idx:
        coord = np.unravel_index(int(fi), diff.shape)
        parts.append(
            f"({axis_names[0]}={coord[0]},{axis_names[1]}={coord[1]}: "
            f"nat={float(native[coord]):.6g} ref={float(oracle[coord]):.6g} diff={float(diff[coord]):.3e})"
        )
    return "; ".join(parts)


def _gpt2_unicode_to_byte() -> dict[str, int]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _gpt2_unicode_to_byte()


def _decode_qwen2_tokens(ids: list[int], id_to_tok: dict[int, str], special_ids: set[int] | None = None) -> str:
    """Decode Qwen2/Qwen3 ByteLevel BPE token IDs cleanly to UTF-8 (English, Chinese, etc.)."""
    special = special_ids if special_ids is not None else set(range(151643, 151705))
    out_parts: list[str] = []
    byte_buf = bytearray()

    def flush() -> None:
        if byte_buf:
            out_parts.append(byte_buf.decode("utf-8", errors="replace"))
            byte_buf.clear()

    for tid in ids:
        tok = id_to_tok.get(tid)
        if tok is None:
            flush()
            out_parts.append(f"<{tid}>")
        elif tid in special:
            flush()
            out_parts.append(tok)
        else:
            for ch in tok:
                b = _GPT2_U2B.get(ch)
                if b is not None:
                    byte_buf.append(b)
                else:
                    flush()
                    out_parts.append(ch)
    flush()
    return "".join(out_parts)


def _extract_asr_text(raw: str) -> str:
    for eos in ("<|im_end|>", "<|endoftext|>"):
        if eos in raw:
            raw = raw.split(eos, 1)[0]
    if "<asr_text>" in raw:
        return raw.split("<asr_text>", 1)[1].strip()
    return raw.strip()


def _load_id_to_token(snapshot: Path) -> dict[int, str]:
    """Pure-stdlib token ID -> display string map from vocab.json + tokenizer_config.json."""
    id_to_tok: dict[int, str] = {}
    vocab_path = snapshot / "vocab.json"
    if vocab_path.is_file():
        vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
        for tok, idx in vocab.items():
            id_to_tok[int(idx)] = tok
    cfg_path = snapshot / "tokenizer_config.json"
    if cfg_path.is_file():
        tcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for idx_str, meta in tcfg.get("added_tokens_decoder", {}).items():
            if isinstance(meta, dict) and "content" in meta:
                id_to_tok[int(idx_str)] = str(meta["content"])
    return id_to_tok


def _whisper_log_mel_oracle(pcm_16k: np.ndarray, hf_fe: Any | None = None) -> np.ndarray:
    """Compute WhisperFeatureExtractor 128-bin log-mel [128, T] using HF if available,
    otherwise an independent PyTorch torch.stft + Slaney filterbank oracle."""
    if hf_fe is not None:
        return hf_fe(pcm_16k, sampling_rate=16000, padding=False, truncation=False, return_tensors="pt")["input_features"][0].numpy()
    import torch

    wav_t = torch.from_numpy(np.ascontiguousarray(pcm_16k, dtype=np.float32))
    window = torch.hann_window(400, periodic=True, dtype=torch.float32)
    stft = torch.stft(wav_t, n_fft=400, hop_length=160, window=window, center=True, pad_mode="reflect", return_complex=True)
    magnitudes = stft[..., :-1].abs().pow(2)  # [201, T]
    fb = torch.from_numpy(_slaney_mel_filterbank_f64().astype(np.float32))  # [128, 201]
    mel = fb @ magnitudes
    log_spec = torch.clamp(mel, min=1e-10).log10()
    log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec.numpy()


# --- Exact C ABI Struct Mirrors (cuteafd_qwen3_asr.h & cuteafd_qwen3_asr_decoder.h) ---

AUT_LAYERS = 18
DEC_LAYERS = 28
DEC_HIDDEN = 1024
DEC_INTERMEDIATE = 3072
DEC_Q_HEADS = 16
DEC_KV_HEADS = 8
DEC_HEAD_DIM = 128
DEC_VOCAB = 151936
DEC_PAGE_SIZE = 64
MAX_SAMPLES_300S = 4_800_000


def align256(n: int) -> int:
    return (n + 255) & ~255


def cnn_tail_out(r: int) -> int:
    if r <= 0:
        return 0
    a = (r + 1) // 2
    b = (a + 1) // 2
    return (b + 1) // 2


def output_tokens_for_mel_frames(t: int) -> int:
    return (t // 100) * 13 + cnn_tail_out(t % 100)


class MediaTags(ctypes.Structure):
    _fields_ = [
        ("weight_kind", ctypes.c_uint32),
        ("weight_owner", ctypes.c_char_p),
        ("workspace_kind", ctypes.c_uint32),
        ("workspace_owner", ctypes.c_char_p),
    ]


class AutLayer(ctypes.Structure):
    _fields_ = [
        ("self_attn_ln_w", ctypes.c_uint64), ("self_attn_ln_b", ctypes.c_uint64),
        ("q_w", ctypes.c_uint64), ("q_b", ctypes.c_uint64),
        ("k_w", ctypes.c_uint64), ("k_b", ctypes.c_uint64),
        ("v_w", ctypes.c_uint64), ("v_b", ctypes.c_uint64),
        ("o_w", ctypes.c_uint64), ("o_b", ctypes.c_uint64),
        ("final_ln_w", ctypes.c_uint64), ("final_ln_b", ctypes.c_uint64),
        ("fc1_w", ctypes.c_uint64), ("fc1_b", ctypes.c_uint64),
        ("fc2_w", ctypes.c_uint64), ("fc2_b", ctypes.c_uint64),
    ]


class AudioSpec(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("max_samples", ctypes.c_uint32),
        ("weight_bytes", ctypes.c_uint64),
        ("conv2d1_w", ctypes.c_uint64), ("conv2d1_b", ctypes.c_uint64),
        ("conv2d2_w", ctypes.c_uint64), ("conv2d2_b", ctypes.c_uint64),
        ("conv2d3_w", ctypes.c_uint64), ("conv2d3_b", ctypes.c_uint64),
        ("conv_out_w", ctypes.c_uint64),
        ("layers", AutLayer * AUT_LAYERS),
        ("ln_post_w", ctypes.c_uint64), ("ln_post_b", ctypes.c_uint64),
        ("proj1_w", ctypes.c_uint64), ("proj1_b", ctypes.c_uint64),
        ("proj2_w", ctypes.c_uint64), ("proj2_b", ctypes.c_uint64),
    ]


class AudioLedger(ctypes.Structure):
    _fields_ = [
        ("weights", ctypes.c_uint64),
        ("persistent_scratch", ctypes.c_uint64),
        ("stage_a_bytes", ctypes.c_uint64),
        ("stage_b_bytes", ctypes.c_uint64),
        ("stage_c_bytes", ctypes.c_uint64),
        ("aliased_slab_bytes", ctypes.c_uint64),
        ("blas_workspace", ctypes.c_uint64),
        ("fft_workspace", ctypes.c_uint64),
        ("workspace_total", ctypes.c_uint64),
        ("device_allocations", ctypes.c_uint64),
        ("encodes", ctypes.c_uint64),
    ]


class DecLayer(ctypes.Structure):
    _fields_ = [
        ("input_ln_w", ctypes.c_uint64),
        ("post_ln_w", ctypes.c_uint64),
        ("q_norm_w", ctypes.c_uint64),
        ("k_norm_w", ctypes.c_uint64),
        ("q_w", ctypes.c_uint64),
        ("k_w", ctypes.c_uint64),
        ("v_w", ctypes.c_uint64),
        ("o_w", ctypes.c_uint64),
        ("gate_w", ctypes.c_uint64),
        ("up_w", ctypes.c_uint64),
        ("down_w", ctypes.c_uint64),
    ]


class DecoderSpec(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("pool_tokens", ctypes.c_uint32),
        ("tied_lm_head", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("rms_eps", ctypes.c_float),
        ("rope_theta", ctypes.c_float),
        ("weight_bytes", ctypes.c_uint64),
        ("embed_tokens_w", ctypes.c_uint64),
        ("lm_head_w", ctypes.c_uint64),
        ("final_norm_w", ctypes.c_uint64),
        ("layers", DecLayer * DEC_LAYERS),
    ]


class DecoderLedger(ctypes.Structure):
    _fields_ = [
        ("weights", ctypes.c_uint64),
        ("kv", ctypes.c_uint64),
        ("scratch", ctypes.c_uint64),
        ("blas_workspace", ctypes.c_uint64),
        ("workspace_total", ctypes.c_uint64),
        ("device_allocations", ctypes.c_uint64),
    ]


class DecoderTags(ctypes.Structure):
    _fields_ = [
        ("weight_kind", ctypes.c_uint32), ("weight_owner", ctypes.c_char_p),
        ("kv_kind", ctypes.c_uint32), ("kv_owner", ctypes.c_char_p),
        ("workspace_kind", ctypes.c_uint32), ("workspace_owner", ctypes.c_char_p),
    ]


AUDIO_OBSERVER_CB = ctypes.CFUNCTYPE(
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_void_p,
    ctypes.c_int32,
    ctypes.c_int32,
    ctypes.c_int32,
)


def load_safetensors_raw(snapshot: Path) -> tuple[dict[str, dict[str, Any]], int, Path]:
    path = snapshot / "model.safetensors"
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}, 8 + hdr_len, path


def pack_checkpoint_arenas(
    snapshot: Path, pool_tokens: int = 8192
) -> tuple[AudioSpec, bytearray, DecoderSpec, bytearray, bool]:
    cfg = json.loads((snapshot / "config.json").read_text())
    xc = cfg["thinker_config"]["text_config"]
    hdr, data_start, st_path = load_safetensors_raw(snapshot)

    with open(st_path, "rb") as f:
        def read_tensor(name: str, expected_bytes: int) -> bytes:
            meta = hdr[name]
            assert meta["dtype"] == "BF16", f"{name}: dtype={meta['dtype']}"
            off0, off1 = meta["data_offsets"]
            assert off1 - off0 == expected_bytes, f"{name}: len={off1-off0} != {expected_bytes}"
            f.seek(data_start + off0)
            return f.read(expected_bytes)

        # 1. Audio spec & arena
        aspec = AudioSpec()
        aspec.abi_version = 1
        aspec.max_samples = MAX_SAMPLES_300S
        cur = 0
        audio_items: list[tuple[int, str, int]] = []

        def take_a(name: str, nbytes: int) -> int:
            nonlocal cur
            off = cur
            audio_items.append((off, name, nbytes))
            cur += align256(nbytes)
            return off

        aspec.conv2d1_w = take_a("thinker.audio_tower.conv2d1.weight", 480 * 9 * 2)
        aspec.conv2d1_b = take_a("thinker.audio_tower.conv2d1.bias", 480 * 2)
        aspec.conv2d2_w = take_a("thinker.audio_tower.conv2d2.weight", 480 * 480 * 9 * 2)
        aspec.conv2d2_b = take_a("thinker.audio_tower.conv2d2.bias", 480 * 2)
        aspec.conv2d3_w = take_a("thinker.audio_tower.conv2d3.weight", 480 * 480 * 9 * 2)
        aspec.conv2d3_b = take_a("thinker.audio_tower.conv2d3.bias", 480 * 2)
        aspec.conv_out_w = take_a("thinker.audio_tower.conv_out.weight", 896 * 7680 * 2)
        for i in range(AUT_LAYERS):
            p = f"thinker.audio_tower.layers.{i}"
            L = aspec.layers[i]
            L.self_attn_ln_w = take_a(f"{p}.self_attn_layer_norm.weight", 896 * 2)
            L.self_attn_ln_b = take_a(f"{p}.self_attn_layer_norm.bias", 896 * 2)
            L.q_w = take_a(f"{p}.self_attn.q_proj.weight", 896 * 896 * 2)
            L.q_b = take_a(f"{p}.self_attn.q_proj.bias", 896 * 2)
            L.k_w = take_a(f"{p}.self_attn.k_proj.weight", 896 * 896 * 2)
            L.k_b = take_a(f"{p}.self_attn.k_proj.bias", 896 * 2)
            L.v_w = take_a(f"{p}.self_attn.v_proj.weight", 896 * 896 * 2)
            L.v_b = take_a(f"{p}.self_attn.v_proj.bias", 896 * 2)
            L.o_w = take_a(f"{p}.self_attn.out_proj.weight", 896 * 896 * 2)
            L.o_b = take_a(f"{p}.self_attn.out_proj.bias", 896 * 2)
            L.final_ln_w = take_a(f"{p}.final_layer_norm.weight", 896 * 2)
            L.final_ln_b = take_a(f"{p}.final_layer_norm.bias", 896 * 2)
            L.fc1_w = take_a(f"{p}.fc1.weight", 3584 * 896 * 2)
            L.fc1_b = take_a(f"{p}.fc1.bias", 3584 * 2)
            L.fc2_w = take_a(f"{p}.fc2.weight", 896 * 3584 * 2)
            L.fc2_b = take_a(f"{p}.fc2.bias", 896 * 2)
        aspec.ln_post_w = take_a("thinker.audio_tower.ln_post.weight", 896 * 2)
        aspec.ln_post_b = take_a("thinker.audio_tower.ln_post.bias", 896 * 2)
        aspec.proj1_w = take_a("thinker.audio_tower.proj1.weight", 896 * 896 * 2)
        aspec.proj1_b = take_a("thinker.audio_tower.proj1.bias", 896 * 2)
        aspec.proj2_w = take_a("thinker.audio_tower.proj2.weight", 1024 * 896 * 2)
        aspec.proj2_b = take_a("thinker.audio_tower.proj2.bias", 1024 * 2)
        aspec.weight_bytes = cur

        audio_buf = bytearray(cur)
        for off, name, nbytes in audio_items:
            audio_buf[off : off + nbytes] = read_tensor(name, nbytes)

        # 2. Decoder spec & arena with full byte-compare weight tying
        emb_bytes = DEC_VOCAB * DEC_HIDDEN * 2
        emb_raw = read_tensor("thinker.model.embed_tokens.weight", emb_bytes)
        tied = True
        lm_raw = None
        if "thinker.lm_head.weight" in hdr:
            lm_raw = read_tensor("thinker.lm_head.weight", emb_bytes)
            tied = bool(xc.get("tie_word_embeddings", True)) and (emb_raw == lm_raw)
        dspec = DecoderSpec()
        dspec.abi_version = 1
        dspec.pool_tokens = pool_tokens
        dspec.tied_lm_head = 1 if tied else 0
        dspec.rms_eps = float(xc["rms_norm_eps"])
        dspec.rope_theta = float(xc["rope_theta"])
        dcur = 0
        dec_items: list[tuple[int, str, int]] = []

        def take_d(name: str, nbytes: int) -> int:
            nonlocal dcur
            off = dcur
            dec_items.append((off, name, nbytes))
            dcur += align256(nbytes)
            return off

        dspec.embed_tokens_w = dcur
        dcur += align256(emb_bytes)
        if tied:
            dspec.lm_head_w = dspec.embed_tokens_w
        else:
            dspec.lm_head_w = dcur
            dcur += align256(emb_bytes)
        dspec.final_norm_w = take_d("thinker.model.norm.weight", DEC_HIDDEN * 2)
        for i in range(DEC_LAYERS):
            p = f"thinker.model.layers.{i}"
            L = dspec.layers[i]
            L.input_ln_w = take_d(f"{p}.input_layernorm.weight", DEC_HIDDEN * 2)
            L.post_ln_w = take_d(f"{p}.post_attention_layernorm.weight", DEC_HIDDEN * 2)
            L.q_norm_w = take_d(f"{p}.self_attn.q_norm.weight", DEC_HEAD_DIM * 2)
            L.k_norm_w = take_d(f"{p}.self_attn.k_norm.weight", DEC_HEAD_DIM * 2)
            L.q_w = take_d(f"{p}.self_attn.q_proj.weight", 2048 * DEC_HIDDEN * 2)
            L.k_w = take_d(f"{p}.self_attn.k_proj.weight", 1024 * DEC_HIDDEN * 2)
            L.v_w = take_d(f"{p}.self_attn.v_proj.weight", 1024 * DEC_HIDDEN * 2)
            L.o_w = take_d(f"{p}.self_attn.o_proj.weight", DEC_HIDDEN * 2048 * 2)
            L.gate_w = take_d(f"{p}.mlp.gate_proj.weight", DEC_INTERMEDIATE * DEC_HIDDEN * 2)
            L.up_w = take_d(f"{p}.mlp.up_proj.weight", DEC_INTERMEDIATE * DEC_HIDDEN * 2)
            L.down_w = take_d(f"{p}.mlp.down_proj.weight", DEC_HIDDEN * DEC_INTERMEDIATE * 2)
        dspec.weight_bytes = dcur

        dec_buf = bytearray(dcur)
        dec_buf[dspec.embed_tokens_w : dspec.embed_tokens_w + emb_bytes] = emb_raw
        if not tied and lm_raw is not None:
            dec_buf[dspec.lm_head_w : dspec.lm_head_w + emb_bytes] = lm_raw
        for off, name, nbytes in dec_items:
            dec_buf[off : off + nbytes] = read_tensor(name, nbytes)

    return aspec, audio_buf, dspec, dec_buf, tied


# --- CUDA VMM PROT_NONE Guard-Page Allocator (Driver API) --------------------

class CUmemAllocationProp(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("requestedHandleTypes", ctypes.c_int),
        ("location_type", ctypes.c_int),
        ("location_id", ctypes.c_int),
        ("win32HandleMetaData", ctypes.c_void_p),
        ("allocFlags_compressionType", ctypes.c_ubyte),
        ("allocFlags_gpuDirectRDMACapable", ctypes.c_ubyte),
        ("allocFlags_usage", ctypes.c_ushort),
        ("allocFlags_reserved", ctypes.c_ubyte * 4),
    ]


class CUmemAccessDesc(ctypes.Structure):
    _fields_ = [
        ("location_type", ctypes.c_int),
        ("location_id", ctypes.c_int),
        ("flags", ctypes.c_int),
    ]


def _bind_cuda_driver(cuda: ctypes.CDLL) -> None:
    """Bind exact 64-bit argtypes for CUDA Driver API calls (prevents 32-bit VA truncation)."""
    u64 = ctypes.c_uint64
    sz = ctypes.c_size_t
    vp = ctypes.c_void_p
    i32 = ctypes.c_int32
    for fn, args in [
        ("cuMemGetAllocationGranularity", [ctypes.POINTER(sz), ctypes.POINTER(CUmemAllocationProp), i32]),
        ("cuMemAddressReserve", [ctypes.POINTER(u64), sz, sz, u64, u64]),
        ("cuMemCreate", [ctypes.POINTER(u64), sz, ctypes.POINTER(CUmemAllocationProp), u64]),
        ("cuMemMap", [u64, sz, sz, u64, u64]),
        ("cuMemSetAccess", [u64, sz, ctypes.POINTER(CUmemAccessDesc), sz]),
        ("cuMemUnmap", [u64, sz]),
        ("cuMemRelease", [u64]),
        ("cuMemAddressFree", [u64, sz]),
        ("cuMemcpyDtoD_v2", [u64, u64, sz]),
        ("cuMemcpyDtoH_v2", [vp, u64, sz]),
    ]:
        f = getattr(cuda, fn)
        f.argtypes = args
        f.restype = i32


def _bind_native_lib(lib: ctypes.CDLL) -> None:
    """Bind exact argtypes/restype on all Qwen3-ASR native C ABI exports."""
    i32 = ctypes.c_int32
    u32 = ctypes.c_uint32
    u64 = ctypes.c_uint64
    f32 = ctypes.c_float
    vp = ctypes.c_void_p
    for fn, args in [
        ("cuteafd_qwen3_asr_audio_required", [ctypes.POINTER(AudioSpec), ctypes.POINTER(AudioLedger)]),
        ("cuteafd_qwen3_asr_audio_create", [ctypes.POINTER(AudioSpec), i32, u64, ctypes.POINTER(MediaTags), ctypes.POINTER(vp)]),
        ("cuteafd_qwen3_asr_audio_upload_weights", [vp, vp, u64]),
        ("cuteafd_qwen3_asr_audio_encode", [vp, ctypes.POINTER(f32), u32, ctypes.POINTER(ctypes.c_uint16), u64, AUDIO_OBSERVER_CB, vp]),
        ("cuteafd_qwen3_asr_audio_output_ptr", [vp, ctypes.POINTER(vp), ctypes.POINTER(vp)]),
        ("cuteafd_qwen3_asr_audio_destroy", [vp]),
        ("cuteafd_qwen3_asr_decoder_required", [ctypes.POINTER(DecoderSpec), ctypes.POINTER(DecoderLedger)]),
        ("cuteafd_qwen3_asr_decoder_create", [ctypes.POINTER(DecoderSpec), i32, u64, ctypes.POINTER(DecoderTags), ctypes.POINTER(vp)]),
        ("cuteafd_qwen3_asr_decoder_upload_weights", [vp, vp, u64]),
        ("cuteafd_qwen3_asr_decoder_prefill", [vp, ctypes.POINTER(u32), u32, u32, vp, u32, vp, ctypes.POINTER(i32), u32, ctypes.POINTER(u32), ctypes.POINTER(f32)]),
        ("cuteafd_qwen3_asr_decoder_decode_batch", [vp, ctypes.POINTER(u32), ctypes.POINTER(i32), ctypes.POINTER(i32), u32, u32, ctypes.POINTER(u32), ctypes.POINTER(f32)]),
        ("cuteafd_qwen3_asr_decoder_destroy", [vp]),
        ("cuteafd_cuda_qwen3_qknorm_neox_rope_kv_store_bf16_async", [vp, vp, vp, vp, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32, i32, i32, f32, f32, vp]),
        ("cuteafd_cuda_gqa_bf16_paged_async", [vp, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32, i32, i32, f32, vp]),
        ("cuteafd_cuda_silu_mul_bf16_async", [vp, vp, ctypes.c_size_t, ctypes.c_size_t, vp]),
        ("cuteafd_cuda_qwen3_silu_mul_split_bf16_async", [vp, vp, vp, i32, i32, vp]),
        ("cuteafd_cuda_qwen3_argmax_f32_async", [vp, vp, i32, i32, vp]),
    ]:
        f = getattr(lib, fn)
        f.argtypes = args
        f.restype = i32


class VmmGuardedBuffer:
    """Allocates a CUDA VMM buffer with an unmapped PROT_NONE guard page immediately
    following the end of the valid payload so any 1-byte OOB write/read faults cleanly."""

    def __init__(self, cuda: ctypes.CDLL, device: int, payload_bytes: int, align: int = 4):
        assert align > 0 and (align & (align - 1)) == 0, f"align must be power of 2, got {align}"
        self.cuda = cuda
        self.device = device
        self.payload_bytes = payload_bytes
        prop = CUmemAllocationProp()
        prop.type = 1          # CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location_type = 1 # CU_MEM_LOCATION_TYPE_DEVICE
        prop.location_id = device
        gran = ctypes.c_size_t(0)
        rc = cuda.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0)
        assert rc == 0, f"cuMemGetAllocationGranularity failed: {rc}"
        self.granularity = gran.value
        self.mapped_size = ((payload_bytes + self.granularity - 1) // self.granularity) * self.granularity
        # Reserve payload + 1 unmapped guard granule immediately after payload!
        self.reserved_size = self.mapped_size + self.granularity
        self.va_base = ctypes.c_uint64(0)
        rc = cuda.cuMemAddressReserve(ctypes.byref(self.va_base), self.reserved_size, self.granularity, 0, 0)
        assert rc == 0, f"cuMemAddressReserve failed: {rc}"
        self.handle = ctypes.c_uint64(0)
        rc = cuda.cuMemCreate(ctypes.byref(self.handle), self.mapped_size, ctypes.byref(prop), 0)
        assert rc == 0, f"cuMemCreate failed: {rc}"
        rc = cuda.cuMemMap(self.va_base, self.mapped_size, 0, self.handle, 0)
        assert rc == 0, f"cuMemMap failed: {rc}"
        desc = CUmemAccessDesc()
        desc.location_type = 1 # CU_MEM_LOCATION_TYPE_DEVICE
        desc.location_id = device
        desc.flags = 3         # CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        rc = cuda.cuMemSetAccess(self.va_base, self.mapped_size, ctypes.byref(desc), 1)
        assert rc == 0, f"cuMemSetAccess failed: {rc}"
        # Right-align payload directly against the unmapped PROT_NONE guard page.
        # int32 buffers sit flush with 4-byte alignment (0 slack bytes); payloads that are
        # multiples of 16 remain 16-byte aligned because mapped_size is granule-aligned.
        self.ptr = (self.va_base.value + (self.mapped_size - payload_bytes)) & ~(align - 1)

    def close(self) -> None:
        if getattr(self, "va_base", None) and self.va_base.value:
            self.cuda.cuMemUnmap(self.va_base, self.mapped_size)
            self.cuda.cuMemRelease(self.handle)
            self.cuda.cuMemAddressFree(self.va_base, self.reserved_size)
            self.va_base.value = 0


def _bind_decode_gqa(lib: ctypes.CDLL):
    staged = lib.cuteafd_qwen3_asr_decode_gqa_bf16_async
    staged.argtypes = [ctypes.c_void_p] * 7 + [
        ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_void_p,
    ]
    staged.restype = ctypes.c_int32
    return staged


def _guard_decode_gqa(cuda: ctypes.CDLL, lib: ctypes.CDLL, device: int) -> None:
    """Place the final staged row against exact page-table and length bounds."""
    import torch

    staged = _bind_decode_gqa(lib)
    rows, h, kv, d, page = 4, DEC_Q_HEADS, DEC_KV_HEADS, DEC_HEAD_DIM, DEC_PAGE_SIZE
    scale = 1.0 / math.sqrt(d)
    opts = dict(device=f"cuda:{device}", dtype=torch.bfloat16)
    stream = torch.cuda.current_stream().cuda_stream
    q = torch.randn(rows, h, d, **opts)
    for length in (1024, 12288):
        stride = length // page
        k, v = torch.randn(2, rows * stride, kv, page, d, **opts)
        pages = torch.randperm(rows * stride, device=q.device, dtype=torch.int32)
        # Force eager dispatch to offset all three buffers for the final row.
        sizes = [1, length, 1023, length]
        lengths = torch.tensor(sizes, device=q.device, dtype=torch.int32)
        host_lengths = (ctypes.c_int32 * rows)(*sizes)
        scores = torch.full((rows, h, 12288), float("nan"), device=q.device, dtype=torch.float32)
        expected = torch.empty_like(q)
        actual = torch.full_like(q, float("nan"))
        inputs = q.data_ptr(), k.data_ptr(), v.data_ptr()
        rc = lib.cuteafd_cuda_gqa_bf16_paged_async(
            *inputs, pages.data_ptr(), lengths.data_ptr(), expected.data_ptr(),
            rows, h, kv, d, page, stride, stride, scale, stream)
        assert rc == 0, f"direct GQA failed: {rc}"
        torch.cuda.synchronize()
        with ExitStack() as stack:
            def guarded(tensor):
                buf = VmmGuardedBuffer(cuda, device, tensor.nbytes)
                stack.callback(buf.close)
                rc = cuda.cuMemcpyDtoD_v2(buf.ptr, tensor.data_ptr(), tensor.nbytes)
                assert rc == 0, f"guard buffer initialization failed: {rc}"
                return buf.ptr

            table, lens, scratch = map(guarded, (pages, lengths, scores))
            rc = staged(*inputs, table, lens, actual.data_ptr(), scratch, scores.nbytes,
                        host_lengths, rows, stride, scale, stream)
            assert rc == 0, f"guarded decode GQA failed: {rc}"
            torch.cuda.synchronize()
            rc = cuda.cuMemcpyDtoD_v2(scores.data_ptr(), scratch, scores.nbytes)
            assert rc == 0, f"score readback failed: {rc}"
            torch.cuda.synchronize()

        assert torch.isfinite(expected).all() and torch.equal(expected.view(torch.int16), actual.view(torch.int16))
        # The gate ABI always requires the entire allocation. At 12288 the
        # final score touches its end. At 1024 check the unused tail as well.
        assert torch.isfinite(scores[1::2, :, :length]).all()
        assert torch.isnan(scores[1::2, :, length:]).all() and torch.isnan(scores[::2]).all()
        print(f"[PASS] decode GQA VMM guards (scores, pages, lengths), bitwise parity at {length}")


def run_stage_qk(native_lib: Path, device: int, *, timing: bool) -> None:
    """#1321, one warm batch then one matched event pair per traced C1 length.

    GQA ceiling 24.488 ms per 28 layers on the long trace. Stop on any byte
    difference. Require >=10% lower long C1 GQA time at both ends of the trace
    and <=5% short regression for the focused timing gate.
    """
    import torch

    torch.cuda.set_device(device)
    torch.manual_seed(1321)
    stream = torch.cuda.current_stream().cuda_stream
    lib = ctypes.CDLL(str(native_lib.resolve()))
    _bind_native_lib(lib)
    baseline = lib.cuteafd_cuda_gqa_bf16_paged_async
    staged = _bind_decode_gqa(lib)
    h, kv, d, page = DEC_Q_HEADS, DEC_KV_HEADS, DEC_HEAD_DIM, DEC_PAGE_SIZE
    scale = 1.0 / math.sqrt(d)
    gate_bytes = 512 * DEC_INTERMEDIATE * 2
    capacity = gate_bytes // (4 * h * 4)
    stride = capacity // page + 1
    opts = dict(device=f"cuda:{device}", dtype=torch.bfloat16)
    # Same BF16 inputs as the guard-page suite, with non-contiguous physical pages.
    q = torch.randn(4, h, d, **opts)
    k, v = torch.randn(2, 4 * stride, kv, page, d, **opts)
    pages = torch.randperm(4 * stride, device=q.device, dtype=torch.int32).view(4, stride)
    scratch = torch.empty(gate_bytes // 4, device=q.device, dtype=torch.float32)

    def launches(first: int, sizes: list[int]):
        rows = len(sizes)
        host_lengths = (ctypes.c_int32 * rows)(*sizes)
        lengths = torch.tensor(sizes, device=q.device, dtype=torch.int32)
        scratch.fill_(float("nan"))
        expected, actual = torch.empty_like(q[:rows]), torch.empty_like(q[:rows])
        actual.fill_(float("nan"))
        inputs = (q[first].data_ptr(), k.data_ptr(), v.data_ptr(), pages[first].data_ptr())

        if rows == 4:
            rc = staged(*inputs, lengths.data_ptr(), actual.data_ptr(), scratch.data_ptr(),
                        gate_bytes - 1, host_lengths, rows, stride, scale, stream)
            if rc == 0:
                raise AssertionError("decode GQA accepted undersized score scratch")

        def run(candidate: bool):
            if candidate:
                rc = staged(*inputs, lengths.data_ptr(), actual.data_ptr(), scratch.data_ptr(),
                            gate_bytes, host_lengths, rows, stride, scale, stream)
            else:
                rc = baseline(*inputs, lengths.data_ptr(), expected.data_ptr(), rows, h, kv, d,
                              page, stride, stride, scale, stream)
            if rc:
                raise RuntimeError(f"GQA launch failed {rc=} {candidate=} {sizes=}")

        run(False)
        run(True)
        if not torch.isfinite(expected).all() or not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
            raise AssertionError(f"GQA bit mismatch {sizes=} {first=}")
        return run, actual, lengths, expected

    for sizes in (
        [1, 64, 65, 213],
        [1023, 1024, 1025, 3919],
        [4754, capacity - 1, capacity, capacity + 1],
        [214, 3919, 1023, 4754],
    ):
        for width in (2, 3, 4):
            _, batch, _, _ = launches(0, sizes[:width])
            for row, length in enumerate(sizes[:width]):
                _, single, _, _ = launches(row, [length])
                if not torch.equal(single.view(torch.int16), batch[row:row + 1].view(torch.int16)):
                    raise AssertionError(f"GQA batch bit mismatch {sizes=} {width=} {row=}")
    print("[PASS] direct vs decode GQA and C1 vs C2/C3/C4 bitwise")

    # Capture a mixed launch and change every row's route on replay. Poison
    # scores each time to catch a missing producer or a stale scratch offset.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        stream = side.cuda_stream
        run, actual, lengths, expected = launches(0, [214, 3919, 1023, 4754])
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            run(True)
        for replay in ([1024, 213, capacity, capacity + 1], [214, 3919, 1023, 4754]):
            lengths.copy_(torch.tensor(replay, device=q.device, dtype=torch.int32))
            scratch.fill_(float("nan"))
            actual.fill_(float("nan"))
            run(False)
            graph.replay()
            if not torch.equal(expected.view(torch.int16), actual.view(torch.int16)):
                raise AssertionError(f"GQA graph replay bit mismatch {replay=}")
    torch.cuda.current_stream().wait_stream(side)
    stream = torch.cuda.current_stream().cuda_stream
    print("[PASS] single captured GQA graph replay across both cutoffs")
    if not timing:
        return

    passed = True
    for length in (214, 3919, 4754):
        run, _, _, _ = launches(0, [length])
        times = []
        for candidate in (False, True):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(100):
                run(candidate)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end) * 10)  # ms per 100 -> us per layer
        ratio = times[1] / times[0]
        print(json.dumps(dict(length=length, baseline_us=times[0], staged_us=times[1], ratio=ratio)))
        passed &= ratio <= (1.05 if length == 214 else 0.9)
    if not passed:
        raise RuntimeError("stage-qk missed the C1 timing bar")


def run_guard_page_and_big_pid_checks(native_lib: Path, device: int) -> None:
    """Exercise the four shared standalone ASR CUDA kernels (`qknorm_neox_rope_kv_store_bf16`,
    `gqa_bf16_paged`, `silu_mul_split_bf16`, `argmax_f32`) against right-aligned VMM PROT_NONE
    guard pages AND a big-pid (> 2^31 / page_stride) virtual KV pool so any 32-bit offset
    overflow or 1-element tail overrun traps immediately. Owner-internal kernels (audio STFT/
    Mel/CNN/AuT and decoder embed/inject/RMSNorm/LM-head) are verified under `compute-sanitizer
    --tool memcheck` via `--mode oracle` owner runs."""
    import torch
    import torch.nn.functional as F

    torch.cuda.set_device(device)
    torch.cuda.init()
    cuda = ctypes.CDLL("libcuda.so.1")
    _bind_cuda_driver(cuda)
    lib = ctypes.CDLL(str(native_lib))
    _bind_native_lib(lib)

    _guard_decode_gqa(cuda, lib, device)

    # 1. Guard-page check on QK-Norm + NeoX RoPE + Paged GQA across odd row counts
    for rows in (1, 3, 7, 17):
        q_buf = VmmGuardedBuffer(cuda, device, rows * DEC_Q_HEADS * DEC_HEAD_DIM * 2)
        k_buf = VmmGuardedBuffer(cuda, device, rows * DEC_KV_HEADS * DEC_HEAD_DIM * 2)
        v_buf = VmmGuardedBuffer(cuda, device, rows * DEC_KV_HEADS * DEC_HEAD_DIM * 2)
        qn_buf = VmmGuardedBuffer(cuda, device, DEC_HEAD_DIM * 2)
        kn_buf = VmmGuardedBuffer(cuda, device, DEC_HEAD_DIM * 2)
        pos_buf = VmmGuardedBuffer(cuda, device, rows * 4)
        kvl_buf = VmmGuardedBuffer(cuda, device, rows * 4)
        pt_buf = VmmGuardedBuffer(cuda, device, 4 * 4)
        page_bytes = DEC_KV_HEADS * DEC_PAGE_SIZE * DEC_HEAD_DIM * 2  # 131,072 B
        kc_buf = VmmGuardedBuffer(cuda, device, 2 * page_bytes)
        vc_buf = VmmGuardedBuffer(cuda, device, 2 * page_bytes)
        out_buf = VmmGuardedBuffer(cuda, device, rows * DEC_Q_HEADS * DEC_HEAD_DIM * 2)
        try:
            pos_t = torch.arange(rows, dtype=torch.int32, device=f"cuda:{device}")
            kvl_t = torch.arange(1, rows + 1, dtype=torch.int32, device=f"cuda:{device}")
            pt_t = torch.tensor([0, 1, 0, 1], dtype=torch.int32, device=f"cuda:{device}")
            q_init = torch.randn(rows, DEC_Q_HEADS, DEC_HEAD_DIM, dtype=torch.bfloat16, device=f"cuda:{device}")
            k_init = torch.randn(rows, DEC_KV_HEADS, DEC_HEAD_DIM, dtype=torch.bfloat16, device=f"cuda:{device}")
            v_init = torch.randn(rows, DEC_KV_HEADS, DEC_HEAD_DIM, dtype=torch.bfloat16, device=f"cuda:{device}")
            w_init = torch.ones(DEC_HEAD_DIM, dtype=torch.bfloat16, device=f"cuda:{device}")
            assert cuda.cuMemcpyDtoD_v2(q_buf.ptr, q_init.data_ptr(), q_init.nbytes) == 0
            assert cuda.cuMemcpyDtoD_v2(k_buf.ptr, k_init.data_ptr(), k_init.nbytes) == 0
            assert cuda.cuMemcpyDtoD_v2(v_buf.ptr, v_init.data_ptr(), v_init.nbytes) == 0
            assert cuda.cuMemcpyDtoD_v2(qn_buf.ptr, w_init.data_ptr(), w_init.nbytes) == 0
            assert cuda.cuMemcpyDtoD_v2(kn_buf.ptr, w_init.data_ptr(), w_init.nbytes) == 0
            assert cuda.cuMemcpyDtoD_v2(pos_buf.ptr, pos_t.data_ptr(), pos_t.nbytes) == 0
            assert cuda.cuMemcpyDtoD_v2(kvl_buf.ptr, kvl_t.data_ptr(), kvl_t.nbytes) == 0
            assert cuda.cuMemcpyDtoD_v2(pt_buf.ptr, pt_t.data_ptr(), pt_t.nbytes) == 0

            rc = lib.cuteafd_cuda_qwen3_qknorm_neox_rope_kv_store_bf16_async(
                ctypes.c_void_p(q_buf.ptr), ctypes.c_void_p(k_buf.ptr), ctypes.c_void_p(v_buf.ptr),
                ctypes.c_void_p(qn_buf.ptr), ctypes.c_void_p(kn_buf.ptr),
                ctypes.c_void_p(pos_buf.ptr), ctypes.c_void_p(pt_buf.ptr),
                ctypes.c_void_p(kc_buf.ptr), ctypes.c_void_p(vc_buf.ptr),
                ctypes.c_int32(rows), ctypes.c_int32(DEC_Q_HEADS), ctypes.c_int32(DEC_KV_HEADS),
                ctypes.c_int32(DEC_HEAD_DIM), ctypes.c_int32(DEC_PAGE_SIZE), ctypes.c_int32(2),
                ctypes.c_int32(0), ctypes.c_float(1e-6), ctypes.c_float(1e6), ctypes.c_void_p(0),
            )
            assert rc == 0, f"qknorm_rope_kv_store failed: {rc}"
            rc = lib.cuteafd_cuda_gqa_bf16_paged_async(
                ctypes.c_void_p(q_buf.ptr), ctypes.c_void_p(kc_buf.ptr), ctypes.c_void_p(vc_buf.ptr),
                ctypes.c_void_p(pt_buf.ptr), ctypes.c_void_p(kvl_buf.ptr), ctypes.c_void_p(out_buf.ptr),
                ctypes.c_int32(rows), ctypes.c_int32(DEC_Q_HEADS), ctypes.c_int32(DEC_KV_HEADS),
                ctypes.c_int32(DEC_HEAD_DIM), ctypes.c_int32(DEC_PAGE_SIZE), ctypes.c_int32(2),
                ctypes.c_int32(0), ctypes.c_float(1.0 / math.sqrt(DEC_HEAD_DIM)), ctypes.c_void_p(0),
            )
            assert rc == 0, f"gqa_bf16_paged failed: {rc}"
            torch.cuda.synchronize()
        finally:
            for b in (q_buf, k_buf, v_buf, qn_buf, kn_buf, pos_buf, kvl_buf, pt_buf, kc_buf, vc_buf, out_buf):
                b.close()

    # 2. Guard-page check on `cuteafd_cuda_qwen3_silu_mul_split_bf16_async` across odd & production widths
    for rows, inter in ((1, 1), (1, DEC_INTERMEDIATE), (3, 257), (7, 3073), (17, DEC_INTERMEDIATE)):
        nbytes = rows * inter * 2
        g_buf = VmmGuardedBuffer(cuda, device, nbytes, align=2)
        u_buf = VmmGuardedBuffer(cuda, device, nbytes, align=2)
        o_buf = VmmGuardedBuffer(cuda, device, nbytes, align=2)
        try:
            g_t = torch.randn(rows, inter, dtype=torch.bfloat16, device=f"cuda:{device}")
            u_t = torch.randn(rows, inter, dtype=torch.bfloat16, device=f"cuda:{device}")
            assert cuda.cuMemcpyDtoD_v2(g_buf.ptr, g_t.data_ptr(), nbytes) == 0
            assert cuda.cuMemcpyDtoD_v2(u_buf.ptr, u_t.data_ptr(), nbytes) == 0
            rc = lib.cuteafd_cuda_qwen3_silu_mul_split_bf16_async(
                ctypes.c_void_p(g_buf.ptr), ctypes.c_void_p(u_buf.ptr), ctypes.c_void_p(o_buf.ptr),
                ctypes.c_int32(rows), ctypes.c_int32(inter), ctypes.c_void_p(0),
            )
            assert rc == 0, f"silu_mul_split failed for ({rows}, {inter}): {rc}"
            torch.cuda.synchronize()
            got_u16 = np.empty((rows, inter), dtype=np.uint16)
            assert cuda.cuMemcpyDtoH_v2(ctypes.c_void_p(got_u16.ctypes.data), ctypes.c_uint64(o_buf.ptr), ctypes.c_size_t(nbytes)) == 0
            got_f32 = torch.from_numpy(got_u16).view(torch.bfloat16).float().numpy()
            ref_f32 = (F.silu(g_t.float()) * u_t.float()).to(torch.bfloat16).float().cpu().numpy()
            max_err = float(np.max(np.abs(got_f32 - ref_f32)))
            assert max_err <= 2e-2, f"silu_mul_split numerical mismatch ({rows}, {inter}): max_err={max_err}"

            # Compare raw BF16 words across both layouts, including multi-row tails.
            packed = torch.cat((g_t, u_t), dim=1)
            packed_out = torch.empty_like(g_t)
            rc = lib.cuteafd_cuda_silu_mul_bf16_async(
                packed.data_ptr(), packed_out.data_ptr(), rows, inter,
                torch.cuda.current_stream(device).cuda_stream,
            )
            assert rc == 0, f"packed SiLU failed for ({rows}, {inter}): {rc}"
            np.testing.assert_array_equal(packed_out.view(torch.uint16).cpu().numpy(), got_u16)
        finally:
            for b in (g_buf, u_buf, o_buf):
                b.close()

    # 3. Guard-page check on `cuteafd_cuda_qwen3_argmax_f32_async` across odd & full vocab widths
    for rows, vocab in ((1, 1), (1, 257), (3, 1025), (4, DEC_VOCAB)):
        logits_buf = VmmGuardedBuffer(cuda, device, rows * vocab * 4, align=4)
        ids_buf = VmmGuardedBuffer(cuda, device, rows * 4, align=4)
        try:
            logits_t = torch.randn(rows, vocab, dtype=torch.float32, device=f"cuda:{device}")
            # Put unique winners including the final column `vocab - 1` so tail reads are exercised.
            expected = []
            for r in range(rows):
                win = vocab - 1 if r == 0 else (r * 97) % vocab
                logits_t[r, win] = 100.0 + r
                expected.append(win)
            assert cuda.cuMemcpyDtoD_v2(logits_buf.ptr, logits_t.data_ptr(), logits_t.nbytes) == 0
            rc = lib.cuteafd_cuda_qwen3_argmax_f32_async(
                ctypes.c_void_p(logits_buf.ptr), ctypes.c_void_p(ids_buf.ptr),
                ctypes.c_int32(rows), ctypes.c_int32(vocab), ctypes.c_void_p(0),
            )
            assert rc == 0, f"argmax_f32 failed for ({rows}, {vocab}): {rc}"
            torch.cuda.synchronize()
            got_ids = np.empty(rows, dtype=np.uint32)
            assert cuda.cuMemcpyDtoH_v2(ctypes.c_void_p(got_ids.ctypes.data), ctypes.c_uint64(ids_buf.ptr), ctypes.c_size_t(got_ids.nbytes)) == 0
            assert got_ids.tolist() == expected, f"argmax_f32 mismatch ({rows}, {vocab}): {got_ids.tolist()} vs {expected}"
        finally:
            logits_buf.close()
            ids_buf.close()

    # 4. Big-PID 64-bit addressing test (AGENTS.md):
    # Park a live KV page past the 2^31 / page_stride line via VMM sparse VA reservation!
    # page_stride_elems = 8 * 64 * 128 = 65,536 elements -> 2^31 / 65,536 = 32,768 pages (4 GiB VA).
    # Reserve 4.5 GiB VA, map ONLY page 33,000 (int32 product 33,000 * 65,536 = 2,162,688,000 > INT32_MAX!).
    prop = CUmemAllocationProp()
    prop.type = 1
    prop.location_type = 1
    prop.location_id = device
    gran = ctypes.c_size_t(0)
    assert cuda.cuMemGetAllocationGranularity(ctypes.byref(gran), ctypes.byref(prop), 0) == 0
    page_bytes = DEC_KV_HEADS * DEC_PAGE_SIZE * DEC_HEAD_DIM * 2  # 131,072 B
    big_pid = 33_000
    byte_offset = big_pid * page_bytes  # 4,325,376,000 B (> 4 GiB, > INT32_MAX elements!)
    map_start = (byte_offset // gran.value) * gran.value
    map_len = gran.value * 2
    reserve_len = map_start + map_len + gran.value
    va_k = ctypes.c_uint64(0)
    va_v = ctypes.c_uint64(0)
    h_k = ctypes.c_uint64(0)
    h_v = ctypes.c_uint64(0)
    assert cuda.cuMemAddressReserve(ctypes.byref(va_k), reserve_len, gran.value, 0, 0) == 0
    assert cuda.cuMemAddressReserve(ctypes.byref(va_v), reserve_len, gran.value, 0, 0) == 0
    try:
        assert cuda.cuMemCreate(ctypes.byref(h_k), map_len, ctypes.byref(prop), 0) == 0
        assert cuda.cuMemCreate(ctypes.byref(h_v), map_len, ctypes.byref(prop), 0) == 0
        assert cuda.cuMemMap(ctypes.c_uint64(va_k.value + map_start), map_len, 0, h_k, 0) == 0
        assert cuda.cuMemMap(ctypes.c_uint64(va_v.value + map_start), map_len, 0, h_v, 0) == 0
        desc = CUmemAccessDesc(1, device, 3)
        assert cuda.cuMemSetAccess(ctypes.c_uint64(va_k.value + map_start), map_len, ctypes.byref(desc), 1) == 0
        assert cuda.cuMemSetAccess(ctypes.c_uint64(va_v.value + map_start), map_len, ctypes.byref(desc), 1) == 0

        q = torch.randn(4, DEC_Q_HEADS, DEC_HEAD_DIM, dtype=torch.bfloat16, device=f"cuda:{device}")
        k = torch.randn(4, DEC_KV_HEADS, DEC_HEAD_DIM, dtype=torch.bfloat16, device=f"cuda:{device}")
        v = torch.randn(4, DEC_KV_HEADS, DEC_HEAD_DIM, dtype=torch.bfloat16, device=f"cuda:{device}")
        wn = torch.ones(DEC_HEAD_DIM, dtype=torch.bfloat16, device=f"cuda:{device}")
        pos = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=f"cuda:{device}")
        kvl = torch.tensor([1, 2, 3, 4], dtype=torch.int32, device=f"cuda:{device}")
        pt = torch.tensor([big_pid], dtype=torch.int32, device=f"cuda:{device}")
        out = torch.empty_like(q)

        rc = lib.cuteafd_cuda_qwen3_qknorm_neox_rope_kv_store_bf16_async(
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(k.data_ptr()), ctypes.c_void_p(v.data_ptr()),
            ctypes.c_void_p(wn.data_ptr()), ctypes.c_void_p(wn.data_ptr()),
            ctypes.c_void_p(pos.data_ptr()), ctypes.c_void_p(pt.data_ptr()),
            ctypes.c_void_p(va_k.value), ctypes.c_void_p(va_v.value),
            ctypes.c_int32(4), ctypes.c_int32(DEC_Q_HEADS), ctypes.c_int32(DEC_KV_HEADS),
            ctypes.c_int32(DEC_HEAD_DIM), ctypes.c_int32(DEC_PAGE_SIZE), ctypes.c_int32(1),
            ctypes.c_int32(0), ctypes.c_float(1e-6), ctypes.c_float(1e6), ctypes.c_void_p(0),
        )
        assert rc == 0, f"big-pid kv_store failed: {rc}"
        rc = lib.cuteafd_cuda_gqa_bf16_paged_async(
            ctypes.c_void_p(q.data_ptr()), ctypes.c_void_p(va_k.value), ctypes.c_void_p(va_v.value),
            ctypes.c_void_p(pt.data_ptr()), ctypes.c_void_p(kvl.data_ptr()), ctypes.c_void_p(out.data_ptr()),
            ctypes.c_int32(4), ctypes.c_int32(DEC_Q_HEADS), ctypes.c_int32(DEC_KV_HEADS),
            ctypes.c_int32(DEC_HEAD_DIM), ctypes.c_int32(DEC_PAGE_SIZE), ctypes.c_int32(1),
            ctypes.c_int32(0), ctypes.c_float(1.0 / math.sqrt(DEC_HEAD_DIM)), ctypes.c_void_p(0),
        )
        assert rc == 0, f"big-pid gqa failed: {rc}"
        torch.cuda.synchronize()
        assert torch.isfinite(out).all() and out.abs().sum().item() > 0.0
        print(f"[PASS] VMM PROT_NONE guard pages (four shared kernels) + big-pid={big_pid} (>2^31 elements) 64-bit addressing clean")
    finally:
        if h_k.value:
            cuda.cuMemUnmap(ctypes.c_uint64(va_k.value + map_start), map_len)
            cuda.cuMemRelease(h_k)
        if h_v.value:
            cuda.cuMemUnmap(ctypes.c_uint64(va_v.value + map_start), map_len)
            cuda.cuMemRelease(h_v)
        cuda.cuMemAddressFree(va_k, reserve_len)
        cuda.cuMemAddressFree(va_v, reserve_len)


class StandaloneTorchQwen3AsrOracle:
    """Independent PyTorch FP32 & BF16 oracle loaded directly from standard HF `model.safetensors`.
    Disables TF32 so FP32 paths are strict IEEE-754 float32. Enforces exact 104-token
    non-overlapping block-diagonal AuT attention (never buggy raw HF SDPA/eager) and exact
    Qwen3-0.6B per-head QK-RMSNorm + 1D NeoX half-split RoPE."""

    def __init__(self, snapshot: Path, device: int):
        import torch
        from safetensors.torch import load_file

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.dev = torch.device(f"cuda:{device}")
        self.cfg = json.loads((snapshot / "config.json").read_text())
        self.sd_bf16 = load_file(str(snapshot / "model.safetensors"), device=str(self.dev))
        self.rms_eps = float(self.cfg["thinker_config"]["text_config"]["rms_norm_eps"])
        self.rope_theta = float(self.cfg["thinker_config"]["text_config"]["rope_theta"])
        # Build exact SinusoidsPositionEmbedding(1500, 896, max_timescale=10000)
        channels = 896
        log_inc = math.log(10000.0) / (channels // 2 - 1)
        inv_ts = torch.exp(-log_inc * torch.arange(channels // 2, dtype=torch.float32, device=self.dev))
        scaled = torch.arange(1500, dtype=torch.float32, device=self.dev)[:, None] * inv_ts[None, :]
        self.sin_pos_f32 = torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)
        self.sin_pos_bf16 = self.sin_pos_f32.to(torch.bfloat16)

    def _w(self, key: str, dtype: Any) -> Any:
        t = self.sd_bf16[key]
        return t if t.dtype == dtype else t.to(dtype)

    def encode_aut(
        self, mel_128_t: Any, *, dtype: Any | None = None, collect_stages: bool = False
    ) -> Any:
        import torch
        import torch.nn.functional as F

        if dtype is None:
            dtype = torch.bfloat16
        mel_in = mel_128_t.to(device=self.dev, dtype=dtype)
        t_total = int(mel_in.shape[1])
        chunk_lens = [100] * (t_total // 100)
        if t_total % 100 != 0:
            chunk_lens.append(t_total % 100)
        chunks = list(mel_in.T.split(chunk_lens, dim=0))
        padded = torch.nn.utils.rnn.pad_sequence(chunks, batch_first=True).transpose(1, 2).unsqueeze(1)
        t_after = [output_tokens_for_mel_frames(cl) for cl in chunk_lens]
        mask = torch.nn.utils.rnn.pad_sequence(
            [torch.ones(l, dtype=torch.bool, device=self.dev) for l in t_after], batch_first=True
        )
        w1, b1 = self._w("thinker.audio_tower.conv2d1.weight", dtype), self._w("thinker.audio_tower.conv2d1.bias", dtype)
        w2, b2 = self._w("thinker.audio_tower.conv2d2.weight", dtype), self._w("thinker.audio_tower.conv2d2.bias", dtype)
        w3, b3 = self._w("thinker.audio_tower.conv2d3.weight", dtype), self._w("thinker.audio_tower.conv2d3.bias", dtype)
        conv_outs = []
        for chunk in padded.split(64, dim=0):
            c_x = F.gelu(F.conv2d(chunk, w1, b1, stride=2, padding=1))
            c_x = F.gelu(F.conv2d(c_x, w2, b2, stride=2, padding=1))
            c_x = F.gelu(F.conv2d(c_x, w3, b3, stride=2, padding=1))
            conv_outs.append(c_x)
        x = torch.cat(conv_outs, dim=0)
        b, c, f_dim, t = x.shape
        x = F.linear(x.permute(0, 3, 1, 2).contiguous().view(b, t, c * f_dim), self._w("thinker.audio_tower.conv_out.weight", dtype))
        sin_pos = self.sin_pos_f32 if dtype == torch.float32 else self.sin_pos_bf16
        x = x + sin_pos[: x.shape[1], :].unsqueeze(0)
        h = x[mask]  # [T_out, 896]
        stages: dict[int, np.ndarray] = {}
        if collect_stages:
            stages[1] = h.float().cpu().numpy()

        t_out = int(h.shape[0])
        for i in range(AUT_LAYERS):
            p = f"thinker.audio_tower.layers.{i}"
            res = h
            h = F.layer_norm(h, (896,), self._w(f"{p}.self_attn_layer_norm.weight", dtype), self._w(f"{p}.self_attn_layer_norm.bias", dtype), 1e-5)
            q = F.linear(h, self._w(f"{p}.self_attn.q_proj.weight", dtype), self._w(f"{p}.self_attn.q_proj.bias", dtype)).view(t_out, 14, 64)
            k = F.linear(h, self._w(f"{p}.self_attn.k_proj.weight", dtype), self._w(f"{p}.self_attn.k_proj.bias", dtype)).view(t_out, 14, 64)
            v = F.linear(h, self._w(f"{p}.self_attn.v_proj.weight", dtype), self._w(f"{p}.self_attn.v_proj.bias", dtype)).view(t_out, 14, 64)
            outs = []
            for start in range(0, t_out, 104):
                end = min(start + 104, t_out)
                qw = q[start:end].transpose(0, 1)  # [14, W, 64]
                kw = k[start:end].transpose(0, 1)
                vw = v[start:end].transpose(0, 1)
                scores = torch.matmul(qw.float(), kw.float().transpose(-2, -1)) * (64.0 ** -0.5)
                probs = torch.softmax(scores, dim=-1).to(dtype)
                ctx = torch.matmul(probs, vw).transpose(0, 1).contiguous().view(end - start, 896)
                outs.append(ctx)
            h = F.linear(torch.cat(outs, dim=0), self._w(f"{p}.self_attn.out_proj.weight", dtype), self._w(f"{p}.self_attn.out_proj.bias", dtype))
            h = res + h
            res = h
            h = F.layer_norm(h, (896,), self._w(f"{p}.final_layer_norm.weight", dtype), self._w(f"{p}.final_layer_norm.bias", dtype), 1e-5)
            h = F.gelu(F.linear(h, self._w(f"{p}.fc1.weight", dtype), self._w(f"{p}.fc1.bias", dtype)))
            h = res + F.linear(h, self._w(f"{p}.fc2.weight", dtype), self._w(f"{p}.fc2.bias", dtype))
            if collect_stages:
                stages[2 + i] = h.float().cpu().numpy()

        h = F.layer_norm(h, (896,), self._w("thinker.audio_tower.ln_post.weight", dtype), self._w("thinker.audio_tower.ln_post.bias", dtype), 1e-5)
        h = F.gelu(F.linear(h, self._w("thinker.audio_tower.proj1.weight", dtype), self._w("thinker.audio_tower.proj1.bias", dtype)))
        h = F.linear(h, self._w("thinker.audio_tower.proj2.weight", dtype), self._w("thinker.audio_tower.proj2.bias", dtype))
        if collect_stages:
            stages[20] = h.float().cpu().numpy()
            return h, stages
        return h

    def _rms_norm(self, x: Any, w: Any) -> Any:
        import torch
        xf = x.float()
        return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.rms_eps)).to(x.dtype)

    def _apply_neox_rope(self, x: Any, positions: Any) -> Any:
        import torch
        half = x.shape[-1] // 2
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, half, dtype=torch.float64, device=self.dev) * 2.0 / x.shape[-1]))
        angles = positions.double()[:, None] * inv_freq[None, :]
        cos = torch.cos(angles).to(x.dtype)[:, None, :]
        sin = torch.sin(angles).to(x.dtype)[:, None, :]
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)

    def decode_logits(
        self, token_ids: np.ndarray, audio_embeds: Any | None = None, audio_pad_id: int = 151676, *, dtype: Any | None = None
    ) -> Any:
        import torch
        import torch.nn.functional as F

        if dtype is None:
            dtype = torch.bfloat16
        ids_t = torch.from_numpy(token_ids.astype(np.int64)).to(self.dev)
        h = F.embedding(ids_t, self._w("thinker.model.embed_tokens.weight", dtype))
        if audio_embeds is not None:
            pad_mask = ids_t == audio_pad_id
            h = h.clone()
            h[pad_mask] = audio_embeds.to(device=self.dev, dtype=dtype)
        seq = int(h.shape[0])
        pos = torch.arange(seq, device=self.dev)
        causal_mask = torch.triu(torch.full((seq, seq), float("-inf"), device=self.dev), diagonal=1)
        for i in range(DEC_LAYERS):
            p = f"thinker.model.layers.{i}"
            res = h
            xn = self._rms_norm(h, self._w(f"{p}.input_layernorm.weight", dtype))
            q = F.linear(xn, self._w(f"{p}.self_attn.q_proj.weight", dtype)).view(seq, DEC_Q_HEADS, DEC_HEAD_DIM)
            k = F.linear(xn, self._w(f"{p}.self_attn.k_proj.weight", dtype)).view(seq, DEC_KV_HEADS, DEC_HEAD_DIM)
            v = F.linear(xn, self._w(f"{p}.self_attn.v_proj.weight", dtype)).view(seq, DEC_KV_HEADS, DEC_HEAD_DIM)
            q = self._apply_neox_rope(self._rms_norm(q, self._w(f"{p}.self_attn.q_norm.weight", dtype)), pos)
            k = self._apply_neox_rope(self._rms_norm(k, self._w(f"{p}.self_attn.k_norm.weight", dtype)), pos)
            k_rep = k.repeat_interleave(DEC_Q_HEADS // DEC_KV_HEADS, dim=1)
            v_rep = v.repeat_interleave(DEC_Q_HEADS // DEC_KV_HEADS, dim=1)
            scores = torch.matmul(q.transpose(0, 1).float(), k_rep.transpose(0, 1).float().transpose(-2, -1)) * (DEC_HEAD_DIM ** -0.5)
            probs = torch.softmax(scores + causal_mask[None, :, :], dim=-1).to(dtype)
            ctx = torch.matmul(probs, v_rep.transpose(0, 1)).transpose(0, 1).contiguous().view(seq, DEC_Q_HEADS * DEC_HEAD_DIM)
            h = res + F.linear(ctx, self._w(f"{p}.self_attn.o_proj.weight", dtype))
            res = h
            xn = self._rms_norm(h, self._w(f"{p}.post_attention_layernorm.weight", dtype))
            mid = F.silu(F.linear(xn, self._w(f"{p}.mlp.gate_proj.weight", dtype))) * F.linear(xn, self._w(f"{p}.mlp.up_proj.weight", dtype))
            h = res + F.linear(mid, self._w(f"{p}.mlp.down_proj.weight", dtype))
        h_last = self._rms_norm(h[-1:], self._w("thinker.model.norm.weight", dtype))
        lm_key = "thinker.lm_head.weight" if "thinker.lm_head.weight" in self.sd_bf16 else "thinker.model.embed_tokens.weight"
        return F.linear(h_last.float(), self._w(lm_key, torch.float32))[0]

    def rollout_greedy(
        self,
        prompt_ids: np.ndarray,
        audio_embeds: Any | None,
        n_steps: int,
        *,
        audio_pad_id: int = 151676,
        dtype: Any | None = None,
    ) -> tuple[np.ndarray, list[int]]:
        """KV-cached exact greedy rollout (returns first-step FP32 logits + up to `n_steps` tokens).
        Supports 60 s (`seq ~ 795`) and 300 s (`seq ~ 3915`) sequences cleanly in both FP32 & BF16."""
        import torch
        import torch.nn.functional as F

        if dtype is None:
            dtype = torch.bfloat16
        ids_t = torch.from_numpy(prompt_ids.astype(np.int64)).to(self.dev)
        h = F.embedding(ids_t, self._w("thinker.model.embed_tokens.weight", dtype))
        if audio_embeds is not None:
            pad_mask = ids_t == audio_pad_id
            h = h.clone()
            h[pad_mask] = audio_embeds.to(device=self.dev, dtype=dtype)
        seq = int(h.shape[0])
        pos = torch.arange(seq, device=self.dev)
        k_caches: list[Any] = []
        v_caches: list[Any] = []
        attn_scale = DEC_HEAD_DIM ** -0.5

        for i in range(DEC_LAYERS):
            p = f"thinker.model.layers.{i}"
            res = h
            xn = self._rms_norm(h, self._w(f"{p}.input_layernorm.weight", dtype))
            q = F.linear(xn, self._w(f"{p}.self_attn.q_proj.weight", dtype)).view(seq, DEC_Q_HEADS, DEC_HEAD_DIM)
            k = F.linear(xn, self._w(f"{p}.self_attn.k_proj.weight", dtype)).view(seq, DEC_KV_HEADS, DEC_HEAD_DIM)
            v = F.linear(xn, self._w(f"{p}.self_attn.v_proj.weight", dtype)).view(seq, DEC_KV_HEADS, DEC_HEAD_DIM)
            q = self._apply_neox_rope(self._rms_norm(q, self._w(f"{p}.self_attn.q_norm.weight", dtype)), pos)
            k = self._apply_neox_rope(self._rms_norm(k, self._w(f"{p}.self_attn.k_norm.weight", dtype)), pos)
            k_caches.append(k)
            v_caches.append(v)
            k_rep = k.repeat_interleave(DEC_Q_HEADS // DEC_KV_HEADS, dim=1)
            v_rep = v.repeat_interleave(DEC_Q_HEADS // DEC_KV_HEADS, dim=1)
            # Chunk query rows for long 300 s sequences to bound attention score memory cleanly.
            ctx_chunks = []
            q_t = q.transpose(0, 1)  # [H, S, D]
            k_t = k_rep.transpose(0, 1).transpose(-2, -1)  # [H, D, S]
            v_t = v_rep.transpose(0, 1)  # [H, S, D]
            for qs in range(0, seq, 512):
                qe = min(qs + 512, seq)
                q_idx = torch.arange(qs, qe, device=self.dev)[:, None]
                k_idx = torch.arange(0, qe, device=self.dev)[None, :]
                cmask = torch.where(k_idx > q_idx, float("-inf"), 0.0)
                sc = torch.matmul(q_t[:, qs:qe, :].float(), k_t[:, :, :qe].float()) * attn_scale
                pr = torch.softmax(sc + cmask[None, :, :], dim=-1).to(dtype)
                ctx_chunks.append(torch.matmul(pr, v_t[:, :qe, :]).transpose(0, 1).contiguous().view(qe - qs, DEC_Q_HEADS * DEC_HEAD_DIM))
            ctx = torch.cat(ctx_chunks, dim=0)
            h = res + F.linear(ctx, self._w(f"{p}.self_attn.o_proj.weight", dtype))
            res = h
            xn = self._rms_norm(h, self._w(f"{p}.post_attention_layernorm.weight", dtype))
            mid = F.silu(F.linear(xn, self._w(f"{p}.mlp.gate_proj.weight", dtype))) * F.linear(xn, self._w(f"{p}.mlp.up_proj.weight", dtype))
            h = res + F.linear(mid, self._w(f"{p}.mlp.down_proj.weight", dtype))

        lm_key = "thinker.lm_head.weight" if "thinker.lm_head.weight" in self.sd_bf16 else "thinker.model.embed_tokens.weight"
        lm_w = self._w(lm_key, torch.float32)
        h_last = self._rms_norm(h[-1:], self._w("thinker.model.norm.weight", dtype))
        logits0_t = F.linear(h_last.float(), lm_w)[0]
        logits0 = logits0_t.cpu().numpy()
        cur = int(torch.argmax(logits0_t).item())
        gen = [cur]

        for step in range(n_steps - 1):
            if cur in (151643, 151645):
                break
            tid = torch.tensor([cur], dtype=torch.int64, device=self.dev)
            h = F.embedding(tid, self._w("thinker.model.embed_tokens.weight", dtype))
            p_pos = torch.tensor([seq + step], dtype=torch.int64, device=self.dev)
            for i in range(DEC_LAYERS):
                p = f"thinker.model.layers.{i}"
                res = h
                xn = self._rms_norm(h, self._w(f"{p}.input_layernorm.weight", dtype))
                q = F.linear(xn, self._w(f"{p}.self_attn.q_proj.weight", dtype)).view(1, DEC_Q_HEADS, DEC_HEAD_DIM)
                k = F.linear(xn, self._w(f"{p}.self_attn.k_proj.weight", dtype)).view(1, DEC_KV_HEADS, DEC_HEAD_DIM)
                v = F.linear(xn, self._w(f"{p}.self_attn.v_proj.weight", dtype)).view(1, DEC_KV_HEADS, DEC_HEAD_DIM)
                q = self._apply_neox_rope(self._rms_norm(q, self._w(f"{p}.self_attn.q_norm.weight", dtype)), p_pos)
                k = self._apply_neox_rope(self._rms_norm(k, self._w(f"{p}.self_attn.k_norm.weight", dtype)), p_pos)
                k_caches[i] = torch.cat([k_caches[i], k], dim=0)
                v_caches[i] = torch.cat([v_caches[i], v], dim=0)
                k_rep = k_caches[i].repeat_interleave(DEC_Q_HEADS // DEC_KV_HEADS, dim=1)
                v_rep = v_caches[i].repeat_interleave(DEC_Q_HEADS // DEC_KV_HEADS, dim=1)
                sc = torch.matmul(q.transpose(0, 1).float(), k_rep.transpose(0, 1).float().transpose(-2, -1)) * attn_scale
                pr = torch.softmax(sc, dim=-1).to(dtype)
                ctx = torch.matmul(pr, v_rep.transpose(0, 1)).transpose(0, 1).contiguous().view(1, DEC_Q_HEADS * DEC_HEAD_DIM)
                h = res + F.linear(ctx, self._w(f"{p}.self_attn.o_proj.weight", dtype))
                res = h
                xn = self._rms_norm(h, self._w(f"{p}.post_attention_layernorm.weight", dtype))
                mid = F.silu(F.linear(xn, self._w(f"{p}.mlp.gate_proj.weight", dtype))) * F.linear(xn, self._w(f"{p}.mlp.up_proj.weight", dtype))
                h = res + F.linear(mid, self._w(f"{p}.mlp.down_proj.weight", dtype))
            h_last = self._rms_norm(h, self._w("thinker.model.norm.weight", dtype))
            cur = int(torch.argmax(F.linear(h_last.float(), lm_w)[0]).item())
            gen.append(cur)

        return logits0, gen


def run_oracle_verification(
    native_lib: Path,
    snapshot: Path,
    speech_wav: Path,
    device: int,
    *,
    speech_zh_wav: Path | None = None,
    check_edge_cases: bool = False,
) -> None:
    """Verify Mel, AuT [T_out, 1024] (including 60 s and 300 s unsplit), multi-chunk
    decoder prefill & greedy token parity, host page-table bounds checks, and all-4-row
    bitwise decode_batch_1 == decode_batch_4 against StandaloneTorchQwen3AsrOracle
    (both strict IEEE-754 FP32 and Torch BF16)."""
    import torch

    torch.cuda.set_device(device)
    wav_np, sr = _load_audio_mono_f32(speech_wav)
    if sr != 16000:
        wav_np = _resample_mono_f32(wav_np, sr, 16000)
    assert wav_np.size > 0 and np.max(np.abs(wav_np)) > 1e-4, "speech_wav must contain real speech audio"

    # Tile real speech cleanly to cover T=30000 (300 s = 4,800,000 samples) without synthetic zeros
    reps = (MAX_SAMPLES_300S + wav_np.size - 1) // wav_np.size
    real_speech_300s = np.tile(wav_np, reps)[:MAX_SAMPLES_300S].astype(np.float32)

    lib = ctypes.CDLL(str(native_lib))
    _bind_native_lib(lib)
    cuda = ctypes.CDLL("libcuda.so.1")
    _bind_cuda_driver(cuda)
    aspec, audio_buf, dspec, dec_buf, tied = pack_checkpoint_arenas(snapshot, pool_tokens=8192)
    assert tied, "Expected Qwen/Qwen3-ASR-0.6B embed_tokens and lm_head to be byte-identical"

    aledger = AudioLedger()
    assert lib.cuteafd_qwen3_asr_audio_required(ctypes.byref(aspec), ctypes.byref(aledger)) == 0
    dledger = DecoderLedger()
    assert lib.cuteafd_qwen3_asr_decoder_required(ctypes.byref(dspec), ctypes.byref(dledger)) == 0
    print(
        f"[ADMIT] tied={tied} weights={(aledger.weights + dledger.weights)/1048576:.2f} MiB "
        f"kv={dledger.kv/1048576:.2f} MiB workspace={(aledger.workspace_total + dledger.workspace_total)/1048576:.2f} MiB "
        f"(cufft_est={aledger.fft_workspace} B, slab={aledger.aliased_slab_bytes/1048576:.2f} MiB)"
    )

    a_owner = ctypes.c_void_p()
    a_tags = MediaTags(1, b"sidecar/qwen3-asr/weights", 3, b"sidecar/qwen3-asr/workspace")
    assert lib.cuteafd_qwen3_asr_audio_create(
        ctypes.byref(aspec), device, aledger.weights + aledger.workspace_total,
        ctypes.byref(a_tags), ctypes.byref(a_owner),
    ) == 0
    assert lib.cuteafd_qwen3_asr_audio_upload_weights(
        a_owner, (ctypes.c_ubyte * len(audio_buf)).from_buffer(audio_buf), len(audio_buf)
    ) == 0

    d_owner = ctypes.c_void_p()
    d_tags = DecoderTags(1, b"sidecar/qwen3-asr/weights", 2, b"sidecar/qwen3-asr/kv", 3, b"sidecar/qwen3-asr/workspace")
    assert lib.cuteafd_qwen3_asr_decoder_create(
        ctypes.byref(dspec), device, dledger.weights + dledger.kv + dledger.workspace_total,
        ctypes.byref(d_tags), ctypes.byref(d_owner),
    ) == 0
    assert lib.cuteafd_qwen3_asr_decoder_upload_weights(
        d_owner, (ctypes.c_ubyte * len(dec_buf)).from_buffer(dec_buf), len(dec_buf)
    ) == 0

    try:
        fe = None
        try:
            from transformers import WhisperFeatureExtractor  # type: ignore[import-not-found]
            fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, chunk_length=30, n_fft=400)
        except ImportError:
            print("[ORACLE] Using standalone torch.stft + Slaney mel oracle (transformers not installed)")
        standalone_oracle = StandaloneTorchQwen3AsrOracle(snapshot, device)
        print("[ORACLE] Validating against StandaloneTorchQwen3AsrOracle (IEEE FP32 + Torch BF16, 104-tok block-diagonal window attention)")

        failures: list[str] = []
        for t_frames in (1, 99, 100, 101, 799, 800, 801, 3000, 6000, 30000):
            n_samples = max(240, t_frames * 160) if t_frames == 1 else t_frames * 160
            pcm = np.ascontiguousarray(real_speech_300s[:n_samples], dtype=np.float32)
            t_out = output_tokens_for_mel_frames(n_samples // 160)
            host_out = np.empty((t_out, 1024), dtype=np.uint16)
            captured_mel: dict[str, np.ndarray] = {}
            capture_all_stages = (t_frames == 800)
            captured_stages: dict[int, np.ndarray] = {}

            @AUDIO_OBSERVER_CB
            def observer(_ctx, stage, dev_ptr, rows, width, is_bf16):
                if stage == 0 and is_bf16 == 0:
                    arr = np.empty((rows, width), dtype=np.float32)
                    assert cuda.cuMemcpyDtoH_v2(ctypes.c_void_p(arr.ctypes.data), ctypes.c_uint64(dev_ptr), ctypes.c_size_t(arr.nbytes)) == 0
                    captured_mel["mel"] = arr
                elif capture_all_stages and is_bf16 == 1 and stage >= 1:
                    raw_u16 = np.empty((rows, width), dtype=np.uint16)
                    assert cuda.cuMemcpyDtoH_v2(ctypes.c_void_p(raw_u16.ctypes.data), ctypes.c_uint64(dev_ptr), ctypes.c_size_t(raw_u16.nbytes)) == 0
                    captured_stages[stage] = torch.from_numpy(raw_u16).view(torch.bfloat16).float().numpy()
                return 0

            rc = lib.cuteafd_qwen3_asr_audio_encode(
                a_owner,
                pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                ctypes.c_uint32(n_samples),
                host_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                ctypes.c_uint64(host_out.nbytes),
                observer,
                None,
            )
            assert rc == 0, f"audio_encode failed at T={t_frames}: {rc}"

            # 1. Verify Mel vs WhisperFeatureExtractor / standalone torch.stft Slaney oracle (float64 cos)
            hf_mel = _whisper_log_mel_oracle(pcm, hf_fe=fe)
            native_mel = np.ascontiguousarray(captured_mel["mel"].T)  # [128, T]
            mel_max_abs = float(np.max(np.abs(native_mel.astype(np.float64) - hf_mel.astype(np.float64))))
            mel_cos = _cosine_f64(native_mel, hf_mel)
            mel_ok = mel_max_abs <= 1e-4 and mel_cos >= 0.999999
            if not mel_ok:
                top3 = _format_top_mismatches(native_mel, hf_mel, ("bin", "frame"))
                msg = f"Mel mismatch at T={t_frames}: max_abs={mel_max_abs:.3e}, cos={mel_cos:.9f} | top3: {top3}"
                print(f"[FAIL] {msg}")
                failures.append(msg)

            # 2. Verify AuT [T_out, 1024] finiteness AND numerical parity against BOTH strict F32
            #    oracle AND Torch BF16 oracle at EVERY length up to T=30000 (300 s unsplit)!
            nat_f32 = torch.from_numpy(host_out).view(torch.bfloat16).float().numpy()
            if not np.isfinite(nat_f32).all():
                msg = f"Non-finite AuT output at T={t_frames} (T_out={t_out})"
                print(f"[FAIL] {msg}")
                failures.append(msg)
                continue

            with torch.no_grad():
                feat_f32 = torch.from_numpy(hf_mel).to(device=f"cuda:{device}", dtype=torch.float32)
                if capture_all_stages:
                    ref_f32_t, f32_stages = standalone_oracle.encode_aut(feat_f32, dtype=torch.float32, collect_stages=True)
                    ref_bf16_t, bf16_stages = standalone_oracle.encode_aut(feat_f32, dtype=torch.bfloat16, collect_stages=True)
                else:
                    ref_f32_t = standalone_oracle.encode_aut(feat_f32, dtype=torch.float32)
                    ref_bf16_t = standalone_oracle.encode_aut(feat_f32, dtype=torch.bfloat16)
                ref_f32 = ref_f32_t.float().cpu().numpy()
                ref_bf16 = ref_bf16_t.float().cpu().numpy()
                del feat_f32, ref_f32_t, ref_bf16_t

            nat_vs_f32_max = float(np.max(np.abs(nat_f32.astype(np.float64) - ref_f32.astype(np.float64))))
            nat_vs_f32_cos = _cosine_f64(nat_f32, ref_f32)
            bf16_vs_f32_max = float(np.max(np.abs(ref_bf16.astype(np.float64) - ref_f32.astype(np.float64))))
            bf16_vs_f32_cos = _cosine_f64(ref_bf16, ref_f32)
            nat_vs_bf16_max = float(np.max(np.abs(nat_f32.astype(np.float64) - ref_bf16.astype(np.float64))))
            nat_vs_bf16_cos = _cosine_f64(nat_f32, ref_bf16)

            # Native BF16 passes if it clears tight absolute bar OR stays on par with Torch BF16 vs F32 oracle.
            aut_ok = (nat_vs_f32_cos >= 0.9995 and nat_vs_f32_max <= 2e-2) or (
                nat_vs_f32_cos >= bf16_vs_f32_cos - 5e-4
                and nat_vs_f32_max <= max(2e-2, 1.5 * bf16_vs_f32_max)
            )
            tag = "PASS" if (mel_ok and aut_ok) else "FAIL"
            print(
                f"[ORACLE {tag}] T={t_frames:5d} T_out={t_out:4d}: "
                f"mel={mel_max_abs:.2e}/{mel_cos:.9f} | "
                f"nat_vs_f32={nat_vs_f32_max:.2e}/{nat_vs_f32_cos:.6f} | "
                f"tbf16_vs_f32={bf16_vs_f32_max:.2e}/{bf16_vs_f32_cos:.6f} | "
                f"nat_vs_tbf16={nat_vs_bf16_max:.2e}/{nat_vs_bf16_cos:.6f}"
            )
            if capture_all_stages:
                print(f"[STAGE BISECT T={t_frames}] stage: nat_vs_f32(max/cos) | tbf16_vs_f32(max/cos)")
                for st in sorted(captured_stages.keys()):
                    n_s = captured_stages[st]
                    f_s = f32_stages[st]
                    b_s = bf16_stages[st]
                    nm = float(np.max(np.abs(n_s.astype(np.float64) - f_s.astype(np.float64))))
                    nc = _cosine_f64(n_s, f_s)
                    bm = float(np.max(np.abs(b_s.astype(np.float64) - f_s.astype(np.float64))))
                    bc = _cosine_f64(b_s, f_s)
                    print(f"  stage {st:2d}: nat_vs_f32={nm:.3e}/{nc:.6f} | tbf16_vs_f32={bm:.3e}/{bc:.6f}")
            if not aut_ok:
                top3 = _format_top_mismatches(nat_f32, ref_f32, ("tok", "dim"))
                msg = (
                    f"AuT mismatch at T={t_frames}: nat_vs_f32={nat_vs_f32_cos:.6f}/{nat_vs_f32_max:.3e} "
                    f"(tbf16_vs_f32={bf16_vs_f32_cos:.6f}/{bf16_vs_f32_max:.3e}) | top3: {top3}"
                )
                print(f"[FAIL] {msg}")
                failures.append(msg)
            torch.cuda.empty_cache()

        # 3A. Isolated Decoder Verification (exact same inputs -> separates decoder precision from AuT drift!)
        id_to_tok = _load_id_to_token(snapshot)
        eval_samples = min(wav_np.size, 16000 * 5)
        eval_pcm = np.ascontiguousarray(wav_np[:eval_samples], dtype=np.float32)
        eval_t_out = output_tokens_for_mel_frames(eval_samples // 160)
        speech_prompt = np.array(
            [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
            + [151676] * eval_t_out
            + [151670, 151645, 198, 151644, 77091, 198],
            dtype=np.uint32,
        )
        pt_speech = np.arange((len(speech_prompt) + 63) // 64 + 2, dtype=np.int32)

        with torch.no_grad():
            hf_mel_eval = torch.from_numpy(_whisper_log_mel_oracle(eval_pcm, hf_fe=fe)).to(device=f"cuda:{device}", dtype=torch.float32)
            f32_aut_eval = standalone_oracle.encode_aut(hf_mel_eval, dtype=torch.float32)
            bf16_aut_eval = standalone_oracle.encode_aut(hf_mel_eval, dtype=torch.bfloat16)
            shared_aut_bf16 = f32_aut_eval.to(torch.bfloat16).contiguous()

            # (i) Isolated text-only decoder check (comparable to #1293 Qwen3-0.6B decoder check)
            txt_prompt = np.array([151644, 8948, 198, 151645, 198, 151644, 872, 198, 151645, 198, 151644, 77091, 198], dtype=np.uint32)
            pt_txt = np.arange(4, dtype=np.int32)
            txt_nat_tok = ctypes.c_uint32(0)
            txt_nat_logits = np.zeros(DEC_VOCAB, dtype=np.float32)
            assert lib.cuteafd_qwen3_asr_decoder_prefill(
                d_owner, txt_prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(txt_prompt),
                151676, None, 0, None, pt_txt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(pt_txt), ctypes.byref(txt_nat_tok), txt_nat_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ) == 0
            txt_f32_logits = standalone_oracle.decode_logits(txt_prompt, dtype=torch.float32).cpu().numpy()
            txt_bf16_logits = standalone_oracle.decode_logits(txt_prompt, dtype=torch.bfloat16).cpu().numpy()
            txt_nat_cos = _cosine_f64(txt_nat_logits, txt_f32_logits)
            txt_nat_max = float(np.max(np.abs(txt_nat_logits.astype(np.float64) - txt_f32_logits.astype(np.float64))))
            txt_bf16_cos = _cosine_f64(txt_bf16_logits, txt_f32_logits)
            txt_bf16_max = float(np.max(np.abs(txt_bf16_logits.astype(np.float64) - txt_f32_logits.astype(np.float64))))
            txt_ok = (
                int(txt_nat_tok.value) == int(np.argmax(txt_f32_logits))
                and (txt_nat_cos >= 0.9995 or txt_nat_cos >= txt_bf16_cos - 5e-4)
                and txt_nat_max <= max(0.25, 1.25 * txt_bf16_max)
            )
            print(
                f"[ISOLATED DECODER TEXT {'PASS' if txt_ok else 'FAIL'}] "
                f"nat_vs_f32={txt_nat_max:.3e}/{txt_nat_cos:.6f} | "
                f"tbf16_vs_f32={txt_bf16_max:.3e}/{txt_bf16_cos:.6f} | "
                f"tok={txt_nat_tok.value}/{int(np.argmax(txt_f32_logits))}"
            )
            if not txt_ok:
                failures.append(
                    f"Isolated text decoder mismatch: nat_vs_f32={txt_nat_cos:.6f}/{txt_nat_max:.3e} "
                    f"(tbf16_vs_f32={txt_bf16_cos:.6f}/{txt_bf16_max:.3e})"
                )

            # (ii) Isolated speech decoder check (feeding IDENTICAL shared_aut_bf16 to Native, Torch BF16, Torch F32)
            iso_nat_tok = ctypes.c_uint32(0)
            iso_nat_logits = np.zeros(DEC_VOCAB, dtype=np.float32)
            torch.cuda.synchronize()
            assert lib.cuteafd_qwen3_asr_decoder_prefill(
                d_owner, speech_prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(speech_prompt),
                151676, ctypes.c_void_p(shared_aut_bf16.data_ptr()), eval_t_out, None,
                pt_speech.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(pt_speech),
                ctypes.byref(iso_nat_tok), iso_nat_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ) == 0
            iso_f32_logits = standalone_oracle.decode_logits(speech_prompt, audio_embeds=shared_aut_bf16, dtype=torch.float32).cpu().numpy()
            iso_bf16_logits = standalone_oracle.decode_logits(speech_prompt, audio_embeds=shared_aut_bf16, dtype=torch.bfloat16).cpu().numpy()
            iso_nat_cos = _cosine_f64(iso_nat_logits, iso_f32_logits)
            iso_nat_max = float(np.max(np.abs(iso_nat_logits.astype(np.float64) - iso_f32_logits.astype(np.float64))))
            iso_bf16_cos = _cosine_f64(iso_bf16_logits, iso_f32_logits)
            iso_bf16_max = float(np.max(np.abs(iso_bf16_logits.astype(np.float64) - iso_f32_logits.astype(np.float64))))
            iso_ok = (
                np.isfinite(iso_nat_logits).all()
                and int(iso_nat_tok.value) == int(np.argmax(iso_f32_logits))
                and (iso_nat_cos >= 0.9985 or iso_nat_cos >= iso_bf16_cos - 5e-4)
                and iso_nat_max <= max(0.90, 1.35 * iso_bf16_max)
            )
            print(
                f"[ISOLATED DECODER SPEECH {'PASS' if iso_ok else 'FAIL'}] "
                f"nat_vs_f32={iso_nat_max:.3e}/{iso_nat_cos:.6f} | "
                f"tbf16_vs_f32={iso_bf16_max:.3e}/{iso_bf16_cos:.6f} | "
                f"tok={iso_nat_tok.value}/{int(np.argmax(iso_f32_logits))}"
            )
            if not iso_ok:
                failures.append(
                    f"Isolated speech decoder mismatch: nat_vs_f32={iso_nat_cos:.6f}/{iso_nat_max:.3e} "
                    f"(tbf16_vs_f32={iso_bf16_cos:.6f}/{iso_bf16_max:.3e})"
                )

        # 3B. End-to-end AuT + Qwen3-0.6B decoder greedy logits & 16-step rollout vs F32 & Torch BF16 oracles
        assert lib.cuteafd_qwen3_asr_audio_encode(
            a_owner, eval_pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_uint32(eval_samples),
            None, ctypes.c_uint64(0), AUDIO_OBSERVER_CB(0), None,
        ) == 0
        audio_dev_ptr = ctypes.c_void_p()
        audio_stream = ctypes.c_void_p()
        assert lib.cuteafd_qwen3_asr_audio_output_ptr(
            a_owner, ctypes.byref(audio_dev_ptr), ctypes.byref(audio_stream)
        ) == 0
        nat_tok0 = ctypes.c_uint32(0)
        nat_logits = np.zeros(DEC_VOCAB, dtype=np.float32)
        assert lib.cuteafd_qwen3_asr_decoder_prefill(
            d_owner, speech_prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(speech_prompt),
            151676, audio_dev_ptr, eval_t_out, audio_stream,
            pt_speech.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(pt_speech),
            ctypes.byref(nat_tok0), nat_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ) == 0
        with torch.no_grad():
            e2e_f32_logits = standalone_oracle.decode_logits(speech_prompt, audio_embeds=f32_aut_eval, dtype=torch.float32).cpu().numpy()
            e2e_bf16_logits = standalone_oracle.decode_logits(speech_prompt, audio_embeds=bf16_aut_eval, dtype=torch.bfloat16).cpu().numpy()
        f32_tok0 = int(np.argmax(e2e_f32_logits))
        bf16_tok0 = int(np.argmax(e2e_bf16_logits))
        e2e_nat_vs_f32_cos = _cosine_f64(nat_logits, e2e_f32_logits)
        e2e_nat_vs_f32_max = float(np.max(np.abs(nat_logits.astype(np.float64) - e2e_f32_logits.astype(np.float64))))
        e2e_bf16_vs_f32_cos = _cosine_f64(e2e_bf16_logits, e2e_f32_logits)
        e2e_bf16_vs_f32_max = float(np.max(np.abs(e2e_bf16_logits.astype(np.float64) - e2e_f32_logits.astype(np.float64))))

        nat_gen = [int(nat_tok0.value)]
        cur_tok = int(nat_tok0.value)
        for step in range(15):
            if cur_tok in (151643, 151645):
                break
            in_t = np.array([cur_tok], dtype=np.uint32)
            in_p = np.array([len(speech_prompt) + step], dtype=np.int32)
            out_t = np.zeros(1, dtype=np.uint32)
            assert lib.cuteafd_qwen3_asr_decoder_decode_batch(
                d_owner, in_t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                in_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                pt_speech.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1, len(pt_speech), out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), None,
            ) == 0
            cur_tok = int(out_t[0])
            nat_gen.append(cur_tok)

        def rollout_oracle(aut_emb: Any, dt: Any, tok0: int, n_steps: int) -> list[int]:
            gen = [tok0]
            with torch.no_grad():
                seq_ids = speech_prompt.tolist() + [tok0]
                for _ in range(n_steps - 1):
                    if gen[-1] in (151643, 151645):
                        break
                    nxt = int(torch.argmax(standalone_oracle.decode_logits(np.array(seq_ids, dtype=np.uint32), audio_embeds=aut_emb, dtype=dt)).item())
                    gen.append(nxt)
                    seq_ids.append(nxt)
            return gen

        f32_gen = rollout_oracle(f32_aut_eval, torch.float32, f32_tok0, len(nat_gen))
        bf16_gen = rollout_oracle(bf16_aut_eval, torch.bfloat16, bf16_tok0, len(nat_gen))
        def fmt_preview(ids: list[int]) -> str:
            return _decode_qwen2_tokens(ids, id_to_tok)

        exact_16 = (nat_gen == f32_gen) and (nat_gen == bf16_gen)
        near_tie_note = ""
        rollout_ok = exact_16
        if not exact_16 and int(nat_tok0.value) == f32_tok0:
            # Adjudicate a greedy rollout divergence strictly: accept ONLY if the first
            # diverging step is a verified sub-BF16-noise F32 near-tie (f32_margin <= 0.25),
            # Native step logits match F32 with cos >= 0.999, top-2 sets are exact swaps,
            # and teacher-forced remaining steps continue matching F32!
            div_step = next(
                (i for i in range(min(len(nat_gen), len(f32_gen))) if nat_gen[i] != f32_gen[i]),
                None,
            )
            if div_step is not None and div_step > 0:
                # Re-prefill native cleanly and replay the shared F32 prefix up to div_step
                # to inspect exact same-context logits at div_step and verify post-tie steps.
                # Execute native calls unconditionally (never inside `assert`, which `python -O` strips!).
                rc = lib.cuteafd_qwen3_asr_decoder_prefill(
                    d_owner, speech_prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(speech_prompt),
                    151676, audio_dev_ptr, eval_t_out, audio_stream,
                    pt_speech.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(pt_speech),
                    ctypes.byref(nat_tok0), None,
                )
                if rc != 0:
                    raise RuntimeError(f"near-tie replay decoder_prefill failed with rc={rc}")
                div_nat_logits = np.zeros(DEC_VOCAB, dtype=np.float32)
                post_tie_matches = 0
                post_tie_total = 0
                for st in range(len(f32_gen) - 1):
                    in_t = np.array([f32_gen[st]], dtype=np.uint32)
                    in_p = np.array([len(speech_prompt) + st], dtype=np.int32)
                    out_t = np.zeros(1, dtype=np.uint32)
                    lg_ptr = (
                        div_nat_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                        if (st + 1 == div_step)
                        else None
                    )
                    rc = lib.cuteafd_qwen3_asr_decoder_decode_batch(
                        d_owner, in_t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                        in_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        pt_speech.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        1, len(pt_speech), out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), lg_ptr,
                    )
                    if rc != 0:
                        raise RuntimeError(f"near-tie replay decoder_decode_batch step={st} failed with rc={rc}")
                    if st + 1 > div_step:
                        post_tie_total += 1
                        if int(out_t[0]) == f32_gen[st + 1]:
                            post_tie_matches += 1
                shared_prefix_ids = np.array(speech_prompt.tolist() + f32_gen[:div_step], dtype=np.uint32)
                with torch.no_grad():
                    div_f32_logits = standalone_oracle.decode_logits(shared_prefix_ids, audio_embeds=f32_aut_eval, dtype=torch.float32).cpu().numpy()
                    div_bf16_logits = standalone_oracle.decode_logits(shared_prefix_ids, audio_embeds=bf16_aut_eval, dtype=torch.bfloat16).cpu().numpy()
                f32_top2 = np.argsort(div_f32_logits)[-2:][::-1]
                nat_top2 = np.argsort(div_nat_logits)[-2:][::-1]
                f32_margin = float(div_f32_logits[f32_top2[0]] - div_f32_logits[f32_top2[1]])
                div_cos = _cosine_f64(div_nat_logits, div_f32_logits)
                div_nat_max = float(np.max(np.abs(div_nat_logits.astype(np.float64) - div_f32_logits.astype(np.float64))))
                div_bf16_max = float(np.max(np.abs(div_bf16_logits.astype(np.float64) - div_f32_logits.astype(np.float64))))
                exact_swap = (int(nat_top2[0]) == int(f32_top2[1])) and (int(nat_top2[1]) == int(f32_top2[0]))
                wer_preview = compute_wer(_extract_asr_text(fmt_preview(f32_gen)), _extract_asr_text(fmt_preview(nat_gen)))
                near_tie_ok = (
                    np.isfinite(div_nat_logits).all()
                    and exact_swap
                    and f32_margin <= 0.25
                    and f32_margin < max(div_nat_max, div_bf16_max)
                    and div_cos >= 0.999
                    and div_nat_max <= max(0.75, 1.5 * div_bf16_max)
                    and post_tie_matches == post_tie_total
                    and wer_preview <= 0.15
                )
                near_tie_note = (
                    f" | near_tie(step={div_step}, f32_margin={f32_margin:.4f}, "
                    f"exact_swap={exact_swap}, step_cos={div_cos:.6f}, "
                    f"step_max={div_nat_max:.3f}/{div_bf16_max:.3f}, "
                    f"post_tie={post_tie_matches}/{post_tie_total}, wer={wer_preview*100:.1f}%, "
                    f"ok={near_tie_ok})"
                )
                if near_tie_ok:
                    rollout_ok = True

        dec_ok = (
            int(nat_tok0.value) == f32_tok0
            and rollout_ok
            and e2e_nat_vs_f32_cos >= 0.998
            and e2e_nat_vs_f32_max <= max(1.0, 1.5 * e2e_bf16_vs_f32_max)
        )
        print(
            f"[E2E DECODER {'PASS' if dec_ok else 'FAIL'}] prompt_len={len(speech_prompt)} "
            f"tok0(nat/tbf16/f32)={nat_tok0.value}/{bf16_tok0}/{f32_tok0} | "
            f"nat_vs_f32={e2e_nat_vs_f32_max:.3e}/{e2e_nat_vs_f32_cos:.6f} | "
            f"tbf16_vs_f32={e2e_bf16_vs_f32_max:.3e}/{e2e_bf16_vs_f32_cos:.6f} | "
            f"exact_16={exact_16}{near_tie_note}"
        )
        print(f"  nat_preview  = {fmt_preview(nat_gen)!r}")
        print(f"  tbf16_preview= {fmt_preview(bf16_gen)!r}")
        print(f"  f32_preview  = {fmt_preview(f32_gen)!r}")
        if not dec_ok:
            failures.append(
                f"E2E decoder mismatch: nat_vs_f32={e2e_nat_vs_f32_cos:.6f}/{e2e_nat_vs_f32_max:.3e} "
                f"(tbf16_vs_f32={e2e_bf16_vs_f32_cos:.6f}/{e2e_bf16_vs_f32_max:.3e}), "
                f"exact_f32={nat_gen == f32_gen}, exact_bf16={nat_gen == bf16_gen}"
            )

        def native_transcribe_pcm(pcm_16k: np.ndarray, *, max_steps: int = 32, assistant_prefix: list[int] | None = None) -> list[int]:
            pcm_c = np.ascontiguousarray(pcm_16k, dtype=np.float32)
            t_o = output_tokens_for_mel_frames(pcm_c.size // 160)
            assert lib.cuteafd_qwen3_asr_audio_encode(
                a_owner, pcm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_uint32(pcm_c.size),
                None, ctypes.c_uint64(0), AUDIO_OBSERVER_CB(0), None,
            ) == 0
            a_ptr = ctypes.c_void_p()
            a_str = ctypes.c_void_p()
            assert lib.cuteafd_qwen3_asr_audio_output_ptr(a_owner, ctypes.byref(a_ptr), ctypes.byref(a_str)) == 0
            prefix = assistant_prefix or []
            pr = np.array(
                [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
                + [151676] * t_o
                + [151670, 151645, 198, 151644, 77091, 198]
                + prefix,
                dtype=np.uint32,
            )
            pt = np.arange((len(pr) + max_steps + 63) // 64 + 2, dtype=np.int32)
            t0 = ctypes.c_uint32(0)
            assert lib.cuteafd_qwen3_asr_decoder_prefill(
                d_owner, pr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(pr),
                151676, a_ptr, t_o, a_str,
                pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(pt),
                ctypes.byref(t0), None,
            ) == 0
            out = [int(t0.value)]
            cur = int(t0.value)
            for st in range(max_steps - 1):
                if cur in (151643, 151645):
                    break
                it = np.array([cur], dtype=np.uint32)
                ip = np.array([len(pr) + st], dtype=np.int32)
                ot = np.zeros(1, dtype=np.uint32)
                assert lib.cuteafd_qwen3_asr_decoder_decode_batch(
                    d_owner, it.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    1, len(pt), ot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), None,
                ) == 0
                cur = int(ot[0])
                out.append(cur)
            return out

        # 3C. Optional Chinese speech oracle check (--speech-zh-wav)
        if speech_zh_wav is not None:
            zh_wav, zh_sr = _load_audio_mono_f32(speech_zh_wav)
            zh_16k = _resample_mono_f32(zh_wav, zh_sr, 16000) if zh_sr != 16000 else zh_wav
            zh_nat = native_transcribe_pcm(zh_16k, max_steps=32)
            zh_t_out = output_tokens_for_mel_frames(zh_16k.size // 160)
            zh_prompt = np.array(
                [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
                + [151676] * zh_t_out
                + [151670, 151645, 198, 151644, 77091, 198],
                dtype=np.uint32,
            )
            with torch.no_grad():
                zh_mel = torch.from_numpy(_whisper_log_mel_oracle(zh_16k, hf_fe=fe)).to(device=f"cuda:{device}", dtype=torch.float32)
                zh_aut_f32 = standalone_oracle.encode_aut(zh_mel, dtype=torch.float32)
                zh_aut_bf16 = standalone_oracle.encode_aut(zh_mel, dtype=torch.bfloat16)

                def rollout_zh(aut_e: Any, dt: Any) -> list[int]:
                    ids_seq = zh_prompt.tolist()
                    gen: list[int] = []
                    for _ in range(len(zh_nat)):
                        nxt = int(torch.argmax(standalone_oracle.decode_logits(np.array(ids_seq, dtype=np.uint32), audio_embeds=aut_e, dtype=dt)).item())
                        gen.append(nxt)
                        ids_seq.append(nxt)
                        if nxt in (151643, 151645):
                            break
                    return gen

                zh_f32 = rollout_zh(zh_aut_f32, torch.float32)
                zh_bf16 = rollout_zh(zh_aut_bf16, torch.bfloat16)
            zh_nat_txt = fmt_preview(zh_nat)
            zh_f32_txt = fmt_preview(zh_f32)
            zh_bf16_txt = fmt_preview(zh_bf16)
            zh_ok = (zh_nat == zh_f32) or (zh_nat == zh_bf16)
            print(f"[E2E ZH {'PASS' if zh_ok else 'FAIL'}] steps={len(zh_nat)} exact_f32={zh_nat == zh_f32} exact_bf16={zh_nat == zh_bf16}")
            print(f"  zh_nat  = {zh_nat_txt!r}")
            print(f"  zh_tbf16= {zh_bf16_txt!r}")
            print(f"  zh_f32  = {zh_f32_txt!r}")
            if not zh_ok:
                failures.append(f"Chinese E2E mismatch: nat={zh_nat_txt!r} vs f32={zh_f32_txt!r}")

        # 3D. Optional multi-rate (8/24/44.1/48 kHz) resampling + silence/noise hallucination check (claude #4669 I6, I8)
        if check_edge_cases:
            # Evaluate on full clip (not truncated 8-word prefix) with standard punctuation-normalized WER
            # plus an exact IEEE F32/BF16 oracle cross-check on the resampled 44.1 kHz audio.
            full_en_nat = native_transcribe_pcm(wav_np, max_steps=128)
            base_text = _extract_asr_text(fmt_preview(full_en_nat))
            print(f"[EDGE RATE BASE] 16000 Hz full ({wav_np.size/16000:.2f}s, {len(full_en_nat)} tok): {base_text!r}")
            for rate in (8000, 24000, 44100, 48000):
                rt_pcm = _resample_mono_f32(_resample_mono_f32(wav_np, 16000, rate), rate, 16000)
                rt_ids = native_transcribe_pcm(rt_pcm, max_steps=128)
                rt_text = _extract_asr_text(fmt_preview(rt_ids))
                wer_rt = compute_wer(base_text, rt_text)
                rate_ok = (wer_rt <= 0.05) if rate >= 24000 else (wer_rt <= 0.20)
                print(f"[EDGE RATE {'PASS' if rate_ok else 'FAIL'}] {rate:5d} Hz -> 16 kHz (EN): wer={wer_rt*100:.2f}% text={rt_text!r}")
                if not rate_ok:
                    failures.append(f"Multi-rate EN {rate} Hz WER={wer_rt:.3f} text={rt_text!r} vs base={base_text!r}")

            if speech_zh_wav is not None:
                zh_base_text = _extract_asr_text(zh_nat_txt)
                for rate in (8000, 24000, 44100, 48000):
                    zh_rt = _resample_mono_f32(_resample_mono_f32(zh_16k, 16000, rate), rate, 16000)
                    zh_rt_ids = native_transcribe_pcm(zh_rt, max_steps=32)
                    zh_rt_text = _extract_asr_text(fmt_preview(zh_rt_ids))
                    zh_cer = compute_cer(zh_base_text, zh_rt_text)
                    zh_rate_ok = (zh_cer <= 0.05) if rate >= 24000 else (zh_cer <= 0.25)
                    print(f"[EDGE RATE {'PASS' if zh_rate_ok else 'FAIL'}] {rate:5d} Hz -> 16 kHz (ZH): cer={zh_cer*100:.2f}% text={zh_rt_text!r}")
                    if not zh_rate_ok:
                        failures.append(f"Multi-rate ZH {rate} Hz CER={zh_cer:.3f} text={zh_rt_text!r} vs base={zh_base_text!r}")
                    if rate == 44100:
                        # Cross-check native == IEEE F32/BF16 oracle on the exact resampled 44.1 kHz ZH PCM
                        zh_rt_t_out = output_tokens_for_mel_frames(zh_rt.size // 160)
                        zh_rt_prompt = np.array(
                            [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
                            + [151676] * zh_rt_t_out
                            + [151670, 151645, 198, 151644, 77091, 198],
                            dtype=np.uint32,
                        )
                        with torch.no_grad():
                            zh_rt_mel = torch.from_numpy(_whisper_log_mel_oracle(zh_rt, hf_fe=fe)).to(device=f"cuda:{device}", dtype=torch.float32)
                            zh_rt_aut_f32 = standalone_oracle.encode_aut(zh_rt_mel, dtype=torch.float32)
                            zh_rt_aut_bf16 = standalone_oracle.encode_aut(zh_rt_mel, dtype=torch.bfloat16)

                            def rollout_zh_rt(aut_e: Any, dt: Any) -> list[int]:
                                ids_seq = zh_rt_prompt.tolist()
                                gen: list[int] = []
                                for _ in range(len(zh_rt_ids)):
                                    nxt = int(torch.argmax(standalone_oracle.decode_logits(np.array(ids_seq, dtype=np.uint32), audio_embeds=aut_e, dtype=dt)).item())
                                    gen.append(nxt)
                                    ids_seq.append(nxt)
                                    if nxt in (151643, 151645):
                                        break
                                return gen

                            zh_rt_f32 = rollout_zh_rt(zh_rt_aut_f32, torch.float32)
                            zh_rt_bf16 = rollout_zh_rt(zh_rt_aut_bf16, torch.bfloat16)
                        rt_oracle_ok = (zh_rt_ids == zh_rt_f32) or (zh_rt_ids == zh_rt_bf16)
                        print(f"[EDGE RATE 44.1k ORACLE {'PASS' if rt_oracle_ok else 'FAIL'}] exact_f32={zh_rt_ids == zh_rt_f32} exact_bf16={zh_rt_ids == zh_rt_bf16}")
                        if not rt_oracle_ok:
                            failures.append(f"Multi-rate 44.1 kHz ZH oracle mismatch: nat={fmt_preview(zh_rt_ids)!r} vs f32={fmt_preview(zh_rt_f32)!r}")

            rng = np.random.default_rng(1234)
            edge_non_speech = [
                ("silence", np.full(16000 * 3, 0.0, dtype=np.float32)),
                ("white_noise", (rng.standard_normal(16000 * 3) * 0.05).astype(np.float32)),
            ]
            for label, ns_pcm in edge_non_speech:
                auto_ids = native_transcribe_pcm(ns_pcm, max_steps=32)
                auto_raw = fmt_preview(auto_ids)
                auto_text = _extract_asr_text(auto_raw)
                auto_ok = (auto_text == "")
                print(f"[EDGE HALLUCINATION AUTO {'PASS' if auto_ok else 'FAIL'}] {label:11s} -> raw={auto_raw!r} text={auto_text!r}")
                if not auto_ok:
                    failures.append(f"Auto hallucination on {label}: raw={auto_raw!r}")

                forced_ids = native_transcribe_pcm(ns_pcm, max_steps=32, assistant_prefix=[11528, 6364, 151704])
                forced_raw = fmt_preview(forced_ids)
                forced_eos = any(t in (151643, 151645) for t in forced_ids)
                print(f"[EDGE HALLUCINATION FORCED {'PASS' if forced_eos else 'FAIL'}] {label:11s} -> tokens={len(forced_ids)} eos={forced_eos} raw={forced_raw!r}")
                if not forced_eos:
                    failures.append(f"Forced-English non-speech runaway on {label}: raw={forced_raw!r}")

        # 3E. Multi-chunk 512-token decoder prefill + greedy 16-step rollout at 60 s (T=6000,
        #     T_out=780 -> 2 chunks) and 300 s (T=30000, T_out=3900 -> 8 chunks), exercising
        #     `chunk_audio_start > 0` in `qwen3_asr_decoder.cu` end-to-end vs IEEE FP32 & Torch BF16!
        for dur_s in (60, 300):
            long_samples = dur_s * 16000
            long_pcm = np.ascontiguousarray(real_speech_300s[:long_samples], dtype=np.float32)
            long_t_out = output_tokens_for_mel_frames(long_samples // 160)
            long_prompt = np.array(
                [151644, 8948, 198, 151645, 198, 151644, 872, 198, 151669]
                + [151676] * long_t_out
                + [151670, 151645, 198, 151644, 77091, 198],
                dtype=np.uint32,
            )
            long_chunks = (len(long_prompt) + 511) // 512
            assert long_chunks >= 2, f"expected multi-chunk prefill for {dur_s}s, got {long_chunks}"
            long_pt = np.arange((len(long_prompt) + 32 + 63) // 64 + 2, dtype=np.int32)

            assert lib.cuteafd_qwen3_asr_audio_encode(
                a_owner, long_pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), ctypes.c_uint32(long_samples),
                None, ctypes.c_uint64(0), AUDIO_OBSERVER_CB(0), None,
            ) == 0
            la_ptr = ctypes.c_void_p()
            la_str = ctypes.c_void_p()
            assert lib.cuteafd_qwen3_asr_audio_output_ptr(a_owner, ctypes.byref(la_ptr), ctypes.byref(la_str)) == 0
            lt0 = ctypes.c_uint32(0)
            l_nat_logits = np.zeros(DEC_VOCAB, dtype=np.float32)
            assert lib.cuteafd_qwen3_asr_decoder_prefill(
                d_owner, long_prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(long_prompt),
                151676, la_ptr, long_t_out, la_str,
                long_pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(long_pt),
                ctypes.byref(lt0), l_nat_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ) == 0
            l_nat_gen = [int(lt0.value)]
            cur_lt = int(lt0.value)
            for st in range(15):
                if cur_lt in (151643, 151645):
                    break
                it = np.array([cur_lt], dtype=np.uint32)
                ip = np.array([len(long_prompt) + st], dtype=np.int32)
                ot = np.zeros(1, dtype=np.uint32)
                assert lib.cuteafd_qwen3_asr_decoder_decode_batch(
                    d_owner, it.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                    ip.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    long_pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    1, len(long_pt), ot.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), None,
                ) == 0
                cur_lt = int(ot[0])
                l_nat_gen.append(cur_lt)

            with torch.no_grad():
                l_mel = torch.from_numpy(_whisper_log_mel_oracle(long_pcm, hf_fe=fe)).to(device=f"cuda:{device}", dtype=torch.float32)
                l_aut_f32 = standalone_oracle.encode_aut(l_mel, dtype=torch.float32)
                l_aut_bf16 = standalone_oracle.encode_aut(l_mel, dtype=torch.bfloat16)
                l_f32_logits, l_f32_gen = standalone_oracle.rollout_greedy(long_prompt, l_aut_f32, len(l_nat_gen), dtype=torch.float32)
                l_bf16_logits, l_bf16_gen = standalone_oracle.rollout_greedy(long_prompt, l_aut_bf16, len(l_nat_gen), dtype=torch.bfloat16)
                del l_mel, l_aut_f32, l_aut_bf16
            torch.cuda.empty_cache()

            l_nat_cos = _cosine_f64(l_nat_logits, l_f32_logits)
            l_nat_max = float(np.max(np.abs(l_nat_logits.astype(np.float64) - l_f32_logits.astype(np.float64))))
            l_bf16_cos = _cosine_f64(l_bf16_logits, l_f32_logits)
            l_bf16_max = float(np.max(np.abs(l_bf16_logits.astype(np.float64) - l_f32_logits.astype(np.float64))))
            l_tok_exact = (l_nat_gen == l_f32_gen) or (l_nat_gen == l_bf16_gen)
            l_ok = (
                np.isfinite(l_nat_logits).all()
                and l_tok_exact
                and (l_nat_cos >= 0.998 or l_nat_cos >= l_bf16_cos - 1e-3)
                and l_nat_max <= max(1.0, 1.5 * l_bf16_max)
            )
            print(
                f"[E2E LONG {dur_s:3d}s {'PASS' if l_ok else 'FAIL'}] chunks={long_chunks} prompt_len={len(long_prompt)} "
                f"nat_vs_f32={l_nat_max:.3e}/{l_nat_cos:.6f} | "
                f"tbf16_vs_f32={l_bf16_max:.3e}/{l_bf16_cos:.6f} | "
                f"exact_f32={l_nat_gen == l_f32_gen} exact_bf16={l_nat_gen == l_bf16_gen}"
            )
            print(f"  {dur_s}s nat_preview  = {fmt_preview(l_nat_gen)!r}")
            print(f"  {dur_s}s f32_preview  = {fmt_preview(l_f32_gen)!r}")
            if not l_ok:
                failures.append(
                    f"E2E {dur_s}s multi-chunk mismatch: nat_vs_f32={l_nat_cos:.6f}/{l_nat_max:.3e} "
                    f"(tbf16_vs_f32={l_bf16_cos:.6f}/{l_bf16_max:.3e}), "
                    f"nat={fmt_preview(l_nat_gen)!r} vs f32={fmt_preview(l_f32_gen)!r} / bf16={fmt_preview(l_bf16_gen)!r}"
                )

        # 4. Verify host page-table bounds checks (`[IMPORTANT 7]`) reject negative & >= max_pages IDs
        max_pages = 8192 // DEC_PAGE_SIZE
        base_prompt = np.array([151644, 8948, 198, 151645, 198, 151644, 872, 198, 151645, 198, 151644, 77091, 198], dtype=np.uint32)
        for bad_pid in (-1, max_pages, max_pages + 7):
            bad_pt = np.array([bad_pid, 1, 2, 3], dtype=np.int32)
            dummy_tok = ctypes.c_uint32(0)
            rc_pre = lib.cuteafd_qwen3_asr_decoder_prefill(
                d_owner, base_prompt.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(base_prompt),
                151676, None, 0, None, bad_pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(bad_pt), ctypes.byref(dummy_tok), None,
            )
            assert rc_pre != 0, f"prefill accepted out-of-range page_id={bad_pid}"
            in_t = np.array([100], dtype=np.uint32)
            in_p = np.array([5], dtype=np.int32)
            out_t = np.zeros(1, dtype=np.uint32)
            rc_dec = lib.cuteafd_qwen3_asr_decoder_decode_batch(
                d_owner, in_t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                in_p.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                bad_pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1, len(bad_pt), out_t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), None,
            )
            assert rc_dec != 0, f"decode_batch accepted out-of-range page_id={bad_pid}"
        print(f"[PASS] Host page-table bounds validation rejects negative and >= {max_pages} page IDs")

        # 5. Verify bitwise decode_batch_1 == decode_batch_4 across ALL 4 rows with distinct
        #    prompts, distinct disjoint multi-page tables (including >64-tok 2-page rows!),
        #    distinct positions, and distinct input tokens (`[IMPORTANT 13]`).
        row_prompts = [
            np.array([151644, 8948, 198, 151645, 198, 151644, 872, 198, 151645, 198, 151644, 77091, 198], dtype=np.uint32),
            np.array([151644, 8948, 198, 35, 36, 37, 38, 151645, 198, 151644, 872, 198, 90, 91, 92, 93, 151645, 198, 151644, 77091, 198], dtype=np.uint32),
            np.array([151644, 8948, 198] + [200 + (i % 50) for i in range(56)] + [151645, 198, 151644, 77091, 198, 11528], dtype=np.uint32),
            np.array([151644, 8948, 198] + [400 + (i % 60) for i in range(61)] + [151645, 198, 151644, 77091, 198, 6364], dtype=np.uint32),
        ]
        row_pts = [
            np.array([0, 1, 2, 3], dtype=np.int32),
            np.array([4, 5, 6, 7], dtype=np.int32),
            np.array([10, 11, 12, 13], dtype=np.int32),
            np.array([20, 21, 22, 23], dtype=np.int32),
        ]
        in_toks_list: list[int] = []
        in_pos_list: list[int] = []
        ref_tok1_list: list[int] = []
        ref_logits1_list: list[np.ndarray] = []

        for r in range(4):
            pr = row_prompts[r]
            pt = row_pts[r]
            tok0 = ctypes.c_uint32(0)
            assert lib.cuteafd_qwen3_asr_decoder_prefill(
                d_owner, pr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), len(pr),
                151676, None, 0, None, pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                len(pt), ctypes.byref(tok0), None,
            ) == 0
            in_tok_r = int(tok0.value) if r == 0 else (int(tok0.value) + r * 17) % 10000
            in_pos_r = len(pr)
            in_toks_list.append(in_tok_r)
            in_pos_list.append(in_pos_r)

            in_t1 = np.array([in_tok_r], dtype=np.uint32)
            in_p1 = np.array([in_pos_r], dtype=np.int32)
            out_t1 = np.zeros(1, dtype=np.uint32)
            lg1 = np.zeros(DEC_VOCAB, dtype=np.float32)
            assert lib.cuteafd_qwen3_asr_decoder_decode_batch(
                d_owner,
                in_t1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                in_p1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                pt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                1, len(pt),
                out_t1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                lg1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ) == 0
            ref_tok1_list.append(int(out_t1[0]))
            ref_logits1_list.append(lg1)

        in_tok4 = np.array(in_toks_list, dtype=np.uint32)
        in_pos4 = np.array(in_pos_list, dtype=np.int32)
        pt4 = np.ascontiguousarray(np.vstack(row_pts), dtype=np.int32)
        out_tok4 = np.zeros(4, dtype=np.uint32)
        logits4 = np.zeros((4, DEC_VOCAB), dtype=np.float32)
        assert lib.cuteafd_qwen3_asr_decoder_decode_batch(
            d_owner,
            in_tok4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            in_pos4.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pt4.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            4, pt4.shape[1],
            out_tok4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            logits4.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ) == 0
        # Ensure rows produced distinct logits (proving no cross-row aliasing) AND each row
        # matches its own batch-1 run bitwise on tokens & all 151,936 FP32 logits!
        all_rows_ok = True
        for r in range(4):
            row_ok = (
                int(out_tok4[r]) == ref_tok1_list[r]
                and np.array_equal(ref_logits1_list[r].view(np.uint32), logits4[r].view(np.uint32))
            )
            if not row_ok:
                all_rows_ok = False
                failures.append(
                    f"decode_batch_1 != decode_batch_4 on row {r} (pos={in_pos_list[r]}): "
                    f"tok {ref_tok1_list[r]} vs {int(out_tok4[r])}"
                )
        for r in range(1, 4):
            assert not np.array_equal(logits4[0].view(np.uint32), logits4[r].view(np.uint32)), (
                f"row {r} logits unexpectedly identical to row 0"
            )
        print(
            f"[{'PASS' if all_rows_ok else 'FAIL'}] decode_batch_1 == decode_batch_4 bitwise exact "
            f"across ALL 4 rows (lens={in_pos_list}, distinct multi-page tables)"
        )

        assert not failures, "Oracle verification failures:\n  - " + "\n  - ".join(failures)
    finally:
        lib.cuteafd_qwen3_asr_audio_destroy(a_owner)
        lib.cuteafd_qwen3_asr_decoder_destroy(d_owner)


def _normalize_wer_words(text: str) -> list[str]:
    import re
    return re.sub(r"[^\w']+", " ", text.lower()).split()


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = _normalize_wer_words(reference)
    hyp = _normalize_wer_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref)][len(hyp)] / len(ref)


def compute_cer(reference: str, hypothesis: str) -> float:
    import re
    ref = list(re.sub(r"[\s\W_]+", "", reference.lower(), flags=re.UNICODE))
    hyp = list(re.sub(r"[\s\W_]+", "", hypothesis.lower(), flags=re.UNICODE))
    if not ref:
        return 0.0 if not hyp else 1.0
    dp = [[0] * (len(hyp) + 1) for _ in range(len(ref) + 1)]
    for i in range(len(ref) + 1):
        dp[i][0] = i
    for j in range(len(hyp) + 1):
        dp[0][j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return dp[len(ref)][len(hyp)] / len(ref)


def run_http_wer_and_hallucination_gate(
    server_url: str,
    audio_manifest: Path,
    model_name: str = "qwen3-asr",
) -> None:
    """Evaluate live CuteAFD `POST /v1/audio/transcriptions` across multi-rate (8, 24, 44.1, 48 kHz)
    real speech clips (WER <= +0.1 pts vs official) AND silence/noise/music hallucination checks."""
    import urllib.request

    def post_wav(wav_bytes: bytes, *, language: str | None = None) -> tuple[int, dict[str, Any], dict[str, str]]:
        boundary = "----CuteAfdWerGate"
        parts = [
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model_name}\r\n".encode(),
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n".encode()
            + wav_bytes + b"\r\n",
        ]
        if language is not None:
            parts.append(
                f"--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n{language}\r\n".encode()
            )
        parts.append(f"--{boundary}--\r\n".encode())
        body = b"".join(parts)
        req = urllib.request.Request(
            f"{server_url.rstrip('/')}/v1/audio/transcriptions",
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            return resp.status, json.loads(resp.read().decode()), hdrs

    def encode_wav(samples: np.ndarray, sr: int) -> bytes:
        return _encode_wav_float32_stdlib(samples, sr)

    assert audio_manifest.is_file(), f"WER audio manifest not found: {audio_manifest}"
    manifest = json.loads(audio_manifest.read_text())
    speech_items = manifest.get("speech")
    assert isinstance(speech_items, list) and len(speech_items) > 0, (
        f"WER audio manifest {audio_manifest} must contain a non-empty 'speech' list"
    )
    for idx, item in enumerate(speech_items):
        assert isinstance(item, dict), f"speech[{idx}] in {audio_manifest} must be an object"
        for req_key in ("path", "reference", "official_text"):
            assert req_key in item and isinstance(item[req_key], str), (
                f"speech[{idx}] in {audio_manifest} is missing required string field {req_key!r}"
            )

    for rate in (8000, 16000, 24000, 44100, 48000):
        wers_native: list[float] = []
        wers_official: list[float] = []
        for item in speech_items:
            wav, sr = _load_audio_mono_f32(Path(item["path"]))
            resampled = _resample_mono_f32(wav, sr, rate) if sr != rate else wav
            status, payload, _ = post_wav(encode_wav(resampled, rate), language=item.get("language"))
            assert status == 200
            wers_native.append(compute_wer(item["reference"], payload["text"]))
            wers_official.append(compute_wer(item["reference"], item["official_text"]))
        mean_nat = 100.0 * sum(wers_native) / len(wers_native)
        mean_off = 100.0 * sum(wers_official) / len(wers_official)
        delta = mean_nat - mean_off
        print(f"[WER] rate={rate:5d} Hz: native={mean_nat:.3f}% official={mean_off:.3f}% delta={delta:+.3f} pts")
        assert delta <= 0.1, f"WER delta {delta:+.3f} exceeds +0.1 pts stop bar at {rate} Hz"

    # Hallucination gate: operational digital silence + ambient noise + music clips (not reference fixtures)
    rng = np.random.default_rng(1234)
    non_speech = [
        ("silence", np.full(16000 * 3, 0.0, dtype=np.float32)),
        ("white_noise", (rng.standard_normal(16000 * 3) * 0.05).astype(np.float32)),
    ]
    for extra in manifest.get("non_speech", []):
        w, s = _load_audio_mono_f32(Path(extra["path"]))
        if s != 16000:
            w = _resample_mono_f32(w, s, 16000)
        non_speech.append((extra["label"], w))

    for label, wav in non_speech:
        wav_bytes = encode_wav(wav, 16000)
        status, auto_payload, _ = post_wav(wav_bytes, language=None)
        assert status == 200
        print(f"[HALLUCINATION auto]   {label:14s} -> {auto_payload['text']!r}")
        assert auto_payload["text"] == "", f"Auto-language hallucinated on {label}: {auto_payload['text']!r}"

        status, forced_payload, hdrs = post_wav(wav_bytes, language="English")
        assert status == 200
        print(f"[HALLUCINATION forced] {label:14s} -> len={len(forced_payload['text'])} finish={hdrs.get('x-cuteafd-finish-reason')}")
        assert hdrs.get("x-cuteafd-truncated") == "false", (
            f"Forced-English runaway on {label}: finish={hdrs.get('x-cuteafd-finish-reason')!r} text={forced_payload['text']!r}"
        )
        if label == "silence":
            assert forced_payload["text"] == "", (
                f"Forced-English digital silence must return empty transcript: {forced_payload['text']!r}"
            )


def main() -> int:
    p = argparse.ArgumentParser(description="Qwen3-ASR-0.6B GPU Oracle, Memcheck & WER Gate")
    p.add_argument("--mode", choices=("stage-qk", "guard-pages", "oracle", "wer", "all"), required=True)
    p.add_argument("--native-lib", type=Path, help="Path to libcuteafd_native.so")
    p.add_argument("--snapshot", type=Path, help="Path to Qwen/Qwen3-ASR-0.6B HF snapshot")
    p.add_argument("--speech-wav", type=Path, help="Path to real speech WAV clip for oracle verification")
    p.add_argument("--speech-zh-wav", type=Path, help="Optional real Chinese speech WAV clip for bilingual E2E parity")
    p.add_argument("--check-edge-cases", action="store_true", help="Run 8/24/44.1/48 kHz resampling + silence/white-noise hallucination checks")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--server-url", default="http://127.0.0.1:8000")
    p.add_argument("--audio-manifest", type=Path, help="JSON manifest with speech + non_speech clips for --mode wer")
    args = p.parse_args()

    if args.mode in ("guard-pages", "all"):
        assert args.native_lib, "--native-lib is required for guard-pages"
        run_guard_page_and_big_pid_checks(args.native_lib, args.device)
    if args.mode in ("stage-qk", "all"):
        assert args.native_lib, "--native-lib is required for stage-qk"
        run_stage_qk(args.native_lib, args.device, timing=args.mode == "stage-qk")
    if args.mode in ("oracle", "all"):
        assert args.native_lib and args.snapshot and args.speech_wav, (
            "--native-lib, --snapshot, and --speech-wav are required for oracle"
        )
        run_oracle_verification(
            args.native_lib,
            args.snapshot,
            args.speech_wav,
            args.device,
            speech_zh_wav=args.speech_zh_wav,
            check_edge_cases=args.check_edge_cases,
        )
    if args.mode == "wer":
        assert args.audio_manifest, "--audio-manifest is required for --mode wer"
        run_http_wer_and_hallucination_gate(args.server_url, args.audio_manifest)
    elif args.mode == "all" and args.audio_manifest:
        run_http_wer_and_hallucination_gate(args.server_url, args.audio_manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
