#!/usr/bin/env python3
"""GPU numerical oracle, compute-sanitizer memcheck, and audible-quality WER
qualification script for `#1293` PR 1 (`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`).

Qualification modes (`--mode`):
  1. `talker`:
     - Verifies 1D NeoX `rotate_half` RoPE == MRoPE `[24, 20, 20]` for 1D text positions.
     - Runs independent pure-PyTorch F32 oracle AND Torch BF16 reference alongside
       native CUDA (`cuteafd_tts_talker_prefill_oracle`, `cuteafd_tts_talker_step_oracle`,
       `cuteafd_tts_code_predictor_oracle`) on `non_streaming_mode=True`.
     - Asserts `cosine >= 0.9999`, `100%` teacher-forced greedy argmax match, and
       compares `err(Native_BF16, F32)` against `err(Torch_BF16, F32)`.
  2. `decoder`:
     - Runs explicit `torch.float32` 12Hz speech tokenizer decoder oracle over
       `>= 300` frames (default 320 frames = 25.6 s, exercising `SWA=72` wraparound)
       against native CUDA `cuteafd_tts_decode_codes`.
     - Asserts `SNR >= 60.0 dB`, `cosine >= 0.99999`, `max_abs <= 5e-4`, and PCM16 parity.
  3. `memcheck`:
     - Exercises every standalone `cuteafd_cuda_tts_*` kernel (with math checks)
       and the full `cuteafd_tts_create/upload/commit/synthesize/decode/destroy`
       lifecycle; designed to run under `compute-sanitizer --tool memcheck --error-exitcode=1`
       (or pass `--run-sanitizer` to spawn it automatically).
  4. `wer`:
     - Synthesizes the complete RFC §6.5 audible-quality prompt matrix (>= 3 seeds,
       all 10 languages + Eric Sichuan / Dylan Beijing dialects, numbers/dates,
       code-switched mixed languages, 1-word utterances, >500-char multi-sentence),
       verifies 0 missed-EOS runaway loops & 0 repetition loops, saves a 24 kHz
       PCM16 WAV listening pack to `--wav-pack-dir`, and optionally compares WER
       against official PyTorch Qwen3-TTS via `--asr-endpoint` or local Whisper/ASR.
  5. `all`: runs `talker`, `decoder`, and `wer` (plus `memcheck` if `--run-sanitizer`).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import unicodedata
import wave
from pathlib import Path
from typing import Any

import numpy as np


# ---------------------------------------------------------------------------
# Constants matching native/shared/include/cuteafd_tts.h & config.rs
# ---------------------------------------------------------------------------

CUTEAFD_TTS_ABI = 1
TTS_TALKER_LAYERS = 28
TTS_CP_LAYERS = 5
TTS_NUM_CODE_GROUPS = 16
TTS_PRE_LAYERS = 8
TTS_UPSAMPLE_BLOCKS = 2
TTS_DECODER_BLOCKS = 4
TTS_RESUNITS_PER_BLOCK = 3
TTS_SAMPLES_PER_FRAME = 1920
TTS_SAMPLE_RATE = 24000
ALIGN = 256

EXPECTED_TOTAL_TENSORS = 673
EXPECTED_PAYLOAD_BYTES = 2_268_869_892
EXPECTED_WEIGHT_ARENA_BYTES = 2_268_872_960

DEC_RATES = (8, 5, 4, 3)
DEC_IN_CH = (1536, 768, 384, 192)
DEC_OUT_CH = (768, 384, 192, 96)

TTS_BOS_ID = 151672
TTS_EOS_ID = 151673
TTS_PAD_ID = 151671
CODEC_NOTHINK_ID = 2155
CODEC_THINK_ID = 2154
CODEC_THINK_BOS_ID = 2156
CODEC_THINK_EOS_ID = 2157
CODEC_PAD_ID = 2148
CODEC_BOS_ID = 2149
CODEC_EOS_ID = 2150
ROLE_IDS = (151644, 77091, 198)  # <|im_start|>, assistant, \n

SPEAKER_IDS = {
    "serena": 3066,
    "vivian": 3065,
    "uncle_fu": 3010,
    "ryan": 3061,
    "aiden": 2861,
    "ono_anna": 2873,
    "sohee": 2864,
    "eric": 2875,
    "dylan": 2878,
}

LANGUAGE_IDS = {
    "chinese": 2055,
    "english": 2050,
    "german": 2053,
    "italian": 2070,
    "portuguese": 2071,
    "spanish": 2054,
    "japanese": 2058,
    "korean": 2064,
    "french": 2061,
    "russian": 2069,
    "beijing_dialect": 2074,
    "sichuan_dialect": 2062,
}

SPEAKER_DIALECT = {
    "eric": "sichuan_dialect",
    "dylan": "beijing_dialect",
}


# ---------------------------------------------------------------------------
# Exact ctypes ABI structures matching native/shared/include/cuteafd_tts.h
# ---------------------------------------------------------------------------


class TalkerLayerOffsets(ctypes.Structure):
    _fields_ = [
        ("input_layernorm", ctypes.c_uint64),
        ("post_attention_layernorm", ctypes.c_uint64),
        ("q_proj", ctypes.c_uint64),
        ("k_proj", ctypes.c_uint64),
        ("v_proj", ctypes.c_uint64),
        ("o_proj", ctypes.c_uint64),
        ("q_norm", ctypes.c_uint64),
        ("k_norm", ctypes.c_uint64),
        ("gate_proj", ctypes.c_uint64),
        ("up_proj", ctypes.c_uint64),
        ("down_proj", ctypes.c_uint64),
    ]


class PreLayerOffsets(ctypes.Structure):
    _fields_ = [
        ("input_layernorm", ctypes.c_uint64),
        ("post_attention_layernorm", ctypes.c_uint64),
        ("q_proj", ctypes.c_uint64),
        ("k_proj", ctypes.c_uint64),
        ("v_proj", ctypes.c_uint64),
        ("o_proj", ctypes.c_uint64),
        ("self_attn_layer_scale", ctypes.c_uint64),
        ("mlp_layer_scale", ctypes.c_uint64),
        ("gate_proj", ctypes.c_uint64),
        ("up_proj", ctypes.c_uint64),
        ("down_proj", ctypes.c_uint64),
    ]


class UpsampleBlockOffsets(ctypes.Structure):
    _fields_ = [
        ("transconv_w", ctypes.c_uint64),
        ("transconv_b", ctypes.c_uint64),
        ("dwconv_w", ctypes.c_uint64),
        ("dwconv_b", ctypes.c_uint64),
        ("norm_w", ctypes.c_uint64),
        ("norm_b", ctypes.c_uint64),
        ("pwconv1_w", ctypes.c_uint64),
        ("pwconv1_b", ctypes.c_uint64),
        ("pwconv2_w", ctypes.c_uint64),
        ("pwconv2_b", ctypes.c_uint64),
        ("gamma", ctypes.c_uint64),
    ]


class ResUnitOffsets(ctypes.Structure):
    _fields_ = [
        ("act1_alpha", ctypes.c_uint64),
        ("act1_beta", ctypes.c_uint64),
        ("conv1_w", ctypes.c_uint64),
        ("conv1_b", ctypes.c_uint64),
        ("act2_alpha", ctypes.c_uint64),
        ("act2_beta", ctypes.c_uint64),
        ("conv2_w", ctypes.c_uint64),
        ("conv2_b", ctypes.c_uint64),
    ]


class DecoderBlockOffsets(ctypes.Structure):
    _fields_ = [
        ("snake_alpha", ctypes.c_uint64),
        ("snake_beta", ctypes.c_uint64),
        ("transconv_w", ctypes.c_uint64),
        ("transconv_b", ctypes.c_uint64),
        ("res_units", ResUnitOffsets * TTS_RESUNITS_PER_BLOCK),
    ]


class TtsSpec(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("max_talker_positions", ctypes.c_uint32),
        ("max_prefill_tokens", ctypes.c_uint32),
        ("max_decode_frames", ctypes.c_uint32),
        ("weight_bytes", ctypes.c_uint64),
        ("talker_text_embedding", ctypes.c_uint64),
        ("talker_text_proj_fc1_w", ctypes.c_uint64),
        ("talker_text_proj_fc1_b", ctypes.c_uint64),
        ("talker_text_proj_fc2_w", ctypes.c_uint64),
        ("talker_text_proj_fc2_b", ctypes.c_uint64),
        ("talker_codec_embedding", ctypes.c_uint64),
        ("talker_codec_head", ctypes.c_uint64),
        ("talker_norm", ctypes.c_uint64),
        ("talker_layers", TalkerLayerOffsets * TTS_TALKER_LAYERS),
        ("cp_layers", TalkerLayerOffsets * TTS_CP_LAYERS),
        ("cp_norm", ctypes.c_uint64),
        ("cp_codec_embedding", ctypes.c_uint64 * (TTS_NUM_CODE_GROUPS - 1)),
        ("cp_lm_head", ctypes.c_uint64 * (TTS_NUM_CODE_GROUPS - 1)),
        ("rvq_first_input_proj", ctypes.c_uint64),
        ("rvq_first_output_proj", ctypes.c_uint64),
        ("rvq_first_cluster_usage", ctypes.c_uint64),
        ("rvq_first_embedding_sum", ctypes.c_uint64),
        ("rvq_rest_input_proj", ctypes.c_uint64),
        ("rvq_rest_output_proj", ctypes.c_uint64),
        ("rvq_rest_cluster_usage", ctypes.c_uint64 * (TTS_NUM_CODE_GROUPS - 1)),
        ("rvq_rest_embedding_sum", ctypes.c_uint64 * (TTS_NUM_CODE_GROUPS - 1)),
        ("pre_conv_w", ctypes.c_uint64),
        ("pre_conv_b", ctypes.c_uint64),
        ("pre_input_proj_w", ctypes.c_uint64),
        ("pre_input_proj_b", ctypes.c_uint64),
        ("pre_layers", PreLayerOffsets * TTS_PRE_LAYERS),
        ("pre_norm", ctypes.c_uint64),
        ("pre_output_proj_w", ctypes.c_uint64),
        ("pre_output_proj_b", ctypes.c_uint64),
        ("upsample", UpsampleBlockOffsets * TTS_UPSAMPLE_BLOCKS),
        ("dec_in_conv_w", ctypes.c_uint64),
        ("dec_in_conv_b", ctypes.c_uint64),
        ("dec_blocks", DecoderBlockOffsets * TTS_DECODER_BLOCKS),
        ("dec_out_snake_alpha", ctypes.c_uint64),
        ("dec_out_snake_beta", ctypes.c_uint64),
        ("dec_out_conv_w", ctypes.c_uint64),
        ("dec_out_conv_b", ctypes.c_uint64),
    ]


class TtsLedger(ctypes.Structure):
    _fields_ = [
        ("weights_bytes", ctypes.c_uint64),
        ("kv_bytes", ctypes.c_uint64),
        ("workspace_bytes", ctypes.c_uint64),
        ("blas_workspace_bytes", ctypes.c_uint64),
        ("graphs_bytes", ctypes.c_uint64),
        ("other_bytes", ctypes.c_uint64),
        ("device_allocations", ctypes.c_uint64),
        ("utterances", ctypes.c_uint64),
        ("frames_generated", ctypes.c_uint64),
    ]


class TtsSamplingParams(ctypes.Structure):
    _fields_ = [
        ("do_sample", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("top_p", ctypes.c_float),
        ("repetition_penalty", ctypes.c_float),
        ("subtalker_do_sample", ctypes.c_uint32),
        ("subtalker_temperature", ctypes.c_float),
        ("subtalker_top_k", ctypes.c_uint32),
        ("subtalker_top_p", ctypes.c_float),
        ("min_new_tokens", ctypes.c_uint32),
        ("max_frames", ctypes.c_uint32),
        ("utterance_seed", ctypes.c_uint64),
    ]


class TtsPieceInput(ctypes.Structure):
    _fields_ = [
        ("role_ids", ctypes.c_int32 * 3),
        ("meta_codec_ids", ctypes.c_int32 * 8),
        ("meta_codec_len", ctypes.c_uint32),
        ("text_ids", ctypes.POINTER(ctypes.c_int32)),
        ("text_len", ctypes.c_uint32),
        ("tts_bos_id", ctypes.c_int32),
        ("tts_eos_id", ctypes.c_int32),
        ("tts_pad_id", ctypes.c_int32),
        ("codec_pad_id", ctypes.c_int32),
        ("codec_bos_id", ctypes.c_int32),
        ("codec_eos_id", ctypes.c_int32),
    ]


class TtsPieceOutput(ctypes.Structure):
    _fields_ = [
        ("out_pcm_i16", ctypes.POINTER(ctypes.c_int16)),
        ("out_pcm_f32", ctypes.POINTER(ctypes.c_float)),
        ("max_samples", ctypes.c_uint64),
        ("out_codes", ctypes.POINTER(ctypes.c_int32)),
        ("out_num_frames", ctypes.c_uint32),
        ("out_hit_max_frames", ctypes.c_uint32),
    ]


# ---------------------------------------------------------------------------
# Safetensors 673-tensor arena planner (mirrors weights.rs byte-for-byte)
# ---------------------------------------------------------------------------


def align256(n: int) -> int:
    return (n + ALIGN - 1) & ~(ALIGN - 1)


def read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    header.pop("__metadata__", None)
    return 8 + header_len, header


def build_weight_plan(snapshot: Path) -> tuple[TtsSpec, list[tuple[Path, str, int, int, int]]]:
    main_path = snapshot / "model.safetensors"
    tok_path = snapshot / "speech_tokenizer" / "model.safetensors"
    main_base, main_hdr = read_safetensors_header(main_path)
    tok_base, tok_hdr = read_safetensors_header(tok_path)

    spec = TtsSpec()
    spec.abi_version = CUTEAFD_TTS_ABI
    spec.max_talker_positions = 4096
    spec.max_prefill_tokens = 512
    spec.max_decode_frames = 512

    uploads: list[tuple[Path, str, int, int, int]] = []
    cursor = 0
    total_payload = 0

    def take(path: Path, base: int, hdr: dict[str, Any], name: str, dtype: str, shape: list[int]) -> int:
        nonlocal cursor, total_payload
        meta = hdr[name]
        assert meta["dtype"] == dtype, f"{name}: dtype {meta['dtype']} != {dtype}"
        assert meta["shape"] == shape, f"{name}: shape {meta['shape']} != {shape}"
        elem_b = 2 if dtype == "BF16" else 4
        nbytes = elem_b
        for d in shape:
            nbytes *= d
        start, end = meta["data_offsets"]
        assert end - start == nbytes, f"{name}: bytes {end - start} != {nbytes}"
        off = cursor
        cursor += align256(nbytes)
        total_payload += nbytes
        uploads.append((path, name, base + start, nbytes, off))
        return off

    spec.talker_text_embedding = take(main_path, main_base, main_hdr, "talker.model.text_embedding.weight", "BF16", [151936, 2048])
    spec.talker_text_proj_fc1_w = take(main_path, main_base, main_hdr, "talker.text_projection.linear_fc1.weight", "BF16", [2048, 2048])
    spec.talker_text_proj_fc1_b = take(main_path, main_base, main_hdr, "talker.text_projection.linear_fc1.bias", "BF16", [2048])
    spec.talker_text_proj_fc2_w = take(main_path, main_base, main_hdr, "talker.text_projection.linear_fc2.weight", "BF16", [1024, 2048])
    spec.talker_text_proj_fc2_b = take(main_path, main_base, main_hdr, "talker.text_projection.linear_fc2.bias", "BF16", [1024])
    spec.talker_codec_embedding = take(main_path, main_base, main_hdr, "talker.model.codec_embedding.weight", "BF16", [3072, 1024])
    spec.talker_codec_head = take(main_path, main_base, main_hdr, "talker.codec_head.weight", "BF16", [3072, 1024])
    spec.talker_norm = take(main_path, main_base, main_hdr, "talker.model.norm.weight", "BF16", [1024])

    for i in range(TTS_TALKER_LAYERS):
        p = f"talker.model.layers.{i}"
        l = spec.talker_layers[i]
        l.input_layernorm = take(main_path, main_base, main_hdr, f"{p}.input_layernorm.weight", "BF16", [1024])
        l.post_attention_layernorm = take(main_path, main_base, main_hdr, f"{p}.post_attention_layernorm.weight", "BF16", [1024])
        l.q_proj = take(main_path, main_base, main_hdr, f"{p}.self_attn.q_proj.weight", "BF16", [2048, 1024])
        l.k_proj = take(main_path, main_base, main_hdr, f"{p}.self_attn.k_proj.weight", "BF16", [1024, 1024])
        l.v_proj = take(main_path, main_base, main_hdr, f"{p}.self_attn.v_proj.weight", "BF16", [1024, 1024])
        l.o_proj = take(main_path, main_base, main_hdr, f"{p}.self_attn.o_proj.weight", "BF16", [1024, 2048])
        l.q_norm = take(main_path, main_base, main_hdr, f"{p}.self_attn.q_norm.weight", "BF16", [128])
        l.k_norm = take(main_path, main_base, main_hdr, f"{p}.self_attn.k_norm.weight", "BF16", [128])
        l.gate_proj = take(main_path, main_base, main_hdr, f"{p}.mlp.gate_proj.weight", "BF16", [3072, 1024])
        l.up_proj = take(main_path, main_base, main_hdr, f"{p}.mlp.up_proj.weight", "BF16", [3072, 1024])
        l.down_proj = take(main_path, main_base, main_hdr, f"{p}.mlp.down_proj.weight", "BF16", [1024, 3072])

    for i in range(TTS_CP_LAYERS):
        p = f"talker.code_predictor.model.layers.{i}"
        l = spec.cp_layers[i]
        l.input_layernorm = take(main_path, main_base, main_hdr, f"{p}.input_layernorm.weight", "BF16", [1024])
        l.post_attention_layernorm = take(main_path, main_base, main_hdr, f"{p}.post_attention_layernorm.weight", "BF16", [1024])
        l.q_proj = take(main_path, main_base, main_hdr, f"{p}.self_attn.q_proj.weight", "BF16", [2048, 1024])
        l.k_proj = take(main_path, main_base, main_hdr, f"{p}.self_attn.k_proj.weight", "BF16", [1024, 1024])
        l.v_proj = take(main_path, main_base, main_hdr, f"{p}.self_attn.v_proj.weight", "BF16", [1024, 1024])
        l.o_proj = take(main_path, main_base, main_hdr, f"{p}.self_attn.o_proj.weight", "BF16", [1024, 2048])
        l.q_norm = take(main_path, main_base, main_hdr, f"{p}.self_attn.q_norm.weight", "BF16", [128])
        l.k_norm = take(main_path, main_base, main_hdr, f"{p}.self_attn.k_norm.weight", "BF16", [128])
        l.gate_proj = take(main_path, main_base, main_hdr, f"{p}.mlp.gate_proj.weight", "BF16", [3072, 1024])
        l.up_proj = take(main_path, main_base, main_hdr, f"{p}.mlp.up_proj.weight", "BF16", [3072, 1024])
        l.down_proj = take(main_path, main_base, main_hdr, f"{p}.mlp.down_proj.weight", "BF16", [1024, 3072])

    spec.cp_norm = take(main_path, main_base, main_hdr, "talker.code_predictor.model.norm.weight", "BF16", [1024])
    for k in range(TTS_NUM_CODE_GROUPS - 1):
        spec.cp_codec_embedding[k] = take(main_path, main_base, main_hdr, f"talker.code_predictor.model.codec_embedding.{k}.weight", "BF16", [2048, 1024])
        spec.cp_lm_head[k] = take(main_path, main_base, main_hdr, f"talker.code_predictor.lm_head.{k}.weight", "BF16", [2048, 1024])

    spec.rvq_first_input_proj = take(tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_first.input_proj.weight", "F32", [256, 512, 1])
    spec.rvq_first_output_proj = take(tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_first.output_proj.weight", "F32", [512, 256, 1])
    spec.rvq_first_cluster_usage = take(tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", "F32", [2048])
    spec.rvq_first_embedding_sum = take(tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum", "F32", [2048, 256])
    spec.rvq_rest_input_proj = take(tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_rest.input_proj.weight", "F32", [256, 512, 1])
    spec.rvq_rest_output_proj = take(tok_path, tok_base, tok_hdr, "decoder.quantizer.rvq_rest.output_proj.weight", "F32", [512, 256, 1])
    for q in range(TTS_NUM_CODE_GROUPS - 1):
        spec.rvq_rest_cluster_usage[q] = take(tok_path, tok_base, tok_hdr, f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.cluster_usage", "F32", [2048])
        spec.rvq_rest_embedding_sum[q] = take(tok_path, tok_base, tok_hdr, f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.embedding_sum", "F32", [2048, 256])

    spec.pre_conv_w = take(tok_path, tok_base, tok_hdr, "decoder.pre_conv.conv.weight", "F32", [1024, 512, 3])
    spec.pre_conv_b = take(tok_path, tok_base, tok_hdr, "decoder.pre_conv.conv.bias", "F32", [1024])
    spec.pre_input_proj_w = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.input_proj.weight", "F32", [512, 1024])
    spec.pre_input_proj_b = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.input_proj.bias", "F32", [512])
    for i in range(TTS_PRE_LAYERS):
        p = f"decoder.pre_transformer.layers.{i}"
        l = spec.pre_layers[i]
        l.input_layernorm = take(tok_path, tok_base, tok_hdr, f"{p}.input_layernorm.weight", "F32", [512])
        l.post_attention_layernorm = take(tok_path, tok_base, tok_hdr, f"{p}.post_attention_layernorm.weight", "F32", [512])
        l.q_proj = take(tok_path, tok_base, tok_hdr, f"{p}.self_attn.q_proj.weight", "F32", [1024, 512])
        l.k_proj = take(tok_path, tok_base, tok_hdr, f"{p}.self_attn.k_proj.weight", "F32", [1024, 512])
        l.v_proj = take(tok_path, tok_base, tok_hdr, f"{p}.self_attn.v_proj.weight", "F32", [1024, 512])
        l.o_proj = take(tok_path, tok_base, tok_hdr, f"{p}.self_attn.o_proj.weight", "F32", [512, 1024])
        l.self_attn_layer_scale = take(tok_path, tok_base, tok_hdr, f"{p}.self_attn_layer_scale.scale", "F32", [512])
        l.mlp_layer_scale = take(tok_path, tok_base, tok_hdr, f"{p}.mlp_layer_scale.scale", "F32", [512])
        l.gate_proj = take(tok_path, tok_base, tok_hdr, f"{p}.mlp.gate_proj.weight", "F32", [1024, 512])
        l.up_proj = take(tok_path, tok_base, tok_hdr, f"{p}.mlp.up_proj.weight", "F32", [1024, 512])
        l.down_proj = take(tok_path, tok_base, tok_hdr, f"{p}.mlp.down_proj.weight", "F32", [512, 1024])

    spec.pre_norm = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.norm.weight", "F32", [512])
    spec.pre_output_proj_w = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.output_proj.weight", "F32", [1024, 512])
    spec.pre_output_proj_b = take(tok_path, tok_base, tok_hdr, "decoder.pre_transformer.output_proj.bias", "F32", [1024])

    for u in range(TTS_UPSAMPLE_BLOCKS):
        p = f"decoder.upsample.{u}"
        b = spec.upsample[u]
        b.transconv_w = take(tok_path, tok_base, tok_hdr, f"{p}.0.conv.weight", "F32", [1024, 1024, 2])
        b.transconv_b = take(tok_path, tok_base, tok_hdr, f"{p}.0.conv.bias", "F32", [1024])
        b.dwconv_w = take(tok_path, tok_base, tok_hdr, f"{p}.1.dwconv.conv.weight", "F32", [1024, 1, 7])
        b.dwconv_b = take(tok_path, tok_base, tok_hdr, f"{p}.1.dwconv.conv.bias", "F32", [1024])
        b.norm_w = take(tok_path, tok_base, tok_hdr, f"{p}.1.norm.weight", "F32", [1024])
        b.norm_b = take(tok_path, tok_base, tok_hdr, f"{p}.1.norm.bias", "F32", [1024])
        b.pwconv1_w = take(tok_path, tok_base, tok_hdr, f"{p}.1.pwconv1.weight", "F32", [4096, 1024])
        b.pwconv1_b = take(tok_path, tok_base, tok_hdr, f"{p}.1.pwconv1.bias", "F32", [4096])
        b.pwconv2_w = take(tok_path, tok_base, tok_hdr, f"{p}.1.pwconv2.weight", "F32", [1024, 4096])
        b.pwconv2_b = take(tok_path, tok_base, tok_hdr, f"{p}.1.pwconv2.bias", "F32", [1024])
        b.gamma = take(tok_path, tok_base, tok_hdr, f"{p}.1.gamma", "F32", [1024])

    spec.dec_in_conv_w = take(tok_path, tok_base, tok_hdr, "decoder.decoder.0.conv.weight", "F32", [1536, 1024, 7])
    spec.dec_in_conv_b = take(tok_path, tok_base, tok_hdr, "decoder.decoder.0.conv.bias", "F32", [1536])
    for blk_i in range(TTS_DECODER_BLOCKS):
        p = f"decoder.decoder.{blk_i + 1}.block"
        in_c = DEC_IN_CH[blk_i]
        out_c = DEC_OUT_CH[blk_i]
        k = 2 * DEC_RATES[blk_i]
        blk = spec.dec_blocks[blk_i]
        blk.snake_alpha = take(tok_path, tok_base, tok_hdr, f"{p}.0.alpha", "F32", [in_c])
        blk.snake_beta = take(tok_path, tok_base, tok_hdr, f"{p}.0.beta", "F32", [in_c])
        blk.transconv_w = take(tok_path, tok_base, tok_hdr, f"{p}.1.conv.weight", "F32", [in_c, out_c, k])
        blk.transconv_b = take(tok_path, tok_base, tok_hdr, f"{p}.1.conv.bias", "F32", [out_c])
        for r in range(TTS_RESUNITS_PER_BLOCK):
            rp = f"{p}.{r + 2}"
            ru = blk.res_units[r]
            ru.act1_alpha = take(tok_path, tok_base, tok_hdr, f"{rp}.act1.alpha", "F32", [out_c])
            ru.act1_beta = take(tok_path, tok_base, tok_hdr, f"{rp}.act1.beta", "F32", [out_c])
            ru.conv1_w = take(tok_path, tok_base, tok_hdr, f"{rp}.conv1.conv.weight", "F32", [out_c, out_c, 7])
            ru.conv1_b = take(tok_path, tok_base, tok_hdr, f"{rp}.conv1.conv.bias", "F32", [out_c])
            ru.act2_alpha = take(tok_path, tok_base, tok_hdr, f"{rp}.act2.alpha", "F32", [out_c])
            ru.act2_beta = take(tok_path, tok_base, tok_hdr, f"{rp}.act2.beta", "F32", [out_c])
            ru.conv2_w = take(tok_path, tok_base, tok_hdr, f"{rp}.conv2.conv.weight", "F32", [out_c, out_c, 1])
            ru.conv2_b = take(tok_path, tok_base, tok_hdr, f"{rp}.conv2.conv.bias", "F32", [out_c])

    spec.dec_out_snake_alpha = take(tok_path, tok_base, tok_hdr, "decoder.decoder.5.alpha", "F32", [96])
    spec.dec_out_snake_beta = take(tok_path, tok_base, tok_hdr, "decoder.decoder.5.beta", "F32", [96])
    spec.dec_out_conv_w = take(tok_path, tok_base, tok_hdr, "decoder.decoder.6.conv.weight", "F32", [1, 96, 7])
    spec.dec_out_conv_b = take(tok_path, tok_base, tok_hdr, "decoder.decoder.6.conv.bias", "F32", [1])

    spec.weight_bytes = cursor
    assert len(uploads) == EXPECTED_TOTAL_TENSORS, f"expected {EXPECTED_TOTAL_TENSORS}, got {len(uploads)}"
    assert total_payload == EXPECTED_PAYLOAD_BYTES, f"payload {total_payload} != {EXPECTED_PAYLOAD_BYTES}"
    assert spec.weight_bytes == EXPECTED_WEIGHT_ARENA_BYTES, f"arena {spec.weight_bytes} != {EXPECTED_WEIGHT_ARENA_BYTES}"
    return spec, uploads


# ---------------------------------------------------------------------------
# Native library loader & RAII session
# ---------------------------------------------------------------------------


def load_native_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.cuteafd_tts_required.argtypes = [ctypes.POINTER(TtsSpec), ctypes.POINTER(TtsLedger)]
    lib.cuteafd_tts_required.restype = ctypes.c_int32

    lib.cuteafd_tts_create.argtypes = [ctypes.POINTER(TtsSpec), ctypes.c_int32, ctypes.c_uint64, ctypes.POINTER(ctypes.c_void_p)]
    lib.cuteafd_tts_create.restype = ctypes.c_int32

    lib.cuteafd_tts_upload.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
    lib.cuteafd_tts_upload.restype = ctypes.c_int32

    lib.cuteafd_tts_commit_weights.argtypes = [ctypes.c_void_p]
    lib.cuteafd_tts_commit_weights.restype = ctypes.c_int32

    lib.cuteafd_tts_get_ledger.argtypes = [ctypes.c_void_p, ctypes.POINTER(TtsLedger)]
    lib.cuteafd_tts_get_ledger.restype = ctypes.c_int32

    lib.cuteafd_tts_destroy.argtypes = [ctypes.c_void_p]
    lib.cuteafd_tts_destroy.restype = ctypes.c_int32

    lib.cuteafd_tts_synthesize_piece.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(TtsPieceInput), ctypes.POINTER(TtsSamplingParams), ctypes.POINTER(TtsPieceOutput),
    ]
    lib.cuteafd_tts_synthesize_piece.restype = ctypes.c_int32

    lib.cuteafd_tts_decode_codes.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int16), ctypes.c_uint64,
    ]
    lib.cuteafd_tts_decode_codes.restype = ctypes.c_int32

    lib.cuteafd_tts_talker_prefill_oracle.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(TtsPieceInput),
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.cuteafd_tts_talker_prefill_oracle.restype = ctypes.c_int32

    lib.cuteafd_tts_talker_step_oracle.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
    ]
    lib.cuteafd_tts_talker_step_oracle.restype = ctypes.c_int32

    lib.cuteafd_tts_code_predictor_oracle.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
    ]
    lib.cuteafd_tts_code_predictor_oracle.restype = ctypes.c_int32

    # Standalone low-level kernels
    lib.cuteafd_cuda_tts_rope_neox_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_void_p,
    ]
    lib.cuteafd_cuda_tts_rope_neox_bf16.restype = ctypes.c_int32

    lib.cuteafd_cuda_tts_rope_neox_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_void_p,
    ]
    lib.cuteafd_cuda_tts_rope_neox_f32.restype = ctypes.c_int32

    lib.cuteafd_cuda_tts_qk_rmsnorm_rope_kv_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_double, ctypes.c_void_p,
    ]
    lib.cuteafd_cuda_tts_qk_rmsnorm_rope_kv_bf16.restype = ctypes.c_int32

    lib.cuteafd_cuda_tts_gqa_bf16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.cuteafd_cuda_tts_gqa_bf16.restype = ctypes.c_int32

    lib.cuteafd_cuda_tts_swa_mha_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.cuteafd_cuda_tts_swa_mha_f32.restype = ctypes.c_int32

    lib.cuteafd_cuda_tts_sample_codebook0.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float,
        ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p,
    ]
    lib.cuteafd_cuda_tts_sample_codebook0.restype = ctypes.c_int32

    lib.cuteafd_cuda_tts_sample_subcode.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_float, ctypes.c_uint32, ctypes.c_float, ctypes.c_uint64, ctypes.c_void_p,
    ]
    lib.cuteafd_cuda_tts_sample_subcode.restype = ctypes.c_int32

    lib.cuteafd_cuda_tts_snake_beta_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.cuteafd_cuda_tts_snake_beta_f32.restype = ctypes.c_int32

    lib.cuteafd_cuda_tts_clamp_pcm16_f32.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.cuteafd_cuda_tts_clamp_pcm16_f32.restype = ctypes.c_int32
    return lib


class NativeTtsSession:
    def __init__(self, lib: ctypes.CDLL, snapshot: Path, device: int) -> None:
        self.lib = lib
        self.snapshot = snapshot
        self.device = device
        self.owner = ctypes.c_void_p()
        self.spec, self.uploads = build_weight_plan(snapshot)
        self.ledger = TtsLedger()

    def __enter__(self) -> "NativeTtsSession":
        rc = self.lib.cuteafd_tts_required(ctypes.byref(self.spec), ctypes.byref(self.ledger))
        assert rc == 0, f"cuteafd_tts_required failed rc={rc}"
        assert self.ledger.other_bytes == 0, f"other_bytes must be 0, got {self.ledger.other_bytes}"
        assert self.ledger.graphs_bytes == 0, f"graphs_bytes must be 0 in PR 1, got {self.ledger.graphs_bytes}"
        total = self.ledger.weights_bytes + self.ledger.kv_bytes + self.ledger.workspace_bytes + self.ledger.graphs_bytes
        print(
            f"[native] ledger required: weights={self.ledger.weights_bytes/(1<<20):.2f} MiB, "
            f"kv={self.ledger.kv_bytes/(1<<20):.2f} MiB, workspace={self.ledger.workspace_bytes/(1<<20):.2f} MiB "
            f"(blas={self.ledger.blas_workspace_bytes/(1<<20):.2f} MiB), total={total/(1<<30):.3f} GiB, other=0"
        )
        rc = self.lib.cuteafd_tts_create(ctypes.byref(self.spec), self.device, total, ctypes.byref(self.owner))
        assert rc == 0 and self.owner.value, f"cuteafd_tts_create failed rc={rc}"

        open_files: dict[Path, Any] = {}
        try:
            for path, _name, file_off, nbytes, arena_off in self.uploads:
                f = open_files.get(path)
                if f is None:
                    f = path.open("rb")
                    open_files[path] = f
                f.seek(file_off)
                buf = f.read(nbytes)
                assert len(buf) == nbytes
                c_buf = (ctypes.c_char * nbytes).from_buffer_copy(buf)
                rc = self.lib.cuteafd_tts_upload(self.owner, arena_off, c_buf, nbytes)
                assert rc == 0, f"cuteafd_tts_upload failed rc={rc} at off={arena_off}"
        finally:
            for f in open_files.values():
                f.close()

        rc = self.lib.cuteafd_tts_commit_weights(self.owner)
        assert rc == 0, f"cuteafd_tts_commit_weights failed rc={rc}"
        return self

    def __exit__(self, *_exc: Any) -> None:
        if self.owner.value:
            self.lib.cuteafd_tts_destroy(self.owner)
            self.owner = ctypes.c_void_p()


# ---------------------------------------------------------------------------
# Tokenizer + prompt builder + splitter (mirrors tokenizer.rs & splitter.rs)
# ---------------------------------------------------------------------------


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def _qwen2_pretokenize(text: str) -> list[str]:
    r"""Pure-stdlib implementation of Qwen2Tokenizer PRETOKENIZE_REGEX:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    """
    text = unicodedata.normalize("NFC", text)
    n = len(text)
    if n == 0:
        return []

    cats = [unicodedata.category(ch)[0] for ch in text]
    is_letter = [c == "L" for c in cats]
    is_number = [c == "N" for c in cats]
    is_space = [ch.isspace() for ch in text]
    is_other = [(not is_space[k]) and (not is_letter[k]) and (not is_number[k]) for k in range(n)]

    tokens: list[str] = []
    i = 0
    while i < n:
        ch = text[i]

        # 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if ch == "'":
            rem2 = text[i : i + 2].lower()
            rem3 = text[i : i + 3].lower()
            if rem3 in ("'re", "'ve", "'ll"):
                tokens.append(text[i : i + 3])
                i += 3
                continue
            if rem2 in ("'s", "'t", "'m", "'d"):
                tokens.append(text[i : i + 2])
                i += 2
                continue

        # 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if is_letter[i]:
            j = i + 1
            while j < n and is_letter[j]:
                j += 1
            tokens.append(text[i:j])
            i = j
            continue
        if (
            ch not in ("\r", "\n")
            and not is_number[i]
            and i + 1 < n
            and is_letter[i + 1]
        ):
            j = i + 2
            while j < n and is_letter[j]:
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        # 3. \p{N}
        if is_number[i]:
            tokens.append(ch)
            i += 1
            continue

        # 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        if is_other[i] or (ch == " " and i + 1 < n and is_other[i + 1]):
            j = i + 1 if ch == " " else i
            while j < n and is_other[j]:
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        # 5-7. \s*[\r\n]+ | \s+(?!\S) | \s+
        if is_space[i]:
            k = i
            last_nl = -1
            while k < n and is_space[k]:
                if text[k] in ("\r", "\n"):
                    last_nl = k
                k += 1
            if last_nl != -1:
                tokens.append(text[i : last_nl + 1])
                i = last_nl + 1
            elif k == n:
                tokens.append(text[i:k])
                i = k
            elif k - i > 1:
                tokens.append(text[i : k - 1])
                i = k - 1
            else:
                tokens.append(text[i:k])
                i = k
            continue

        # Fallback (unreachable for valid Unicode)
        tokens.append(ch)
        i += 1
    return tokens


class PurePythonQwen2Tokenizer:
    """Zero-dependency Qwen2 byte-level BPE tokenizer reading standard HF
    `vocab.json`, `merges.txt`, and `tokenizer_config.json`."""

    def __init__(self, snapshot: Path) -> None:
        vocab_path = snapshot / "vocab.json"
        merges_path = snapshot / "merges.txt"
        cfg_path = snapshot / "tokenizer_config.json"

        self.vocab: dict[str, int] = json.loads(vocab_path.read_text(encoding="utf-8"))
        self.bpe_ranks: dict[tuple[str, str], int] = {}
        rank = 0
        for line_no, line in enumerate(merges_path.read_text(encoding="utf-8").splitlines()):
            if line_no == 0 and line.startswith("#version:"):
                continue
            stripped = line.strip()
            if not stripped:
                continue
            a, b = stripped.split(" ", 1)
            self.bpe_ranks[(a, b)] = rank
            rank += 1

        self.special_tokens: dict[str, int] = {}
        if cfg_path.is_file():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            for id_str, entry in (cfg.get("added_tokens_decoder") or {}).items():
                content = entry.get("content")
                if content:
                    self.special_tokens[content] = int(id_str)

        if self.special_tokens:
            ordered = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re: re.Pattern[str] | None = re.compile(
                "(" + "|".join(re.escape(tok) for tok in ordered) + ")"
            )
        else:
            self._special_re = None

        self.byte_encoder = _gpt2_bytes_to_unicode()
        self._bpe_cache: dict[str, tuple[str, ...]] = {}

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        ranks = self.bpe_ranks
        while True:
            best_pair: tuple[str, str] | None = None
            best_rank = 1 << 60
            for idx in range(len(word) - 1):
                pair = (word[idx], word[idx + 1])
                r = ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: list[str] = []
            i = 0
            while i < len(word):
                if i + 1 < len(word) and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
        self._bpe_cache[token] = word
        return word

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        if not text:
            return []
        spans = self._special_re.split(text) if self._special_re is not None else [text]
        out: list[int] = []
        for span in spans:
            if not span:
                continue
            sp_id = self.special_tokens.get(span)
            if sp_id is not None:
                out.append(sp_id)
                continue
            for piece in _qwen2_pretokenize(span):
                encoded_bytes = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(encoded_bytes):
                    out.append(self.vocab[bpe_tok])
        return out


def load_text_tokenizer(snapshot: Path):
    """Load Qwen2 BPE tokenizer using pure Python stdlib (zero transformers dependency)."""
    return PurePythonQwen2Tokenizer(snapshot)


def resolve_voice_and_language(speaker: str, language: str) -> tuple[int, list[int]]:
    spk = speaker.strip().lower()
    lang = (language or "auto").strip().lower()
    spk_id = SPEAKER_IDS[spk]
    if spk in SPEAKER_DIALECT and lang in ("auto", "chinese"):
        lang = SPEAKER_DIALECT[spk]
    if lang == "auto":
        meta = [CODEC_NOTHINK_ID, CODEC_THINK_BOS_ID, CODEC_THINK_EOS_ID, spk_id]
    else:
        meta = [CODEC_THINK_ID, CODEC_THINK_BOS_ID, LANGUAGE_IDS[lang], CODEC_THINK_EOS_ID, spk_id]
    return spk_id, meta


def make_piece_input(text_ids: list[int], meta_codec_ids: list[int]) -> tuple[TtsPieceInput, Any]:
    arr = (ctypes.c_int32 * len(text_ids))(*text_ids)
    inp = TtsPieceInput()
    for i, r in enumerate(ROLE_IDS):
        inp.role_ids[i] = r
    for i, m in enumerate(meta_codec_ids):
        inp.meta_codec_ids[i] = m
    inp.meta_codec_len = len(meta_codec_ids)
    inp.text_ids = arr
    inp.text_len = len(text_ids)
    inp.tts_bos_id = TTS_BOS_ID
    inp.tts_eos_id = TTS_EOS_ID
    inp.tts_pad_id = TTS_PAD_ID
    inp.codec_pad_id = CODEC_PAD_ID
    inp.codec_bos_id = CODEC_BOS_ID
    inp.codec_eos_id = CODEC_EOS_ID
    return inp, arr


def split_text_into_pieces(text: str, max_chars: int = 220) -> list[str]:
    text = text.strip()
    if not text:
        return []
    sentences: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in ".!?。！？\n":
            s = "".join(buf).strip()
            if s:
                sentences.append(s)
            buf.clear()
    if buf:
        s = "".join(buf).strip()
        if s:
            sentences.append(s)
    pieces: list[str] = []
    cur = ""
    for s in sentences:
        if len(s) > max_chars:
            if cur:
                pieces.append(cur)
                cur = ""
            # Split long sentence on commas/spaces
            chunk = ""
            for tok in re.split(r"([,，;；:：\s]+)", s):
                if len(chunk) + len(tok) > max_chars and chunk.strip():
                    pieces.append(chunk.strip())
                    chunk = tok.lstrip()
                else:
                    chunk += tok
            if chunk.strip():
                pieces.append(chunk.strip())
            continue
        sep = " " if cur else ""
        if len(cur) + len(sep) + len(s) <= max_chars:
            cur = f"{cur}{sep}{s}"
        else:
            if cur:
                pieces.append(cur)
            cur = s
    if cur:
        pieces.append(cur)
    return pieces


def piece_max_frames(piece_text_tokens: int) -> int:
    return min(400, max(64, math.ceil(piece_text_tokens * 6.0) + 48))


# ---------------------------------------------------------------------------
# Independent PyTorch Oracles (F32 & BF16 Talker/CP + Explicit-F32 12Hz Dec)
# ---------------------------------------------------------------------------


def _rmsnorm(x, w, eps: float):
    import torch
    x32 = x.float()
    inv = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x32 * inv).to(x.dtype) * w


def _rope_neox(x, pos_offset: int, theta: float):
    """x: [seq, heads, head_dim] -> NeoX rotate_half RoPE."""
    import torch
    seq, _heads, d = x.shape
    half = d // 2
    pos = torch.arange(pos_offset, pos_offset + seq, device=x.device, dtype=torch.float64)
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=x.device, dtype=torch.float64) / d))
    angles = pos[:, None] * inv_freq[None, :]
    cos = torch.cos(angles).to(x.dtype)[:, None, :]
    sin = torch.sin(angles).to(x.dtype)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def verify_mrope_1d_equivalence(device: str) -> None:
    """Explicitly assert 1D NeoX rotate_half RoPE == Qwen3-TTS 3D MRoPE [24,20,20] when t==h==w."""
    import torch
    seq, heads, d = 17, 16, 128
    theta = 1_000_000.0
    x = torch.randn(seq, heads, d, device=device, dtype=torch.float32)
    y_1d = _rope_neox(x, pos_offset=5, theta=theta)

    # 3D MRoPE with identical (t, h, w) positions and mrope_section=[24, 20, 20] (sum=64=d/2)
    pos = torch.arange(5, 5 + seq, device=device, dtype=torch.float64)
    pos_3d = torch.stack([pos, pos, pos], dim=0)  # [3, seq]
    inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, device=device, dtype=torch.float64) / d))
    freqs_3d = pos_3d[:, :, None] * inv_freq[None, None, :]  # [3, seq, 64]
    sections = [24, 20, 20]
    mrope_angles = torch.cat(
        [freqs_3d[i % 3, :, sum(sections[:i]):sum(sections[:i + 1])] for i in range(3)],
        dim=-1,
    )
    cos = torch.cos(mrope_angles).to(x.dtype)[:, None, :]
    sin = torch.sin(mrope_angles).to(x.dtype)[:, None, :]
    x1, x2 = x[..., :64], x[..., 64:]
    y_mrope = torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)
    max_diff = (y_1d - y_mrope).abs().max().item()
    assert max_diff == 0.0, f"1D NeoX RoPE vs MRoPE [24,20,20] diverged: max_diff={max_diff}"
    print(f"[oracle] 1D NeoX rotate_half RoPE == MRoPE [24,20,20]: max_diff={max_diff:.3e} PASS")


class TorchTalkerAndCpOracle:
    """Independent pure-PyTorch Talker (28L) + Code Predictor (5L, 15 steps) oracle
    runnable in either `torch.float32` (gold oracle) or `torch.bfloat16` (Torch BF16 ref)."""

    def __init__(self, snapshot: Path, device: str, dtype) -> None:
        import torch
        from safetensors.torch import load_file
        self.device = device
        self.dtype = dtype
        raw = load_file(str(snapshot / "model.safetensors"), device=device)
        self.w = {k: v.to(dtype=dtype) for k, v in raw.items()}
        self.k_cache: list[Any] = [None] * TTS_TALKER_LAYERS
        self.v_cache: list[Any] = [None] * TTS_TALKER_LAYERS

    def text_project(self, ids: list[int]):
        import torch
        import torch.nn.functional as F
        t = torch.tensor(ids, device=self.device, dtype=torch.long)
        x = self.w["talker.model.text_embedding.weight"][t]
        x = F.silu(F.linear(x, self.w["talker.text_projection.linear_fc1.weight"], self.w["talker.text_projection.linear_fc1.bias"]))
        return F.linear(x, self.w["talker.text_projection.linear_fc2.weight"], self.w["talker.text_projection.linear_fc2.bias"])

    def codec_embed(self, ids: list[int]):
        import torch
        t = torch.tensor(ids, device=self.device, dtype=torch.long)
        return self.w["talker.model.codec_embedding.weight"][t]

    def _run_layer(self, prefix: str, x, pos_offset: int, k_cache, v_cache):
        import torch
        import torch.nn.functional as F
        w = self.w
        h = _rmsnorm(x, w[f"{prefix}.input_layernorm.weight"], 1e-6)
        seq = h.shape[0]
        q = F.linear(h, w[f"{prefix}.self_attn.q_proj.weight"]).view(seq, 16, 128)
        k = F.linear(h, w[f"{prefix}.self_attn.k_proj.weight"]).view(seq, 8, 128)
        v = F.linear(h, w[f"{prefix}.self_attn.v_proj.weight"]).view(seq, 8, 128)
        q = _rope_neox(_rmsnorm(q, w[f"{prefix}.self_attn.q_norm.weight"], 1e-6), pos_offset, 1_000_000.0)
        k = _rope_neox(_rmsnorm(k, w[f"{prefix}.self_attn.k_norm.weight"], 1e-6), pos_offset, 1_000_000.0)
        if k_cache is not None:
            k_all = torch.cat([k_cache, k], dim=0)
            v_all = torch.cat([v_cache, v], dim=0)
        else:
            k_all, v_all = k, v
        # Causal GQA 16Q / 8KV in float32 softmax matching PyTorch SDPA
        kv_len = k_all.shape[0]
        q_t = q.transpose(0, 1).float()  # [16, seq, 128]
        k_t = k_all.repeat_interleave(2, dim=1).transpose(0, 1).float()  # [16, kv_len, 128]
        v_t = v_all.repeat_interleave(2, dim=1).transpose(0, 1).float()
        scores = torch.matmul(q_t, k_t.transpose(-1, -2)) * (1.0 / math.sqrt(128.0))
        q_pos = torch.arange(pos_offset, pos_offset + seq, device=self.device)[:, None]
        k_pos = torch.arange(0, kv_len, device=self.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        attn = torch.matmul(torch.softmax(scores, dim=-1), v_t).transpose(0, 1).to(self.dtype).reshape(seq, 2048)
        x = x + F.linear(attn, w[f"{prefix}.self_attn.o_proj.weight"])
        h2 = _rmsnorm(x, w[f"{prefix}.post_attention_layernorm.weight"], 1e-6)
        mlp = F.silu(F.linear(h2, w[f"{prefix}.mlp.gate_proj.weight"])) * F.linear(h2, w[f"{prefix}.mlp.up_proj.weight"])
        x = x + F.linear(mlp, w[f"{prefix}.mlp.down_proj.weight"])
        return x, k_all, v_all

    def prefill(self, text_ids: list[int], meta_codec_ids: list[int]):
        """Official non_streaming_mode=True prefill (`modeling_qwen3_tts.py:2203-2227`)."""
        import torch
        import torch.nn.functional as F
        role_emb = self.text_project(list(ROLE_IDS))
        pad_emb = self.text_project([TTS_PAD_ID])[0]
        bos_emb = self.text_project([TTS_BOS_ID])[0]
        eos_emb = self.text_project([TTS_EOS_ID])[0]
        text_embs = self.text_project(text_ids)

        meta_len = len(meta_codec_ids)
        meta_codec = self.codec_embed(meta_codec_ids + [CODEC_PAD_ID, CODEC_BOS_ID])
        # Prefix: role[0..3], then (meta_len) pad+meta[0..meta_len], then bos+pad, then text[0..T]+pad, then eos+pad, then pad+bos
        rows = [role_emb]
        # meta_len rows: tts_pad + meta_codec[0..meta_len-1]
        rows.append(pad_emb.unsqueeze(0).expand(meta_len, -1) + meta_codec[:meta_len])
        # tts_bos + codec_pad
        rows.append((bos_emb + meta_codec[meta_len]).unsqueeze(0))
        # all text tokens + codec_pad
        codec_pad = meta_codec[meta_len]
        codec_bos = meta_codec[meta_len + 1]
        rows.append(text_embs + codec_pad.unsqueeze(0))
        # tts_eos + codec_pad
        rows.append((eos_emb + codec_pad).unsqueeze(0))
        # tts_pad + codec_bos
        rows.append((pad_emb + codec_bos).unsqueeze(0))
        x = torch.cat(rows, dim=0)

        self.k_cache = [None] * TTS_TALKER_LAYERS
        self.v_cache = [None] * TTS_TALKER_LAYERS
        for i in range(TTS_TALKER_LAYERS):
            x, self.k_cache[i], self.v_cache[i] = self._run_layer(f"talker.model.layers.{i}", x, 0, None, None)
        x = _rmsnorm(x, self.w["talker.model.norm.weight"], 1e-6)
        past_hidden = x[-1]
        logits = F.linear(past_hidden, self.w["talker.codec_head.weight"]).float()
        return logits, past_hidden.float(), x.shape[0]

    def step(self, frame_codes: list[int], position: int):
        import torch
        import torch.nn.functional as F
        assert len(frame_codes) == TTS_NUM_CODE_GROUPS
        emb = self.codec_embed([frame_codes[0]])[0]
        for k in range(TTS_NUM_CODE_GROUPS - 1):
            emb = emb + self.w[f"talker.code_predictor.model.codec_embedding.{k}.weight"][frame_codes[k + 1]]
        pad_emb = self.text_project([TTS_PAD_ID])[0]
        x = (emb + pad_emb).unsqueeze(0)
        for i in range(TTS_TALKER_LAYERS):
            x, self.k_cache[i], self.v_cache[i] = self._run_layer(
                f"talker.model.layers.{i}", x, position, self.k_cache[i], self.v_cache[i]
            )
        x = _rmsnorm(x, self.w["talker.model.norm.weight"], 1e-6)
        past_hidden = x[0]
        logits = F.linear(past_hidden, self.w["talker.codec_head.weight"]).float()
        return logits, past_hidden.float()

    def code_predictor(self, past_hidden_f32, frame_codes: list[int]):
        import torch
        import torch.nn.functional as F
        cp_k = [None] * TTS_CP_LAYERS
        cp_v = [None] * TTS_CP_LAYERS
        c0_emb = self.codec_embed([frame_codes[0]])[0]
        x = torch.stack([past_hidden_f32.to(self.dtype), c0_emb], dim=0)
        all_logits = []
        pos = 0
        for step in range(TTS_NUM_CODE_GROUPS - 1):
            for i in range(TTS_CP_LAYERS):
                x, cp_k[i], cp_v[i] = self._run_layer(
                    f"talker.code_predictor.model.layers.{i}", x, pos, cp_k[i], cp_v[i]
                )
            pos += x.shape[0]
            h = _rmsnorm(x[-1], self.w["talker.code_predictor.model.norm.weight"], 1e-6)
            logits = F.linear(h, self.w[f"talker.code_predictor.lm_head.{step}.weight"]).float()
            all_logits.append(logits)
            if step + 1 < TTS_NUM_CODE_GROUPS - 1:
                x = self.w[f"talker.code_predictor.model.codec_embedding.{step}.weight"][frame_codes[step + 1]].unsqueeze(0)
        return torch.stack(all_logits, dim=0)  # [15, 2048]


class TorchDecoderF32Oracle:
    """Explicit `torch.float32` 12Hz speech tokenizer decoder (`decoder.forward()`)."""

    def __init__(self, snapshot: Path, device: str) -> None:
        from safetensors.torch import load_file
        self.device = device
        raw = load_file(str(snapshot / "speech_tokenizer" / "model.safetensors"), device=device)
        self.w = {k: v.float() for k, v in raw.items() if k.startswith("decoder.")}

    @staticmethod
    def _causal_conv1d(x, w, b, dilation: int = 1, groups: int = 1):
        import torch.nn.functional as F
        k = w.shape[-1]
        pad = (k - 1) * dilation
        if pad > 0:
            x = F.pad(x, (pad, 0))
        return F.conv1d(x, w, b, stride=1, padding=0, dilation=dilation, groups=groups)

    @staticmethod
    def _causal_transconv1d(x, w, b, stride: int):
        import torch.nn.functional as F
        y = F.conv_transpose1d(x, w, b, stride=stride)
        k = w.shape[-1]
        right_pad = k - stride
        if right_pad > 0:
            y = y[..., :-right_pad]
        return y

    @staticmethod
    def _snake_beta(x, alpha, beta):
        import torch
        a = torch.exp(alpha)[None, :, None]
        b = torch.exp(beta)[None, :, None]
        return x + (1.0 / (b + 1e-9)) * torch.sin(x * a).pow(2)

    def decode(self, codes_np: np.ndarray):
        import torch
        import torch.nn.functional as F
        w = self.w
        codes = torch.from_numpy(codes_np.astype(np.int64)).to(self.device)  # [T, 16]
        t_len = codes.shape[0]

        # 1. Split-RVQ decode
        u0 = torch.clamp(w["decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"], min=1e-5)
        cb0 = w["decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"] / u0[:, None]
        q_first = cb0[codes[:, 0]].transpose(0, 1).unsqueeze(0)  # [1, 256, T]
        h_first = F.conv1d(q_first, w["decoder.quantizer.rvq_first.output_proj.weight"])

        q_rest = torch.zeros((t_len, 256), device=self.device, dtype=torch.float32)
        for q in range(TTS_NUM_CODE_GROUPS - 1):
            uq = torch.clamp(w[f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.cluster_usage"], min=1e-5)
            cbq = w[f"decoder.quantizer.rvq_rest.vq.layers.{q}._codebook.embedding_sum"] / uq[:, None]
            q_rest = q_rest + cbq[codes[:, q + 1]]
        h_rest = F.conv1d(q_rest.transpose(0, 1).unsqueeze(0), w["decoder.quantizer.rvq_rest.output_proj.weight"])
        x = h_first + h_rest  # [1, 512, T]

        # 2. pre_conv + 8L SWA=72 pre_transformer
        x = self._causal_conv1d(x, w["decoder.pre_conv.conv.weight"], w["decoder.pre_conv.conv.bias"])
        x = x.squeeze(0).transpose(0, 1)  # [T, 1024]
        x = F.linear(x, w["decoder.pre_transformer.input_proj.weight"], w["decoder.pre_transformer.input_proj.bias"])

        q_pos = torch.arange(t_len, device=self.device)[:, None]
        k_pos = torch.arange(t_len, device=self.device)[None, :]
        swa_mask = (k_pos > q_pos) | (k_pos <= q_pos - 72)

        for i in range(TTS_PRE_LAYERS):
            p = f"decoder.pre_transformer.layers.{i}"
            h = _rmsnorm(x, w[f"{p}.input_layernorm.weight"], 1e-5)
            q = _rope_neox(F.linear(h, w[f"{p}.self_attn.q_proj.weight"]).view(t_len, 16, 64), 0, 10_000.0)
            k = _rope_neox(F.linear(h, w[f"{p}.self_attn.k_proj.weight"]).view(t_len, 16, 64), 0, 10_000.0)
            v = F.linear(h, w[f"{p}.self_attn.v_proj.weight"]).view(t_len, 16, 64)
            scores = torch.matmul(q.transpose(0, 1), k.transpose(0, 1).transpose(-1, -2)) * (1.0 / math.sqrt(64.0))
            scores = scores.masked_fill(swa_mask[None, :, :], float("-inf"))
            attn = torch.matmul(torch.softmax(scores, dim=-1), v.transpose(0, 1)).transpose(0, 1).reshape(t_len, 1024)
            x = x + F.linear(attn, w[f"{p}.self_attn.o_proj.weight"]) * w[f"{p}.self_attn_layer_scale.scale"]

            h2 = _rmsnorm(x, w[f"{p}.post_attention_layernorm.weight"], 1e-5)
            mlp = F.silu(F.linear(h2, w[f"{p}.mlp.gate_proj.weight"])) * F.linear(h2, w[f"{p}.mlp.up_proj.weight"])
            x = x + F.linear(mlp, w[f"{p}.mlp.down_proj.weight"]) * w[f"{p}.mlp_layer_scale.scale"]

        x = _rmsnorm(x, w["decoder.pre_transformer.norm.weight"], 1e-5)
        x = F.linear(x, w["decoder.pre_transformer.output_proj.weight"], w["decoder.pre_transformer.output_proj.bias"])
        x = x.transpose(0, 1).unsqueeze(0)  # [1, 1024, T]

        # 3. 2x upsample (ratios=[2, 2])
        for u in range(TTS_UPSAMPLE_BLOCKS):
            p = f"decoder.upsample.{u}"
            x = self._causal_transconv1d(x, w[f"{p}.0.conv.weight"], w[f"{p}.0.conv.bias"], stride=2)
            res = x
            h = self._causal_conv1d(x, w[f"{p}.1.dwconv.conv.weight"], w[f"{p}.1.dwconv.conv.bias"], groups=1024)
            h = h.squeeze(0).transpose(0, 1)  # [T', 1024]
            h = F.layer_norm(h, (1024,), w[f"{p}.1.norm.weight"], w[f"{p}.1.norm.bias"], eps=1e-6)
            h = F.gelu(F.linear(h, w[f"{p}.1.pwconv1.weight"], w[f"{p}.1.pwconv1.bias"]), approximate="none")
            h = F.linear(h, w[f"{p}.1.pwconv2.weight"], w[f"{p}.1.pwconv2.bias"]) * w[f"{p}.1.gamma"]
            x = res + h.transpose(0, 1).unsqueeze(0)

        # 4. Decoder blocks (rates=[8, 5, 4, 3])
        x = self._causal_conv1d(x, w["decoder.decoder.0.conv.weight"], w["decoder.decoder.0.conv.bias"])
        for blk_i, rate in enumerate(DEC_RATES):
            p = f"decoder.decoder.{blk_i + 1}.block"
            x = self._snake_beta(x, w[f"{p}.0.alpha"], w[f"{p}.0.beta"])
            x = self._causal_transconv1d(x, w[f"{p}.1.conv.weight"], w[f"{p}.1.conv.bias"], stride=rate)
            for r, dil in enumerate((1, 3, 9)):
                rp = f"{p}.{r + 2}"
                res = x
                h = self._snake_beta(x, w[f"{rp}.act1.alpha"], w[f"{rp}.act1.beta"])
                h = self._causal_conv1d(h, w[f"{rp}.conv1.conv.weight"], w[f"{rp}.conv1.conv.bias"], dilation=dil)
                h = self._snake_beta(h, w[f"{rp}.act2.alpha"], w[f"{rp}.act2.beta"])
                h = self._causal_conv1d(h, w[f"{rp}.conv2.conv.weight"], w[f"{rp}.conv2.conv.bias"], dilation=1)
                x = res + h
        x = self._snake_beta(x, w["decoder.decoder.5.alpha"], w["decoder.decoder.5.beta"])
        x = self._causal_conv1d(x, w["decoder.decoder.6.conv.weight"], w["decoder.decoder.6.conv.bias"])
        return torch.clamp(x.squeeze(0).squeeze(0), -1.0, 1.0)


# ---------------------------------------------------------------------------
# Metrics helpers
# ---------------------------------------------------------------------------


def metrics(a: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    a64 = a.astype(np.float64).ravel()
    r64 = ref.astype(np.float64).ravel()
    diff = a64 - r64
    max_abs = float(np.max(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))
    denom = float(np.linalg.norm(a64) * np.linalg.norm(r64))
    cos = float(np.dot(a64, r64) / denom) if denom > 0 else 1.0
    sig_pow = float(np.mean(r64 * r64))
    err_pow = float(np.mean(diff * diff))
    snr_db = float(10.0 * math.log10(sig_pow / max(err_pow, 1e-30))) if sig_pow > 0 else float("inf")
    return {"max_abs": max_abs, "rmse": rmse, "cosine": cos, "snr_db": snr_db}


def write_wav_pcm16(path: Path, pcm_i16: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TTS_SAMPLE_RATE)
        wf.writeframes(pcm_i16.astype("<i2").tobytes())


# ---------------------------------------------------------------------------
# Mode 1: Talker + Code Predictor F32/BF16 Oracle
# ---------------------------------------------------------------------------


def run_talker_oracle(session: NativeTtsSession, device: str, steps: int = 16) -> dict[str, Any]:
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    verify_mrope_1d_equivalence(device)

    tok = load_text_tokenizer(session.snapshot)
    prompt = "Hello! Today we are verifying the native Qwen3-TTS Talker and Code Predictor kernels."
    text_ids = tok.encode(prompt, add_special_tokens=False)
    _spk_id, meta_ids = resolve_voice_and_language("vivian", "english")

    with torch.no_grad():
        f32_oracle = TorchTalkerAndCpOracle(session.snapshot, device, torch.float32)
        bf16_ref = TorchTalkerAndCpOracle(session.snapshot, device, torch.bfloat16)

        f32_logits, f32_hidden, prefill_len = f32_oracle.prefill(text_ids, meta_ids)
        bf16_logits, bf16_hidden, prefill_len_bf16 = bf16_ref.prefill(text_ids, meta_ids)
        assert prefill_len == prefill_len_bf16

        inp, _keep = make_piece_input(text_ids, meta_ids)
        nat_logits = np.empty(3072, dtype=np.float32)
        nat_hidden = np.empty(1024, dtype=np.float32)
        nat_prefill_len = ctypes.c_uint32(0)
        rc = session.lib.cuteafd_tts_talker_prefill_oracle(
            session.owner,
            ctypes.byref(inp),
            nat_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            nat_hidden.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(nat_prefill_len),
        )
        assert rc == 0, f"cuteafd_tts_talker_prefill_oracle failed rc={rc}"
        assert nat_prefill_len.value == prefill_len, f"prefill len mismatch: {nat_prefill_len.value} != {prefill_len}"

        prefill_nat_m = metrics(nat_logits, f32_logits.cpu().numpy())
        prefill_bf16_m = metrics(bf16_logits.cpu().numpy(), f32_logits.cpu().numpy())
        print(
            f"[talker prefill] len={prefill_len} "
            f"Native_vs_F32(cos={prefill_nat_m['cosine']:.6f}, rmse={prefill_nat_m['rmse']:.4e}, max={prefill_nat_m['max_abs']:.4e}) | "
            f"TorchBF16_vs_F32(cos={prefill_bf16_m['cosine']:.6f}, rmse={prefill_bf16_m['rmse']:.4e}, max={prefill_bf16_m['max_abs']:.4e})"
        )
        assert prefill_nat_m["cosine"] >= 0.9999, f"prefill cosine too low: {prefill_nat_m}"

        # Mask invalid codebook-0 tokens [2048..3072)\{2150} for argmax match
        def mask_c0(logits_arr: np.ndarray, frame_idx: int) -> np.ndarray:
            masked = logits_arr.copy()
            masked[2048:3072] = -1e30
            if frame_idx >= 2:
                masked[CODEC_EOS_ID] = logits_arr[CODEC_EOS_ID]
            return masked

        def adjudicate_argmax(
            step_idx: int,
            codebook_idx: int,
            nat_arr: np.ndarray,
            bf16_arr: np.ndarray,
            f32_arr: np.ndarray,
        ) -> tuple[bool, bool, dict[str, Any] | None]:
            f32_order = np.argsort(f32_arr)
            f32_id = int(f32_order[-1])
            f32_top2_id = int(f32_order[-2])
            nat_id = int(np.argmax(nat_arr))
            bf16_id = int(np.argmax(bf16_arr))
            nat_ok = nat_id == f32_id
            bf16_ok = bf16_id == f32_id
            if nat_ok:
                return True, bf16_ok, None
            f32_top1_top2 = float(f32_arr[f32_id] - f32_arr[f32_top2_id])
            f32_pair_margin = float(f32_arr[f32_id] - f32_arr[nat_id])
            nat_pair_margin = float(nat_arr[f32_id] - nat_arr[nat_id])
            bf16_pair_margin = float(bf16_arr[f32_id] - bf16_arr[nat_id])
            nat_pair_err = abs(f32_pair_margin - nat_pair_margin)
            bf16_pair_err = abs(f32_pair_margin - bf16_pair_margin)
            threshold = max(2.0 * bf16_pair_err, 0.25)
            is_near_tie = f32_pair_margin <= threshold
            info = {
                "step": step_idx,
                "codebook": codebook_idx,
                "native_id": nat_id,
                "f32_id": f32_id,
                "torch_bf16_id": bf16_id,
                "f32_top1_minus_top2": round(f32_top1_top2, 5),
                "f32_pair_margin": round(f32_pair_margin, 5),
                "native_logit_diff_at_pair": round(nat_pair_margin, 5),
                "native_pair_err": round(nat_pair_err, 5),
                "torch_bf16_pair_err": round(bf16_pair_err, 5),
                "threshold": round(threshold, 5),
                "near_tie": is_near_tie,
            }
            print(
                f"[talker+cp mismatch] step={step_idx:2d} cb={codebook_idx:2d} "
                f"native={nat_id:4d} f32={f32_id:4d} torch_bf16={bf16_id:4d} "
                f"f32_top1_top2={f32_top1_top2:.4f} f32_pair_gap={f32_pair_margin:.4f} "
                f"nat_pair_diff={nat_pair_margin:.4f} bf16_pair_err={bf16_pair_err:.4f} "
                f"thresh={threshold:.4f} near_tie={is_near_tie}"
            )
            return False, bf16_ok, info

        c0_nat_matches = 0
        c0_bf16_matches = 0
        c0_total = 0
        c0_mismatches: list[dict[str, Any]] = []
        cp_nat_matches = 0
        cp_bf16_matches = 0
        cp_total = 0
        cp_mismatches: list[dict[str, Any]] = []
        talker_nat_rmses = [prefill_nat_m["rmse"]]
        talker_bf16_rmses = [prefill_bf16_m["rmse"]]
        cp_nat_rmses = []
        cp_bf16_rmses = []
        min_talker_cos = prefill_nat_m["cosine"]
        min_cp_cos = 1.0

        cur_f32_logits, cur_f32_hidden = f32_logits, f32_hidden
        cur_bf16_logits, cur_bf16_hidden = bf16_logits, bf16_hidden
        cur_nat_logits, cur_nat_hidden = nat_logits, nat_hidden

        for step in range(steps):
            m_f32 = mask_c0(cur_f32_logits.cpu().numpy(), step)
            m_bf16 = mask_c0(cur_bf16_logits.cpu().numpy(), step)
            m_nat = mask_c0(cur_nat_logits, step)
            c0_f32 = int(np.argmax(m_f32))
            c0_total += 1
            nat_ok, bf16_ok, mm = adjudicate_argmax(step, 0, m_nat, m_bf16, m_f32)
            if nat_ok:
                c0_nat_matches += 1
            elif mm is not None:
                c0_mismatches.append(mm)
            if bf16_ok:
                c0_bf16_matches += 1
            if c0_f32 == CODEC_EOS_ID:
                break

            # Teacher-forced Code Predictor (15 steps) driven by F32 oracle greedy codes
            frame_codes = [c0_f32]
            cp_k_f32 = [None] * TTS_CP_LAYERS
            cp_v_f32 = [None] * TTS_CP_LAYERS
            c0_emb_f32 = f32_oracle.codec_embed([c0_f32])[0]
            x_cp = torch.stack([cur_f32_hidden.to(torch.float32), c0_emb_f32], dim=0)
            pos_cp = 0
            f32_cp_list = []
            for k in range(TTS_NUM_CODE_GROUPS - 1):
                for li in range(TTS_CP_LAYERS):
                    x_cp, cp_k_f32[li], cp_v_f32[li] = f32_oracle._run_layer(
                        f"talker.code_predictor.model.layers.{li}", x_cp, pos_cp, cp_k_f32[li], cp_v_f32[li]
                    )
                pos_cp += x_cp.shape[0]
                h_cp = _rmsnorm(x_cp[-1], f32_oracle.w["talker.code_predictor.model.norm.weight"], 1e-6)
                lg = torch.nn.functional.linear(h_cp, f32_oracle.w[f"talker.code_predictor.lm_head.{k}.weight"]).float()
                f32_cp_list.append(lg)
                ck = int(torch.argmax(lg).item())
                frame_codes.append(ck)
                if k + 1 < TTS_NUM_CODE_GROUPS - 1:
                    x_cp = f32_oracle.w[f"talker.code_predictor.model.codec_embedding.{k}.weight"][ck].unsqueeze(0)
            f32_cp_logits = torch.stack(f32_cp_list, dim=0)  # [15, 2048]
            bf16_cp_logits = bf16_ref.code_predictor(cur_bf16_hidden, frame_codes)

            nat_cp_logits = np.empty((15, 2048), dtype=np.float32)
            c_codes = (ctypes.c_int32 * 16)(*frame_codes)
            rc = session.lib.cuteafd_tts_code_predictor_oracle(
                session.owner,
                cur_nat_hidden.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                c_codes,
                nat_cp_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            assert rc == 0, f"cuteafd_tts_code_predictor_oracle failed rc={rc}"

            f32_cp_np = f32_cp_logits.cpu().numpy()
            bf16_cp_np = bf16_cp_logits.cpu().numpy()
            cp_nat_m = metrics(nat_cp_logits, f32_cp_np)
            cp_bf16_m = metrics(bf16_cp_np, f32_cp_np)
            cp_nat_rmses.append(cp_nat_m["rmse"])
            cp_bf16_rmses.append(cp_bf16_m["rmse"])
            min_cp_cos = min(min_cp_cos, cp_nat_m["cosine"])
            for k in range(15):
                cp_total += 1
                cp_nat_ok, cp_bf16_ok, cp_mm = adjudicate_argmax(
                    step, k + 1, nat_cp_logits[k], bf16_cp_np[k], f32_cp_np[k]
                )
                if cp_nat_ok:
                    cp_nat_matches += 1
                elif cp_mm is not None:
                    cp_mismatches.append(cp_mm)
                if cp_bf16_ok:
                    cp_bf16_matches += 1

            # Next teacher-forced Talker decode step
            pos = prefill_len + step
            cur_f32_logits, cur_f32_hidden = f32_oracle.step(frame_codes, pos)
            cur_bf16_logits, cur_bf16_hidden = bf16_ref.step(frame_codes, pos)
            cur_nat_logits = np.empty(3072, dtype=np.float32)
            cur_nat_hidden = np.empty(1024, dtype=np.float32)
            rc = session.lib.cuteafd_tts_talker_step_oracle(
                session.owner,
                c_codes,
                pos,
                cur_nat_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                cur_nat_hidden.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            assert rc == 0, f"cuteafd_tts_talker_step_oracle failed rc={rc}"
            st_nat_m = metrics(cur_nat_logits, cur_f32_logits.cpu().numpy())
            st_bf16_m = metrics(cur_bf16_logits.cpu().numpy(), cur_f32_logits.cpu().numpy())
            talker_nat_rmses.append(st_nat_m["rmse"])
            talker_bf16_rmses.append(st_bf16_m["rmse"])
            min_talker_cos = min(min_talker_cos, st_nat_m["cosine"])

    mean_talker_nat = float(np.mean(talker_nat_rmses))
    mean_talker_bf16 = float(np.mean(talker_bf16_rmses))
    mean_cp_nat = float(np.mean(cp_nat_rmses))
    mean_cp_bf16 = float(np.mean(cp_bf16_rmses))
    c0_non_near_tie = [m for m in c0_mismatches if not m["near_tie"]]
    cp_non_near_tie = [m for m in cp_mismatches if not m["near_tie"]]
    summary = {
        "prefill_len": prefill_len,
        "c0_greedy_match_native_vs_f32": f"{c0_nat_matches}/{c0_total}",
        "c0_greedy_match_torch_bf16_vs_f32": f"{c0_bf16_matches}/{c0_total}",
        "c0_non_near_tie_mismatches": len(c0_non_near_tie),
        "cp_greedy_match_native_vs_f32": f"{cp_nat_matches}/{cp_total}",
        "cp_greedy_match_torch_bf16_vs_f32": f"{cp_bf16_matches}/{cp_total}",
        "cp_non_near_tie_mismatches": len(cp_non_near_tie),
        "talker_min_cosine": min_talker_cos,
        "cp_min_cosine": min_cp_cos,
        "talker_mean_rmse_native_vs_f32": mean_talker_nat,
        "talker_mean_rmse_torch_bf16_vs_f32": mean_talker_bf16,
        "cp_mean_rmse_native_vs_f32": mean_cp_nat,
        "cp_mean_rmse_torch_bf16_vs_f32": mean_cp_bf16,
    }
    print(f"[talker+cp oracle] {json.dumps(summary, indent=2)}")
    assert min_talker_cos >= 0.9999, f"Talker cosine < 0.9999: {min_talker_cos}"
    assert min_cp_cos >= 0.9999, f"Code Predictor cosine < 0.9999: {min_cp_cos}"
    assert mean_talker_nat <= mean_talker_bf16, (
        f"Native BF16 Talker RMSE {mean_talker_nat:.4e} exceeded Torch BF16 RMSE {mean_talker_bf16:.4e}"
    )
    assert mean_cp_nat <= mean_cp_bf16, (
        f"Native BF16 CP RMSE {mean_cp_nat:.4e} exceeded Torch BF16 RMSE {mean_cp_bf16:.4e}"
    )
    assert len(c0_non_near_tie) == 0, f"Non-near-tie Talker mismatches: {c0_non_near_tie}"
    assert len(cp_non_near_tie) == 0, f"Non-near-tie Code Predictor mismatches: {cp_non_near_tie}"
    return summary


# ---------------------------------------------------------------------------
# Mode 2: Explicit-F32 12Hz Decoder Oracle (>= 300 frames, SWA=72 wraparound)
# ---------------------------------------------------------------------------


def run_decoder_oracle(session: NativeTtsSession, device: str, num_frames: int = 320) -> dict[str, Any]:
    import torch
    assert num_frames >= 300, "RFC §6 requires >= 300 frames to exercise SWA=72 wraparound"

    # Disable cuDNN/cuBLAS TF32 so the PyTorch F32 oracle runs true 23-bit IEEE FP32
    # matching our native CUBLAS_PEDANTIC_MATH kernels (PyTorch defaults cudnn.allow_tf32=True!).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    print(
        f"[decoder F32 oracle] torch IEEE FP32 enforced: "
        f"matmul.allow_tf32={torch.backends.cuda.matmul.allow_tf32}, "
        f"cudnn.allow_tf32={torch.backends.cudnn.allow_tf32}"
    )

    rng = np.random.default_rng(20261225)
    codes = rng.integers(0, 2048, size=(num_frames, TTS_NUM_CODE_GROUPS), dtype=np.int32)

    with torch.no_grad():
        dec_oracle = TorchDecoderF32Oracle(session.snapshot, device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ref_f32 = dec_oracle.decode(codes).cpu().numpy()
        torch.cuda.synchronize()
        torch_ms = (time.perf_counter() - t0) * 1000.0

    expected_samples = num_frames * TTS_SAMPLES_PER_FRAME
    nat_f32 = np.empty(expected_samples, dtype=np.float32)
    nat_i16 = np.empty(expected_samples, dtype=np.int16)

    # Warm once + measure warmed native decode
    rc = session.lib.cuteafd_tts_decode_codes(
        session.owner,
        codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        num_frames,
        nat_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nat_i16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        expected_samples,
    )
    assert rc == 0, f"cuteafd_tts_decode_codes warmup failed rc={rc}"

    t1 = time.perf_counter()
    rc = session.lib.cuteafd_tts_decode_codes(
        session.owner,
        codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        num_frames,
        nat_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nat_i16.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
        expected_samples,
    )
    nat_ms = (time.perf_counter() - t1) * 1000.0
    assert rc == 0, f"cuteafd_tts_decode_codes failed rc={rc}"

    m = metrics(nat_f32, ref_f32)
    ref_i16 = np.clip(np.rint(np.clip(ref_f32, -1.0, 1.0) * 32767.0), -32768.0, 32767.0).astype(np.int16)
    expected_nat_i16 = np.clip(np.rint(np.clip(nat_f32, -1.0, 1.0) * 32767.0), -32768.0, 32767.0).astype(np.int16)
    max_i16_diff = int(np.max(np.abs(nat_i16.astype(np.int32) - ref_i16.astype(np.int32))))
    max_pcm16_conv_lsb_diff = int(np.max(np.abs(nat_i16.astype(np.int32) - expected_nat_i16.astype(np.int32))))

    summary = {
        "frames": num_frames,
        "duration_s": round(expected_samples / TTS_SAMPLE_RATE, 3),
        "snr_db": m["snr_db"],
        "cosine": m["cosine"],
        "max_abs": m["max_abs"],
        "rmse": m["rmse"],
        "max_pcm16_lsb_diff": max_i16_diff,
        "max_pcm16_conv_lsb_diff": max_pcm16_conv_lsb_diff,
        "native_ms": round(nat_ms, 2),
        "torch_f32_ms": round(torch_ms, 2),
    }
    print(f"[decoder F32 oracle ({num_frames} frames)] {json.dumps(summary, indent=2)}")

    if m["snr_db"] < 60.0 or m["max_abs"] > 5e-4:
        abs_diff = np.abs(nat_f32.astype(np.float64) - ref_f32.astype(np.float64))
        top_idx = np.argpartition(abs_diff, -10)[-10:]
        top_idx = top_idx[np.argsort(abs_diff[top_idx])[::-1]]
        print("[decoder diagnostic] top-10 |native - torch| sample diffs:")
        for si in top_idx:
            si_int = int(si)
            frame = si_int // TTS_SAMPLES_PER_FRAME
            print(
                f"  sample={si_int:7d} frame={frame:3d} tile_frame={frame % 16:2d} "
                f"in_frame={si_int % TTS_SAMPLES_PER_FRAME:4d} "
                f"native={nat_f32[si_int]:+.6f} torch={ref_f32[si_int]:+.6f} diff={abs_diff[si_int]:.6e}"
            )
        # Single-tile (16-frame, zero tile seam) check to localize intra-tile vs tile-seam diffs
        n16 = 16 * TTS_SAMPLES_PER_FRAME
        nat16 = np.empty(n16, dtype=np.float32)
        rc16 = session.lib.cuteafd_tts_decode_codes(
            session.owner,
            codes[:16].ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            16,
            nat16.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            None,
            n16,
        )
        assert rc16 == 0
        with torch.no_grad():
            ref16 = dec_oracle.decode(codes[:16]).cpu().numpy()
        m16 = metrics(nat16, ref16)
        print(
            f"[decoder diagnostic] 16-frame single-tile check: "
            f"snr_db={m16['snr_db']:.2f}, cos={m16['cosine']:.8f}, max_abs={m16['max_abs']:.6e}"
        )

    assert m["snr_db"] >= 60.0, f"Decoder SNR < 60 dB: {m['snr_db']:.2f}"
    assert m["cosine"] >= 0.99999, f"Decoder cosine < 0.99999: {m['cosine']:.8f}"
    assert m["max_abs"] <= 5e-4, f"Decoder max_abs > 5e-4: {m['max_abs']:.6e}"
    assert max_pcm16_conv_lsb_diff <= 1, (
        f"Decoder PCM16 conversion mismatch vs round(clamp(nat_f32,-1,1)*32767): "
        f"max_lsb_diff={max_pcm16_conv_lsb_diff} > 1"
    )
    assert max_i16_diff <= 20, f"Decoder PCM16 vs Torch F32 oracle diff > 20 LSB: {max_i16_diff}"
    return summary


# ---------------------------------------------------------------------------
# Mode 3: Standalone CUDA Kernel + Full Engine Memcheck Suite
# ---------------------------------------------------------------------------


def run_memcheck_suite(lib: ctypes.CDLL, snapshot: Path, device_idx: int) -> None:
    import torch
    torch.cuda.set_device(device_idx)
    dev = f"cuda:{device_idx}"

    # 1. NeoX RoPE BF16 + F32
    generator = torch.Generator(device=dev)
    for seed in range(32):
        generator.manual_seed(seed)
        x_bf16 = torch.randn((19, 16, 128), device=dev, dtype=torch.bfloat16, generator=generator)
        # The standalone kernel rotates in FP32 and rounds only the output.
        # Passing BF16 to the checkpoint helper would also round trig and products.
        ref_bf16 = _rope_neox(x_bf16.double(), 7, 1_000_000.0).bfloat16()
        rc = lib.cuteafd_cuda_tts_rope_neox_bf16(x_bf16.data_ptr(), 19, 16, 128, 7, 1_000_000.0, None)
        assert rc == 0, f"NeoX BF16 seed={seed} rc={rc}"
        diff = (x_bf16.float() - ref_bf16.float()).abs().flatten()
        max_abs, index = diff.max(dim=0)
        assert max_abs.item() <= 2e-2, (
            f"NeoX BF16 seed={seed} max_abs={max_abs.item()} > 0.02 at flat index {index.item()} "
            f"native={x_bf16.flatten()[index].item()} reference={ref_bf16.flatten()[index].item()}"
        )

    x_f32 = torch.randn((75, 16, 64), device=dev, dtype=torch.float32).contiguous()
    ref_f32 = _rope_neox(x_f32, 0, 10_000.0)
    rc = lib.cuteafd_cuda_tts_rope_neox_f32(x_f32.data_ptr(), 75, 16, 64, 0, 10_000.0, None)
    assert rc == 0
    assert (x_f32 - ref_f32).abs().max().item() <= 1e-5

    # 2. Fused QK RMSNorm + NeoX RoPE + KV write + Causal GQA BF16
    q = torch.randn((8, 16, 128), device=dev, dtype=torch.bfloat16).contiguous()
    k = torch.randn((8, 8, 128), device=dev, dtype=torch.bfloat16).contiguous()
    v = torch.randn((8, 8, 128), device=dev, dtype=torch.bfloat16).contiguous()
    qn = torch.ones((128,), device=dev, dtype=torch.bfloat16)
    kn = torch.ones((128,), device=dev, dtype=torch.bfloat16)
    kc = torch.zeros((32, 8, 128), device=dev, dtype=torch.bfloat16)
    vc = torch.zeros((32, 8, 128), device=dev, dtype=torch.bfloat16)
    out = torch.empty_like(q)
    rc = lib.cuteafd_cuda_tts_qk_rmsnorm_rope_kv_bf16(
        q.data_ptr(), k.data_ptr(), v.data_ptr(), qn.data_ptr(), kn.data_ptr(),
        kc.data_ptr(), vc.data_ptr(), 8, 0, 16, 8, 128, 1e-6, 1_000_000.0, None,
    )
    assert rc == 0
    rc = lib.cuteafd_cuda_tts_gqa_bf16(q.data_ptr(), kc.data_ptr(), vc.data_ptr(), out.data_ptr(), 8, 0, 16, 8, 128, None)
    assert rc == 0

    # 3. Causal SWA=72 MHA F32
    sq = torch.randn((100, 16, 64), device=dev, dtype=torch.float32).contiguous()
    sk = torch.randn((100, 16, 64), device=dev, dtype=torch.float32).contiguous()
    sv = torch.randn((100, 16, 64), device=dev, dtype=torch.float32).contiguous()
    sout = torch.empty_like(sq)
    rc = lib.cuteafd_cuda_tts_swa_mha_f32(sq.data_ptr(), sk.data_ptr(), sv.data_ptr(), sout.data_ptr(), 100, 16, 64, 72, None)
    assert rc == 0

    # 4. Codebook-0 sampler (min_new_tokens=2, EOS/special suppression, HF sign-aware rep penalty)
    logits = torch.full((3072,), -5.0, device=dev, dtype=torch.float32)
    logits[CODEC_EOS_ID] = 100.0   # must be suppressed at frame 0 & 1!
    logits[2149] = 99.0            # special token in [2048..3072)\{2150}, always suppressed!
    logits[42] = 10.0              # best valid token at frame 0
    logits[43] = 9.7               # 10.0 / 1.05 = 9.5238 < 9.7 -> must win at frame 1 after rep penalty!
    seen = torch.zeros((3072,), device=dev, dtype=torch.uint8)
    tok_out = torch.zeros((1,), device=dev, dtype=torch.int32)
    rc = lib.cuteafd_cuda_tts_sample_codebook0(
        logits.data_ptr(), seen.data_ptr(), tok_out.data_ptr(),
        3072, CODEC_EOS_ID, 0, 2, 1.05, 0, 0.0, 50, 1.0, 12345, None,
    )
    assert rc == 0 and int(tok_out.item()) == 42, f"frame 0 expected 42, got {tok_out.item()}"
    rc = lib.cuteafd_cuda_tts_sample_codebook0(
        logits.data_ptr(), seen.data_ptr(), tok_out.data_ptr(),
        3072, CODEC_EOS_ID, 1, 2, 1.05, 0, 0.0, 50, 1.0, 12345, None,
    )
    assert rc == 0 and int(tok_out.item()) == 43, f"frame 1 expected 43 (after 1.05 rep penalty), got {tok_out.item()}"
    rc = lib.cuteafd_cuda_tts_sample_codebook0(
        logits.data_ptr(), seen.data_ptr(), tok_out.data_ptr(),
        3072, CODEC_EOS_ID, 2, 2, 1.05, 0, 0.0, 50, 1.0, 12345, None,
    )
    assert rc == 0 and int(tok_out.item()) == CODEC_EOS_ID, f"frame 2 expected EOS {CODEC_EOS_ID}, got {tok_out.item()}"

    # Subcode sampler (no rep penalty) + fallback top_p / top_k > 128 + invalid-param rejection
    sub_logits = torch.randn((2048,), device=dev, dtype=torch.float32)
    rc = lib.cuteafd_cuda_tts_sample_subcode(sub_logits.data_ptr(), tok_out.data_ptr(), 2048, 0, 1, 1, 0.9, 50, 1.0, 12345, None)
    assert rc == 0 and 0 <= int(tok_out.item()) < 2048

    # Verify top_k=0 + top_p=0.5 enforces nucleus filtering (never samples tail tokens)
    nuc_logits = torch.full((2048,), -2.0, device=dev, dtype=torch.float32)
    nuc_logits[17] = 10.0
    nuc_logits[19] = 9.9
    for seed in range(1, 33):
        rc = lib.cuteafd_cuda_tts_sample_subcode(
            nuc_logits.data_ptr(), tok_out.data_ptr(), 2048, 0, 1, 1, 1.0, 0, 0.5, seed, None
        )
        assert rc == 0 and int(tok_out.item()) in (17, 19), (
            f"top_k=0 top_p=0.5 leaked tail token {tok_out.item()}"
        )
    # Verify top_k=200 (>128) strictly restricts to the top 200 tokens
    tk200_logits = torch.full((2048,), 0.0, device=dev, dtype=torch.float32)
    tk200_logits[:200] = 0.05
    for seed in range(1, 33):
        rc = lib.cuteafd_cuda_tts_sample_subcode(
            tk200_logits.data_ptr(), tok_out.data_ptr(), 2048, 0, 1, 1, 1.0, 200, 1.0, seed, None
        )
        assert rc == 0 and 0 <= int(tok_out.item()) < 200, (
            f"top_k=200 leaked out-of-top-k token {tok_out.item()}"
        )
    # Verify combined top_k=200 (>128) + top_p=0.5 applies top_p OVER the retained
    # 200 top-k candidates (not over the full 2,048 vocabulary first):
    # With 2,048 equal logits and ascending token-ID tie-breaking:
    # - Correct order (top_k=200 -> IDs 0..199, then top_p=0.5 -> IDs 0..99):
    #   uniform draw u selects floor(u * 100) in 0..99.
    # - Wrong order (top_p=0.5 over 2,048 -> IDs 0..1023, then top_k=200 -> IDs 0..199):
    #   uniform draw u selects floor(u * 200), which lands in 100..199 whenever u >= 0.5.
    def _splitmix64_uniform(seed: int, counter: int) -> float:
        mask = (1 << 64) - 1
        z = (seed ^ (((counter * 0x9E3779B97F4A7C15) + 0xBF58476D1CE4E5B9) & mask)) & mask
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
        z = (z ^ (z >> 31)) & mask
        return (z >> 11) * (1.0 / 9007199254740992.0)

    eq_logits = torch.zeros((2048,), device=dev, dtype=torch.float32)
    fixed_seed = 2
    fixed_counter = 0 * 16 + 1  # frame_idx=0, codebook_idx=1
    fixed_u = _splitmix64_uniform(fixed_seed, fixed_counter)
    wrong_order_tok = int(fixed_u * 200)
    expected_tok = int(fixed_u * 100)
    assert 0.5 <= fixed_u < 1.0 and 100 <= wrong_order_tok < 200 and 0 <= expected_tok < 100, (
        f"seed={fixed_seed} must discriminate wrong-order ({wrong_order_tok}) vs correct ({expected_tok})"
    )
    rc = lib.cuteafd_cuda_tts_sample_subcode(
        eq_logits.data_ptr(), tok_out.data_ptr(), 2048, 0, 1, 1, 1.0, 200, 0.5, fixed_seed, None
    )
    assert rc == 0 and int(tok_out.item()) == expected_tok, (
        f"combined top_k=200 + top_p=0.5 with seed={fixed_seed} expected {expected_tok} "
        f"(top-p-first would pick {wrong_order_tok}), got {tok_out.item()}"
    )
    for seed in range(1, 65):
        u_s = _splitmix64_uniform(seed, fixed_counter)
        rc = lib.cuteafd_cuda_tts_sample_subcode(
            eq_logits.data_ptr(), tok_out.data_ptr(), 2048, 0, 1, 1, 1.0, 200, 0.5, seed, None
        )
        got = int(tok_out.item())
        exp = int(u_s * 100)
        assert rc == 0 and 0 <= got < 100 and got == exp, (
            f"combined top_k=200 + top_p=0.5 seed={seed} expected {exp} (<100), got {got}"
        )
    # Invalid top_p rejected cleanly
    assert lib.cuteafd_cuda_tts_sample_subcode(
        nuc_logits.data_ptr(), tok_out.data_ptr(), 2048, 0, 1, 1, 1.0, 0, 0.0, 1, None
    ) != 0
    assert lib.cuteafd_cuda_tts_sample_subcode(
        nuc_logits.data_ptr(), tok_out.data_ptr(), 2048, 0, 1, 1, 1.0, 0, 1.5, 1, None
    ) != 0

    # 5. SnakeBeta + clamp_pcm16
    sx = torch.randn((64, 96), device=dev, dtype=torch.float32).contiguous()
    sa = torch.randn((96,), device=dev, dtype=torch.float32)
    sb = torch.randn((96,), device=dev, dtype=torch.float32)
    sy = torch.empty_like(sx)
    rc = lib.cuteafd_cuda_tts_snake_beta_f32(sx.data_ptr(), sa.data_ptr(), sb.data_ptr(), sy.data_ptr(), 64, 96, None)
    assert rc == 0
    wav_in = torch.linspace(-1.5, 1.5, 1920, device=dev, dtype=torch.float32)
    wav_f = torch.empty_like(wav_in)
    wav_i = torch.empty((1920,), device=dev, dtype=torch.int16)
    rc = lib.cuteafd_cuda_tts_clamp_pcm16_f32(wav_in.data_ptr(), wav_f.data_ptr(), wav_i.data_ptr(), 1920, None)
    assert rc == 0
    torch.cuda.synchronize()
    wav_f_np = wav_f.cpu().numpy()
    wav_i_np = wav_i.cpu().numpy()
    wav_exp_i = np.clip(np.rint(np.clip(wav_f_np, -1.0, 1.0) * 32767.0), -32768.0, 32767.0).astype(np.int16)
    assert int(np.max(np.abs(wav_i_np.astype(np.int32) - wav_exp_i.astype(np.int32)))) <= 1

    # 6. Full owner lifecycle + prefill input checks + oracle sequencing + short synthesize
    with NativeTtsSession(lib, snapshot, device_idx) as sess:
        tok = load_text_tokenizer(snapshot)
        text_ids = tok.encode("Hello.", add_special_tokens=False)
        _, meta = resolve_voice_and_language("vivian", "english")
        inp, _keep = make_piece_input(text_ids, meta)

        # 6a. Talker step oracle BEFORE prefill must fail closed
        dummy_codes = (ctypes.c_int32 * 16)(*([10] * 16))
        out_lg = np.empty(3072, dtype=np.float32)
        out_hid = np.empty(1024, dtype=np.float32)
        assert lib.cuteafd_tts_talker_step_oracle(
            sess.owner, dummy_codes, 0,
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ) != 0, "talker_step_oracle before prefill must fail"

        # 6b. Malformed prefill inputs (u32 wrap, null text_ids, OOB codec IDs) fail before enqueueing
        bad_wrap = TtsPieceInput()
        ctypes.memmove(ctypes.byref(bad_wrap), ctypes.byref(inp), ctypes.sizeof(TtsPieceInput))
        bad_wrap.text_len = 0xFFFFFFFF
        prefill_len_out = ctypes.c_uint32(0)
        assert lib.cuteafd_tts_talker_prefill_oracle(
            sess.owner, ctypes.byref(bad_wrap),
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(prefill_len_out),
        ) != 0, "u32-wrapping text_len must fail"

        bad_null = TtsPieceInput()
        ctypes.memmove(ctypes.byref(bad_null), ctypes.byref(inp), ctypes.sizeof(TtsPieceInput))
        bad_null.text_ids = None
        bad_null.text_len = 4
        assert lib.cuteafd_tts_talker_prefill_oracle(
            sess.owner, ctypes.byref(bad_null),
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(prefill_len_out),
        ) != 0, "null text_ids with text_len > 0 must fail"

        bad_meta = TtsPieceInput()
        ctypes.memmove(ctypes.byref(bad_meta), ctypes.byref(inp), ctypes.sizeof(TtsPieceInput))
        bad_meta.meta_codec_ids[0] = 3072
        assert lib.cuteafd_tts_talker_prefill_oracle(
            sess.owner, ctypes.byref(bad_meta),
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(prefill_len_out),
        ) != 0, "OOB meta_codec_id must fail"

        bad_pad = TtsPieceInput()
        ctypes.memmove(ctypes.byref(bad_pad), ctypes.byref(inp), ctypes.sizeof(TtsPieceInput))
        bad_pad.codec_pad_id = -1
        assert lib.cuteafd_tts_talker_prefill_oracle(
            sess.owner, ctypes.byref(bad_pad),
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(prefill_len_out),
        ) != 0, "OOB codec_pad_id must fail"

        # 6c. Valid prefill -> skipped position fails, consecutive position succeeds, repeated position fails
        rc = lib.cuteafd_tts_talker_prefill_oracle(
            sess.owner, ctypes.byref(inp),
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.byref(prefill_len_out),
        )
        assert rc == 0 and prefill_len_out.value > 0
        plen = int(prefill_len_out.value)
        assert lib.cuteafd_tts_talker_step_oracle(
            sess.owner, dummy_codes, plen + 1,
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ) != 0, "skipped talker step position must fail"
        assert lib.cuteafd_tts_talker_step_oracle(
            sess.owner, dummy_codes, plen,
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ) == 0, "consecutive talker step position must succeed"
        assert lib.cuteafd_tts_talker_step_oracle(
            sess.owner, dummy_codes, plen,
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ) != 0, "reused talker step position must fail"

        samp = TtsSamplingParams(
            do_sample=0, temperature=0.0, top_k=50, top_p=1.0, repetition_penalty=1.05,
            subtalker_do_sample=0, subtalker_temperature=0.0, subtalker_top_k=50, subtalker_top_p=1.0,
            min_new_tokens=2, max_frames=32, utterance_seed=42,
        )
        pcm = np.empty(32 * TTS_SAMPLES_PER_FRAME, dtype=np.int16)
        out_struct = TtsPieceOutput(
            out_pcm_i16=pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            out_pcm_f32=None,
            max_samples=len(pcm),
            out_codes=None,
            out_num_frames=0,
            out_hit_max_frames=0,
        )
        rc = lib.cuteafd_tts_synthesize_piece(sess.owner, ctypes.byref(inp), ctypes.byref(samp), ctypes.byref(out_struct))
        assert rc == 0 and out_struct.out_num_frames > 0
        # synthesize_piece invalidates oracle step sequence
        assert lib.cuteafd_tts_talker_step_oracle(
            sess.owner, dummy_codes, plen + 1,
            out_lg.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            out_hid.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ) != 0, "talker_step_oracle after synthesize_piece must fail"

        # Compare streamed tiles against whole-piece synthesis, including an
        # exact boundary, a short tail and speech beyond the 72-frame SWA.
        callback = ctypes.CFUNCTYPE(
            ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int16), ctypes.c_uint32
        )
        grouped = lib.cuteafd_tts_synthesize_grouped
        grouped.argtypes = [*lib.cuteafd_tts_synthesize_piece.argtypes, callback, ctypes.c_void_p]
        grouped.restype = ctypes.c_int32

        def counts():
            ledger = TtsLedger()
            assert lib.cuteafd_tts_get_ledger(sess.owner, ctypes.byref(ledger)) == 0
            return ledger.utterances, ledger.frames_generated

        for minimum, limit in ((16, 16), (32, 32), (33, 33), (113, 113), (400, 400), (17, 400)):
            samp.min_new_tokens, samp.max_frames = minimum, limit
            samples = limit * TTS_SAMPLES_PER_FRAME
            pcm = np.empty(samples, dtype=np.int16)
            waveform = np.empty(samples, dtype=np.float32)
            codes = np.empty((limit, TTS_NUM_CODE_GROUPS), dtype=np.int32)
            out_struct.max_samples = samples
            out_struct.out_pcm_i16 = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))
            out_struct.out_pcm_f32 = waveform.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            out_struct.out_codes = codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
            args = (sess.owner, ctypes.byref(inp), ctypes.byref(samp), ctypes.byref(out_struct))
            assert lib.cuteafd_tts_synthesize_piece(*args) == 0
            length = out_struct.out_num_frames
            capped = out_struct.out_hit_max_frames
            assert minimum <= length <= limit and capped == (length == limit)
            valid = length * TTS_SAMPLES_PER_FRAME
            arrays = (codes[:length], waveform[:valid], pcm[:valid])
            expected = [a.tobytes() for a in arrays]
            if limit == 32:
                # The callback ABI requires PCM16. Plain F32-only synthesis
                # remains valid and must produce exactly the same waveform.
                out_struct.out_pcm_i16 = None
                calls = []

                @callback
                def unexpected(_ctx, _ptr, frames):
                    calls.append(frames)
                    return 0

                before = counts()
                assert grouped(*args, unexpected, None) != 0
                assert not calls and counts() == before
                waveform.view(np.uint8).fill(0xA5)
                assert lib.cuteafd_tts_synthesize_piece(*args) == 0
                assert waveform.tobytes() == expected[1]
                out_struct.out_pcm_i16 = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))

            # Eight-frame turns must be interleaved with completed tiles.
            # The last tile always comes back in the ordinary piece result.
            schedule = []
            for end in range(8, length, 8):
                schedule.append(0)
                if end % 16 == 0:
                    schedule.append(16)
            schedule.append(0)
            prefix = ((length - 1) // 16) * 16 * TTS_SAMPLES_PER_FRAME
            # Cancel before audio, at first delivery and after resumption. Each
            # subsequent call must be independent of all prior decoder history.
            # Also cancel on delivery and just before the final full tile
            # for an exact two-tile piece, then reuse the same owner.
            stops = {32: (3, len(schedule)), 33: (1, 3, 6)}
            for stop_at in (*stops.get(limit, ()), None):
                events = []
                tiles = []

                @callback
                def resume(_ctx, ptr, frames):
                    events.append((frames, bool(ptr)))
                    if frames and ptr:
                        tiles.append(ctypes.string_at(ptr, frames * TTS_SAMPLES_PER_FRAME * 2))
                    return int(len(events) != stop_at)

                for array in arrays:
                    array.view(np.uint8).fill(0xA5)
                pieces, frames = counts()
                assert grouped(*args, resume, None) == 0
                assert counts() == ((pieces, frames) if stop_at else (pieces + 1, frames + length))
                assert events == [(n, n > 0) for n in schedule[:stop_at]]
                delivered = sum(schedule[:stop_at]) * TTS_SAMPLES_PER_FRAME * 2
                assert b"".join(tiles) == expected[2][:delivered]
                if stop_at:
                    assert not out_struct.out_num_frames and not out_struct.out_hit_max_frames
                else:
                    assert out_struct.out_num_frames == length and out_struct.out_hit_max_frames == capped
                    for name, actual, want in zip(("codes", "waveform", "pcm"), arrays, expected):
                        assert actual.tobytes() == want, (length, name)
                    assert b"".join(tiles) == pcm[:prefix].tobytes()
    print("[memcheck] all standalone CUDA kernels + full engine lifecycle passed cleanly!")


# ---------------------------------------------------------------------------
# Mode 4: Audible Quality WAV Pack & Re-Transcription WER Suite
# ---------------------------------------------------------------------------

WER_CASES = [
    # Multi-seed core English & Chinese
    ("en_seed42", "vivian", "english", 42, "The quick brown fox jumps over the lazy dog near the riverside."),
    ("en_seed1337", "ryan", "english", 1337, "The quick brown fox jumps over the lazy dog near the riverside."),
    ("en_seed2026", "aiden", "english", 2026, "The quick brown fox jumps over the lazy dog near the riverside."),
    ("zh_seed42", "serena", "chinese", 42, "今天天气非常晴朗，适合出门散步和喝茶。"),
    ("zh_seed1337", "vivian", "chinese", 1337, "今天天气非常晴朗，适合出门散步和喝茶。"),
    ("zh_seed2026", "uncle_fu", "chinese", 2026, "今天天气非常晴朗，适合出门散步和喝茶。"),
    # Remaining 8 official languages
    ("ja_ono_anna", "ono_anna", "japanese", 42, "おはようございます。今日はとても良い天気ですね。"),
    ("ko_sohee", "sohee", "korean", 42, "안녕하세요. 오늘 회의는 오후 세 시에 시작합니다."),
    ("de_ryan", "ryan", "german", 42, "Guten Morgen, die Konferenz beginnt um neun Uhr dreißig."),
    ("fr_serena", "serena", "french", 42, "Bonjour à tous, bienvenue dans cette démonstration vocale."),
    ("ru_ryan", "ryan", "russian", 42, "Добрый день, сегодня отличная погода для прогулки."),
    ("pt_vivian", "vivian", "portuguese", 42, "Olá, obrigado por testar o sintetizador de voz hoje."),
    ("es_serena", "serena", "spanish", 42, "Hola a todos, el tren sale de la estación central a las cinco."),
    ("it_aiden", "aiden", "italian", 42, "Buongiorno, il progetto è pronto per la verifica finale."),
    # Dialect speakers (Eric -> Sichuan 2062, Dylan -> Beijing 2074 on auto/chinese)
    ("dialect_eric_sichuan_auto", "eric", "auto", 42, "巴适得很，今天晚上我们去吃火锅嘛。"),
    ("dialect_dylan_beijing_auto", "dylan", "auto", 42, "今儿天气真不错，咱们去胡同里转转吧。"),
    # Edge cases: numbers/dates, code-switching, 1-word, >500-char multi-sentence
    ("edge_numbers_dates", "aiden", "english", 42, "Order number 48219 ships on October 3rd, 2026 for $1,249.95 via express courier."),
    ("edge_codeswitch", "vivian", "auto", 42, "Hello everyone, 今天我们来测试 CuteAFD 的 Qwen3 TTS sidecar 性能。"),
    ("edge_one_word_en", "ryan", "english", 42, "Hello."),
    ("edge_one_word_zh", "serena", "chinese", 42, "谢谢。"),
    (
        "edge_long_500plus",
        "serena",
        "english",
        42,
        "In a well-designed distributed inference system, latency predictability matters just as much as peak throughput. "
        "When an auxiliary speech synthesizer shares a single GPU with a large primary language model, every megabyte of memory "
        "must have a clear owner and zero hidden caches. Sentence-boundary chunking keeps each synthesis piece short, prevents "
        "runaway autoregressive loops, and allows interactive voice sessions to preempt background requests cleanly. "
        "Finally, validating every kernel against an independent floating-point oracle ensures clear, natural audio across "
        "all ten supported languages and regional dialects without silent regressions.",
    ),
]


def _normalize_for_wer(text: str) -> list[str]:
    cleaned = re.sub(r"[^\w\s]", " ", text.lower())
    return [w for w in cleaned.split() if w]


def _word_error_rate(ref: str, hyp: str) -> float:
    r = _normalize_for_wer(ref)
    h = _normalize_for_wer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    dp = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        prev = dp[0]
        dp[0] = i
        for j, hw in enumerate(h, 1):
            cur = dp[j]
            dp[j] = prev if rw == hw else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1] / len(r)


def _transcribe_wav(wav_path: Path, asr_endpoint: str | None) -> str | None:
    if not asr_endpoint:
        return None
    import urllib.request
    boundary = "----CuteAfdWerBoundary"
    data = wav_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{wav_path.name}"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + data + (
        f"\r\n--{boundary}\r\n"
        'Content-Disposition: form-data; name="model"\r\n\r\nwhisper-1\r\n'
        f"--{boundary}--\r\n"
    ).encode()
    req = urllib.request.Request(
        asr_endpoint,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        return payload.get("text", "")


def _detect_code_repetition_loop(codes: np.ndarray, window: int = 12) -> bool:
    """Flag severe acoustic repetition loops (identical codebook-0 token >= window times in a row)."""
    if codes.shape[0] < window:
        return False
    c0 = codes[:, 0]
    run = 1
    for i in range(1, len(c0)):
        if c0[i] == c0[i - 1]:
            run += 1
            if run >= window:
                return True
        else:
            run = 1
    return False


def run_wer_suite(
    session: NativeTtsSession,
    wav_pack_dir: Path,
    asr_endpoint: str | None = None,
) -> dict[str, Any]:
    tok = load_text_tokenizer(session.snapshot)
    wav_pack_dir.mkdir(parents=True, exist_ok=True)
    results = []
    runaway_count = 0
    rep_loop_count = 0

    for case_id, speaker, language, seed, text in WER_CASES:
        pieces = split_text_into_pieces(text)
        _, meta = resolve_voice_and_language(speaker, language)
        all_pcm: list[np.ndarray] = []
        total_frames = 0
        hit_max = False
        has_rep_loop = False
        t0 = time.perf_counter()

        for p_idx, piece in enumerate(pieces):
            text_ids = tok.encode(piece, add_special_tokens=False)
            max_f = piece_max_frames(len(text_ids))
            inp, _keep = make_piece_input(text_ids, meta)
            samp = TtsSamplingParams(
                do_sample=1,
                temperature=0.9,
                top_k=50,
                top_p=1.0,
                repetition_penalty=1.05,
                subtalker_do_sample=1,
                subtalker_temperature=0.9,
                subtalker_top_k=50,
                subtalker_top_p=1.0,
                min_new_tokens=2,
                max_frames=max_f,
                utterance_seed=seed + p_idx,
            )
            pcm = np.empty(max_f * TTS_SAMPLES_PER_FRAME, dtype=np.int16)
            codes = np.empty((max_f, TTS_NUM_CODE_GROUPS), dtype=np.int32)
            out_struct = TtsPieceOutput(
                out_pcm_i16=pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                out_pcm_f32=None,
                max_samples=len(pcm),
                out_codes=codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_num_frames=0,
                out_hit_max_frames=0,
            )
            rc = session.lib.cuteafd_tts_synthesize_piece(
                session.owner, ctypes.byref(inp), ctypes.byref(samp), ctypes.byref(out_struct)
            )
            assert rc == 0, f"synthesize_piece failed on {case_id} piece {p_idx} rc={rc}"
            nf = int(out_struct.out_num_frames)
            total_frames += nf
            if out_struct.out_hit_max_frames:
                hit_max = True
            if _detect_code_repetition_loop(codes[:nf]):
                has_rep_loop = True
            all_pcm.append(pcm[: nf * TTS_SAMPLES_PER_FRAME].copy())

        elapsed = time.perf_counter() - t0
        full_pcm = np.concatenate(all_pcm) if all_pcm else np.zeros(0, dtype=np.int16)
        audio_s = len(full_pcm) / TTS_SAMPLE_RATE
        rtf = elapsed / max(audio_s, 1e-6)
        ms_per_frame = (elapsed * 1000.0) / max(total_frames, 1)
        wav_path = wav_pack_dir / f"{case_id}.wav"
        write_wav_pcm16(wav_path, full_pcm)

        if hit_max:
            runaway_count += 1
        if has_rep_loop:
            rep_loop_count += 1

        entry: dict[str, Any] = {
            "case_id": case_id,
            "speaker": speaker,
            "language": language,
            "seed": seed,
            "pieces": len(pieces),
            "frames": total_frames,
            "audio_s": round(audio_s, 2),
            "elapsed_s": round(elapsed, 3),
            "ms_per_frame": round(ms_per_frame, 2),
            "rtf": round(rtf, 4),
            "hit_max_frames": hit_max,
            "repetition_loop": has_rep_loop,
            "wav": str(wav_path),
        }
        transcript = _transcribe_wav(wav_path, asr_endpoint)
        if transcript is not None:
            entry["transcript"] = transcript
            entry["wer"] = round(_word_error_rate(text, transcript), 4)
        results.append(entry)
        print(
            f"[wer] {case_id:26s} pieces={len(pieces)} frames={total_frames:3d} "
            f"audio={audio_s:5.2f}s elapsed={elapsed:5.3f}s ({ms_per_frame:5.2f} ms/frame) "
            f"rtf={rtf:.3f} hit_max={hit_max} rep={has_rep_loop}"
        )

    tot_frames = sum(r["frames"] for r in results)
    tot_audio_s = sum(r["audio_s"] for r in results)
    tot_elapsed_s = sum(r["elapsed_s"] for r in results)
    summary = {
        "cases": len(results),
        "total_frames": tot_frames,
        "total_audio_s": round(tot_audio_s, 2),
        "total_elapsed_s": round(tot_elapsed_s, 3),
        "overall_ms_per_frame": round((tot_elapsed_s * 1000.0) / max(tot_frames, 1), 2),
        "overall_rtf": round(tot_elapsed_s / max(tot_audio_s, 1e-6), 4),
        "mean_rtf": round(float(np.mean([r["rtf"] for r in results])), 4),
        "runaway_missed_eos": runaway_count,
        "repetition_loops": rep_loop_count,
        "wav_pack_dir": str(wav_pack_dir),
        "results": results,
    }
    print(
        f"[wer summary] cases={summary['cases']} frames={tot_frames} "
        f"audio={summary['total_audio_s']:.2f}s elapsed={summary['total_elapsed_s']:.3f}s "
        f"ms/frame={summary['overall_ms_per_frame']:.2f} overall_rtf={summary['overall_rtf']:.4f} "
        f"mean_rtf={summary['mean_rtf']:.4f} runaway={runaway_count} rep_loops={rep_loop_count}"
    )
    (wav_pack_dir / "report.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    assert runaway_count == 0, f"Detected {runaway_count} runaway missed-EOS loops!"
    assert rep_loop_count == 0, f"Detected {rep_loop_count} severe repetition loops!"
    return summary


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen3-TTS-12Hz-0.6B-CustomVoice GPU oracle & qualification")
    parser.add_argument("--snapshot", type=Path, required=True, help="Path to HF Qwen3-TTS-12Hz-0.6B-CustomVoice snapshot")
    parser.add_argument("--native-lib", type=Path, required=True, help="Path to libcuteafd_native.so")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index")
    parser.add_argument("--mode", choices=("all", "talker", "decoder", "memcheck", "wer"), default="all")
    parser.add_argument("--talker-steps", type=int, default=16, help="Teacher-forced Talker+CP steps")
    parser.add_argument("--decoder-frames", type=int, default=320, help="Frames for explicit-F32 decoder oracle (>=300)")
    parser.add_argument("--wav-pack-dir", type=Path, default=Path("./qwen3-tts-wav-pack"))
    parser.add_argument("--asr-endpoint", default=None, help="Optional OpenAI-compatible /v1/audio/transcriptions URL")
    parser.add_argument("--run-sanitizer", action="store_true", help="Invoke compute-sanitizer --tool memcheck subprocess")
    args = parser.parse_args()

    if args.run_sanitizer:
        cmd = [
            "compute-sanitizer",
            "--tool", "memcheck",
            "--error-exitcode=1",
            sys.executable,
            str(Path(__file__).resolve()),
            "--snapshot", str(args.snapshot),
            "--native-lib", str(args.native_lib),
            "--device", str(args.device),
            "--mode", "memcheck",
        ]
        print(f"[sanitizer] running: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        if args.mode == "memcheck":
            return 0

    lib = load_native_lib(args.native_lib)
    if args.mode == "memcheck":
        run_memcheck_suite(lib, args.snapshot, args.device)
        return 0

    device_str = f"cuda:{args.device}"
    report: dict[str, Any] = {}
    with NativeTtsSession(lib, args.snapshot, args.device) as session:
        if args.mode in ("all", "talker"):
            report["talker"] = run_talker_oracle(session, device_str, steps=args.talker_steps)
        if args.mode in ("all", "decoder"):
            report["decoder"] = run_decoder_oracle(session, device_str, num_frames=args.decoder_frames)
        if args.mode in ("all", "wer"):
            report["wer"] = run_wer_suite(session, args.wav_pack_dir, asr_endpoint=args.asr_endpoint)

    print("[oracle] ALL REQUESTED QUALIFICATION CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
