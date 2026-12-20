"""Reference decoders for FITQ codes that the engine's oracle does not know yet.

Written from the format document of the pinned fork (``docs/exl3-fitq-layout.md``), on NumPy alone: no code of the
quantizer, its kernels or its torch decoder is used, so a mistake they share cannot hide here. A code leaves this file once
the pinned SparkInfer's reference (``tests/_reference/fitq_trellis.py``) decodes it. A package checked only here says so in
its provenance and its verification report (``verify.engine_gaps``)."""
from __future__ import annotations

import math

import numpy as np

MULTIPLIERS = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], np.uint32)


def _matrix_positions():
    """(row, column) in the 16 x 16 tile of stream value ``p`` (section 3.1)."""
    p = np.arange(256)
    return 8 * ((p >> 1) & 1) + 2 * ((p >> 3) & 3) + (p & 1), 8 * ((p >> 2) & 1) + (p >> 5)


def _q2k3p5(words):
    """Section 3.6: ``words`` uint32 [tiles, 28] -> integer codes [tiles, 256] in stream order."""
    ring = np.unpackbits(words[:, :12].astype(">u4").view(np.uint8), axis=1)          # 384 bits, the most significant first
    steps = np.arange(64)
    window = ring[:, (6 * steps[:, None] - 18 + np.arange(24)) % 384].astype(np.uint32)
    state = (window << np.arange(23, -1, -1, dtype=np.uint32)).sum(-1, dtype=np.uint32)
    product = state * MULTIPLIERS[steps & 3]
    coarse = [((product >> np.uint32(8 * v)) & 15) + ((product >> np.uint32(8 * v + 4)) & 15) for v in range(4)]
    packed = words[:, 12 + (steps >> 2)]
    fine = [(packed >> (8 * v + 2 * (steps & 3)).astype(np.uint32)) & 3 for v in range(4)]
    return (np.stack(coarse, -1) + 4 * np.stack(fine, -1)).reshape(len(words), 256)


SECOND_MULTIPLIERS = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], np.uint32)


def _fine_words(fine, bits, steps):
    """Section 3.7's fine word of every step: ``fine`` uint32 [tiles, words] -> uint32 [tiles, 64], byte ``v`` value ``v``."""
    if bits == 0:
        return np.zeros((len(fine), 64), np.uint32)
    if bits == 1:                                                                       # 8 steps a word
        return (fine[:, steps >> 3] >> (steps & 7).astype(np.uint32)) & np.uint32(0x01010101)
    if bits == 2:
        return (fine[:, steps >> 2] >> (2 * (steps & 3)).astype(np.uint32)) & np.uint32(0x03030303)
    if bits == 4:
        return (fine[:, steps >> 1] >> (4 * (steps & 1)).astype(np.uint32)) & np.uint32(0x0F0F0F0F)
    group, i = steps >> 3, steps & 7                                                    # 3 bits: 8 steps in 3 words
    u = [fine[:, 3 * group + j] for j in range(3)]
    early = np.where(i < 6, i >> 1, 0)
    pick = np.choose(early, u)
    f = (pick >> (3 * (i & 1)).astype(np.uint32)) & np.uint32(0x07070707)
    f6 = ((u[0] >> 6) & np.uint32(0x03030303)) | ((u[1] >> 4) & np.uint32(0x04040404))
    f7 = ((u[1] >> 7) & np.uint32(0x01010101)) | ((u[2] >> 5) & np.uint32(0x06060606))
    return np.where(i == 6, f6, np.where(i == 7, f7, f)).astype(np.uint32)


def _stream(value, window, ks, fine_bits, sc, delta):
    """Section 3.7: the stream codes of value function ``value`` (Q2 or Q3), window ``window`` and ``ks`` new bits per
    step -> a decoder of uint32 [tiles, words] to integer codes [tiles, 256] in stream order."""
    def decode(words):
        ring = np.unpackbits(words[:, :2 * ks].astype(">u4").view(np.uint8), axis=1)  # 64 ks bits, the most significant first
        steps = np.arange(64)
        bits = ring[:, (ks * (steps[:, None] + 1) - window + np.arange(window)) % (64 * ks)].astype(np.uint64)
        state = (bits << np.arange(window - 1, -1, -1, dtype=np.uint64)).sum(-1, dtype=np.uint64).astype(np.uint32)
        a = state * MULTIPLIERS[steps & 3]
        b = state * SECOND_MULTIPLIERS[steps & 3]
        nibbles = np.uint32(0x0F0F0F0F)
        c = (a & nibbles) + ((a >> 4) & nibbles)
        if value in ("q3", "q4"):
            c = c + (b & nibbles)
        if value == "q4":
            c = c + ((b >> 4) & nibbles)
        r = np.uint32(sc) * c + np.uint32(delta) * _fine_words(words[:, 2 * ks:], fine_bits, steps)
        return np.stack([(r >> np.uint32(8 * v)) & np.uint32(0xFF) for v in range(4)], -1).reshape(len(words), 256)
    return decode


# name -> (u32 words per tile, decoder, centre, unit as FP32 bits)
CODES = {
    "fitq_fq2": (16, _stream("q3", 32, 8, 0, 1, 0), 22.5, 0x3E004030),
    "fitq_q3k2p5": (20, _stream("q3", 32, 10, 0, 1, 0), 22.5, 0x3E05617A),
    "fitq_fq3": (24, _stream("q2", 32, 8, 1, 1, 8), 19.0, 0x3E18A01C),
    "fitq_q2k3p5": (28, _q2k3p5, 21.0, 0x3E14F4B8),
    "fitq_q3k4p5": (36, _stream("q3", 32, 10, 2, 1, 4), 28.5, 0x3DFCE181),
    "fitq_q3k5": (40, _stream("q3", 32, 8, 3, 4, 7), 114.5, 0x3D073D59),
    "fitq_q3k5p5": (44, _stream("q3", 24, 6, 4, 3, 4), 97.5, 0x3D1DDC2B),
}


def decode_tiles(data, name):
    """FP32 values at unit row scale (section 4) of packed tiles: ``[tiles, 16, 16]`` in matrix order."""
    count, decode, centre, unit = CODES[name]
    codes = decode(np.frombuffer(data, "<u4").reshape(-1, count).astype(np.uint32)).astype(np.float32)
    values = (codes - np.float32(centre)) * np.array([unit], np.uint32).view(np.float32)[0]
    rows, columns = _matrix_positions()
    tiles = np.empty((len(values), 16, 16), np.float32)
    tiles[:, rows, columns] = values
    return tiles


# FITQ 2.0 (``docs/FORMAT_2_DEV.md`` of the format project, written from the spec text alone). Every code stores its
# coarse ring words, then its fine words planar (fq4 and fq6 too: the MC interleave is gone). Value ``p`` of a tile is
# output ``p >> 4``, input ``p & 15``, and tiles lie input-major: ``streams[K / 16, N / 16, W]``.
# name -> (u32 words per tile, decoder, centre, unit as FP32 bits, the code's width in bits)
V2_CODES = {
    "fq2": (16, _stream("q3", 32, 8, 0, 1, 0), 22.5, 0x3E004030, 2),
    "fq2p5": (20, _stream("q3", 32, 10, 0, 1, 0), 22.5, 0x3E05617A, 2.5),
    "fq3": (24, _stream("q2", 32, 8, 1, 1, 8), 19.0, 0x3E18A01C, 3),
    "fq3p5": (28, _stream("q2", 24, 6, 2, 1, 4), 21.0, 0x3E14F4B8, 3.5),
    "fq4": (32, _stream("q3", 32, 8, 2, 1, 4), 28.5, 0x3DF62ACF, 4),
    "fq4p5": (36, _stream("q3", 32, 10, 2, 1, 4), 28.5, 0x3DFCE181, 4.5),
    "fq5": (40, _stream("q3", 32, 8, 3, 4, 7), 114.5, 0x3D073D59, 5),
    "fq5p5": (44, _stream("q3", 24, 6, 4, 3, 4), 97.5, 0x3D1DDC2B, 5.5),
    "fq6": (48, _stream("q4", 32, 8, 4, 3, 4), 120.0, 0x3D116618, 6),
}


def f32(bits):
    return np.array([bits], np.uint32).view(np.float32)[0]


def v2_values(words, code):
    """uint32 ``[tiles, W]`` -> codes ``[tiles, 256]`` (uint8) in a tile's value order."""
    count, decode = V2_CODES[code][:2]
    words = np.ascontiguousarray(words, dtype=np.uint32).reshape(-1, count)
    return decode(words).astype(np.uint8)


def v2_codes(streams, code, outputs, inputs):
    """``streams`` uint32 ``[K / 16, N / 16, W]`` -> codes ``q`` uint8 ``[N, K]``, row ``n`` output, column ``k`` input."""
    count = V2_CODES[code][0]
    values = v2_values(np.asarray(streams).reshape(-1, count), code)
    tiles = values.reshape(inputs // 16, outputs // 16, 16, 16)          # [kt, nt, output in tile, input in tile]
    return np.ascontiguousarray(tiles.transpose(1, 2, 0, 3).reshape(outputs, inputs))


def v2_rotated(q, code, s_row, unit=None):
    """The rotated-basis FP32 weight: ``((fp32(q) - centre) * unit) * s_row``, left to right; plain8: ``s_row * (u - 128)``."""
    s_row = np.asarray(s_row, np.float32)[:, None]
    if code == "plain8":
        return s_row * (np.asarray(q).astype(np.float32) - np.float32(128.0))
    _, _, centre, bits, _ = V2_CODES[code]
    unit = f32(bits) if unit is None else np.float32(unit)
    return ((np.asarray(q).astype(np.float32) - np.float32(centre)) * unit) * s_row


def sign_bits(words, count):
    """Packed ``signs`` words (LSB first, bit 1 = multiply by -1) -> FP64 +-1 ``[count]``."""
    words = np.asarray(words, np.uint32)
    index = np.arange(count)
    flips = (words[index // 32] >> (index % 32).astype(np.uint32)) & np.uint32(1)
    return np.where(flips == 1, -1.0, 1.0)


def pack_signs(signs):
    """+-1 (or boolean flip) vector -> packed ``signs`` words: LSB first, bit 1 = -1, unused high bits 0."""
    signs = np.asarray(signs)
    flips = signs if signs.dtype == np.bool_ else signs < 0
    padded = np.zeros(len(flips) + -len(flips) % 32, np.uint64)
    padded[:len(flips)] = flips
    return (padded.reshape(-1, 32) << np.arange(32, dtype=np.uint64)).sum(axis=1).astype(np.uint32)


def _hadamard_rows(x, block):
    """The normalized Sylvester Hadamard transform of every ``block``-wide run along the last axis, in FP64:
    butterflies over pairs at distance 1, 2, 4, ... then one division by sqrt(block)."""
    rows, width = x.shape
    y = x.reshape(rows, width // block, block).copy()
    half = 1
    while half < block:
        y = y.reshape(rows, width // block, block // (2 * half), 2, half)
        low, high = y[:, :, :, 0, :].copy(), y[:, :, :, 1, :].copy()
        y[:, :, :, 0, :], y[:, :, :, 1, :] = low + high, low - high
        half *= 2
    return y.reshape(rows, width) / math.sqrt(block)


def v2_unrotate(rotated, sign_in, rot_in, sign_out, rot_out):
    """Original basis ``W = diag(s_out) H_out W~ H_in diag(s_in)``, in FP64 and rounded once to FP32."""
    x = np.asarray(rotated, np.float64)
    if rot_in > 1:
        x = _hadamard_rows(x, rot_in) * sign_in[None, :]
    if rot_out > 1:
        x = _hadamard_rows(np.ascontiguousarray(x.T), rot_out).T * sign_out[:, None]
    return np.ascontiguousarray(x).astype(np.float32)
