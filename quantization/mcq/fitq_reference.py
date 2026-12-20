"""The tool's own FITQ 2.0 decoder, written from the format text alone (``FORMAT_2_DEV.md`` of the format project and
the pinned fork's ``docs/exl3-fitq-layout.md``), on NumPy alone: no code of the quantizer, its kernels or its torch
decoder is used, so a mistake they share cannot hide here. ``verify`` and ``fitq2_verify`` hold the pinned fork's decode
to it bit for bit, beside the engine oracle's code values. The codes below 2 bits (#1051) follow the value functions
the fork states in words (``fitq_q.py``'s table of U4, Q2, LIN and TERN at 8 and 16 values a step, and the codes' rows
in ``fitq.py``) with the stream rule of the layout's section 3.7; the engine oracle has none of them yet."""
from __future__ import annotations

import math

import numpy as np

MULTIPLIERS = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], np.uint32)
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


NIBBLES, PAIRS, ODD = np.uint32(0x0F0F0F0F), np.uint32(0x03030303), np.uint32(0x55555555)


def _value_words(value, a, b, per_step):
    """The coarse value words of one step from its products ``a = x K0`` and ``b = x K1`` (u32, wrapping): one word
    per 4 values, value ``4 j + e`` in byte ``e`` of word ``j``.

    4 values: Q2 is the nibble sum of ``a``; Q3 adds ``b``'s low nibbles; Q4 adds both of ``b``'s.
    8 values: Q2 is the nibble sums of ``a``, then of ``b`` (0 .. 30); U4 is ``a``'s low nibbles, then its high ones
    (0 .. 15). 16 values: LIN is ``a``'s four 2-bit fields of every byte, lowest first (0 .. 3); TERN is the same fields
    of ``a``'s pairwise bit counts, ``a - ((a >> 1) & 0x55555555)`` (0 .. 2)."""
    def nibble_sum(x):
        return (x & NIBBLES) + ((x >> np.uint32(4)) & NIBBLES)
    if per_step == 4:
        c = nibble_sum(a)
        if value in ("q3", "q4"):
            c = c + (b & NIBBLES)
        if value == "q4":
            c = c + ((b >> np.uint32(4)) & NIBBLES)
        return [c]
    if per_step == 8 and value == "q2":
        return [nibble_sum(a), nibble_sum(b)]
    if per_step == 8 and value == "u4":
        return [a & NIBBLES, (a >> np.uint32(4)) & NIBBLES]
    if per_step == 16 and value in ("lin", "tern"):
        if value == "tern":
            a = a - ((a >> np.uint32(1)) & ODD)
        return [(a >> np.uint32(2 * j)) & PAIRS for j in range(4)]
    raise ValueError(f"no value function {value} with {per_step} values per step")


def _stream(value, window, ks, fine_bits, sc, delta, per_step=4):
    """Section 3.7: the stream codes of value function ``value``, window ``window``, ``ks`` new bits per step and
    ``per_step`` values per step (``256 / per_step`` steps a tile) -> a decoder of uint32 [tiles, words] to integer
    codes [tiles, 256] in stream order. The codes below 2 bits (8 or 16 values a step, or Q2 with 7 new bits) have no
    fine bits: ``q = c``."""
    steps = 256 // per_step
    coarse = steps * ks // 32
    if coarse * 32 != steps * ks or (fine_bits and per_step != 4):
        raise ValueError(f"no stream of {steps} steps of {ks} bits with {fine_bits} fine bits")

    def decode(words):
        ring = np.unpackbits(words[:, :coarse].astype(">u4").view(np.uint8), axis=1)  # the most significant bit first
        t = np.arange(steps)
        bits = ring[:, (ks * (t[:, None] + 1) - window + np.arange(window)) % (steps * ks)].astype(np.uint64)
        state = (bits << np.arange(window - 1, -1, -1, dtype=np.uint64)).sum(-1, dtype=np.uint64).astype(np.uint32)
        a = state * MULTIPLIERS[t & 3]
        b = state * SECOND_MULTIPLIERS[t & 3]
        r = [np.uint32(sc) * c for c in _value_words(value, a, b, per_step)]
        if fine_bits:
            r[0] = r[0] + np.uint32(delta) * _fine_words(words[:, coarse:], fine_bits, t)
        return np.stack([(w >> np.uint32(8 * v)) & np.uint32(0xFF) for w in r for v in range(4)], -1).reshape(
            len(words), 256)
    return decode


# Every code stores its coarse ring words, then its fine words planar (fq4 and fq6 too). Value ``p`` of a tile is
# output ``p >> 4``, input ``p & 15``, and tiles lie input-major: ``streams[K / 16, N / 16, W]``. The codes below 2 bits
# (#1051, markers 20050 .. 20175) have no fine words.
# name -> (u32 words per tile, decoder, centre, unit as FP32 bits, the code's width in bits)
V2_CODES = {
    "fq0p5": (4, _stream("lin", 32, 8, 0, 1, 0, 16), 1.5, 0x3F40BFF2, 0.5),
    "fq0p75": (6, _stream("tern", 32, 12, 0, 1, 0, 16), 1.0, 0x3FA43882, 0.75),
    "fq1": (8, _stream("u4", 32, 8, 0, 1, 0, 8), 7.5, 0x3E56958A, 1),
    "fq1p25": (10, _stream("q2", 32, 10, 0, 1, 0, 8), 15.0, 0x3E18AD25, 1.25),
    "fq1p5": (12, _stream("q2", 32, 12, 0, 1, 0, 8), 15.0, 0x3E19EED5, 1.5),
    "fq1p75": (14, _stream("q2", 32, 7, 0, 1, 0), 15.0, 0x3E24ED9B, 1.75),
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


def v2_tile_values(words, code):
    """uint32 ``[tiles, W]`` -> FP32 format values at unit row scale, ``[tiles, 16 inputs, 16 outputs]``: value ``p`` of
    a tile at input ``p & 15`` and output ``p >> 4``, ``(fp32(q) - centre) * unit``."""
    q = v2_values(words, code).reshape(-1, 16)                           # [tile * 16 outputs, 16 inputs]
    values = v2_rotated(q, code, np.ones(len(q), np.float32)).reshape(-1, 16, 16)
    return np.ascontiguousarray(values.transpose(0, 2, 1))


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
