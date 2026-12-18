"""Reference decoders for FITQ codes that the engine's oracle does not know yet.

Written from the format document of the pinned fork (``docs/exl3-fitq-layout.md``), on NumPy alone: no code of the
quantizer, its kernels or its torch decoder is used, so a mistake they share cannot hide here. A code leaves this file once
the pinned SparkInfer's reference (``tests/_reference/fitq_trellis.py``) decodes it. A package checked only here says so in
its provenance and its verification report (``verify.engine_gaps``)."""
from __future__ import annotations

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


def _q3_stream(window, ks, fine_bits, sc, delta):
    """Section 3.7: the Q3 stream codes of window ``window`` and ``ks`` new bits per step -> a decoder of uint32
    [tiles, words] to integer codes [tiles, 256] in stream order."""
    def decode(words):
        ring = np.unpackbits(words[:, :2 * ks].astype(">u4").view(np.uint8), axis=1)  # 64 ks bits, the most significant first
        steps = np.arange(64)
        bits = ring[:, (ks * (steps[:, None] + 1) - window + np.arange(window)) % (64 * ks)].astype(np.uint64)
        state = (bits << np.arange(window - 1, -1, -1, dtype=np.uint64)).sum(-1, dtype=np.uint64).astype(np.uint32)
        a = state * MULTIPLIERS[steps & 3]
        b = state * SECOND_MULTIPLIERS[steps & 3]
        nibbles = np.uint32(0x0F0F0F0F)
        c = (a & nibbles) + ((a >> 4) & nibbles) + (b & nibbles)
        r = np.uint32(sc) * c + np.uint32(delta) * _fine_words(words[:, 2 * ks:], fine_bits, steps)
        return np.stack([(r >> np.uint32(8 * v)) & np.uint32(0xFF) for v in range(4)], -1).reshape(len(words), 256)
    return decode


# name -> (u32 words per tile, decoder, centre, unit as FP32 bits)
CODES = {
    "fitq_q2k3p5": (28, _q2k3p5, 21.0, 0x3E14F4B8),
    "fitq_q3k2p5": (20, _q3_stream(32, 10, 0, 1, 0), 22.5, 0x3E05617A),
    "fitq_q3k4p5": (36, _q3_stream(32, 10, 2, 1, 4), 28.5, 0x3DFCE181),
    "fitq_q3k5": (40, _q3_stream(32, 8, 3, 4, 7), 114.5, 0x3D073D59),
    "fitq_q3k5p5": (44, _q3_stream(24, 6, 4, 3, 4), 97.5, 0x3D1DDC2B),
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
