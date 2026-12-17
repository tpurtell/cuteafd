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


# name -> (u32 words per tile, decoder, centre, unit as FP32 bits)
CODES = {"fitq_q2k3p5": (28, _q2k3p5, 21.0, 0x3E14F4B8)}


def decode_tiles(data, name):
    """FP32 values at unit row scale (section 4) of packed tiles: ``[tiles, 16, 16]`` in matrix order."""
    count, decode, centre, unit = CODES[name]
    codes = decode(np.frombuffer(data, "<u4").reshape(-1, count).astype(np.uint32)).astype(np.float32)
    values = (codes - np.float32(centre)) * np.array([unit], np.uint32).view(np.float32)[0]
    rows, columns = _matrix_positions()
    tiles = np.empty((len(values), 16, 16), np.float32)
    tiles[:, rows, columns] = values
    return tiles
