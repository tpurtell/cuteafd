"""Cross-language parity tests for shared RHT_128 sign-table generation (#486).

- Host `gate-venv` (no torch/cutlass required): verifies source constants match pinned
  `third_party/sparkinfer/b12x/attention/_shared/rht128.py` and verifies pure-Python ATen
  MT19937 reproduces the exact 768-table SHA-256 and twist-boundary SHA-256 pinned in
  `cuteafd-core/src/kv_cache/rht128_tests.rs`.
- Dev container (`cuteafd-dev.sh cpu`, with live `torch` + `b12x`): verifies 768/768 tables
  (`layer in 0..128`, `dim in {128, 256, 512}`, `role in {"k", "v"}`) plus `dim = 1024` across
  the MT19937 `N = 624` twist boundary match live `b12x.attention._shared.rht128` bit-for-bit.
"""
from __future__ import annotations

import hashlib
import re
import struct
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RUST_SRC = ROOT / "rust/crates/cuteafd-core/src/kv_cache/rht128.rs"
RUST_TESTS = ROOT / "rust/crates/cuteafd-core/src/kv_cache/rht128_tests.rs"
SPARKINFER_ROOT = ROOT / "third_party/sparkinfer"
UPSTREAM_RHT128 = SPARKINFER_ROOT / "b12x/attention/_shared/rht128.py"

RHT_SEED_BASE = 40100
RHT_SEED_LAYER_STRIDE = 17
RHT_ROLES = {"k": 0, "v": 1}


def _aten_mt19937_sign_words(seed: int, dim: int) -> list[int]:
    """Pure-Python replica of PyTorch ATen MT19937 + rht128_sign_words packing."""
    n, m = 624, 397
    matrix_a = 0x9908B0DF
    upper_mask = 0x80000000
    lower_mask = 0x7FFFFFFF
    state = [0] * n
    state[0] = seed & 0xFFFFFFFF
    for j in range(1, n):
        state[j] = (1812433253 * (state[j - 1] ^ (state[j - 1] >> 30)) + j) & 0xFFFFFFFF
    left = 1
    idx = 0

    def next_state() -> None:
        nonlocal left, idx
        for j in range(n - m):
            y = (state[j] & upper_mask) | (state[j + 1] & lower_mask)
            state[j] = state[j + m] ^ (y >> 1) ^ (matrix_a if (y & 1) else 0)
        for j in range(n - m, n - 1):
            y = (state[j] & upper_mask) | (state[j + 1] & lower_mask)
            state[j] = state[j + (m - n)] ^ (y >> 1) ^ (matrix_a if (y & 1) else 0)
        y = (state[n - 1] & upper_mask) | (state[0] & lower_mask)
        state[n - 1] = state[m - 1] ^ (y >> 1) ^ (matrix_a if (y & 1) else 0)
        left = n
        idx = 0

    def gen32() -> int:
        nonlocal left, idx
        left -= 1
        if left == 0:
            next_state()
        y = state[idx]
        idx += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y & 0xFFFFFFFF

    words: list[int] = []
    for _ in range(dim // 32):
        word = 0
        for bit in range(32):
            if (gen32() & 1) == 0:
                word |= 1 << bit
        words.append(word)
    return words


def _extract_rust_const_int(source: str, name: str) -> int:
    match = re.search(rf"pub const {name}:\s*\w+\s*=\s*([0-9A-Fa-fx_]+);", source)
    assert match is not None, f"missing Rust constant {name}"
    return int(match.group(1).replace("_", ""), 0)


def _extract_rust_const_str(source: str, name: str) -> str:
    match = re.search(rf'const {name}:\s*&str\s*=\s*"([0-9a-f]+)";', source, re.DOTALL)
    assert match is not None, f"missing Rust string constant {name}"
    return match.group(1)


def _extract_python_const_int(source: str, name: str) -> int:
    match = re.search(rf"^{name}\s*=\s*([0-9A-Fa-fx_]+)\b", source, re.MULTILINE)
    assert match is not None, f"missing Python constant {name}"
    return int(match.group(1).replace("_", ""), 0)


def test_rht128_constants_match_pinned_sparkinfer():
    rust_src = RUST_SRC.read_text()
    py_src = UPSTREAM_RHT128.read_text()
    for name in (
        "RHT_BLOCK",
        "RHT_LAYOUT_VERSION",
        "RHT_SCALE_BITS",
        "RHT_SEED_BASE",
        "RHT_SEED_LAYER_STRIDE",
    ):
        assert _extract_rust_const_int(rust_src, name) == _extract_python_const_int(py_src, name), name


def test_rht128_pure_python_aten_digest_matches_rust_pinned_768_and_twist_digests():
    rust_tests = RUST_TESTS.read_text()
    pinned_768 = _extract_rust_const_str(rust_tests, "ALL_768_TABLES_SHA256")
    pinned_twist = _extract_rust_const_str(rust_tests, "DIM_1024_TWIST_SHA256")

    h768 = hashlib.sha256()
    count = 0
    for layer in range(128):
        for role in ("k", "v"):
            seed = RHT_SEED_BASE + RHT_SEED_LAYER_STRIDE * layer + RHT_ROLES[role]
            for dim in (128, 256, 512):
                words = _aten_mt19937_sign_words(seed, dim)
                assert len(words) == dim // 32
                h768.update(struct.pack(f"<{len(words)}I", *words))
                count += 1
    assert count == 768
    assert h768.hexdigest() == pinned_768

    h1024 = hashlib.sha256()
    for layer in (0, 1, 127):
        for role in ("k", "v"):
            seed = RHT_SEED_BASE + RHT_SEED_LAYER_STRIDE * layer + RHT_ROLES[role]
            words = _aten_mt19937_sign_words(seed, 1024)
            h1024.update(struct.pack(f"<{len(words)}I", *words))
    assert h1024.hexdigest() == pinned_twist


def test_rht128_live_pytorch_b12x_matches_rust_768_tables_bit_exact():
    pytest.importorskip("torch")
    pytest.importorskip("cutlass")
    if str(SPARKINFER_ROOT) not in sys.path:
        sys.path.insert(0, str(SPARKINFER_ROOT))
    from b12x.attention._shared.rht128 import (
        RHT_BLOCK,
        RHT_LAYOUT_VERSION,
        RHT_SCALE_BITS,
        RHT_SEED_BASE as B12X_SEED_BASE,
        RHT_SEED_LAYER_STRIDE as B12X_SEED_STRIDE,
        rht128_seed,
        rht128_sign_words,
        rht128_signs,
    )

    assert (RHT_BLOCK, RHT_LAYOUT_VERSION, RHT_SCALE_BITS) == (128, 1, 0x3DB504F3)
    assert (B12X_SEED_BASE, B12X_SEED_STRIDE) == (RHT_SEED_BASE, RHT_SEED_LAYER_STRIDE)

    rust_tests = RUST_TESTS.read_text()
    pinned_768 = _extract_rust_const_str(rust_tests, "ALL_768_TABLES_SHA256")
    pinned_twist = _extract_rust_const_str(rust_tests, "DIM_1024_TWIST_SHA256")

    h768 = hashlib.sha256()
    count = 0
    for layer in range(128):
        for role in ("k", "v"):
            seed = rht128_seed(layer, role)
            for dim in (128, 256, 512):
                torch_words = [
                    int(w) & 0xFFFFFFFF
                    for w in rht128_sign_words(rht128_signs(dim, seed)).tolist()
                ]
                assert torch_words == _aten_mt19937_sign_words(seed, dim), (
                    f"mismatch at layer={layer} role={role} dim={dim}"
                )
                h768.update(struct.pack(f"<{len(torch_words)}I", *torch_words))
                count += 1
    assert count == 768
    assert h768.hexdigest() == pinned_768

    h1024 = hashlib.sha256()
    for layer in (0, 1, 127):
        for role in ("k", "v"):
            seed = rht128_seed(layer, role)
            torch_words = [
                int(w) & 0xFFFFFFFF
                for w in rht128_sign_words(rht128_signs(1024, seed)).tolist()
            ]
            assert torch_words == _aten_mt19937_sign_words(seed, 1024)
            h1024.update(struct.pack(f"<{len(torch_words)}I", *torch_words))
    assert h1024.hexdigest() == pinned_twist
