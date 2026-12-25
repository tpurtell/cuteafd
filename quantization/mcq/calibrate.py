"""Calibration: pinned covariance contracts, routed selections with smooth global priors, the causal pass.

Numerics here are part of the numeric identity. The covariance contract, the
row order fed to the accumulator, the top-k summation order, the host class and
the math flags are recipe fields (``NumericContract``); nothing is a base default.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import contextlib
from dataclasses import asdict, dataclass, field, replace
import functools
import math
import os
from pathlib import Path
import queue
import sys
import tempfile
import threading
from typing import Any, Callable, Iterable, Iterator, Protocol

import torch
import xxhash

from . import encode as encoding
from .fork import fork_module
from .journal import tensor_digest

MINIMUM_EXPERT_ROWS_FACTOR = 2
PRIOR_SAMPLES = 32_768
K128 = "fp32-products-k128-fp64-sum-fp32-storage-v1"
ROW_ORDER = "natural-corpus-with-global-prior-v4"
SUM_ORDER = "expert-ascending-index-add-fp32-v1"
HESSIAN_BLEND = "smooth-bayesian-global-prior-all-stages-v5"
EXPERT_WEIGHTING = "native-gamma-linear-all-stages-v2"
PRIOR_CONTRACT = "smooth-global-h-all-strided-down-bayesian-v4"
IDENTITY_CONTRACT = "raw-XTX-missing-times-I-equivalent-to-normalized-2I"
# Every unit is calibrated on the original (source) model's activations: the boundary a unit
# passes on is its source forward, never a forward through encoded weights. Recorded in the
# numeric identity and in every package's provenance.
ACTIVATIONS = "original"
# Weight-only (H = I) vision linear encodes report the unweighted squared Frobenius ratio
# ||W - W_hat||_F^2 / ||W||_F^2 (the same squared NMSE metric as ``encode.ERROR_BARS``).
# Under isotropic H = I with pinned FITQ_BEAM=1024 (``fitq2_distortion.json``), rotated Gaussian
# tiles measure ~2.9e-4 at fq6, ~5.8e-4 at fq5p5, and ~1.15e-3 at fq5 (rising to ~1.1e-3 at fq6
# and ~4.4e-3 at fq5 under beam=1 unit tests; plain8 measures ~4.2e-5). Scaling ``encode.ERROR_BARS``
# by 2x per width (capped at 1.0) keeps a tight squared-ratio sanity ceiling per width (2e-4 at
# plain8, 2e-3 at fq6, 2e-2 at fq4..fq5p5, etc.) that catches broken encodes while accommodating
# beam=1 tests and heavier-tailed vision weights.
VISION_ERROR_BARS = {width: min(1.0, 2.0 * bar) for width, bar in encoding.ERROR_BARS.items()}


def _k128(width, device, **options):
    module = fork_module("utils.exl3_hessian")
    if module.HESSIAN_ACCUMULATION_CONTRACT != K128:
        raise ValueError("the pinned fork's Hessian accumulation contract differs from the recipe")
    return module.BoundedHessianAccumulator(width, device=device, fail_stop=True, **options)


# Named covariance contracts. They do not produce the same bytes; a recipe pins one.
COVARIANCE = {K128: _k128}


def prior_rows(contract, width: int) -> int:
    """Bayesian prior strength ``alpha`` in effective rows for a routed stage of input dimension ``width``
    (default ``2 * width``)."""
    if type(width) is not int or width <= 0:
        raise ValueError(f"expert input width must be a positive integer, got {width!r}")
    explicit = getattr(contract, "min_expert_rows", None)
    if explicit is not None:
        if type(explicit) is not int or explicit <= 0:
            raise ValueError(f"min_expert_rows must be a positive integer, got {explicit!r}")
        return explicit
    factor = getattr(contract, "min_expert_rows_factor", MINIMUM_EXPERT_ROWS_FACTOR)
    if type(factor) is not int or factor <= 0:
        raise ValueError(f"min_expert_rows_factor must be a positive integer, got {factor!r}")
    return factor * width


def prior_samples(contract) -> int:
    """Maximum deterministically strided corpus-uniform rows for stage-1 ``A_down`` prior
    (default ``PRIOR_SAMPLES = 32_768``)."""
    value = getattr(contract, "expert_prior_samples", PRIOR_SAMPLES)
    if type(value) is not int or value <= 0:
        raise ValueError(f"expert_prior_samples must be a positive integer, got {value!r}")
    return value


def uniform_prior_indices(total_rows: int, max_samples: int, device) -> torch.Tensor:
    """Deterministic corpus-uniform row indices in ``[0, total_rows)`` (int64, strictly ascending, unique).

    When ``total_rows <= max_samples``, returns exact ``0..total_rows - 1``. Otherwise returns exact integer
    midpoint stride ``idx_j = ((2 * j + 1) * total_rows) // (2 * s)`` for ``j = 0..s - 1`` with
    ``s = min(total_rows, max_samples)``. Overflow-free in int64 and identical across CPU/GPU.
    """
    if type(total_rows) is not int or total_rows <= 0:
        raise ValueError(f"total_rows must be a positive integer, got {total_rows!r}")
    if type(max_samples) is not int or max_samples <= 0:
        raise ValueError(f"max_samples must be a positive integer, got {max_samples!r}")
    s = min(total_rows, max_samples)
    if s == total_rows:
        return torch.arange(total_rows, dtype=torch.int64, device=device)
    j = torch.arange(s, dtype=torch.int64, device=device)
    odd = 2 * j + 1
    denom = 2 * s
    q, r = divmod(total_rows, denom)
    return odd * q + torch.div(odd * r, denom, rounding_mode="floor")


@torch.inference_mode()
def global_input_hessian(inputs: torch.Tensor, *, contract) -> tuple[torch.Tensor, int]:
    """Exact global all-token stage-0 prior ``H_all = X_all^T X_all`` (FP32 ``[D, D]``, ``prior_count = N``)
    accumulated directly over the resident input bank through the pinned covariance contract."""
    if not isinstance(inputs, torch.Tensor) or inputs.ndim != 2 or not len(inputs):
        raise ValueError("global input Hessian requires a nonempty 2D input bank")
    acc = contract.accumulator(inputs.shape[1], inputs.device, defer_status=True)
    acc.add(inputs)
    h_all = acc.snapshot()
    count = acc.count
    del acc
    return h_all, count


@dataclass(frozen=True)
class NumericContract:
    """The recipe's pinned numerics. All of it is inside the numeric identity."""
    covariance: str
    host_class: str
    row_order: str = ROW_ORDER
    sum_order: str = SUM_ORDER
    hessian_blend: str = HESSIAN_BLEND
    expert_weighting: str = EXPERT_WEIGHTING
    expert_prior_samples: int = PRIOR_SAMPLES
    min_expert_rows: int | None = None
    min_expert_rows_factor: int = MINIMUM_EXPERT_ROWS_FACTOR
    tf32: bool = False
    cudnn_benchmark: bool = False
    matmul_precision: str = "highest"

    def __post_init__(self):
        if self.covariance not in COVARIANCE:
            raise ValueError(f"unknown covariance contract {self.covariance!r}")
        if (self.row_order, self.sum_order) != (ROW_ORDER, SUM_ORDER):
            raise ValueError("unknown row or summation order contract")
        if self.hessian_blend != HESSIAN_BLEND:
            raise ValueError(f"unknown Hessian blend contract {self.hessian_blend!r}")
        if self.expert_weighting != EXPERT_WEIGHTING:
            raise ValueError(f"unknown expert weighting contract {self.expert_weighting!r}")
        if type(self.expert_prior_samples) is not int or self.expert_prior_samples <= 0:
            raise ValueError("expert_prior_samples must be a positive integer")
        if self.min_expert_rows is not None and (type(self.min_expert_rows) is not int or self.min_expert_rows <= 0):
            raise ValueError("min_expert_rows must be a positive integer when set")
        if type(self.min_expert_rows_factor) is not int or self.min_expert_rows_factor <= 0:
            raise ValueError("min_expert_rows_factor must be a positive integer")
        if self.min_expert_rows is not None and self.min_expert_rows_factor != MINIMUM_EXPERT_ROWS_FACTOR:
            raise ValueError("set either min_expert_rows or min_expert_rows_factor, not both")
        if self.tf32:
            raise ValueError("Hessian products require IEEE FP32 matmul: TF32 stays off")

    def prior_rows(self, width: int) -> int:
        return prior_rows(self, width)

    def identity(self):
        return asdict(self)

    def apply(self, device):
        """Set the pinned math flags on this process and refuse an environment that overrides them."""
        if torch.device(device).type == "cuda" and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
            raise ValueError("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 would change the pinned FP32 products")
        torch.backends.cuda.matmul.allow_tf32 = self.tf32
        torch.backends.cudnn.allow_tf32 = self.tf32
        torch.backends.cudnn.benchmark = self.cudnn_benchmark
        torch.set_float32_matmul_precision(self.matmul_precision)

    def accumulator(self, width, device, *, defer_status=False):
        """``defer_status``: a nonfinite product fails at the snapshot, not at its ``add``, which then waits for nothing."""
        return COVARIANCE[self.covariance](width, device, defer_status=defer_status)


@torch.inference_mode()
def raw_hessian(accumulator, identity_rows=0):
    """Raw FP32 XTX with the recovery identity deficit applied before any normalization."""
    if type(identity_rows) is not int or identity_rows < 0 or accumulator.count + identity_rows == 0:
        raise ValueError("expected a positive effective Hessian row count")
    raw = accumulator.snapshot()
    if identity_rows:
        raw.diagonal().add_(identity_rows)
    return dict(H=raw, count=accumulator.count + identity_rows, identity_rows=identity_rows, finalized=False)


def hessian_witness(raw):
    """Determinism-matrix evidence: the raw Hessian bytes and its row counts."""
    return dict(xxh3_128=tensor_digest(raw["H"]), count=raw["count"], identity_rows=raw["identity_rows"])


class CoreHessianCache:
    """Core Hessians on disk, keyed on the real upstream (``Journal.upstream_key``).

    A resume reuses an entry only on an exact key match. Expert Hessians are
    never cached: they are rebuilt from the resident input bank.
    """

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def get(self, key, width, device):
        path = self.directory / f"{key}.h"
        if not path.exists():
            return None
        data = path.read_bytes()
        count = int.from_bytes(data[:8], "little")
        if len(data) != 24 + 4 * width * width or xxhash.xxh3_128_digest(data[24:]) != data[8:24]:
            path.unlink()   # a torn or foreign entry is recomputed, never trusted
            return None
        matrix = torch.frombuffer(bytearray(data[24:]), dtype=torch.float32).reshape(width, width)
        return dict(H=matrix.to(device), count=count, identity_rows=0, finalized=False)

    def put(self, key, raw):
        if raw["identity_rows"]:
            raise ValueError("core projections cannot use expert recovery rows")
        payload = raw["H"].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        descriptor, temporary = tempfile.mkstemp(prefix=".h-", dir=self.directory)
        with os.fdopen(descriptor, "wb") as file:
            file.write(raw["count"].to_bytes(8, "little") + xxhash.xxh3_128_digest(payload) + payload)
        os.replace(temporary, self.directory / f"{key}.h")

    def clear(self):
        """Drop every entry: called once a layer seals, so the cache holds the open layer only."""
        for path in self.directory.glob("*.h"):
            path.unlink()


HESSIAN_BLEND_TILE_ROWS = 128


def hessian_blend_scratch_bytes(width: int) -> int:
    """Peak device scratch bytes of ``combine_expert_hessians`` across all phases:
    diagonal scaling check, rescue finiteness probe, two bounded FP64 blend tiles,
    and post-blend finiteness scan."""
    if type(width) is not int or width <= 0:
        raise ValueError(f"Hessian width must be a positive integer, got {width!r}")
    tile_rows = min(HESSIAN_BLEND_TILE_ROWS, width)
    diag_phase = max(2 * width * 8, width * 8 + 8)
    rescue_phase = tile_rows * width * 8 + 8
    blend_phase = 2 * tile_rows * width * 8
    validate_phase = tile_rows * width * 4 + tile_rows * width + 2
    return max(diag_phase, rescue_phase, blend_phase, validate_phase)


@torch.inference_mode()
def combine_expert_hessians(h_nat, n, h_prior, prior_count, *, width, device, prior_weight_rows,
                            weighted=True, w_nat=0.0, identity_rows=0, in_place=False, mutate_prior=False):
    """Combine natural linear ``g``-weighted ``H_nat`` (accumulated from ``sqrt(gamma) * x``) and
    unweighted global prior ``H_prior`` via smooth Bayesian shrinkage (zero cutoff cliff).

    Let ``alpha = prior_weight_rows`` (positive effective prior weight in rows, e.g. ``2 * width`` or
    ``min(2 * width, prior_count)`` on tiny corpora):
    - When ``n > 0`` and ``(not weighted or w_nat > 0)``:
      - ``scale = (w_nat / n) * (alpha / prior_count)`` when ``weighted``, else ``alpha / prior_count``.
      - ``H = H_nat + scale * H_prior`` with ``count = n + alpha + identity_rows``.
      - Dividing by ``n + alpha`` yields exact smooth Bayesian shrinkage at the expert's own
        ``mean(gamma_nat)`` scale (where ``w_nat = sum(gamma_nat)``):
        ``H / (n + alpha) = (w_nat / n) * [(n / (n + alpha)) * (H_nat / w_nat) + (alpha / (n + alpha)) * (H_prior / prior_count)]``.
      - If extreme near-zero ``gamma_nat`` would underflow ``diag_mean`` below ``1e-20`` while
        ``prior_diag_mean >= 1e-20``, promotes to unit-weight normalized shrinkage
        ``(n / w_nat) * H_nat + (alpha / prior_count) * H_prior`` (or ``(alpha / prior_count) * H_prior``
        with ``count = alpha + identity_rows`` if ``(n / w_nat) * H_nat`` overflows/underflows/NaNs).
    - When ``n == 0`` or ``(weighted and w_nat == 0.0)``:
      - ``H = (alpha / prior_count) * H_prior`` with ``count = alpha + identity_rows``.
      - Never mutates or aliases ``h_prior`` unless ``in_place=True`` and ``mutate_prior=True`` (shared
        layer-level ``H_all`` passes ``mutate_prior=False`` so it remains strictly read-only).
    - Last-resort isotropic guard (``identity_rows > 0``): adds ``(w_nat / n) * identity_rows`` to the
      diagonal in weighted non-rescue mode (matching ``H_nat`` and ``scale * H_prior`` so small ``g``
      cannot be swamped by ``identity_rows``), or ``identity_rows`` in unweighted / ``n == 0`` /
      ``w_nat == 0`` / unit-weight rescue mode. Only nonzero when the corpus has fewer than ``alpha``
      prior rows total.
    - FP64 arithmetic runs over bounded row tiles of ``HESSIAN_BLEND_TILE_ROWS`` rows (``<= 8 MiB``
      scratch at ``width=4096``).
    """
    if type(width) is not int or width <= 0:
        raise ValueError(f"Hessian width must be a positive integer, got {width!r}")
    if (type(n) is not int or n < 0 or type(prior_count) is not int or prior_count < 0
            or type(prior_weight_rows) is not int or prior_weight_rows < 0
            or type(identity_rows) is not int or identity_rows < 0):
        raise ValueError("Hessian row counts must be nonnegative integers")
    if (n > 0) != (h_nat is not None) or (prior_count > 0) != (h_prior is not None):
        raise ValueError("Hessian presence must match its row count")
    if (prior_weight_rows > 0) != (prior_count > 0):
        raise ValueError("prior_weight_rows and prior_count must either both be positive or both zero")
    if h_nat is not None and (h_nat.shape != (width, width) or h_nat.dtype != torch.float32):
        raise ValueError("natural Hessian must be FP32 with shape (width, width)")
    if h_prior is not None and (h_prior.shape != (width, width) or h_prior.dtype != torch.float32):
        raise ValueError("prior Hessian must be FP32 with shape (width, width)")
    if not isinstance(w_nat, (int, float)) or isinstance(w_nat, bool) or not math.isfinite(w_nat) or w_nat < 0:
        raise ValueError("natural weight sum must be finite and nonnegative")

    eff_n = n if (n > 0 and (not weighted or w_nat > 0.0)) else 0
    if eff_n + prior_weight_rows + identity_rows <= 0:
        raise ValueError("expected a positive effective Hessian row count")

    tile_rows = min(HESSIAN_BLEND_TILE_ROWS, width)
    prior_scale = float(prior_weight_rows) / prior_count if prior_weight_rows else 0.0
    mode = None
    scale = inv_scale = 0.0
    tile_a = None
    combined = None

    if prior_weight_rows == 0:
        combined = (h_nat if in_place else h_nat.clone()) if eff_n else torch.zeros(
            (width, width), dtype=torch.float32, device=device)
    elif eff_n == 0:
        mode = "prior_only"
    elif not weighted:
        scale = prior_scale
        mode = "weighted"
    else:
        scale = (float(w_nat) / n) * prior_scale
        diag_prior = h_prior.diagonal().double()
        prior_diag_mean = float(diag_prior.mean().item()) / prior_count
        diag_prior.mul_(scale)
        diag_nat = h_nat.diagonal().double()
        diag_nat.add_(diag_prior)
        del diag_prior
        diag_mean = float(diag_nat.mean().item()) / (n + prior_weight_rows)
        del diag_nat
        if diag_mean < 1e-20 and prior_diag_mean >= 1e-20:
            inv_scale = float(n) / float(w_nat)
            unit_finite = math.isfinite(inv_scale)
            if unit_finite:
                tile_a = torch.empty((tile_rows, width), dtype=torch.float64, device=device)
                for start in range(0, width, tile_rows):
                    end = min(start + tile_rows, width)
                    a = tile_a[:end - start]
                    a.copy_(h_nat[start:end])
                    a.mul_(inv_scale)
                    a.abs_()
                    if not math.isfinite(float(a.amax().item())):
                        unit_finite = False
                        break
                del a
            if unit_finite:
                mode = "rescue"
            else:
                eff_n = 0
                mode = "prior_only"
        else:
            mode = "weighted"

    if mode == "prior_only":
        if in_place and h_nat is not None:
            combined = h_nat
        elif in_place and mutate_prior:
            combined = h_prior
        else:
            combined = torch.empty((width, width), dtype=torch.float32, device=device)
        if prior_weight_rows == prior_count:
            if tile_a is not None:
                del tile_a
                tile_a = None
            if combined is not h_prior:
                combined.copy_(h_prior)
        else:
            if tile_a is None:
                tile_a = torch.empty((tile_rows, width), dtype=torch.float64, device=device)
            for start in range(0, width, tile_rows):
                end = min(start + tile_rows, width)
                a = tile_a[:end - start]
                a.copy_(h_prior[start:end])
                a.mul_(prior_scale)
                combined[start:end].copy_(a)
            del a, tile_a
            tile_a = None
    elif mode is not None:
        combined = h_nat if in_place else torch.empty((width, width), dtype=torch.float32, device=device)
        if tile_a is None:
            tile_a = torch.empty((tile_rows, width), dtype=torch.float64, device=device)
        tile_b = torch.empty((tile_rows, width), dtype=torch.float64, device=device)
        for start in range(0, width, tile_rows):
            end = min(start + tile_rows, width)
            a, b = tile_a[:end - start], tile_b[:end - start]
            a.copy_(h_nat[start:end])
            b.copy_(h_prior[start:end])
            if mode == "weighted":
                if scale != 1.0:
                    b.mul_(scale)
                a.add_(b)
            else:
                a.mul_(inv_scale)
                if prior_scale != 1.0:
                    b.mul_(prior_scale)
                a.add_(b)
            combined[start:end].copy_(a)
        del a, b, tile_a, tile_b

    if identity_rows:
        identity_scale = (float(w_nat) / n) if (weighted and eff_n > 0 and mode != "rescue") else 1.0
        combined.diagonal().add_(float(identity_rows) * identity_scale)
    finite = torch.ones((), dtype=torch.bool, device=combined.device)
    for start in range(0, width, tile_rows):
        end = min(start + tile_rows, width)
        finite &= torch.isfinite(combined[start:end]).all()
    if not bool(finite):
        raise ValueError("nonfinite combined expert Hessian")
    return dict(H=combined, count=eff_n + prior_weight_rows + identity_rows,
                identity_rows=identity_rows, finalized=False)


@dataclass
class _Grouped:
    rows: torch.Tensor
    gamma: torch.Tensor
    bounds: list[int]

    def part(self, i):
        return slice(self.bounds[i], self.bounds[i + 1])


def _group(ids, weights, experts):
    """Stable grouping by expert id, preserving ascending natural corpus row order."""
    width = ids.size(1)
    flat = ids.reshape(-1)
    counts = torch.bincount(flat, minlength=experts)
    order = flat.argsort(stable=True)
    rows = order // width
    gamma = weights.reshape(-1)[order]
    return _Grouped(rows, gamma, [0, *counts.cumsum(0).tolist()]), counts


class ExpertBank:
    """One device input bank. The same native route selections drive calibration and replay.

    Routed expert Hessians combine native linear ``g``-weighted observations (``sqrt(gamma) * x``)
    with a smooth global prior of strength ``prior_weight`` rows (default ``2 * width``): exact shared
    layer-level ``H_all = X_all^T X_all`` on stage 0 and deterministically strided corpus-uniform
    ``A_down`` on stage 1. Isotropic identity rows apply only if the corpus has fewer than
    ``prior_weight`` rows total.
    """

    @staticmethod
    def device_bytes(*, tokens, width, top_k, input_dtype):
        """Peak device bytes added while building an ``ExpertBank``: the input bank and native route
        grouping (ids, weights, sorted weights, sort order, row indices and sort scratch)."""
        if (type(tokens) is not int or tokens <= 0 or type(width) is not int or width <= 0
                or type(top_k) is not int or top_k <= 0):
            raise ValueError("invalid expert bank dimensions")
        if input_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("expert input bank must use FP32 or native BF16")
        inputs_bytes = tokens * width * input_dtype.itemsize
        group_routes = tokens * top_k * (4 + 4 + 4 + 3 * 8)
        return inputs_bytes + group_routes

    @torch.inference_mode()
    def __init__(self, batches, *, tokens, width, experts, top_k, device, input_dtype=torch.float32,
                 prior_weight=None, inputs=None, tranches=None):
        """``inputs`` (``RoutedInputs.rows``): the bank's rows, already in place; the batches then are views of them."""
        prior_weight = MINIMUM_EXPERT_ROWS_FACTOR * width if prior_weight is None else prior_weight
        if (tokens <= 0 or tokens >= (1 << 31) or width <= 0 or top_k <= 0 or experts < top_k
                or type(prior_weight) is not int or prior_weight < 0):
            raise ValueError("invalid expert bank dimensions")
        if input_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("expert input bank must use FP32 or native BF16")
        self.inputs = torch.empty((tokens, width), dtype=input_dtype, device=device) if inputs is None else inputs
        if self.inputs.shape != (tokens, width) or self.inputs.dtype != input_dtype:
            raise ValueError("the rows already in place are not this bank's")
        ids = torch.empty((tokens, top_k), dtype=torch.int32, device=device)
        gamma = torch.empty_like(ids, dtype=torch.float32)
        # The value checks of every batch reduce into one device flag, read once after the last batch.
        valid = torch.ones((), dtype=torch.bool, device=device)
        offset = 0
        for batch in batches:
            if len(batch) != 3:
                raise ValueError("expert batch must be (hidden, ids, gamma)")
            hidden, native, scales = batch
            if input_dtype == torch.bfloat16 and hidden.dtype != torch.bfloat16:
                raise ValueError("native BF16 expert bank cannot narrow higher precision activations")
            n = len(hidden)
            if (not n or offset + n > tokens or hidden.shape != (n, width)
                    or hidden.dtype not in (torch.bfloat16, torch.float32)
                    or native.shape != (n, top_k) or scales.shape != (n, top_k)
                    or native.dtype not in (torch.int64, torch.int32)
                    or scales.dtype != torch.float32
                    or any(t.device != self.inputs.device for t in (hidden, native, scales))):
                raise ValueError("incorrect expert batch geometry, precision or device")
            sorted_ids = native.sort(dim=1).values
            valid &= ((sorted_ids[:, 0] >= 0).all() & (sorted_ids[:, -1] < experts).all()
                      & (sorted_ids[:, :-1] != sorted_ids[:, 1:]).all()
                      & torch.isfinite(hidden).all() & torch.isfinite(scales).all()
                      & (scales >= 0).all())
            part = slice(offset, offset + n)
            if inputs is None:
                self.inputs[part].copy_(hidden)
            elif hidden.data_ptr() != self.inputs[part].data_ptr() or not hidden.is_contiguous():
                raise ValueError("an expert batch is not the rows already in place")
            ids[part].copy_(native)
            gamma[part].copy_(scales)
            offset += n
        if not bool(valid):
            raise ValueError("invalid expert input, route IDs or coefficients")
        if offset != tokens:
            raise ValueError("incomplete routed layer")
        self.native, _ = _group(ids, gamma, experts)
        del gamma
        if tranches is not None:
            if any(length <= 0 for length in tranches.values()) or sum(tranches.values()) != tokens:
                raise ValueError("tranches do not cover the expert bank")
            spans, start = {}, 0
            for name, length in tranches.items():
                end = start + length
                local_counts = torch.bincount(ids[start:end].reshape(-1), minlength=experts).tolist()
                spans[name] = (start, end, local_counts)
                start = end
            self.tranches = spans
        del ids
        self.experts, self.top_k, self.prior_weight = experts, top_k, prior_weight

    def natural(self, expert):
        if not 0 <= expert < self.experts:
            raise IndexError("expert outside layer")
        part = self.native.part(expert)
        return self.native.rows[part], self.native.gamma[part]

    def chunks(self, rows, gather_buffer, *, native_buffer=None):
        """Gather into the caller's reusable device workspace, in selection order."""
        if (gather_buffer.ndim != 2 or not len(gather_buffer)
                or gather_buffer.shape[1] != self.inputs.shape[1] or gather_buffer.dtype != torch.float32
                or gather_buffer.device != self.inputs.device):
            raise ValueError("invalid expert gather workspace")
        gather = gather_buffer
        if self.inputs.dtype == torch.bfloat16:
            if (native_buffer is None or native_buffer.shape != gather_buffer.shape
                    or native_buffer.dtype != torch.bfloat16 or native_buffer.device != self.inputs.device):
                raise ValueError("native BF16 bank requires a reusable BF16 device gather workspace")
            gather = native_buffer
        for indices in rows.split(len(gather_buffer)):
            if len(indices):
                source = gather[:len(indices)]
                torch.index_select(self.inputs, 0, indices, out=source)
                chunk = gather_buffer[:len(indices)]
                if gather is not gather_buffer:
                    chunk.copy_(source)
                yield chunk

    def receipts(self):
        """Transfer native route metadata once per layer; scratch and hashes stay small."""
        n = self.native
        natural, scales = n.rows.cpu().numpy(), n.gamma.cpu().numpy()
        total_tokens = len(self.inputs)
        prior_used = min(self.prior_weight, total_tokens)
        identity = max(0, self.prior_weight - total_tokens)
        for expert in range(self.experts):
            part = n.part(expert)
            fields = natural[part], scales[part]
            digest = xxhash.xxh3_128()
            for value in fields:
                digest.update(len(value).to_bytes(8, "little"))
                digest.update(memoryview(value).cast("B"))
            nat_count = len(fields[0])
            yield dict(expert=expert, natural_rows=nat_count, prior_rows=prior_used,
                       identity_rows=identity, effective_rows=nat_count + self.prior_weight,
                       selection_xxh3_128=digest.hexdigest(), prior_contract=PRIOR_CONTRACT,
                       identity_contract=IDENTITY_CONTRACT)

    def reducer(self, weighted_buffer=None, *, result_device=None, row_slice=None):
        return _Reducer(self, weighted_buffer, result_device=result_device, row_slice=row_slice)

    @torch.inference_mode()
    def combine(self, expert_outputs, *, weighted_buffer=None, result_device=None, row_slice=None):
        """Call expert_outputs(expert, natural_rows) for ordered unweighted chunks."""
        reducer = self.reducer(weighted_buffer, result_device=result_device, row_slice=row_slice)
        for expert in range(self.experts):
            reducer.add(expert, expert_outputs(expert, self.natural(expert)[0]))
        return reducer.finish()


class _Reducer:
    """The summed top-k output, reduced in ascending expert order.

    Unsummed expert outputs are never stored. Experts must arrive in order: the
    FP32 sum's order is part of the numeric contract. Setting ``result_device``
    to ``"cpu"`` keeps the FP32 accumulator in host RAM while weighting still
    runs on the bank's device; because each expert's routed row indices are
    distinct and experts arrive strictly ascending, the IEEE-754 sum order is
    bit-identical. Setting ``row_slice = (start, stop)`` accumulates only rows
    in ``[start, stop)`` into a ``[stop - start, width]`` buffer while preserving
    bit-identical FP32 summation order.
    """

    def __init__(self, bank, weighted_buffer, *, result_device=None, row_slice=None):
        self.bank, self.weighted_buffer, self.next = bank, weighted_buffer, 0
        device = bank.inputs.device if result_device is None else torch.device(result_device)
        total = len(bank.inputs)
        if row_slice is None:
            start, stop = 0, total
        else:
            start, stop = int(row_slice[0]), int(row_slice[1])
            if not (0 <= start <= stop <= total):
                raise ValueError(f"invalid reducer row_slice {(start, stop)} for {total} tokens")
        self.row_start, self.row_stop = start, stop
        self.row_slice = None if (start == 0 and stop == total) else (start, stop)
        self.result = torch.zeros((stop - start, bank.inputs.shape[1]), dtype=torch.float32, device=device)

    @torch.inference_mode()
    def add(self, expert, outputs):
        if expert != self.next:
            raise ValueError("routed expert outputs must be reduced in ascending expert order")
        result = self.result
        compute_device = self.bank.inputs.device
        rows, gamma = self.bank.natural(expert)
        row_start, row_stop = self.row_start, self.row_stop
        full_slice = self.row_slice is None
        if not full_slice and len(rows):
            lo_all = int(torch.searchsorted(rows, row_start, side="left").item())
            hi_all = int(torch.searchsorted(rows, row_stop, side="left").item())
        else:
            lo_all, hi_all = 0, len(rows)
        offset = 0
        for item in outputs:
            if isinstance(item, tuple) and len(item) == 2 and item[0] is None:
                count = int(item[1])
                end = offset + count
                if full_slice or count <= 0 or end > len(rows) or not (end <= lo_all or offset >= hi_all):
                    raise ValueError("invalid skipped routed expert chunk")
                offset = end
                continue
            output = item
            end = offset + len(output)
            if (not len(output) or end > len(rows) or output.ndim != 2
                    or output.shape[1] != result.shape[1] or output.device != compute_device
                    or output.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError("invalid routed expert output chunk")
            if full_slice:
                if self.weighted_buffer is None or len(self.weighted_buffer) < len(output):
                    self.weighted_buffer = torch.empty(output.shape, device=compute_device, dtype=torch.float32)
                weighted = self.weighted_buffer[:len(output)]
                if weighted.shape != output.shape or weighted.dtype != result.dtype or weighted.device != compute_device:
                    raise ValueError("incorrect weighted reduction workspace")
                torch.mul(output, gamma[offset:end, None], out=weighted)
                if result.device == compute_device:
                    result.index_add_(0, rows[offset:end], weighted)
                else:
                    result.index_add_(0, rows[offset:end].to(result.device), weighted.to(result.device))
            else:
                lo = max(0, lo_all - offset)
                hi = min(len(output), hi_all - offset)
                if hi > lo:
                    sub_out = output[lo:hi]
                    sub_gamma = gamma[offset + lo:offset + hi]
                    sub_rows = rows[offset + lo:offset + hi] - row_start
                    if self.weighted_buffer is None or len(self.weighted_buffer) < len(sub_out):
                        self.weighted_buffer = torch.empty(sub_out.shape, device=compute_device, dtype=torch.float32)
                    weighted = self.weighted_buffer[:len(sub_out)]
                    if weighted.shape != sub_out.shape or weighted.dtype != result.dtype or weighted.device != compute_device:
                        raise ValueError("incorrect weighted reduction workspace")
                    torch.mul(sub_out, sub_gamma[:, None], out=weighted)
                    if result.device == compute_device:
                        result.index_add_(0, sub_rows, weighted)
                    else:
                        result.index_add_(0, sub_rows.to(result.device), weighted.to(result.device))
            offset = end
        if offset != len(rows):
            raise ValueError("incomplete routed expert output")
        self.next += 1

    def finish(self):
        if self.next != self.bank.experts:
            raise ValueError("routed expert output inventory is incomplete")
        for part in self.result.split(2048):
            if not bool(torch.isfinite(part).all()):
                raise ValueError("nonfinite routed expert sum")
        return self.result


class DownInputMean:
    """The reply reference of one routed layer: per expert, the F64 column sum of its unweighted down_proj input, on
    the device, and the row count, which the host knows.

    The one accumulation every producer uses (the encode's replay, ``reply_ref.ReplyRefPass``): callers pass natural
    routed rows of the calibration corpus only.
    """

    def __init__(self, experts, intermediate, device):
        self.sums = torch.zeros((experts, intermediate), dtype=torch.float64, device=device)
        self.rows = torch.zeros(experts, dtype=torch.int64)

    @torch.inference_mode()
    def add(self, expert, activation):
        if activation.ndim != 2 or activation.shape[1] != self.sums.shape[1]:
            raise ValueError("down input rows do not match the expert's intermediate width")
        self.sums[expert].add_(activation.sum(0, dtype=torch.float64))
        self.rows[expert] += len(activation)

    def mean(self):
        """F32 ``[E, I]``; an expert with no rows has a zero mean."""
        return (self.sums / self.rows.clamp(min=1).to(self.sums)[:, None]).to(torch.float32)


# What the causal pass asks of a family adapter (the W3 contract; see INTERFACES.md).

@dataclass
class Capture:
    """Modules that share one captured input, in causal order.

    ``rows()`` yields the input rows ``[*, in_features]`` in the pinned corpus
    order, computed from the source module: activations are the original
    model's (``ACTIVATIONS``), so no capture depends on another one's encode.
    An adapter that taps its forward instead hands over ``hessian``: an
    accumulator from ``UnitContext.hessian`` that it fed the same rows in the
    same order (one ``add`` per record), so the raw Hessian is the same bytes.
    """
    modules: dict[str, torch.Tensor]
    rows: Callable[[], Iterable[torch.Tensor]] | None = None
    widths: tuple[int | float, ...] = (8, 6)
    hessian: Any = None


@dataclass(frozen=True)
class ExpertSpec:
    """Geometry of one routed layer. ``stages`` are the parts fitted from one input each."""
    count: int
    top_k: int
    width: int
    group_size: int
    stages: tuple[tuple[str, ...], ...]
    bits: int = 4
    input_dtype: torch.dtype = torch.float32
    chunk_rows: int = 2048
    reduce_on_cpu: bool = False
    replay_slices: tuple[tuple[int, int, int, int], ...] = ()
    output_sum_max_rows: int | None = None


class ExpertMath(Protocol):
    """One family's expert arithmetic, shared by fitting and replay, always over source weights.

    ``capture(stage, chunk, weights, gamma, workspace)`` returns the ``sqrt(gamma)``-scaled FP32
    observation rows for every routed-expert stage (stage 0 ``gate_proj``/``up_proj``/``w1`` and
    stage 1 ``down_proj``/``w2``, so ``X^T X = sum_t g_t x_t x_t^T``), without mutating ``chunk``
    or ``gamma``; it may return a reusable workspace buffer valid until the next call. ``forward`` is ``down(down_input(...))``. ``down_input`` is
    the unweighted down_proj input (the activated intermediate, ``[rows, intermediate]``) that the
    reply-reference mean accumulates; it may return a workspace buffer valid until the next call.
    """
    intermediate: int
    def workspace(self, device) -> Any: ...
    def weights(self, tensors: dict[str, torch.Tensor], expert: int) -> dict[str, torch.Tensor]: ...
    def name(self, expert: int, part: str) -> str: ...
    def capture(self, stage: int, chunk, weights: dict[str, torch.Tensor], gamma, workspace) -> torch.Tensor: ...
    def down_input(self, chunk, weights: dict[str, torch.Tensor], workspace) -> torch.Tensor: ...
    def down(self, activation, weights: dict[str, torch.Tensor], workspace) -> torch.Tensor: ...
    def forward(self, chunk, weights: dict[str, torch.Tensor], workspace) -> torch.Tensor: ...


@dataclass
class UnitContext:
    """What an adapter sees of the open unit: its input edge and layer-local scratch."""
    unit: str
    device: torch.device
    edge: Callable[..., Iterator]              # edge(*keys, start=0) -> (ordinal, record) from disk
    scratch: Callable[[str], Any]              # scratch(name) -> RecordStore, lost with the open layer
    state: dict = field(default_factory=dict)  # adapter-owned, for this unit only
    # hessian(width) -> an accumulator of the pass's covariance contract, for an adapter that feeds its
    # captures during its own forward (``Capture.hessian``); None when this pass encodes nothing.
    hessian: Callable[[int], Any] | None = None
    place: Callable[[], RoutedInputs] | None = None      # how an encoding pass makes a routed layer's ``routed_inputs``
    placed: RoutedInputs | None = None
    # persistent(name) -> Path for cross-unit durable stores that survive unit seals (None in standalone probes).
    persistent: Callable[[str], Path] | None = None
    # Active whole-document ``(rec_start, rec_stop)`` slice during partitioned routed replay (None = all records).
    record_slice: tuple[int, int] | None = None

    def routed_inputs(self):
        """The store for a layer's ``normalized`` (the MoE input) and ``attention`` (the attention output), which
        ``routes`` and ``finish`` read again."""
        if self.place is None:
            return self.scratch("mlp")
        self.placed = self.place()
        return self.placed


class Boundary:
    """``write()`` on a thread of its own, or with ``beside`` False at once. A context manager: leaving it waits for the
    thread and raises its error, unless the block failed first. ``failed`` is set on that error."""

    def __init__(self, write, device, *, beside):
        self._write, self._device, self._error, self._thread = write, torch.device(device), None, None
        self.failed = threading.Event()
        if beside:
            self._thread = threading.Thread(target=self._run, name="mcq-boundary", daemon=True)
            self._thread.start()
        else:
            self._run()
            self.__exit__(None, None, None)

    def _run(self):
        try:
            if self._device.type == "cuda":
                torch.cuda.set_device(self._device)
            with torch.inference_mode():
                self._write()
        except BaseException as error:  # noqa: BLE001 - raised on the caller's thread
            self._error = error
            self.failed.set()
        finally:
            self._write = None          # with the routed sum in it

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        if self._thread is not None:
            self._thread.join()
        if kind is None and self._error is not None:
            raise self._error


class RoutedInputs:
    """A record store whose ``normalized`` rows go straight into the expert bank's place on the device, in corpus order,
    and are handed back as views of it. The rest of each record goes to ``store``."""

    def __init__(self, store, *, tokens, width, top_k, input_dtype, device):
        self.store, self.index = store, []              # (first row, shape) of each record
        self.rows = torch.empty((tokens, width), dtype=input_dtype, device=device)
        self._offset = 0

    def append(self, record):
        record = dict(record)
        value = record.pop("normalized")
        part = self.rows[self._offset:self._offset + value.shape[:-1].numel()]
        if value.dtype != self.rows.dtype or part.numel() != value.numel():
            raise ValueError("incorrect MoE input geometry or precision")
        part.copy_(value.reshape(part.shape))
        self.index.append((self._offset, value.shape))
        self._offset += len(part)
        self.store.append(record)

    def complete(self):
        self.store.complete()

    def records(self, *keys, start=0, stop=None, device="cpu"):
        """As ``RecordStore.records``; without ``keys``, whole records."""
        stored = [key for key in keys if key != "normalized"]
        end = len(self.index) if stop is None else min(stop, len(self.index))
        rest = (self.store.records(*stored, start=start, stop=stop, device=device) if stored or not keys
                else ((i, {}) for i in range(start, end)))
        for ordinal, record in rest:
            if not keys or "normalized" in keys:
                row_start, shape = self.index[ordinal]
                record["normalized"] = self.rows[row_start:row_start + shape[:-1].numel()].view(shape)
            yield ordinal, record


FORWARD_WORKERS = 2     # concurrent record forwards: more threads contend for the CUDA launch path
FORWARD_AHEAD = 4       # records submitted beyond the one the caller is consuming
FEED_DEPTH = 4          # records queued for a HessianFeed
# The interpreter's GIL hand-off interval while a pass runs (default 5 ms). The pass is launch-bound on
# several threads at once (record forwards, Hessian feed, slot encodes, record writer and reader); a thread
# that wakes from a CUDA wait otherwise waits up to 5 ms for the GIL.
SWITCH_INTERVAL = 0.0002


def _handover(value, stream):
    """Mark every tensor in ``value`` (nested dicts, lists, tuples) as used on ``stream``."""
    if isinstance(value, torch.Tensor):
        if value.is_cuda:
            value.record_stream(stream)
    elif isinstance(value, dict):
        for item in value.values():
            _handover(item, stream)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _handover(item, stream)


def ordered_streams(function, items, device, *, workers=FORWARD_WORKERS, ahead=FORWARD_AHEAD):
    """``function(item)`` for each item, yielded in item order, up to ``workers`` at once on their own threads
    and CUDA streams: the forwards of independent records.

    Each worker runs the serial loop's kernels on the serial loop's inputs, so every value is bit-identical;
    only launches overlap. An item's tensors are handed from the caller's stream to the worker's, and a
    result is ready on the caller's stream when it is yielded. Up to ``ahead`` items beyond the one being
    yielded are submitted, so the workers keep launching while the caller waits on the device. On the host,
    or with one worker, it is the plain loop. ``function`` must keep its per-call state off shared objects
    (thread-local hooks).
    """
    device = torch.device(device)
    if device.type != "cuda" or workers < 2:
        for item in items:
            yield function(item)
        return
    caller = torch.cuda.current_stream(device)
    streams = queue.SimpleQueue()
    for _ in range(workers):
        streams.put(torch.cuda.Stream(device))

    def run(item, ready):
        stream = streams.get()
        try:
            torch.cuda.set_device(device)
            stream.wait_event(ready)
            with torch.inference_mode(), torch.cuda.stream(stream):
                _handover(item, stream)
                result = function(item)
                done = torch.cuda.Event()
                done.record(stream)
            return result, done
        finally:
            streams.put(stream)

    pending = deque()
    with ThreadPoolExecutor(workers, thread_name_prefix="mcq-forward") as pool:
        try:
            for index, item in enumerate(items):
                ready = torch.cuda.Event()
                ready.record(caller)
                pending.append(pool.submit(run, item, ready))
                del item
                if index == 0:
                    # The first record alone: PyTorch's lazy one-time loads (the CUDA linalg library) are
                    # not thread-safe, so they happen before a second forward starts.
                    pending[0].result()
                if len(pending) > max(ahead, workers):
                    yield _collect(pending.popleft(), caller)
            while pending:
                yield _collect(pending.popleft(), caller)
        finally:
            for future in pending:
                future.cancel()


def _collect(future, caller):
    result, done = future.result()
    caller.wait_event(done)
    _handover(result, caller)
    return result


class HessianFeed:
    """Accumulators fed on their own thread and CUDA stream: ``add({name: rows})`` once per record, in corpus
    order.

    Each accumulator receives the same rows in the same order as a direct ``add`` from the caller, so its sum
    is the same bytes. An accumulator reads its status back once per ``add``; on this thread that wait no
    longer holds up the caller's next record. Rows are handed from the caller's stream to the feed's by an
    event, and the sums back on exit.

    A context manager: a clean exit waits for every queued add and raises the first error. After an error, or
    when the block itself raises, the queued records are dropped. The thread reads the queue until the exit
    even after a failure, so neither ``add`` nor the exit can block on a dead feed.
    """

    def __init__(self, accumulators, device, *, depth=FEED_DEPTH):
        self.accumulators = dict(accumulators)
        self._device = device = torch.device(device)
        self._stream = torch.cuda.Stream(device) if device.type == "cuda" else None
        self._queue = queue.Queue(depth)
        self._error = None
        self._dropped = False
        # The accumulators were allocated and zeroed on the caller's stream.
        created = self._mark()
        self._thread = threading.Thread(target=self._run, args=(created,), name="mcq-hessian-feed", daemon=True)
        self._thread.start()

    def _mark(self):
        """An event after everything queued so far on this thread's current stream (None on the host)."""
        if self._stream is None:
            return None
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self._device))
        return event

    def _run(self, created):
        try:
            self._feed(created)
        except BaseException as error:  # noqa: BLE001 - raised on the caller's thread
            self._error = error
            while self._queue.get() is not None:
                pass

    def _feed(self, created):
        if self._stream is not None:
            torch.cuda.set_device(self._device)
            self._stream.wait_event(created)
        with torch.inference_mode(), (torch.cuda.stream(self._stream) if self._stream is not None
                                      else contextlib.nullcontext()):
            while (entry := self._queue.get()) is not None:
                if not self._dropped:
                    rows, ready = entry
                    if ready is not None:
                        self._stream.wait_event(ready)
                        _handover(rows, self._stream)
                    for name, accumulator in self.accumulators.items():
                        accumulator.add(rows[name])
                    del rows
                del entry

    def add(self, rows):
        if self._error is not None:
            raise self._error
        self._queue.put((rows, self._mark()))

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self._dropped = kind is not None
        self._queue.put(None)
        self._thread.join()
        if self._stream is not None:
            # The caller reads (or frees) the sums after the feed's last kernel.
            torch.cuda.current_stream(self._device).wait_stream(self._stream)
        if kind is None and self._error is not None:
            raise self._error


class Sink(Protocol):
    """One package's writer (W4). Calls arrive in a deterministic order; bytes go through ``Journal.file``.
    The pass drives one sink per codebook from the same calibration."""
    def original(self, unit: str, lease) -> None: ...
    def core(self, unit: str, name: str, packed: dict[int, dict[str, torch.Tensor]], metrics: dict) -> None: ...
    def experts(self, unit: str, group: int, packed: dict[str, dict[str, torch.Tensor]], metrics: list) -> None: ...


@dataclass(frozen=True)
class Output:
    """One package: its codebook's encoder, the sink that writes it, the routed-expert width (None:
    the adapter's) and its key in the unit evidence (None: the codebook's name). Packages of one
    codebook share every core encode; only their experts differ. ``scales`` ("refit" or "plain") picks one
    of the two packages an encode with the scale refit yields (``encode.package_tensors``); packages that differ only
    there share every encode, the experts' too. ``mix`` (``allocate.Split``): the routed experts, a drafter's included,
    take two widths, chosen layer by layer. ``widths``: fixed per-module width map ``{module: bits | None}``
    (``None`` = exact passthrough, mutually exclusive with ``mix``). ``vision_widths``: ordered
    ``{vision_module: bits}`` for weight-only vision-tower quantization."""
    codec: Any
    sink: Sink
    expert_bits: int | None = None
    name: str | None = None
    scales: str | None = None
    mix: Any = None
    widths: Any = None
    vision_widths: Any = None

    @property
    def key(self):
        return self.codec.name if self.name is None else self.name


def h2d_event(device):
    """An event after every copy queued so far on the current stream, or None on the host."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event


def _is_forward_only(adapter, unit) -> bool:
    hook = getattr(adapter, "is_forward_only", None)
    return bool(hook is not None and hook(unit))


def mixed(mix, unit):
    """Whether ``mix`` (``allocate.Split``) gives the unit's routed experts their widths: any unit with routed experts, a
    drafter's too, by its unit name."""
    return mix is not None and unit in mix.layers


def read_plan(adapter, unit, *, mix=None, offline=False):
    """The unit's reads in take order. In a layer of ``mix`` every expert group is read twice: once before any encode,
    for the choice of their widths (``predict`` units), then as usual. When ``expert_groups(unit).replay_slices``
    partitions routed replay into ``G >= 2`` whole-document slices (and ``offline`` is False), expert groups are
    appended ``G - 1`` additional times with ``replay = 1..G-1`` (right after ``predict`` in mix mode, or after
    ``groups`` otherwise). Both reads go through the prefetcher, so the plan and the pass must agree on it."""
    plan = adapter.read_plan(unit)
    groups = [read for read in plan[1:] if not read.native]
    first = next((index for index, read in enumerate(plan) if index and not read.native), len(plan))
    spec = None if offline else adapter.expert_groups(unit)
    replay_count = len(spec.replay_slices) if (spec is not None and len(spec.replay_slices) > 1) else 1
    replay_copies = [
        replace(read, id=f"{read.id}/replay-{part}", layer=f"{read.layer}/replay-{part}",
                keep_original=False, replay=part)
        for part in range(1, replay_count)
        for read in groups
    ]
    if mixed(mix, unit):
        predict_copies = [replace(read, id=f"{read.id}/predict", keep_original=False, predict=True) for read in groups]
        return [*plan[:first], *predict_copies, *replay_copies, *plan[first:]]
    if replay_copies:
        return [*plan, *replay_copies]
    return plan


class CausalPass:
    """One unit at a time: core captures, routes, expert groups, replay, next edge, seal.

    Activations are the original model's (``ACTIVATIONS``): every capture is drawn from the
    source weights, the routed sum is replayed from the source experts and the next boundary is
    the source forward. No encode feeds back into the pass, so one pass calibrates every output:
    each Hessian is accumulated once and encoded once per codebook. With no outputs the pass is
    the source forward alone: no Hessian is accumulated and nothing is encoded.

    With ``offline`` (a ``curve.CurveVariant``), the completed source pass supplies every Hessian and route
    count. Only source weights are read. There is no model forward, expert replay or activation edge.

    ``reply_ref`` (a ``reply_ref.LayerSums``) takes each routed decoder layer's ``DownInputMean``, accumulated as the
    experts are replayed and saved before the layer seals.

    ``carried`` (a ``heldout.Carried``) takes held-out records of its own through every unit beside the pass: its
    forwards, banks and expert chunks hold no calibration row.

    ``attention_in_memory``: the routed layers' attention outputs wait for ``finish`` in host memory, not on disk.

    ``beside_encode``: the device has room to write a layer's next boundary while its experts encode. Only a layer whose
    experts go by twice (``mix``) can: its first read already gives the routed sum. Without it, the boundary is written
    between the two.

    Either every output is a mix (``Output.mix``) or none. The mixes of one pass share each layer's Hessians and predicted
    errors (``predict.Mix``), and every encode at a width that several of them give a matrix. ``mix_room``: device bytes for
    Hessians that wait for their encode.
    """

    def __init__(self, adapter, prefetcher, journal, outputs, *, contract, profile, device,
                 workers=None, cache=None, witness=False, hooks=None, reply_ref=None, carried=None,
                 mix_room=0, attention_in_memory=False, beside_encode=False, curve=None, offline=None):
        self.adapter, self.prefetcher, self.journal = adapter, prefetcher, journal
        self.outputs, self.mix_room = tuple(outputs), mix_room
        self.curve, self.offline = curve, offline
        if offline is not None:
            if not self.outputs or any(x is not None for x in (curve, cache, reply_ref, carried)):
                raise ValueError("offline encodes require outputs and cannot run a forward pass or cache")
            offline.prepare(adapter, journal, contract)
        if curve is not None:
            if self.outputs or cache is not None:
                raise ValueError("a panel curve requires a source pass without encodes or cached Hessians")
            curve.prepare(adapter, journal, contract)
        if any(output.mix is not None and output.widths is not None for output in self.outputs):
            raise ValueError("an output cannot set both mix and fixed widths")
        self.mixes = {output.key: output.mix for output in self.outputs if output.mix is not None}
        self.mix = next(iter(self.mixes.values()), None)                  # every mix has the same layers
        if self.mixes and (len(self.mixes) != len(self.outputs) or len({output.codec.name for output in self.outputs}) != 1):
            raise ValueError("the packages of one pass are all mixes of one codebook, or none is")
        self._has_module_widths = any(output.widths is not None for output in self.outputs)
        self.attention_in_memory, self.beside_encode = attention_in_memory, beside_encode
        names = [output.key for output in self.outputs]
        if len(set(names)) != len(names):
            raise ValueError(f"one output per key; name outputs that share a codebook: {names}")
        # The core is encoded once per codebook, the routed experts once per codebook and width, so the packages with
        # and without the scale refit read the same encode.
        self.codecs = tuple({output.codec.name: output.codec for output in self.outputs}.values())
        first = {}

        def experts(output):
            return (output.codec.name, output.key) if output.widths is not None else (output.codec.name, output.expert_bits)
        for output in self.outputs:
            first.setdefault(experts(output), output)
        self.encodes = {output.key: first[experts(output)].key for output in self.outputs}
        for key in set(self.encodes.values()):
            group = sorted(str(output.scales) for output in self.outputs if self.encodes[output.key] == key)
            if not self.mixes and group not in (["None"], ["refit"], ["plain"], ["plain", "refit"]):
                raise ValueError(f"packages of one codebook and width must differ in their scales: {group}")
        self.targets = tuple(encoding.ExpertTarget(output.key, output.codec, output.expert_bits, widths=output.widths)
                             for output in self.outputs if self.encodes[output.key] == output.key)
        self.reply_ref, self.carried = reply_ref, carried
        self.contract, self.profile = contract, profile
        self.device = torch.device(device)
        self.workers = profile.workers if workers is None else workers
        self.cache, self.witness, self.hooks = cache, witness, hooks or {}
        if contract.host_class != profile.host_class:
            raise ValueError("the recipe's pinned host class differs from this host's memory profile")
        contract.apply(self.device)

    def _release_cached(self):
        """Return the core fit's cached buffers to the device before the routed phase."""
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _accumulator(self, width):
        return self.contract.accumulator(width, self.device)

    def _hook(self, name, **fields):
        if name in self.hooks:
            self.hooks[name](**fields)

    def run(self):
        interval = sys.getswitchinterval()
        sys.setswitchinterval(SWITCH_INTERVAL)
        try:
            on_sealed = getattr(self.adapter, "on_sealed", None)
            if on_sealed is not None:
                for unit in self.journal.sealed:
                    on_sealed(unit, UnitContext(
                        unit, self.device, None, None,
                        persistent=lambda name: self.journal.root / "stores" / name))
            if self.carried is not None and self.journal.sealed:
                self.carried.cleanup_sealed(self.journal.sealed, self.journal.edge_unit)
            for unit in self.adapter.units():
                if unit in self.journal.sealed:
                    continue
                self.unit(unit)
        finally:
            sys.setswitchinterval(interval)

    def _mix(self, unit):
        """The unit's chooser, for routed experts at two widths."""
        if not mixed(self.mix, unit):
            return None
        from . import predict
        return predict.Mix(self.mixes, unit, self.outputs[0].codec, self.mix_room)

    def _write_boundary_slice(self, unit, module, context, combined, bank, edge, state, record_slice):
        prev_slice = context.record_slice
        context.record_slice = record_slice
        try:
            for record in self.adapter.finish(module, context, combined, bank):
                for value in record.values():
                    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                        raise ValueError(f"{unit} produced nonfinite activations")
                    if self.witness:
                        state.update(tensor_digest(value).encode())
                edge.append(record)
                self.journal.beat()
        finally:
            context.record_slice = prev_slice

    def _boundary(self, unit, module, context, combined, bank, evidence):
        """Writes the unit's output, the next unit's input. It becomes the edge when the unit seals."""
        edge = self.journal.next_edge(unit)

        def write():
            state = xxhash.xxh3_128()
            self._write_boundary_slice(unit, module, context, combined, bank, edge, state, None)
            edge.drain()
            if self.witness:
                evidence["frontier"] = state.hexdigest()
        return write

    def _record(self, evidence, codec, name, tensors):
        evidence["modules"][f"{codec}:{name}"] = self.journal.packed(f"{codec}:{name}", tensors)

    def captures(self, module, context, evidence, stages=None):
        """Run the unit's core forward: ``CoreEncodes``'s captures, each ``(modules, raw Hessian, widths)``. ``stages``:
        other captures than the adapter's ``stages`` (its ``late_stages``)."""
        captures = []
        for capture in self.adapter.stages(module, context) if stages is None else stages:
            self.journal.beat()
            if self.curve is not None:
                self.curve.core(context, capture)
                continue
            if not self.outputs:
                continue
            active_modules = capture.modules
            capture_widths = tuple(capture.widths)
            if self._has_module_widths:
                per_module = {}
                for name in capture.modules:
                    wanted = []
                    for output in self.outputs:
                        if output.widths is not None:
                            bits = output.widths.get(name)
                            if bits is not None and bits not in wanted:
                                wanted.append(bits)
                        else:
                            for bits in capture.widths:
                                if bits not in wanted:
                                    wanted.append(bits)
                    if wanted:
                        per_module[name] = tuple(wanted)
                if not per_module:
                    del capture
                    continue
                active_modules = {name: capture.modules[name] for name in per_module}
                capture_widths = per_module
            names = list(active_modules)
            width = next(iter(active_modules.values())).shape[1]
            key = self.journal.upstream_key("+".join(names))
            raw = self.cache.get(key, width, self.device) if self.cache else None
            if raw is None:
                accumulator = capture.hessian
                if accumulator is None:
                    accumulator = self._accumulator(width)
                    for record in capture.rows():
                        accumulator.add(record)
                        self.journal.beat()
                raw = raw_hessian(accumulator)
                del accumulator
                if self.cache:
                    self.cache.put(key, raw)
            if raw["identity_rows"]:
                raise ValueError("core projections cannot use expert recovery rows")
            if self.witness:
                evidence["hessians"]["+".join(names)] = hessian_witness(raw)
            captures.append((active_modules, raw, capture_widths))
            del capture, raw
        return captures

    def _encode_vision(self, unit, vision_weights, vision_order, evidence):
        """Encode quantized vision-tower 2D linears weight-only (``H = I``) grouped by input width ``K``,
        and commit to sinks in exact plan order."""
        by_k = {}
        for name in vision_order:
            weight = vision_weights[name]
            by_k.setdefault(int(weight.shape[1]), []).append(name)
        encoded_all = {codec.name: {} for codec in self.codecs}
        for k_dim, names in by_k.items():
            raw = dict(H=torch.eye(k_dim, dtype=torch.float32, device=self.device), count=1, identity_rows=0,
                       finalized=False)
            k_modules = {name: vision_weights[name].to(self.device) for name in names}
            k_widths = {}
            for name in names:
                wanted = []
                for output in self.outputs:
                    bits = (output.vision_widths or {}).get(name)
                    if bits is not None and bits not in wanted:
                        wanted.append(bits)
                k_widths[name] = tuple(wanted)
            enc = encoding.CoreEncodes([(k_modules, raw, k_widths)], self.device, codecs=self.codecs,
                                       parallel=False, max_error=VISION_ERROR_BARS)
            for _, result in enc.results():
                for codec_name, mod_map in result.items():
                    encoded_all[codec_name].update(mod_map)
            del raw, k_modules
        vision_weights.clear()
        for name in vision_order:
            for output in self.outputs:
                bits = (output.vision_widths or {}).get(name)
                if bits is None or output.sink is None:
                    continue
                result = encoded_all[output.codec.name][name]
                packed = {bits: encoding.package_tensors(result.packed[bits], output.scales)}
                metrics = {bits: encoding.package_record(result.metrics[bits], output.scales)}
                self._record(evidence, output.key, name,
                             {f"k{bits}.{key}": value for key, value in packed[bits].items()})
                output.sink.core(unit, name, packed, metrics)

    @torch.inference_mode()
    def unit(self, unit):
        journal, adapter = self.journal, self.adapter
        timing = journal.begin_unit_timing()
        forward_only = _is_forward_only(adapter, unit)
        mix = None if forward_only else self._mix(unit)
        plan = read_plan(adapter, unit, mix=None if forward_only else self.mix, offline=self.offline is not None)
        natives = [read for read in plan[1:] if read.native]
        predict_reads = [read for read in plan[1:] if read.predict]
        replay_reads: dict[int, list] = {}
        for read in plan[1:]:
            if read.replay:
                replay_reads.setdefault(read.replay, []).append(read)
        groups = [read for read in plan[1:] if not read.native and not read.predict and not read.replay]
        evidence = dict(hessians={}, modules={}, prefetch={})
        def edge(*keys, start=0, stop=None):
            stream = journal.edge().records(*keys, start=start, stop=stop, device=self.device)

            def beat_records():
                try:
                    for item in stream:
                        journal.beat()
                        yield item
                        journal.beat()
                finally:
                    stream.close()

            return beat_records()

        context = UnitContext(unit, self.device, edge,
                              lambda name: journal.scratch(unit, name),
                              hessian=None if forward_only else (self._accumulator if self.outputs else None),
                              persistent=lambda name: journal.root / "stores" / name)
        if self.curve is not None and not forward_only:
            context.hessian = self.curve.factory(unit, self._accumulator)
        timing.mark("prepare_ns")
        journal.progress(phase="core", unit=unit, groups_done=0, groups=len(groups))
        timing.mark("core_progress_ns")
        module = None
        beside = None if self.carried is None else self.carried.begin(unit)
        vision_order = []
        if not forward_only:
            for output in self.outputs:
                for vname in (output.vision_widths or ()):
                    if vname not in vision_order:
                        vision_order.append(vname)
        vision_wanted = set(vision_order)
        vision_weights = {}
        if plan:
            lease = self.prefetcher.take(plan[0].id)
            if not forward_only:
                for output in self.outputs:
                    output.sink.original(unit, lease)
            if vision_wanted:
                for extent in lease.unit.extents:
                    vmod = extent.name.removesuffix(".weight")
                    if vmod in vision_wanted:
                        vision_weights[vmod] = lease.tensors[extent.name].detach().cpu().clone()
            if self.offline is None:
                module = adapter.build(unit, lease.tensors, context)
            elif not forward_only:
                captures = self.offline.core(adapter, unit, lease.tensors, self.device)
                if self.witness:
                    for weights, raw, _ in captures:
                        evidence["hessians"]["+".join(weights)] = hessian_witness(raw)
            else:
                captures = []
            if beside is not None:
                beside.build(lease.tensors)
            lease.release(after=h2d_event(self.device))
        for read in natives:
            # Native tensors too large for the core lease (an embedding table): written as they
            # are, and shown to the adapter once for whatever its arithmetic needs of them.
            lease = self.prefetcher.take(read.id)
            if not forward_only:
                for output in self.outputs:
                    output.sink.original(unit, lease)
            if vision_wanted:
                for extent in lease.unit.extents:
                    vmod = extent.name.removesuffix(".weight")
                    if vmod in vision_wanted:
                        vision_weights[vmod] = lease.tensors[extent.name].detach().cpu().clone()
            if self.offline is None:
                adapter.gather(module, lease.tensors, context)
            if beside is not None:
                beside.gather(lease.tensors)
            lease.release(after=h2d_event(self.device))
        if vision_weights:
            unit_vision_order = [vname for vname in vision_order if vname in vision_weights]
            self._encode_vision(unit, vision_weights, unit_vision_order, evidence)
        timing.mark("load_ns")
        spec = adapter.expert_groups(unit)
        routed = None
        if spec is not None and self.offline is None:
            routed = dict(tokens=adapter.tokens(unit), width=spec.width, top_k=spec.top_k, input_dtype=spec.input_dtype)
        if routed and (self.outputs or self.curve is not None or forward_only):
            context.place = lambda: RoutedInputs(journal.scratch(unit, "attention", memory=self.attention_in_memory),
                                                 device=self.device, **routed)
        if self.offline is None:
            if forward_only:
                for _ in self.adapter.stages(module, context):
                    journal.beat()
                journal.beat()
                captures = []
            else:
                captures = self.captures(module, context, evidence)
        if beside is not None:
            beside.dense()
            if spec is None:
                self.carried.finish(beside)
                beside = None
        timing.mark("capture_ns")
        placed = None if context.placed is None else context.placed.rows
        prior_weight = (0 if forward_only else prior_rows(self.contract, spec.width)
                        if routed is not None and (self.outputs or self.curve is not None) else 0)
        tranches = (None if forward_only else self.curve.lengths(unit)
                    if routed is not None and self.curve is not None else None)
        # Every core encode of the unit at once (longest first, two streams), running while the routes and
        # the expert bank are built, when the device holds both; their results reach the sinks in capture
        # order before any expert.
        core = (encoding.CoreEncodes(
            captures, self.device, codecs=self.codecs,
            reserve=(ExpertBank.device_bytes(**routed) - (0 if placed is None else placed.nbytes)) if routed else 0)
            if captures else None)
        del captures

        def commit_core(core):
            for modules, encoded in core.results():
                for name in modules:
                    for output in self.outputs:
                        if output.widths is not None:
                            bits = output.widths.get(name)
                            if bits is None:
                                continue
                            result = encoded[output.codec.name][name]
                            packed = {bits: encoding.package_tensors(result.packed[bits], output.scales)}
                            metrics = {bits: encoding.package_record(result.metrics[bits], output.scales)}
                        else:
                            result = encoded[output.codec.name][name]
                            packed = {bits: encoding.package_tensors(tensors, output.scales)
                                      for bits, tensors in result.packed.items()}
                            metrics = {bits: encoding.package_record(record, output.scales)
                                       for bits, record in result.metrics.items()}
                        self._record(evidence, output.key, name,
                                     {f"k{bits}.{key}": value for bits, tensors in packed.items()
                                      for key, value in tensors.items()})
                        output.sink.core(unit, name, packed, metrics)
                journal.beat()

        def late_core():
            """The core matrices that read the routed sum (``Adapter.late_stages``), after every other core matrix."""
            if late is None or not self.outputs:
                return
            encodes = encoding.CoreEncodes(self.captures(module, context, evidence, late(module, context, combined)),
                                           self.device, codecs=self.codecs)
            with encodes:
                commit_core(encodes)

        combined = bank = boundary = None
        boundary_written = False
        late = None if forward_only or spec is None else getattr(adapter, "late_stages", None)
        if late is not None and (self.curve is not None or self.offline is not None or len(spec.replay_slices) > 1):
            raise ValueError(f"{unit}: late core stages need the routed sum of one whole source pass")
        if core is not None and (routed is None or not core.parallel):
            commit_core(core)
            core = None
        if routed is not None:
            # Nothing runs between the start of the core encodes and this block that could leave them behind.
            with core if core is not None else contextlib.nullcontext():
                timing.mark("encode_setup_ns")
                journal.progress(phase="routes")
                timing.mark("routes_progress_ns")
                if core is None:
                    self._release_cached()
                batches = adapter.routes(module, context)
                if self.curve is not None and not forward_only:
                    batches = self.curve.routed(unit, batches)
                bank = ExpertBank(batches, experts=spec.count, device=self.device,
                                  prior_weight=prior_weight, tranches=tranches,
                                  inputs=placed, **routed)
            timing.mark("routes_ns")
            if core is not None:
                commit_core(core)
                core = None
                self._release_cached()
            receipts = list(bank.receipts())
            evidence["routes"] = xxhash.xxh3_128_hexdigest(
                "".join(row["selection_xxh3_128"] for row in receipts).encode())
        if spec is not None:
            math = adapter.expert_math(module, context)
            if self.offline is not None and not forward_only:
                self._release_cached()
                receipts = list(self.offline.receipts(unit, math, spec))
            if not forward_only or self.offline is None:
                evidence["route_rows"] = [[row["natural_rows"], row["prior_rows"], row["identity_rows"]]
                                          for row in receipts]
            timing.mark("core_finish_ns")
            journal.progress(phase="experts")
            timing.mark("experts_progress_ns")
            slices = (spec.replay_slices if (len(spec.replay_slices) > 1 and self.offline is None) else ())
            if slices:
                prev_rec = prev_row = 0
                for rec_start, rec_stop, row_start, row_stop in slices:
                    if rec_start != prev_rec or row_start != prev_row or rec_stop <= rec_start or row_stop <= row_start:
                        raise ValueError(f"{unit}: invalid replay_slices {slices}")
                    prev_rec, prev_row = rec_stop, row_stop
                if prev_row != adapter.tokens(unit) or len(replay_reads) != len(slices) - 1:
                    raise ValueError(f"{unit}: replay_slices do not match unit tokens or read plan")
            first_row_slice = (slices[0][2], slices[0][3]) if slices else None
            reducer = (bank.reducer(result_device="cpu" if spec.reduce_on_cpu else None, row_slice=first_row_slice)
                       if bank is not None else None)
            means = (None if forward_only else DownInputMean(spec.count, math.intermediate, self.device)
                     if self.reply_ref is not None and unit in self.reply_ref.units else None)

            def commit(group, results):
                for output in self.outputs:
                    encoded = self.encodes[output.key] if mix is None else output.key
                    packed = {math.name(expert, part): encoding.package_tensors(tensors, output.scales)
                              for expert, (parts, _, _) in results for part, tensors in parts[encoded].items()}
                    for name, tensors in packed.items():
                        self._record(evidence, output.key, name, tensors)
                    metrics = [dict(receipts[expert], **encoding.package_record(row, output.scales))
                               for expert, (_, rows, _) in results for row in rows[encoded].values()]
                    output.sink.experts(unit, group, packed, metrics)
                if self.witness:
                    for expert, (_, _, witnesses) in results:
                        evidence["hessians"].update(witnesses)

            def progress(done):
                if done == 1:
                    timing.mark("first_group_ns")
                write = journal.progress(groups_done=done)
                journal.event("group", unit=unit, done=done, progress_write=write,
                              **({"pre_group": timing.fields} if done == 1 else {}))
                self._hook("group", unit=unit, done=done)

            def original(lease):
                for output in self.outputs:
                    output.sink.original(unit, lease)

            def routed_sum():
                nonlocal reducer
                result = reducer.finish() if reducer is not None else None
                reducer = None
                if means is not None:
                    evidence["reply_ref"] = self.reply_ref.save(unit, means)
                if beside is not None:
                    self.carried.finish(beside)
                return result

            def write_partitioned_boundary():
                nonlocal boundary_written
                edge = journal.next_edge(unit)
                state = xxhash.xxh3_128()
                first_combined = routed_sum()
                self._write_boundary_slice(unit, module, context, first_combined, bank, edge, state,
                                           (slices[0][0], slices[0][1]))
                del first_combined
                for part, (rec_start, rec_stop, row_start, row_stop) in enumerate(slices[1:], 1):
                    journal.progress(phase="replay")
                    part_reducer = bank.reducer(result_device="cpu" if spec.reduce_on_cpu else None,
                                                row_slice=(row_start, row_stop))
                    encoding.fit_groups(
                        bank, spec, math, replay_reads[part], self.prefetcher,
                        codecs=(), contract=self.contract, workers=self.workers,
                        commit=lambda group, results: None, reducer=part_reducer, device=self.device,
                        witness=False, progress=lambda done: journal.beat(),
                    )
                    part_combined = part_reducer.finish()
                    del part_reducer
                    self._write_boundary_slice(unit, module, context, part_combined, bank, edge, state,
                                               (rec_start, rec_stop))
                    del part_combined
                edge.drain()
                if self.witness:
                    evidence["frontier"] = state.hexdigest()
                boundary_written = True

            capture = None if (forward_only or self.curve is None) else functools.partial(
                self.curve.experts, unit, bank, spec, math, self.contract)
            fit = functools.partial(encoding.fit_groups, bank, spec, math, prefetcher=self.prefetcher,
                                    contract=self.contract, workers=self.workers, device=self.device,
                                    observer=None if forward_only else mix, capture_only=capture,
                                    stored=None if (forward_only or self.offline is None) else functools.partial(
                                        self.offline.raw, unit),
                                    receipts=receipts if (not forward_only or self.offline is None) else None)
            targets = () if forward_only else self.targets
            if forward_only:
                if self.offline is None:
                    fit(groups, codecs=(), commit=lambda group, results: None, reducer=reducer, witness=False,
                        progress=progress, original=None, means=None, beside=beside)
                    journal.progress(phase="replay")
                    if slices:
                        write_partitioned_boundary()
                    else:
                        combined = routed_sum()
            elif mix is not None:
                # The source experts' replay needs no encode: it goes with the first read, the next boundary after it.
                journal.progress(phase="predict", groups_done=0)
                fit(predict_reads, codecs=(), commit=lambda group, results: None, reducer=reducer, means=means,
                    beside=beside, progress=lambda done: journal.progress(phase="predict", groups_done=done))
                if slices:
                    journal.progress(phase="replay")
                    write_partitioned_boundary()
                else:
                    combined = routed_sum()
                    late_core()
                widths = mix.choose()
                for output in self.outputs:
                    output.sink.decide(widths[output.key])
                targets = tuple(encoding.ExpertTarget(output.key, output.codec, widths=widths[output.key])
                                for output in self.outputs)
                evidence["expert_encodes"] = encodes = mix.encodes()
                journal.event("widths", unit=unit, encodes=encodes, kept=mix.kept, rebuilt=mix.rebuilt)
                evidence["predicted_errors"] = mix.predicted
                # What ``allocate.scores`` weighs them with, so a layer's choice can be replayed from its evidence.
                evidence["expert_energy"], evidence["expert_uses"] = mix.energy(), mix.uses()
                evidence["hessians_kept"], evidence["hessians_rebuilt"] = mix.kept, mix.rebuilt
                timing.mark("predict_ns")
                if self.offline is None and not boundary_written:
                    if not self.beside_encode:      # written at once: the watchdog times it as replay, not as a group
                        journal.progress(phase="replay")
                    boundary = Boundary(self._boundary(unit, module, context, combined, bank, evidence), self.device,
                                        beside=self.beside_encode)
                del combined
                combined = None
                journal.progress(phase="experts", groups_done=0)
                with boundary if boundary is not None else contextlib.nullcontext():
                    fit(groups, codecs=targets, commit=commit, reducer=None, witness=self.witness, progress=progress,
                        original=original, stop=boundary.failed if boundary is not None else None)
                    journal.progress(phase="replay")
            else:
                fit(groups, codecs=targets, commit=commit, reducer=reducer, witness=self.witness, progress=progress,
                    original=original, means=means, beside=beside)
                journal.progress(phase="replay")
                if slices:
                    write_partitioned_boundary()
                else:
                    combined = routed_sum()
                    late_core()
        if boundary is None and not boundary_written and self.offline is None:
            self._boundary(unit, module, context, combined, bank, evidence)()
            del combined
        del bank, module
        stats = self.prefetcher.stats()
        evidence["prefetch"] = {key: stats[key] for key in ("wait_seconds", "worst_wait_seconds", "bytes_copied")}
        journal.progress(phase="seal")
        self._hook("seal", unit=unit)
        if self.curve is not None and not forward_only:
            self.curve.seal(unit, evidence)
        journal.seal(unit, evidence)
        on_sealed = getattr(adapter, "on_sealed", None)
        if on_sealed is not None:
            on_sealed(unit, context)
        if self.carried is not None:
            self.carried.sealed(unit)
        if self.cache:
            self.cache.clear()
        journal.event("unit", unit=unit, prefetch=stats)
