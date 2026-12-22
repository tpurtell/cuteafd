"""Calibration: pinned covariance contracts, routed selections with low-row recovery, the causal pass.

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

MINIMUM_EXPERT_ROWS = 1024
K128 = "fp32-products-k128-fp64-sum-fp32-storage-v1"
ROW_ORDER = "natural-corpus-then-rank-major-candidates-v1"
SUM_ORDER = "expert-ascending-index-add-fp32-v1"
CANDIDATE_GAMMA_CONTRACT = "native-last-ranked-topk-substitution-renormalized-v1"
IDENTITY_CONTRACT = "raw-XTX-missing-times-I-equivalent-to-normalized-2I"
# Every unit is calibrated on the original (source) model's activations: the boundary a unit
# passes on is its source forward, never a forward through encoded weights. Recorded in the
# numeric identity and in every package's provenance.
ACTIVATIONS = "original"


def _k128(width, device, **options):
    module = fork_module("utils.exl3_hessian")
    if module.HESSIAN_ACCUMULATION_CONTRACT != K128:
        raise ValueError("the pinned fork's Hessian accumulation contract differs from the recipe")
    return module.BoundedHessianAccumulator(width, device=device, fail_stop=True, **options)


# Named covariance contracts. They do not produce the same bytes; a recipe pins one.
COVARIANCE = {K128: _k128}


@dataclass(frozen=True)
class NumericContract:
    """The recipe's pinned numerics. All of it is inside the numeric identity."""
    covariance: str
    host_class: str
    row_order: str = ROW_ORDER
    sum_order: str = SUM_ORDER
    min_expert_rows: int = MINIMUM_EXPERT_ROWS
    tf32: bool = False
    cudnn_benchmark: bool = False
    matmul_precision: str = "highest"

    def __post_init__(self):
        if self.covariance not in COVARIANCE:
            raise ValueError(f"unknown covariance contract {self.covariance!r}")
        if (self.row_order, self.sum_order) != (ROW_ORDER, SUM_ORDER):
            raise ValueError("unknown row or summation order contract")
        if self.tf32:
            raise ValueError("Hessian products require IEEE FP32 matmul: TF32 stays off")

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


def candidate_routes(scores, choice, ids, *, groups=1, topk_group=1, norm_topk_prob, scale):
    """Select the next k admitted experts and substitute each at native rank k.

    ``choice`` is the ranking score (with any correction bias); only the
    uncorrected ``scores`` enter normalization. Native slots may be unsorted.
    """
    k = ids.shape[1]
    exposed = scores.shape[1] // groups * topk_group
    width = min(k, exposed - k)
    remaining = choice.scatter(1, ids, -torch.inf)
    near = remaining.topk(width, dim=1, sorted=True).indices
    candidate_scores = scores.gather(1, near)
    if norm_topk_prob:
        native_order = choice.gather(1, ids).argsort(dim=1, descending=True, stable=True)
        keep = scores.gather(1, ids.gather(1, native_order[:, :-1]))
        hypothetical = torch.cat((keep[:, None, :].expand(-1, width, -1),
                                  candidate_scores[:, :, None]), dim=2)
        candidate_scores = candidate_scores / (hypothetical.sum(dim=2) + 1e-20)
    return near.to(torch.int32), candidate_scores * scale


@dataclass
class _Grouped:
    rows: torch.Tensor
    gamma: torch.Tensor
    bounds: list[int]
    ranks: torch.Tensor | None = None

    def part(self, i):
        return slice(self.bounds[i], self.bounds[i + 1])


def _group(ids, weights, experts, *, deficits=None):
    # Stable grouping preserves natural corpus order. Transposing candidates
    # first gives rank-major, corpus-order ties within each expert.
    candidate = deficits is not None
    width = ids.size(1)
    flat = (ids.T if candidate else ids).reshape(-1)
    order = flat.argsort(stable=True)
    counts = torch.zeros(experts, dtype=torch.int64, device=ids.device)
    counts.scatter_add_(0, flat.long(), torch.ones_like(flat, dtype=torch.int64))
    if candidate:
        starts = counts.cumsum(0) - counts
        owners = flat[order].long()
        offsets = torch.arange(len(order), device=ids.device) - starts[owners]
        order = order[offsets < deficits[owners]]
        counts = torch.minimum(counts, deficits)
    rows = order % len(ids) if candidate else order // width
    ranks = order // len(ids) + width + 1 if candidate else None
    gamma = (weights.T if candidate else weights).reshape(-1)[order]
    return _Grouped(rows, gamma, [0, *counts.cumsum(0).tolist()], ranks), counts


class ExpertBank:
    """One device input bank. The same selections drive calibration and replay.

    Low-row recovery is generic in ``top_k``: natural routes in corpus order,
    then candidates of rank k+1..2k (rank-major, then corpus row) up to the
    deficit, then identity rows up to ``minimum`` effective rows.
    """

    @staticmethod
    def device_bytes(*, tokens, width, top_k, input_dtype):
        """The input bank, and per native and candidate route its id, weight and grouping (order, owner and
        row indices): what building a bank adds to the device at its peak."""
        return tokens * (width * input_dtype.itemsize + 2 * top_k * (4 + 4 + 4 + 3 * 8))

    @torch.inference_mode()
    def __init__(self, batches, *, tokens, width, experts, top_k, device, input_dtype=torch.float32,
                 minimum=MINIMUM_EXPERT_ROWS, inputs=None, tranches=None):
        """``inputs`` (``RoutedInputs.rows``): the bank's rows, already in place; the batches then are views of them."""
        if tokens <= 0 or width <= 0 or top_k <= 0 or experts < 2 * top_k:
            raise ValueError("invalid expert bank dimensions")
        if input_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("expert input bank must use FP32 or native BF16")
        self.inputs = torch.empty((tokens, width), dtype=input_dtype, device=device) if inputs is None else inputs
        if self.inputs.shape != (tokens, width) or self.inputs.dtype != input_dtype:
            raise ValueError("the rows already in place are not this bank's")
        ids = torch.empty((tokens, top_k), dtype=torch.int32, device=device)
        near = torch.empty_like(ids)
        gamma = torch.empty_like(ids, dtype=torch.float32)
        near_gamma = torch.empty_like(gamma)
        # The value checks of every batch reduce into one device flag, read once after the last batch.
        valid = torch.ones((), dtype=torch.bool, device=device)
        offset = 0
        for hidden, native, scales, candidates, recovery_scales in batches:
            if input_dtype == torch.bfloat16 and hidden.dtype != torch.bfloat16:
                raise ValueError("native BF16 expert bank cannot narrow higher precision activations")
            n = len(hidden)
            if (not n or offset + n > tokens or hidden.shape != (n, width)
                    or hidden.dtype not in (torch.bfloat16, torch.float32)
                    or any(t.shape != (n, top_k) for t in (native, scales, candidates, recovery_scales))
                    or any(t.dtype not in (torch.int64, torch.int32) for t in (native, candidates))
                    or any(t.dtype != torch.float32 for t in (scales, recovery_scales))
                    or any(t.device != self.inputs.device for t in
                           (hidden, native, scales, candidates, recovery_scales))):
                raise ValueError("incorrect expert batch geometry, precision or device")
            sorted_ids = torch.cat((native, candidates), dim=1).sort(dim=1).values
            valid &= ((sorted_ids[:, 0] >= 0).all() & (sorted_ids[:, -1] < experts).all()
                      & (sorted_ids[:, :-1] != sorted_ids[:, 1:]).all()
                      & torch.isfinite(hidden).all() & torch.isfinite(scales).all()
                      & torch.isfinite(recovery_scales).all() & (scales >= 0).all()
                      & (recovery_scales >= 0).all())
            part = slice(offset, offset + n)
            if inputs is None:
                self.inputs[part].copy_(hidden)
            elif hidden.data_ptr() != self.inputs[part].data_ptr() or not hidden.is_contiguous():
                raise ValueError("an expert batch is not the rows already in place")
            ids[part].copy_(native)
            gamma[part].copy_(scales)
            near[part].copy_(candidates)
            near_gamma[part].copy_(recovery_scales)
            offset += n
        if not bool(valid):
            raise ValueError("invalid expert input, route IDs or coefficients")
        if offset != tokens:
            raise ValueError("incomplete routed layer")
        self.native, _ = _group(ids, gamma, experts)
        counts = torch.bincount(ids.reshape(-1), minlength=experts)
        if tranches is not None:
            if any(length <= 0 for length in tranches.values()) or sum(tranches.values()) != tokens:
                raise ValueError("tranches do not cover the expert bank")
            # Whole-bank recovery discards candidates needed by smaller subsets. A
            # subset containing a tranche can never need more than its local deficit.
            self.tranches = {}
            start = 0
            for name, length in tranches.items():
                end = start + length
                local = torch.bincount(ids[start:end].reshape(-1), minlength=experts)
                extra, _ = _group(near[start:end], near_gamma[start:end], experts,
                                  deficits=(minimum - local).clamp(min=0))
                extra.rows.add_(start)
                self.tranches[name] = local.tolist(), extra
                start = end
        del ids, gamma
        self.recovery, _ = _group(near, near_gamma, experts, deficits=(minimum - counts).clamp(min=0))
        self.experts, self.top_k, self.minimum = experts, top_k, minimum

    def selection(self, expert):
        """(rows, gamma, natural row count, identity rows) in the pinned row order."""
        if not 0 <= expert < self.experts:
            raise IndexError("expert outside layer")
        n, r = self.native.part(expert), self.recovery.part(expert)
        rows, gamma = self.native.rows[n], self.native.gamma[n]
        natural = len(rows)
        if r.stop != r.start:
            rows = torch.cat((rows, self.recovery.rows[r]))
            gamma = torch.cat((gamma, self.recovery.gamma[r]))
        return rows, gamma, natural, max(0, self.minimum - len(rows))

    def natural(self, expert):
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
        """Transfer selection metadata once per layer; scratch and hashes stay small."""
        n, r = self.native, self.recovery
        natural, scales, near, near_scales, ranks = [
            tensor.cpu().numpy() for tensor in (n.rows, n.gamma, r.rows, r.gamma, r.ranks)]
        first_rank = self.top_k + 1
        for expert in range(self.experts):
            first, extra = n.part(expert), r.part(expert)
            fields = natural[first], scales[first], near[extra], near_scales[extra], ranks[extra]
            digest = xxhash.xxh3_128()
            for value in fields:
                digest.update(len(value).to_bytes(8, "little"))
                digest.update(memoryview(value).cast("B"))
            count = len(fields[0]) + len(fields[2])
            identity = max(0, self.minimum - count)
            yield dict(expert=expert, natural_rows=len(fields[0]), augmented_rows=len(fields[2]),
                       identity_rows=identity, effective_rows=count + identity,
                       candidate_rank_first=first_rank, augmented_rank_counts=[
                           int((fields[4] == rank).sum()) for rank in range(first_rank, first_rank + self.top_k)],
                       selection_xxh3_128=digest.hexdigest(), selection_policy="rank-major-then-corpus-row",
                       candidate_gamma_contract=CANDIDATE_GAMMA_CONTRACT, identity_contract=IDENTITY_CONTRACT)

    def reducer(self, weighted_buffer=None):
        return _Reducer(self, weighted_buffer)

    @torch.inference_mode()
    def combine(self, expert_outputs, *, weighted_buffer=None):
        """Call expert_outputs(expert, natural_rows) for ordered unweighted chunks."""
        reducer = self.reducer(weighted_buffer)
        for expert in range(self.experts):
            reducer.add(expert, expert_outputs(expert, self.natural(expert)[0]))
        return reducer.finish()


class _Reducer:
    """The summed top-k output, reduced on the device in ascending expert order.

    Unsummed expert outputs are never stored. Experts must arrive in order: the
    FP32 sum's order is part of the numeric contract.
    """

    def __init__(self, bank, weighted_buffer):
        self.bank, self.weighted_buffer, self.next = bank, weighted_buffer, 0
        self.result = torch.zeros_like(bank.inputs, dtype=torch.float32)

    @torch.inference_mode()
    def add(self, expert, outputs):
        if expert != self.next:
            raise ValueError("routed expert outputs must be reduced in ascending expert order")
        result = self.result
        rows, gamma = self.bank.natural(expert)
        offset = 0
        for output in outputs:
            end = offset + len(output)
            if (not len(output) or end > len(rows) or output.ndim != 2
                    or output.shape[1] != result.shape[1] or output.device != result.device
                    or output.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError("invalid routed expert output chunk")
            if self.weighted_buffer is None or len(self.weighted_buffer) < len(output):
                self.weighted_buffer = torch.empty(output.shape, device=result.device, dtype=torch.float32)
            weighted = self.weighted_buffer[:len(output)]
            if weighted.shape != output.shape or weighted.dtype != result.dtype or weighted.device != result.device:
                raise ValueError("incorrect weighted reduction workspace")
            torch.mul(output, gamma[offset:end, None], out=weighted)
            result.index_add_(0, rows[offset:end], weighted)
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


class ExpertMath(Protocol):
    """One family's expert arithmetic, shared by fitting and replay, always over source weights.

    ``forward`` is ``down(down_input(...))``. ``down_input`` is the unweighted down_proj input
    (the activated intermediate, ``[rows, intermediate]``) that the reply-reference mean
    accumulates; it may return a workspace buffer valid until the next call.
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

    def records(self, *keys, device):
        """As ``RecordStore.records``; without ``keys``, whole records."""
        stored = [key for key in keys if key != "normalized"]
        rest = self.store.records(*stored, device=device) if stored or not keys else ((i, {}) for i in range(len(self.index)))
        for ordinal, record in rest:
            if not keys or "normalized" in keys:
                start, shape = self.index[ordinal]
                record["normalized"] = self.rows[start:start + shape[:-1].numel()].view(shape)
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
    take two widths, chosen layer by layer."""
    codec: Any
    sink: Sink
    expert_bits: int | None = None
    name: str | None = None
    scales: str | None = None
    mix: Any = None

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


def mixed(mix, unit):
    """Whether ``mix`` (``allocate.Split``) gives the unit's routed experts their widths: any unit with routed experts, a
    drafter's too, by its unit name."""
    return mix is not None and unit in mix.layers


def read_plan(adapter, unit, *, mix=None):
    """The unit's reads in take order. In a layer of ``mix`` every expert group is read twice: once before any encode,
    for the choice of their widths (``predict`` units), then as usual. Both reads go through the prefetcher, so the
    plan and the pass must agree on it."""
    plan = adapter.read_plan(unit)
    if not mixed(mix, unit):
        return plan
    groups = [read for read in plan[1:] if not read.native]
    first = next((index for index, read in enumerate(plan) if index and not read.native), len(plan))
    copies = [replace(read, id=f"{read.id}/predict", keep_original=False, predict=True) for read in groups]
    return [*plan[:first], *copies, *plan[first:]]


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
        self.mixes = {output.key: output.mix for output in self.outputs if output.mix is not None}
        self.mix = next(iter(self.mixes.values()), None)                  # every mix has the same layers
        if self.mixes and (len(self.mixes) != len(self.outputs) or len({output.codec.name for output in self.outputs}) != 1):
            raise ValueError("the packages of one pass are all mixes of one codebook, or none is")
        self.attention_in_memory, self.beside_encode = attention_in_memory, beside_encode
        names = [output.key for output in self.outputs]
        if len(set(names)) != len(names):
            raise ValueError(f"one output per key; name outputs that share a codebook: {names}")
        # The core is encoded once per codebook, the routed experts once per codebook and width, so the packages with
        # and without the scale refit read the same encode.
        self.codecs = tuple({output.codec.name: output.codec for output in self.outputs}.values())
        first = {}

        def experts(output):
            return output.codec.name, output.expert_bits
        for output in self.outputs:
            first.setdefault(experts(output), output)
        self.encodes = {output.key: first[experts(output)].key for output in self.outputs}
        for key in set(self.encodes.values()):
            group = sorted(str(output.scales) for output in self.outputs if self.encodes[output.key] == key)
            if not self.mixes and group not in (["None"], ["refit"], ["plain"], ["plain", "refit"]):
                raise ValueError(f"packages of one codebook and width must differ in their scales: {group}")
        self.targets = tuple(encoding.ExpertTarget(output.key, output.codec, output.expert_bits)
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

    def _boundary(self, unit, module, context, combined, bank, evidence):
        """Writes the unit's output, the next unit's input. It becomes the edge when the unit seals."""
        edge = self.journal.next_edge(unit)

        def write():
            state = xxhash.xxh3_128()
            for record in self.adapter.finish(module, context, combined, bank):
                for value in record.values():
                    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                        raise ValueError(f"{unit} produced nonfinite activations")
                    if self.witness:
                        state.update(tensor_digest(value).encode())
                edge.append(record)
                self.journal.beat()
            edge.drain()
            if self.witness:
                evidence["frontier"] = state.hexdigest()
        return write

    def _record(self, evidence, codec, name, tensors):
        evidence["modules"][f"{codec}:{name}"] = self.journal.packed(f"{codec}:{name}", tensors)

    def captures(self, module, context, evidence):
        """Run the unit's core forward: ``CoreEncodes``'s captures, each ``(modules, raw Hessian, widths)``."""
        captures = []
        for capture in self.adapter.stages(module, context):
            if self.curve is not None:
                self.curve.core(context, capture)
                continue
            if not self.outputs:
                continue
            names = list(capture.modules)
            width = next(iter(capture.modules.values())).shape[1]
            key = self.journal.upstream_key("+".join(names))
            raw = self.cache.get(key, width, self.device) if self.cache else None
            if raw is None:
                accumulator = capture.hessian
                if accumulator is None:
                    accumulator = self._accumulator(width)
                    for record in capture.rows():
                        accumulator.add(record)
                raw = raw_hessian(accumulator)
                del accumulator
                if self.cache:
                    self.cache.put(key, raw)
            if raw["identity_rows"]:
                raise ValueError("core projections cannot use expert recovery rows")
            if self.witness:
                evidence["hessians"]["+".join(names)] = hessian_witness(raw)
            captures.append((capture.modules, raw, tuple(capture.widths)))
            del capture, raw
        return captures

    @torch.inference_mode()
    def unit(self, unit):
        journal, adapter = self.journal, self.adapter
        timing = journal.begin_unit_timing()
        mix = self._mix(unit)
        plan = read_plan(adapter, unit, mix=self.mix)
        natives = [read for read in plan[1:] if read.native]
        predict_reads = [read for read in plan[1:] if read.predict]
        groups = [read for read in plan[1:] if not read.native and not read.predict]
        evidence = dict(hessians={}, modules={}, prefetch={})
        context = UnitContext(unit, self.device,
                              (lambda *keys, start=0: journal.edge().records(*keys, start=start, device=self.device)),
                              lambda name: journal.scratch(unit, name),
                              hessian=self._accumulator if self.outputs else None)
        if self.curve is not None:
            context.hessian = self.curve.factory(unit, self._accumulator)
        timing.mark("prepare_ns")
        journal.progress(phase="core", unit=unit, groups_done=0, groups=len(groups))
        timing.mark("core_progress_ns")
        module = None
        beside = None if self.carried is None else self.carried.begin(unit)
        if plan:
            lease = self.prefetcher.take(plan[0].id)
            for output in self.outputs:
                output.sink.original(unit, lease)
            if self.offline is None:
                module = adapter.build(unit, lease.tensors, context)
            else:
                captures = self.offline.core(adapter, unit, lease.tensors, self.device)
                if self.witness:
                    for weights, raw, _ in captures:
                        evidence["hessians"]["+".join(weights)] = hessian_witness(raw)
            if beside is not None:
                beside.build(lease.tensors)
            lease.release(after=h2d_event(self.device))
        for read in natives:
            # Native tensors too large for the core lease (an embedding table): written as they
            # are, and shown to the adapter once for whatever its arithmetic needs of them.
            lease = self.prefetcher.take(read.id)
            for output in self.outputs:
                output.sink.original(unit, lease)
            if self.offline is None:
                adapter.gather(module, lease.tensors, context)
            if beside is not None:
                beside.gather(lease.tensors)
            lease.release(after=h2d_event(self.device))
        timing.mark("load_ns")
        spec = adapter.expert_groups(unit)
        routed = None
        if spec is not None and self.offline is None:
            routed = dict(tokens=adapter.tokens(unit), width=spec.width, top_k=spec.top_k, input_dtype=spec.input_dtype)
        if routed and (self.outputs or self.curve is not None):
            context.place = lambda: RoutedInputs(journal.scratch(unit, "attention", memory=self.attention_in_memory),
                                                 device=self.device, **routed)
        if self.offline is None:
            captures = self.captures(module, context, evidence)
        if beside is not None:
            beside.dense()
            if spec is None:
                self.carried.finish(beside)
                beside = None
        timing.mark("capture_ns")
        placed = None if context.placed is None else context.placed.rows
        # Every core encode of the unit at once (longest first, two streams), running while the routes and
        # the expert bank are built, when the device holds both; their results reach the sinks in capture
        # order before any expert.
        core = (encoding.CoreEncodes(captures, self.device, codecs=self.codecs,
                                     reserve=ExpertBank.device_bytes(**routed) - (0 if placed is None else placed.nbytes)
                                     if routed else 0)
                if captures else None)
        del captures

        def commit_core():
            for modules, encoded in core.results():
                for name in modules:
                    for output in self.outputs:
                        result = encoded[output.codec.name][name]
                        packed = {bits: encoding.package_tensors(tensors, output.scales)
                                  for bits, tensors in result.packed.items()}
                        metrics = {bits: encoding.package_record(record, output.scales)
                                   for bits, record in result.metrics.items()}
                        self._record(evidence, output.key, name,
                                     {f"k{bits}.{key}": value for bits, tensors in packed.items()
                                      for key, value in tensors.items()})
                        output.sink.core(unit, name, packed, metrics)
        combined = bank = boundary = None
        if core is not None and (routed is None or not core.parallel):
            commit_core()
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
                if self.curve is not None:
                    batches = self.curve.routed(unit, batches)
                bank = ExpertBank(batches, experts=spec.count, device=self.device,
                                  minimum=self.contract.min_expert_rows if self.outputs or self.curve is not None else 0,
                                  tranches=self.curve.lengths(unit) if self.curve is not None else None,
                                  inputs=placed, **routed)
            timing.mark("routes_ns")
            if core is not None:
                commit_core()
                core = None
                self._release_cached()
            receipts = list(bank.receipts())
            evidence["routes"] = xxhash.xxh3_128_hexdigest(
                "".join(row["selection_xxh3_128"] for row in receipts).encode())
        if spec is not None:
            math = adapter.expert_math(module, context)
            if self.offline is not None:
                self._release_cached()
                receipts = list(self.offline.receipts(unit, math, spec))
            evidence["route_rows"] = [[row["natural_rows"], row["augmented_rows"], row["identity_rows"]]
                                      for row in receipts]
            timing.mark("core_finish_ns")
            journal.progress(phase="experts")
            timing.mark("experts_progress_ns")
            reducer = bank.reducer() if bank is not None else None
            means = (DownInputMean(spec.count, math.intermediate, self.device)
                     if self.reply_ref is not None and unit in self.reply_ref.units else None)

            def commit(group, results):
                for output in self.outputs:
                    encoded = self.encodes[output.key] if mix is None else output.key
                    packed = {math.name(expert, part): encoding.package_tensors(tensors, output.scales)
                              for expert, (parts, _, _) in results for part, tensors in parts[encoded].items()}
                    for name, tensors in packed.items():
                        self._record(evidence, output.key, name, tensors)
                    metrics = [dict(encoding.package_record(row, output.scales), **receipts[expert])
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
                combined = reducer.finish() if reducer is not None else None
                if means is not None:
                    evidence["reply_ref"] = self.reply_ref.save(unit, means)
                if beside is not None:
                    self.carried.finish(beside)
                return combined

            capture = None if self.curve is None else functools.partial(
                self.curve.experts, unit, bank, spec, math, self.contract)
            fit = functools.partial(encoding.fit_groups, bank, spec, math, prefetcher=self.prefetcher,
                                    contract=self.contract, workers=self.workers, device=self.device,
                                    observer=mix, capture_only=capture,
                                    stored=None if self.offline is None else functools.partial(self.offline.raw, unit),
                                    receipts=receipts)
            targets = self.targets
            if mix is not None:
                # The source experts' replay needs no encode: it goes with the first read, the next boundary after it.
                journal.progress(phase="predict", groups_done=0)
                fit(predict_reads, codecs=(), commit=lambda group, results: None, reducer=reducer, means=means,
                    beside=beside, progress=lambda done: journal.progress(phase="predict", groups_done=done))
                combined, reducer = routed_sum(), None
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
                if self.offline is None:
                    if not self.beside_encode:      # written at once: the watchdog times it as replay, not as a group
                        journal.progress(phase="replay")
                    boundary = Boundary(self._boundary(unit, module, context, combined, bank, evidence), self.device,
                                        beside=self.beside_encode)
                del combined
                journal.progress(phase="experts", groups_done=0)
                with boundary if boundary is not None else contextlib.nullcontext():
                    fit(groups, codecs=targets, commit=commit, reducer=None, witness=self.witness, progress=progress,
                        original=original, stop=boundary.failed if boundary is not None else None)
                    journal.progress(phase="replay")
            else:
                fit(groups, codecs=targets, commit=commit, reducer=reducer, witness=self.witness, progress=progress,
                    original=original, means=means, beside=beside)
                journal.progress(phase="replay")
                combined, reducer = routed_sum(), None
        if boundary is None and self.offline is None:
            self._boundary(unit, module, context, combined, bank, evidence)()
            del combined
        del bank, module
        stats = self.prefetcher.stats()
        evidence["prefetch"] = {key: stats[key] for key in ("wait_seconds", "worst_wait_seconds", "bytes_copied")}
        journal.progress(phase="seal")
        self._hook("seal", unit=unit)
        if self.curve is not None:
            self.curve.seal(unit, evidence)
        journal.seal(unit, evidence)
        if self.carried is not None:
            self.carried.sealed(unit)
        if self.cache:
            self.cache.clear()
        journal.event("unit", unit=unit, prefetch=stats)
