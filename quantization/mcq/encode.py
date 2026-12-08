"""Encoding: one codebook per run from the fork's registry, core widths from one Hessian,
routed experts on slot workers with ordered commit and pipelined replay.

Worker count, group size and scheduling are orchestration: every expert is fit
from the same read-only bank and committed and reduced in ascending order, so
the packed bytes and the summed output do not depend on them.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import queue
import threading
from typing import Protocol

import torch

from . import fork

ERROR_BARS = {8: 1e-4, 6: 1e-3, 4: 1e-2}
SEED, SIGMA = 787, .025


class Codec(Protocol):
    """A codebook as the pipeline uses it. ``packed`` keys are the codebook's own tensor names."""
    name: str

    def supports(self, bits: int) -> bool: ...
    def encode(self, weight: torch.Tensor, raw: dict, bits: int, device) -> tuple[dict[str, torch.Tensor], dict]: ...
    def reconstruct(self, packed: dict[str, torch.Tensor], shape, device) -> torch.Tensor: ...


class ForkCodec:
    """Any registered EXL3 codebook (``mcg``, ``mul1``, ``fitq``) through the pinned fork.

    Nothing here names a particular codebook: the marker, the code name for a
    width and any extra tensors come from the registry entry.
    """

    def __init__(self, name, *, seed=SEED, sigma=SIGMA):
        self.name, self.seed, self.sigma = name, seed, sigma
        self.codebook = fork.codebook(name)

    def supports(self, bits):
        return bool(self.codebook.supports(bits))

    def encode(self, weight, raw, bits, device):
        packed, metrics, evidence = fork.fork_module("utils.glm5_core").quantize_projection(
            weight, raw, bits=bits, seed=self.seed, sigma=self.sigma, device=str(device), codebook=self.name)
        return packed, self._record(metrics, evidence, bits)

    def encode_many(self, items, bits, device):
        """``encode`` of several ``(weight, raw)`` pairs in one fork call, bit-identical to encoding each in
        order; a codebook with a batched quantizer (FITQ) encodes them together."""
        results = fork.fork_module("utils.glm5_core").quantize_projections(
            items, bits=bits, seed=self.seed, sigma=self.sigma, device=str(device), codebook=self.name)
        return [(packed, self._record(metrics, evidence, bits)) for packed, metrics, evidence in results]

    def _record(self, metrics, evidence, bits):
        record = dict(evidence | metrics, side=1, codebook=self.name, code=self.codebook.code(bits))
        marker = self.codebook.marker(bits)
        if marker is not None:
            record["marker"] = {marker[0].removeprefix("."): marker[1]}
        return record

    def reconstruct(self, packed, shape, device):
        restored = fork.fork_module("utils.kimi_k3_core_format").reconstruct_core_projection(
            packed, list(shape), device=str(device), dtype=torch.bfloat16, codebook=self.name)
        # A large vocabulary head can exceed 600M entries. Bound the finite-test buffer.
        valid = torch.ones((), dtype=torch.bool, device=restored.device)
        for chunk in restored.split(max(1, (8 << 20) // restored.shape[1])):
            valid.logical_and_(torch.isfinite(chunk).all())
        torch._assert_async(valid, f"nonfinite serialized {self.name} reconstruction")
        return restored


@dataclass
class ProjectionEncoding:
    packed: dict[int, dict[str, torch.Tensor]]
    metrics: dict[int, dict]
    reconstruction: torch.Tensor      # serialized reconstruction of the first width: the causal path


def _encode_width(name, weight, raw, device, codec, width, causal, evaluate):
    if not codec.supports(width):
        raise ValueError(f"codebook {codec.name} does not support K{width}")
    packed, record = codec.encode(weight, raw, width, device)
    return _checked(name, weight, packed, record, device, codec, width, causal, evaluate)


def _checked(name, weight, packed, record, device, codec, width, causal, evaluate):
    error = record["hessian_weighted_relative_error"]
    if not math.isfinite(error) or error < 0 or (width == 6 and error > ERROR_BARS[6]):
        raise ValueError(f"{name} K{width} training error outside contract: {error}")
    size = sum(value.numel() * value.element_size() for value in packed.values())
    record = dict(record, module=name, bits=width, effective_bits_per_weight=8 * size / weight.numel())
    restored = None
    if causal or evaluate is not None:
        restored = codec.reconstruct(packed, weight.shape, device)
        if evaluate is not None:
            heldout = float(evaluate(width, restored))
            if not math.isfinite(heldout) or not 0 <= heldout <= ERROR_BARS[width]:
                raise ValueError(f"{name} K{width} heldout NMSE {heldout} exceeds {ERROR_BARS[width]}")
            record.update(heldout_nmse=heldout, heldout_bar=ERROR_BARS[width])
    return packed, record, restored if causal else None


class _SlotWorker:
    """One persistent thread per slot, so the fork's thread-local CUDA stream is reused."""

    def __init__(self, slot):
        self._tasks = queue.Queue()
        threading.Thread(target=self._run, name=f"mcq-slot-{slot}", daemon=True).start()

    def _run(self):
        while True:
            function, arguments, done, box = self._tasks.get()
            try:
                box["result"] = function(*arguments)
            except BaseException as error:
                box["error"] = error
            finally:
                # Drop large owners before signalling and blocking on the next task.
                function = arguments = box = None
                done.set()

    def submit(self, function, *arguments):
        done, box = threading.Event(), {}
        self._tasks.put((function, arguments, done, box))
        return done, box


_SLOT_LOCK = threading.Lock()
_SLOTS: dict[int, _SlotWorker] = {}


def run_on_slot(slot, function, *arguments):
    with _SLOT_LOCK:
        worker = _SLOTS.get(slot) or _SLOTS.setdefault(slot, _SlotWorker(slot))
    return worker.submit(function, *arguments)


def wait_slot(handle):
    done, box = handle
    done.wait()
    if "error" in box:
        raise box["error"]
    return box.get("result")


def _two_streams(weight, widths, device):
    """Both widths at once only when the device holds two encodes; otherwise serial."""
    if device.type != "cuda" or len(widths) != 2 or weight.device.type != "cuda" or weight.shape[1] > 16384:
        return False
    outputs, inputs = weight.shape
    stored = (outputs + 127) // 128 * 128
    # Per stream: FP32 working transpose and projection/error matrix, plus four
    # FP64 input-square buffers during the Hessian congruence.
    per_stream = 2 * 4 * inputs * stored + 4 * 8 * inputs * inputs
    free, _ = torch.cuda.mem_get_info(device)
    return free >= max(16 << 30, 2 * per_stream)


def _on_stream(device, ready, function, *arguments):
    quant = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    torch.cuda.set_device(device)
    stream = quant.get_quant_stream(device)
    stream.wait_event(ready)
    with torch.inference_mode(), torch.cuda.stream(stream):
        result = function(*arguments)
    stream.synchronize()
    return result


@torch.inference_mode()
def encode_core(name, weight, raw, device, *, codec, widths=(8, 6), evaluate=None, parallel=None):
    """Encode every width from one raw Hessian; the first width is the causal reconstruction.

    Two CUDA streams when the device admits them, bit-exact with serial.
    """
    if raw.get("identity_rows", 0) != 0:
        raise ValueError("core projections cannot use expert recovery rows")
    device = torch.device(device)
    if parallel is None:
        parallel = _two_streams(weight, widths, device)
    jobs = [(name, weight, raw, device, codec, width, width == widths[0], evaluate) for width in widths]
    if parallel and len(widths) > 1:
        if device.type == "cuda":
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
            handles = [run_on_slot(slot, _on_stream, device, ready, _encode_width, *job)
                       for slot, job in enumerate(jobs)]
        else:
            handles = [run_on_slot(slot, _encode_width, *job) for slot, job in enumerate(jobs)]
        results, first = [], None
        for handle in handles:
            try:
                results.append(wait_slot(handle))
            except BaseException as error:
                first = first or error
        if first is not None:
            raise first
    else:
        results = [_encode_width(*job) for job in jobs]
    return ProjectionEncoding({width: packed for width, (packed, _, _) in zip(widths, results)},
                              {width: record for width, (_, record, _) in zip(widths, results)}, results[0][2])


def encode_expert(name, weight, raw, device, *, codec, bits=4, minimum=1024, evaluate=None):
    if raw["count"] < minimum:
        raise ValueError(f"routed expert Hessian needs at least {minimum} effective rows")
    packed, record, restored = _encode_width(name, weight, raw, torch.device(device), codec, bits, True, evaluate)
    return ProjectionEncoding({bits: packed}, {bits: record}, restored)


# Projections per batched expert encode call: orchestration, not numerics (every batch is bit-identical to
# encoding its projections one by one). Bounds the per-worker device bytes of a batch (``batch_bytes``).
ENCODE_BATCH = 8


def batch_bytes(inputs, outputs):
    """Peak device bytes one batched expert encode adds per projection: the staged FP32 working copy, the owned
    raw Hessian, its finalized form and LDL factor, and the LDLQ product cache and reconstruction."""
    return 3 * 4 * inputs * outputs + 3 * 4 * inputs * inputs


def encode_experts(items, device, *, codec, bits=4, minimum=1024):
    """``encode_expert`` of several ``(name, weight, raw)`` routed projections, in order, bit-identical to
    encoding each alone; codecs with ``encode_many`` take ``ENCODE_BATCH`` projections per call."""
    device = torch.device(device)
    if not codec.supports(bits):
        raise ValueError(f"codebook {codec.name} does not support K{bits}")
    for _, _, raw in items:
        if raw["count"] < minimum:
            raise ValueError(f"routed expert Hessian needs at least {minimum} effective rows")
    batched = getattr(codec, "encode_many", None)
    encodings = []
    for start in range(0, len(items), ENCODE_BATCH):
        chunk = items[start:start + ENCODE_BATCH]
        if batched is None or len(chunk) == 1:
            results = [codec.encode(weight, raw, bits, device) for _, weight, raw in chunk]
        else:
            results = batched([(weight, raw) for _, weight, raw in chunk], bits, device)
        for (name, weight, _), (packed, record) in zip(chunk, results):
            packed, record, restored = _checked(name, weight, packed, record, device, codec, bits, True, None)
            encodings.append(ProjectionEncoding({bits: packed}, {bits: record}, restored))
    return encodings


@dataclass
class GatherBuffers:
    """Reusable device rows for one worker: the FP32 chunk and, for a BF16 bank, its native gather."""
    gather: torch.Tensor
    native: torch.Tensor | None

    @classmethod
    def allocate(cls, spec, device):
        gather = torch.empty((spec.chunk_rows, spec.width), dtype=torch.float32, device=device)
        native = (torch.empty((spec.chunk_rows, spec.width), dtype=torch.bfloat16, device=device)
                  if spec.input_dtype == torch.bfloat16 else None)
        return cls(gather, native)


@torch.inference_mode()
def fit_expert(bank, expert, weights, *, spec, math, codec, contract, buffers, workspace, witness=False):
    """Encode one expert from its selected observations, stage by stage.

    Each stage's Hessian is captured from the serialized reconstruction of the
    stages before it. Returns (packed by part, metrics by part, Hessian witnesses).
    """
    return fit_experts(bank, [expert], {expert: weights}, spec=spec, math=math, codec=codec, contract=contract,
                       buffers=buffers, workspace=workspace, witness=witness)[expert]


@torch.inference_mode()
def fit_experts(bank, experts, weights, *, spec, math, codec, contract, buffers, workspace, witness=False):
    """``fit_expert`` of several experts, stage-major: each stage captures every expert's Hessian from its own
    serialized earlier stages, then encodes all their projections together (``encode_experts``). Every expert's
    numbers are those of fitting it alone. ``weights`` maps expert to its source weights by part.
    Returns {expert: (packed by part, metrics by part, Hessian witnesses)}."""
    from .calibrate import hessian_witness, raw_hessian
    device = bank.inputs.device
    state = {expert: ({}, {}, {}, {}) for expert in experts}          # packed, metrics, restored, witnesses
    for stage, parts in enumerate(spec.stages):
        items = []
        for expert in experts:
            if not set(parts) <= weights[expert].keys():
                raise ValueError("expert source weights differ from the declared stages")
            rows, gamma, _, identity = bank.selection(expert)
            restored, witnesses = state[expert][2], state[expert][3]
            accumulator = contract.accumulator(weights[expert][parts[0]].shape[1], device)
            offset = 0
            for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
                count = len(chunk)
                accumulator.add(math.capture(stage, chunk, restored, gamma[offset:offset + count], workspace))
                offset += count
            raw = raw_hessian(accumulator, identity_rows=identity)
            del accumulator
            if witness:
                witnesses[math.name(expert, "+".join(parts))] = hessian_witness(raw)
            items.extend((expert, part, math.name(expert, part), weights[expert][part].to(device), raw)
                         for part in parts)
            del raw
        encodings = encode_experts([(name, weight, raw) for _, _, name, weight, raw in items], device,
                                   codec=codec, bits=spec.bits, minimum=contract.min_expert_rows)
        for (expert, part, *_), result in zip(items, encodings):
            packed, metrics, restored, _ = state[expert]
            packed[part], metrics[part] = result.packed[spec.bits], result.metrics[spec.bits]
            restored[part] = result.reconstruction
        del items, encodings
    return {expert: (packed, metrics, witnesses) for expert, (packed, metrics, _, witnesses) in state.items()}


@torch.inference_mode()
def replay_expert(bank, expert, packed, shapes, *, math, codec, buffers, workspace):
    """Reconstruct the serialized expert and yield its outputs for the ordered natural-route sum."""
    rows, _ = bank.natural(expert)
    if not len(rows):
        return
    device = bank.inputs.device
    restored = {part: codec.reconstruct(tensors, shapes[part], device) for part, tensors in packed.items()}
    for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
        yield math.forward(chunk, restored, workspace)


def fit_groups(bank, spec, math, units, prefetcher, *, codec, contract, workers, commit, reducer, device,
               witness=False, progress=None):
    """Fit expert groups on ``workers`` slot threads; commit and replay them strictly in order.

    ``units`` are the read units of the groups, in order (one unit per group of
    ``spec.group_size`` experts). The dispatcher takes each lease and the worker
    releases it once its weights are on the device. ``commit(group, results)``
    returns the group's packed tensors by module name; the committer then
    replays those serialized experts into ``reducer``.
    """
    groups = [list(range(start, min(start + spec.group_size, spec.count)))
              for start in range(0, spec.count, spec.group_size)]
    if len(units) != len(groups):
        raise ValueError("the read plan has a different number of expert groups than the layer")
    workers = max(1, min(int(workers), len(groups)))
    device = torch.device(device)
    done, failure, stop = queue.Queue(), [], threading.Event()
    free_slots = queue.Queue()
    for slot in range(workers):
        free_slots.put(slot)
    contexts = [None] * workers

    def fit(slot, index, lease):
        from .calibrate import h2d_event
        try:
            if contexts[slot] is None:
                contexts[slot] = (GatherBuffers.allocate(spec, device), math.workspace(device))
            buffers, workspace = contexts[slot]
            results, native = [], {}
            for expert in groups[index]:
                # Always a copy: the leased buffer is refilled after release, also on the host.
                native[expert] = {part: value.to(device, non_blocking=True, copy=True)
                                  for part, value in math.weights(lease.tensors, expert).items()}
            lease.release(after=h2d_event(device))
            lease = None
            if stop.is_set():
                return
            shapes = {expert: {part: tuple(value.shape) for part, value in parts.items()}
                      for expert, parts in native.items()}
            fitted = fit_experts(bank, groups[index], native, spec=spec, math=math, codec=codec,
                                 contract=contract, buffers=buffers, workspace=workspace, witness=witness)
            native = None
            results = [(expert, fitted[expert], shapes[expert]) for expert in groups[index]]
            done.put((index, results))
        except BaseException as error:
            if lease is not None:
                # Copies queued before the failure may still read the leased buffer.
                lease.release(after=h2d_event(device))
            failure.append(error)
            stop.set()
            done.put(None)
        finally:
            free_slots.put(slot)

    def committer():
        buffers = workspace = None
        pending, expected = {}, 0
        try:
            while expected < len(groups):
                item = done.get()
                if item is None:
                    return
                pending[item[0]] = item[1]
                while expected in pending:
                    results = pending.pop(expected)
                    packed = commit(expected, [(expert, fitted) for expert, fitted, _ in results])
                    if buffers is None:
                        buffers, workspace = GatherBuffers.allocate(spec, device), math.workspace(device)
                    for expert, (parts, _, _), shapes in results:
                        reducer.add(expert, replay_expert(bank, expert, parts, shapes, math=math, codec=codec,
                                                          buffers=buffers, workspace=workspace))
                    del results, packed
                    expected += 1
                    if progress is not None:
                        progress(expected)
        except BaseException as error:
            failure.append(error)
            stop.set()

    thread = threading.Thread(target=committer, name="mcq-commit", daemon=True)
    thread.start()
    handles = []
    try:
        for index, unit in enumerate(units):
            slot = None
            while slot is None and not stop.is_set():
                try:
                    slot = free_slots.get(timeout=0.05)
                except queue.Empty:
                    pass
            if slot is None:
                break
            try:
                lease = prefetcher.take(unit.id)
            except BaseException:
                free_slots.put(slot)
                raise
            handles.append(run_on_slot(slot, fit, slot, index, lease))
    except BaseException as error:
        failure.append(error)
        stop.set()
    finally:
        for handle in handles:
            handle[0].wait()
        if stop.is_set():
            done.put(None)
        thread.join()
    if failure:
        raise failure[0]
