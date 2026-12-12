"""Encoding: codebooks from the fork's registry, every core width from one Hessian, routed
experts on slot workers with ordered commit and replay.

Activations are the original model's (``calibrate.ACTIVATIONS``): no encode feeds back into
calibration, so every Hessian is encoded once per codebook of the pass (``encode_projections``,
the seam for a many-projection encoder) and the routed sum is replayed from the source experts.
A group of routed experts is captured first and then encoded stage by stage, each stage of the
whole group in one ``Codec.encode_many`` call, so the fork can run its LDLQ in lockstep.

Worker count, group size and scheduling are orchestration: every expert is fit
from the same read-only bank and committed and reduced in ascending order, so
the packed bytes and the summed output do not depend on them.
"""
from __future__ import annotations

from dataclasses import dataclass
import functools
import math
import queue
import threading
from typing import Any, Protocol

import torch

from . import fork

# Held-out NMSE bars per width. They catch a broken encode; they are not quality gates: quant quality is
# the engine's fidelity verdict. K3 and K2 are about 2x the worst held-out error the Qwen4-35B-A3B pilot
# measured (#607 second pass, job #11632: K3 1.01e-2; K2 3.66-3.76e-2 across MCG, MUL1 and FITQ).
# FITQ t2p5 (2.5, #631) is about 2x the worst of the same pilot run with FITQ at 2.5 (raptor job #12162: 1.92e-2,
# layer 1 expert 174 down_proj; the other five sampled projections 4.8e-3 .. 8.7e-3).
ERROR_BARS = {8: 1e-4, 6: 1e-3, 4: 1e-2, 3: 2e-2, 2.5: 4e-2, 2: 8e-2}
SEED, SIGMA = 787, .025
EXPERT_BATCH = 32          # routed projections per batched encode: one two-part stage of a 16-expert group


class Codec(Protocol):
    """A codebook as the pipeline uses it. ``packed`` keys are the codebook's own tensor names."""
    name: str

    def supports(self, bits: int) -> bool: ...
    def encode(self, weight: torch.Tensor, raw: dict, bits: int, device) -> tuple[dict[str, torch.Tensor], dict]: ...
    def encode_many(self, items, bits: int, device) -> list[tuple[dict[str, torch.Tensor], dict]]:
        """``encode`` of each ``(weight, raw)`` pair, in order and bit-identically."""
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
        """The fork's ``quantize_projections``: bit-identical to ``encode`` in order; a codebook with a
        batched quantizer runs each chunk of same-shape projections in lockstep."""
        results = fork.fork_module("utils.glm5_core").quantize_projections(
            items, bits=bits, seed=self.seed, sigma=self.sigma, device=str(device), codebook=self.name,
            max_batch=EXPERT_BATCH)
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


def _encode_width(name, weight, raw, device, codec, width):
    if not codec.supports(width):
        raise ValueError(f"codebook {codec.name} does not support K{width}")
    packed, record = codec.encode(weight, raw, width, device)
    return _checked(name, weight, codec, width, packed, record)


def _checked(name, weight, codec, width, packed, record):
    """The training-error contract and the size record of one encoded projection."""
    error = record["hessian_weighted_relative_error"]
    if not math.isfinite(error) or error < 0 or (width == 6 and error > ERROR_BARS[6]):
        raise ValueError(f"{name} {codec.name} K{width} training error outside contract: {error}")
    size = sum(value.numel() * value.element_size() for value in packed.values())
    return packed, dict(record, module=name, bits=width, effective_bits_per_weight=8 * size / weight.numel())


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


def _two_streams(weights, device):
    """Two encodes at once only when the device holds two of the largest; otherwise serial."""
    if device.type != "cuda" or any(weight.device.type != "cuda" for weight in weights):
        return False
    widest = max(weights, key=lambda weight: weight.shape[1] * ((weight.shape[0] + 127) // 128 * 128))
    outputs, inputs = widest.shape
    if inputs > 16384:
        return False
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
def encode_projections(modules, raw, device, *, codecs, widths, parallel=None):
    """Every projection of one capture, at every width, in every codebook, from one raw Hessian.

    ``modules`` maps names to source weights that share the Hessian's input. Returns
    ``{codebook: {name: ProjectionEncoding}}``. The encodes are independent of each other, so
    on a device that admits two at once they run on two CUDA streams, bit-exact with serial.
    Called from a slot worker (routed experts), ``parallel`` must be False.
    """
    device = torch.device(device)
    jobs = [(name, weight, raw, device, codec, width)
            for codec in codecs for name, weight in modules.items() for width in widths]
    if parallel is None:
        parallel = len(jobs) > 1 and _two_streams(list(modules.values()), device)
    if parallel and len(jobs) > 1:
        if device.type == "cuda":
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
            handles = [run_on_slot(index % 2, _on_stream, device, ready, _encode_width, *job)
                       for index, job in enumerate(jobs)]
        else:
            handles = [run_on_slot(index % 2, _encode_width, *job) for index, job in enumerate(jobs)]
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
    encoded = {codec.name: {name: ProjectionEncoding({}, {}) for name in modules} for codec in codecs}
    for (name, _, _, _, codec, width), (packed, record) in zip(jobs, results, strict=True):
        encoded[codec.name][name].packed[width] = packed
        encoded[codec.name][name].metrics[width] = record
    return encoded


def encode_capture(modules, raw, device, *, codecs, widths=(8, 6), parallel=None):
    """A core capture: every width of every module and codebook from one raw Hessian."""
    if raw.get("identity_rows", 0) != 0:
        raise ValueError("core projections cannot use expert recovery rows")
    return encode_projections(modules, raw, device, codecs=codecs, widths=tuple(widths), parallel=parallel)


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


@dataclass(frozen=True)
class ExpertTarget:
    """One package's routed-expert encode: its key, codebook and width (None: the layer's)."""
    name: str
    codec: Any
    bits: int | None = None


def expert_targets(codecs):
    """Targets from codecs or targets: a bare codec encodes at the layer's width under its own name."""
    return tuple(codec if isinstance(codec, ExpertTarget) else ExpertTarget(codec.name, codec) for codec in codecs)


def _stopped(stop):
    return stop is not None and stop.is_set()


def _empty_fit(experts, targets):
    return {expert: ({target.name: {} for target in targets}, {target.name: {} for target in targets}, {})
            for expert in experts}


@torch.inference_mode()
def capture_stage(bank, experts, weights, stage, parts, *, math, contract, buffers, workspace, stop=None):
    """The raw Hessian of one stage of each expert, through the source weights of the stages before it.

    Returns ``{expert: raw}`` (FP32 ``width**2`` each), or None once ``stop`` is set (checked before
    each expert and after the last)."""
    from .calibrate import raw_hessian
    device = bank.inputs.device
    raws = {}
    for expert in experts:
        if _stopped(stop):
            return None
        if not set(parts) <= weights[expert].keys():
            raise ValueError("expert source weights differ from the declared stages")
        rows, gamma, _, identity = bank.selection(expert)
        accumulator = contract.accumulator(weights[expert][parts[0]].shape[1], device)
        offset = 0
        for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
            count = len(chunk)
            accumulator.add(math.capture(stage, chunk, weights[expert], gamma[offset:offset + count], workspace))
            offset += count
        raw = raw_hessian(accumulator, identity_rows=identity)
        del accumulator
        if raw["count"] < contract.min_expert_rows:
            raise ValueError(f"routed expert Hessian needs at least {contract.min_expert_rows} effective rows")
        raws[expert] = raw
        del raw
    return None if _stopped(stop) else raws


@torch.inference_mode()
def encode_stage(experts, weights, raws, parts, fitted, *, spec, math, targets, device, stop=None):
    """Encode one stage of a group for every target, one ``encode_many`` call per target, so same-shape
    projections reach the fork together. Fills ``fitted`` and empties ``raws``. Returns False once
    ``stop`` is set (checked before each target and after the last)."""
    jobs = [(expert, part) for expert in experts for part in parts]
    try:
        for target in targets:
            if _stopped(stop):
                return False
            bits = spec.bits if target.bits is None else target.bits
            if not target.codec.supports(bits):
                raise ValueError(f"codebook {target.codec.name} does not support K{bits}")
            encoded = target.codec.encode_many([(weights[expert][part], raws[expert]) for expert, part in jobs],
                                               bits, device)
            if len(encoded) != len(jobs):
                raise ValueError(f"codebook {target.codec.name} returned {len(encoded)} encodes for {len(jobs)}")
            for (expert, part), (packed, record) in zip(jobs, encoded):
                packed, record = _checked(math.name(expert, part), weights[expert][part], target.codec, bits,
                                          packed, record)
                fitted[expert][0][target.name][part], fitted[expert][1][target.name][part] = packed, record
            del encoded
        return not _stopped(stop)
    finally:
        raws.clear()


def _witness(math, raws, parts, fitted):
    from .calibrate import hessian_witness
    for expert, raw in raws.items():
        fitted[expert][2][math.name(expert, "+".join(parts))] = hessian_witness(raw)


@torch.inference_mode()
def fit_group(bank, experts, weights, *, spec, math, codecs, contract, buffers, workspace, witness=False, stop=None):
    """Encode a group of experts from their selected observations, for every target, stage by stage.

    ``weights`` maps each expert to its source weights by part; ``codecs`` are codecs or
    ``ExpertTarget``s (a codebook at a width other than ``spec.bits``). For each stage the group's
    Hessians are captured (once per expert) and then encoded for every target (``encode_stage``)
    and released, so at most one stage's Hessians are held: ``len(experts) * width**2 * 4`` bytes
    for the widest stage input. Returns, in expert order,
    ``[(expert, (packed by target and part, metrics by target and part, Hessian witnesses))]``,
    or None once ``stop`` is set (checked on entry, between experts, stages and targets, and before
    returning).
    """
    if _stopped(stop):
        return None
    targets = expert_targets(codecs)
    fitted = _empty_fit(experts, targets)
    for stage, parts in enumerate(spec.stages if targets else ()):
        raws = capture_stage(bank, experts, weights, stage, parts, math=math, contract=contract, buffers=buffers,
                             workspace=workspace, stop=stop)
        if raws is None:
            return None
        if witness:
            _witness(math, raws, parts, fitted)
        if not encode_stage(experts, weights, raws, parts, fitted, spec=spec, math=math, targets=targets,
                            device=bank.inputs.device, stop=stop):
            return None
    return None if _stopped(stop) else [(expert, fitted[expert]) for expert in experts]


@torch.inference_mode()
def replay_expert(bank, expert, weights, *, math, buffers, workspace):
    """The source expert's outputs on its natural rows, for the ordered routed sum."""
    rows, _ = bank.natural(expert)
    if not len(rows):
        return
    for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
        yield math.forward(chunk, weights, workspace)


def fit_groups(bank, spec, math, units, prefetcher, *, codecs, contract, workers, commit, reducer, device,
               witness=False, progress=None, stop=None):
    """Fit expert groups on ``workers`` slot threads; commit and replay them strictly in order.

    ``units`` are the read units of the groups, in order (one unit per group of
    ``spec.group_size`` experts). The dispatcher takes each lease and the worker
    releases it once its weights are on the device. ``commit(group, results)``
    receives ``[(expert, (packed, metrics, witnesses))]`` with packed and metrics by codebook;
    the committer then replays the group's source experts into ``reducer``. With no codecs
    nothing is fit and the groups are only replayed. ``stop`` (an Event, also set by any failure)
    cancels the pass: once it is set no group is dispatched, published or committed.
    """
    groups = [list(range(start, min(start + spec.group_size, spec.count)))
              for start in range(0, spec.count, spec.group_size)]
    if len(units) != len(groups):
        raise ValueError("the read plan has a different number of expert groups than the layer")
    workers = max(1, min(int(workers), len(groups)))
    device = torch.device(device)
    done, failure = queue.Queue(), []
    stop = threading.Event() if stop is None else stop
    free_slots = queue.Queue()
    for slot in range(workers):
        free_slots.put(slot)
    contexts = [None] * workers
    # Dispatched groups not yet replayed hold their source weights on the device (in ``done`` and the
    # committer's reorder buffer too); a slot frees as soon as its group's encodes are queued, so the
    # window, not the slots, bounds them: two groups per slot, released by the ordered replay.
    window = threading.Semaphore(2 * workers)

    targets = expert_targets(codecs)
    pending = [None] * workers           # each slot's last queued encode: at most one in flight
    encodes = []

    def encode(index, native, raws, parts, fitted, final, ready):
        """A slot's encode thread: one stage of a group; the group is done after its last stage."""
        try:
            run = functools.partial(encode_stage, groups[index], native, raws, parts, fitted, spec=spec, math=math,
                                    targets=targets, device=device, stop=stop)
            # On the device the encode runs on this thread's quant stream, after the capture's event.
            finished = _on_stream(device, ready, run) if device.type == "cuda" else run()
            if finished and final and not stop.is_set():
                done.put((index, [(expert, fitted[expert], native.pop(expert)) for expert in groups[index]]))
        except BaseException as error:
            failure.append(error)
            stop.set()
            done.put(None)

    def fit(slot, index, lease):
        """A slot's capture thread. Each captured stage goes to the slot's encode thread, so the next
        stage, and once this group's last stage is queued the next group's first, is captured while
        it encodes. Peak per slot: two stages' Hessians (``group_size * width**2 * 4`` bytes each, one
        encoding, one capturing) and two groups' source weights."""
        from .calibrate import h2d_event
        try:
            if contexts[slot] is None:
                contexts[slot] = (GatherBuffers.allocate(spec, device), math.workspace(device))
            buffers, workspace = contexts[slot]
            native = {}
            for expert in groups[index]:
                # Always a copy: the leased buffer is refilled after release, also on the host.
                native[expert] = {part: value.to(device, non_blocking=True, copy=True)
                                  for part, value in math.weights(lease.tensors, expert).items()}
            lease.release(after=h2d_event(device))
            lease = None
            if stop.is_set():
                return
            fitted = _empty_fit(groups[index], targets)
            if not targets:
                done.put((index, [(expert, fitted[expert], native.pop(expert)) for expert in groups[index]]))
                return
            for stage, parts in enumerate(spec.stages):
                raws = capture_stage(bank, groups[index], native, stage, parts, math=math, contract=contract,
                                     buffers=buffers, workspace=workspace, stop=stop)
                if raws is None:
                    return
                if witness:
                    _witness(math, raws, parts, fitted)
                ready = None
                if device.type == "cuda":
                    ready = torch.cuda.Event()
                    ready.record(torch.cuda.current_stream(device))
                if pending[slot] is not None:
                    pending[slot][0].wait()
                if stop.is_set():
                    return
                pending[slot] = run_on_slot(f"encode-{slot}", encode, index, native, raws, parts, fitted,
                                            stage == len(spec.stages) - 1, ready)
                encodes.append(pending[slot])
                del raws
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
                    if stop.is_set():
                        return
                    results = pending.pop(expected)
                    commit(expected, [(expert, fitted) for expert, fitted, _ in results])
                    if buffers is None:
                        buffers, workspace = GatherBuffers.allocate(spec, device), math.workspace(device)
                    for expert, _, weights in results:
                        reducer.add(expert, replay_expert(bank, expert, weights, math=math,
                                                          buffers=buffers, workspace=workspace))
                    del results
                    expected += 1
                    window.release()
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
            while not stop.is_set() and not window.acquire(timeout=0.05):
                pass
            if stop.is_set():
                break
            slot = None
            while slot is None and not stop.is_set():
                try:
                    slot = free_slots.get(timeout=0.05)
                except queue.Empty:
                    pass
            if slot is None or stop.is_set():
                break
            try:
                # Cancellation-aware: a stop set while the unit is still being staged ends the wait.
                lease = prefetcher.take(unit.id, cancel=stop)
            except BaseException:
                free_slots.put(slot)
                raise
            if lease is None or stop.is_set():
                if lease is not None:
                    lease.release()
                break
            handles.append(run_on_slot(slot, fit, slot, index, lease))
    except BaseException as error:
        failure.append(error)
        stop.set()
    finally:
        for handle in handles:
            handle[0].wait()
        for handle in list(encodes):
            handle[0].wait()
        if stop.is_set():
            done.put(None)
        thread.join()
    if failure:
        raise failure[0]
