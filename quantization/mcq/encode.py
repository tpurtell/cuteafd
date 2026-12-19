"""Encoding: codebooks from the fork's registry, every core width from one Hessian, routed
experts on slot workers with ordered commit and replay.

Activations are the original model's (``calibrate.ACTIVATIONS``): no encode feeds back into
calibration, so every Hessian is encoded once per codebook of the pass (``CoreEncodes``,
every core encode of a unit at once) and the routed sum is replayed from the source experts.
A group of routed experts is captured first and then encoded stage by stage, each stage of the
whole group in one ``Codec.encode_many`` call, so the fork can run its LDLQ in lockstep.

Worker count, group size and scheduling are orchestration: every expert is fit
from the same read-only bank and committed and reduced in ascending order, so
the packed bytes and the summed output do not depend on them.
"""
from __future__ import annotations

import collections
import contextlib
from dataclasses import dataclass
import functools
import math
import queue
import statistics
import threading
import time
from typing import Any, Protocol

import torch

from . import fork, profiles, rotation as rotating

# Held-out NMSE bars per width. They catch a broken encode; they are not quality gates: quant quality is
# the engine's fidelity verdict. K3 and K2 are about 2x the worst held-out error the Qwen4-35B-A3B pilot
# measured (#607 second pass, job #11632: K3 1.01e-2; K2 3.66-3.76e-2 across MCG, MUL1 and FITQ).
# FITQ t2p5 (2.5, #631) is about 2x the worst of the same pilot run with FITQ at 2.5 (raptor job #12162: 1.92e-2,
# layer 1 expert 174 down_proj; the other five sampled projections 4.8e-3 .. 8.7e-3). K3 is raised for GLM Flash, which reaches
# 2.1e-2: four times FITQ's 5.3e-3 at K4 there (layer 4 expert 56 down_proj, #861). 3.5 is twice the 1.1e-2
# that FITQ's error ratio of 3.5 to 4 bits on Qwen4 gives for that matrix.
ERROR_BARS = {8: 1e-4, 6: 1e-3, 4: 1e-2, 3.5: 2.2e-2, 3: 4e-2, 2.5: 4e-2, 2: 8e-2}
SEED, SIGMA = 787, .025
EXPERT_BATCH = 32          # routed projections per batched encode: one two-part stage of a 16-expert group


class Codec(Protocol):
    """A codebook as the pipeline uses it. ``packed`` keys are the codebook's own tensor names."""
    name: str

    def supports(self, bits: int) -> bool: ...
    def encode(self, weight: torch.Tensor, raw: dict, bits: int, device, *, name=None
               ) -> tuple[dict[str, torch.Tensor], dict]: ...
    def encode_many(self, items, bits: int, device, *, names=None) -> list[tuple[dict[str, torch.Tensor], dict]]:
        """``encode`` of each ``(weight, raw)`` pair (the projections ``names``), in order and bit-identically."""
    def reconstruct(self, packed: dict[str, torch.Tensor], shape, device) -> torch.Tensor: ...


# The fork's packed-result keys for the scales without the refit (``plain_scales``): ``plain.<tensor>``.
PLAIN_PREFIX = "plain."
SCALES = ("refit", "plain")


def package_tensors(tensors, scales):
    """One package's tensors from an encode. ``scales`` None: an encode without the refit, taken as it is; "refit"
    or "plain": an encode that returned both, and the package with or without the refit (same codes, its own
    scale tensors)."""
    plain = {key[len(PLAIN_PREFIX):]: value for key, value in tensors.items() if key.startswith(PLAIN_PREFIX)}
    stored = {key: value for key, value in tensors.items() if not key.startswith(PLAIN_PREFIX)}
    if (scales is None) != (not plain) or scales not in (None, *SCALES):
        raise ValueError(f"package scales {scales!r} do not match an encode with plain scales {sorted(plain)}")
    return stored | plain if scales == "plain" else stored


def package_record(record, scales):
    """One package's record from an encode: for "plain", the record an encode without the refit writes, held to the
    same training-error contract (``_checked`` saw only the refitted error)."""
    if scales != "plain":
        return record
    plain = {key: value for key, value in record.items() if key != "scale_refit"} | record["scale_refit"]["plain"]
    _check_training_error(plain["module"], plain["codebook"], plain["bits"], plain["hessian_weighted_relative_error"])
    return plain


def always_refits(codebook):
    """FITQ's encode ends with the refit of its row scales; the other codebooks refit only on ``refit_scales``."""
    return codebook == "fitq"


# FITQ's beam at every width. Twice as wide costs 70% more time at 2 and 3 bits for 0.6 to 0.7% less error. ``fitq_plain8`` has none.
FITQ_BEAM = 1024
# Thread name -> what it is encoding now, for the report of a stalled run.
open_encodes = {}
# A kernel that never ends blocks its batch for good. A batch may take this many times the usual time per matrix of its width,
# at least BATCH_SECONDS (a GLM Flash batch of 30 matrices takes about 40 s).
BATCH_FACTOR, BATCH_SECONDS = 4, 60
# The usual time is kept per kind of batch: the codebook, its refit rounds, the width and the matrices' shapes (gate and up
# against down of one expert differ several times in time per matrix), so a batch is only held to batches like it.
_open_batches = {}           # thread name -> (kind, width, matrices, monotonic start)
_batch_pace = {}             # (kind, width) -> seconds per matrix of this process's last batches of that kind
_batch_lock = threading.Lock()   # the encode workers write both, the watchdog reads them


@contextlib.contextmanager
def _open_encode(names, bits, batch=None, kind=()):
    """``batch``: the number of matrices of a batched encode, which ``overdue`` then holds to the usual time of its ``kind``."""
    thread, begun = threading.current_thread().name, time.monotonic()
    open_encodes[thread] = dict(modules=[name for name in names if name is not None], bits=bits, since=time.time())
    if batch:
        with _batch_lock:
            _open_batches[thread] = kind, bits, batch, begun
    try:
        yield
        if batch:
            with _batch_lock:
                _batch_pace.setdefault((kind, bits), collections.deque(maxlen=64)).append((time.monotonic() - begun) / batch)
    finally:
        open_encodes.pop(thread, None)
        with _batch_lock:
            _open_batches.pop(thread, None)


def overdue():
    """The open batches over their limit: thread name -> width, matrices, seconds so far and the limit. The median keeps a slow
    first batch, which also loads the kernels, from raising the limit for good. The first batch of a kind has none."""
    late = {}
    with _batch_lock:
        rows = [(thread, bits, matrices, begun, list(_batch_pace.get((kind, bits), ())))
                for thread, (kind, bits, matrices, begun) in _open_batches.items()]
    for thread, bits, matrices, begun, pace in rows:
        seconds = time.monotonic() - begun
        if pace:
            limit = max(BATCH_SECONDS, BATCH_FACTOR * matrices * statistics.median_high(pace))
            if seconds > limit:
                late[thread] = dict(bits=bits, matrices=matrices, seconds=round(seconds, 1), limit=round(limit, 1))
    return late


class ForkCodec:
    """Any registered EXL3 codebook (``mcg``, ``mul1``, ``fitq``) through the pinned fork.

    The marker, the code name for a width and any extra tensors come from the registry entry. With ``refit_scales``
    (rounds of the fork's scale refit once the codes are fixed) every encode also returns the plain scales, so that one
    encode writes the package with the refit and the one without it (``package_tensors``). FITQ always refits its row
    scales and takes no rounds (``always_refits``): it has one package. Its ``suh`` holds the input signs alone, the
    same for every routed expert of a layer. A core projection may store its own input-channel scales in ``suh``:
    ``encode_gated`` keeps them only where held-out rows show a gain (``gates_input_scales``), and never with
    ``input_scales="signs"``.

    A codebook that states its rotation (``states_rotation``: FITQ) encodes each projection at the block widths the
    pass's ``rotation`` policy gives it (``rotation.py``, by name and geometry); the others take none.
    """

    def __init__(self, name, *, seed=SEED, sigma=SIGMA, refit_scales=0, rotation=rotating.NARROW,
                 input_scales="gated"):
        self.name, self.seed, self.sigma = name, seed, sigma
        self.codebook = fork.codebook(name)
        self.gates_input_scales = self.codebook.marker_suffix == "fitq" and input_scales == "gated"
        self.options = {"refit_scales": refit_scales, "plain_scales": True} if refit_scales else {}
        if self.codebook.marker_suffix == "fitq":
            self.options["fitq_keep"] = FITQ_BEAM
        if refit_scales and always_refits(name):
            raise ValueError(f"codebook {name} always refits its scales and takes no refit_scales")
        if rotation != rotating.NARROW and not self.codebook.states_rotation:
            raise ValueError(f"codebook {name} stores no rotation record: its layout implies 128 x 128")
        self.rotation = rotation

    def supports(self, bits):
        return bool(self.codebook.supports(bits))

    def widths(self, name, weight):
        """The (input, output) rotation block widths of the projection ``name`` (native [out, in]), or None for a
        codebook whose layout implies them."""
        if not self.codebook.states_rotation:
            return None
        if name is None and self.rotation.split_inputs:
            raise ValueError("a rotation policy with split inputs needs the projection's name")
        outputs, inputs = weight.shape
        return self.rotation("" if name is None else name, inputs, (outputs + 127) // 128 * 128)

    def encode(self, weight, raw, bits, device, *, name=None, **options):
        with _open_encode([name], bits):
            packed, metrics, evidence = fork.fork_module("utils.glm5_core").quantize_projection(
                weight, raw, bits=bits, seed=self.seed, sigma=self.sigma, device=str(device), codebook=self.name,
                rotation=self.widths(name, weight), **self.options, **options)
        return packed, self._record(metrics, evidence, bits)

    def encode_gated(self, weight, raw, bits, device, rows, *, name=None):
        """One core projection with signs alone and with its own input scales, both scored on the same held-out input
        ``rows`` with exact inputs and with the engine's int8 prefill step. The scales stay only if they lower the
        exact error and do not raise the int8 one."""
        score = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq").held_out_errors
        signs, own = (self.encode(weight, raw, bits, device, name=name, **options)
                      for options in ({}, {"fitq_input_scales": True}))
        errors = [score(weight, packed, rows) for packed, _ in (signs, own)]
        packed, record = own if errors[1][0] < errors[0][0] and errors[1][1] <= errors[0][1] else signs
        record["input_scale_gate"] = dict(rows=len(rows), **{name: dict(zip(("exact", "int8"), pair))
                                                            for name, pair in zip(("signs", "own"), errors)})
        return packed, record

    def encode_many(self, items, bits, device, *, names=None):
        """The fork's ``quantize_projections``: bit-identical to ``encode`` in order; a codebook with a
        batched quantizer runs each chunk of same-shape projections in lockstep. One call takes one set of
        arguments, so its projections (``names``, aligned with ``items``) must share their rotation widths."""
        items = list(items)
        if names is not None and len(names) != len(items):
            raise ValueError(f"{len(names)} names for {len(items)} projections")
        widths = {self.widths(None if names is None else names[index], weight)
                  for index, (weight, _) in enumerate(items)}
        if len(widths) > 1:
            raise ValueError(f"one batched encode takes one rotation, not {sorted(widths)}")
        kind = (self.name, self.options.get("refit_scales", 0), tuple(sorted({tuple(weight.shape) for weight, _ in items})))
        with _open_encode(names or [], bits, batch=len(items), kind=kind):
            results = fork.fork_module("utils.glm5_core").quantize_projections(
                items, bits=bits, seed=self.seed, sigma=self.sigma, device=str(device), codebook=self.name,
                rotation=next(iter(widths), None), max_batch=EXPERT_BATCH, **self.options)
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


def gates_input_scales(codec):
    return getattr(codec, "gates_input_scales", False)


def _encode_width(name, weight, raw, device, codec, width, rows=None):
    if not codec.supports(width):
        raise ValueError(f"codebook {codec.name} does not support K{width}")
    if gates_input_scales(codec):
        if rows is None:
            raise ValueError(f"{name}: codebook {codec.name} chooses its core input scales on held-out rows")
        packed, record = codec.encode_gated(weight, raw, width, device, rows, name=name)
    else:
        packed, record = codec.encode(weight, raw, width, device, name=name)
    return _checked(name, weight, codec, width, packed, record)


def _check_training_error(name, codebook, width, error):
    if not math.isfinite(error) or error < 0 or (width == 6 and error > ERROR_BARS[6]):
        raise ValueError(f"{name} {codebook} K{width} training error outside contract: {error}")


def _checked(name, weight, codec, width, packed, record):
    """The training-error contract and the size record of one encoded projection."""
    _check_training_error(name, codec.name, width, record["hessian_weighted_relative_error"])
    size = sum(value.numel() * value.element_size() for key, value in packed.items()
               if not key.startswith(PLAIN_PREFIX))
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


def _two_streams(weights, device, reserve=0):
    """Two encodes at once only when the device holds two of the largest beside the ``reserve`` bytes the
    caller allocates meanwhile; otherwise serial."""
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
    return profiles.gpu_headroom(device) - reserve >= max(16 << 30, 2 * per_stream)


def _on_stream(device, ready, function, *arguments):
    quant = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    torch.cuda.set_device(device)
    stream = quant.get_quant_stream(device)
    stream.wait_event(ready)
    try:
        with torch.inference_mode(), torch.cuda.stream(stream):
            return function(*arguments)
    finally:
        # Also after a failure: the caller may free the arguments once this returns.
        stream.synchronize()


# Relative encode cost per weight, for scheduling only: FITQ's beam search outweighs the trellis encoders.
_COST = {"fitq": 3.0}


class CoreEncodes:
    """Every encode of a unit's core captures, started together.

    ``captures`` is ``[(modules, raw, widths, rows)]``: each capture's modules share its raw Hessian and its held-out
    input rows (None without a codec that ``gates_input_scales``). Each
    (codebook, module, width) is one encode of the source weight and that Hessian, independent of
    every other, so the schedule never changes a byte. On a device that admits two at once they run on two
    slot threads and CUDA streams from construction, largest first onto the less loaded slot, while the
    caller goes on (the routes of the unit); otherwise they run in order on the caller's thread in
    ``results``. ``results`` yields ``(modules, {codebook: {name: ProjectionEncoding}})`` per capture, in
    capture order, and raises the first failed encode in that order. Encodes running on slots must be
    waited for (``wait``, ``results`` or leaving it as a context manager) before the slots take other work.
    ``reserve`` is what the caller allocates on the device while they run.
    """

    def __init__(self, captures, device, *, codecs, parallel=None, reserve=0):
        self.device = device = torch.device(device)
        self.captures = [(modules, tuple(widths)) for modules, _, widths, _ in captures]
        self.jobs = [(index, (name, weight, raw, device, codec, width, rows))
                     for index, (modules, raw, widths, rows) in enumerate(captures)
                     for codec in codecs for name, weight in modules.items() for width in widths]
        self.codecs = tuple(codecs)
        if parallel is None:
            weights = [weight for modules, *_ in captures for weight in modules.values()]
            parallel = len(self.jobs) > 1 and _two_streams(weights, device, reserve)
        self.parallel = parallel and len(self.jobs) > 1
        self._out, self._handles, self._error = [None] * len(self.jobs), [], None
        if not self.parallel:
            return
        ready = None
        if device.type == "cuda":
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
        lanes, load = ([], []), [0.0, 0.0]
        for job in sorted(range(len(self.jobs)), key=lambda job: -self._cost(job)):
            lane = load.index(min(load))
            lanes[lane].append(job)
            load[lane] += self._cost(job)
        try:
            for slot, lane in enumerate(lanes):
                if lane:
                    self._handles.append(run_on_slot(slot, self._lane, lane, ready))
        except BaseException:
            self.wait()
            raise

    def __enter__(self):
        return self

    def __exit__(self, kind, value, traceback):
        self.wait()
        if kind is not None:
            self.jobs = self._out = None       # no result is wanted: drop the Hessians

    def _cost(self, job):
        _, (_, weight, _, _, codec, _, _) = self.jobs[job]
        return weight.numel() * _COST.get(codec.name, 1.0)

    def _lane(self, lane, ready):
        for job in lane:
            arguments = self.jobs[job][1]
            try:
                result = (_on_stream(self.device, ready, _encode_width, *arguments) if ready is not None
                          else _encode_width(*arguments))
                self._out[job] = (True, result)
            except BaseException as error:  # noqa: BLE001 - raised in capture order by results()
                self._out[job] = (False, error)

    def wait(self):
        """Wait for the slots, without raising: ``results`` reports any failure."""
        handles, self._handles = self._handles, []
        for done, box in handles:
            done.wait()
            self._error = self._error or box.get("error")

    def results(self):
        try:
            if self.parallel:
                self.wait()
                if self._error is not None:    # a slot failed outside any encode
                    raise self._error
            else:
                for job, (_, arguments) in enumerate(self.jobs):
                    self._out[job] = (True, _encode_width(*arguments))
            for ok, value in self._out:
                if not ok:
                    raise value
            encoded = [{codec.name: {name: ProjectionEncoding({}, {}) for name in modules} for codec in self.codecs}
                       for modules, _ in self.captures]
            for (index, (name, _, _, _, codec, width, _)), (_, (packed, record)) in zip(self.jobs, self._out,
                                                                                      strict=True):
                encoded[index][codec.name][name].packed[width] = packed
                encoded[index][codec.name][name].metrics[width] = record
        finally:
            self.jobs = self._out = None       # the Hessians, also when an encode failed
        for (modules, _), result in zip(self.captures, encoded, strict=True):
            yield modules, result


@torch.inference_mode()
def encode_projections(modules, raw, device, *, codecs, widths, parallel=None, rows=None):
    """Every projection of one capture, at every width, in every codebook, from one raw Hessian.

    ``modules`` maps names to source weights that share the Hessian's input. Returns
    ``{codebook: {name: ProjectionEncoding}}`` (``CoreEncodes`` of one capture: on a device that admits
    two at once, two CUDA streams, bit-exact with serial).
    """
    return next(CoreEncodes([(modules, raw, widths, rows)], device, codecs=codecs, parallel=parallel).results())[1]


def encode_capture(modules, raw, device, *, codecs, widths=(8, 6), parallel=None, rows=None):
    """A core capture: every width of every module and codebook from one raw Hessian."""
    if raw.get("identity_rows", 0) != 0:
        raise ValueError("core projections cannot use expert recovery rows")
    return encode_projections(modules, raw, device, codecs=codecs, widths=tuple(widths), parallel=parallel, rows=rows)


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
    """One package's routed-expert encode: its key, codebook and width (None: the layer's). ``widths`` gives every module
    its own instead (``allocate``)."""
    name: str
    codec: Any
    bits: int | None = None
    widths: Any = None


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
        accumulator = contract.accumulator(weights[expert][parts[0]].shape[1], device, defer_status=True)
        offset = 0
        try:
            for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
                count = len(chunk)
                accumulator.add(math.capture(stage, chunk, weights[expert], gamma[offset:offset + count], workspace))
                offset += count
            # On the device a bad chunk shows here. Nobody has seen anything of this Hessian yet.
            raw = raw_hessian(accumulator, identity_rows=identity)
        except ValueError as error:
            raise ValueError(f"the Hessian of {math.name(expert, parts[0])}: {error}") from error
        del accumulator
        if raw["count"] < contract.min_expert_rows:
            raise ValueError(f"routed expert Hessian needs at least {contract.min_expert_rows} effective rows")
        raws[expert] = raw
        del raw
    return None if _stopped(stop) else raws


@torch.inference_mode()
def encode_stage(experts, weights, raws, parts, fitted, *, spec, math, targets, device, stop=None):
    """Encode one stage of a group for every target, one ``encode_many`` call per codebook and width, so same-shape
    projections reach the fork together and targets that give a matrix the same width share its encode. Fills ``fitted`` and
    empties ``raws``. Returns False once ``stop`` is set (checked before each call and after the last)."""
    jobs = [(expert, part) for expert in experts for part in parts]
    try:
        codecs, batches = {target.codec.name: target.codec for target in targets}, {}
        for expert, part in jobs:
            for target in targets:
                bits = (spec.bits if target.bits is None else target.bits) if target.widths is None else \
                    target.widths[math.name(expert, part)]
                batches.setdefault((target.codec.name, bits), {}).setdefault((expert, part), []).append(target.name)
                fitted[expert][0][target.name][part] = fitted[expert][1][target.name][part] = None      # stage order
        order = list(codecs)
        for (codebook, bits), batch in sorted(batches.items(), key=lambda row: (order.index(row[0][0]), row[0][1])):
            if _stopped(stop):
                return False
            codec = codecs[codebook]
            if not codec.supports(bits):
                raise ValueError(f"codebook {codebook} does not support K{bits}")
            encoded = codec.encode_many([(weights[expert][part], raws[expert]) for expert, part in batch],
                                        bits, device, names=[math.name(expert, part) for expert, part in batch])
            if len(encoded) != len(batch):
                raise ValueError(f"codebook {codebook} returned {len(encoded)} encodes for {len(batch)}")
            for ((expert, part), names), (packed, record) in zip(batch.items(), encoded):
                packed, record = _checked(math.name(expert, part), weights[expert][part], codec, bits, packed, record)
                for name in names:
                    fitted[expert][0][name][part], fitted[expert][1][name][part] = packed, record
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
def replay_expert(bank, expert, weights, *, math, buffers, workspace, means=None):
    """The source expert's outputs on its natural rows, for the ordered routed sum. ``means`` (a
    ``calibrate.DownInputMean``) takes the down_proj input of the calibration rows, which lead the natural ones."""
    rows, _ = bank.natural(expert)
    if not len(rows):
        return
    left = bank.calibrated[expert]
    for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
        activation = math.down_input(chunk, weights, workspace)
        if means is not None and left > 0:
            means.add(expert, activation[:left])
            left -= len(activation)
        yield math.down(activation, weights, workspace)


def group_bytes(width, intermediate, *, workers, group_size, chunk_rows):
    """Device bytes of ``fit_groups`` on ``workers`` slots by owner, for an adapter's ``working_set``: BF16 experts of
    three parts, the batched encode. Per slot two groups' source weights, two stages' Hessians (one encoding, one
    capturing) and one lockstep encode: at most 16 matrices' rotated weight, reconstruction and product cache, Hessian and
    factor. The committer's replay has gather buffers of its own."""
    chunk = chunk_rows * (width * (4 + 2 + 2 + 2) + intermediate * (4 + 2 + 2 + 4))
    batch = 16 * (3 * 4 * width * intermediate + 2 * 4 * width * width)
    return dict(weights=2 * workers * group_size * 3 * width * intermediate * 2,
                hessians=2 * workers * group_size * width * width * 4,
                workspace=(workers + 1) * chunk + workers * batch)


def fit_groups(bank, spec, math, units, prefetcher, *, codecs, contract, workers, commit, reducer, device,
               witness=False, progress=None, stop=None, original=None, means=None, beside=None, observer=None):
    """Fit expert groups on ``workers`` slot threads; commit and replay them strictly in order.

    ``units`` are the read units of the groups, in order (one unit per group of
    ``spec.group_size`` experts). The dispatcher takes each lease and the worker
    releases it once its weights are on the device. For a group marked ``keep_original``,
    ``original(lease)`` writes its native bytes before dispatch. ``commit(group, results)``
    receives ``[(expert, (packed, metrics, witnesses))]`` with packed and metrics by codebook;
    the committer then replays the group's source experts into ``reducer`` and, when given, ``means``
    (``replay_expert``), and each expert once more for ``beside`` (a ``heldout.SourceForward``), whose rows never
    share a chunk with the bank's. With no codecs nothing is fit and the groups are only replayed (``reducer`` None:
    not even that). ``stop`` (an Event, also set by any failure)
    cancels the pass: once it is set no group is dispatched, published or committed.
    ``observer`` (``predict.Mix``) sees every Hessian built here before its encode, and hands back those it kept from an
    earlier call; with no codecs the Hessians are built for it alone.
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

    def capture(index, stage, native, buffers, workspace):
        """One stage's Hessians of a group, for an observer those it kept first; None once ``stop`` is set."""
        experts, parts = groups[index], spec.stages[stage]
        kept = {} if observer is None else observer.take(experts, stage)
        raws = capture_stage(bank, [expert for expert in experts if expert not in kept], native, stage, parts, math=math,
                             contract=contract, buffers=buffers, workspace=workspace, stop=stop)
        if raws is None:
            return None
        if observer is not None:
            for expert, raw in raws.items():
                observer.seen(expert, stage, {part: math.name(expert, part) for part in parts}, native[expert], raw,
                              uses=bank.selection(expert)[2], last=stage == len(spec.stages) - 1)
        return raws | kept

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
                for stage in range(0 if observer is None else len(spec.stages)):
                    if capture(index, stage, native, buffers, workspace) is None:
                        return
                done.put((index, [(expert, fitted[expert], native.pop(expert)) for expert in groups[index]]))
                return
            for stage, parts in enumerate(spec.stages):
                raws = capture(index, stage, native, buffers, workspace)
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
                    for expert, _, weights in results if reducer is not None else ():
                        reducer.add(expert, replay_expert(bank, expert, weights, math=math,
                                                          buffers=buffers, workspace=workspace, means=means))
                        if beside is not None:
                            beside.expert(expert, weights, math=math, buffers=buffers, workspace=workspace)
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
            # Keep per-expert drafter sources in dispatch order, before a worker can release
            # the lease. Packed writes on the committer use separate files.
            if original is not None and unit.keep_original:
                try:
                    original(lease)
                except BaseException:
                    lease.release()
                    raise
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
