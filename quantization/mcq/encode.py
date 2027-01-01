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

import numpy
import torch

from . import fork, profiles

# Held-out NMSE bars per width. They catch a broken encode; they are not quality gates: quant quality is
# the engine's fidelity verdict. K3 and K2 are about 2x the worst held-out error the Qwen4-35B-A3B pilot
# measured (#607 second pass, job #11632: K3 1.01e-2; K2 3.66-3.76e-2 across MCG, MUL1 and FITQ).
# FITQ's 2.5 (#631) is about 2x the worst of the same pilot run with FITQ at 2.5 (raptor job #12162: 1.92e-2,
# layer 1 expert 174 down_proj; the other five sampled projections 4.8e-3 .. 8.7e-3). K3 is raised for GLM Flash, which reaches
# 2.1e-2: four times FITQ's 5.3e-3 at K4 there (layer 4 expert 56 down_proj, #861). 3.5 is twice the 1.1e-2
# that FITQ's error ratio of 3.5 to 4 bits on Qwen4 gives for that matrix.
# The codes below 2 bits (#1058) take the 2-bit bar scaled by their measured distortion over fq2's
# (``fitq2_distortion.json``), rounded up: no held-out error of theirs had been measured.
ERROR_BARS = {8: 1e-4, 6: 1e-3, 5.5: 1e-2, 5: 1e-2, 4.5: 1e-2, 4: 1e-2, 3.5: 2.2e-2, 3: 4e-2, 2.5: 4e-2, 2: 8e-2,
              1.75: .12, 1.5: .16, 1.25: .23, 1: .33, .75: .44, .5: .62}
# 4.5, 5 and 5.5 (#921): no bar of their own was set; they take the 4-bit bar, which a wider code must also meet.
SEED, SIGMA = 787, .025
EXPERT_BATCH = 32          # routed projections per batched encode: one two-part stage of a 16-expert group


class Codec(Protocol):
    """A codebook as the pipeline uses it. ``packed`` keys are the codebook's own tensor names."""
    name: str

    def supports(self, bits: int | float) -> bool: ...
    def encode(self, weight: torch.Tensor, raw: dict, bits: int | float, device, *, name=None
               ) -> tuple[dict[str, torch.Tensor], dict]: ...
    def encode_many(self, items, bits: int | float, device, *, names=None) -> list[tuple[dict[str, torch.Tensor], dict]]:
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


# FITQ's beam at every width. Twice as wide costs 70% more time at 2 and 3 bits for 0.6 to 0.7% less error. ``fitq_plain8`` has none.
FITQ_BEAM = 1024
# Thread name -> what it is encoding now, for the report of a stalled run.
_open_encodes = {}
# A kernel that never ends blocks its batch for good. A batch may take this many times the usual time per matrix of its width,
# at least BATCH_SECONDS (a GLM Flash batch of 30 matrices takes about 40 s).
BATCH_FACTOR, BATCH_SECONDS = 4, 60
# The usual time is kept per kind of batch: the codebook, its refit rounds, the width and the matrices' shapes (gate and up
# against down of one expert differ several times in time per matrix), so a batch is only held to batches like it.
_open_batches = {}           # thread name -> (kind, width, matrices, monotonic start)
_batch_pace = {}             # (kind, width) -> seconds per matrix of this process's last batches of that kind
_batch_lock = threading.Lock()   # guards all three maps shared by workers and the watchdog


def snapshot_encodes():
    """Workers replace entire entries, so the watchdog can report a shallow copy after releasing the lock."""
    with _batch_lock:
        return dict(_open_encodes)


@contextlib.contextmanager
def _open_encode(names, bits, batch=None, kind=()):
    """``batch``: the number of matrices of a batched encode, which ``overdue`` then holds to the usual time of its ``kind``."""
    thread, begun = threading.current_thread().name, time.monotonic()
    entry = dict(modules=[name for name in names if name is not None], bits=bits, since=time.time())
    with _batch_lock:
        _open_encodes[thread] = entry
        if batch:
            _open_batches[thread] = kind, bits, batch, begun
    try:
        yield
        if batch:
            with _batch_lock:
                _batch_pace.setdefault((kind, bits), collections.deque(maxlen=64)).append((time.monotonic() - begun) / batch)
    finally:
        with _batch_lock:
            _open_encodes.pop(thread, None)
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
    """MCG and MUL1 through the pinned fork. Refits share one encode with the plain package."""

    def __init__(self, name, *, seed=SEED, sigma=SIGMA, refit_scales=0):
        if name == "fitq":
            raise ValueError("FITQ 2.0 uses Fitq2Codec")
        self.name, self.seed, self.sigma = name, seed, sigma
        self.codebook = fork.codebook(name)
        self.options = {"refit_scales": refit_scales, "plain_scales": True} if refit_scales else {}

    def supports(self, bits):
        return bool(self.codebook.supports(bits))

    def widths(self, name, weight):
        """The fork infers the EXL3 rotation from its codebook."""
        return None

    def encode(self, weight, raw, bits, device, *, name=None):
        with _open_encode([name], bits):
            packed, metrics, evidence = fork.fork_module("utils.glm5_core").quantize_projection(
                weight, raw, bits=bits, seed=self.seed, sigma=self.sigma, device=str(device), codebook=self.name,
                rotation=None, **self.options)
        return packed, self._record(metrics, evidence, bits)

    def encode_many(self, items, bits, device, *, names=None):
        """The fork's ``quantize_projections``: bit-identical to ``encode`` in order; a codebook with a
        batched quantizer runs each chunk of same-shape projections in lockstep."""
        items = list(items)
        if names is not None and len(names) != len(items):
            raise ValueError(f"{len(names)} names for {len(items)} projections")
        kind = (self.name, self.options.get("refit_scales", 0), tuple(sorted({tuple(weight.shape) for weight, _ in items})))
        with _open_encode(names or [], bits, batch=len(items), kind=kind):
            results = fork.fork_module("utils.glm5_core").quantize_projections(
                items, bits=bits, seed=self.seed, sigma=self.sigma, device=str(device), codebook=self.name,
                rotation=None, max_batch=EXPERT_BATCH, **self.options)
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


class Fitq2Codec:
    """The FITQ 2.0 codebook (``fitq2``, #1030) through the pinned fork's 2.0 encoder (C2 #1035): every matrix at 128 x 128
    rotations, the row scales always refit, beam ``FITQ_BEAM``. ``packed`` holds the fork's ``LinearRecord`` as tensors
    (``streams`` or ``q``, ``s_row``, ``sign_in``, ``out_signs`` as int32 bit views of their uint32 words, and
    ``dead_outputs`` when there are any), so the pass shares and records it like any encode; ``fitq2.Writer`` reads it back.

    Input signs come from the matrix's sign group (``L<l>.in.<stack>.k<K>``, ``bind``): every matrix of a group draws the
    same vector from the group's name, so an encode depends on no package and serves every package that takes its code.
    ``codebook`` is the fork's FITQ registry entry, for ``predict``, which prepares a matrix as that codebook does."""

    name = "fitq2"
    fork_codebook = "fitq"

    def __init__(self, *, seed=SEED, sigma=SIGMA):
        from . import fitq2
        self.seed, self.sigma = seed, sigma
        self.codebook = fork.codebook(self.fork_codebook)
        self.options = {"fitq_keep": FITQ_BEAM}
        self._widths = {**{row["bits"]: name for name, row in fitq2.CODES.items()},
                        fitq2.CORE_CODES["plain8"]: "plain8"}
        self._groups = {}

    def bind(self, plans):
        """The sign group of every planned matrix, by module name; every package's plan must agree."""
        groups = {}
        for plan in plans:
            for record, group in plan.sign_of.items():
                if groups.setdefault(record.removesuffix(".weight"), group) != group:
                    raise ValueError(f"{record}: the packages of one pass put it in different sign groups")
        self._groups = groups

    def supports(self, bits):
        """Any FITQ 2.0 code: the trellis codes and ``plain8``, which only a core takes (``core_code``)."""
        return bits in self._widths

    def supports_expert(self, bits):
        """A routed expert's width: the trellis codes only (``allocate.Ladder``, ``fitq2.code_for_width``)."""
        return bits in self._widths and self._widths[bits] != "plain8"

    def code(self, bits):
        if bits not in self._widths:
            raise ValueError(f"FITQ 2.0 has no code at {bits} bits: {sorted(self._widths)}")
        return self._widths[bits]

    def widths(self, name, weight):
        from .fitq2 import ROTATION
        return (ROTATION, ROTATION)

    def _spec(self, weight, raw, bits, name):
        # A matrix outside the bound plans (the layer probe's, beyond a pilot) writes nothing: its own name serves.
        return dict(weight=weight, H_data=raw, code=self.code(bits), seed=self.seed, sigma_reg=self.sigma,
                    keep=FITQ_BEAM, sign_in_key=self._groups.get(name, name))

    def _result(self, name, raw, bits, record, metrics):
        """``(packed, record)`` of one encode, held to the same calibrated contract as every other codebook's."""
        if (metrics.get("quantizer_path") != "hessian_ldlq" or metrics.get("hessian_metric_status") != "ok"
                or metrics.get("hessian_sample_count") != raw["count"]
                or metrics.get("hessian_transform_compute_dtype") != "torch.float64"):
            raise ValueError(f"{name}: the FITQ 2.0 encode did not use calibrated FP64-congruence LDLQ")
        error = metrics.get("hessian_weighted_relative_error")
        if isinstance(error, bool) or not isinstance(error, (int, float)):
            raise ValueError(f"{name}: the FITQ 2.0 encode reports no relative error")
        if record.code != self.code(bits):
            raise ValueError(f"{name}: the fork encoded {record.code}, not {self.code(bits)}")

        def words(value):
            return torch.from_numpy(numpy.ascontiguousarray(value, dtype="<u4").view(numpy.int32).copy())

        packed = dict(s_row=torch.from_numpy(numpy.ascontiguousarray(record.s_row, dtype="<f4").copy()),
                      sign_in=words(record.sign_in), out_signs=words(record.out_signs))
        if record.code == "plain8":
            packed["q"] = torch.from_numpy(numpy.ascontiguousarray(record.q, dtype=numpy.uint8).copy())
        else:
            packed["streams"] = words(record.streams)
        if record.dead_outputs:
            packed["dead_outputs"] = torch.tensor(record.dead_outputs, dtype=torch.int64)
        metrics = {key: value for key, value in metrics.items() if key != "reconstruction"}
        return packed, dict(metrics, side=1, codebook=self.name, code=record.code, effort=record.effort,
                            hessian_rows=raw["count"], identity_rows=raw.get("identity_rows", 0))

    def encode(self, weight, raw, bits, device, *, name=None):
        encoder = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq2")
        with _open_encode([name], bits):
            spec = self._spec(weight, raw, bits, name)
            record, metrics = encoder.encode_projection(spec.pop("weight"), spec.pop("H_data"), spec.pop("code"),
                                                        device=str(device), **spec)
        return self._result(name, raw, bits, record, metrics)

    def encode_many(self, items, bits, device, *, names=None):
        """The fork's ``encode_projections``: bit-identical to ``encode`` in order, same-shape projections in lockstep."""
        items = list(items)
        names = [None] * len(items) if names is None else list(names)
        if len(names) != len(items):
            raise ValueError(f"{len(names)} names for {len(items)} projections")
        encoder = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq2")
        kind = (self.name, 0, tuple(sorted({tuple(weight.shape) for weight, _ in items})))
        with _open_encode(names, bits, batch=len(items), kind=kind):
            results = encoder.encode_projections([self._spec(weight, raw, bits, name)
                                                  for (weight, raw), name in zip(items, names)],
                                                 device=str(device), max_batch=EXPERT_BATCH)
        if len(results) != len(items):
            raise ValueError(f"the FITQ 2.0 encoder returned {len(results)} encodes for {len(items)}")
        return [self._result(name, raw, bits, record, metrics)
                for (_, raw), name, (record, metrics) in zip(items, names, results)]

    def reconstruct(self, packed, shape, device):
        raise ValueError("a FITQ 2.0 matrix is read back from its package (verify.heldout_fitq2)")


@dataclass
class ProjectionEncoding:
    packed: dict[int | float, dict[str, torch.Tensor]]
    metrics: dict[int | float, dict]


def _encode_width(name, weight, raw, device, codec, width, max_error=None):
    if not codec.supports(width):
        raise ValueError(f"codebook {codec.name} does not support K{width}")
    packed, record = codec.encode(weight, raw, width, device, name=name)
    return _checked(name, weight, codec, width, packed, record, max_error=max_error)


def _check_training_error(name, codebook, width, error, *, max_error=None):
    if not math.isfinite(error) or error < 0:
        raise ValueError(f"{name} {codebook} K{width} training error outside contract: {error}")
    if isinstance(max_error, dict):
        if width not in max_error:
            raise ValueError(f"{name} {codebook} K{width} has no configured training error bar")
        limit = max_error[width]
    else:
        limit = ERROR_BARS[6] if (max_error is None and width == 6) else max_error
    if limit is not None and error > limit:
        raise ValueError(f"{name} {codebook} K{width} training error outside contract: {error}")


def _checked(name, weight, codec, width, packed, record, *, max_error=None):
    """The training-error contract and the size record of one encoded projection."""
    _check_training_error(name, codec.name, width, record["hessian_weighted_relative_error"], max_error=max_error)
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


def _capture_widths(modules, widths):
    """Normalize a capture's width spec (shared tuple or per-module dict) into ``{name: tuple_of_widths}``."""
    if isinstance(widths, dict):
        return {name: tuple(widths[name]) for name in modules}
    shared = tuple(widths)
    return {name: shared for name in modules}


class CoreEncodes:
    """Every encode of a unit's core captures, started together.

    ``captures`` is ``[(modules, raw, widths)]``: each capture's modules share its raw Hessian; ``widths`` is a
    sequence of widths shared by every module in the capture or a ``{module_name: widths}`` mapping. Each
    (codebook, module, width) is one encode of the source weight and that Hessian, independent of
    every other, so the schedule never changes a byte. On a device that admits two at once they run on two
    slot threads and CUDA streams from construction, largest first onto the less loaded slot, while the
    caller goes on (the routes of the unit); otherwise they run in order on the caller's thread in
    ``results``. ``results`` yields ``(modules, {codebook: {name: ProjectionEncoding}})`` per capture, in
    capture order, and raises the first failed encode in that order. Encodes running on slots must be
    waited for (``wait``, ``results`` or leaving it as a context manager) before the slots take other work.
    ``reserve`` is what the caller allocates on the device while they run. ``max_error`` overrides the
    training-error ceiling (a scalar or ``{width: limit}`` mapping, e.g. for weight-only vision projections).
    """

    def __init__(self, captures, device, *, codecs, parallel=None, reserve=0, max_error=None):
        self.device = device = torch.device(device)
        normalized = [(modules, raw, _capture_widths(modules, widths)) for modules, raw, widths in captures]
        self.captures = [(modules, widths) for modules, _, widths in normalized]
        self.jobs = [(index, (name, weight, raw, device, codec, width, max_error))
                     for index, (modules, raw, widths) in enumerate(normalized)
                     for codec in codecs for name, weight in modules.items() for width in widths[name]]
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
        _, (_, weight, _, _, _, _, _) = self.jobs[job]
        return weight.numel()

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
def encode_projections(modules, raw, device, *, codecs, widths, parallel=None):
    """Every projection of one capture, at every width, in every codebook, from one raw Hessian.

    ``modules`` maps names to source weights that share the Hessian's input. Returns
    ``{codebook: {name: ProjectionEncoding}}`` (``CoreEncodes`` of one capture: on a device that admits
    two at once, two CUDA streams, bit-exact with serial).
    """
    return next(CoreEncodes([(modules, raw, widths)], device, codecs=codecs, parallel=parallel).results())[1]


def encode_capture(modules, raw, device, *, codecs, widths=(8, 6), parallel=None):
    """A core capture: every width of every module and codebook from one raw Hessian."""
    if raw.get("identity_rows", 0) != 0:
        raise ValueError("core projections cannot use expert recovery rows")
    return encode_projections(modules, raw, device, codecs=codecs, widths=tuple(widths), parallel=parallel)


@dataclass
class GatherBuffers:
    """Reusable device rows for one worker: the FP32 chunk, its BF16 native gather, and unit weights for
    unweighted stage-1 prior capture."""
    gather: torch.Tensor
    native: torch.Tensor | None
    ones: torch.Tensor | None = None

    @classmethod
    def allocate(cls, spec, device):
        gather = torch.empty((spec.chunk_rows, spec.width), dtype=torch.float32, device=device)
        native = (torch.empty((spec.chunk_rows, spec.width), dtype=torch.bfloat16, device=device)
                  if spec.input_dtype == torch.bfloat16 else None)
        ones = torch.ones((spec.chunk_rows,), dtype=torch.float32, device=device)
        return cls(gather, native, ones)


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


def expert_rows(bank, rows, gamma, weights, stage, *, math, buffers, workspace):
    """Borrow each routed observation chunk until the next gather. ``gamma=None`` uses unit weights (unweighted)."""
    if gamma is None:
        ones = (buffers.ones if buffers.ones is not None
                else torch.ones((len(buffers.gather),), dtype=torch.float32, device=bank.inputs.device))
        for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
            yield math.capture(stage, chunk, weights, ones[:len(chunk)], workspace)
        return
    offset = 0
    for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
        count = len(chunk)
        yield math.capture(stage, chunk, weights, gamma[offset:offset + count], workspace)
        offset += count


def expert_sum(bank, rows, gamma, weights, stage, width, *, math, contract, buffers, workspace):
    """Accumulate routed observations before any identity recovery, including an empty selection."""
    accumulator = contract.accumulator(width, bank.inputs.device, defer_status=True)
    for chunk in expert_rows(bank, rows, gamma, weights, stage, math=math, buffers=buffers, workspace=workspace):
        accumulator.add(chunk)
    return accumulator


@torch.inference_mode()
def capture_stage(bank, experts, weights, stage, parts, *, math, contract, buffers, workspace,
                  stop=None, shared_prior=None, prior_indices=None):
    """The raw Hessian of one stage of each expert, through the source weights of the stages before it.

    Every routed expert on every stage combines its native linear ``g``-weighted observations
    ``H_nat = sum_t g_t x_t x_t^T`` (accumulated from ``sqrt(g_t) * x_t``, with ``w_nat = sum_t g_t``)
    with a smooth unweighted global prior ``H_prior`` via ``combine_expert_hessians`` (zero cutoff cliff):
    - Stage 0 (``gate_proj``/``up_proj``/``w1``, width ``D``): uses the shared read-only layer-level
      exact global input covariance ``H_all = X_all^T X_all`` (``prior_count = N``), never mutating it.
    - Stage 1 (``down_proj``/``w2``, width ``d_ff``): accumulates unweighted ``H_prior = Z^T Z`` over
      ``s = min(N, expert_prior_samples)`` deterministically strided corpus-uniform rows in bounded chunks.

    Returns ``{expert: raw}`` (FP32 ``width**2`` each), or None once ``stop`` is set (checked before
    each expert and after the last)."""
    from .calibrate import (combine_expert_hessians, global_input_hessian, prior_rows, prior_samples,
                            uniform_prior_indices)
    raws = {}
    stage0_prior = None
    if stage == 0:
        if shared_prior is None:
            stage0_prior = global_input_hessian(bank.inputs, contract=contract)
            h_stage0, stage0_count = stage0_prior
        else:
            h_stage0, stage0_count = shared_prior
            if (h_stage0.shape != (bank.inputs.shape[1], bank.inputs.shape[1])
                    or h_stage0.dtype != torch.float32 or stage0_count != len(bank.inputs)):
                raise ValueError("shared stage-0 global input Hessian differs from the bank geometry")
    else:
        if prior_indices is None:
            prior_indices = uniform_prior_indices(len(bank.inputs), prior_samples(contract), bank.inputs.device)
        stage1_count = len(prior_indices)
    try:
        for expert in experts:
            if _stopped(stop):
                return None
            if not set(parts) <= weights[expert].keys():
                raise ValueError("expert source weights differ from the declared stages")
            nat_rows, nat_gamma = bank.natural(expert)
            width = weights[expert][parts[0]].shape[1]
            alpha = prior_rows(contract, width)
            try:
                n = len(nat_rows)
                h_nat, w_nat = None, 0.0
                if n:
                    acc_nat = expert_sum(bank, nat_rows, nat_gamma, weights[expert], stage, width,
                                         math=math, contract=contract, buffers=buffers, workspace=workspace)
                    h_nat = acc_nat.snapshot()
                    del acc_nat
                    w_nat = float(nat_gamma.sum(dtype=torch.float64).item())
                if stage == 0:
                    h_prior, prior_count = h_stage0, stage0_count
                else:
                    acc_prior = expert_sum(bank, prior_indices, None, weights[expert], stage, width,
                                           math=math, contract=contract, buffers=buffers, workspace=workspace)
                    h_prior, prior_count = acc_prior.snapshot(), stage1_count
                    del acc_prior
                prior_weight = min(alpha, prior_count)
                identity = max(0, alpha - prior_count)
                raw = combine_expert_hessians(
                    h_nat, n, h_prior, prior_count, width=width, device=bank.inputs.device,
                    prior_weight_rows=prior_weight, weighted=True, w_nat=w_nat,
                    identity_rows=identity, in_place=True, mutate_prior=(stage > 0))
                del h_nat
                if stage > 0:
                    del h_prior
            except ValueError as error:
                raise ValueError(f"the Hessian of {math.name(expert, parts[0])}: {error}") from error
            if raw["count"] < alpha:
                raise ValueError(f"routed expert Hessian needs at least {alpha} effective rows")
            raws[expert] = raw
            del raw
    finally:
        del stage0_prior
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
    Hessians are captured (once per expert, sharing one read-only ``H_all`` across stage 0 and freeing
    it before stage 1) and then encoded for every target (``encode_stage``) and released, so at most
    one stage's Hessians are held: ``len(experts) * width**2 * 4`` bytes for the widest stage input.
    Returns, in expert order,
    ``[(expert, (packed by target and part, metrics by target and part, Hessian witnesses))]``,
    or None once ``stop`` is set (checked on entry, between experts, stages and targets, and before
    returning).
    """
    from .calibrate import global_input_hessian, prior_samples, uniform_prior_indices
    if _stopped(stop):
        return None
    targets = expert_targets(codecs)
    fitted = _empty_fit(experts, targets)
    shared_prior = None
    prior_indices = None
    try:
        for stage, parts in enumerate(spec.stages if targets else ()):
            if stage == 0:
                shared_prior = global_input_hessian(bank.inputs, contract=contract)
            elif prior_indices is None:
                prior_indices = uniform_prior_indices(len(bank.inputs), prior_samples(contract), bank.inputs.device)
            raws = capture_stage(bank, experts, weights, stage, parts, math=math, contract=contract, buffers=buffers,
                                 workspace=workspace, stop=stop,
                                 shared_prior=shared_prior if stage == 0 else None,
                                 prior_indices=prior_indices if stage > 0 else None)
            if stage == 0:
                shared_prior = None
            if raws is None:
                return None
            if witness:
                _witness(math, raws, parts, fitted)
            if not encode_stage(experts, weights, raws, parts, fitted, spec=spec, math=math, targets=targets,
                                device=bank.inputs.device, stop=stop):
                return None
    finally:
        shared_prior = None
        prior_indices = None
    return None if _stopped(stop) else [(expert, fitted[expert]) for expert in experts]


@torch.inference_mode()
def replay_expert(bank, expert, weights, *, math, buffers, workspace, means=None, row_slice=None):
    """The source expert's outputs on its natural rows, for the ordered routed sum. ``means`` (a
    ``calibrate.DownInputMean``) takes the down_proj input of those rows.

    When ``row_slice = (start, stop)`` is given (and ``means`` is None), chunks whose sorted natural row
    indices fall completely outside ``[start, stop)`` are skipped as ``(None, count)`` markers without GEMMs;
    every overlapping chunk runs at its exact full ``chunk_rows`` width so BF16 matmul rounding stays
    bit-identical to unsplit replay."""
    rows, _ = bank.natural(expert)
    if not len(rows):
        return
    if row_slice is None or means is not None:
        for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
            activation = math.down_input(chunk, weights, workspace)
            if means is not None:
                means.add(expert, activation)
            yield math.down(activation, weights, workspace)
        return
    row_start, row_stop = row_slice
    lo_idx = int(torch.searchsorted(rows, row_start, side="left").item())
    hi_idx = int(torch.searchsorted(rows, row_stop, side="left").item())
    chunk_size = len(buffers.gather)
    gather = buffers.native if bank.inputs.dtype == torch.bfloat16 else buffers.gather
    offset = 0
    for indices in rows.split(chunk_size):
        count = len(indices)
        end = offset + count
        if end <= lo_idx or offset >= hi_idx:
            yield (None, count)
        else:
            source = gather[:count]
            torch.index_select(bank.inputs, 0, indices, out=source)
            chunk = buffers.gather[:count]
            if gather is not buffers.gather:
                chunk.copy_(source)
            activation = math.down_input(chunk, weights, workspace)
            yield math.down(activation, weights, workspace)
        offset = end


def batch_bytes(width, intermediate, matrices):
    """Device bytes of one batched encode of ``matrices`` expert projections: each one's rotated weight, reconstruction and
    product cache, Hessian and factor."""
    return matrices * (3 * 4 * width * intermediate + 2 * 4 * width * width)


def group_bytes(width, intermediate, *, workers, group_size, chunk_rows, source_bytes=2, row_bytes=None):
    """Device bytes of ``fit_groups`` on ``workers`` slots by owner, for an adapter's ``working_set``: experts of three
    parts, the batched encode. Per slot two groups' source weights, two stages' Hessians (one encoding, one capturing)
    plus smooth global-prior blending on both stages: stage 0 shares ONE read-only layer-level ``H_all``
    (``width**2 * 4``, NOT per worker), while stage 1 accumulates a per-worker strided ``h_prior``
    (``intermediate**2 * 4``) over shared ``PRIOR_SAMPLES`` int64 indices (``PRIOR_SAMPLES * 8``) and per-slot
    unit-weight ``ones`` (``chunk_rows * 4``). Because a slot never encodes and captures the same stage
    simultaneously, exact worst-case live FP32 Hessians across all slots plus shared ``H_all`` are
    ``(width**2 + workers * (group_size * (width**2 + intermediate**2) + intermediate**2)) * 4``;
    bounded FP64 tile blend scratch is ``hessian_blend_scratch_bytes(stage_width)`` (``stage_width = max(width, intermediate)``);
    and one lockstep encode: at most 16 matrices (``batch_bytes``). The committer's replay has gather buffers of its
    own. ``source_bytes``: of one source weight on the device (BF16 by default). ``row_bytes``: of one chunk row of a
    slot's gather buffers and math workspace, by default a BF16 bank's SwiGLU (stage-0/1 ``sqrt(gamma)``
    scaling reuses the preallocated workspace IO/fused bytes with zero extra chunk allocation)."""
    from .calibrate import PRIOR_SAMPLES, hessian_blend_scratch_bytes
    if row_bytes is None:
        row_bytes = width * (4 + 2 + 2 + 2) + intermediate * (4 + 2 + 2 + 4)
    stage_width = max(width, intermediate)
    exact_live = (width * width
                  + workers * (group_size * (width * width + intermediate * intermediate)
                               + intermediate * intermediate)) * 4
    hessians = max(workers * (2 * group_size * stage_width * stage_width + intermediate * intermediate) * 4,
                   exact_live)
    return dict(weights=2 * workers * group_size * 3 * width * intermediate * source_bytes,
                hessians=hessians,
                workspace=(workers + 1) * chunk_rows * (row_bytes + 4) + PRIOR_SAMPLES * 8
                + workers * (batch_bytes(width, intermediate, 16) + hessian_blend_scratch_bytes(stage_width)))


def fit_groups(bank, spec, math, units, prefetcher, *, codecs, contract, workers, commit, reducer, device,
               witness=False, progress=None, stop=None, original=None, means=None, beside=None, observer=None,
               capture_only=None, stored=None, receipts=None):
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
    earlier call. In a source-only pass, capture_only sees the original weights before replay.
    For offline fits, ``stored(name, device)`` loads the stage Hessian by its first projection and
    ``receipts`` supplies the natural row counts for prediction. There is no bank or reducer.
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
    # Shared read-only layer priors (computed once before dispatching groups, never mutated by workers):
    # stage-0 exact global H_all (freed as soon as the last group finishes stage 0) and stage-1 strided indices.
    need_priors = stored is None and (bool(targets) or observer is not None)
    prior_lock = threading.Lock()
    shared_prior = None
    prior_indices = None
    prior_ready = None
    stage0_remaining = len(groups)
    if need_priors and groups:
        from .calibrate import global_input_hessian, h2d_event, prior_samples, uniform_prior_indices
        shared_prior = global_input_hessian(bank.inputs, contract=contract)
        if len(spec.stages) > 1:
            prior_indices = uniform_prior_indices(len(bank.inputs), prior_samples(contract), bank.inputs.device)
        prior_ready = h2d_event(device) if device.type == "cuda" else None

    def release_stage0():
        nonlocal shared_prior, stage0_remaining
        with prior_lock:
            stage0_remaining -= 1
            if stage0_remaining <= 0:
                shared_prior = None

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
        if stop.is_set():
            return None
        experts, parts = groups[index], spec.stages[stage]
        kept = {} if observer is None else observer.take(experts, stage)
        missing = [expert for expert in experts if expert not in kept]
        if stored is None:
            stage_prior = shared_prior if stage == 0 else None
            try:
                raws = capture_stage(bank, missing, native, stage, parts, math=math, contract=contract,
                                     buffers=buffers, workspace=workspace, stop=stop,
                                     shared_prior=stage_prior,
                                     prior_indices=prior_indices if stage > 0 else None) if missing else {}
            finally:
                if stage == 0:
                    release_stage0()
        else:
            raws = {}
            for expert in missing:
                if stop.is_set():
                    return None
                raws[expert] = stored(math.name(expert, parts[0]), device)
        if raws is None or stop.is_set():
            return None
        if observer is not None:
            for expert, raw in raws.items():
                if stop.is_set():
                    return None
                observer.seen(expert, stage, {part: math.name(expert, part) for part in parts}, native[expert], raw,
                              uses=len(bank.natural(expert)[0]) if stored is None else receipts[expert]["natural_rows"],
                              last=stage == len(spec.stages) - 1)
        return None if stop.is_set() else raws | kept

    def fit(slot, index, lease):
        """A slot's capture thread. Each captured stage goes to the slot's encode thread, so the next
        stage, and once this group's last stage is queued the next group's first, is captured while
        it encodes. Peak per slot: two stages' Hessians (``group_size * width**2 * 4`` bytes each, one
        encoding, one capturing) and two groups' source weights."""
        from .calibrate import h2d_event
        try:
            if device.type == "cuda":
                torch.cuda.set_device(device)
                if prior_ready is not None:
                    torch.cuda.current_stream(device).wait_event(prior_ready)
            if contexts[slot] is None:
                contexts[slot] = ((GatherBuffers.allocate(spec, device), math.workspace(device))
                                  if stored is None else (None, None))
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
                if capture_only is not None:
                    capture_only(groups[index], native, buffers, workspace, stop)
                    if stop.is_set():
                        return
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
                    if buffers is None and reducer is not None:
                        buffers, workspace = GatherBuffers.allocate(spec, device), math.workspace(device)
                    for expert, _, weights in results if reducer is not None else ():
                        reducer.add(expert, replay_expert(bank, expert, weights, math=math,
                                                          buffers=buffers, workspace=workspace, means=means,
                                                          row_slice=None if means is not None else reducer.row_slice))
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
        shared_prior = None
        prior_indices = None
        if stop.is_set():
            done.put(None)
        thread.join()
    if failure:
        raise failure[0]
