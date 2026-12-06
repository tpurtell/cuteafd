"""Dual-width fits with one raw Hessian and a serialized K8 causal replay."""
from __future__ import annotations

import math
import queue
import threading
import torch
from .hessian import FastHessianAccumulator
from .norm_objective import RMSWorkspace

from hy4_flash.run import encode, raw
from inkling2 import numerical


SUFFIXES = ("trellis", "suh", "svh", "mul1")
BARS = {8: 1e-4, 6: 1e-3}
# GPTQModel quantize._quantize_exl3_body offloads full FP32 work buffers
# to host above this cell count. The pinned 2^31-cell head then owns ~52 GiB
# transient per width, so overlapping K8/K6 is not admissible at 80 GiB.
EXL3_CPU_BUFFER_OFFLOAD_CELLS = 500_000_000


class _PinnedSlotWorker:
    """One persistent daemon thread so quantize.py's TLS CUDA stream is reused across layers."""

    def __init__(self, slot: int):
        self.slot = slot
        self._tasks = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name=f"ergo-cuda-slot-{slot}", daemon=True
        )
        self._thread.start()

    def _run(self):
        while True:
            item = self._tasks.get()
            fn, args, done, box = item
            item = None
            try:
                box["result"] = fn(*args)
            except BaseException as exc:
                box["error"] = exc
            finally:
                # Release closure, argument, and result references before signalling
                # completion and blocking on the next queue wait so large layer owners
                # (such as ExpertFit route banks) are eligible for immediate collection.
                fn = None
                args = None
                box = None
                done_event = done
                done = None
                done_event.set()
                done_event = None

    def submit(self, fn, *args):
        done = threading.Event()
        box = {}
        self._tasks.put((fn, args, done, box))
        return done, box


_SLOT_LOCK = threading.Lock()
_SLOT_WORKERS: dict[int, _PinnedSlotWorker] = {}


def run_on_slot(slot: int, fn, *args):
    """Dispatch fn(*args) onto persistent worker thread `slot` and return a handle."""
    with _SLOT_LOCK:
        worker = _SLOT_WORKERS.get(slot)
        if worker is None:
            worker = _SLOT_WORKERS[slot] = _PinnedSlotWorker(slot)
    return worker.submit(fn, *args)


def is_slot_done(handle) -> bool:
    done, _ = handle
    return done.is_set()


def slot_error(handle):
    done, box = handle
    if not done.is_set():
        return None
    return box.get("error")


def wait_slot(handle):
    done, box = handle
    done.wait()
    if "error" in box:
        raise box["error"]
    return box.get("result")


def _warmup_exl3_caches(device):
    """Populate module-level Hadamard and permutation LRU caches on the main thread."""
    dev = torch.device(device)
    quant = numerical.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    hadamard = numerical.fork_module("exllamav3.util.hadamard")
    scale = 1.0 / math.sqrt(128)
    for dt in (torch.float32, torch.float64):
        hadamard.get_hadamard_dt(128, dev, dt, scale)
    quant.tensor_core_perm(dev)
    quant.tensor_core_perm_i(dev)
    return quant


def encode_dual_width(name, weight, covariance, widths, device, metrics):
    """Encode dual widths (e.g. K8 + K6) concurrently on two persistent CUDA streams."""
    dev = torch.device(device)
    if (dev.type != "cuda" or len(widths) != 2 or weight.shape[1] > 16384
            or weight.numel() > EXL3_CPU_BUFFER_OFFLOAD_CELLS):
        # Existing serial encode returns from each full projection before the
        # next allocation; only the finished packed tensors/metrics survive.
        # Keep identical per-width inputs, seed, arithmetic, and order.
        return encode(name, weight, covariance, widths, device, metrics)
    free, _ = torch.cuda.mem_get_info(dev)
    # Require >= 16 GiB free VRAM so two concurrent 8192/10240 LDLQ streams never pressure budget.
    if free < (16 << 30):
        return encode(name, weight, covariance, widths, device, metrics)
    quant = _warmup_exl3_caches(dev)
    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream(dev))

    def worker(bits):
        torch.cuda.set_device(dev)
        stream = quant.get_quant_stream(dev)
        stream.wait_event(ready)
        with torch.inference_mode(), torch.cuda.stream(stream):
            local_metrics = []
            values = encode(name, weight, covariance, (bits,), dev, local_metrics)
        stream.synchronize()
        return values, local_metrics

    handles = [run_on_slot(i, worker, w) for i, w in enumerate(widths)]
    results = []
    first_err = None
    for h in handles:
        try:
            results.append(wait_slot(h))
        except BaseException as exc:
            if first_err is None:
                first_err = exc
    if first_err is not None:
        raise first_err
    packed = {}
    for vals, local_m in results:
        packed.update(vals)
        metrics.extend(local_m)
    return packed


def restore(values, module, bits, weight):
    packed = {key: values[f"k{bits}.{module}.{key}"] for key in SUFFIXES}
    return numerical.reconstruct_projection(
        packed, list(weight.shape), device=str(weight.device), dtype=torch.bfloat16, codebook="mul1")


class ProjectionGate:
    """One gate workspace reused for both serialized widths and raw diagnostic."""

    def __init__(self, weight, *, head=False, down_norm=None):
        self.head = head
        shape = (128, weight.shape[0])
        dtype = torch.float32 if head else weight.dtype
        self.expected = torch.empty(shape, dtype=dtype, device=weight.device)
        self.actual = torch.empty_like(self.expected)
        self.scratch = torch.empty(shape, dtype=torch.float32, device=weight.device)
        self.stats = torch.empty((2, 2), dtype=torch.float64, device=weight.device)
        self.rms = RMSWorkspace(128, weight.shape[0], weight.device) if down_norm is not None else None

    def project(self, rows, weight, target):
        # 2-D bias-free F.linear is mm with a transposed weight. Keep actual
        # row counts, dtype, and native FP32 head accumulation unchanged.
        if rows.dtype != weight.dtype:
            raise ValueError("Ergo gate witness is not the native projection dtype")
        out = target[:len(rows)]
        if self.head:
            torch.mm(rows, weight.T, out_dtype=torch.float32, out=out)
        else:
            torch.mm(rows, weight.T, out=out)
        return out

    def add(self, which, actual, expected):
        tmp = self.scratch[:len(actual)]
        tmp.copy_(actual).sub_(expected).square_()
        self.stats[which, 0].add_(tmp.sum(dtype=torch.float64))
        tmp.copy_(expected).square_()
        self.stats[which, 1].add_(tmp.sum(dtype=torch.float64))

    def evaluate(self, rows, weight, restored, head, down_norm=None):
        self.stats.zero_()
        if head != self.head or bool(down_norm is not None) != bool(self.rms is not None):
            raise ValueError("Ergo gate workspace objective changed")
        for chunk in rows.split(128):
            expected = self.project(chunk, weight, self.expected)
            actual = self.project(chunk, restored, self.actual)
            if down_norm is None:
                self.add(0, actual, expected)
            else:
                self.add(1, actual, expected)
                self.rms.normalize_(expected, down_norm.weight, down_norm.eps)
                self.rms.normalize_(actual, down_norm.weight, down_norm.eps)
                self.add(0, actual, expected)
        ratios = []
        for numerator, denominator in self.stats.tolist()[:2 if down_norm is not None else 1]:
            if not math.isfinite(numerator) or not math.isfinite(denominator) or denominator <= 0:
                raise ValueError("non-finite or zero held-out projection energy")
            ratios.append(numerator / denominator)
        return ratios


@torch.inference_mode()
def fit_core(stages, name, weight, row_stream, *, heldout_count, head=False, down_norm=None,
             precomputed=None, hessian_block_rows=None):
    """row_stream(split) yields (ordinal, native projection input) in corpus order."""
    stage = "fit-" + name.replace(".", "-")
    manifest = stages.load(stage)
    if manifest is None:
        if precomputed is not None:
            covariance, witness = precomputed
            if len(witness) == 0:
                raise ValueError("incomplete Ergo held-out witness")
        else:
            block_rows = hessian_block_rows
            if block_rows is None and weight.device.type == "cuda" and weight.shape[1] > 16384:
                block_rows = 1024
            acc = FastHessianAccumulator(weight.shape[1], weight.device, block_rows=block_rows)
            scaling = None
            native_output = rms = None
            if down_norm is not None:
                scaling = torch.empty((2048, weight.shape[1]), dtype=torch.float32, device=weight.device)
                native_output = torch.empty((2048, weight.shape[0]), dtype=weight.dtype, device=weight.device)
                rms = RMSWorkspace(2048, weight.shape[0], weight.device)
            for _, inputs in row_stream("calibration"):
                if down_norm is None:
                    acc.add(inputs)
                else:
                    flat = inputs.reshape(-1, weight.shape[1])
                    # Unit route coefficient for the shared branch. Native output
                    # norm is evaluated before either core encode from the same H.
                    if len(flat) > len(scaling) or flat.dtype != weight.dtype:
                        raise ValueError("Ergo shared input exceeds frozen record width or dtype")
                    n = len(flat)
                    torch.mm(flat, weight.T, out=native_output[:n])
                    scaled = scaling[:n]
                    scaled.copy_(flat).mul_(rms.inverse(native_output[:n], down_norm.eps))
                    acc.add(scaled)
                    del scaled  # no view may retain the retired capture allocation
            covariance = raw(acc)
            del acc, scaling, native_output, rms
            if heldout_count <= 0:
                raise ValueError(f"{name}: no held-out rows")
            # Same last-16 witnesses and order, one allocation rather than a GPU
            # list plus duplicate cat. The final short slice is still evaluated.
            witness = torch.empty((heldout_count * 16, weight.shape[1]),
                                  dtype=weight.dtype, device=weight.device)
            used = 0
            count = 0
            for ordinal, x in row_stream("heldout"):
                if ordinal != count or count >= heldout_count:
                    raise ValueError("Ergo held-out witness record order changed")
                tail = x.reshape(-1, weight.shape[1])[-16:]
                witness[used:used + len(tail)].copy_(tail)
                used += len(tail)
                count += 1
            if count != heldout_count or not used:
                raise ValueError("incomplete Ergo held-out witness")
            witness = witness[:used]
        metrics = []
        packed = encode_dual_width(name, weight, covariance, (8, 6), weight.device, metrics)
        del covariance
        gate = ProjectionGate(weight, head=head, down_norm=down_norm)
        for row in metrics:
            width = row["bits"]
            decoded = restore(packed, name, width, weight)
            scores = gate.evaluate(witness, weight, decoded, head, down_norm)
            nmse = scores[0]
            row.update(heldout_nmse=nmse, heldout_rows=len(witness), heldout_bar=BARS[width],
                       heldout_selection="last-16-native-inputs-per-heldout-prompt",
                       heldout_passed=nmse <= BARS[width])
            if down_norm is not None:
                row.update(heldout_raw_nmse=scores[1],
                           heldout_objective="native-shared-post-rmsnorm",
                           hessian_objective="unit-route-inverse-native-rms")
            del decoded
            if not row["heldout_passed"]:
                raise ValueError(f"{name} K{width}: held-out NMSE {nmse} exceeds {BARS[width]}")
        manifest = stages.write_batches(stage, [(0, packed)], {"metrics": metrics})
    else:
        packed = stages.read_batch(stage, 0)
    metrics = manifest["metadata"]["metrics"]
    if [(r["module"], r["bits"], r["heldout_passed"]) for r in metrics] != [
            (name, 8, True), (name, 6, True)]:
        raise ValueError(f"{name}: packed core stage has different gate evidence")
    if not head:
        weight.copy_(restore(packed, name, 8, weight))
    refs = {width: {f"{name}.{suffix}": stages.reference(stage, 0, f"k{width}.{name}.{suffix}")
                    for suffix in SUFFIXES} for width in (8, 6)}
    return stage, refs, metrics
