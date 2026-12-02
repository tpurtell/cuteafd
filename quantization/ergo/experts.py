"""Fit serialized K4 Ergo experts from a bounded source pair and routed input banks."""
from __future__ import annotations

import math
import sys

import torch

from ernie55_flash.routing import recovered_covariance
from hy4_flash.storage import HostExpertStaging
from inkling2 import numerical
from .routing import collect_routes
from . import norm_objective, recipe
from .row_objective import add_native_row_objective


ORDINARY_RECIPE = "ergo-routed-k4-v2"
ROW_RECIPE = "ergo-routed-k4-native-row-v1"


class OrdinaryDownFailure(ValueError):
    """A finite ordinary down gate above its bar, eligible for one source-row fit."""


GROUP_SIZE = 8
SUFFIXES = ("trellis", "suh", "svh", "mul1")


def module_names(layer, expert):
    base = f"layers.{layer}.feed_forward.experts.{expert}."
    return base + "up_proj", base + "down_proj"


def decode(packed, native):
    # The fork consumes and returns [output, input]. The vendor stores both
    # matrices [input, output] and uses an ordinary (non-transposed) right operand.
    weight = numerical.reconstruct_projection(packed, list(reversed(native.shape)), device=native.device,
                                              dtype=torch.bfloat16, codebook="mul1")
    return weight.T.contiguous()


def fit_projection(name, native, covariance, evidence):
    packed, diagnostics, spec = numerical.quantize_projection(
        native.T, covariance, bits=4, seed=787, sigma=.025, device=native.device, codebook="mul1")
    if set(packed) != set(SUFFIXES) or spec["bits"] != 4:
        raise ValueError(f"invalid Ergo K4 encoding for {name}")
    size = sum(x.numel() * x.element_size() for x in packed.values())
    metric = dict(spec | diagnostics | evidence, module=name, bits=4,
                  effective_bits_per_weight=8 * size / native.numel())
    return {f"{name}.{k}": v for k, v in packed.items()}, decode(packed, native), metric


class ProjectionBuffers:
    """Single resident set of bounded GEMM, capture and gate buffers per expert pass."""
    def __init__(self, rows, hidden, intermediate, device):
        def new(width, dtype):
            return torch.empty((rows, width), dtype=dtype, device=device)

        self.inputs = new(hidden, torch.bfloat16)
        self.reference_up = new(intermediate, torch.bfloat16)
        self.quantized_up = new(intermediate, torch.bfloat16)
        self.reference_down = new(hidden, torch.bfloat16)
        self.quantized_down = new(hidden, torch.bfloat16)
        self.observations = new(max(hidden, intermediate), torch.float32)
        self.gain = new(1, torch.float32)
        self.error = new(max(hidden, intermediate), torch.float64)
        self.expected = torch.empty_like(self.error)
        self.rms = norm_objective.RMSWorkspace(rows, hidden, device)
        self.energy = torch.empty((3, 2), dtype=torch.float64, device=device)

    def add_energy(self, index, actual, expected, gain=None):
        n, width = expected.shape
        diff = self.error[:n, :width].copy_(actual)
        ref = self.expected[:n, :width].copy_(expected)
        diff.sub_(ref)
        if gain is not None:
            diff.mul_(gain)
            ref.mul_(gain)
        self.energy[index, 0].add_(diff.square_().sum())
        self.energy[index, 1].add_(ref.square_().sum())


class ExpertFit:
    def __init__(self, mlp, row_stream, token_counts, chunk_rows, stage_bytes, expert_source, route_bank=None):
        self.source = expert_source
        self.norm = mlp.experts.post_expert_norm
        device = self.norm.weight.device
        if route_bank is None:
            self.train = collect_routes(mlp, row_stream("calibration"), token_counts["calibration"], calibration=True)
            self.held = collect_routes(mlp, row_stream("heldout"), token_counts["heldout"], calibration=False)
        else:
            self.train, self.held = route_bank
        # Each expert reuses the same device staging buffer for its up and down
        # captures. Charge the largest actual selection in this layer, capped
        # at the configured stream budget for exceptionally hot experts.
        counts = [last - first for first, last in zip(self.train.bounds, self.train.bounds[1:])]
        for expert, (added_rows, _, _) in self.train.recovery.items():
            counts[expert] += len(added_rows)
        largest = max(counts)
        row_bytes = self.train.latent.shape[1] * self.train.latent.element_size()
        stage_bytes = min(stage_bytes, max(chunk_rows, largest) * row_bytes)
        self.train_bank = HostExpertStaging(self.train.latent, device, chunk_rows, stage_bytes)
        chunk_bytes = chunk_rows * self.held.latent.size(1) * self.held.latent.element_size()
        self.held_bank = HostExpertStaging(self.held.latent, device, chunk_rows, chunk_bytes)
        _, hidden, intermediate = mlp.experts.up_proj.shape
        self.buffers = ProjectionBuffers(chunk_rows, hidden, intermediate, device)

    def measure(self, expert, native, restored, bank, rows, gamma):
        buf = self.buffers
        buf.energy.zero_()
        offset = 0
        for chunk in bank.select(rows)(len(rows)):
            n = len(chunk)
            x = buf.inputs[:n].copy_(chunk)
            ref_up, quant_up = buf.reference_up[:n], buf.quantized_up[:n]
            torch.mm(x, native[0], out=ref_up)
            torch.mm(x, restored[0], out=quant_up)
            buf.add_energy(0, quant_up, ref_up)
            # The pinned Ergo branch applies ReLU then square in BF16.
            active = quant_up.relu_().square_()
            ref, quant = buf.reference_down[:n], buf.quantized_down[:n]
            torch.mm(active, native[1], out=ref)
            torch.mm(active, restored[1], out=quant)
            gain = buf.gain[:n].copy_(gamma[offset:offset+n, None]) if gamma is not None else None
            buf.add_energy(2, quant, ref, gain)
            scale = self.norm.weight[expert]
            buf.rms.normalize_(ref, scale, self.norm.eps)
            buf.rms.normalize_(quant, scale, self.norm.eps)
            buf.add_energy(1, quant, ref, gain)
            offset += n
        return buf.energy.tolist()

    def score(self, expert, native, restored, metrics):
        rows, gamma = self.held.expert(expert)
        natural = len(rows)
        if not natural:
            end = len(self.held.latent)
            rows = torch.arange(max(0, end - 128), end)
            gamma = None
        up_sum, down_sum, raw_sum = self.measure(expert, native, restored, self.held_bank, rows, gamma)
        for i, (metric, (error, energy)) in enumerate(zip(metrics, (up_sum, down_sum), strict=True)):
            if not (math.isfinite(error) and math.isfinite(energy) and energy > 0 and error / energy <= .01):
                failure = ValueError
                if (i == 1 and math.isfinite(error) and math.isfinite(energy) and energy > 0
                        and math.isfinite(error / energy) and all(map(math.isfinite, raw_sum)) and raw_sum[1] > 0):
                    failure = OrdinaryDownFailure
                raise failure(f"Ergo K4 held-out gate failed for {metric['module']}: error={error}, energy={energy}")
            metric.update(heldout_nmse=error / energy, heldout_bar=.01, heldout_passed=True,
                          heldout_reference_energy=energy, heldout_rows=len(rows), heldout_natural_rows=natural,
                          heldout_selection="natural" if natural else "heldout-tail-no-natural-route")
        raw_error, raw_energy = raw_sum
        if not (math.isfinite(raw_error) and math.isfinite(raw_energy) and raw_energy > 0):
            raise ValueError("invalid Ergo raw down-projection diagnostic")
        metrics[1].update(heldout_objective=recipe.DOWN_GATE, heldout_raw_nmse=raw_error/raw_energy,
                          heldout_raw_error_energy=raw_error, heldout_raw_reference_energy=raw_energy)

    def encode(self, expert, names):
        native = self.source(expert)
        rows, gamma, evidence = self.train.calibration(expert)
        chunks = self.train_bank.select(rows)
        buf = self.buffers
        acc = numerical.covariance_accumulator(native[0].shape[0], native[0].device)
        if len(rows):
            for chunk in chunks(len(rows)):
                acc.add(buf.observations[:len(chunk), :native[0].shape[0]].copy_(chunk))
        raw = recovered_covariance(acc, evidence)
        del acc
        up_values, up, up_metric = fit_projection(names[0], native[0], raw, evidence)
        del raw
        ordinary = self.fit_down(names[1], native[1], up, rows, gamma, evidence, chunks)
        down_values, metrics = self.gate_down(expert, native, up, up_metric, ordinary)
        return up_values | down_values, metrics

    def gate_down(self, expert, native, up, up_metric, ordinary):
        """Gate one ordinary packed down result and at most one versioned corrective fit."""
        down_values, down, down_metric = ordinary
        name = down_metric["module"]
        up_metric["recipe_version"] = ORDINARY_RECIPE
        down_metric["recipe_version"] = ORDINARY_RECIPE
        metrics = [up_metric, down_metric]
        try:
            self.score(expert, native, (up, down), metrics)
        except OrdinaryDownFailure:
            baseline = self.buffers.energy.tolist()[1]
        else:
            return down_values, metrics

        # Only a finite ordinary down failure reaches this point. No retry loop:
        # a failed candidate propagates to the producer before any record seals.
        rows, gamma, evidence = self.train.calibration(expert)
        if not name.endswith(".down_proj") or not len(rows):
            raise ValueError("native-row fallback requires a routed down projection and actual calibration rows")
        chunks = self.train_bank.select(rows)
        values, restored, metric = self.fit_down(name, native[1], up, rows, gamma, evidence, chunks, ordinary=down)
        calibration = self.measure(expert, native, (up, restored), self.train_bank, rows, gamma)[1]
        error, energy = calibration
        if not (math.isfinite(error) and math.isfinite(energy) and energy > 0 and error / energy <= .01):
            raise ValueError(f"Ergo native-row calibration gate failed for {name}: {calibration}")
        metric.update(recipe_version=ROW_RECIPE, ordinary_heldout_error=baseline[0],
                      ordinary_heldout_energy=baseline[1], fallback_calibration_rows=len(rows),
                      fallback_calibration_error=error, fallback_calibration_energy=energy,
                      fallback_calibration_nmse=error / energy)
        metrics[1] = metric
        self.score(expert, native, (up, restored), metrics)
        return values, metrics

    def fit_down(self, name, native_down, up, rows, gamma, evidence, chunks, *, ordinary=None):
        """Use only routed calibration rows and the native pre-norm down output."""
        buf = self.buffers
        acc = numerical.covariance_accumulator(native_down.shape[0], native_down.device)
        offset = 0
        if len(rows):
            for chunk in chunks(len(rows)):
                n = len(chunk)
                x = buf.inputs[:n].copy_(chunk)
                active = buf.quantized_up[:n]
                torch.mm(x, up, out=active)
                active.relu_().square_()
                reference = buf.reference_down[:n]
                torch.mm(active, native_down, out=reference)
                gain = buf.gain[:n].copy_(gamma[offset:offset+n, None])
                gain.mul_(buf.rms.inverse(reference, self.norm.eps))
                obs = buf.observations[:n, :active.shape[1]].copy_(active)
                acc.add(obs.mul_(gain))
                offset += n
        raw = recovered_covariance(acc, evidence)
        del acc
        extra = {} if ordinary is None else add_native_row_objective(raw, native_down, ordinary)
        down_values, down, down_metric = fit_projection(name, native_down, raw, evidence)
        down_metric.update(extra)
        del raw
        down_metric.update(hessian_row_weight=recipe.DOWN_SENSITIVITY, hessian_route_gamma=True,
                           post_expert_rms_eps=self.norm.eps)
        return down_values, down, down_metric


def validate_group(stages, stage, layer, start):
    manifest = stages.load(stage)
    for offset, entry in enumerate(manifest["entries"]):
        names = module_names(layer, start + offset)
        specs = entry["tensors"]
        if specs.keys() != {f"{name}.{s}" for name in names for s in SUFFIXES}:
            raise ValueError(f"incomplete Ergo expert record at {stage}/{start + offset}")
        for name in names:
            if specs[name + ".trellis"]["shape"][-1] != 4 * 16:
                raise ValueError(f"unexpected Ergo expert bitrate at {name}")


def fit_experts(layer_id, mlp, row_stream, token_counts, stages, on_group, *, expert_source,
                route_bank=None, chunk_rows=2048, stage_bytes=8 << 30):
    """Call on_group(layer_id, start, stop, packed_refs, metrics) after each group commits.

    Input iterators yield ordered (ordinal, [tokens, hidden] BF16) pairs. Native
    weights must be loaded afresh on retry. The caller runs the vendor MoE on
    subsequent wavefront replay, including per-expert RMS, native route weights,
    slot reduction, output cast, and shared branch addition.
    """
    up, down = mlp.experts.up_proj, mlp.experts.down_proj
    if (up.ndim != 3 or down.shape != (up.shape[0], up.shape[2], up.shape[1]) or up.device != down.device
            or up.dtype != torch.bfloat16 or down.dtype != torch.bfloat16 or not 1 <= layer_id <= 63):
        raise ValueError("invalid native Ergo expert geometry")
    worker = None
    completed = []
    for start in range(0, len(up), GROUP_SIZE):
        stop = min(start + GROUP_SIZE, len(up))
        stage = f"ergo-l{layer_id:02d}-experts-{start:03d}"
        manifest = stages.load(stage, checksum=True)
        if manifest is None:
            if worker is None:
                worker = ExpertFit(mlp, row_stream, token_counts, chunk_rows, stage_bytes, expert_source, route_bank)
            metrics = []
            metadata = {"metrics": metrics}

            def records():
                for expert in range(start, stop):
                    values, pair = worker.encode(expert, module_names(layer_id, expert))
                    metrics.extend(pair)
                    yield expert - start, values
                if mlp.experts.post_expert_norm.weight.is_cuda:
                    quant = sys.modules["gptqmodel.exllamav3.modules.quant.exl3_lib.quantize"]
                    metadata.update(cuda_allocated_bytes=torch.cuda.memory_allocated(mlp.experts.post_expert_norm.weight.device),
                                    cuda_reserved_bytes=torch.cuda.memory_reserved(mlp.experts.post_expert_norm.weight.device),
                                    trellis_workspace_count=len(quant._workspace_buffers))

            manifest = stages.write_batches(stage, records(), metadata, segment_batches=GROUP_SIZE, segment_bytes=256 << 20)
        else:
            if len(manifest["entries"]) != stop - start:
                raise ValueError(f"incomplete Ergo expert group {stage}")
            validate_group(stages, stage, layer_id, start)
        refs = {f"{key}.{s}": stages.reference(stage, expert - start, f"{key}.{s}")
                for expert in range(start, stop) for key in module_names(layer_id, expert) for s in SUFFIXES}
        metrics = manifest["metadata"]["metrics"]
        expected = [key for expert in range(start, stop) for key in module_names(layer_id, expert)]
        if ([m["module"] for m in metrics] != expected or
                any(m["bits"] != 4 or m["heldout_passed"] is not True or not 0 <= m["heldout_nmse"] <= .01
                    for m in metrics)):
            raise ValueError(f"invalid committed Ergo expert metrics at {stage}")
        on_group(layer_id, start, stop, refs, metrics)
        completed.append(stage)
    return completed
