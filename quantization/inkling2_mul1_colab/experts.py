"""Resident, ascending-expert FP32 reduction for new Inkling MUL1 runs.

Uses the native MXFP8 QDQ/capped SwiGLU and the current bounded resident
staging + sequential segmented store. No unsummed expert output is persisted.
This is a new producer contract, not an I/O shim of the frozen MCG run.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from hy4_flash.storage import HostExpertStaging, Routes
from . import numerical, recipe

EXPERT_ROWS = 2048
EXPERT_GROUP = 4
SEGMENT_BYTES = 256 << 20
INPUT_STAGE_BYTES = 8 << 30


class InklingRoutes(Routes):
    candidate_gamma_contract = "native-last-top8-substitution-renormalized-v1"


def router(ref, layer, x):
    """Native top-8 and hypothetical rank-9..16 recovery weights."""
    ids, gamma, _ = ref.route(layer, x)
    prefix = f"model.llm.layers.{layer}.mlp.gate."
    logits = ref.project(prefix + "weight", x, output_dtype=torch.float32)
    ranking = torch.argsort(logits.sigmoid() + ref.weight(prefix + "bias").float(),
                            descending=True, stable=True, dim=-1)
    near = ranking[:, 8:16]
    chosen = F.logsigmoid(logits.gather(-1, ids[:, :7]))
    candidate = F.logsigmoid(logits.gather(-1, near))
    hypothetical = torch.cat((chosen[:, None, :].expand(-1, 8, -1), candidate[:, :, None]), -1)
    maximum = hypothetical.max(-1, keepdim=True).values
    shifted = (hypothetical - maximum).exp()
    total = (((shifted[..., 0] + shifted[..., 2]) + (shifted[..., 1] + shifted[..., 3]))
             + ((shifted[..., 4] + shifted[..., 6]) + (shifted[..., 5] + shifted[..., 7])))
    recovery = (candidate - (maximum.squeeze(-1) + total.log())).exp() * ref.config.get("route_scale", 8.)
    return {"latent": x.float(), "ids": ids.to(torch.int64), "gamma": gamma.float(),
            "candidate_ids": near.to(torch.int32), "candidate_gamma": recovery.float()}


def expert_names(layer, expert):
    prefix = f"model.llm.layers.{layer}.mlp.experts.{expert}."
    return tuple(prefix + role + "_proj" for role in ("gate", "up", "down"))


def raw_hessian(acc, identity_rows):
    count = acc.count + identity_rows
    if count <= 0:
        raise ValueError("empty expert covariance after recovery")
    h = acc.snapshot()
    h.diagonal().add_(float(identity_rows))
    if h.dtype != torch.float32 or not bool(torch.isfinite(h).all()):
        raise ValueError("nonfinite expert covariance")
    return {"H": h, "count": count, "finalized": False, "identity_rows": identity_rows,
            "accumulation_contract": numerical.ACCUMULATION_CONTRACT}


def encode(name, weight, hessian, evidence, device):
    packed, metrics, native_evidence = numerical.quantize_projection(
        weight, hessian, bits=4, device=str(device))
    if set(packed) != set(recipe.SUFFIXES):
        raise ValueError("MUL1 projection omitted or used wrong marker")
    numerical.validate_projection(packed, list(weight.shape))
    err = metrics.get("hessian_weighted_relative_error")
    if not isinstance(err, (float, int)) or not math.isfinite(err) or err < 0:
        raise ValueError("invalid expert quantization error")
    record = native_evidence | metrics | evidence | {
        "module": name, "bits": 4, "codebook": "mul1",
        "logical_shape": list(weight.shape),
    }
    return {f"k4.{name}.{k}": v for k, v in packed.items()}, record


def reconstruct(values, name, shape, device):
    packed = {suffix: values[f"k4.{name}.{suffix}"] for suffix in recipe.SUFFIXES}
    return numerical.reconstruct_projection(packed, shape, device=str(device), dtype=torch.bfloat16)


class ExpertPhase:
    """One sealed layer's expert projections and summed device-resident rows."""

    def __init__(self, reader, ref, routes, stages, *, layer, device, progress):
        if routes.top_k != 8 or routes.latent.shape[1] != 4608:
            raise ValueError("unexpected Inkling route geometry")
        self.reader, self.ref, self.routes, self.stages = reader, ref, routes, stages
        self.layer, self.device, self.progress = layer, torch.device(device), progress
        self.native = numerical.fork_module("utils.inkling2_core")
        self.combined = torch.zeros(routes.latent.shape, dtype=torch.float32, device=self.device)
        self.staging = HostExpertStaging(routes.latent, self.device, EXPERT_ROWS, INPUT_STAGE_BYTES)

    def input_chunks(self, rows):
        # Host bank is FP32 but values originate in BF16. Native MXFP8 QDQ
        # observes exactly the same BF16 input values as the frozen reference.
        for part in self.staging.select(rows)(len(rows)):
            yield numerical.mxfp8_qdq(part.to(torch.bfloat16))

    def activated(self, x, gamma, gate, up):
        g, u = F.linear(x, gate), F.linear(x, up)
        fused = torch.stack((g, u), -1).flatten(-2)
        return numerical.mxfp8_qdq(self.native.capped_swiglu(
            fused, gamma, self.ref.config.get("mlp_gate_softcap", 4.),
            self.ref.config.get("mlp_up_softcap", 25.)))

    def reduce(self, rows, gamma, gate, up, down):
        # Gamma is already applied by the native capped SwiGLU. Do not apply it
        # a second time. Each row occurs at most once for an expert.
        finite = torch.ones((), dtype=torch.bool, device=self.device)
        for ids, coeff, x in zip(rows.split(EXPERT_ROWS), gamma.split(EXPERT_ROWS),
                                 self.input_chunks(rows), strict=True):
            if not len(ids):
                continue
            values = F.linear(self.activated(x, coeff.to(self.device), gate, up), down).float()
            finite.logical_and_(torch.isfinite(values).all())
            idx = ids.to(self.device)
            self.combined.index_copy_(0, idx, self.combined.index_select(0, idx) + values)
        if not bool(finite):
            raise ValueError("nonfinite summed expert output")

    def encode_one(self, expert, metrics):
        names = expert_names(self.layer, expert)
        rows, gamma, evidence = self.routes.calibration(expert)
        natural = evidence["natural_rows"]
        identity = evidence["identity_rows"]
        # Keep the natural and recovery phases separate, preserving their
        # own corpus order and the bounded FP64 covariance accumulation.
        selections = (rows[:natural], rows[natural:])
        coefficients = (gamma[:natural], gamma[natural:])
        acc = numerical.covariance_accumulator(4608, device=str(self.device))
        for selection in selections:
            if len(selection):
                for x in self.input_chunks(selection):
                    acc.add(x)
        if acc.count != len(rows):
            raise ValueError("gate/up covariance row count differs")
        hessian = raw_hessian(acc, identity)
        del acc
        prefix = f"model.llm.layers.{self.layer}.mlp.experts."
        values = {}
        for name, role in zip(names[:2], ("gate", "up"), strict=True):
            weight = self.reader.expert(prefix + "w13_weight", expert, projection=role, device=self.device)
            part, metric = encode(name, weight, hessian, evidence, self.device)
            values.update(part)
            metrics.append(metric)
            del weight
        del hessian
        gate, up = (reconstruct(values, n, [2304, 4608], self.device) for n in names[:2])
        acc = numerical.covariance_accumulator(2304, device=str(self.device))
        for selection, coeff in zip(selections, coefficients, strict=True):
            if len(selection):
                for x, scale in zip(self.input_chunks(selection), coeff.split(EXPERT_ROWS), strict=True):
                    acc.add(self.activated(x, scale.to(self.device), gate, up))
        if acc.count != len(rows):
            raise ValueError("down covariance row count differs")
        hessian = raw_hessian(acc, identity)
        del acc
        weight = self.reader.expert(prefix + "w2_weight", expert, projection="down", device=self.device)
        part, metric = encode(names[2], weight, hessian, evidence, self.device)
        values.update(part)
        metrics.append(metric)
        del hessian, weight
        down = reconstruct(values, names[2], [4608, 2304], self.device)
        if natural:
            self.reduce(rows[:natural], gamma[:natural], gate, up, down)
        return values

    def replay_one(self, expert, stage, ordinal):
        names = expert_names(self.layer, expert)
        keys = [f"k4.{name}.{suffix}" for name in names for suffix in recipe.SUFFIXES]
        values = self.stages.fields(stage, ordinal, keys, device="cpu")
        gate, up = (reconstruct(values, n, [2304, 4608], self.device) for n in names[:2])
        down = reconstruct(values, names[2], [4608, 2304], self.device)
        rows, gamma = self.routes.expert(expert)
        if len(rows):
            self.reduce(rows, gamma, gate, up, down)

    def run(self):
        packed, metrics, sealed = {}, [], []
        label = f"layer-{self.layer:03d}"
        for start in range(0, 384, EXPERT_GROUP):
            stage = f"{label}-expert-{start:03d}"
            group_metrics = []
            manifest = self.stages.load(stage)
            if manifest is None:
                def batches():
                    for expert in range(start, min(start+EXPERT_GROUP, 384)):
                        yield expert-start, self.encode_one(expert, group_metrics)
                manifest = self.stages.write_batches(stage, batches(), {"metrics": group_metrics},
                    segment_bytes=SEGMENT_BYTES, segment_batches=EXPERT_GROUP)
            else:
                for entry in manifest["entries"]:
                    self.replay_one(start+entry["index"], stage, entry["index"])
            for entry in manifest["entries"]:
                ordinal = entry["index"]
                for name in expert_names(self.layer, start+ordinal):
                    for suffix in recipe.SUFFIXES:
                        key = f"{name}.{suffix}"
                        packed[key] = self.stages.reference(stage, ordinal, f"k4.{key}")
            metrics.extend(manifest["metadata"]["metrics"])
            sealed.append(stage)
            self.progress("expert_group_complete", layer=self.layer, experts=min(start+EXPERT_GROUP,384),
                          committed_projections=len(metrics))
        if len(metrics) != 384*3 or len(packed) != 384*3*4:
            raise ValueError("incomplete sealed layer experts")
        return packed, metrics, sealed, self.combined
