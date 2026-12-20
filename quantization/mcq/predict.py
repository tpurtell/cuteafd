"""What a routed-expert matrix would lose at a width, predicted from its Hessian without an encode, and the widths of a
mix chosen from it.

Block LDLQ leaves an error E with L^T E = N, where H = L D L^T is the damped Hessian in the rotated input space and N the
codebook's own error: noise of one size per stored value. The calibration error tr(E^T H E) is then the trace of D times
the noise. The noise is the codebook's distortion, one number per width, times the mean square of what it encodes. So the
error per unit of distortion needs a factorization and no search, and ranks matrices the same at every width.
"""
from __future__ import annotations

import collections
import math
import threading

import torch

from . import fork


def fingerprint(raw):
    """Two exact sums over the Hessian's bits on its own device, and its rows: equal for equal Hessians."""
    bits = raw["H"].contiguous().view(torch.int32).reshape(-1).to(torch.int64)
    place = torch.arange(1, len(bits) + 1, device=bits.device, dtype=torch.int64)
    mixed = (bits ^ (bits << 21)) * (place * 2654435761 | 1)
    return [int(value) for value in torch.stack([bits.sum(), mixed.sum()]).tolist()] + [raw["count"], raw["identity_rows"]]


def output_energy(weight, raw):
    """The mean squared output of a matrix over the rows of its Hessian."""
    weight = weight.to(torch.float32)
    return float(((weight @ raw["H"]) * weight).sum(dtype=torch.float64)) / raw["count"]


@torch.inference_mode()
def predict(codec, weight, raw, bits, device, *, name=None):
    """The Hessian-weighted relative error of ``codec.encode`` per unit of code distortion. ``bits`` only picks the code
    whose preparation runs; the result does not depend on it. ``name`` gives the matrix its rotation."""
    core = fork.fork_module("utils.glm5_core")
    q = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    fitq = codec.codebook.marker_suffix == "fitq"
    working, owned, args, *_ = core._projection_inputs(
        weight, raw, bits=bits, seed=codec.seed, sigma=codec.sigma, device=str(device),
        codebook=getattr(codec, "fork_codebook", codec.name),               # FITQ 2.0 prepares as the fork's FITQ
        apply_out_scales=None, fitq_keep=None, rotation=codec.widths(name, weight))
    reference = output_energy(weight, raw)
    if fitq:
        f = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq")
        state = f._fitq_prepare(working, owned, args, f.code_for_width(bits), defer_factor=True)
        encoded, fallback = state["weight"], owned["q_fallback"]
        noise = encoded.square().mean(dim=0, dtype=torch.float64)                  # one scale per output row
    else:
        args["g_scale_mode"] = "fast_batch"                                        # leaves the scale search out
        state = q._rotate_trellis(working, owned, args, None, verbose=False, swap_to_device=None)
        encoded, fallback = state["weight_r"], owned["q_fallback"]
        noise = encoded.square().mean(dtype=torch.float64).expand(encoded.shape[1])          # one scale per matrix
    if fallback or not reference > 0:
        raise ValueError("a routed-expert Hessian without energy has no prediction")
    su, su_rms = q._normalize_su_for_hessian(state["su"], owned["su"])
    H = owned["H"]
    mean = (H.diagonal().to(torch.float64) * su.squeeze(1).to(torch.float64).square()).mean()
    q.regularize_and_transform_hessian_(H, su=su, diag_mean=mean, quant_args=args)
    if H.is_cuda:
        q._ensure_cuda_linalg_initialized(H.device)
    factor = torch.linalg.cholesky(H)
    blocks = torch.diagonal(factor.reshape(len(H) // 16, 16, len(H) // 16, 16), dim1=0, dim2=2)
    energy = blocks.square().sum(dtype=torch.float64)                              # the trace of D
    # The output rotation mixes each 128 stored rows before their scales apply.
    scales = state["sv"].reshape(-1, 128).to(torch.float64).square().mean(dim=1)
    error = float(energy * (noise.reshape(-1, 128).sum(dim=1) * scales).sum()) * su_rms ** 2 / reference
    if not math.isfinite(error) or error < 0:
        raise ValueError(f"unusable predicted error {error}")
    return error


class HessianMismatch(RuntimeError):
    """The encode built another Hessian than the one its width was chosen from."""


class Mix:
    """One layer of ``expert_widths`` inside the pass (``encode.fit_groups``'s observer). Its experts go by twice: first
    every Hessian leaves its predicted errors, then ``choose`` sets the layer's widths, and the second time each matrix is
    encoded. A Hessian waits on the device for its encode while ``room`` bytes hold; the others leave a fingerprint, are
    built again, and must come out the same."""

    def __init__(self, splits, unit, codec, room):
        """``splits``: every package's ``allocate.Split`` by its key. They all choose from the same predictions, which do
        not depend on a width."""
        self.splits, self.unit, self.codec, self.room = splits, unit, codec, room
        self._bits = min(split.lower for split in splits.values())
        self.predicted, self.widths, self.kept, self.rebuilt = {}, None, 0, 0
        self._held, self._marks, self._energy, self._uses, self._lock = {}, {}, {}, {}, threading.Lock()

    def take(self, experts, stage):
        """``{expert: raw}`` of the Hessians that waited; they are the caller's from here on."""
        return {expert: self._held.pop((expert, stage)) for expert in experts if (expert, stage) in self._held}

    def seen(self, expert, stage, names, weights, raw, *, uses, last):
        """A freshly built Hessian of one expert's stage, which stays as it is. ``names`` maps the stage's matrix types to
        module names."""
        if self.widths is not None:
            if self._marks[expert, stage] != fingerprint(raw):
                raise HessianMismatch(f"{next(iter(names.values()))}: the Hessian of the encode is not the one its width "
                                      "was chosen from. Stopped before its encode.")
            return
        relative = {name: predict(self.codec, weights[part], raw, self._bits, raw["H"].device, name=name)
                    for part, name in names.items()}
        if last:
            part, = names
            energy = output_energy(weights[part], raw)
        with self._lock:
            keep = raw["H"].nbytes <= self.room
            if keep:
                self.room -= raw["H"].nbytes
                self._held[expert, stage] = raw
            self.kept, self.rebuilt = self.kept + keep, self.rebuilt + (not keep)
            self.predicted.update(relative)
            if last:
                self._energy[expert], self._uses[expert] = energy, uses
        if not keep:
            self._marks[expert, stage] = fingerprint(raw)

    def choose(self):
        """``{package key: {module: bits}}`` of the layer."""
        self.widths = {key: split.choose(self.unit, self.predicted, self._energy, self._uses)
                       for key, split in self.splits.items()}
        self.predicted = {name: self.predicted[name] for name in next(iter(self.widths.values()))}
        return self.widths

    def energy(self):
        """``{expert: output energy per use}`` of the layer's experts, as ``choose`` weighed them."""
        return {str(expert): value for expert, value in sorted(self._energy.items())}

    def uses(self):
        """``{expert: calibration uses}``, as ``choose`` weighed them."""
        return {str(expert): value for expert, value in sorted(self._uses.items())}

    def encodes(self):
        """How many matrices of the layer are encoded at each width: one at every width that any package gives it."""
        distinct = {(name, bits) for widths in self.widths.values() for name, bits in widths.items()}
        return {str(bits): count for bits, count in sorted(collections.Counter(bits for _, bits in distinct).items())}
