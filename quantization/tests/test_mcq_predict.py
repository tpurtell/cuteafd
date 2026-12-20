"""The predicted error against the error block LDLQ leaves when the code is plain noise, for every codebook (CPU)."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import encode, fork, predict, rotation


def problem(seed, inputs=256, outputs=128):
    """A correlated Hessian and a weight with uneven rows."""
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(inputs, inputs, generator=g) * torch.logspace(0, -1.5, inputs)
    rows = torch.randn(4 * inputs, inputs, generator=g) @ mix / inputs ** .5
    weight = torch.randn(outputs, inputs, generator=g) * torch.logspace(0, -1, outputs)[:, None] * .02
    return weight, dict(H=rows.T @ rows, count=len(rows), identity_rows=0, finalized=False)


def noise_error(codec, weight, raw, size, draws=24):
    """The relative error of a weight whose rotated form is encoded with independent noise of relative variance ``size``."""
    core = fork.fork_module("utils.glm5_core")
    q = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    working, owned, args, *_ = core._projection_inputs(
        weight, raw, bits=4, seed=codec.seed, sigma=codec.sigma, device="cpu", codebook=codec.name, apply_out_scales=None,
        fitq_keep=None, rotation=codec.widths("experts.0.up_proj", weight))
    if codec.codebook.marker_suffix == "fitq":
        f = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq")
        state = f._fitq_prepare(working, owned, args, f.code_for_width(4), defer_factor=True)
        encoded = state["weight"]
        variance = encoded.square().mean(dim=0, keepdim=True).expand_as(encoded)
    else:
        args["g_scale_mode"] = "fast_batch"
        state = q._rotate_trellis(working, owned, args, None, verbose=False, swap_to_device=None)
        encoded = state["weight_r"]
        variance = encoded.square().mean().expand_as(encoded)
    su_norm, _ = q._normalize_su_for_hessian(state["su"], owned["su"])
    _, _, L, *_ = q.finalize_capture_H(owned, args, False, su_scale=su_norm)
    L = L.double() + torch.eye(len(L), dtype=torch.float64)          # block_ldl leaves the unit diagonal out
    g, total = torch.Generator().manual_seed(1), 0.
    H = (raw["H"] / raw["count"]).double()
    for _ in range(draws):
        noise = torch.randn(encoded.shape, generator=g, dtype=torch.float64) * (variance.double() * size).sqrt()
        error = torch.linalg.solve(L.T, noise).float().contiguous()
        q.blockwise_preapply_had_l_(error, state.get("rotation", (128, 128))[0])    # back to the weight: its own inverse
        error = error * state["su"]
        q.blockwise_preapply_had_r_(error, 128)
        error = (error * state["sv"]).double()
        total += float((error * (H @ error)).sum())
    native = weight.T.double()
    return total / draws / float((native * (H @ native)).sum())


@pytest.mark.parametrize("name, mode", [("mul1", "128"), ("mcg", "128"), ("fitq", "128"), ("fitq", "wide")])
def test_the_prediction_is_the_error_of_noise_through_the_factor(name, mode):
    codec = encode.ForkCodec(name, rotation=rotation.Rotation(mode))
    assert codec.widths("experts.0.up_proj", torch.empty(128, 256)) == (
        None if name != "fitq" else (256, 128) if mode == "wide" else (128, 128))
    found = []
    for seed in range(3):
        weight, raw = problem(seed)
        before = raw["H"].clone()
        predicted = predict.predict(codec, weight, raw, 3, "cpu", name="experts.0.up_proj")
        assert torch.equal(raw["H"], before) and predict.predict(
            codec, weight, raw, 4, "cpu", name="experts.0.up_proj") == predicted
        found.append(noise_error(codec, weight, raw, 1e-3) / 1e-3 / predicted)
    # The damping the factor carries makes the prediction a little larger than the undamped error.
    assert all(.6 < ratio < 1.05 for ratio in found) and max(found) / min(found) < 1.1, found


def test_fitq2_predicts_as_the_forks_fitq_at_128():
    """The FITQ 2.0 codec prepares a matrix as the fork's FITQ registry entry at 128 x 128: the same prediction."""
    weight, raw = problem(0)
    fitq = encode.ForkCodec("fitq")
    assert encode.Fitq2Codec().widths("experts.0.up_proj", weight) == fitq.widths("experts.0.up_proj", weight)
    assert predict.predict(encode.Fitq2Codec(), weight, raw, 3, "cpu", name="experts.0.up_proj") == predict.predict(
        fitq, weight, raw, 3, "cpu", name="experts.0.up_proj")


def test_a_hessian_without_energy_is_refused():
    weight, raw = problem(0)
    with pytest.raises(ValueError):
        predict.predict(encode.ForkCodec("mul1"), weight, SimpleNamespace(**raw).__dict__ | dict(
            H=torch.zeros_like(raw["H"])), 3, "cpu")


def test_the_fingerprint_sees_every_bit_and_place():
    H = torch.randn(32, 32)
    raw = dict(H=H, count=7, identity_rows=0)
    same = predict.fingerprint(dict(raw, H=H.clone()))
    assert predict.fingerprint(raw) == same
    flipped, swapped = H.clone(), H.clone()
    flipped.view(torch.int32)[3, 5] ^= 1
    swapped[0, 1], swapped[2, 9] = H[2, 9], H[0, 1]
    assert same != predict.fingerprint(dict(raw, H=flipped)) and same != predict.fingerprint(dict(raw, H=swapped))
    assert same != predict.fingerprint(dict(raw, count=8))
