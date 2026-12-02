"""Single-source-direction K4 recovery using the repository's generated BF16 operands."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from test_ergo_expert_stages import operands
from ergo import experts
from ergo.row_objective import add_native_row_objective


def test_relative_row_choice_and_equal_normalized_losses(operands):
    W = operands[:12, :16].contiguous()
    decoded = W.clone()
    decoded[2] *= 0.5
    decoded[5] *= 0.25
    X = operands[:18, :12].float()
    H = X.T @ X
    selected = 5
    def apply(H, W, decoded):
        raw = dict(H=H.clone(), count=len(X), finalized=False)
        measured = add_native_row_objective(raw, W, decoded)
        diff = raw["H"] - H
        assert diff.nonzero().tolist() == [[selected, selected]]
        assert measured["fallback_row_index"] == selected
        return diff[selected, selected].double(), measured
    delta, proof = apply(H, W, decoded)
    native_energy = (X.double() @ W.double()).square().sum()
    reference_row = W[selected].double().square().sum()
    assert delta.item() == pytest.approx((native_energy / reference_row).item(), rel=2e-6)
    assert proof["ordinary_source_row_nmse"] == pytest.approx(0.75**2, rel=1e-6)
    scaled_H, _ = apply(H * 2, W, decoded)
    scaled_W, _ = apply(H, W * 2, decoded * 2)
    assert scaled_H == 2 * delta and scaled_W == delta


def test_tie_selects_lowest_native_row(operands):
    W = operands[:12, :16].contiguous()
    decoded = W.clone()
    decoded[3:5].neg_()
    X = operands[:18, :12].float()
    proof = add_native_row_objective(dict(H=X.T @ X, finalized=False, count=len(X)), W, decoded)
    assert proof["fallback_row_index"] == 3
    assert proof["ordinary_source_row_nmse"] == 4.


def test_reject_nonfinite_degenerate_or_finalized_input(operands):
    W = operands[:12, :16].contiguous()
    X = operands[:18, :len(W)].float()
    H = X.T @ X
    raw = dict(H=H, count=100, finalized=False)
    with pytest.raises(ValueError, match="no nonzero"):
        add_native_row_objective(raw, W, W)
    with pytest.raises(ValueError, match="unfactored"):
        add_native_row_objective(raw | dict(finalized=True), W, W)
    decoded = W.clone()
    decoded[0, 0] = torch.nan
    with pytest.raises(ValueError, match="nonfinite"):
        add_native_row_objective(raw, W, decoded)


@pytest.mark.parametrize("outcome,count", [("ordinary", 1), ("up", 1), ("nonfinite", 1),
                                           ("corrected", 2), ("second_failure", 2), ("bad_calibration", 2)])
def test_only_one_down_retry_and_closed_calibration_gate(operands, monkeypatch, outcome, count):
    fit = experts.ExpertFit.__new__(experts.ExpertFit)
    x = operands[:4, :4].contiguous()
    rows = torch.arange(len(x))
    gamma = torch.ones(len(x))
    fit.source = lambda _: (x, x)
    fit.train = SimpleNamespace(calibration=lambda _: (rows, gamma, {}))
    fit.train_bank = SimpleNamespace(select=lambda _: lambda n: [x[:n]])
    fit.buffers = SimpleNamespace(observations=x.float(), energy=torch.tensor([[0., 2.], [9., 100.], [8., 100.]]))
    names = experts.module_names(4, 248)
    monkeypatch.setattr(experts.numerical, "covariance_accumulator", lambda *a: Mock())
    monkeypatch.setattr(experts, "recovered_covariance", lambda *a: {})
    monkeypatch.setattr(experts, "fit_projection", lambda *a: ({"up": x}, x, {"module": names[0]}))
    fit.fit_down = Mock(side_effect=[({"base": x}, x, dict(module=names[1])),
                                     ({"repaired": x}, x, dict(module=names[1], fallback_row_index=3))])
    failure = experts.OrdinaryDownFailure("ordinary down failed")
    gate = {"ordinary": [None], "up": [ValueError("up failed")], "nonfinite": [ValueError("nonfinite")],
            "corrected": [failure, None], "second_failure": [failure, failure], "bad_calibration": [failure]}
    fit.score = Mock(side_effect=gate[outcome])
    fit.measure = Mock(return_value=[(0., 1.), (2. if outcome == "bad_calibration" else .5, 100.), (0., 100.)])
    if outcome in ("ordinary", "corrected"):
        packed, metrics = fit.encode(248, names)
        corrected = outcome == "corrected"
        assert set(packed) == {"up", "repaired" if corrected else "base"}
        assert metrics[1]["recipe_version"] == (experts.ROW_RECIPE if corrected else experts.ORDINARY_RECIPE)
        if corrected:
            assert metrics[1]["ordinary_heldout_error"] == 9.
            assert metrics[1]["fallback_calibration_nmse"] == .005
            assert metrics[1]["fallback_row_index"] == 3
    else:
        with pytest.raises(ValueError):
            fit.encode(248, names)
    assert fit.fit_down.call_count == count
    if count == 2:
        assert fit.fit_down.call_args.kwargs["ordinary"] is x
    assert fit.score.call_count == (2 if outcome in ("corrected", "second_failure") else 1)
