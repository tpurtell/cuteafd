"""The Hy4 reference's parity check follows the official router on a tie for the last expert place, and only there."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from families.hy4_flash import golden, model  # noqa: E402

CONFIG = SimpleNamespace(n_group=1, topk_group=1, num_experts_per_tok=2, norm_topk_prob=True, routed_scaling_factor=1.0)


@pytest.mark.parametrize("gap,follows", [(3e-8, True), (1e-3, False)])
def test_only_a_tie_follows_the_official_router(gap, follows):
    scores = torch.tensor([[0.9, 0.5 + gap, 0.5, 0.1]], dtype=torch.float32)
    weights = {"mlp.gate.weight": torch.logit(scores).T, "mlp.gate.e_score_correction_bias": torch.zeros(4)}
    x, ties, own = torch.ones(1, 1), [], model.routing
    assert sorted(own(x, weights, CONFIG)[0][0].tolist()) == [0, 1]
    with golden.official_ties({"official_experts": torch.tensor([[2, 0]])}, ties):
        ids, probs = model.routing(x, weights, CONFIG)
    assert model.routing is own
    assert sorted(ids[0].tolist()) == ([0, 2] if follows else [0, 1])
    assert len(ties) == follows and probs.sum().item() == pytest.approx(1.0)


@pytest.mark.parametrize("independent,official", [([0, 3], [0, 1]), ([0, 1], [2, 1])])
def test_non_ties_survive_a_worse_independent_pick_or_equal_minima(monkeypatch, independent, official):
    scores = torch.tensor([[0.9, 0.5, 0.5, 0.1]])
    weights = {"mlp.gate.weight": torch.logit(scores).T, "mlp.gate.e_score_correction_bias": torch.zeros(4)}
    ids = torch.tensor([independent])
    probs = scores.gather(1, ids)
    monkeypatch.setattr(model, "routing", lambda x, w, c: (ids, probs))
    ties = []
    with golden.official_ties({"official_experts": torch.tensor([official])}, ties):
        actual, weights_out = model.routing(torch.ones(1, 1), weights, CONFIG)
    assert torch.equal(actual, ids) and torch.equal(weights_out, probs)
    assert not ties
