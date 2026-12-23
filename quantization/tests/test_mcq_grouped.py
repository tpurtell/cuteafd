"""Group-limited router eligibility and unified smooth global prior contract (CPU)."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import calibrate, grouped


def grouped_batch(tokens=400, groups=8, per_group=16, top_k=8, topk_group=4, seed=11):
    """A group-limited sigmoid router with a correction bias, as the routed layer computes it."""
    g = torch.Generator().manual_seed(seed)
    experts = groups * per_group
    scores = torch.sigmoid(torch.randn(tokens, experts, generator=g) + torch.linspace(2, -4, experts))
    choice = scores + torch.randn(experts, generator=g) * 0.05
    eligible = grouped.group_eligibility(choice, groups=groups, topk_group=topk_group, group_top=2)
    ids = choice.masked_fill(~eligible, -torch.inf).topk(top_k, dim=1, sorted=False).indices
    picked = scores.gather(1, ids)
    gamma = picked / (picked.sum(dim=1, keepdim=True) + 1e-20) * 2.5
    return scores, choice, eligible, ids, gamma


def test_group_eligibility_keeps_the_groups_with_the_best_top_two_sums():
    choice = torch.tensor([[.9, .1, .2, .3, .5, .5, .8, .0],       # groups of two: sums 1.0, .5, 1.0, .8
                           [.1, .1, .9, .0, .2, .3, .4, .4]])      # sums .2, .9, .5, .8
    kept = grouped.group_eligibility(choice, groups=4, topk_group=2, group_top=2)
    assert kept.tolist() == [[True, True, False, False, True, True, False, False],
                             [False, False, True, True, False, False, True, True]]
    # One best expert per group ranks them differently: the rule is part of the contract.
    single = grouped.group_eligibility(choice, groups=4, topk_group=2, group_top=1)
    assert single[0].tolist() == [True, True, False, False, False, False, True, True]
    assert grouped.group_eligibility(choice, groups=1, topk_group=1, group_top=2).all()
    for bad in (dict(groups=3, topk_group=1, group_top=1), dict(groups=4, topk_group=5, group_top=1),
                dict(groups=4, topk_group=2, group_top=3), dict(groups=4, topk_group=0, group_top=1)):
        with pytest.raises(ValueError, match="group geometry"):
            grouped.group_eligibility(choice, **bad)


def test_grouped_routes_use_unified_smooth_global_prior_and_legacy_recovery_is_removed():
    assert not hasattr(grouped, "RECOVERY_CONTRACT")
    assert not hasattr(grouped, "group_eligible_choice")
    scores, _, eligible, ids, gamma = grouped_batch()
    hidden = torch.randn(len(scores), 16, generator=torch.Generator().manual_seed(2))
    bank = calibrate.ExpertBank([(hidden, ids, gamma)], tokens=len(scores), width=16, experts=128, top_k=8,
                                device="cpu", prior_weight=64)
    receipts = list(bank.receipts())
    assert len(receipts) == 128
    for expert in range(128):
        nat_rows, nat_gamma = bank.natural(expert)
        if len(nat_rows):
            assert bool(eligible[nat_rows, expert].all())
            assert bool((ids[nat_rows] == expert).any(dim=1).all())
            assert nat_gamma.shape == (len(nat_rows),)
        row = receipts[expert]
        assert row["natural_rows"] == len(nat_rows)
        assert row["prior_rows"] == 64 and row["identity_rows"] == 0
        assert row["effective_rows"] == len(nat_rows) + 64
        assert row["prior_contract"] == calibrate.PRIOR_CONTRACT
