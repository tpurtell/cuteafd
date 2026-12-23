"""Low-row recovery for a group-limited router: eligibility, margin admission and contract (CPU)."""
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


def test_grouped_margin_recovery_admits_only_eligible_tokens_and_ranks_by_margin():
    scores, choice, eligible, ids, gamma = grouped_batch()
    hidden = torch.randn(len(scores), 16, generator=torch.Generator().manual_seed(2))
    cutoff = calibrate.route_cutoff(choice, ids)
    masked_choice = grouped.group_eligible_choice(choice, groups=8, topk_group=4, group_top=2, ids=ids)
    assert torch.equal(masked_choice.isneginf(), ~eligible)

    def grouped_scorer(inputs, cold):
        for chunk in masked_choice[:, cold].split(64):
            yield chunk

    def ungrouped_scorer(inputs, cold):
        for chunk in choice[:, cold].split(64):
            yield chunk

    bank = calibrate.ExpertBank([(hidden, ids, gamma, cutoff)], tokens=len(scores), width=16, experts=128, top_k=8,
                                device="cpu", minimum=64, scorer=grouped_scorer,
                                recovery_contract=grouped.RECOVERY_CONTRACT)
    ungrouped = calibrate.ExpertBank([(hidden, ids, gamma, cutoff)], tokens=len(scores), width=16, experts=128, top_k=8,
                                     device="cpu", minimum=64, scorer=ungrouped_scorer)
    escaped = 0
    for expert in range(128):
        nat_rows, _, rec_rows, identity = bank.selection(expert)
        rec_r, rec_m = bank.recovered(expert)
        assert torch.equal(rec_r, rec_rows)
        if len(rec_rows):
            # Every recovered token must keep this expert's group and not be a native hit.
            assert bool(eligible[rec_rows, expert].all())
            assert not bool((ids[rec_rows] == expert).any())
            expected_margins = choice[rec_rows, expert] - cutoff[rec_rows]
            torch.testing.assert_close(rec_m, expected_margins, rtol=0, atol=0)
            # Check exact brute-force ordering of eligible unrouted tokens.
            nat_set = set(nat_rows.tolist())
            pool = [t for t in range(len(scores)) if eligible[t, expert] and t not in nat_set]
            ranked = sorted(pool, key=lambda t: (-float(choice[t, expert] - cutoff[t]), t))
            deficit = 64 - len(nat_rows)
            assert rec_rows.tolist() == ranked[:deficit]
            assert identity == max(0, deficit - len(pool))
            # Check whether ungrouped recovery would have picked an ineligible token for this expert.
            u_rows, _ = ungrouped.recovered(expert)
            escaped += int((~eligible[u_rows, expert]).sum())
    assert escaped > 0


def test_grouped_choice_reduces_to_ungrouped_for_one_group_and_fails_closed():
    scores, choice, eligible, ids, _ = grouped_batch()
    one_group = grouped.group_eligible_choice(choice, groups=1, topk_group=1, group_top=2, ids=ids)
    assert torch.equal(one_group, choice)
    stray = ids.clone()
    stray[5, 0] = int((~eligible[5]).nonzero()[0])
    with pytest.raises(ValueError, match="outside its token's eligible router groups"):
        grouped.group_eligible_choice(choice, groups=8, topk_group=4, group_top=2, ids=stray)
    assert grouped.RECOVERY_CONTRACT == "group-eligible-router-margin-top-deficit-normalized-blend-v2"
    assert grouped.RECOVERY_CONTRACT != calibrate.RECOVERY_CONTRACT
