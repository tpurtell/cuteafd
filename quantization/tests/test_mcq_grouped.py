"""Low-row recovery for a group-limited router: eligibility, candidates and their coefficients (CPU)."""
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
    return scores, choice, eligible, ids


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


def test_grouped_candidates_stay_in_the_tokens_groups_and_carry_the_routers_coefficient():
    scores, choice, eligible, ids = grouped_batch()
    arguments = dict(groups=8, topk_group=4, group_top=2, norm_topk_prob=True, scale=2.5)
    near, gamma = grouped.grouped_candidate_routes(scores, choice, ids, **arguments)
    assert near.dtype == torch.int32 and near.shape == ids.shape == gamma.shape
    assert bool(eligible.gather(1, near.long()).all())
    escaped = 0
    for token in range(len(scores)):
        native = set(ids[token].tolist())
        pool = [e for e in range(128) if eligible[token, e] and e not in native]
        ranked = sorted(pool, key=lambda e: -float(choice[token, e]))[:8]
        assert near[token].tolist() == ranked
        # Each candidate replaces the last-ranked native route; the route still sums to the scale.
        order = sorted(native, key=lambda e: -float(choice[token, e]))
        kept = scores[token, order[:-1]].sum()
        for slot, expert in enumerate(ranked):
            expected = scores[token, expert] / (kept + scores[token, expert] + 1e-20) * 2.5
            torch.testing.assert_close(gamma[token, slot], expected)
            renormalized = scores[token, order[:-1]] / (kept + scores[token, expert] + 1e-20) * 2.5
            torch.testing.assert_close(renormalized.sum() + gamma[token, slot], torch.tensor(2.5))
        outside = [e for e in range(128) if not eligible[token, e]]
        escaped += max(float(choice[token, e]) for e in outside) > float(choice[token, ranked[-1]])
    # The rule matters: for some tokens an expert of an unkept group outranks an admitted candidate,
    # and the ungrouped contract would have taken it.
    assert escaped
    ungrouped, _ = calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=True, scale=2.5)
    assert not bool(eligible.gather(1, ungrouped.long()).all())
    plain = grouped.grouped_candidate_routes(scores, choice, ids, **dict(arguments, norm_topk_prob=False, scale=1.0))
    assert torch.equal(plain[0], near) and torch.equal(plain[1], scores.gather(1, near.long()))


def test_grouped_candidates_reduce_to_the_ungrouped_contract_for_one_group_and_fail_closed():
    g = torch.Generator().manual_seed(3)
    for count in (300, 250, 150):
        scores = torch.sigmoid(torch.randn(count, 40, generator=g) + torch.linspace(3, -6, 40))
        choice = scores + torch.randn(40, generator=g) * 0.05
        ids = choice.topk(8, dim=1, sorted=False).indices
        ours = grouped.grouped_candidate_routes(scores, choice, ids, groups=1, topk_group=1, group_top=2,
                                                  norm_topk_prob=True, scale=2.5)
        theirs = calibrate.candidate_routes(scores, choice, ids, norm_topk_prob=True, scale=2.5)
        assert torch.equal(ours[0], theirs[0]) and torch.equal(ours[1], theirs[1])
    scores, choice, eligible, ids = grouped_batch()
    arguments = dict(groups=8, topk_group=4, group_top=2, norm_topk_prob=True, scale=2.5)
    stray = ids.clone()
    stray[5, 0] = int((~eligible[5]).nonzero()[0])
    with pytest.raises(ValueError, match="outside its token's eligible router groups"):
        grouped.grouped_candidate_routes(scores, choice, stray, **arguments)
    # Eight routes from one kept group of sixteen leave eight candidates; from one of eight, none.
    narrow = grouped_batch(groups=8, per_group=8, top_k=8, topk_group=1)
    with pytest.raises(ValueError, match="fewer than 2k experts"):
        grouped.grouped_candidate_routes(narrow[0], narrow[1], narrow[3], groups=8, topk_group=1, group_top=2,
                                           norm_topk_prob=True, scale=2.5)
    assert grouped.CANDIDATE_GAMMA_CONTRACT == "group-eligible-last-ranked-topk-substitution-renormalized-v1"
    assert grouped.CANDIDATE_GAMMA_CONTRACT != calibrate.CANDIDATE_GAMMA_CONTRACT
