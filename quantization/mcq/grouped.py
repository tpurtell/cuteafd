"""Low-row recovery for a group-limited router, under its own candidate contract.

Additive to ``calibrate``: an adapter whose router keeps only some expert groups per token calls
``grouped_candidate_routes`` where an ungrouped family calls ``calibrate.candidate_routes``, and
names ``CANDIDATE_GAMMA_CONTRACT`` as its ``candidate_gamma_contract``. Nothing here changes the
ungrouped contract, its code path or its bytes.
"""
from __future__ import annotations

import torch

from .calibrate import candidate_routes

CANDIDATE_GAMMA_CONTRACT = "group-eligible-last-ranked-topk-substitution-renormalized-v1"


def group_eligibility(choice, *, groups, topk_group, group_top):
    """``[tokens, experts]`` mask of the experts a group-limited router may select for each token.

    Experts form ``groups`` equal consecutive groups. A group's score is the sum of its
    ``group_top`` largest ranking scores (``choice``, with any correction bias); the token keeps
    its ``topk_group`` best groups.
    """
    tokens, experts = choice.shape
    if (groups <= 0 or experts % groups or not 0 < topk_group <= groups
            or not 0 < group_top <= experts // groups):
        raise ValueError("invalid router group geometry")
    group_scores = choice.reshape(tokens, groups, -1).topk(group_top, dim=-1).values.sum(dim=-1)
    kept = group_scores.topk(topk_group, dim=-1, sorted=False).indices
    valid = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, kept, True)
    return valid.repeat_interleave(experts // groups, dim=1)


def grouped_candidate_routes(scores, choice, ids, *, groups, topk_group, group_top, norm_topk_prob, scale):
    """``calibrate.candidate_routes`` for a group-limited router (``CANDIDATE_GAMMA_CONTRACT``).

    A candidate is admitted only from the token's own eligible groups (``group_eligibility``):
    the next k experts by ranking score among them, each substituted at native rank k. Such a
    route is one the router itself emits when only the candidate's score rises: its group is
    already kept, and a higher score in a kept group never evicts a group. An expert of any other
    group is never a candidate, however high its score. The coefficient is the router's own: the
    candidate's uncorrected score over the sum of the k-1 kept native scores and itself, times
    ``scale`` (the routed scaling factor), so every hypothetical route sums to ``scale`` like a
    native one. A shared expert is outside the routed sum: it is neither a candidate nor part of
    the normalization or the scaling.

    Fails closed on a native route outside its token's eligible groups and on a geometry whose
    eligible groups hold fewer than 2k experts (no documented rule fills the missing ranks).
    """
    eligible = group_eligibility(choice, groups=groups, topk_group=topk_group, group_top=group_top)
    if not bool(eligible.gather(1, ids.long()).all()):
        raise ValueError("a native route lies outside its token's eligible router groups")
    if scores.shape[1] // groups * topk_group < 2 * ids.shape[1]:
        raise ValueError("the eligible router groups hold fewer than 2k experts")
    return candidate_routes(scores, choice.masked_fill(~eligible, -torch.inf), ids, groups=groups,
                            topk_group=topk_group, norm_topk_prob=norm_topk_prob, scale=scale)
