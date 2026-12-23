"""Low-row recovery for a group-limited router, under its own recovery contract.

Additive to ``calibrate``: an adapter whose router keeps only some expert groups per token uses
``group_eligibility`` / ``group_eligible_choice`` inside its ``cold_scores`` scorer so cold-expert
margin recovery admits only tokens where the expert's group is kept, and names ``RECOVERY_CONTRACT``
as its ``recovery_contract``. Nothing here changes the ungrouped contract, its code path or its bytes.
"""
from __future__ import annotations

import torch

RECOVERY_CONTRACT = "group-eligible-router-margin-top-deficit-normalized-blend-v2"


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


def group_eligible_choice(choice, *, groups, topk_group, group_top, ids=None):
    """Mask ``choice`` to ``-inf`` outside each token's eligible router groups (``RECOVERY_CONTRACT``).

    When ``ids`` is provided, fails closed if any native route lies outside its token's eligible groups.
    """
    eligible = group_eligibility(choice, groups=groups, topk_group=topk_group, group_top=group_top)
    if ids is not None and not bool(eligible.gather(1, ids.long()).all()):
        raise ValueError("a native route lies outside its token's eligible router groups")
    return choice.masked_fill(~eligible, -torch.inf)
