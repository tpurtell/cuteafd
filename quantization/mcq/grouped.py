"""Group-limited router eligibility mask (used by Ling-3.2-flash native routing)."""
from __future__ import annotations

import torch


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
