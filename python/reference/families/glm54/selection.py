"""What the reference's indexers select, with the scores behind it, to compare a server's lists with.

``watch`` records every indexer of a run of the official layers. ``engine_index`` rounds queries and keys as the engine
stores them (FP8, one FP32 scale per query head and per key): a server cannot come closer to the reference than that.
"""
from __future__ import annotations

from contextlib import contextmanager


def fp8(x):
    """``x`` in E4M3 with the scale ``amax / 448`` of its last dimension, rounded to the nearest, ties to even."""
    import torch
    scale = x.abs().amax(-1, keepdim=True) / 448
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    value = (x / scale).float()
    # Three bits behind the leading one; below 2^-6 the steps stay at 2^-9.
    exponent = torch.frexp(value).exponent.clamp(min=-5) - 4
    return torch.ldexp(torch.round(torch.ldexp(value, -exponent)), exponent) * scale


@contextmanager
def engine_index(reference):
    """The queries and keys of all indexers as the engine has them behind the Hadamard step."""
    previous = reference.normalized_hadamard
    reference.normalized_hadamard = lambda x: fp8(previous(x))
    try:
        yield
    finally:
        reference.normalized_hadamard = previous


class Watch:
    """The scores of every indexer that ran, by logical layer: [rows from ``first`` on, tokens], -inf behind a row."""

    def __init__(self, first, length):
        self.first, self.length, self.layer, self.scores = first, length, None, {}

    def before(self, logical):
        """Logical layer ``logical`` runs next."""
        self.layer = logical

    def add(self, scores):
        import torch
        if self.layer is None or scores.shape[0] != 1:
            raise ValueError("a selection of an unknown layer, or of several texts")
        self.scores.setdefault(self.layer, []).append(scores[0].detach().clone())

    def result(self):
        import torch
        out = {}
        for layer, parts in self.scores.items():
            whole, at = torch.full((self.length, self.length), -torch.inf), 0
            for part in parts:
                rows, tokens = min(len(part), self.length - at), min(part.shape[1], self.length)
                whole[at:at + rows, :tokens] = part[:rows, :tokens]
                at += rows
            if at != self.length:
                raise ValueError(f"layer {layer} scored {at} of {self.length} rows")
            # The official code masks with the lowest FP32 number.
            whole.masked_fill_(torch.ones_like(whole, dtype=torch.bool).triu(1), -torch.inf)
            out[layer] = whole[self.first:].numpy()
        return out


@contextmanager
def watch(first, length):
    """Records the indexers of one text of ``length`` tokens; the caller tells the layer with ``before``."""
    from families.mistral_large4 import model
    previous, seen = model.fixed_index_topk, Watch(first, length)

    def topk(scores, k):
        seen.add(scores)
        return previous(scores, k)
    model.fixed_index_topk = topk
    try:
        yield seen
    finally:
        model.fixed_index_topk = previous
