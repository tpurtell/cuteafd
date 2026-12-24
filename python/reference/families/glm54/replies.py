#!/usr/bin/env python3
"""golden.py, and with it the size of what the Sparks would send back.

Takes golden.py's arguments and computes the same bits. Beside them it writes
OUT/replies/layerNNN.json for every logical layer with experts: the routed experts' sum (route
weights with their factor included, without the shared expert) for 1, 2 and 4 Sparks. N Sparks
all compute every chosen expert, each on its own adjacent N-th of the inner width.

NVFP4 replies stop at LIMIT, so each rank's sum has its largest size, its 99.9th percentile
(from every SAMPLE-th row, to BF16 precision), and the share of values, and of rows with any
value, above LIMIT. The texts of the prefix check are not recorded.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import layer_major
from families.glm54 import golden

LIMIT, SAMPLE, SPARKS = 2688.0, 8, 4


def slices(width):
    if width % SPARKS:
        raise ValueError(f"inner width {width} does not divide by {SPARKS}")
    return [slice(i * width // SPARKS, (i + 1) * width // SPARKS) for i in range(SPARKS)]


class Tally:
    """Sizes of one rank's replies over all texts."""

    def __init__(self):
        self.largest, self.values, self.above, self.rows, self.rows_above, self.bins = 0.0, 0, 0, 0, 0, 0

    def add(self, reply):
        import torch
        size = reply.abs()
        over = size > LIMIT
        self.largest = max(self.largest, size.max().item())
        self.values, self.above = self.values + size.numel(), self.above + over.sum().item()
        self.rows, self.rows_above = self.rows + len(size), self.rows_above + over.any(-1).sum().item()
        # A BF16 number's bits ascend with its size, so they are the bins of a histogram.
        bits = size[::SAMPLE].to(torch.bfloat16).reshape(-1).view(torch.int16).long()
        self.bins = self.bins + torch.bincount(bits, minlength=2 ** 15)

    def result(self):
        import torch
        counts = self.bins.cumsum(0)
        at = torch.searchsorted(counts, (counts[-1] * 0.999).ceil().long()).to(torch.int16)
        return {"max": self.largest, "p999": at.reshape(1).view(torch.bfloat16).item(),
                "share_above": self.above / self.values, "share_of_rows_above": self.rows_above / self.rows}


class Replies:
    def __init__(self, family, out):
        self.family, self.out, self.index = family, out, None

    @contextmanager
    def observe(self, module, index):
        """Around one text's forward through one logical layer."""
        experts = getattr(module[0].mlp, "experts", None)
        if experts is None:
            yield None
            return
        if index != self.index:
            self.index, self.texts, self.tallies = index, 0, {n: [Tally() for _ in range(n)] for n in (1, 2, 4)}
        handles = [experts.register_forward_pre_hook(self.begin), experts.register_forward_hook(self.end)]
        self.linear = None
        try:
            yield None
        finally:
            for handle in handles:
                handle.remove()
            self.restore()
        self.texts += 1
        step = self.family.steps[index]
        # After every text; the layer's last one makes it complete.
        layer_major.atomic_json(self.out / f"layer{index:03d}.json", {
            "logical": index, "physical": step.physical, "cycle": step.cycle, "texts": self.texts,
            "rows": self.tallies[1][0].rows, "limit": LIMIT,
            "sparks": {str(n): [t.result() for t in ranks] for n, ranks in self.tallies.items()}})

    def begin(self, experts, args):
        """The official code runs unchanged; each of its down projections is also done in slices."""
        import torch
        import torch.nn.functional as F
        x, chosen, weights = args
        down, self.linear = experts.down_proj, F.linear
        official, plain, parts = F.linear, torch._C._nn.linear, slices(down.shape[-1])
        first, stride = down.data_ptr(), down[0].numel() * down.element_size()
        self.parts = x.new_zeros((SPARKS, *x.shape))

        def linear(value, weight, bias=None):
            result = official(value, weight, bias)
            expert, rest = divmod(weight.data_ptr() - first, stride)
            if 0 <= expert < len(down) and rest == 0:
                rank, token = torch.where((chosen == expert).T)  # the official order of this expert's rows
                share = weights[token, rank, None]
                for part, at in zip(self.parts, parts, strict=True):
                    part.index_add_(0, token, plain(value[:, at], weight[:, at]) * share)
            return result
        F.linear = linear

    def restore(self):
        import torch.nn.functional as F
        if self.linear is not None:
            F.linear, self.linear = self.linear, None

    def end(self, _experts, _args, whole):
        self.restore()
        parts, self.parts = self.parts, None
        if not (parts.sum(0) - whole).norm() <= 1e-4 * whole.norm():
            raise ValueError(f"layer {self.index}: the slices do not add up to the experts' sum")
        for ranks in self.tallies.values():
            for rank, tally in enumerate(ranks):
                width = SPARKS // len(ranks)
                tally.add(whole if len(ranks) == 1 else parts[rank * width:(rank + 1) * width].sum(0))


def recording(run):
    def recorded(a, family, **options):
        previous = family.observe
        family.observe = lambda *_: nullcontext(None)
        if not getattr(a, "_prefix_probe", False):  # the prefix check runs inside the panel's run
            (a.out / "replies").mkdir(parents=True, exist_ok=True)
            family.observe = Replies(family, a.out / "replies").observe
        try:
            return run(a, family, **options)
        finally:
            family.observe = previous
    return recorded


def main():
    layer_major.run = recording(layer_major.run)
    golden.main()


if __name__ == "__main__":
    main()
