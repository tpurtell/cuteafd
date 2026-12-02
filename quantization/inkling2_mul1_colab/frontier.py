"""Stable Inkling attention-residual frontier ownership for segmented Colab runs.

The native reference appends the incoming partial at layers 0,6,...,42 and
otherwise carries old block tensors unchanged. The caller writes only the new
partial stage and durably commits its output group before publishing this
small manifest. Completed blocks are immutable aliases, never duplicated.
"""
from __future__ import annotations

from dataclasses import dataclass

HIDDEN = 4608
BLOCK_SIZE = 6
LAYERS = 48
BF16_BYTES = 2


def stage(layer):
    if type(layer) is not int or not 0 <= layer <= LAYERS:
        raise ValueError("invalid frontier layer")
    return f"boundary-{layer:03d}"


@dataclass(frozen=True)
class Frontier:
    next_layer: int
    partial: str
    blocks: tuple[str, ...]

    @classmethod
    def initial(cls):
        return cls(0, stage(0), ())

    def validate(self):
        if self.partial != stage(self.next_layer):
            raise ValueError("partial stage differs from frontier")
        expected = tuple(stage(i) for i in range(0, self.next_layer, BLOCK_SIZE))
        if self.blocks != expected:
            raise ValueError("completed residual block aliases differ")
        return self

    def advance(self):
        self.validate()
        if self.next_layer == LAYERS:
            raise ValueError("target frontier already complete")
        blocks = self.blocks
        if self.next_layer % BLOCK_SIZE == 0:
            blocks += (self.partial,)
        changed = Frontier(self.next_layer + 1, stage(self.next_layer + 1), blocks).validate()
        # Retire only after the caller has durably committed the new group and
        # frontier. A block boundary retains the prior partial by reference.
        obsolete = () if self.partial in changed.blocks else (self.partial,)
        return changed, obsolete

    def required_stages(self):
        return (*self.blocks, self.partial)

    def as_dict(self):
        self.validate()
        return {"next_layer": self.next_layer, "partial": self.partial, "blocks": list(self.blocks)}

    @classmethod
    def from_dict(cls, value):
        if set(value) != {"next_layer", "partial", "blocks"}:
            raise ValueError("unexpected frontier manifest fields")
        return cls(value["next_layer"], value["partial"], tuple(value["blocks"])).validate()


def frontier_payload_bytes(tokens, frontier, *, include_successor=False):
    """Exact BF16 tensor payload, excluding file headers and other owners."""
    if type(tokens) is not int or tokens <= 0:
        raise ValueError("expected actual calibration token count")
    count = len(frontier.validate().required_stages()) + int(include_successor)
    return tokens * HIDDEN * BF16_BYTES * count
