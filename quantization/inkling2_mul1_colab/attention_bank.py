"""One RAM-owned pending-attention bank; never an extra disk activation spool."""
from __future__ import annotations

import torch


class PendingAttentionBank:
    """Retain BF16 attention in canonical record order until the successor seals.

    Recovery regenerates the bank from its committed incoming frontier and
    the frozen K8 core projections, not from a durable disk duplicate.
    """

    def __init__(self, lengths, *, width=4608, budget_bytes):
        self.lengths = tuple(lengths)
        if (not self.lengths or any(type(n) is not int or n <= 0 for n in self.lengths)
                or type(width) is not int or width <= 0 or type(budget_bytes) is not int):
            raise ValueError("invalid pending attention extent")
        self.width = width
        self.bounds = [0]
        for n in self.lengths:
            self.bounds.append(self.bounds[-1] + n)
        self.bytes = self.bounds[-1] * width * 2
        if self.bytes > budget_bytes:
            raise ValueError("pending attention exceeds explicit host bank budget")
        self.storage = torch.empty((self.bounds[-1], width), dtype=torch.bfloat16, device="cpu")
        self.index, self.sealed = 0, False

    def append(self, index, attention):
        if self.sealed or index != self.index or index >= len(self.lengths):
            raise ValueError("pending attention must append in exact corpus order")
        if attention.dtype != torch.bfloat16 or list(attention.shape) != [self.lengths[index], self.width]:
            raise ValueError("pending attention tensor differs from source geometry")
        if not bool(torch.isfinite(attention).all()):
            raise ValueError("nonfinite pending attention record")
        start, stop = self.bounds[index:index + 2]
        self.storage[start:stop].copy_(attention)
        self.index += 1

    def seal(self):
        if self.index != len(self.lengths):
            raise ValueError("incomplete pending attention bank")
        self.sealed = True

    def read(self, index, *, device="cpu"):
        if not self.sealed or type(index) is not int or not 0 <= index < len(self.lengths):
            raise ValueError("pending attention must be sealed before reading")
        start, stop = self.bounds[index:index + 2]
        return self.storage[start:stop].to(device)


def collect_attention_routes(records, bank, model, layer, hook, router):
    """A repeatable input-frontier pass for InklingRoutes to consume once."""
    for index, state in records:
        attention, _ = model.attention(state, layer, hook)
        pending, latent = model.attention_finish(state, attention, layer)
        bank.append(index, pending.attention)
        yield index, router(model, layer, latent)
    bank.seal()
