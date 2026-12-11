"""The Ergo host input bank that ``routing.py`` builds its routes over.

Kept from the legacy Ergo pipeline only for ``reply_ref.py --family ergo``; item #588 replaces
it with an MCQ Ergo adapter and deletes the rest. The encode-side dataflow (expert sources,
prefetch, spills, slot replay) went with the legacy pipeline (#451).
"""
from __future__ import annotations

import torch


class InputBank:
    """One CPU BF16 bank, immutable ordered record boundaries, reusable transfer."""

    def __init__(self, tokens, width):
        if tokens <= 0 or width <= 0:
            raise ValueError("empty Ergo input bank")
        self.latent = torch.empty((tokens, width), dtype=torch.bfloat16, device="cpu")
        self.offsets = [0]
        self._transfer = None

    def append(self, ordinal, x):
        start = self.offsets[-1]
        end = start + len(x)
        if ordinal != len(self.offsets) - 1 or x.ndim != 2 or x.shape[1] != self.latent.shape[1] or not len(x) or end > len(self.latent):
            raise ValueError("invalid Ergo input bank record")
        if x.dtype != torch.bfloat16:
            raise ValueError("Ergo input bank requires native BF16 rows")
        self.latent[start:end].copy_(x)
        self.offsets.append(end)

    def seal(self):
        if self.offsets[-1] != len(self.latent):
            raise ValueError("incomplete Ergo input bank")
        return self

    @classmethod
    def collect(cls, inputs, tokens, width):
        bank = cls(tokens, width)
        for ordinal, x in inputs:
            bank.append(ordinal, x)
        return bank.seal()

    def records(self, device, *, start=0):
        """Views remain valid until the next record; never retain a device view."""
        capacity = max(b - a for a, b in zip(self.offsets, self.offsets[1:]))
        if self._transfer is None:
            self._transfer = RowTransfer(capacity, self.latent.shape[1], device)
        if self._transfer.device != torch.device(device):
            raise ValueError("Ergo record stream device changed")
        for ordinal in range(start, len(self.offsets) - 1):
            first, last = self.offsets[ordinal:ordinal + 2]
            yield ordinal, self._transfer.copy(self.latent[first:last])

    def release_transfer(self):
        self._transfer = None

    def windows(self, capacity, *, start=0):
        """Whole original records in bounded contiguous windows."""
        ordinal = start
        while ordinal < len(self.offsets) - 1:
            first = self.offsets[ordinal]
            end = ordinal + 1
            if self.offsets[end] - first > capacity:
                raise ValueError("Ergo record exceeds replay tile capacity")
            while end < len(self.offsets) - 1 and self.offsets[end + 1] - first <= capacity:
                end += 1
            yield ordinal, end, first, self.offsets[end]
            ordinal = end


class RowTransfer:
    def __init__(self, capacity, width, device, *, chunk_rows=2048):
        self.device = torch.device(device)
        self.rows = torch.empty((capacity, width), dtype=torch.bfloat16, device=device)
        self.host = torch.empty((min(capacity, chunk_rows), width), dtype=torch.bfloat16,
                                device="cpu", pin_memory=self.device.type == "cuda")

    def copy(self, source):
        if len(source) > len(self.rows) or source.dtype != torch.bfloat16:
            raise ValueError("invalid Ergo transfer extent")
        chunk = len(self.host)
        for offset in range(0, len(source), chunk):
            part = source[offset:offset + chunk]
            pinned = self.host[:len(part)]
            pinned.copy_(part)
            # Blocking transfer: the host chunk may be reused immediately.
            self.rows[offset:offset + len(part)].copy_(pinned)
        return self.rows[:len(source)]
