"""Opt-in additive panel Hessians for a source-only CausalPass."""
from functools import partial
from itertools import groupby

import torch

from . import encode


class _Core:
    """One add per independent sequence. Only the current tranche has a live accumulator."""

    def __init__(self, layout, make, width):
        self.layout, self.make, self.width = layout, make, width
        self.index = 0
        self.active = None
        self.sums = {}

    def add(self, rows):
        if self.index == len(self.layout):
            raise ValueError("extra panel sequence")
        name, count = self.layout[self.index]
        if rows.numel() != count * self.width:
            raise ValueError("panel sequence length changed")
        if self.active is None:
            self.active = self.make(self.width)
        self.active.add(rows)
        self.index += 1
        if self.index == len(self.layout) or self.layout[self.index][0] != name:
            self.sums[name] = self.active.snapshot().cpu(), self.active.count
            self.active = None


def _recover(tranches, expert, variant, deficit):
    """Stable rank sort preserves corpus order within ties. Row indices refer to the full source bank."""
    parts = []
    for name in variant:
        _, group = tranches[name]
        region = group.part(expert)
        parts.append((group.rows[region], group.gamma[region], group.ranks[region]))
    rows, gamma, ranks = (torch.cat(fields) for fields in zip(*parts))
    order = ranks.argsort(stable=True)[:deficit]
    return rows[order], gamma[order], ranks[order]


class PanelCurve:
    """Use prepared C records, optionally followed by private D and E records.

    The sink consumes borrowed tensors synchronously on the caller's stream (possibly concurrent
    expert workers). slice(unit, modules, tranche, H, count, routes) gets natural FP32 sums, even
    for empty experts. routes is (source rows, gamma) or None. variant(unit, modules, name, raw,
    recovery) gets encoder-ready raw Hessians and the selected (source rows, gamma, ranks) or None.
    Core sums are staged on CPU. Each variant owns its matrix and can be normalized independently.
    """

    def __init__(self, records, sink):
        self.records, self.sink = tuple(records), sink
        names = tuple(name for name, _ in groupby(self.records, lambda row: row["tranche"]))
        if names not in (tuple("ABC"), tuple("ABCDE")):
            raise ValueError("expected contiguous A, B, C and optionally D, E")
        self.variants = ("A", "AB", "ABC") + (("AD", "ABDE") if names == tuple("ABCDE") else ())

    def check(self, prompts):
        for record, prompt in zip(self.records, prompts, strict=True):
            if (record["tokens"] != prompt.numel() or prompt.numel() < 2
                    or not torch.equal(prompt.flatten().cpu(), torch.as_tensor(record["input_ids"]))):
                raise ValueError("panel record differs from the source sequence")

    def _layout(self, unit):
        return tuple((row["tranche"], row["tokens"] - int(unit == "mtp")) for row in self.records)

    def routed(self, unit, batches):
        for (_, count), batch in zip(self._layout(unit), batches, strict=True):
            if len(batch[0]) != count:
                raise ValueError("routed panel sequence length changed")
            yield batch

    def lengths(self, unit):
        lengths = {}
        for name, count in self._layout(unit):
            lengths[name] = lengths.get(name, 0) + count
        return lengths

    def factory(self, unit, make):
        return partial(_Core, self._layout(unit), make)

    def core(self, context, capture):
        acc = capture.hessian
        if acc is None:
            acc = context.hessian(next(iter(capture.modules.values())).shape[1])
            for record in capture.rows():
                acc.add(record)
        if acc.index != len(acc.layout):
            raise ValueError("incomplete panel capture")
        for name, (matrix, count) in acc.sums.items():
            self.sink.slice(context.unit, capture.modules, name, matrix, count, None)
        self._compose(context.unit, capture.modules, acc.sums)

    def experts(self, unit, bank, spec, math, contract, experts, native, buffers, workspace, stop=None):
        for expert in experts:
            rows, gamma = bank.natural(expert)
            for stage, parts in enumerate(spec.stages):
                if stop is not None and stop.is_set():
                    return
                modules = {math.name(expert, part): native[expert][part] for part in parts}
                accumulate = partial(encode.expert_sum, bank, weights=native[expert], stage=stage,
                                     width=native[expert][parts[0]].shape[1], math=math, contract=contract,
                                     buffers=buffers, workspace=workspace)
                sums = {}
                start = 0
                for name, (counts, _) in bank.tranches.items():
                    end = start + counts[expert]
                    routes = rows[start:end], gamma[start:end]
                    acc = accumulate(*routes)
                    sums[name] = acc.snapshot(), acc.count
                    del acc
                    self.sink.slice(unit, modules, name, *sums[name], routes)
                    start = end
                self._compose(unit, modules, sums, bank, expert, accumulate)

    def _compose(self, unit, modules, sums, bank=None, expert=None, accumulate=None):
        for variant in self.variants:
            first, count = sums[variant[0]]
            matrix = first.clone()
            for name in variant[1:]:
                matrix.add_(sums[name][0])
                count += sums[name][1]
            recovery, identity = None, 0
            if bank is not None and count < bank.minimum:
                recovery = _recover(bank.tranches, expert, variant, bank.minimum - count)
                rows, gamma, _ = recovery
                if len(rows):
                    matrix.add_(accumulate(rows, gamma).snapshot())
                    count += len(rows)
                identity = bank.minimum - count
                matrix.diagonal().add_(identity)
            if not bool(torch.isfinite(matrix).all()):
                raise ValueError(f"nonfinite panel Hessian for {variant}")
            raw = dict(H=matrix, count=count + identity, identity_rows=identity, finalized=False)
            self.sink.variant(unit, modules, variant, raw, recovery)
