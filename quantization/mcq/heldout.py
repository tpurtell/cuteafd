"""Held-out records beside a pass, in forwards, expert banks and expert chunks of their own.

A calibration record must never share a batch with one of these: a BF16 product rounds by its number of rows, so a
shared chunk would change calibration bytes. ``SourceForward`` is one unit's source forward over an adapter's own
records. ``Carried`` takes a few held-out records through a whole pass that way, and at the first unit of every layer
kind (``adapters.first_units``) saves what each quantized projection sees: its input rows and its source weight.
``verify.heldout`` measures packed bytes against them, during the run and after it, without another forward.
"""
from __future__ import annotations

from pathlib import Path
import shutil

import torch

from . import calibrate, encode, journal as journaling
from .adapters import first_units

ROWS = "rows"


class Captures:
    """The held-out view of one unit, durable under ``directory``: one record per shared input, its rows and the source
    weight of every projection that reads them, by name."""

    def __init__(self, directory):
        self.directory = Path(directory)
        shutil.rmtree(self.directory, ignore_errors=True)
        self.store = journaling.RecordStore(self.directory, durable=True)

    def add(self, rows, weights):
        self.store.append({ROWS: rows, **weights})

    def complete(self):
        self.store.complete()

    @staticmethod
    def load(directory, device):
        """``(rows, {projection: source weight})`` per shared input."""
        for _, record in journaling.RecordStore.load(directory).records(device=device):
            yield record.pop(ROWS), record


class SourceForward:
    """One unit's source forward over ``adapter``'s own records: ``build`` (and ``gather``) from the unit's leases,
    ``dense`` up to the routed layer's input, ``expert`` for every expert in ascending order, then ``finish``."""

    def __init__(self, adapter, unit, edge, scratch, device, captures=None, *, persistent=None):
        self.adapter, self.unit, self.captures = adapter, unit, captures
        self.context = calibrate.UnitContext(unit, torch.device(device), edge, scratch, persistent=persistent)
        self.spec = adapter.expert_groups(unit)
        self.module = self.bank = self.reducer = self.witness = None

    def build(self, tensors):
        self.module = self.adapter.build(self.unit, tensors, self.context)

    def gather(self, tensors):
        self.adapter.gather(self.module, tensors, self.context)

    @torch.inference_mode()
    def dense(self):
        for capture in self.adapter.stages(self.module, self.context):
            if self.captures is not None:
                self.captures.add(torch.cat([rows.reshape(-1, rows.shape[-1]) for rows in capture.rows()]),
                                  capture.modules)
        if self.spec is None:
            return
        spec = self.spec
        self.bank = calibrate.ExpertBank(
            self.adapter.routes(self.module, self.context), tokens=self.adapter.tokens(self.unit), width=spec.width,
            experts=spec.count, top_k=spec.top_k, device=self.context.device, input_dtype=spec.input_dtype,
            prior_weight=0)
        self.reducer = self.bank.reducer(result_device="cpu" if spec.reduce_on_cpu else None)
        if self.captures is not None:
            # The expert with the most real held-out rows.
            bounds = self.bank.native.bounds
            self.witness = max(range(spec.count), key=lambda e: (bounds[e + 1] - bounds[e], -e))

    @torch.inference_mode()
    def expert(self, expert, weights, *, math, buffers, workspace):
        if expert == self.witness:
            rows, gamma = self.bank.natural(expert)
            for stage, parts in enumerate(self.spec.stages):
                offset, chunks = 0, []
                for chunk in self.bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
                    chunks.append(math.capture(stage, chunk, weights, gamma[offset:offset + len(chunk)], workspace).clone())
                    offset += len(chunk)
                if not chunks:
                    raise ValueError(f"{self.unit} routes no held-out row to any expert")
                self.captures.add(torch.cat(chunks), {math.name(expert, part): weights[part] for part in parts})
        self.reducer.add(expert, encode.replay_expert(self.bank, expert, weights, math=math, buffers=buffers,
                                                      workspace=workspace))

    @torch.inference_mode()
    def finish(self):
        combined = None if self.reducer is None else self.reducer.finish()
        late = getattr(self.adapter, "late_stages", None)
        if self.captures is not None and combined is not None and late is not None:
            for capture in late(self.module, self.context, combined):
                self.captures.add(torch.cat(list(capture.rows())), capture.modules)
        yield from self.adapter.finish(self.module, self.context, combined, self.bank)
        if self.captures is not None:
            self.captures.complete()


class Carried:
    """``adapter``'s held-out records through a whole pass. ``directory`` holds the saved inputs of each kind's first
    unit (``directory/<unit>``) and the records' rolling boundary (``directory/edge/<unit>``), which is durable before
    its unit seals: a resumed pass goes on from the boundary of the last sealed unit."""

    def __init__(self, adapter, journal, directory, device):
        self.adapter, self.journal, self.directory, self.device = adapter, journal, Path(directory), device
        self.first = frozenset(first_units(adapter))

    def _edge(self, unit):
        return self.directory / "edge" / unit

    def begin(self, unit):
        journal, previous = self.journal, self.journal.edge_unit

        def edge(*keys, start=0, stop=None):
            if previous is None:
                raise ValueError("no held-out boundary yet")
            return journaling.RecordStore.load(self._edge(previous), verify=journal.resumed).records(
                *keys, start=start, stop=stop, device=self.device)
        return SourceForward(self.adapter, unit, edge, lambda name: journal.scratch(unit, f"heldout-{name}"), self.device,
                             Captures(self.directory / unit) if unit in self.first else None,
                             persistent=lambda name: self.directory / "stores" / name)

    def finish(self, forward):
        directory = self._edge(forward.unit)
        shutil.rmtree(directory, ignore_errors=True)
        boundary = journaling.RecordStore(directory, durable=True)
        for record in forward.finish():
            boundary.append(record)
        boundary.complete()

    def sealed(self, unit):
        edge_dir = self.directory / "edge"
        if edge_dir.exists():
            for path in edge_dir.iterdir():
                if path.name != unit:
                    shutil.rmtree(path)
        on_sealed = getattr(self.adapter, "on_sealed", None)
        if on_sealed is not None:
            on_sealed(unit, calibrate.UnitContext(
                unit, torch.device(self.device), None, None,
                persistent=lambda name: self.directory / "stores" / name))

    def cleanup_sealed(self, units, edge_unit):
        """Idempotent startup cleanup for already-sealed units after a crash between seal and cleanup."""
        edge_dir = self.directory / "edge"
        if edge_dir.exists() and edge_unit is not None:
            for path in edge_dir.iterdir():
                if path.name != edge_unit:
                    shutil.rmtree(path)
        on_sealed = getattr(self.adapter, "on_sealed", None)
        if on_sealed is not None:
            for unit in units:
                on_sealed(unit, calibrate.UnitContext(
                    unit, torch.device(self.device), None, None,
                    persistent=lambda name: self.directory / "stores" / name))
