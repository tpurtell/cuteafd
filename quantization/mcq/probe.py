"""The layer probe: one layer of every kind, alone, before a run.

It answers two questions for the cost of a few layers, however many the model has: does the calibration path compute
what the vendor's forward computes, and does the largest work of the run fit this card. Real weights, made-up input:
token ids drawn from the corpus with a fixed seed, through the checkpoint's own embedding, scaled to the size the stream
has where the layer sits. No earlier layer runs.

For each kind (``Adapter.kind``), on its first unit:

- arithmetic: one record of ``Adapter.reference_tokens`` through the pass's path and through the vendor's forward, bit for
  bit where ``Adapter.exact`` says so, within ``reference_bar`` elsewhere. What the layer adds is compared as well as its
  output: late in a model the stream is much larger than the increment and would hide an error in it;
- memory: the corpus's two longest records at once, with the core Hessians, ``ROUNDS`` times, then the layer's two
  largest core encodes side by side. The head's encode is left out: no input bank is held then, and it takes minutes.

Once, on the routed kind with the largest experts: the input bank at the corpus's full size and ``EXPERT_ROUNDS`` rounds of
expert groups on every worker (a group takes minutes on the larger families). The caller admits the run's working set from a calculation first (``profiles.admit``), so a bank
that cannot fit is refused before anything is allocated.

Refused: an arithmetic difference (after every kind has been probed, so one probe names them all), an allocation past the
cap, allocated memory that still grows by more than ``GROWTH`` of the cap (of the card without one) in the last round, and
reserved memory that comes within ``MARGIN`` of it. Reserved memory that grows alone is noted in the receipt: the allocator
holds on to blocks, and which ones varies from round to round.
"""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from itertools import cycle, islice
import json
import math
from pathlib import Path
import shutil
import sys
import time

import torch

from . import calibrate, encode, heldout, journal as journaling, profiles
from .adapters import first_units

RECEIPT = "probe.json"
ROUNDS = 3
EXPERT_ROUNDS = 2
GROWTH = .02
MARGIN = 3 << 30
SEED = 853


def nmse(actual, expected):
    """Squared error over reference energy, summed in FP64."""
    expected = expected.double()
    return float((actual.double() - expected).square().sum() / expected.square().sum().clamp_min(1e-300))


def _compare(unit, inputs, ours, theirs, exact, bar):
    """The two forwards' records of one unit, and what the unit added to ``inputs`` in each where they differ (None: they do
    not, or a drafter's output has other rows than its input). The increment's bar also allows the rounding of the two additions to the
    stream, each a uniform error of one step of the stream's type."""
    if len(ours) != len(theirs):
        raise ValueError(f"{unit} differs from the vendor forward: {len(ours)} records against {len(theirs)}")
    worst, increment, equal = 0.0, None, True
    for index, (entry, record, reference) in enumerate(zip(inputs, ours, theirs)):
        for key, value in reference.items():
            actual = record.get(key)
            if actual is None or actual.shape != value.shape or actual.dtype != value.dtype:
                raise ValueError(f"{unit} differs from the vendor forward: record {index} {key} geometry")
            if torch.equal(actual, value):
                continue
            equal = False
            error = nmse(actual, value) if value.is_floating_point() else float("inf")
            worst = max(worst, error)
            if exact or not error <= bar:
                raise ValueError(f"{unit} differs from the vendor forward: record {index} {key} "
                                 f"NMSE {error:.3e}" + ("" if exact else f" exceeds {bar:.0e}"))
            if key != "hidden" or entry[key].shape != value.shape:
                continue
            stream, start = value.double(), entry[key].double()
            ratio = float(stream.square().sum() / (stream - start).square().sum().clamp_min(1e-300))
            allowed = bar + ratio * torch.finfo(value.dtype).eps ** 2 / 6
            error = nmse(actual.double() - start, stream - start)
            increment = max(increment or 0.0, error)
            if not error <= allowed:
                raise ValueError(f"{unit} differs from the vendor forward: record {index} adds an increment at NMSE "
                                 f"{error:.3e}, over {allowed:.1e}")
    return dict(exact=exact, equal=equal, nmse=worst, increment_nmse=increment, records=len(ours))


class _Memory:
    """One step's peaks on the card (nothing on the host), and whether its memory keeps growing."""

    def __init__(self, device):
        self.device, self.on, self.samples = device, device.type == "cuda", []
        if self.on:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

    def sample(self):
        if self.on:
            self.samples.append((torch.cuda.memory_allocated(self.device), torch.cuda.memory_reserved(self.device)))

    def close(self, what, per_round=1):
        if not self.on:
            return None
        rounds = [list(zip(*self.samples[start:start + per_round])) for start in range(0, len(self.samples), per_round)]
        # A round's floor of allocated memory: at each sample the other workers hold a group of their own.
        allocated, reserved = [min(held) for held, _ in rounds], [max(held) for _, held in rounds]
        limit = profiles.gpu_cap(self.device) or torch.cuda.get_device_properties(self.device).total_memory

        def grows(held):
            return len(held) > 1 and held[-1] - max(held[:-1]) > GROWTH * limit
        row = dict(peak_allocated=torch.cuda.max_memory_allocated(self.device),
                   peak_reserved=torch.cuda.max_memory_reserved(self.device), allocated_by_round=allocated,
                   reserved_by_round=reserved, reserved_grew=grows(reserved))
        if grows(allocated):
            raise MemoryError(f"{what}: allocated GPU memory still grows in round {len(rounds)}: "
                              f"{[f'{value / 2**30:.2f}' for value in allocated]} GiB")
        if row["peak_reserved"] > limit - MARGIN:
            raise MemoryError(f"{what}: reserved GPU memory reached {row['peak_reserved'] / 2**30:.2f} of "
                              f"{limit / 2**30:.2f} GiB")
        return row


def _probe_scorer(base_scorer, *, tokens, source_tokens):
    """Wrap an adapter's cold-expert scorer for the probe's cycled bank.

    Bank-backed scorers already receive the full ``inputs`` tensor of length ``tokens`` and must
    cover every row in a single pass (never cycling a truncated prefix). Context-backed scorers
    (``context_backed=True``, such as NemoChonk's pre-latent router input) stream from the probe's
    ``source_tokens`` long-record context and are cycled only after verifying that every pass covers
    ``source_tokens`` rows exactly.
    """
    if getattr(base_scorer, "context_backed", False):
        if type(source_tokens) is not int or source_tokens <= 0:
            raise ValueError("context-backed cold_scores requires positive source_tokens")

        def cycled(inputs, cold):
            left = tokens
            while left > 0:
                pass_rows = 0
                for chunk in base_scorer(inputs, cold):
                    n = len(chunk)
                    if n <= 0:
                        raise ValueError("context-backed cold_scores yielded an empty chunk")
                    pass_rows += n
                    if pass_rows > source_tokens:
                        raise ValueError(
                            f"context-backed cold_scores emitted {pass_rows} rows (expected {source_tokens})")
                    if left > 0:
                        take = chunk[:left]
                        yield take
                        left -= len(take)
                if pass_rows != source_tokens:
                    raise ValueError(
                        f"context-backed cold_scores emitted {pass_rows} rows (expected {source_tokens})")
        return cycled

    def single_pass(inputs, cold):
        emitted = 0
        for chunk in base_scorer(inputs, cold):
            n = len(chunk)
            if n <= 0 or emitted + n > tokens:
                raise ValueError(
                    f"bank-backed cold_scores emitted invalid row count (emitted={emitted + n}, expected={tokens})")
            yield chunk
            emitted += n
        if emitted != tokens:
            raise ValueError(f"bank-backed cold_scores emitted {emitted} rows for {tokens} tokens")
    return single_pass


class _Probe:
    def __init__(self, adapter_class, source, records, work, *, outputs, contract, profile, device, workers, options):
        self.source, self.work, self.device = source, Path(work), torch.device(device)
        self.contract, self.workers = contract, workers
        rows = [torch.as_tensor(row, dtype=torch.int64).reshape(-1) for row in records]
        pool, generator = torch.cat(rows), torch.Generator().manual_seed(SEED)
        self.tokens, lengths = len(pool), sorted(map(len, rows))[-2:]

        def made_up(length):
            return pool[torch.randint(len(pool), (length,), generator=generator)]
        reference = adapter_class(source, [], **options).reference_tokens
        self.short = adapter_class(source, [made_up(reference)], **options)
        self.long = adapter_class(source, [made_up(length) for length in lengths], **options)
        journal = journaling.Journal(self.work / "journal", self.work / "output", dict(probe=source.identity()), [])
        self.causal = calibrate.CausalPass(self.long, None, journal, outputs, contract=contract, profile=profile,
                                           device=self.device, workers=workers)
        self.units = first_units(self.long)
        self.decoder = self.long.units()[1:1 + self.long.layers]
        routed = [unit for unit in self.units if self.long.expert_groups(unit) is not None]
        self.widest = max(routed, key=lambda unit: sum(read.nbytes for read in self._reads(unit)[1]), default=None)
        self.step = "the embedding"
        self.increment = 0.0         # RMS of what the last decoder kind added
        self.differences = []
        self._embed()

    # Records, leases and forwards.
    def _reads(self, unit):
        """(The core and native reads, the expert groups) of one unit."""
        plan = self.long.read_plan(unit)
        groups = [read for read in plan[1:] if not read.native]
        return [read for read in plan if read not in groups], groups

    def _leases(self, reads, name):
        with self.source.open(reads, self.work / "prefetch" / name) as prefetcher:
            for read in reads:
                with prefetcher.take(read.id) as lease:
                    yield lease.tensors
                    if self.device.type == "cuda":
                        torch.cuda.synchronize(self.device)      # the copies out of the lease

    def _store(self, name, records, factor=1.0):
        store = journaling.RecordStore(self.work / "records" / name, durable=False)
        for record in records:
            store.append(dict(record, hidden=record["hidden"] * factor))
        store.complete()
        return store

    def _edge(self, store):
        return lambda *keys, start=0: store.records(*keys, start=start, device=self.device)

    def _scratch(self, name):
        return journaling.RecordStore(self.work / "scratch" / str(time.monotonic_ns()) / name, durable=False)

    def _build(self, unit, *adapters):
        """One forward per adapter, all built from the same leases."""
        forwards = [heldout.SourceForward(adapter, unit, None, self._scratch, self.device) for adapter in adapters]
        for index, tensors in enumerate(self._leases(self._reads(unit)[0], f"{unit}-core")):
            for forward in forwards:
                forward.gather(tensors) if index else forward.build(tensors)
        return forwards

    def _embed(self):
        unit = self.long.units()[0]
        short, long = self._build(unit, self.short, self.long)
        self.records = self._store("embed-short", short.finish()), self._store("embed-long", long.finish())
        self.embedded = self._rms(record["hidden"] for _, record in self.records[0].records())

    @staticmethod
    def _rms(values):
        return math.sqrt(sum(float(value.double().square().mean()) for value in values))

    # One kind.
    def unit(self, unit):
        started, layer, groups = time.monotonic(), unit in self.decoder, self._reads(unit)[1]
        row = dict(unit=unit, kind=self.long.kind(unit))
        self.step = f"{unit} ({row['kind']}), one record against the vendor forward"
        theirs, ours, large = self._build(unit, self.short, self.short, self.long)
        for tensors in self._leases(groups, f"{unit}-reference") if groups else ():
            self.short.load_experts(theirs.module, tensors)
        if layer:
            # Once on the embedding itself: the size of what this kind adds. Pre-norm layers add increments whose size
            # does not depend on the stream's, so the stream grows with the square root of the layers before.
            theirs.context.edge = self._edge(self.records[0])
            self.increment = self._rms(
                output["hidden"].double() - record["hidden"].double() for output, (_, record) in
                zip(self.short.reference(unit, theirs.module, theirs.context), theirs.context.edge("hidden")))
        short, long = self.records
        if layer or unit == "head":
            before = self.long.units().index(unit) - 1
            row["input_scale"] = math.sqrt(1 + before * (self.increment / self.embedded) ** 2)
            short, long = (self._store(f"{unit}-{name}", (record for _, record in store.records()), row["input_scale"])
                           for name, store in (("short", short), ("long", long)))
        theirs.context.edge = ours.context.edge = self._edge(short)
        limits = getattr(self.short, "act_limits", None)
        if limits is not None and layer:
            row["limit_scale"] = limits(theirs.module, theirs.context)
            limits(ours.module, ours.context, row["limit_scale"])
        reference = [self._host(record) for record in self.short.reference(unit, theirs.module, theirs.context)]
        theirs.module = None
        result = self._ours(ours, groups)
        try:
            row["arithmetic"] = _compare(unit, [record for _, record in short.records()], result, reference,
                                         self.short.exact(unit), self.short.reference_bar)
        except ValueError as error:
            row["arithmetic"] = str(error)
            self.differences.append(str(error))
        del ours, reference

        self.step = f"{unit} ({row['kind']}), the two longest records and their core encodes"
        memory = _Memory(self.device)
        for _ in range(ROUNDS):
            captures = context = None
            context = calibrate.UnitContext(unit, self.device, self._edge(long), self._scratch,
                                            hessian=self.causal._accumulator)
            captures = self.causal.captures(large.module, context, dict(hessians={}))
            memory.sample()
        core = self._encodes(captures if unit != "head" else [], unit == self.widest)
        del captures
        if unit == self.widest:
            row["memory"] = memory.close(self.step)
            self.step = f"{unit}, the input bank of {self.tokens} rows and {self.workers} workers' expert groups"
            row["experts"] = self._experts(large, context, core, groups)
        else:
            for _ in core.results() if core is not None else ():
                pass
            row["memory"] = memory.close(self.step)
        if unit == "head":
            # A drafter reads what the head hands it.
            self.records = (self._store("drafter-short", result),
                            self._store("drafter-long", self.long.finish(large.module, context, None, None)))
        shutil.rmtree(self.work / "scratch", ignore_errors=True)
        row["seconds"] = round(time.monotonic() - started, 1)
        return row

    @staticmethod
    def _host(record):
        return {key: value.cpu() for key, value in record.items()}

    def _ours(self, forward, groups):
        """The pass's own arithmetic of one unit, every expert included."""
        forward.dense()
        if groups:
            spec, experts = forward.spec, iter(range(forward.spec.count))
            arithmetic = self.short.expert_math(forward.module, forward.context)
            buffers, workspace = encode.GatherBuffers.allocate(spec, self.device), arithmetic.workspace(self.device)
            for tensors in self._leases(groups, f"{forward.unit}-ours"):
                for expert in islice(experts, spec.group_size):
                    weights = {part: value.to(self.device, copy=True)
                               for part, value in arithmetic.weights(tensors, expert).items()}
                    forward.expert(expert, weights, math=arithmetic, buffers=buffers, workspace=workspace)
        return [self._host(record) for record in forward.finish()]

    def _bank_geometry(self, spec):
        return dict(tokens=self.tokens, width=spec.width, top_k=spec.top_k, input_dtype=spec.input_dtype)

    def _encodes(self, captures, beside_bank):
        """The two largest core matrices, encoded as the pass encodes a unit's: every codebook and width, two at once."""
        largest = sorted(((weight.numel(), -index, name) for index, (modules, *_) in enumerate(captures)
                          for name, weight in modules.items()), reverse=True)[:2]
        jobs = []
        for _, index, name in largest:
            modules, raw, widths = captures[-index]
            width_for = {name: widths[name]} if isinstance(widths, dict) else widths
            jobs.append(({name: modules[name]}, raw, width_for))
        if not jobs:
            return None
        if beside_bank:
            spec = self.long.expert_groups(self.widest)
            reserve = calibrate.ExpertBank.device_bytes(
                **self._bank_geometry(spec), experts=spec.count,
                minimum=calibrate.min_expert_rows(self.contract, spec.width), chunk_rows=spec.chunk_rows)
        else:
            reserve = 0
        return encode.CoreEncodes(jobs, self.device, codecs=self.causal.codecs, reserve=reserve)

    def _experts(self, forward, context, core, groups):
        """The bank at the corpus's full size, made of the long records' rows and routes again and again, beside the
        core encodes as in the pass, then ``EXPERT_ROUNDS`` rounds of expert groups on every worker."""
        memory, spec = _Memory(self.device), forward.spec
        if core is not None and not core.parallel:
            for _ in core.results():
                pass
            core = None
        batches = [tuple(value.cpu() for value in batch) for batch in self.long.routes(forward.module, context)]
        source_tokens = sum(len(batch[0]) for batch in batches)

        def corpus():
            left = self.tokens
            for batch in cycle(batches):
                yield tuple(value[:left].to(self.device) for value in batch)
                left -= len(batch[0])
                if left <= 0:
                    return
        minimum = calibrate.min_expert_rows(self.contract, spec.width)
        probe_scorer = (_probe_scorer(self.long.cold_scores(forward.module, context),
                                      tokens=self.tokens, source_tokens=source_tokens)
                        if minimum else None)

        with core if core is not None else nullcontext():
            bank = calibrate.ExpertBank(corpus(), experts=spec.count, device=self.device,
                                        minimum=minimum, scorer=probe_scorer,
                                        **self._bank_geometry(spec))
        for _ in core.results() if core is not None else ():
            pass
        del core
        count = min(EXPERT_ROUNDS * self.workers, len(groups))
        spec = replace(spec, count=min(spec.count, count * spec.group_size))
        with self.source.open(groups[:count], self.work / "prefetch/experts") as prefetcher:
            encode.fit_groups(bank, spec, self.long.expert_math(forward.module, context), groups[:count], prefetcher,
                              codecs=self.causal.targets, contract=self.contract, workers=self.workers,
                              commit=lambda group, results: None, reducer=bank.reducer(), device=self.device,
                              progress=lambda done: memory.sample())
        return dict(tokens=self.tokens, groups=count, workers=self.workers,
                    memory=memory.close(self.step, per_round=self.workers))


@torch.inference_mode()
def run(adapter_class, source, records, root, *, outputs, contract, profile, device, workers, options=None,
        binding=None):
    """Probe every layer kind and write ``ROOT/probe.json``; a refusal raises and leaves no receipt.

    ``records`` are the token rows of the whole pass; ``outputs`` are the run's (``calibrate.CausalPass``; the sinks
    are not used). ``binding`` is what the caller requires to be unchanged for the
    receipt to stay valid."""
    root, device, started = Path(root), torch.device(device), time.monotonic()
    work = root / "probe"
    (root / RECEIPT).unlink(missing_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    probe, rows = None, []
    try:
        probe = _Probe(adapter_class, source, records, work, outputs=outputs, contract=contract, profile=profile,
                       device=device, workers=workers, options=options or {})
        for unit in probe.units:
            rows.append(probe.unit(unit))
            print(f"mcq: probe {json.dumps(rows[-1], sort_keys=True)}", file=sys.stderr, flush=True)
        if probe.differences:
            raise ValueError("; ".join(probe.differences))
    except torch.OutOfMemoryError as error:
        raise MemoryError(f"the probe ran out of GPU memory at {probe.step if probe else 'its start'}: "
                          f"{profiles.gpu_usage(device)}") from error
    finally:
        if probe is not None:
            probe.causal.journal.close()
        probe = None
        shutil.rmtree(work, ignore_errors=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    report = dict(status="passed", adapter=adapter_class.name, kinds=rows, seconds=round(time.monotonic() - started, 1),
                  binding=binding)
    journaling.atomic_json(root / RECEIPT, report)
    return report
