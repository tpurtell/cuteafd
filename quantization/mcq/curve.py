"""Additive panel Hessians for a source-only pass and offline encoding of individual variants."""
import hashlib
from functools import partial
from itertools import groupby
from pathlib import Path
import threading

import torch
import xxhash

from . import calibrate, encode, journal as journaling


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


def _recover(tranches, expert, variant, deficit, total_tokens):
    """Merge per-tranche recovery candidates by (margin desc, corpus row asc). Row indices refer to the full source bank."""
    return calibrate.merge_recovery(tranches, expert, variant, deficit, total_tokens)


class PanelCurve:
    """Use prepared C records, optionally followed by private D and E records.

    The sink consumes borrowed tensors synchronously on the caller's stream (possibly concurrent
    expert workers). slice(unit, modules, tranche, H, count, routes) gets natural FP32 sums, even
    for empty experts. routes is (source rows, gamma) or None. variant(unit, modules, name, raw,
    recovery) gets encoder-ready raw Hessians and the selected (source rows, margins) or None.
    Core sums are staged on CPU. Each variant owns its matrix and can be normalized independently.
    """

    def __init__(self, records, sink):
        self.records, self.sink = tuple(records), sink
        self.store = sink if isinstance(sink, CurveStore) else None
        names = tuple(name for name, _ in groupby(self.records, lambda row: row["tranche"]))
        if names not in (tuple("ABC"), tuple("ABCDE")):
            raise ValueError("expected contiguous A, B, C and optionally D, E")
        self.variants = ("A", "AB", "ABC") + (("AD", "ABDE") if names == tuple("ABCDE") else ())

    def prepare(self, adapter, journal, contract):
        self.check(adapter.prompts)
        self.adapter = adapter
        if self.store is not None:
            self.store.resume(journal, contract)
            if journal.sealed != list(adapter.units())[:len(journal.sealed)]:
                raise journaling.IdentityMismatch("sealed curve units are not a prefix of the source pass")
            self.panel = journaling.digest([
                (row["tranche"], journaling.tensor_digest(ids)) for row, ids in zip(self.records, adapter.prompts)])
            for unit in journal.sealed:
                if self.store.index(unit)["panel"] != self.panel:
                    raise journaling.IdentityMismatch("the resumed panel differs from the recorded sequences")
        elif journal.sealed:
            raise ValueError("resuming a panel curve requires a durable CurveStore")

    def seal(self, unit, evidence):
        if self.store is not None:
            names = {module.name for module in self.adapter.modules(unit)}
            evidence["curve"] = self.store.finish(names, self.lengths(unit), self.variants, self.panel)

    def check(self, prompts):
        for record, prompt in zip(self.records, prompts, strict=True):
            if (record["tokens"] != prompt.numel() or prompt.numel() < 2
                    or not torch.equal(prompt.flatten().cpu(), torch.as_tensor(record["input_ids"]))):
                raise ValueError("panel record differs from the source sequence")

    def _layout(self, unit):
        # The embedding layout is also used for corpus preflight before prepare().
        total = sum(row["tokens"] for row in self.records)
        tokens = total if unit == "embed" else self.adapter.tokens(unit)
        shift, remainder = divmod(total - tokens, len(self.records))
        if remainder or shift not in (0, 1):
            raise ValueError("expected one row per token or one fewer row per sequence")
        return tuple((row["tranche"], row["tokens"] - shift) for row in self.records)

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
        if self.store is None:
            self._compose(context.unit, capture.modules, acc.sums)

    @torch.inference_mode()
    def experts(self, unit, bank, spec, math, contract, experts, native, buffers, workspace, stop=None):
        total_tokens = len(bank.inputs)
        for expert in experts:
            rows, gamma = bank.natural(expert)
            for stage, parts in enumerate(spec.stages):
                if stop is not None and stop.is_set():
                    return
                weighted = True
                modules = {math.name(expert, part): native[expert][part] for part in parts}
                accumulate = partial(encode.expert_sum, bank, weights=native[expert], stage=stage,
                                     width=native[expert][parts[0]].shape[1], math=math, contract=contract,
                                     buffers=buffers, workspace=workspace)
                sums, weights_sq = {}, {}
                start = 0
                for name, (counts, _) in bank.tranches.items():
                    end = start + counts[expert]
                    routes = rows[start:end], gamma[start:end]
                    acc = accumulate(*routes)
                    sums[name] = acc.snapshot(), acc.count
                    del acc
                    weights_sq[name] = float(routes[1].to(dtype=torch.float64, copy=True).square_().sum().item())
                    self.sink.slice(unit, modules, name, *sums[name], routes)
                    if self.store is not None:
                        del sums[name]
                    start = end
                if self.store is None:
                    self._compose(unit, modules, sums, bank, expert, accumulate,
                                  weighted=weighted, weights_sq=weights_sq)
                    continue
                self.store.set_routed_meta(modules, target=bank.minimum, weighted=weighted)
                for variant in self.variants:
                    deficit = bank.minimum - sum(bank.tranches[key][0][expert] for key in variant)
                    if deficit > 0:
                        selection = _recover(bank.tranches, expert, variant, deficit, total_tokens)
                        ones = torch.ones(len(selection[0]), dtype=torch.float32, device=bank.inputs.device)
                        chunks = encode.expert_rows(bank, selection[0], ones, native[expert], stage, math=math,
                                                    buffers=buffers, workspace=workspace)
                        self.store.recovery(modules, variant, selection, chunks, deficit)

    def _compose(self, unit, modules, sums, bank=None, expert=None, accumulate=None, *,
                 weighted=False, weights_sq=None):
        for variant in self.variants:
            first, count = sums[variant[0]]
            matrix = first.clone()
            for name in variant[1:]:
                matrix.add_(sums[name][0])
                count += sums[name][1]
            recovery = None
            if bank is not None and count < bank.minimum:
                recovery = _recover(bank.tranches, expert, variant, bank.minimum - count, len(bank.inputs))
                rows, _ = recovery
                h_rec, m = None, len(rows)
                if m:
                    ones = torch.ones(m, dtype=torch.float32, device=bank.inputs.device)
                    h_rec = accumulate(rows, ones).snapshot()
                identity = bank.minimum - count - m
                w_nat = sum(weights_sq[name] for name in variant) if weighted else 0.0
                raw = calibrate.combine_expert_hessians(
                    matrix if count else None, count, h_rec, m,
                    width=len(matrix), device=matrix.device, weighted=weighted,
                    w_nat=w_nat, identity_rows=identity, in_place=True)
            else:
                if count <= 0:
                    raise ValueError("expected a positive effective Hessian row count")
                if not bool(torch.isfinite(matrix).all()):
                    raise ValueError(f"nonfinite panel Hessian for {variant}")
                raw = dict(H=matrix, count=count, identity_rows=0, finalized=False)
            self.sink.variant(unit, modules, variant, raw, recovery)


class CurveStore:
    """Append one matrix per input and tranche to the journal's planned output.

    Construct Journal(journal_root, store.root, identity, store.files). The same frontier
    commits the layer index, payload and activation edge. On restart Journal discards any
    uncommitted suffix. For offline reads bind a recovered Journal with resume().
    """

    files = ("curve.bin",)
    schema = "mcq-panel-curve-v3"

    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.groups = {}
        self.cached = None

    def resume(self, journal, contract):
        if journal.output.resolve() != self.root.resolve() or journal.planned != list(self.files):
            raise journaling.IdentityMismatch("curve output directory or file plan differs")
        self.journal, self.contract = journal, contract
        self.groups, self.cached = {}, None

    def _write(self, tensor):
        data = journaling.tensor_bytes(tensor)
        checksum = xxhash.xxh3_128_hexdigest(data)
        with self.lock:
            offset = self.journal.file(self.files[0]).append(data)
        return dict(offset=offset, shape=list(tensor.shape), xxh3_128=checksum)

    def slice(self, unit, modules, name, matrix, count, routes):
        # One worker owns all captures of an expert; the output file is shared.
        key = next(iter(modules))
        with self.lock:
            group = self.groups.setdefault(key, dict(names=list(modules), slices={}, recovery={},
                                                     routed=routes is not None))
        if matrix.dtype != torch.float32 or name in group["slices"]:
            raise ValueError("invalid or duplicate curve slice")
        entry = dict(count=count, matrix=self._write(matrix))
        if routes is not None:
            entry["weight_sq_sum"] = float(routes[1].to(dtype=torch.float64, copy=True).square_().sum().item())
        group["slices"][name] = entry

    def set_routed_meta(self, modules, *, target, weighted):
        key = next(iter(modules))
        with self.lock:
            group = self.groups[key]
            group["target"] = int(target)
            group["weighted"] = bool(weighted)

    def recovery(self, modules, variant, selection, chunks, deficit):
        rows, margins = selection
        extra = dict(identity_rows=deficit - len(rows), chunks=[])
        if len(rows):
            extra.update(rows=self._write(rows.long()), margins=self._write(margins.float()))
            for chunk in chunks:
                if not bool(torch.isfinite(chunk).all()):
                    raise ValueError("nonfinite recovery input")
                extra["chunks"].append(self._write(chunk.float()))
        with self.lock:
            self.groups[next(iter(modules))]["recovery"][variant] = extra

    def finish(self, names, lengths, variants, panel):
        modules = {name: key for key, group in self.groups.items() for name in group["names"]}
        if set(modules) != names or any(set(g["slices"]) != set(lengths) for g in self.groups.values()):
            raise ValueError("incomplete curve projection inventory")
        for group in self.groups.values():
            if group["routed"]:
                target = group.get("target")
                if target is None or group.get("weighted") is not True:
                    raise ValueError("incomplete or unweighted curve routed metadata")
                needed = {variant for variant in variants
                          if sum(group["slices"][key]["count"] for key in variant) < target}
                if needed != set(group["recovery"]):
                    raise ValueError("incomplete curve recovery inventory")
        index = dict(schema=self.schema, panel=panel, contract=self.contract.identity(), lengths=lengths,
                     variants=list(variants), modules=modules, groups=self.groups)
        self.groups = {}
        return dict(index=index, checksum=journaling.digest(index))

    def index(self, unit):
        cached = self.cached
        if cached is None or cached[0] != unit:
            record = self.journal.evidence(unit).get("curve")
            if not record or journaling.digest(record["index"]) != record["checksum"]:
                raise journaling.JournalCorrupt(f"missing or damaged curve index for {unit}")
            index = record["index"]
            if index["schema"] != self.schema or index["contract"] != self.contract.identity():
                raise journaling.IdentityMismatch("curve schema or numeric contract differs")
            self.cached = unit, index
            return index
        return cached[1]

    def _read(self, entry, device, dtype=torch.float32):
        tensor = torch.empty(entry["shape"], dtype=dtype, device="cpu")
        data = journaling.tensor_bytes(tensor)
        with (self.root / self.files[0]).open("rb") as file:
            file.seek(entry["offset"])
            if file.readinto(data) != data.nbytes or xxhash.xxh3_128_hexdigest(data) != entry["xxh3_128"]:
                raise journaling.JournalCorrupt("curve payload differs from its layer index")
        return tensor.to(device)

    @torch.inference_mode()
    def raw(self, unit, module_name, variant, device="cpu"):
        """Own one composite at a time. Recreate the selected unweighted recovery sum, blend and add identity once."""
        index = self.index(unit)
        if variant not in index["variants"]:
            raise ValueError("unknown panel variant")
        group = index["groups"][index["modules"][module_name]]
        slices = group["slices"]
        matrix = self._read(slices[variant[0]]["matrix"], device)
        for name in variant[1:]:
            matrix.add_(self._read(slices[name]["matrix"], device))
        count = sum(slices[name]["count"] for name in variant)
        if group["routed"] and group.get("weighted") is not True:
            raise journaling.JournalCorrupt("routed curve group must be route-weighted")
        if group["routed"] and count < group["target"]:
            extra = group["recovery"][variant]
            h_rec, m = None, 0
            if extra["chunks"]:
                acc = self.contract.accumulator(len(matrix), device, defer_status=True)
                for chunk in extra["chunks"]:
                    acc.add(self._read(chunk, device))
                h_rec, m = acc.snapshot(), acc.count
            identity = extra["identity_rows"]
            if count + m + identity != group["target"]:
                raise journaling.JournalCorrupt("invalid curve recovery count")
            weighted = group["weighted"]
            w_nat = sum(slices[name]["weight_sq_sum"] for name in variant) if weighted else 0.0
            return calibrate.combine_expert_hessians(
                matrix if count else None, count, h_rec, m,
                width=len(matrix), device=device, weighted=weighted,
                w_nat=w_nat, identity_rows=identity, in_place=True)
        if count <= 0:
            raise ValueError("expected a positive effective Hessian row count")
        if not bool(torch.isfinite(matrix).all()):
            raise ValueError("nonfinite composite panel Hessian")
        return dict(H=matrix, count=count, identity_rows=0, finalized=False)


class CurveVariant:
    """One offline encode from a completed, journal-bound Qwen4 CurveStore.

    Include identity() as 'curve' in the private output journal's numeric identity.
    Only the composed matrices and aggregate row counts enter MCQ's fit path.
    """

    def __init__(self, store, variant):
        self.store, self.variant = store, variant

    def identity(self):
        # Source-only passes don't pack modules, so their journal chain alone
        # cannot distinguish two sets of payloads. Bind every sealed index.
        source = self.store.journal
        return dict(source=source.key, variant=self.variant, indexes=journaling.digest([
            source.evidence(unit)["curve"]["checksum"] for unit in source.sealed]))

    def prepare(self, adapter, journal, contract):
        from .adapters.qwen4_moe import Adapter

        if not isinstance(adapter, Adapter) or not adapter.drafter:
            raise ValueError("offline panel encodes require Qwen4 MoE with the MTP drafter")
        source = self.store.journal
        if source.sealed != adapter.units() or len(source.sealed) != adapter.layers + 3:
            raise journaling.IdentityMismatch("offline encoding requires a complete source curve")
        config = hashlib.sha256((adapter.source.snapshot / "config.json").read_bytes()).hexdigest()
        if source.identity.get("source") != dict(adapter.source.identity(), config_sha256=config):
            raise journaling.IdentityMismatch("offline source checkpoint differs")
        if contract.identity() != self.store.contract.identity() or journal.identity.get("curve") != self.identity():
            raise journaling.IdentityMismatch("offline contract or curve identity differs")
        panel = self.store.index(source.sealed[0])["panel"]
        for unit in source.sealed:
            index = self.store.index(unit)
            if index["panel"] != panel or self.variant not in index["variants"]:
                raise journaling.IdentityMismatch("offline panel or variant differs")
            if set(index["modules"]) != {module.name for module in adapter.modules(unit)}:
                raise journaling.IdentityMismatch(f"offline projection inventory differs for {unit}")

    def core(self, adapter, unit, tensors, device):
        index = self.store.index(unit)
        captures = []
        for module in adapter.modules(unit):
            if module.expert:
                continue
            key = index["modules"][module.name]
            if module.name == key:
                names = index["groups"][key]["names"]
                weights = {name: tensors[name + ".weight"].to(device, copy=True, non_blocking=True) for name in names}
                captures.append((weights, self.raw(unit, key, device), module.bits))
        return captures

    def raw(self, unit, name, device):
        return self.store.raw(unit, name, self.variant, device)

    def receipts(self, unit, math, spec):
        index = self.store.index(unit)
        expected_target = calibrate.min_expert_rows(self.store.contract, spec.width)
        for expert in range(spec.count):
            name = math.name(expert, spec.stages[0][0])
            group = index["groups"][index["modules"][name]]
            if group["target"] != expected_target:
                raise journaling.JournalCorrupt("curve target floor differs from numeric contract")
            natural = sum(group["slices"][t]["count"] for t in self.variant)
            effective = max(natural, expected_target)
            extra = group["recovery"].get(self.variant)
            augmented = identity = 0
            if extra is not None:
                augmented = sum(chunk["shape"][0] for chunk in extra["chunks"])
                identity = extra["identity_rows"]
            if identity < 0 or natural + augmented + identity != effective:
                raise journaling.JournalCorrupt("invalid curve recovery receipt")
            yield dict(expert=expert, natural_rows=natural, augmented_rows=augmented,
                       identity_rows=identity, effective_rows=effective)
