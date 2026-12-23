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


def _variant_rows(tranches, variant, device):
    """Concatenated full-bank row indices belonging to ``variant`` in corpus order."""
    return torch.cat([torch.arange(tranches[name][0], tranches[name][1], dtype=torch.int64, device=device)
                      for name in variant])


class PanelCurve:
    """Use prepared C records, optionally followed by private D and E records.

    The sink consumes borrowed tensors synchronously on the caller's stream (possibly concurrent
    expert workers). slice(unit, modules, tranche, H, count, routes) gets natural FP32 sums, even
    for empty experts. routes is (source rows, gamma) or None. variant(unit, modules, name, raw,
    prior_info) gets encoder-ready raw Hessians and smooth-prior metadata dict (or None for core).
    Core sums are staged on CPU. Each variant owns its matrix and can be normalized independently.
    """

    def __init__(self, records, sink):
        self.records, self.sink = tuple(records), sink
        self.store = sink if isinstance(sink, CurveStore) else None
        names = tuple(name for name, _ in groupby(self.records, lambda row: row["tranche"]))
        if names not in (tuple("ABC"), tuple("ABCDE")):
            raise ValueError("expected contiguous A, B, C and optionally D, E")
        self.variants = ("A", "AB", "ABC") + (("AD", "ABDE") if names == tuple("ABCDE") else ())
        self._lock = threading.Lock()
        self._stage0_unit = None
        self._stage0_priors = None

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
        with self._lock:
            self._stage0_unit = None
            self._stage0_priors = None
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
            self._compose_core(context.unit, capture.modules, acc.sums)

    def _ensure_stage0_priors(self, unit, bank, contract):
        """Compute per-tranche exact stage-0 global input Hessians once per routed unit."""
        with self._lock:
            if self._stage0_unit == (unit, id(bank)):
                return self._stage0_priors
            priors = {}
            for name, (start, end, _) in bank.tranches.items():
                h_t, count_t = calibrate.global_input_hessian(bank.inputs[start:end], contract=contract)
                if self.store is not None:
                    self.store.set_stage0_prior(name, h_t, count_t)
                    del h_t
                else:
                    priors[name] = (h_t, count_t)
            self._stage0_unit = (unit, id(bank))
            self._stage0_priors = None if self.store is not None else priors
            return self._stage0_priors

    @torch.inference_mode()
    def experts(self, unit, bank, spec, math, contract, experts, native, buffers, workspace, stop=None):
        stage0_priors = self._ensure_stage0_priors(unit, bank, contract)
        device = bank.inputs.device
        max_samples = calibrate.prior_samples(contract)
        stage1_indices = None
        if len(spec.stages) > 1:
            stage1_indices = {}
            for variant in self.variants:
                subset = _variant_rows(bank.tranches, variant, device)
                local = calibrate.uniform_prior_indices(len(subset), max_samples, device)
                stage1_indices[variant] = subset[local]
                del subset, local
        for expert in experts:
            rows, gamma = bank.natural(expert)
            for stage, parts in enumerate(spec.stages):
                if stop is not None and stop.is_set():
                    return
                width = native[expert][parts[0]].shape[1]
                alpha = calibrate.prior_rows(contract, width)
                modules = {math.name(expert, part): native[expert][part] for part in parts}
                accumulate = partial(encode.expert_sum, bank, weights=native[expert], stage=stage,
                                     width=width, math=math, contract=contract,
                                     buffers=buffers, workspace=workspace)
                sums, weight_sums = {}, {}
                start = 0
                for name, (_, _, counts) in bank.tranches.items():
                    end = start + counts[expert]
                    routes = rows[start:end], gamma[start:end]
                    acc = accumulate(*routes)
                    sums[name] = acc.snapshot(), acc.count
                    del acc
                    weight_sums[name] = float(routes[1].sum(dtype=torch.float64).item())
                    self.sink.slice(unit, modules, name, *sums[name], routes)
                    if self.store is not None:
                        del sums[name]
                    start = end
                if self.store is None:
                    self._compose_routed(unit, modules, sums, weight_sums, stage=stage, width=width,
                                         alpha=alpha, stage0_priors=stage0_priors,
                                         stage1_indices=stage1_indices, accumulate=accumulate)
                    continue
                self.store.set_routed_meta(modules, stage=stage, prior_weight_rows=alpha, weighted=True)
                if stage > 0:
                    for variant in self.variants:
                        acc_prior = accumulate(stage1_indices[variant], None)
                        h_prior, p_count = acc_prior.snapshot(), acc_prior.count
                        del acc_prior
                        self.store.prior(modules, variant, h_prior, p_count)
                        del h_prior

    def _compose_core(self, unit, modules, sums):
        for variant in self.variants:
            first, count = sums[variant[0]]
            matrix = first.clone()
            for name in variant[1:]:
                matrix.add_(sums[name][0])
                count += sums[name][1]
            if count <= 0:
                raise ValueError("expected a positive effective Hessian row count")
            if not bool(torch.isfinite(matrix).all()):
                raise ValueError(f"nonfinite panel Hessian for {variant}")
            raw = dict(H=matrix, count=count, identity_rows=0, finalized=False)
            self.sink.variant(unit, modules, variant, raw, None)

    def _compose_routed(self, unit, modules, sums, weight_sums, *, stage, width, alpha,
                        stage0_priors, stage1_indices, accumulate):
        for variant in self.variants:
            first, count = sums[variant[0]]
            matrix = first.clone()
            for name in variant[1:]:
                matrix.add_(sums[name][0])
                count += sums[name][1]
            if stage == 0:
                h_prior, prior_count = stage0_priors[variant[0]][0].clone(), stage0_priors[variant[0]][1]
                for name in variant[1:]:
                    h_prior.add_(stage0_priors[name][0])
                    prior_count += stage0_priors[name][1]
            else:
                acc_prior = accumulate(stage1_indices[variant], None)
                h_prior, prior_count = acc_prior.snapshot(), acc_prior.count
                del acc_prior
            prior_weight = min(alpha, prior_count)
            identity = max(0, alpha - prior_count)
            w_nat = sum(weight_sums[name] for name in variant)
            raw = calibrate.combine_expert_hessians(
                matrix if count else None, count, h_prior, prior_count,
                width=width, device=matrix.device, prior_weight_rows=prior_weight,
                weighted=True, w_nat=w_nat, identity_rows=identity, in_place=True, mutate_prior=True)
            del h_prior
            prior_info = dict(prior_count=prior_count, prior_weight_rows=prior_weight, identity_rows=identity)
            self.sink.variant(unit, modules, variant, raw, prior_info)


class CurveStore:
    """Append one matrix per input and tranche to the journal's planned output.

    Construct Journal(journal_root, store.root, identity, store.files). The same frontier
    commits the layer index, payload and activation edge. On restart Journal discards any
    uncommitted suffix. For offline reads bind a recovered Journal with resume().
    """

    files = ("curve.bin",)
    schema = "mcq-panel-curve-v5"

    def __init__(self, root):
        self.root = Path(root)
        self.lock = threading.Lock()
        self.groups = {}
        self.stage0_prior = {}
        self.cached = None

    def resume(self, journal, contract):
        if journal.output.resolve() != self.root.resolve() or journal.planned != list(self.files):
            raise journaling.IdentityMismatch("curve output directory or file plan differs")
        self.journal, self.contract = journal, contract
        self.groups, self.stage0_prior, self.cached = {}, {}, None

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
            group = self.groups.setdefault(key, dict(names=list(modules), slices={}, prior={},
                                                     routed=routes is not None))
        if matrix.dtype != torch.float32 or name in group["slices"]:
            raise ValueError("invalid or duplicate curve slice")
        entry = dict(count=count, matrix=self._write(matrix))
        if routes is not None:
            entry["weight_sum"] = float(routes[1].sum(dtype=torch.float64).item())
        group["slices"][name] = entry

    def set_routed_meta(self, modules, *, stage, prior_weight_rows, weighted):
        key = next(iter(modules))
        with self.lock:
            group = self.groups[key]
            group["stage"] = int(stage)
            group["prior_weight_rows"] = int(prior_weight_rows)
            group["weighted"] = bool(weighted)

    def set_stage0_prior(self, name, matrix, count):
        if matrix.dtype != torch.float32 or not bool(torch.isfinite(matrix).all()):
            raise ValueError("invalid or nonfinite stage-0 prior Hessian")
        entry = dict(count=int(count), matrix=self._write(matrix))
        with self.lock:
            if name in self.stage0_prior:
                raise ValueError("duplicate stage-0 prior slice")
            self.stage0_prior[name] = entry

    def prior(self, modules, variant, matrix, count):
        if matrix.dtype != torch.float32 or not bool(torch.isfinite(matrix).all()):
            raise ValueError("invalid or nonfinite stage-1 prior Hessian")
        entry = dict(count=int(count), matrix=self._write(matrix))
        with self.lock:
            self.groups[next(iter(modules))]["prior"][variant] = entry

    def finish(self, names, lengths, variants, panel):
        modules = {name: key for key, group in self.groups.items() for name in group["names"]}
        if set(modules) != names or any(set(g["slices"]) != set(lengths) for g in self.groups.values()):
            raise ValueError("incomplete curve projection inventory")
        has_routed = any(group["routed"] for group in self.groups.values())
        if has_routed:
            if set(self.stage0_prior) != set(lengths) or any(
                    self.stage0_prior[t]["count"] != lengths[t] for t in lengths):
                raise ValueError("incomplete curve stage-0 prior inventory")
        max_samples = calibrate.prior_samples(self.contract)
        for group in self.groups.values():
            if group["routed"]:
                stage = group.get("stage")
                alpha = group.get("prior_weight_rows")
                width = group["slices"][next(iter(lengths))]["matrix"]["shape"][0]
                if (type(stage) is not int or stage < 0 or type(alpha) is not int
                        or alpha != calibrate.prior_rows(self.contract, width)
                        or group.get("weighted") is not True):
                    raise ValueError("incomplete or unweighted curve routed metadata")
                if stage == 0:
                    if group["prior"]:
                        raise ValueError("stage-0 curve group must use shared layer prior")
                else:
                    if set(group["prior"]) != set(variants):
                        raise ValueError("incomplete curve prior inventory")
                    for variant in variants:
                        expected_count = min(sum(lengths[t] for t in variant), max_samples)
                        if group["prior"][variant]["count"] != expected_count:
                            raise ValueError("invalid curve stage-1 prior count")
        index = dict(schema=self.schema, panel=panel, contract=self.contract.identity(), lengths=lengths,
                     variants=list(variants), modules=modules, groups=self.groups,
                     stage0_prior=self.stage0_prior)
        self.groups, self.stage0_prior = {}, {}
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
        """Own one composite at a time. Reconstruct the smooth global-prior blend for routed modules."""
        index = self.index(unit)
        if variant not in index["variants"]:
            raise ValueError("unknown panel variant")
        group = index["groups"][index["modules"][module_name]]
        slices = group["slices"]
        matrix = self._read(slices[variant[0]]["matrix"], device)
        for name in variant[1:]:
            matrix.add_(self._read(slices[name]["matrix"], device))
        count = sum(slices[name]["count"] for name in variant)
        if group["routed"]:
            if group.get("weighted") is not True or "stage" not in group or "prior_weight_rows" not in group:
                raise journaling.JournalCorrupt("routed curve group must be route-weighted with smooth prior metadata")
            alpha = group["prior_weight_rows"]
            if type(alpha) is not int or alpha != calibrate.prior_rows(self.contract, len(matrix)):
                raise journaling.JournalCorrupt("curve prior weight differs from numeric contract")
            total_tokens = sum(index["lengths"][name] for name in variant)
            if group["stage"] == 0:
                stage0 = index.get("stage0_prior") or {}
                if any(name not in stage0 for name in variant):
                    raise journaling.JournalCorrupt("missing curve stage-0 prior")
                h_prior = self._read(stage0[variant[0]]["matrix"], device)
                prior_count = stage0[variant[0]]["count"]
                for name in variant[1:]:
                    h_prior.add_(self._read(stage0[name]["matrix"], device))
                    prior_count += stage0[name]["count"]
                if prior_count != total_tokens:
                    raise journaling.JournalCorrupt("invalid curve stage-0 prior count")
            else:
                prior_map = group.get("prior") or {}
                if variant not in prior_map:
                    raise journaling.JournalCorrupt("missing curve stage-1 prior")
                entry = prior_map[variant]
                expected_count = min(total_tokens, calibrate.prior_samples(self.contract))
                if entry["count"] != expected_count:
                    raise journaling.JournalCorrupt("invalid curve stage-1 prior count")
                h_prior = self._read(entry["matrix"], device)
                prior_count = entry["count"]
            prior_weight = min(alpha, prior_count)
            identity = max(0, alpha - prior_count)
            if any("weight_sum" not in slices[name] for name in variant):
                raise journaling.JournalCorrupt("routed curve slice missing linear weight_sum")
            w_nat = sum(slices[name]["weight_sum"] for name in variant)
            return calibrate.combine_expert_hessians(
                matrix if count else None, count, h_prior, prior_count,
                width=len(matrix), device=device, prior_weight_rows=prior_weight,
                weighted=True, w_nat=w_nat, identity_rows=identity, in_place=True, mutate_prior=True)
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
        alpha = calibrate.prior_rows(self.store.contract, spec.width)
        total_tokens = sum(index["lengths"][t] for t in self.variant)
        expected_prior = min(alpha, total_tokens)
        expected_identity = max(0, alpha - total_tokens)
        for expert in range(spec.count):
            name = math.name(expert, spec.stages[0][0])
            group = index["groups"][index["modules"][name]]
            if group.get("prior_weight_rows") != alpha:
                raise journaling.JournalCorrupt("curve prior weight differs from numeric contract")
            natural = sum(group["slices"][t]["count"] for t in self.variant)
            yield dict(expert=expert, natural_rows=natural, prior_rows=expected_prior,
                       identity_rows=expected_identity, effective_rows=natural + alpha)
