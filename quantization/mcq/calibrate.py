"""Calibration: pinned covariance contracts, routed selections with low-row recovery, the causal pass.

Numerics here are part of the numeric identity. The covariance contract, the
row order fed to the accumulator, the top-k summation order, the host class and
the math flags are recipe fields (``NumericContract``); nothing is a base default.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Iterable, Iterator, Protocol

import torch
import xxhash

from . import encode as encoding
from .fork import fork_module
from .journal import tensor_digest

MINIMUM_EXPERT_ROWS = 1024
K128 = "fp32-products-k128-fp64-sum-fp32-storage-v1"
ROW_ORDER = "natural-corpus-then-rank-major-candidates-v1"
SUM_ORDER = "expert-ascending-index-add-fp32-v1"
CANDIDATE_GAMMA_CONTRACT = "native-last-ranked-topk-substitution-renormalized-v1"
GROUPED_CANDIDATE_GAMMA_CONTRACT = "group-eligible-last-ranked-topk-substitution-renormalized-v1"
CANDIDATE_GAMMA_CONTRACTS = (CANDIDATE_GAMMA_CONTRACT, GROUPED_CANDIDATE_GAMMA_CONTRACT)
IDENTITY_CONTRACT = "raw-XTX-missing-times-I-equivalent-to-normalized-2I"


def _k128(width, device):
    module = fork_module("utils.exl3_hessian")
    if module.HESSIAN_ACCUMULATION_CONTRACT != K128:
        raise ValueError("the pinned fork's Hessian accumulation contract differs from the recipe")
    return module.BoundedHessianAccumulator(width, device=device, fail_stop=True)


# Named covariance contracts. They do not produce the same bytes; a recipe pins one.
COVARIANCE = {K128: _k128}


@dataclass(frozen=True)
class NumericContract:
    """The recipe's pinned numerics. All of it is inside the numeric identity."""
    covariance: str
    host_class: str
    row_order: str = ROW_ORDER
    sum_order: str = SUM_ORDER
    min_expert_rows: int = MINIMUM_EXPERT_ROWS
    tf32: bool = False
    cudnn_benchmark: bool = False
    matmul_precision: str = "highest"

    def __post_init__(self):
        if self.covariance not in COVARIANCE:
            raise ValueError(f"unknown covariance contract {self.covariance!r}")
        if (self.row_order, self.sum_order) != (ROW_ORDER, SUM_ORDER):
            raise ValueError("unknown row or summation order contract")
        if self.tf32:
            raise ValueError("Hessian products require IEEE FP32 matmul: TF32 stays off")

    def identity(self):
        return asdict(self)

    def apply(self, device):
        """Set the pinned math flags on this process and refuse an environment that overrides them."""
        if torch.device(device).type == "cuda" and os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
            raise ValueError("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1 would change the pinned FP32 products")
        torch.backends.cuda.matmul.allow_tf32 = self.tf32
        torch.backends.cudnn.allow_tf32 = self.tf32
        torch.backends.cudnn.benchmark = self.cudnn_benchmark
        torch.set_float32_matmul_precision(self.matmul_precision)

    def accumulator(self, width, device):
        return COVARIANCE[self.covariance](width, device)


@torch.inference_mode()
def raw_hessian(accumulator, identity_rows=0):
    """Raw FP32 XTX with the recovery identity deficit applied before any normalization."""
    if type(identity_rows) is not int or identity_rows < 0 or accumulator.count + identity_rows == 0:
        raise ValueError("expected a positive effective Hessian row count")
    raw = accumulator.snapshot()
    if identity_rows:
        raw.diagonal().add_(identity_rows)
    return dict(H=raw, count=accumulator.count + identity_rows, identity_rows=identity_rows, finalized=False)


def hessian_witness(raw):
    """Determinism-matrix evidence: the raw Hessian bytes and its row counts."""
    return dict(xxh3_128=tensor_digest(raw["H"]), count=raw["count"], identity_rows=raw["identity_rows"])


class CoreHessianCache:
    """Core Hessians on disk, keyed on the real upstream (``Journal.upstream_key``).

    A resume reuses an entry only on an exact key match. Expert Hessians are
    never cached: they are rebuilt from the resident input bank.
    """

    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def get(self, key, width, device):
        path = self.directory / f"{key}.h"
        if not path.exists():
            return None
        data = path.read_bytes()
        count = int.from_bytes(data[:8], "little")
        if len(data) != 24 + 4 * width * width or xxhash.xxh3_128_digest(data[24:]) != data[8:24]:
            path.unlink()   # a torn or foreign entry is recomputed, never trusted
            return None
        matrix = torch.frombuffer(bytearray(data[24:]), dtype=torch.float32).reshape(width, width)
        return dict(H=matrix.to(device), count=count, identity_rows=0, finalized=False)

    def put(self, key, raw):
        if raw["identity_rows"]:
            raise ValueError("core projections cannot use expert recovery rows")
        payload = raw["H"].detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        descriptor, temporary = tempfile.mkstemp(prefix=".h-", dir=self.directory)
        with os.fdopen(descriptor, "wb") as file:
            file.write(raw["count"].to_bytes(8, "little") + xxhash.xxh3_128_digest(payload) + payload)
        os.replace(temporary, self.directory / f"{key}.h")

    def clear(self):
        """Drop every entry: called once a layer seals, so the cache holds the open layer only."""
        for path in self.directory.glob("*.h"):
            path.unlink()


def candidate_routes(scores, choice, ids, *, groups=1, topk_group=1, norm_topk_prob, scale):
    """Select the next k admitted experts and substitute each at native rank k.

    ``choice`` is the ranking score (with any correction bias); only the
    uncorrected ``scores`` enter normalization. Native slots may be unsorted.
    """
    k = ids.shape[1]
    exposed = scores.shape[1] // groups * topk_group
    width = min(k, exposed - k)
    remaining = choice.scatter(1, ids, -torch.inf)
    near = remaining.topk(width, dim=1, sorted=True).indices
    candidate_scores = scores.gather(1, near)
    if norm_topk_prob:
        native_order = choice.gather(1, ids).argsort(dim=1, descending=True, stable=True)
        keep = scores.gather(1, ids.gather(1, native_order[:, :-1]))
        hypothetical = torch.cat((keep[:, None, :].expand(-1, width, -1),
                                  candidate_scores[:, :, None]), dim=2)
        candidate_scores = candidate_scores / (hypothetical.sum(dim=2) + 1e-20)
    return near.to(torch.int32), candidate_scores * scale


def group_eligibility(choice, *, groups, topk_group, group_top):
    """``[tokens, experts]`` mask of the experts a group-limited router may select for each token.

    Experts form ``groups`` equal consecutive groups. A group's score is the sum of its
    ``group_top`` largest ranking scores (``choice``, with any correction bias); the token keeps
    its ``topk_group`` best groups.
    """
    tokens, experts = choice.shape
    if (groups <= 0 or experts % groups or not 0 < topk_group <= groups
            or not 0 < group_top <= experts // groups):
        raise ValueError("invalid router group geometry")
    group_scores = choice.reshape(tokens, groups, -1).topk(group_top, dim=-1).values.sum(dim=-1)
    kept = group_scores.topk(topk_group, dim=-1, sorted=False).indices
    valid = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, kept, True)
    return valid.repeat_interleave(experts // groups, dim=1)


def grouped_candidate_routes(scores, choice, ids, *, groups, topk_group, group_top, norm_topk_prob, scale):
    """``candidate_routes`` for a group-limited router (``GROUPED_CANDIDATE_GAMMA_CONTRACT``).

    A candidate is admitted only from the token's own eligible groups (``group_eligibility``):
    the next k experts by ranking score among them, each substituted at native rank k. Such a
    route is one the router itself emits when only the candidate's score rises: its group is
    already kept, and a higher score in a kept group never evicts a group. An expert of any other
    group is never a candidate, however high its score. The coefficient is the router's own: the
    candidate's uncorrected score over the sum of the k-1 kept native scores and itself, times
    ``scale`` (the routed scaling factor), so every hypothetical route sums to ``scale`` like a
    native one. A shared expert is outside the routed sum: it is neither a candidate nor part of
    the normalization or the scaling.

    Fails closed on a native route outside its token's eligible groups and on a geometry whose
    eligible groups hold fewer than 2k experts (no documented rule fills the missing ranks).
    """
    eligible = group_eligibility(choice, groups=groups, topk_group=topk_group, group_top=group_top)
    if not bool(eligible.gather(1, ids.long()).all()):
        raise ValueError("a native route lies outside its token's eligible router groups")
    if scores.shape[1] // groups * topk_group < 2 * ids.shape[1]:
        raise ValueError("the eligible router groups hold fewer than 2k experts")
    return candidate_routes(scores, choice.masked_fill(~eligible, -torch.inf), ids, groups=groups,
                            topk_group=topk_group, norm_topk_prob=norm_topk_prob, scale=scale)


@dataclass
class _Grouped:
    rows: torch.Tensor
    gamma: torch.Tensor
    bounds: list[int]
    ranks: torch.Tensor | None = None

    def part(self, i):
        return slice(self.bounds[i], self.bounds[i + 1])


def _group(ids, weights, experts, *, deficits=None):
    # Stable grouping preserves natural corpus order. Transposing candidates
    # first gives rank-major, corpus-order ties within each expert.
    candidate = deficits is not None
    width = ids.size(1)
    flat = (ids.T if candidate else ids).reshape(-1)
    order = flat.argsort(stable=True)
    counts = torch.zeros(experts, dtype=torch.int64, device=ids.device)
    counts.scatter_add_(0, flat.long(), torch.ones_like(flat, dtype=torch.int64))
    if candidate:
        starts = counts.cumsum(0) - counts
        owners = flat[order].long()
        offsets = torch.arange(len(order), device=ids.device) - starts[owners]
        order = order[offsets < deficits[owners]]
        counts = torch.minimum(counts, deficits)
    rows = order % len(ids) if candidate else order // width
    ranks = order // len(ids) + width + 1 if candidate else None
    gamma = (weights.T if candidate else weights).reshape(-1)[order]
    return _Grouped(rows, gamma, [0, *counts.cumsum(0).tolist()], ranks), counts


class ExpertBank:
    """One device input bank. The same selections drive calibration and replay.

    Low-row recovery is generic in ``top_k``: natural routes in corpus order,
    then candidates of rank k+1..2k (rank-major, then corpus row) up to the
    deficit, then identity rows up to ``minimum`` effective rows.
    ``candidate_contract`` names how the adapter chose the candidates and
    their coefficients; it is recorded with every expert's selection.
    """

    @torch.inference_mode()
    def __init__(self, batches, *, tokens, width, experts, top_k, device, input_dtype=torch.float32,
                 minimum=MINIMUM_EXPERT_ROWS, candidate_contract=CANDIDATE_GAMMA_CONTRACT):
        if tokens <= 0 or width <= 0 or top_k <= 0 or experts < 2 * top_k:
            raise ValueError("invalid expert bank dimensions")
        if candidate_contract not in CANDIDATE_GAMMA_CONTRACTS:
            raise ValueError(f"unknown candidate gamma contract {candidate_contract!r}")
        self.candidate_contract = candidate_contract
        if input_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("expert input bank must use FP32 or native BF16")
        self.inputs = torch.empty((tokens, width), dtype=input_dtype, device=device)
        ids = torch.empty((tokens, top_k), dtype=torch.int32, device=device)
        near = torch.empty_like(ids)
        gamma = torch.empty_like(ids, dtype=torch.float32)
        near_gamma = torch.empty_like(gamma)
        offset = 0
        for hidden, native, scales, candidates, recovery_scales in batches:
            if input_dtype == torch.bfloat16 and hidden.dtype != torch.bfloat16:
                raise ValueError("native BF16 expert bank cannot narrow higher precision activations")
            n = len(hidden)
            if (not n or offset + n > tokens or hidden.shape != (n, width)
                    or hidden.dtype not in (torch.bfloat16, torch.float32)
                    or any(t.shape != (n, top_k) for t in (native, scales, candidates, recovery_scales))
                    or any(t.dtype not in (torch.int64, torch.int32) for t in (native, candidates))
                    or any(t.dtype != torch.float32 for t in (scales, recovery_scales))
                    or any(t.device != self.inputs.device for t in
                           (hidden, native, scales, candidates, recovery_scales))):
                raise ValueError("incorrect expert batch geometry, precision or device")
            sorted_ids = torch.cat((native, candidates), dim=1).sort(dim=1).values
            valid = ((sorted_ids[:, 0] >= 0).all() & (sorted_ids[:, -1] < experts).all()
                     & (sorted_ids[:, :-1] != sorted_ids[:, 1:]).all()
                     & torch.isfinite(hidden).all() & torch.isfinite(scales).all()
                     & torch.isfinite(recovery_scales).all() & (scales >= 0).all()
                     & (recovery_scales >= 0).all())
            if not bool(valid):
                raise ValueError("invalid expert input, route IDs or coefficients")
            part = slice(offset, offset + n)
            self.inputs[part].copy_(hidden)
            ids[part].copy_(native)
            gamma[part].copy_(scales)
            near[part].copy_(candidates)
            near_gamma[part].copy_(recovery_scales)
            offset += n
        if offset != tokens:
            raise ValueError("incomplete routed layer")
        self.native, counts = _group(ids, gamma, experts)
        del ids, gamma
        self.recovery, _ = _group(near, near_gamma, experts, deficits=(minimum - counts).clamp(min=0))
        self.experts, self.top_k, self.minimum = experts, top_k, minimum

    def selection(self, expert):
        """(rows, gamma, natural row count, identity rows) in the pinned row order."""
        if not 0 <= expert < self.experts:
            raise IndexError("expert outside layer")
        n, r = self.native.part(expert), self.recovery.part(expert)
        rows, gamma = self.native.rows[n], self.native.gamma[n]
        natural = len(rows)
        if r.stop != r.start:
            rows = torch.cat((rows, self.recovery.rows[r]))
            gamma = torch.cat((gamma, self.recovery.gamma[r]))
        return rows, gamma, natural, max(0, self.minimum - len(rows))

    def natural(self, expert):
        part = self.native.part(expert)
        return self.native.rows[part], self.native.gamma[part]

    def chunks(self, rows, gather_buffer, *, native_buffer=None):
        """Gather into the caller's reusable device workspace, in selection order."""
        if (gather_buffer.ndim != 2 or not len(gather_buffer)
                or gather_buffer.shape[1] != self.inputs.shape[1] or gather_buffer.dtype != torch.float32
                or gather_buffer.device != self.inputs.device):
            raise ValueError("invalid expert gather workspace")
        gather = gather_buffer
        if self.inputs.dtype == torch.bfloat16:
            if (native_buffer is None or native_buffer.shape != gather_buffer.shape
                    or native_buffer.dtype != torch.bfloat16 or native_buffer.device != self.inputs.device):
                raise ValueError("native BF16 bank requires a reusable BF16 device gather workspace")
            gather = native_buffer
        for indices in rows.split(len(gather_buffer)):
            if len(indices):
                source = gather[:len(indices)]
                torch.index_select(self.inputs, 0, indices, out=source)
                chunk = gather_buffer[:len(indices)]
                if gather is not gather_buffer:
                    chunk.copy_(source)
                yield chunk

    def receipts(self):
        """Transfer selection metadata once per layer; scratch and hashes stay small."""
        n, r = self.native, self.recovery
        natural, scales, near, near_scales, ranks = [
            tensor.cpu().numpy() for tensor in (n.rows, n.gamma, r.rows, r.gamma, r.ranks)]
        first_rank = self.top_k + 1
        for expert in range(self.experts):
            first, extra = n.part(expert), r.part(expert)
            fields = natural[first], scales[first], near[extra], near_scales[extra], ranks[extra]
            digest = xxhash.xxh3_128()
            for value in fields:
                digest.update(len(value).to_bytes(8, "little"))
                digest.update(memoryview(value).cast("B"))
            count = len(fields[0]) + len(fields[2])
            identity = max(0, self.minimum - count)
            yield dict(expert=expert, natural_rows=len(fields[0]), augmented_rows=len(fields[2]),
                       identity_rows=identity, effective_rows=count + identity,
                       candidate_rank_first=first_rank, augmented_rank_counts=[
                           int((fields[4] == rank).sum()) for rank in range(first_rank, first_rank + self.top_k)],
                       selection_xxh3_128=digest.hexdigest(), selection_policy="rank-major-then-corpus-row",
                       candidate_gamma_contract=self.candidate_contract, identity_contract=IDENTITY_CONTRACT)

    def reducer(self, weighted_buffer=None):
        return _Reducer(self, weighted_buffer)

    @torch.inference_mode()
    def combine(self, expert_outputs, *, weighted_buffer=None):
        """Call expert_outputs(expert, natural_rows) for ordered unweighted chunks."""
        reducer = self.reducer(weighted_buffer)
        for expert in range(self.experts):
            reducer.add(expert, expert_outputs(expert, self.natural(expert)[0]))
        return reducer.finish()


class _Reducer:
    """The summed top-k output, reduced on the device in ascending expert order.

    Unsummed expert outputs are never stored. Experts must arrive in order: the
    FP32 sum's order is part of the numeric contract.
    """

    def __init__(self, bank, weighted_buffer):
        self.bank, self.weighted_buffer, self.next = bank, weighted_buffer, 0
        self.result = torch.zeros_like(bank.inputs, dtype=torch.float32)

    @torch.inference_mode()
    def add(self, expert, outputs):
        if expert != self.next:
            raise ValueError("routed expert outputs must be reduced in ascending expert order")
        result = self.result
        rows, gamma = self.bank.natural(expert)
        offset = 0
        for output in outputs:
            end = offset + len(output)
            if (not len(output) or end > len(rows) or output.ndim != 2
                    or output.shape[1] != result.shape[1] or output.device != result.device
                    or output.dtype not in (torch.bfloat16, torch.float32)):
                raise ValueError("invalid routed expert output chunk")
            if self.weighted_buffer is None or len(self.weighted_buffer) < len(output):
                self.weighted_buffer = torch.empty(output.shape, device=result.device, dtype=torch.float32)
            weighted = self.weighted_buffer[:len(output)]
            if weighted.shape != output.shape or weighted.dtype != result.dtype or weighted.device != result.device:
                raise ValueError("incorrect weighted reduction workspace")
            torch.mul(output, gamma[offset:end, None], out=weighted)
            result.index_add_(0, rows[offset:end], weighted)
            offset = end
        if offset != len(rows):
            raise ValueError("incomplete routed expert output")
        self.next += 1

    def finish(self):
        if self.next != self.bank.experts:
            raise ValueError("routed expert output inventory is incomplete")
        for part in self.result.split(2048):
            if not bool(torch.isfinite(part).all()):
                raise ValueError("nonfinite routed expert sum")
        return self.result


# What the causal pass asks of a family adapter (the W3 contract; see INTERFACES.md).

@dataclass
class Capture:
    """Modules that share one captured input, in causal order.

    ``rows()`` yields the input rows ``[*, in_features]`` in the pinned corpus
    order, computed from the module as it stands (earlier captures already
    hold their serialized reconstruction). ``install(name, weight)`` puts a
    module's serialized reconstruction back before the next capture is drawn.
    ``evaluate(name, bits, restored)`` returns held-out NMSE from the packed
    bytes, or is None.
    """
    modules: dict[str, torch.Tensor]
    rows: Callable[[], Iterable[torch.Tensor]]
    install: Callable[[str, torch.Tensor], None]
    widths: tuple[int, ...] = (8, 6)
    evaluate: Callable[[str, int, torch.Tensor], float] | None = None


@dataclass(frozen=True)
class ExpertSpec:
    """Geometry of one routed layer. ``stages`` are the parts fitted from one input each."""
    count: int
    top_k: int
    width: int
    group_size: int
    stages: tuple[tuple[str, ...], ...]
    bits: int = 4
    input_dtype: torch.dtype = torch.float32
    chunk_rows: int = 2048
    candidate_contract: str = CANDIDATE_GAMMA_CONTRACT


class ExpertMath(Protocol):
    """One family's expert arithmetic, shared by fitting and replay."""
    def workspace(self, device) -> Any: ...
    def weights(self, tensors: dict[str, torch.Tensor], expert: int) -> dict[str, torch.Tensor]: ...
    def name(self, expert: int, part: str) -> str: ...
    def capture(self, stage: int, chunk, restored: dict[str, torch.Tensor], gamma, workspace) -> torch.Tensor: ...
    def forward(self, chunk, restored: dict[str, torch.Tensor], workspace) -> torch.Tensor: ...


@dataclass
class UnitContext:
    """What an adapter sees of the open unit: its input edge and layer-local scratch."""
    unit: str
    device: torch.device
    edge: Callable[..., Iterator]              # edge(*keys, start=0) -> (ordinal, record) from disk
    scratch: Callable[[str], Any]              # scratch(name) -> RecordStore, lost with the open layer
    state: dict = field(default_factory=dict)  # adapter-owned, for this unit only


class Sink(Protocol):
    """The writer (W4). Calls arrive in a deterministic order; bytes go through ``Journal.file``."""
    def original(self, unit: str, lease) -> None: ...
    def core(self, unit: str, name: str, packed: dict[int, dict[str, torch.Tensor]], metrics: dict) -> None: ...
    def experts(self, unit: str, group: int, packed: dict[str, dict[str, torch.Tensor]], metrics: list) -> None: ...


def h2d_event(device):
    """An event after every copy queued so far on the current stream, or None on the host."""
    device = torch.device(device)
    if device.type != "cuda":
        return None
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event


class CausalPass:
    """One unit at a time: core stage by stage, routes, expert groups, replay, next edge, seal."""

    def __init__(self, adapter, prefetcher, journal, sink, *, codec, contract, profile, device,
                 workers=None, cache=None, witness=False, hooks=None):
        self.adapter, self.prefetcher, self.journal, self.sink = adapter, prefetcher, journal, sink
        self.codec, self.contract, self.profile = codec, contract, profile
        self.device = torch.device(device)
        self.workers = profile.workers if workers is None else workers
        self.cache, self.witness, self.hooks = cache, witness, hooks or {}
        if contract.host_class != profile.host_class:
            raise ValueError("the recipe's pinned host class differs from this host's memory profile")
        contract.apply(self.device)

    def _hook(self, name, **fields):
        if name in self.hooks:
            self.hooks[name](**fields)

    def run(self):
        for unit in self.adapter.units():
            if unit in self.journal.sealed:
                continue
            self.unit(unit)

    @torch.inference_mode()
    def unit(self, unit):
        journal, adapter = self.journal, self.adapter
        plan = adapter.read_plan(unit)
        evidence = dict(hessians={}, modules={}, prefetch={})
        context = UnitContext(unit, self.device,
                              (lambda *keys, start=0: journal.edge().records(*keys, start=start, device=self.device)),
                              lambda name: journal.scratch(unit, name))
        journal.progress(phase="core", unit=unit, groups_done=0, groups=max(0, len(plan) - 1))
        module = None
        if plan:
            lease = self.prefetcher.take(plan[0].id)
            self.sink.original(unit, lease)
            module = adapter.build(unit, lease.tensors, context)
            lease.release(after=h2d_event(self.device))
        for capture in adapter.stages(module, context):
            names = list(capture.modules)
            width = next(iter(capture.modules.values())).shape[1]
            key = journal.upstream_key("+".join(names))
            raw = self.cache.get(key, width, self.device) if self.cache else None
            if raw is None:
                accumulator = self.contract.accumulator(width, self.device)
                for rows in capture.rows():
                    accumulator.add(rows)
                raw = raw_hessian(accumulator)
                del accumulator
                if self.cache:
                    self.cache.put(key, raw)
            if self.witness:
                evidence["hessians"]["+".join(names)] = hessian_witness(raw)
            for name, weight in capture.modules.items():
                evaluate = None if capture.evaluate is None else (
                    lambda bits, restored, name=name: capture.evaluate(name, bits, restored))
                result = encoding.encode_core(name, weight, raw, self.device, codec=self.codec,
                                              widths=capture.widths, evaluate=evaluate)
                evidence["modules"][name] = journal.packed(
                    name, {f"k{bits}.{key}": value for bits, tensors in result.packed.items()
                           for key, value in tensors.items()})
                self.sink.core(unit, name, result.packed, result.metrics)
                capture.install(name, result.reconstruction)
                del result
            del raw
        spec = adapter.expert_groups(unit)
        combined = bank = None
        if spec is not None:
            journal.progress(phase="routes")
            bank = ExpertBank(adapter.routes(module, context), tokens=adapter.tokens(unit), width=spec.width,
                              experts=spec.count, top_k=spec.top_k, device=self.device,
                              input_dtype=spec.input_dtype, minimum=self.contract.min_expert_rows,
                              candidate_contract=spec.candidate_contract)
            receipts = list(bank.receipts())
            evidence["routes"] = xxhash.xxh3_128_hexdigest(
                "".join(row["selection_xxh3_128"] for row in receipts).encode())
            evidence["route_rows"] = [[row["natural_rows"], row["augmented_rows"], row["identity_rows"]]
                                      for row in receipts]
            journal.progress(phase="experts")
            reducer = bank.reducer()
            math = adapter.expert_math(module, context)

            def commit(group, results):
                packed = {math.name(expert, part): tensors
                          for expert, (parts, _, _) in results for part, tensors in parts.items()}
                for name, tensors in packed.items():
                    evidence["modules"][name] = journal.packed(name, tensors)
                metrics = [dict(row, **receipts[expert]) for expert, (_, rows, _) in results for row in rows.values()]
                self.sink.experts(unit, group, packed, metrics)
                if self.witness:
                    for expert, (_, _, witnesses) in results:
                        evidence["hessians"].update(witnesses)
                return packed

            encoding.fit_groups(bank, spec, math, plan[1:], self.prefetcher, codec=self.codec,
                                contract=self.contract, workers=self.workers, commit=commit, reducer=reducer,
                                witness=self.witness, device=self.device,
                                progress=lambda done: (journal.progress(groups_done=done),
                                                       journal.event("group", unit=unit, done=done),
                                                       self._hook("group", unit=unit, done=done)))
            journal.progress(phase="replay")
            combined = reducer.finish()
        edge = journal.next_edge(unit)
        state = xxhash.xxh3_128()
        for record in adapter.finish(module, context, combined, bank):
            for value in record.values():
                if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                    raise ValueError(f"{unit} produced nonfinite activations")
                if self.witness:
                    state.update(tensor_digest(value).encode())
            edge.append(record)
        if self.witness:
            evidence["frontier"] = state.hexdigest()
        del combined, bank, module
        stats = self.prefetcher.stats()
        evidence["prefetch"] = {key: stats[key] for key in ("wait_seconds", "worst_wait_seconds", "bytes_copied")}
        journal.progress(phase="seal")
        self._hook("seal", unit=unit)
        journal.seal(unit, evidence)
        if self.cache:
            self.cache.clear()
        journal.event("unit", unit=unit, prefetch=stats)
