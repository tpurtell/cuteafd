"""Reply-reference sidecar (RFC #573 R2): each routed expert's mean down_proj input, from the source.

The reply wire transform derives each Spark rank's reference direction at load as
``W_down[:, slice] · mean``. ``mean`` comes from the source checkpoint (unquantized or
vendor) every quant of the family was made from, over the calibration corpus, so the
same sidecar attaches to all of those quants, bound to the source's repo and revision.

An MCQ encode writes it itself: it calibrates on the source model's activations
(``mcq.calibrate.ACTIVATIONS``) and accumulates the same sums where it replays each
layer's source experts (``mcq.encode.replay_expert``), saved through ``LayerSums`` and
assembled by ``finalize``. This command line is the stand-alone pass, for a package that
was made without the sidecar and for a family MCQ does not encode:

    python3 -m quantization.mcq.reply_ref corpus --family F --source SNAPSHOT --panel PANEL --root ROOT
    python3 -m quantization.mcq.reply_ref run    --family F --source SNAPSHOT --root ROOT [--layers N]
    python3 -m quantization.mcq.reply_ref store  --root ROOT --store STORE
    python3 -m quantization.mcq.reply_ref attach PACKAGE --root ROOT|STORE_ENTRY

``run`` is the encode's causal pass without Hessians or encodes: the same snapshot
streaming (``mcq.source``), durable activation edge and per-unit journal
(``mcq.journal``), the family adapter's own layer arithmetic and routes, and
``calibrate.ExpertBank`` for the natural routed rows. Core and expert weights stay
source-native. Each routed layer accumulates on the device, per expert, the F64
column sum and the count of its unweighted down_proj input over natural rows only
(no low-row recovery candidates, no identity rows, no route gains, no per-chunk
host syncs). A killed run resumes at the first unsealed unit; sealed layers keep
their saved sums, so a resumed run writes the same file. MTP layers are not covered.
``refinalize`` re-assembles a completed pass under this revision's schema.

Outputs under ``ROOT/output``: ``reply-ref-00001-of-00001.safetensors`` (its own
``reply-ref`` stack, listed in no view index; per layer an F32 ``[E, I]`` mean and
I32 ``[E]`` rows; ``__metadata__`` names the schema and the source) and
``reply-ref.json``, the receipt with the manifest entry and per-layer coverage.
The family store keeps one sidecar per ``repo@revision``: ``store`` publishes a finished
root into it (an encode's is ``RUN_ROOT/reply-ref``), and ``attach`` patches an existing
local package from a root or a store entry.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

import torch
import xxhash

from . import calibrate, encode, file_layout, journal as journaling, profiles, source as sourcing
from .fork import REPOSITORY
from .mc_package import mc_manifest

SCHEMA = mc_manifest.REPLY_REF_SCHEMA
METHOD = mc_manifest.REPLY_REF_METHOD
STACK = "reply-ref"
SIDECAR = mc_manifest.REPLY_REF_FILE
RECEIPT = "reply-ref.json"
MIN_ROWS = 8
WINDOW_TOKENS = 1 << 17
FAMILIES = ("glm5_flash", "ergo")


# Minimal deterministic safetensors I/O: tensors in the given order, contiguous, 8-byte aligned header.
_DTYPES = {torch.float64: "F64", torch.float32: "F32", torch.bfloat16: "BF16", torch.int64: "I64", torch.int32: "I32"}
_TORCH = {code: dtype for dtype, code in _DTYPES.items()}


def _safetensors_bytes(tensors, metadata=None):
    header, offset, payloads = {}, 0, []
    if metadata is not None:
        header["__metadata__"] = metadata
    for name, tensor in tensors.items():
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
        header[name] = dict(dtype=_DTYPES[tensor.dtype], shape=list(tensor.shape), data_offsets=[offset, offset + len(raw)])
        payloads.append(raw)
        offset += len(raw)
    text = json.dumps(header, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 8)
    return struct.pack("<Q", len(text)) + text + b"".join(payloads)


def _read_safetensors(path):
    data = Path(path).read_bytes()
    length = int.from_bytes(data[:8], "little")
    header = json.loads(data[8:8 + length])
    metadata = header.pop("__metadata__", None)
    base = 8 + length
    tensors = {}
    for name, spec in header.items():
        start, end = spec["data_offsets"]
        tensors[name] = torch.frombuffer(bytearray(data[base + start:base + end]),
                                         dtype=_TORCH[spec["dtype"]]).reshape(spec["shape"])
    return tensors, metadata


def _atomic_write(path, data):
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(prefix=".reply-ref-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        journaling.fsync_directory(path.parent)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def layer_index(unit):
    if not unit.startswith("layer-") or not unit[6:].isdigit():
        raise ValueError(f"routed unit {unit!r} is not a decoder layer")
    return int(unit[6:])


def _windows(batches, tokens):
    """Group per-prompt route batches into windows of at least ``tokens`` rows (the last may be short)."""
    window, count = [], 0
    for batch in batches:
        window.append(batch)
        count += len(batch[0])
        if count >= tokens:
            yield window, count
            window, count = [], 0
    if window:
        yield window, count


class LayerSums:
    """The ``calibrate.DownInputMean`` of each routed layer among ``units`` (the decoder's, ``decoder_units``), one
    file per layer under ``directory``.

    A file is durable before its layer seals, and the layer's evidence names its digest: a resumed pass finishes
    from the sums its sealed layers saved, and a rerun of the open layer rewrites that layer's file.
    """

    def __init__(self, directory, units):
        self.directory, self.units = Path(directory), frozenset(units)
        self.directory.mkdir(parents=True, exist_ok=True)

    def save(self, unit, means):
        """Write the layer's sums; returns the evidence its seal carries."""
        layer = layer_index(unit)
        data = _safetensors_bytes(dict(sums=means.sums, rows=means.rows),
                                  dict(schema=f"{SCHEMA}-partial", layer=str(layer)))
        _atomic_write(layer_file(self.directory, layer), data)
        return dict(coverage(layer, means.rows), xxh3_128=xxhash.xxh3_128_hexdigest(data))

    def check(self, journal):
        """Every sealed layer's file holds the bytes its evidence names."""
        for unit in journal.sealed:
            saved = journal.evidence(unit).get("reply_ref")
            path = None if saved is None else layer_file(self.directory, saved["layer"])
            if path is not None and not (path.is_file() and journaling.file_digest(path) == saved["xxh3_128"]):
                raise journaling.JournalCorrupt(f"the saved down_proj input sums of {unit} differ from the journal: "
                                                f"{path}")


def layer_file(directory, layer):
    return Path(directory) / f"layer-{layer:05d}.safetensors"


class ReplyRefPass:
    """The encode's causal pass without Hessians or encodes; one routed layer at a time.

    Experts of the open layer stay resident while the layer's tokens pass in windows: each
    window builds an ``ExpertBank`` (natural routes only), feeds every natural row through
    ``down_input`` and ``down`` and reduces the routed sum in MCQ's order. The finished
    layer's sums are saved under ``layers/`` before its journal seal.
    """

    def __init__(self, adapter, prefetcher, journal, layers, *, device, window_tokens=WINDOW_TOKENS, hooks=None):
        if type(window_tokens) is not int or window_tokens <= 0:
            raise ValueError("window_tokens must be a positive integer")
        self.adapter, self.prefetcher, self.journal = adapter, prefetcher, journal
        self.sums, self.device = LayerSums(layers, adapter.units()), torch.device(device)
        self.window_tokens, self.hooks = window_tokens, hooks or {}

    def run(self):
        self.sums.check(self.journal)
        on_sealed = getattr(self.adapter, "on_sealed", None)
        if on_sealed is not None:
            for unit in self.journal.sealed:
                on_sealed(unit, calibrate.UnitContext(
                    unit, self.device, None, None,
                    persistent=lambda name: self.journal.root / "stores" / name))
        for unit in self.adapter.units():
            if unit not in self.journal.sealed:
                self.unit(unit)

    @torch.inference_mode()
    def unit(self, unit):
        adapter, journal, device = self.adapter, self.journal, self.device
        forward_only = bool(getattr(adapter, "is_forward_only", None) and adapter.is_forward_only(unit))
        plan = adapter.read_plan(unit)
        context = calibrate.UnitContext(
            unit, device, (lambda *keys, start=0, stop=None: journal.edge().records(
                *keys, start=start, stop=stop, device=device)),
            lambda name: journal.scratch(unit, name),
            persistent=lambda name: journal.root / "stores" / name)
        journal.progress(phase="core", unit=unit, groups_done=0, groups=max(0, len(plan) - 1))
        module = None
        if plan:
            lease = self.prefetcher.take(plan[0].id)
            module = adapter.build(unit, lease.tensors, context)
            lease.release(after=calibrate.h2d_event(device))
        for read in (read for read in plan[1:] if read.native):
            lease = self.prefetcher.take(read.id)
            adapter.gather(module, lease.tensors, context)
            lease.release(after=calibrate.h2d_event(device))
        plan = [*plan[:1], *(read for read in plan[1:] if not read.native)]
        for _ in adapter.stages(module, context):
            pass    # source forward to the routed input: nothing is captured or encoded
        spec = adapter.expert_groups(unit)
        combined, evidence = None, {}
        boundary_written = False
        if spec is not None:
            math = adapter.expert_math(module, context)
            weights = self._resident(plan[1:], spec, math, unit)
            accumulator = None if forward_only else calibrate.DownInputMean(spec.count, math.intermediate, device)
            combined_device = torch.device("cpu") if spec.reduce_on_cpu else device
            combined_dtype = getattr(adapter, "combined_dtype", torch.float32)
            buffers, workspace = encode.GatherBuffers.allocate(spec, device), math.workspace(device)
            journal.progress(phase="experts")
            slices = spec.replay_slices if len(spec.replay_slices) > 1 else ()
            if slices:
                edge = journal.next_edge(unit)
                routes_iter = iter(adapter.routes(module, context))
                total_offset = 0
                for rec_start, rec_stop, row_start, row_stop in slices:
                    slice_rows = row_stop - row_start
                    slice_batches, gathered = [], 0
                    while gathered < slice_rows:
                        batch = next(routes_iter)
                        slice_batches.append(batch)
                        gathered += len(batch[0])
                    if gathered != slice_rows:
                        raise ValueError(f"{unit}: route slice {gathered} != expected {slice_rows}")
                    part_combined = torch.empty((slice_rows, spec.width), device=combined_device, dtype=combined_dtype)
                    part_offset = 0
                    for window, count in _windows(slice_batches, self.window_tokens):
                        bank = calibrate.ExpertBank(window, tokens=count, width=spec.width, experts=spec.count,
                                                    top_k=spec.top_k, device=device, input_dtype=spec.input_dtype,
                                                    prior_weight=0)
                        del window
                        reducer = bank.reducer(result_device="cpu" if spec.reduce_on_cpu else None)
                        for expert in range(spec.count):
                            reducer.add(expert, self._outputs(bank, expert, weights[expert], math, accumulator,
                                                              buffers, workspace))
                        part_combined[part_offset:part_offset + count].copy_(reducer.finish())
                        part_offset += count
                        total_offset += count
                        del bank, reducer
                        self._hook("window", unit=unit, tokens=total_offset)
                    del slice_batches
                    context.record_slice = (rec_start, rec_stop)
                    try:
                        for record in adapter.finish(module, context, part_combined, None):
                            for value in record.values():
                                if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                                    raise ValueError(f"{unit} produced nonfinite activations")
                            edge.append(record)
                    finally:
                        context.record_slice = None
                    del part_combined
                if next(routes_iter, None) is not None or total_offset != adapter.tokens(unit):
                    raise ValueError(f"{unit} routed {total_offset} tokens, expected {adapter.tokens(unit)}")
                boundary_written = True
            else:
                combined = torch.empty((adapter.tokens(unit), spec.width), device=combined_device, dtype=combined_dtype)
                offset = 0
                for window, count in _windows(adapter.routes(module, context), self.window_tokens):
                    bank = calibrate.ExpertBank(window, tokens=count, width=spec.width, experts=spec.count,
                                                top_k=spec.top_k, device=device, input_dtype=spec.input_dtype,
                                                prior_weight=0)
                    del window
                    reducer = bank.reducer(result_device="cpu" if spec.reduce_on_cpu else None)
                    for expert in range(spec.count):
                        reducer.add(expert, self._outputs(bank, expert, weights[expert], math, accumulator,
                                                          buffers, workspace))
                    combined[offset:offset + count].copy_(reducer.finish())
                    offset += count
                    del bank, reducer
                    self._hook("window", unit=unit, tokens=offset)
                if offset != len(combined):
                    raise ValueError(f"{unit} routed {offset} tokens, expected {len(combined)}")
            del weights, buffers, workspace
            if accumulator is not None:
                evidence = dict(reply_ref=self.sums.save(unit, accumulator))
                del accumulator
        if not boundary_written:
            edge = journal.next_edge(unit)
            for record in adapter.finish(module, context, combined, None):
                for value in record.values():
                    if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                        raise ValueError(f"{unit} produced nonfinite activations")
                edge.append(record)
        del combined, module
        if device.type == "cuda":
            torch.cuda.empty_cache()
        journal.progress(phase="seal")
        self._hook("seal", unit=unit)
        journal.seal(unit, evidence)
        on_sealed = getattr(adapter, "on_sealed", None)
        if on_sealed is not None:
            on_sealed(unit, context)
        journal.event("unit", unit=unit, prefetch=self.prefetcher.stats())

    def _hook(self, name, **fields):
        if name in self.hooks:
            self.hooks[name](**fields)

    def _resident(self, units, spec, math, unit):
        """Every expert of the layer on the device, copied out of its read leases in plan order."""
        weights = {}
        for done, read in enumerate(units, 1):
            lease = self.prefetcher.take(read.id)
            first = len(weights)
            for expert in range(first, min(first + spec.group_size, spec.count)):
                weights[expert] = {part: value.to(self.device, copy=True)
                                   for part, value in math.weights(lease.tensors, expert).items()}
            lease.release(after=calibrate.h2d_event(self.device))
            self.journal.progress(groups_done=done)
        if len(weights) != spec.count:
            raise ValueError(f"{unit} read {len(weights)} experts, expected {spec.count}")
        return weights

    @staticmethod
    def _outputs(bank, expert, weights, math, accumulator, buffers, workspace):
        rows, _ = bank.natural(expert)
        for chunk in bank.chunks(rows, buffers.gather, native_buffer=buffers.native):
            activation = math.down_input(chunk, weights, workspace)
            if accumulator is not None:
                accumulator.add(expert, activation)
            yield math.down(activation, weights, workspace)


def coverage(layer, rows):
    rows = rows.to(torch.int64)
    ordered = rows.sort().values
    return dict(layer=layer, experts=len(rows), rows_total=int(rows.sum()), rows_min=int(ordered[0]),
                rows_median=int(ordered[len(ordered) // 2]), rows_max=int(ordered[-1]),
                below_min_rows=int((rows < MIN_ROWS).sum()), zero_rows=int((rows == 0).sum()))


def sidecar_bytes(layer_files, source):
    """The sidecar from saved per-layer sums: ``{layer: path}`` -> (bytes, geometry, coverage rows)."""
    tensors, report, geometry = {}, [], None
    for layer in sorted(layer_files):
        saved, metadata = _read_safetensors(layer_files[layer])
        if metadata != dict(schema=f"{SCHEMA}-partial", layer=str(layer)):
            raise ValueError(f"saved sums for layer {layer} are not this tool's")
        accumulator = calibrate.DownInputMean.__new__(calibrate.DownInputMean)
        accumulator.sums, accumulator.rows = saved["sums"], saved["rows"]
        shape = tuple(accumulator.sums.shape)
        if geometry not in (None, shape):
            raise ValueError("routed layers disagree on expert count or intermediate width")
        geometry = shape
        if int(accumulator.rows.max()) > 2 ** 31 - 1:
            raise ValueError("natural row count exceeds I32")
        mean, rows = mc_manifest.reply_ref_tensors(layer)
        tensors[mean] = accumulator.mean()
        tensors[rows] = accumulator.rows.to(torch.int32)
        report.append(coverage(layer, accumulator.rows))
    plan = file_layout.plan_files({STACK: {name: t.numel() * t.element_size() for name, t in tensors.items()}})
    if list(plan) != [SIDECAR]:
        raise ValueError(f"the reply-ref stack must be one file, got {sorted(plan)}")
    return _safetensors_bytes(tensors, mc_manifest.reply_ref_metadata(source)), geometry, report


def producer_commit(commit=None):
    """The producing checkout's commit: given, or this checkout's HEAD. Resolved before a run starts."""
    if commit is None:
        commit = subprocess.run(["git", "-C", str(REPOSITORY), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    if len(commit) != 40 or any(c not in "0123456789abcdef" for c in commit):
        raise ValueError(f"producer commit must be a 40-hex SHA, got {commit!r}")
    return commit


def manifest_entry(sha256, *, source, layers, experts, intermediate, dataset, tokens, commit):
    """The ``reply_ref`` manifest object (RFC #573 R2 section 4); validated before it is returned."""
    entry = dict(schema=SCHEMA, file=SIDECAR, sha256=sha256,
                 source=dict(repo=source["repo"], revision=source["revision"]), layers=sorted(layers),
                 experts=experts, intermediate=intermediate, dtype="F32", min_rows=MIN_ROWS,
                 calibration=dict(dataset={key: dataset[key] for key in mc_manifest.REPLY_REF_DATASET},
                                  tokens=tokens, method=METHOD, producer=dict(commit=producer_commit(commit))))
    return mc_manifest.validate_reply_ref(entry, entry["source"])


def finalize(root, layers, *, source, dataset, tokens, commit):
    """Assemble ``ROOT/output`` from the saved layers: the sidecar, then the receipt naming it."""
    root = Path(root)
    output = root / "output"
    output.mkdir(parents=True, exist_ok=True)
    data, (experts, intermediate), report = sidecar_bytes(
        {layer: layer_file(root / "layers", layer) for layer in layers}, source)
    _atomic_write(output / SIDECAR, data)
    entry = manifest_entry(hashlib.sha256(data).hexdigest(), source=source, layers=layers, experts=experts,
                           intermediate=intermediate, dataset=dataset, tokens=tokens, commit=commit)
    mc_manifest.check_reply_ref_file(output, entry)
    receipt = dict(entry=entry, bytes=len(data), coverage=report,
                   totals=dict(layers=len(report), experts=sum(r["experts"] for r in report),
                               below_min_rows=sum(r["below_min_rows"] for r in report),
                               zero_rows=sum(r["zero_rows"] for r in report)))
    journaling.atomic_json(output / RECEIPT, receipt)
    return receipt


# Families.
def family_adapter(name):
    """The MCQ family adapter by its recipe name (``mcq/adapters/<name>.py``)."""
    from . import adapters
    return adapters.load(name)


def decoder_units(adapter, layers=None):
    """``embed`` and the target decoder layers in causal order: no head, no MTP drafter layer."""
    count = adapter.layers if layers is None else layers
    if type(count) is not int or not 0 < count <= adapter.layers:
        raise ValueError(f"--layers must be between 1 and {adapter.layers}")
    return ["embed", *[unit for unit in adapter.units()
                       if unit.startswith("layer-") and layer_index(unit) < count]]


def decoder_pass_units(adapter, layers=None):
    """Causal units required to traverse the first ``layers`` decoder layers (including forward-only pre-passes)."""
    count = adapter.layers if layers is None else layers
    if type(count) is not int or not 0 < count <= adapter.layers:
        raise ValueError(f"--layers must be between 1 and {adapter.layers}")
    hook = getattr(adapter, "pilot_units", None)
    if hook is not None:
        return hook(count)
    return decoder_units(adapter, count)


def _corpus_records(corpus):
    from . import panel_corpus
    manifest = json.loads((Path(corpus) / "manifest.json").read_text())
    return panel_corpus.load_token_records(
        corpus, "calibration", full=True,
        long_context_mode=manifest["contract"].get("long_context_mode", "windowed")), manifest


def corpus(family, source_path, panel, root):
    """Render the pinned panel with the source checkpoint's own tokenizer into ``ROOT/corpus``: long documents whole
    where the family calibrates on them, as its encode does. ``run`` takes an encode's ``RUN_ROOT/corpus`` as well."""
    from . import panel_corpus
    adapter_class = family_adapter(family)
    source = sourcing.SnapshotSource(Path(source_path).resolve(strict=True))
    extra = adapter_class.corpus_options(source.snapshot) if hasattr(adapter_class, "corpus_options") else {}
    manifest = panel_corpus.prepare_panel_corpus(
        source.snapshot, panel, Path(root) / "corpus", source_repo=source.repo, source_revision=source.revision,
        chat_kwargs=adapter_class.chat, panel_revision=panel_corpus.V3_PANEL.revision, full=True,
        long_context_mode="full" if getattr(adapter_class, "whole_documents", False) else "windowed",
        heldout_length_witness=getattr(adapter_class, "heldout_length_witness", None), **extra)
    return dict(dataset=manifest["dataset"], components=manifest["components"])


def identity(source, adapter, corpus_digest, *, window_tokens, numeric_files):
    pins = adapter.pins() if hasattr(adapter, "pins") else {}
    return journaling.numeric_identity(
        source=source.identity(), corpus=corpus_digest,
        recipe=dict(tool="reply-ref", method=METHOD, adapter=adapter.name, units=adapter.units(),
                    window_tokens=window_tokens, pins=pins),
        fork_pin=None, numeric_files=numeric_files, contract=dict(accumulation="fp64-column-sum", output="f32"))


def routed_layers(adapter):
    return [layer_index(unit) for unit in decoder_units(adapter) if adapter.expert_groups(unit) is not None]


def source_pass(adapter_class, source, prompts, root, *, corpus_digest, dataset, device, layers=None,
                window_tokens=WINDOW_TOKENS, commit=None):
    """Run or resume the source pass under ``root``; a complete pass ends with the sidecar and receipt.

    ``prompts`` are the calibration split's token rows in corpus order, ``corpus_digest`` their
    prepared manifest's identity and ``dataset`` its pinned panel (repo, revision, SHA256SUMS digest).
    """
    commit = producer_commit(commit)
    root = Path(root).resolve()
    probe = adapter_class(source, [])
    adapter = adapter_class(source, prompts, units=decoder_pass_units(probe, layers))
    numeric = [__file__, calibrate.__file__, encode.__file__, *adapter.numeric_files]
    key = identity(source, adapter, corpus_digest, window_tokens=window_tokens, numeric_files=numeric)
    journal = journaling.Journal(root / "journal", root / "journal-output", key, [])
    read_plan = [group for unit in adapter.units() if unit not in journal.sealed for group in adapter.read_plan(unit)]
    started = time.time()
    try:
        if read_plan:
            with source.open(read_plan, root / "prefetch") as prefetcher:
                ReplyRefPass(adapter, prefetcher, journal, root / "layers", device=device,
                             window_tokens=window_tokens).run()
    finally:
        journal.close()
    result = dict(status="pilot" if layers is not None else "complete", units=journal.sealed,
                  seconds=round(time.time() - started, 1))
    if layers is None:
        receipt = finalize(root, routed_layers(adapter), source=dict(repo=source.repo, revision=source.revision),
                           dataset=dataset, tokens=adapter.tokens(adapter.units()[-1]), commit=commit)
        result.update(sidecar=str(root / "output" / SIDECAR), sha256=receipt["entry"]["sha256"],
                      totals=receipt["totals"])
    journaling.atomic_json(root / "run.json", dict(result, identity=journal.key))
    return result


def _prepared(family, source_path, root):
    adapter_class = family_adapter(family)
    source = sourcing.SnapshotSource(Path(source_path).resolve(strict=True))
    corpus_dir = Path(root).resolve() / "corpus"
    records, manifest = _corpus_records(corpus_dir)
    if (manifest["source"]["repo_id"], manifest["source"]["revision"]) != (source.repo, source.revision):
        raise ValueError("the prepared corpus was rendered from a different source checkpoint")
    return adapter_class, source, [torch.tensor(row["input_ids"]) for row in records], manifest, corpus_dir


def run(family, source_path, root, *, device, layers=None, window_tokens=WINDOW_TOKENS, commit=None):
    profiles.limit_gpu(device)
    adapter_class, source, prompts, manifest, corpus_dir = _prepared(family, source_path, root)
    return source_pass(adapter_class, source, prompts, root, corpus_digest=journaling.file_digest(
        corpus_dir / "manifest.json"), dataset=manifest["dataset"], device=device, layers=layers,
        window_tokens=window_tokens, commit=commit)


def refinalize(family, source_path, root, *, commit):
    """Assemble the sidecar of a pass that completed under an earlier revision of this tool.

    The saved per-layer sums do not depend on the manifest schema. The journal must hold every
    decoder unit for this source and this corpus; only its code identity may differ.
    """
    adapter_class, source, prompts, manifest, corpus_dir = _prepared(family, source_path, root)
    adapter = adapter_class(source, prompts, units=decoder_pass_units(adapter_class(source, [])))
    root = Path(root).resolve()
    saved = json.loads((root / "journal/identity.json").read_text())["identity"]
    frontier = json.loads((root / "journal/frontier.json").read_text())
    if (saved["source"] != source.identity() or saved["corpus"] != journaling.file_digest(corpus_dir / "manifest.json")
            or saved["recipe"]["units"] != adapter.units() or frontier["units"] != adapter.units()):
        raise ValueError("the journal is not a complete pass of this source and corpus")
    receipt = finalize(root, routed_layers(adapter), source=dict(repo=source.repo, revision=source.revision),
                       dataset=manifest["dataset"], tokens=adapter.tokens(adapter.units()[-1]), commit=commit)
    return dict(status="complete", sidecar=str(root / "output" / SIDECAR), sha256=receipt["entry"]["sha256"],
                totals=receipt["totals"])


# The family store: one sidecar per source, linked by every quant of that source.
def store_entry(store, source):
    """``(directory, receipt)`` of the stored sidecar of ``source`` = {repo, revision}, or (dir, None)."""
    directory = Path(store) / f"{source['repo'].replace('/', '--')}@{source['revision']}"
    path = directory / RECEIPT
    if not path.is_file():
        return directory, None
    receipt = json.loads(path.read_text())
    entry = mc_manifest.validate_reply_ref(receipt["entry"], dict(repo=source["repo"], revision=source["revision"]))
    mc_manifest.check_reply_ref_file(directory, entry)
    return directory, receipt


def publish_to_store(store, output):
    """Copy a finished ``output`` (sidecar, then receipt) into the store; an existing entry must match."""
    receipt = json.loads((Path(output) / RECEIPT).read_text())
    directory, existing = store_entry(store, receipt["entry"]["source"])
    if existing is not None:
        if existing["entry"]["sha256"] != receipt["entry"]["sha256"]:
            raise ValueError(f"the store already holds a different sidecar for this source: {directory}")
        return directory
    directory.mkdir(parents=True, exist_ok=True)
    _atomic_write(directory / SIDECAR, (Path(output) / SIDECAR).read_bytes())
    journaling.atomic_json(directory / RECEIPT, receipt)
    store_entry(store, receipt["entry"]["source"])
    return directory


# Attaching to a local package.
def attach(package, root):
    """Copy ``ROOT/output``'s sidecar into a local MC package and add its entry to ``cuteafd-mc.json`` (a FITQ 2.0
    package: to its ``cuteafd.json``, ``fitq2.attach_reply_ref``).

    ``ROOT`` is a run root or a family-store directory (``ROOT/output`` or ``ROOT`` holds the
    receipt). The entry must bind to the package's own source checkpoint. A Hub cache snapshot is
    refused: its files are a published revision.
    """
    package, output = Path(package), Path(root) / "output"
    if not (output / RECEIPT).is_file():
        output = Path(root)
    if package.resolve().parent.name == "snapshots" and package.resolve().parent.parent.name.startswith("models--"):
        raise ValueError("refusing to patch a Hub cache snapshot in place; attach to a local package copy")
    entry = json.loads((output / RECEIPT).read_text())["entry"]
    if (package / "cuteafd.json").is_file() and not (package / mc_manifest.MANIFEST).exists():
        from . import fitq2          # a FITQ 2.0 package: the entry goes in its cuteafd.json
        return fitq2.attach_reply_ref(package, entry, output / SIDECAR)
    manifest_path = package / mc_manifest.MANIFEST
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    mc_manifest.validate(manifest, package)
    mc_manifest.check_reply_ref_file(output, entry)
    manifest["reply_ref"] = entry
    mc_manifest.validate(manifest, package)          # binds the entry to the package's source
    descriptor, temporary = tempfile.mkstemp(prefix=".reply-ref-", dir=package)
    os.close(descriptor)
    try:
        shutil.copyfile(output / SIDECAR, temporary)
        os.replace(temporary, package / SIDECAR)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    mc_manifest.check_reply_ref_file(package, entry)
    text = (json.dumps(manifest, indent=2, sort_keys=True) if raw.startswith(b"{\n")
            else journaling.canonical(manifest)) + "\n"
    _atomic_write(manifest_path, text.encode())     # replaces a symlinked manifest, never its target
    return dict(package=str(package), sha256=entry["sha256"], layers=len(entry["layers"]))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("corpus", "run", "refinalize", "store", "attach"))
    parser.add_argument("package", nargs="?", type=Path, help="attach: the local MC package directory")
    parser.add_argument("--family", help=f"{', '.join(FAMILIES)} (or another MCQ adapter name)")
    parser.add_argument("--source", type=Path, help="the source checkpoint snapshot (BF16 or vendor)")
    parser.add_argument("--panel", type=Path, help="corpus: the pinned panel dataset snapshot")
    parser.add_argument("--root", required=True, type=Path, help="run root: corpus, journal, saved layers, output")
    parser.add_argument("--store", type=Path, help="store: the family store directory to publish into")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layers", type=int, help="pilot: the first N decoder layers, no sidecar")
    parser.add_argument("--producer-commit", help="run: the producing cuteafd commit (default: this checkout's HEAD)")
    parser.add_argument("--window-tokens", type=int, default=WINDOW_TOKENS,
                        help="routed tokens per expert bank (memory; part of the run identity)")
    args = parser.parse_args(argv)
    if args.command == "attach":
        if args.package is None:
            parser.error("attach needs PACKAGE")
        result = attach(args.package, args.root)
    elif args.command == "store":
        if args.store is None:
            parser.error("store needs --store")
        result = dict(store=str(publish_to_store(args.store, args.root / "output")))
    else:
        if args.family is None or args.source is None:
            parser.error(f"{args.command} needs --family and --source")
        args.root.mkdir(parents=True, exist_ok=True)
        if args.command == "corpus":
            if args.panel is None:
                parser.error("corpus needs --panel")
            result = corpus(args.family, args.source, args.panel, args.root)
        elif args.command == "refinalize":
            result = refinalize(args.family, args.source, args.root, commit=args.producer_commit)
        else:
            result = run(args.family, args.source, args.root, device=args.device, layers=args.layers,
                         window_tokens=args.window_tokens, commit=args.producer_commit)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
