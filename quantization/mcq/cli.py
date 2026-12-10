"""``python -m quantization.mcq {audit,corpus,preflight,run,verify} --recipe RECIPE --root RUN_ROOT``
and ``python -m quantization.mcq publish OUTPUT --repo ORG/NAME --baseline FILE --root RUN_ROOT [--private] [--dry-run]``
and ``python -m quantization.mcq postpublish-inputs --root RUN_ROOT`` (the packet and the token-free Hub audit
that ``mc_postpublish.py stage`` takes; see ``postpublish_inputs.py``)

One recipe file names everything that decides the output: the adapter, the
source snapshot path, one codebook, the expert width, the core widths, the
panel revision, the pinned numerics contract and the output directory. Nothing
else is configurable. ``core_widths = []`` makes a plain package (routed
experts in EXL3, the source's core kept byte for byte, no MC views); any other
list makes an MC package with one compact view per width. The run root holds this run's journal, prefetch scratch,
prepared corpus, preflight boundaries and receipts; it is orchestration.

Order: ``corpus`` (render the panel), ``audit``, ``preflight`` (reference
forward), ``run`` (``--layers N`` for a pilot over the leading layers), then
``verify``. Publishing (``publish``; its environment and run recipe are in ``publish.py``) is a separate step after a verification whose package checks all passed (the loader check is optional).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import json
import os
from pathlib import Path
import shlex
import shutil
import sys
import _thread
import tomllib

from . import postpublish_inputs, publish as publishing
import hub_lfs

RECIPE_KEYS = ("adapter", "source", "codebook", "expert_bits", "core_widths", "panel_revision", "numerics", "output")


@dataclass(frozen=True)
class Recipe:
    adapter: str
    source: Path
    codebook: str
    expert_bits: int
    core_widths: tuple
    panel_revision: str
    numerics: dict
    output: Path

    @classmethod
    def load(cls, path):
        from .calibrate import NumericContract
        document = tomllib.loads(Path(path).read_text())
        if tuple(sorted(document)) != tuple(sorted(RECIPE_KEYS)):
            raise ValueError(f"a recipe has exactly these keys: {', '.join(RECIPE_KEYS)}; "
                             f"got {', '.join(sorted(document))}")
        widths, bits, numerics = document["core_widths"], document["expert_bits"], document["numerics"]
        if (not isinstance(widths, list) or any(type(width) is not int for width in widths)
                or len(set(widths)) != len(widths) or type(bits) is not int
                or not all(isinstance(document[key], str) and document[key]
                           for key in ("adapter", "source", "codebook", "panel_revision", "output"))):
            raise ValueError("invalid recipe field types")
        allowed = {field.name for field in fields(NumericContract)}
        if not isinstance(numerics, dict) or not {"covariance", "host_class"} <= numerics.keys() <= allowed:
            raise ValueError(f"[numerics] pins covariance and host_class, and may pin {sorted(allowed)}")
        return cls(document["adapter"], Path(document["source"]), document["codebook"], bits, tuple(widths),
                   document["panel_revision"], dict(numerics), Path(document["output"]))

    def contract(self):
        from .calibrate import NumericContract
        return NumericContract(**self.numerics)

    def identity(self):
        """The recipe as the numeric identity sees it: no locations."""
        return dict(adapter=self.adapter, codebook=self.codebook, expert_bits=self.expert_bits,
                    core_widths=list(self.core_widths), panel_revision=self.panel_revision)


def _source(recipe):
    from . import source as sourcing
    return sourcing.SnapshotSource(recipe.source.resolve(strict=True))


def _records(root, recipe, split):
    """A prepared panel split, in corpus order, pinned to the recipe's panel revision."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import panel_corpus
    corpus = Path(root) / "corpus"
    manifest = json.loads((corpus / "manifest.json").read_text())
    pin = panel_corpus.panel_pin(recipe.panel_revision)
    if manifest["dataset"].get("revision") != pin.revision or manifest["dataset"].get("repo_id") != pin.repo_id:
        raise ValueError("the prepared corpus was rendered from a different panel revision")
    return panel_corpus.load_token_records(corpus, split, full=True), manifest


def _options(recipe):
    return dict(core_widths=recipe.core_widths, expert_bits=recipe.expert_bits)


def _pilot(adapter_class, source, recipe, layers):
    if layers is None:
        return None
    adapter = adapter_class(source, [], **_options(recipe))
    # Bounded by the decoder layers, not the unit list (which also holds the embedding, the head
    # and drafter units): a pilot is always strictly shorter than the decoder and never a package.
    if type(layers) is not int or not 0 < layers < adapter.layers:
        raise ValueError(f"--layers must be between 1 and {adapter.layers - 1}: a pilot is shorter than "
                         f"the {adapter.layers}-layer decoder")
    return adapter.units()[:1 + layers]


def _plan(recipe, adapter, codebook):
    """The file plan; a plain package exactly when the recipe asks for one."""
    from . import writer
    plan = writer.Plan(adapter, codebook)
    if plan.plain != (not recipe.core_widths):
        raise ValueError(f"core widths {list(recipe.core_widths)} but the adapter plans "
                         f"{'no' if plan.plain else 'a'} quantized core")
    return plan


def _identity(recipe, root, source, adapter, **scope):
    """Everything that decides the numbers: source, corpus, recipe, contract, the fork and the
    adapter's vendor pins, and the numeric source files. ``scope`` adds a run's unit list."""
    from . import calibrate, encode, fork, journal as journaling
    return journaling.numeric_identity(
        source=source.identity(), corpus=journaling.file_digest(Path(root) / "corpus/manifest.json"),
        recipe=dict(recipe.identity(), pins=adapter.pins(), **scope), fork_pin=fork.pin(),
        numeric_files=[calibrate.__file__, encode.__file__, *adapter.numeric_files],
        contract=recipe.contract().identity())


def _require_preflight(root, binding, units, scope):
    """The receipt and the held-out boundaries beside it belong to exactly this recipe, contract,
    corpus and code; a run root reused after any of them changed needs a new preflight. ``units``
    are the representative units this pass needs and ``scope`` every unit it runs: a receipt made
    for a pilot admits that pilot's units only (the pilot itself or a shorter one), whatever
    representative prefix the two share."""
    path = Path(root) / "preflight.json"
    receipt = json.loads(path.read_text()) if path.exists() else {}
    if receipt.get("status") != "passed" or receipt.get("binding") != binding:
        raise ValueError("this needs a passed reference-forward preflight of the same source, recipe, "
                         "numerics contract, pins and corpus in the run root")
    made_for = receipt.get("scope")
    missing = [unit for unit in units if unit not in receipt.get("units", [])]
    missing += [] if made_for is None else [unit for unit in scope if unit not in made_for]
    if missing:
        raise ValueError(f"the preflight in the run root was scoped to a shorter pass: it lacks {missing[:4]}")


def corpus(recipe, root, panel):
    """Render the pinned panel with the checkpoint's own tokenizer into ``root/corpus``."""
    from . import adapters
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import panel_corpus
    adapter, source = adapters.load(recipe.adapter), _source(recipe)
    manifest = panel_corpus.prepare_panel_corpus(
        source.snapshot, panel, Path(root) / "corpus", source_repo=source.repo, source_revision=source.revision,
        chat_kwargs=adapter.chat, panel_revision=recipe.panel_revision, full=True, long_context_mode="windowed",
        heldout_length_witness=getattr(adapter, "heldout_length_witness", None))
    return dict(dataset=manifest["dataset"], components=manifest["components"])


def audit(recipe, root, *, layers=None):
    """Roles for every source tensor, the planned files and the working set. Reads headers only."""
    import torch
    from . import adapters, encode, profiles
    adapter_class, source = adapters.load(recipe.adapter), _source(recipe)
    prompts = []
    if (Path(root) / "corpus/manifest.json").exists():
        prompts = [torch.tensor(row["input_ids"]) for row in _records(root, recipe, "calibration")[0]]
    adapter = adapter_class(source, prompts, units=_pilot(adapter_class, source, recipe, layers), **_options(recipe))
    report = adapter.audit()
    plan = _plan(recipe, adapter, encode.ForkCodec(recipe.codebook).codebook)
    stacks = {}
    for filename in plan.files:
        row = stacks.setdefault(plan.stacks[filename], dict(files=0, bytes=0))
        row["files"] += 1
        row["bytes"] += plan.sizes[filename]
    report.update(kind="plain" if plan.plain else "mc", views=list(plan.views), output_bytes=plan.total_bytes,
                  stacks=stacks,
                  working_set=adapter.working_set(profiles.profile(recipe.contract().host_class).workers)
                  if prompts else None)
    return report


def preflight(recipe, root, *, device, layers=None):
    """``layers`` scopes the preflight to a pilot's units, for an adapter that bounds it (see
    ``preflight.run``); the receipt then admits that pilot only."""
    import torch
    from . import adapters, journal as journaling, preflight as preflighting
    adapter_class, source = adapters.load(recipe.adapter), _source(recipe)
    records, _ = _records(root, recipe, "heldout")
    adapter = adapter_class(source, [], **_options(recipe))
    return preflighting.run(adapter_class, source, [torch.as_tensor(ids) for ids in adapter.probes(records)], root,
                            device=device, host_class=recipe.contract().host_class,
                            binding=journaling.digest(_identity(recipe, root, source, adapter)),
                            scope=_pilot(adapter_class, source, recipe, layers), **_options(recipe))


def _admit(journal, adapter, plan, read_plan, profile, workers, recipe, root, device, budgets):
    """Fail closed before layer 0: named memory owners and the disk peak. Budgets are injectable."""
    import torch
    from . import profiles, source as sourcing
    working = adapter.working_set(workers)
    if budgets is None:
        budgets = dict(mem_available=profiles.mem_available(), container_remaining=profiles.container_remaining())
        if profile.name == "discrete":
            free, total = torch.cuda.mem_get_info(device)
            budgets["device_free"] = profiles.device_budget(
                free, total, torch.cuda.memory_reserved(device), wsl2="microsoft" in os.uname().release.lower())
        budgets["disk_free"] = {str(path): shutil.disk_usage(path).free for path in (root, recipe.output)}
    host = dict(prefetch=sourcing.default_ram_window(read_plan)) if read_plan else {}
    memory = profiles.admit(profile, device_owners=working["device"], host_owners=host,
                            mem_available=budgets["mem_available"],
                            container_remaining=budgets.get("container_remaining"),
                            device_free=budgets.get("device_free"))
    committed = journal.committed()
    disk = {str(recipe.output): dict(output=plan.total_bytes - sum(committed.values())),
            str(root): dict(working["disk"], prefetch=sourcing.default_disk_window(read_plan))}
    if os.stat(root).st_dev == os.stat(recipe.output).st_dev:
        disk = {str(root): {**disk[str(recipe.output)], **disk[str(root)]}}
    for path, owners in disk.items():
        free = budgets["disk_free"][path] if isinstance(budgets["disk_free"], dict) else budgets["disk_free"]
        if sum(owners.values()) > free:
            raise OSError(f"{path} cannot hold {sum(owners.values())} bytes (free {free}): {owners}")
    journal.event("admission", memory=memory, disk=disk)


def _reply_ref(adapter_class, source, records, manifest, root, *, device, store):
    """Pre-stage (RFC #573 R2 section 5): the family's reply-reference sidecar from a SOURCE-only pass,
    linked from the family store when it holds one for this source, else computed under
    ``ROOT/reply-ref`` (and stored). Never from the causal quantized forward that follows."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    import reply_ref
    from . import journal as journaling
    return reply_ref.ensure(adapter_class, source, [torch.tensor(row["input_ids"]) for row in records],
                            Path(root) / "reply-ref", corpus_digest=journaling.file_digest(
                                Path(root) / "corpus/manifest.json"),
                            dataset=manifest["dataset"], device=device, store=store)


def run(recipe, root, *, device, layers=None, workers=None, witness=False, budgets=None, hooks=None,
        reply_ref_store=None):
    """Run or resume the causal pass; a complete pass ends with the package metadata.

    A complete MC pass first runs the reply-reference pre-stage; pilots and plain packages skip it."""
    import torch
    from . import adapters, calibrate, encode, fork, journal as journaling, profiles, writer
    root = Path(root).resolve()
    adapter_class, source = adapters.load(recipe.adapter), _source(recipe)
    records, manifest = _records(root, recipe, "calibration")
    adapter = adapter_class(source, [torch.tensor(row["input_ids"]) for row in records],
                            units=_pilot(adapter_class, source, recipe, layers), **_options(recipe))
    _require_preflight(root, journaling.digest(_identity(recipe, root, source, adapter)), adapter.preflight_units(),
                       adapter.units())
    adapter.audit()
    contract, codec = recipe.contract(), encode.ForkCodec(recipe.codebook)
    profile = profiles.profile(contract.host_class)
    plan = _plan(recipe, adapter, codec.codebook)
    reply = None
    if adapter.complete and not plan.plain:
        reply = _reply_ref(adapter_class, source, records, manifest, root, device=device, store=reply_ref_store)
    identity = _identity(recipe, root, source, adapter, units=adapter.units())
    provenance = dict(schema="cuteafd-mcq-v1", identity=journaling.digest(identity),
                      source=dict(repo=source.repo, revision=source.revision), fork=identity["fork"],
                      recipe=recipe.identity(), contract=identity["contract"], dataset=manifest["dataset"],
                      components=manifest["components"], corpus_manifest_xxh3_128=identity["corpus"])
    recipe.output.mkdir(parents=True, exist_ok=True)
    journal = journaling.Journal(root / "journal", recipe.output, identity, plan.files)
    sink = writer.Writer(journal, plan, adapter, codec.codebook, provenance=provenance, reply_ref=reply)
    read_plan = [group for unit in adapter.units() if unit not in journal.sealed for group in adapter.read_plan(unit)]
    workers = profile.workers if workers is None else workers
    watchdog = None
    try:
        if read_plan:
            _admit(journal, adapter, plan, read_plan, profile, workers, recipe, root, device, budgets)
            watchdog = journaling.Watchdog(
                journal, lambda progress: (journal.event("stall", **progress),
                                           print(f"mcq: no progress in {progress}", file=sys.stderr, flush=True)),
                lambda progress: (journal.event("stop", **progress), _thread.interrupt_main()))
            with source.open(read_plan, root / "prefetch", pin=profile.pin) as prefetcher:
                calibrate.CausalPass(adapter, prefetcher, journal, sink, codec=codec, contract=contract,
                                     profile=profile, device=device, workers=workers, witness=witness,
                                     hooks=dict(hooks or {}, seal=sink.seal)).run()
        result = dict(status="pilot", units=journal.sealed, output=str(recipe.output))
        if adapter.complete:
            result = sink.finalize()
        journaling.atomic_json(root / "run.json", dict(result, identity=journal.key, provenance=provenance))
        return result
    finally:
        if watchdog is not None:
            watchdog.close()
        journal.close()


def verify(recipe, root, *, device, layers=None, planner=None, plan_arguments=(), exhaustive=False, baseline=None):
    """Held-out bars from packed bytes; for a complete package also format, source bytes, the
    golden decode and, with ``planner``, the real loader: on all four MC views, or once on a
    plain package (whose native bytes are always compared exhaustively)."""
    import torch
    from . import adapters, encode, journal as journaling, verify as verifying
    root = Path(root).resolve()
    adapter_class, source = adapters.load(recipe.adapter), _source(recipe)
    codec = encode.ForkCodec(recipe.codebook)
    subject = adapter_class(source, [], units=_pilot(adapter_class, source, recipe, layers), **_options(recipe))
    plan = _plan(recipe, subject, codec.codebook)
    _require_preflight(root, journaling.digest(_identity(recipe, root, source, subject)), subject.preflight_units(),
                       subject.units())
    records, _ = _records(root, recipe, "heldout")
    probes = [torch.as_tensor(ids) for ids in subject.probes(records)]
    probe = adapter_class(source, probes, units=subject.preflight_units(), **_options(recipe))
    report = dict(status="pilot-passed", output=str(recipe.output), source=source.identity(), loader="not run",
                  heldout=verifying.heldout(probe, plan, codec, recipe.output, root, device=device))
    if subject.complete:
        report["package"] = (verifying.plain_package(subject, plan, codec.codebook, recipe.output) if plan.plain
                             else verifying.package(subject, plan, codec.codebook, recipe.output,
                                                    exhaustive=exhaustive))
        report["golden_decode"] = [verifying.golden_decode(plan, codec.codebook, recipe.output, module, bits,
                                                           device=device)
                                   for module, bits in verifying.golden_modules(plan)]
        report["status"] = "loader-pending"
        if planner is not None:
            report["loader"] = (verifying.loader_plain(recipe.output, planner, plan_arguments) if plan.plain
                                else verifying.loader_views(plan, recipe.output, planner, plan_arguments))
            report["status"] = "passed"
    if subject.complete and baseline is not None:
        report["inventory"] = publishing.inventory(recipe.output, baseline)  # What ``publish`` checks.
    journaling.atomic_json(root / "verification.json", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m quantization.mcq", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("audit", "corpus", "postpublish-inputs", "preflight", "publish", "run",
                                            "verify"))
    parser.add_argument("--recipe", type=Path, help="every command but publish and postpublish-inputs")
    parser.add_argument("--root", required=True, type=Path, help="this run's journal, scratch, corpus and receipts")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--layers", type=int, help="pilot: the embedding and the first N layers only "
                                                   "(preflight: scope the receipt to that pilot)")
    parser.add_argument("--panel", type=Path, help="corpus: the pinned panel dataset snapshot")
    parser.add_argument("--workers", type=int, help="run: expert slot workers (default: the memory profile's)")
    parser.add_argument("--reply-ref-store", type=Path,
                        help="run: the family store of reply-reference sidecars (one per source repo@revision); "
                             "linked when it holds this source's, else filled by the pre-stage")
    parser.add_argument("--witness", action="store_true",
                        help="run: record raw Hessian, route and boundary digests per layer (determinism matrix)")
    parser.add_argument("--planner", type=Path, help="verify: the cuteafd binary for the loader check")
    parser.add_argument("--plan-args", default="", help="verify: layout arguments passed to cuteafd plan")
    parser.add_argument("--exhaustive", action="store_true",
                        help="verify: compare every native byte with the source, not its first and last "
                             "megabyte (always, for a plain package)")
    publication = parser.add_argument_group("publish")
    publication.add_argument("output", nargs="?", type=Path, help="publish: the finished package directory")
    publication.add_argument("--repo", help="publish: target Hub repository, ORG/NAME")
    publication.add_argument("--baseline", type=Path, help="publish: the package's sha256sum baseline file; verify: record the package inventory from it")
    publication.add_argument("--private", action="store_true", help="publish: create or require a private repository")
    publication.add_argument("--dry-run", action="store_true", help="publish: print files, sizes and batches only")
    hub_lfs.add_arguments(publication)
    args = parser.parse_args(argv)
    if args.command == "publish":
        if not (args.output and args.repo and args.baseline):
            parser.error("publish needs OUTPUT, --repo and --baseline")
        print(json.dumps(publishing.main(args), sort_keys=True), flush=True)
        return
    if args.command == "postpublish-inputs":
        print(json.dumps(postpublish_inputs.main(args), sort_keys=True), flush=True)
        return
    if args.recipe is None:
        parser.error(f"{args.command} needs --recipe")
    recipe = Recipe.load(args.recipe)
    args.root.mkdir(parents=True, exist_ok=True)
    if args.command == "corpus":
        if args.panel is None:
            parser.error("corpus needs --panel")
        result = corpus(recipe, args.root, args.panel)
    elif args.command == "audit":
        result = audit(recipe, args.root, layers=args.layers)
    elif args.command == "preflight":
        result = preflight(recipe, args.root, device=args.device, layers=args.layers)
    elif args.command == "run":
        result = run(recipe, args.root, device=args.device, layers=args.layers, workers=args.workers,
                     witness=args.witness, reply_ref_store=args.reply_ref_store)
    else:
        result = verify(recipe, args.root, device=args.device, layers=args.layers, planner=args.planner,
                        plan_arguments=shlex.split(args.plan_args), exhaustive=args.exhaustive, baseline=args.baseline)
    print(json.dumps(result, sort_keys=True), flush=True)
