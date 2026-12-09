"""Reference-forward preflight: the adapter's calibration path against the vendor forward.

Before any quantization, the real causal pass runs over a few held-out prompt
tails with a pass-through codec (every "reconstruction" is the native weight),
on the adapter's representative units. Each unit's output boundary is compared
with the vendor module's own forward of the same input: bit for bit where the
adapter says the path is exact, within its bar where the routed sum is reduced
in a different order. A wiring error in ``stages``, ``routes``, ``expert_math``
or ``finish`` stops here, not after a day of encodes.

The input boundary of every unit is kept under ``heldout/<unit>``: these are
the held-out activations ``verify.heldout`` measures packed bytes against.
"""
from __future__ import annotations

from pathlib import Path
import shutil

import torch

from . import calibrate, journal as journaling, profiles


class Passthrough:
    """A codec that changes nothing: the pass propagates native weights."""
    name = "native"

    def supports(self, bits):
        return True

    def encode(self, weight, raw, bits, device):
        return dict(weight=weight.detach().clone()), dict(hessian_weighted_relative_error=0.0)

    def reconstruct(self, packed, shape, device):
        return packed["weight"].to(device)


class _Discard:
    def original(self, unit, lease):
        pass

    def core(self, unit, name, packed, metrics):
        pass

    def experts(self, unit, group, packed, metrics):
        pass


def nmse(actual, expected):
    """Squared error over reference energy, summed in FP64."""
    expected = expected.double()
    return float((actual.double() - expected).square().sum() / expected.square().sum().clamp_min(1e-300))


def _compare(unit, ours, theirs, exact, bar):
    if len(ours) != len(theirs):
        raise ValueError(f"{unit} differs from the vendor forward: {len(ours)} records against {len(theirs)}")
    worst, equal = 0.0, True
    for index, (record, reference) in enumerate(zip(ours, theirs)):
        for key, value in reference.items():
            actual = record.get(key)
            if actual is None or actual.shape != value.shape or actual.dtype != value.dtype:
                raise ValueError(f"{unit} differs from the vendor forward: record {index} {key} geometry")
            same = torch.equal(actual, value)
            equal &= same
            if same:
                continue
            error = nmse(actual, value) if value.is_floating_point() else float("inf")
            worst = max(worst, error)
            if exact or not error <= bar:
                raise ValueError(f"{unit} differs from the vendor forward: record {index} {key} "
                                 f"NMSE {error:.3e}" + ("" if exact else f" exceeds {bar:.0e}"))
    return dict(unit=unit, exact=exact, equal=equal, nmse=worst, records=len(ours))


@torch.inference_mode()
def run(adapter_class, source, probes, root, *, device, host_class="gb10", binding=None, scope=None, **options):
    """Run the preflight under ``root``; return and write ``preflight.json``. Never resumed.

    ``scope`` is a pilot's unit list: an adapter may then bound its representative units to that
    prefix and cover what lies past it with ``standalone_checks(scratch, device)`` (bounded
    probes of single units, recorded in the receipt). The receipt names the units it covers and,
    when scoped, the pilot's unit list it was made for.

    ``binding`` is recorded in the receipt: what the caller requires to be unchanged (recipe,
    contract, pins, corpus) for this receipt and its held-out boundaries to stay valid."""
    root, device = Path(root), torch.device(device)
    if (root / "preflight.json").exists():
        raise ValueError(f"{root} already holds a preflight receipt")
    units = adapter_class(source, probes, units=scope, **options).preflight_units()
    adapter = adapter_class(source, probes, units=units, **options)
    audit = adapter.audit()
    work = root / "preflight"
    for stale in (work, root / "heldout"):
        shutil.rmtree(stale, ignore_errors=True)
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class=host_class, min_expert_rows=1)
    journal = journaling.Journal(work / "journal", work / "output", dict(
        preflight=source.identity(), units=units, probes=[journaling.tensor_digest(ids) for ids in probes]), [])
    plan = [group for unit in units for group in adapter.read_plan(unit)]

    def records():
        return [record for _, record in journal.edge().records(device=device)]

    checks = []
    with source.open(plan, work / "prefetch") as prefetcher, source.open(plan, work / "reference") as native:
        causal = calibrate.CausalPass(adapter, prefetcher, journal, _Discard(), codec=Passthrough(),
                                      contract=contract, profile=profiles.profile(host_class), device=device,
                                      workers=1)
        for unit in units:
            # The vendor forward of this unit's input boundary, before the pass replaces it.
            groups = adapter.read_plan(unit)
            lease = native.take(groups[0].id)
            context = calibrate.UnitContext(
                unit, device, lambda *keys, start=0: journal.edge().records(*keys, start=start, device=device),
                lambda name: journal.scratch(unit, "reference-" + name))
            module = adapter.build(unit, lease.tensors, context)
            lease.release()
            for group in groups[1:]:
                lease = native.take(group.id)
                adapter.load_experts(module, lease.tensors)
                lease.release()
            reference = adapter.reference(unit, module, context)
            if reference is not None:
                reference = list(reference)
                kept = journaling.RecordStore(root / "heldout" / unit, durable=True)
                for record in records():
                    kept.append(record)
                kept.complete()
            del module
            causal.unit(unit)
            if reference is not None:
                checks.append(_compare(unit, records(), reference, adapter.exact(unit), adapter.reference_bar))
    journal.close()
    standalone = getattr(adapter, "standalone_checks", None)
    extra = None if standalone is None else standalone(work / "standalone", device)
    shutil.rmtree(work)
    report = dict(status="passed", adapter=adapter.name, units=units, audit=audit, checks=checks,
                  probe_tokens=[int(ids.numel()) for ids in probes], source=source.identity(),
                  binding=binding)
    if scope is not None:
        report["scope"] = list(scope)
    if extra is not None:
        report["standalone"] = extra
    journaling.atomic_json(root / "preflight.json", report)
    return report
