"""Native read units, a converted native tensor and an extra package tensor (CPU).

The small GLM Flash snapshot with its vision tower read as a native table: out of the ``embed``
core unit, in ``native=True`` read units of a few kilobytes each. One of its weights is stored as
F8_E4M3 by a fixed scale (``Adapter.stored``) and the scale is an extra package tensor the source
lacks (``Adapter.extras``). The pass shows every native lease to ``gather`` once, the writer
stores the converted bytes and the extra at their planned offsets, and ``verify.package`` checks
both against the source and the adapter, failing closed on a changed byte.
"""
import json
from pathlib import Path
import re
import shutil
import sys

import pytest
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import adapters, calibrate, cli, encode, journal as journaling, probe, profiles, source as sourcing, \
    verify, writer
from mcq.adapters import Stored, glm5_flash
from mcq.journal import tensor_bytes
import mc_package
import mcq_glm5_flash_tiny as tiny

TABLE = "model.visual."
SCALE = 2.0 ** -6
CODEBOOKS = ("mul1", "mcg")


class NativeTable(glm5_flash.Adapter):
    """GLM Flash with its vision tower as a native table in native read units; its largest weight
    stored as F8_E4M3 (``source / SCALE``) with ``<name>_scale`` as an extra tensor."""

    def __init__(self, *arguments, **options):
        super().__init__(*arguments, **options)
        table = [extent for name, extent in self.inventory.items() if name.startswith(TABLE)]
        self.converted = max((extent for extent in table if len(extent.shape) == 2 and extent.dtype == "BF16"),
                             key=lambda extent: (extent.nbytes, extent.name)).name
        self.scale = self.converted + "_scale"
        # Two of the largest tensors per native unit: several units, none oversized.
        self.window = 2 * max(sourcing._padded(extent.nbytes) for extent in table)
        self.gathered = []

    def read_plan(self, unit):
        plan = super().read_plan(unit)
        if unit != "embed":
            return plan
        core, table = plan[0], [extent for extent in plan[0].extents if extent.name.startswith(TABLE)]
        kept = sourcing.ReadUnit(core.id, tuple(e for e in core.extents if not e.name.startswith(TABLE)), unit)
        native = sourcing.split_unit(sourcing.ReadUnit("embed/table", tuple(table), unit, native=True), self.window)
        return [kept, *native, *plan[1:]]

    def gather(self, module, tensors, context):
        # The core lease was built first; each native lease is shown once, as stored in the source.
        assert module is not None and hasattr(module, "embedding")
        self.gathered.append((context.unit, tuple(tensors), {name: tensor.dtype for name, tensor in tensors.items()}))

    def convert(self, tensor):
        return (tensor.float() / SCALE).to(torch.float8_e4m3fn)

    def stored(self, name):
        if name != self.converted:
            return None
        return Stored("F8_E4M3", tuple(self.inventory[name].shape), self.convert)

    def extras(self, unit):
        return {self.scale: torch.tensor([SCALE], dtype=torch.float32)} if unit == "embed" else {}


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    tiny.cpu_kda()
    return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("source")))


def source_tensor(snapshot, extent):
    with (Path(snapshot) / extent.file).open("rb") as file:
        file.seek(extent.offset)
        raw = bytearray(file.read(extent.nbytes))
    return torch.frombuffer(raw, dtype=verify.TORCH_DTYPES[extent.dtype]).reshape(extent.shape)


def read(directory, entry):
    with (Path(directory) / entry.file).open("rb") as file:
        file.seek(entry.offset)
        return file.read(entry.nbytes)


def test_the_plan_puts_the_extra_first_and_the_native_units_after_the_core(snapshot):
    adapter = NativeTable(sourcing.SnapshotSource(snapshot), [])
    reads = adapter.read_plan("embed")
    natives = [read for read in reads if read.native]
    assert len(natives) >= 3 and reads[0].id == "embed/core" and not reads[0].native
    assert [extent.name for extent in reads[0].extents] == [tiny.PREFIX + "embed_tokens.weight"]
    table = sorted(name for name in adapter.inventory if name.startswith(TABLE))
    assert sorted(extent.name for read in natives for extent in read.extents) == table
    plan = writer.Plan(adapter, tiny.Codebook("mul1"))
    base = writer.Plan(glm5_flash.Adapter(sourcing.SnapshotSource(snapshot), []), tiny.Codebook("mul1"))
    # The unit's entries in write order: its extras, its core lease, then each native lease.
    embed = [name for (_, name), entry in plan.entries.items() if entry.unit == "embed"]
    assert embed == [adapter.scale, *(extent.name for read in reads for extent in read.extents)]
    scale = plan.entries["shared", adapter.scale]
    assert (scale.dtype, scale.shape, scale.nbytes) == ("F32", (1,), 4)
    converted, source = plan.entries["shared", adapter.converted], adapter.inventory[adapter.converted]
    assert (converted.dtype, converted.shape) == ("F8_E4M3", tuple(source.shape))
    assert converted.nbytes * 2 == source.nbytes
    # Everything else is the plan of the unchanged adapter.
    assert {key: entry.spec for key, entry in plan.entries.items() if key[1] not in (adapter.scale, adapter.converted)} \
        == {key: entry.spec for key, entry in base.entries.items() if key[1] != adapter.converted}
    assert plan.native == base.native | {adapter.scale}
    assert plan.native == {name for name in adapter.inventory if adapter.role(name) == "native"} | {adapter.scale}
    # Inside each file the tensors are contiguous in write order.
    order = {unit: index for index, unit in enumerate(adapter.units())}
    for filename in plan.files:
        rows = [entry for entry in plan.entries.values() if entry.file == filename]
        assert [entry.offset for entry in rows] == sorted(entry.offset for entry in rows)
        assert [order[entry.unit] for entry in rows] == sorted(order[entry.unit] for entry in rows)
    first = min((entry for entry in plan.entries.values() if entry.file == scale.file), key=lambda e: e.offset)
    assert first.name == adapter.scale


def test_the_plan_refuses_a_converted_core_tensor_and_an_extra_that_repeats_the_source(snapshot):
    source = sourcing.SnapshotSource(snapshot)

    class CoreConverted(NativeTable):
        def stored(self, name):
            if name == "lm_head.weight":
                return Stored("F8_E4M3", tuple(self.inventory[name].shape), self.convert)
            return super().stored(name)

    with pytest.raises(ValueError, match="only a native tensor is stored converted: lm_head.weight"):
        writer.Plan(CoreConverted(source, []), tiny.Codebook("mul1"))

    class Repeating(NativeTable):
        def extras(self, unit):
            return {tiny.PREFIX + "norm.weight": torch.ones(1)} if unit == "embed" else {}

    with pytest.raises(ValueError, match="an extra package tensor repeats a source tensor"):
        writer.Plan(Repeating(source, []), tiny.Codebook("mul1"))


def test_a_plain_plan_refuses_an_extra_and_a_converted_tensor(snapshot):
    """A plain package keeps every native tensor byte for byte (``verify.plain_package`` compares
    them with the source), so the plan refuses an adapter's extras and conversions up front."""
    source = sourcing.SnapshotSource(snapshot)

    class Plain(NativeTable):
        def role(self, name):
            role = super().role(name)
            return "native" if role == "core" else role

    with pytest.raises(ValueError, match=r"plain package keeps the source tensors byte for byte: .* is an extra"):
        writer.Plan(Plain(source, [], core_widths=()), tiny.Codebook("mul1"))

    class Converted(Plain):
        def extras(self, unit):
            return {}

    with pytest.raises(ValueError, match=r"plain package keeps the source tensors byte for byte: .* stored converted"):
        writer.Plan(Converted(source, [], core_widths=()), tiny.Codebook("mul1"))


def causal(root, snapshot, adapter, codebooks=CODEBOOKS):
    """One causal pass with a real writer per codebook: ``(plans, sinks, directories)``."""
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)
    plans = {codebook: writer.Plan(adapter, tiny.Codebook(codebook)) for codebook in codebooks}
    journal = journaling.Journal(root / "journal", root / "output", dict(test="native"),
                                 [f"{codebook}/{name}" for codebook in codebooks for name in plans[codebook].files])
    sinks = {codebook: writer.Writer(journal, plans[codebook], adapter, tiny.Codebook(codebook), directory=codebook,
                                     provenance=dict(schema="test", codebook=codebook))
             for codebook in codebooks}
    reads = [read for unit in adapter.units() for read in adapter.read_plan(unit)]
    try:
        with adapter.source.open(reads, root / "prefetch") as prefetcher:
            calibrate.CausalPass(
                adapter, prefetcher, journal,
                [calibrate.Output(encode.ForkCodec(codebook), sinks[codebook]) for codebook in codebooks],
                contract=contract, profile=profiles.profile("gb10"), device="cpu", workers=2,
                hooks=dict(seal=lambda unit: [sink.seal(unit) for sink in sinks.values()])).run()
        for sink in sinks.values():
            sink.finalize()
    finally:
        journal.close()
    return plans, {codebook: root / "output" / codebook for codebook in codebooks}


@pytest.fixture(scope="module")
def written(snapshot, tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        tiny.install(patch.setattr)
        adapter = NativeTable(sourcing.SnapshotSource(snapshot), tiny.prompts())
        plans, directories = causal(tmp_path_factory.mktemp("written"), snapshot, adapter)
    return adapter, plans, directories


def test_gather_sees_every_native_lease_once_in_order(written):
    adapter, _, _ = written
    natives = [read for read in adapter.read_plan("embed") if read.native]
    # Once per lease whatever the number of outputs, and before the first capture.
    assert [(unit, names) for unit, names, _ in adapter.gathered] == [
        ("embed", tuple(extent.name for extent in read.extents)) for read in natives]
    # As stored in the source: the converted weight reaches the adapter in BF16.
    dtypes = {name: dtype for _, _, row in adapter.gathered for name, dtype in row.items()}
    assert dtypes[adapter.converted] == torch.bfloat16


def test_the_package_stores_the_conversion_and_the_extra_at_their_planned_offsets(written, snapshot):
    adapter, plans, directories = written
    expected = adapter.convert(source_tensor(snapshot, adapter.inventory[adapter.converted]))
    for codebook, directory in directories.items():
        plan = plans[codebook]
        converted, scale = plan.entries["shared", adapter.converted], plan.entries["shared", adapter.scale]
        assert read(directory, converted) == bytes(tensor_bytes(expected))
        assert read(directory, scale) == bytes(tensor_bytes(torch.tensor([SCALE], dtype=torch.float32)))
        with safe_open(str(directory / converted.file), framework="pt") as file:
            stored = file.get_tensor(adapter.converted)
            assert stored.dtype == torch.float8_e4m3fn
            assert torch.equal(stored.view(torch.uint8), expected.view(torch.uint8))
        with safe_open(str(directory / scale.file), framework="pt") as file:
            assert torch.equal(file.get_tensor(adapter.scale), torch.tensor([SCALE]))
        # Every other native tensor is the source's, byte for byte.
        for (kind, name), entry in plan.entries.items():
            if name in adapter.inventory and kind in ("shared", "original") and name != adapter.converted:
                assert read(directory, entry) == bytes(tensor_bytes(source_tensor(snapshot, adapter.inventory[name])))
        # The metadata retains the converted dtype and the extra, in every view.
        manifest = json.loads((directory / "cuteafd-mc.json").read_text())
        assert mc_package.mc_manifest.validate(manifest, directory) == manifest
        for view in plan.views:
            metadata = json.loads((directory / mc_package.mc_manifest.FILES[view][2]).read_text())
            retained = metadata["retained_native_tensors"]
            assert retained[adapter.converted] == dict(dtype="F8_E4M3", shape=list(converted.shape))
            assert retained[adapter.scale] == dict(dtype="F32", shape=[1])
            assert all(name in retained for name in adapter.inventory if name.startswith(TABLE))
            assert json.loads((directory / mc_package.mc_manifest.FILES[view][0]).read_text())["weight_map"][
                adapter.scale] == scale.file
    # The codebooks share every native byte, the converted one and the extra included.
    first, second = (directories[codebook] for codebook in CODEBOOKS)
    for name in (adapter.converted, adapter.scale):
        assert read(first, plans[CODEBOOKS[0]].entries["shared", name]) == \
            read(second, plans[CODEBOOKS[1]].entries["shared", name])


def flip(path, offset):
    with Path(path).open("r+b") as file:
        file.seek(offset)
        value = file.read(1)[0]
        file.seek(offset)
        file.write(bytes([value ^ 0x01]))


def test_verify_compares_the_conversion_and_the_extra_and_fails_closed(written, snapshot, tmp_path, monkeypatch):
    adapter, plans, directories = written
    tiny.install(monkeypatch.setattr)
    codebook, plan, directory = tiny.Codebook("mul1"), plans["mul1"], directories["mul1"]
    native = sum(extent.nbytes for name, extent in adapter.inventory.items() if adapter.role(name) != "expert")
    for exhaustive in (False, True):
        checked = verify.package(adapter, plan, codebook, directory, exhaustive=exhaustive)
        assert checked["source_bytes_compared"] == native
    converted, scale = plan.entries["shared", adapter.converted], plan.entries["shared", adapter.scale]
    conversion = re.escape(adapter.converted) + " differs from its conversion of the source at row"
    extra = re.escape(adapter.scale) + " differs from the adapter's extra tensor"
    for entry, offset, message in ((converted, converted.offset, conversion),
                                   (converted, converted.offset + converted.nbytes - 1, conversion),
                                   (scale, scale.offset + 1, extra)):
        changed = tmp_path / f"changed-{offset}"
        shutil.copytree(directory, changed)
        flip(changed / entry.file, offset)
        for exhaustive in (False, True):
            with pytest.raises(ValueError, match=message):
                verify.package(adapter, plan, codebook, changed, exhaustive=exhaustive)
    # The package against an adapter whose conversion or extra changed: both fail closed.
    other = NativeTable(adapter.source, [])
    other.convert = lambda tensor: (tensor.float() / (2 * SCALE)).to(torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="differs from its conversion of the source"):
        verify.package(other, plan, codebook, directory)
    other = NativeTable(adapter.source, [])
    other.extras = lambda unit: {other.scale: torch.tensor([2 * SCALE])} if unit == "embed" else {}
    with pytest.raises(ValueError, match="differs from the adapter's extra tensor"):
        verify.package(other, plan, codebook, directory)
    # A plan whose converted geometry is not the package's.
    other = NativeTable(adapter.source, [])
    other.stored = lambda name: (Stored("BF16", tuple(adapter.inventory[name].shape), lambda tensor: tensor)
                                 if name == adapter.converted else None)
    with pytest.raises(ValueError):
        verify.package(other, plan, codebook, directory)


def test_the_writer_refuses_a_conversion_other_than_planned(snapshot, tmp_path, monkeypatch):
    tiny.install(monkeypatch.setattr)

    class Widening(NativeTable):
        def stored(self, name):
            kept = super().stored(name)
            return None if kept is None else Stored(kept.dtype, kept.shape, lambda tensor: tensor.float())

    adapter = Widening(sourcing.SnapshotSource(snapshot), tiny.prompts())
    with pytest.raises(ValueError, match=f"{adapter.converted} converted to torch.float32.*planned F8_E4M3"):
        causal(tmp_path, snapshot, adapter, codebooks=("mul1",))


class Decode(tiny.Codebook):
    """A plugin decode in the engine reference's own tile layout and dtype."""

    def decode_tiles(self, packed, bits):
        import numpy as np
        reference = verify.engine_reference(self)
        tiles = reference.decode_tiles(packed.numpy().tobytes(), bits)
        dtype = np.dtype(getattr(reference, "dtype", "float16"))
        return torch.from_numpy(tiles.transpose(1, 0, 2).reshape(16, 128).astype(dtype))


def test_the_probe_and_the_cli_run_and_verify_through_native_units(snapshot, tmp_path, monkeypatch):
    """The probe (both forwards), the pass and its held-out records all take the native units; the package checks pass."""
    tiny.prepare(tmp_path / "root", monkeypatch.setattr)
    monkeypatch.setattr(probe, "ROUNDS", 1)
    monkeypatch.setattr(probe, "EXPERT_ROUNDS", 1)
    monkeypatch.setattr(adapters, "load", lambda name: NativeTable)
    source = sourcing.SnapshotSource(snapshot)
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=1)
    checks = [[row["arithmetic"] for row in probe.run(
        adapter, source, tiny.prompts(), tmp_path / adapter.__module__, outputs=(), contract=contract,
        profile=profiles.profile("gb10"), device="cpu", workers=1)["kinds"]] for adapter in (NativeTable, glm5_flash.Adapter)]
    assert len(checks[0]) == 5 and checks[0] == checks[1]
    root = tmp_path / "root"
    recipe = cli.Recipe.load(tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output",
                                               codebooks=["mul1", "fitq"]))
    result = cli.run(recipe, root, device="cpu", workers=2, budgets=tiny.BUDGETS)
    assert result["status"] == "complete" and len(result["packages"]) == 2
    adapter = NativeTable(source, [])
    monkeypatch.setattr(encode.fork, "codebook", Decode)
    native = sum(extent.nbytes for key, extent in adapter.inventory.items() if adapter.role(key) != "expert")
    for name, row in result["packages"].items():
        plan = writer.Plan(adapter, tiny.Codebook(row["codebook"]))
        directory = Path(row["output"])
        assert read(directory, plan.entries["shared", adapter.converted]) == bytes(tensor_bytes(
            adapter.convert(source_tensor(snapshot, adapter.inventory[adapter.converted]))))
        verified = cli.verify(recipe, root, device="cpu", codebook=row["codebook"])
        assert verified["status"] == "loader-pending" and verified["codebook"] == row["codebook"]
        assert verified["heldout"] and all(0 < r["heldout_nmse"] <= r["heldout_bar"] for r in verified["heldout"])
        assert verified["package"]["source_bytes_compared"] == native
