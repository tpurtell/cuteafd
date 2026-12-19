"""Whole tiny Qwen4 MoE runs with routed experts at two widths, chosen and encoded in one pass, with the real FITQ
encoder on the CPU, on the vendor Transformers 5.26.0 overlay: collected with the suite, the module re-runs itself there
(``mcq_vendor_overlay``); without the overlay it skips."""
from pathlib import Path
import sys

import pytest

pytestmark = pytest.mark.skip(
    reason="Disabled per operator directive (#31689/#31709): full CPU FITQ quantization runs belong outside cpu-gate"
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mcq_vendor_overlay as overlay  # noqa: E402


if not overlay.inner():
    def test_the_mixed_runs_run_on_the_vendor_overlay(tmp_path):
        overlay.run_on_overlay(__file__, tmp_path)

else:
    import csv
    import json
    import shutil
    import threading
    import time
    from types import SimpleNamespace

    import torch

    import mcq_qwen4_moe_tiny as tiny
    from safetensors import safe_open
    from mcq import cli, encode, fork, journal, predict

    VIEWS = ("model.safetensors.index.json", "model.k8.safetensors.index.json", "model.k6.safetensors.index.json")


    class HostStream:
        def wait_stream(self, other):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *error):
            pass


    @pytest.fixture(scope="module")
    def host():
        """The fork's FITQ encoder on the host with a small beam; random weights on a few rows miss the held-out bars. The
        model is 256 wide, so the experts' gate and up inputs rotate over 256. Only ``mixed`` runs the layer probe."""
        quantize = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
        from mcq import reply_ref
        with pytest.MonkeyPatch.context() as patch:
            for bits, bar in encode.ERROR_BARS.items():
                patch.setitem(encode.ERROR_BARS, bits, 3 * bar)      # the worst matrix needs 2.5
            patch.setattr(quantize, "get_quant_stream", lambda device: HostStream())
            patch.setattr(torch.cuda, "current_stream", lambda device=None: HostStream())
            patch.setattr(torch.cuda, "stream", lambda stream: stream)
            patch.setattr(encode, "FITQ_BEAM", 1)
            patch.setattr(cli, "_records", tiny.records)
            patch.setattr(cli, "_probe", lambda *arguments: None)
            patch.setattr(tiny, "WIDTH", 256)
            patch.setattr(tiny, "VISION", dict(tiny.VISION, out_hidden_size=256))
            patch.setattr(reply_ref, "producer_commit", lambda commit=None: commit or "0" * 40)
            yield


    class Case:
        """One run root: ``cli`` commands with the tiny model's recipe."""

        def __init__(self, base, name, snapshot, *, bits=4, widths=None, target=None):
            self.root, self.output = base / name, base / f"{name}-output"
            (self.root / "corpus").mkdir(parents=True)
            (self.root / "corpus/manifest.json").write_text(json.dumps(tiny.MANIFEST, sort_keys=True))
            path = base / f"{name}.toml"
            text = tiny.write_recipe(path, snapshot, self.output, codebooks=("fitq",)).read_text()
            text = text.replace("expert_bits = 4", f"expert_bits = {bits}")
            text = 'rotation = "wide"\n' + text
            if widths is not None:
                text = f"expert_widths = {widths}\n" + (f"expert_target = {target}\n" if target else "") + text
            path.write_text(text)
            self.recipe = cli.Recipe.load(path)

        def run(self, workers=1, **options):
            result = cli.run(self.recipe, self.root, device="cpu", workers=workers, budgets=tiny.glm_tiny.BUDGETS, **options)
            (package,) = result["packages"].values()
            return Path(package["output"])


    def tensors(package):
        out = {}
        for view in VIEWS:
            for name, file in json.loads((package / view).read_text())["weight_map"].items():
                with safe_open(str(package / file), "pt") as handle:
                    value = handle.get_tensor(name)
                out[view, name] = value.contiguous().reshape(-1).view(torch.uint8)
        return out


    def widths(package):
        """Every routed expert's width, the drafter's too: a compact view lists them all (``original`` keeps the drafter's
        source)."""
        storage = json.loads((package / "quantize_config.k8.json").read_text())["tensor_storage"]
        return {name: entry["bits_per_weight"] for name, entry in storage.items() if ".mlp.experts." in name}


    def errors(package):
        with (package / "per-module-errors.csv").open() as file:
            return {row["module"]: float(row["hessian_weighted_relative_error"]) for row in csv.DictReader(file)
                    if ".mlp.experts." in row["module"]}


    @pytest.fixture(scope="module")
    def snapshot(host, tmp_path_factory):
        return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("hub")))


    @pytest.fixture(scope="module")
    def fixed(host, snapshot, tmp_path_factory):
        base = tmp_path_factory.mktemp("fixed")
        return {bits: Case(base, f"k{bits}", snapshot, bits=bits).run() for bits in (3, 4)}


    MIX = [3, 4]
    PROBE = cli._probe


    @pytest.fixture(scope="module")
    def mixed(host, snapshot, tmp_path_factory):
        case = Case(tmp_path_factory.mktemp("mixed"), "mix", snapshot, widths=MIX)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cli, "_probe", PROBE)
            package = case.run()
        assert json.loads((case.root / "probe.json").read_text())["status"] == "passed"
        return case, package


    def unit(name):
        """The pass unit of a routed-expert matrix: a decoder layer, or the drafter's ``mtp``."""
        return "mtp" if name.startswith("mtp.") else f"layer-{int(name.split('.layers.')[1].split('.')[0]):02d}"


    def test_a_mix_is_the_fixed_packages_matrices_byte_for_byte(fixed, mixed):
        _, package = mixed
        got, bits = tensors(package), widths(package)
        assert package.name.endswith("-FITQp-K3-4M3P5-MC") and len(bits) == 576 and set(bits.values()) == {3, 4}
        # Every layer takes the same share, the drafter too, from its own Hessians.
        units = [*(f"layer-{index:02d}" for index in range(5)), "mtp"]
        assert all(sum(width for name, width in bits.items() if unit(name) == each) == 3.5 * 96 for each in units)
        assert all(bits[name] == bits[name.replace("gate_proj", "up_proj")] for name in bits)
        source, checked = {width: tensors(path) for width, path in fixed.items()}, 0
        assert {name for _, name in got} == {name for _, name in source[4]}
        for (view, name), value in got.items():
            module = name.rpartition(".")[0]
            assert torch.equal(value, source[bits.get(module, 4)][view, name]), name
            checked += module in bits
        assert checked >= 3 * 4 * 480
        recorded = {width: errors(path) for width, path in fixed.items()}
        assert all(value == recorded[bits.get(name, 4)][name] for name, value in errors(package).items())


    def test_a_target_sets_the_share_of_every_layer(host, snapshot, tmp_path):
        case = Case(tmp_path, "share", snapshot, widths=MIX, target=3.25)
        case.run(layers=2)
        (package,) = case.output.iterdir()
        assert package.name.endswith("-FITQp-K3-4M3P25-MC")
        for unit in ("layer-00", "layer-01"):
            rows = json.loads((case.root / "journal/metrics" / package.name / f"{unit}.json").read_text())
            bits = [row["bits"] for row in rows if ".mlp.experts." in row["module"]]
            assert (bits.count(3), bits.count(4), len(bits)) == (72, 24, 96)


    def test_a_recipe_takes_half_unless_it_states_a_target(snapshot, tmp_path):
        path = tiny.write_recipe(tmp_path / "recipe.toml", snapshot, tmp_path / "output", codebooks=("fitq",))
        plain = path.read_text()

        def load(text):
            path.write_text(text + "\n" + plain)
            return cli.Recipe.load(path)
        for text, target, name in (("expert_widths = [3, 4]", 3.5, "K3-4M3P5"), ("expert_widths = [3, 3.5]", 3.25, "K3-3P5M3P25"),
                                   ("expert_widths = [3, 5]", 4, "K3-5M4"), ("expert_widths = [4, 4.5]\nexpert_target = 4.125", 4.125, "K4-4P5M4P125")):
            recipe = load(text)
            assert (type(recipe.expert_target), recipe.expert_target) == (type(target), target)
            assert recipe.identity()["expert_target"] == target
            assert cli.packages(recipe, SimpleNamespace(repo="org/Model"), tmp_path)[0].name == f"Model-FITQp-{name}-MC"
        assert "expert_target" not in load("").identity()
        recipe = load("expert_widths = [[3, 3.5], [3, 4]]\nexpert_target = 3.25")
        rows = cli.packages(recipe, SimpleNamespace(repo="org/Model"), tmp_path)
        assert [(row.name, row.widths, cli._output_key(recipe, row)) for row in rows] == [
            ("Model-FITQp-K3-3P5M3P25-MC", (3, 3.5), "fitq-k3-3p5"), ("Model-FITQp-K3-4M3P25-MC", (3, 4), "fitq-k3-4")]
        assert recipe.identity()["expert_widths"] == [[3, 3.5], [3, 4]]
        for text, message in (("expert_target = 3.5", "needs expert_widths"), ("expert_widths = [4, 3]", "two widths"),
                              ("expert_widths = [3, 3.3]", "two widths"), ("expert_widths = [3, 4]\nexpert_target = 4", "between"),
                              ("expert_widths = [3, 4]\nexpert_target = true", "between"),
                              ("expert_widths = [[3, 3.5], [3, 4]]", "need an expert_target"),
                              ("expert_widths = [[3, 4], [3, 4]]\nexpert_target = 3.5", "two widths"),
                              ("expert_widths = [[3, 3.5], [3, 4]]\nexpert_target = 3.5", "between")):
            with pytest.raises(ValueError, match=message):
                load(text)


    def evidence(case, unit):
        return next(row for row in (json.loads(path.read_text()) for path in (case.root / "journal/layers").iterdir())
                    if row["unit"] == unit)["evidence"]


    def test_the_prediction_ranks_the_matrices_as_their_encodes_do(fixed, mixed):
        predicted = {name: error for index in range(5)
                     for name, error in evidence(mixed[0], f"layer-{index:02d}")["predicted_errors"].items()}
        real = errors(fixed[3])
        names = list(predicted)
        rank = [torch.tensor([row[name] for name in names], dtype=torch.float64).argsort().argsort().double()
                for row in (predicted, real)]
        assert len(names) == 480 and torch.corrcoef(torch.stack(rank))[0, 1] > 0.9
        ratio = torch.tensor([predicted[name] / real[name] for name in names])
        assert ratio.quantile(0.9) / ratio.quantile(0.1) < 1.5


    def test_verify_reads_the_widths_back_from_the_run(mixed):
        case, package = mixed
        report = cli.verify(case.recipe, case.root, device="cpu")
        assert report["status"] == "loader-pending" and report["expert_bits"] == 3.5
        rows = next((case.root / "journal/metrics" / package.name).glob("layer-01.json"))
        stored = rows.read_text()
        changed = json.loads(stored)
        row = next(row for row in changed if ".mlp.experts." in row["module"] and row["bits"] == 3)
        row["bits"] = 4
        rows.write_text(json.dumps(changed))
        try:
            with pytest.raises(ValueError, match="are not 48 of 96 matrices at 4"):
                cli.verify(case.recipe, case.root, device="cpu")
        finally:
            rows.write_text(stored)


    def stop_at(unit, done):
        def group(**fields):
            if (fields["unit"], fields["done"]) == (unit, done):
                raise RuntimeError("stopped here")
        return dict(hooks=dict(group=group))


    def test_a_stopped_run_resumes_to_the_same_package(mixed, host, snapshot, tmp_path, workers=2):
        case = Case(tmp_path, "parts", snapshot, widths=MIX)
        for unit in ("layer-00", "layer-03"):
            with pytest.raises(RuntimeError, match="stopped here"):
                case.run(workers=workers, **stop_at(unit, 1))
        package = case.run(workers=workers)
        got, want = tensors(package), tensors(mixed[1])
        assert got.keys() == want.keys() and all(torch.equal(got[key], want[key]) for key in got)
        files = {path.name for path in package.iterdir() if path.suffix == ".safetensors"}
        assert all((package / name).read_bytes() == (mixed[1] / name).read_bytes() for name in files)
        again = case.run(workers=workers)                           # complete: nothing left but the metadata
        assert all((again / name).read_bytes() == (mixed[1] / name).read_bytes() for name in files)


    def sealed(case):
        """A pilot's result: its files, what its layers sealed, and the boundary it would go on from."""
        layers = [json.loads(path.read_text()) for path in sorted((case.root / "journal/layers").iterdir())]
        for row in layers:
            row["evidence"].pop("prefetch")
        files = {path.relative_to(case.output): path.read_bytes() for path in case.output.rglob("*.safetensors")}
        return files, layers, {path.name: path.read_bytes() for path in (case.root / "journal/edge").glob("*/*")}


    def test_a_crash_between_the_first_round_and_the_end_of_the_boundarys_write_resumes(host, snapshot, tmp_path, monkeypatch):
        """The run's directories as a crash would leave them, copied at four moments of layer-01."""
        case, moments, unit, store = Case(tmp_path, "whole", snapshot, widths=MIX), {}, [None], [None]
        encoding, total = threading.Event(), len(tiny.prompts())

        def crash(name):
            if name in moments:
                return
            copy = Case(tmp_path, name, snapshot, widths=MIX)
            for ours, theirs in ((case.root / "journal", copy.root / "journal"), (case.output, copy.output)):
                shutil.copytree(ours, theirs, ignore=shutil.ignore_patterns("scratch", ".json-*"))
            for extra in ("reply-ref", "heldout"):
                if (case.root / extra).exists():
                    shutil.copytree(case.root / extra, copy.root / extra, dirs_exist_ok=True)
            moments[name] = copy

        choose, next_edge, append = predict.Mix.choose, journal.Journal.next_edge, journal.RecordStore.append
        monkeypatch.setattr(predict.Mix, "choose", lambda self: (crash("chosen") if self.unit == "layer-01" else None, choose(self))[1])

        def opened(self, name):
            unit[0], store[0] = name, next_edge(self, name)
            return store[0]
        monkeypatch.setattr(journal.Journal, "next_edge", opened)

        def appended(self, record):
            if self is store[0] and unit[0] == "layer-01":
                if len(self) == 1:
                    assert encoding.wait(600)                      # the second round has encoded a group meanwhile
                    while not any(self.directory.iterdir()):
                        time.sleep(0.01)
                    crash("part-written")
            return append(self, record)
        monkeypatch.setattr(journal.RecordStore, "append", appended)

        def group(*, unit, done):
            if unit == "layer-01":
                encoding.set()
                if done == tiny.EXPERTS // 16:
                    while len(store[0]) < total or store[0]._writer is not None:
                        time.sleep(0.01)
                    crash("written")

        seal = journal.Journal.seal
        monkeypatch.setattr(journal.Journal, "seal", lambda self, unit, evidence=None: (
            crash("before-the-seal") if unit == "layer-01" else None, seal(self, unit, evidence)))
        case.run(layers=2, hooks=dict(group=group))
        monkeypatch.undo()
        assert set(moments) == {"chosen", "part-written", "written", "before-the-seal"}
        want = sealed(case)
        for name, copy in moments.items():
            assert json.loads((copy.root / "journal/frontier.json").read_text())["units"] == ["embed", "layer-00"], name
            edges = [path.name for path in (copy.root / "journal/edge").iterdir()]
            assert len(edges) == (1 if name == "chosen" else 2), name                            # the open layer's beside it
            copy.run(layers=2)
            assert sealed(copy) == want, name


    def test_a_boundary_written_between_the_rounds_is_the_same(mixed, host, snapshot, tmp_path, monkeypatch):
        real = cli._admit
        monkeypatch.setattr(cli, "_admit", lambda *arguments: (*real(*arguments)[:2], False))
        case = Case(tmp_path, "between", snapshot, widths=MIX)
        case.run(layers=2)
        for unit in ("layer-00", "layer-01"):
            assert evidence(case, unit)["modules"] == evidence(mixed[0], unit)["modules"]


    def test_a_failed_boundary_stops_the_encodes(host, snapshot, tmp_path, monkeypatch):
        groups, store, next_edge, append = [], [None], journal.Journal.next_edge, journal.RecordStore.append
        monkeypatch.setattr(journal.Journal, "next_edge", lambda self, unit: (
            store.__setitem__(0, next_edge(self, unit)), store[0])[1])
        failing = threading.Event()

        def broken(self, record):
            if self is store[0] and failing.is_set():
                raise OSError("the disk is full")
            return append(self, record)
        monkeypatch.setattr(journal.RecordStore, "append", broken)
        choose = predict.Mix.choose
        monkeypatch.setattr(predict.Mix, "choose", lambda self: (failing.set(), choose(self))[1])
        case = Case(tmp_path, "full-disk", snapshot, widths=MIX)
        with pytest.raises(OSError, match="the disk is full"):
            case.run(hooks=dict(group=lambda **fields: groups.append(fields)))
        assert json.loads((case.root / "journal/frontier.json").read_text())["units"] == ["embed"]


    def test_another_target_is_another_run(mixed, host, snapshot, tmp_path):
        case = Case(tmp_path, "other", snapshot, widths=MIX)
        with pytest.raises(RuntimeError, match="stopped here"):
            case.run(**stop_at("layer-01", 1))
        recipe = tmp_path / "other.toml"
        recipe.write_text("expert_target = 3.25\n" + recipe.read_text())
        case.recipe = cli.Recipe.load(recipe)
        assert (case.recipe.expert_widths, case.recipe.expert_target) == ((tuple(MIX),), 3.25)
        with pytest.raises(journal.IdentityMismatch):
            case.run()


    def room(monkeypatch, size):
        real, left = cli._admit, []

        def admit(*arguments):
            room, *rest = real(*arguments)
            left.append(room)
            return min(size, room), *rest
        monkeypatch.setattr(cli, "_admit", admit)
        return left


    def test_hessians_that_wait_and_those_built_again_give_the_same_bytes(mixed, host, snapshot, tmp_path, monkeypatch):
        left = room(monkeypatch, 5 << 20)
        case = Case(tmp_path, "room", snapshot, widths=MIX)
        case.run(workers=2, layers=2)
        for unit in ("layer-00", "layer-01"):
            got, want = evidence(case, unit), evidence(mixed[0], unit)
            assert (want["hessians_kept"], want["hessians_rebuilt"]) == (64, 0)
            assert 0 < got["hessians_kept"] < 64 and got["hessians_kept"] + got["hessians_rebuilt"] == 64
            assert got["modules"] == want["modules"] and got["predicted_errors"] == want["predicted_errors"]
        events = [json.loads(line) for line in (case.root / "journal/events.jsonl").read_text().splitlines()]
        row = next(row for row in events if row["event"] == "admission")
        (pool,) = row["memory"]["pools"]
        assert row["beside_encode"] and left == [pool["available"] - pool["required"] - cli.UNPLANNED_BYTES - row["boundary"]]


    def test_another_hessian_in_the_encode_stops_it(mixed, host, snapshot, tmp_path, monkeypatch):
        room(monkeypatch, 0)
        case, real, calls = Case(tmp_path, "changed", snapshot, widths=MIX), predict.fingerprint, []

        def changed(raw):
            calls.append(1)
            return [value + (len(calls) == 70) for value in real(raw)]          # layer 0: 64 to choose, then the encode
        monkeypatch.setattr(predict, "fingerprint", changed)
        with pytest.raises(predict.HessianMismatch, match="not the one its width was chosen from"):
            case.run()


    def test_a_hung_encode_stops_the_run_and_the_next_one_goes_on(snapshot, tmp_path, monkeypatch, capsys):
        """One expert batch of the second layer never returns. The run names its matrices, leaves the stacks and the layer's input,
        and ends; the same command then finishes with the bytes of a run that never hung."""
        real, release, hung = encode.ForkCodec.encode_many, threading.Event(), []

        def encode_many(self, items, bits, device, *, names=None):
            if ".layers.1." in names[0] and not hung:
                hung.append(list(names))
                with encode._open_encode(names, bits):
                    release.wait(120)
                    raise RuntimeError("the hung kernel")
            return real(self, items, bits, device, names=names)

        class Watchdog(journal.Watchdog):
            def __init__(self, *arguments, **keywords):
                super().__init__(*arguments, interval=0.05, grace=0.5, **keywords, on_hung=lambda status: (hung.append(status), release.set()))
        case = Case(tmp_path, "hung", snapshot, widths=MIX, target=3.25)
        with monkeypatch.context() as patch:
            patch.setattr(encode.ForkCodec, "encode_many", encode_many)
            patch.setattr(journal, "GROUP_STOP_SECONDS", 5)
            patch.setattr(journal, "Watchdog", Watchdog)
            with pytest.raises(BaseException):
                case.run()
        assert len(hung) == 2 and hung[1] == journal.STALLED
        place = case.root / "journal"
        (stop,) = [row for row in map(json.loads, (place / "events.jsonl").read_text().splitlines()) if row["event"] == "stop"]
        assert stop["unit"] == "layer-01" and hung[0] in [row["modules"] for row in stop["encodes"].values()]
        assert hung[0][0] in capsys.readouterr().err and "encode_many" in (place / "stalled-stacks.txt").read_text()
        assert any((place / "stalled-edge").rglob("segment-*.bin"))
        assert json.loads((place / "frontier.json").read_text())["units"][-1] == "layer-00"
        again, plain = tensors(case.run()), tensors(Case(tmp_path, "plain", snapshot, widths=MIX, target=3.25).run())
        assert again.keys() == plain.keys() and all(torch.equal(again[name], plain[name]) for name in plain)
