"""FITQ 2.0 packages from one causal pass through ``cli.run`` on the small GLM Flash snapshot (CPU).

One pass writes three packages, two mixes and a plain one, as run 1 does for Qwen4 (#1040): 3bpw (2.5 + 3.5), 4bpw
(3.5 + 4.5) and K3.5. A stand-in replaces the fork's 2.0 encoder (deterministic records of the right geometry and the
real sign-group signs) and the predicted errors; everything else is the real path: the ladders, the shared encodes,
the FITQ 2.0 writer, the held-out read-back and ``verify-fitq2`` on every package.
"""
import collections
import functools
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import zlib

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import allocate, cli, encode, naming, fitq2, fitq2_verify, fork, predict, probe  # noqa: E402
import mcq_glm5_flash_tiny as tiny  # noqa: E402

TARGETS = {"glm5-flash-tiny-FITQ2-3bpw": ((2.5, 3.5), 3), "glm5-flash-tiny-FITQ2-4bpw": ((3.5, 4.5), 4),
           "glm5-flash-tiny-FITQ2-K3.5": ((3.5,), 3.5)}
RECIPE = """adapter = "glm5_flash"
source = "{snapshot}"
codebooks = ["fitq2"]
expert_bits = 3.5
core_widths = []
panel_revision = "{panel}"
output = "{output}"
expert_widths = [[2.5, 3.5], [3.5, 4.5], [3.5]]
expert_target = [3, 4, 3.5]

[numerics]
covariance = "fp32-products-k128-fp64-sum-fp32-storage-v1"
host_class = "gb10"
min_expert_rows = 64
"""


EFFORT = "stand-in"           # a non-default effort: every package's manifest must keep it
REAL = fork.fork_module("exllamav3.modules.quant.exl3_lib.fitq2")      # bound before any stand-in replaces it


def real_encoder():
    return REAL


def fake_encode(weight, H_data, code, *, seed=787, sigma_reg=.025, device=None, keep=None, sign_in_key=None, **_):
    """A record of the right geometry from the weight's bytes, with the real signs of its sign group."""
    real = real_encoder()
    n, k = weight.shape
    w = weight.float().cpu()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(w.numpy().tobytes() + code.encode()).digest()[:8], "little"))
    s_row = np.maximum(w.abs().mean(dim=1).numpy(), 1e-3).astype("<f4")
    out_signs = real.pack_signs(np.where(w.sum(dim=1).numpy() < 0, -1.0, 1.0))
    sign_in = real.pack_signs(real.derive_sign_in(sign_in_key, k, seed=seed))
    words = real.V2_CODES[code]["words"]
    streams = None if code == "plain8" else rng.integers(0, 2 ** 32, (k // 16, n // 16, words), dtype=np.uint32)
    q = rng.integers(0, 256, (n, k), dtype=np.uint8) if code == "plain8" else None
    record = real.LinearRecord(code, (n, k), s_row, sign_in, out_signs, streams=streams, q=q, unit=real.unit_value(code),
                               effort=EFFORT)
    metrics = dict(quantizer_path="hessian_ldlq", hessian_metric_status="ok", hessian_sample_count=H_data["count"],
                   hessian_transform_compute_dtype="torch.float64",
                   hessian_weighted_relative_error=1e-4 / real.V2_CODES[code]["bits"])
    return record, metrics


def fake_encode_many(specs, *, device=None, max_batch=None, **_):
    return [fake_encode(spec["weight"], spec["H_data"], spec["code"], seed=spec["seed"], sign_in_key=spec["sign_in_key"])
            for spec in specs]


def fake_predict(codec, weight, raw, bits, device, *, name=None):
    """Uneven, deterministic predicted errors: the matrix's spread times a per-name factor of 1 to 64."""
    return float(weight.float().std()) * 2 ** (6 * (zlib.crc32(name.encode()) % 89) / 88)


ENCODES = collections.Counter()      # (module, bits) -> encodes
_ENCODES_LOCK = threading.Lock()     # slot encode threads share the counter when workers >= 2


def clear_encodes():
    with _ENCODES_LOCK:
        ENCODES.clear()


def snapshot_encodes():
    with _ENCODES_LOCK:
        return dict(ENCODES)


@pytest.fixture(scope="module")
def snapshot(tmp_path_factory):
    tiny.cpu_kda()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tiny, "VOCAB", 128)          # FITQ 2.0 matrices have 128-multiple N: the head too
        return tiny.write_snapshot(tiny.snapshot_path(tmp_path_factory.mktemp("source")))


def prepare(patch, root):
    tiny.prepare(root, patch.setattr)
    real, stub = fork.fork_module, SimpleNamespace(encode_projection=fake_encode, encode_projections=fake_encode_many,
                                                   reconstruct_rotated=real_encoder().reconstruct_rotated)
    patch.setattr(fork, "fork_module", lambda name: stub if name == "exllamav3.modules.quant.exl3_lib.fitq2" else real(name))
    patch.setattr(predict, "predict", fake_predict)
    patch.setattr(probe, "ROUNDS", 1)
    patch.setattr(probe, "EXPERT_ROUNDS", 1)
    for bits in encode.ERROR_BARS:      # stand-in codes decode to noise: the held-out read-back runs, its bars cannot hold
        patch.setitem(encode.ERROR_BARS, bits, 1e9)
    measured = probe.run

    def probed(*args, **kwargs):            # the layer probe encodes on its own before the pass: not the pass's
        try:
            return measured(*args, **kwargs)
        finally:
            clear_encodes()
    patch.setattr(probe, "run", probed)
    spec = encode.Fitq2Codec._spec

    def counted(self, weight, raw, bits, name):
        with _ENCODES_LOCK:
            ENCODES[name, bits] += 1
        return spec(self, weight, raw, bits, name)
    patch.setattr(encode.Fitq2Codec, "_spec", counted)


def recipe(base, snapshot):
    path = base / "recipe.toml"
    path.write_text(RECIPE.format(snapshot=snapshot, panel=tiny.PANEL, output=base / "output"))
    return cli.Recipe.load(path)


@pytest.fixture(scope="module")
def reference(snapshot, tmp_path_factory):
    """One complete pass: (recipe, root, result, encodes)."""
    base = tmp_path_factory.mktemp("reference")
    loaded = recipe(base, snapshot)
    clear_encodes()
    with pytest.MonkeyPatch.context() as patch:
        prepare(patch, base / "root")
        result = cli.run(loaded, base / "root", device="cpu", workers=2, budgets=tiny.BUDGETS)
    return loaded, base / "root", result, snapshot_encodes()


def manifest(output):
    return json.loads((Path(output) / fitq2.MANIFEST).read_text())


def bits_of(record):
    return fitq2.CODES[record["code"]]["bits"]


def test_one_pass_writes_three_packages_that_each_verify(reference):
    loaded, root, result, _ = reference
    # Review #3808: a mixed run's identity holds the distortion table and the code that reads it.
    files = json.loads((root / "journal/identity.json").read_text())["identity"]["numeric_files"]
    assert {"distortion.py", "fitq2_distortion.json", "allocate.py", "predict.py"} <= set(files)
    assert result["status"] == "complete" and sorted(result["packages"]) == sorted(TARGETS)
    for name, row in result["packages"].items():
        assert row["kind"] == "fitq2" and row["verify_fitq2"] == "passed"
        receipt = json.loads((root / "packages" / name / cli.FITQ2_RECEIPT).read_text())
        assert receipt["status"] == "passed" and receipt["name"] == name
        again = fitq2_verify.verify(row["output"], name=name, fork_decode=fitq2_verify.fork_decoder())
        assert again["weights_sha256"] == row["weights_sha256"]
    events = [json.loads(line) for line in (root / "journal/events.jsonl").read_text().splitlines()]
    heldout = [event for event in events if event.get("event") == "heldout"]
    assert heldout and all(sorted(event["rows"]) == sorted(TARGETS) and all(event["rows"].values())
                           for event in heldout)


def test_each_package_meets_its_bits_exactly_with_one_fq6_core(reference, snapshot):
    from safetensors import safe_open
    from mcq import journal as journaling
    _, _, result, _ = reference
    eh_name = f"model.language_model.layers.{tiny.LAYERS}.eh_proj.weight"
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(snapshot / index[eh_name]), "pt") as file:
        eh_source = bytes(memoryview(journaling.tensor_bytes(file.get_tensor(eh_name))).cast("B"))
    for name, (widths, target) in TARGETS.items():
        document = manifest(result["packages"][name]["output"])
        tensors = document["tensors"]
        experts, core = {}, set()
        for record_name, record in tensors.items():
            if record["kind"] != "packed":
                continue
            if record["role"] == "expert":
                experts.setdefault(record["layer"], {})[record_name] = bits_of(record)
            else:
                core.add(record["code"])
        assert core == {"fq6"}
        # TJ, Ask #349: the MTP envelope projection (shared role ``mtp_envelope``) is an exact BF16 record of the MTP
        # layer, the source bytes, at every core bitrate; the MTP block's core keeps fq6 (#1079).
        eh = tensors[eh_name]
        assert (eh["kind"], eh["dtype"], eh["layer"], eh["shape"]) == ("exact", "BF16", tiny.LAYERS,
                                                                       [tiny.WIDTH, 2 * tiny.WIDTH])
        shard = document["meta"]["shards"][eh["shard"]]
        assert fitq2_verify._read_part(Path(result["packages"][name]["output"]), shard, eh["parts"]["data"]) == eh_source
        mtp_core = {record_name for record_name, record in tensors.items() if record["kind"] == "packed"
                    and record["layer"] == tiny.LAYERS and record["role"] != "expert"}
        assert mtp_core and all(tensors[n]["code"] == "fq6" for n in mtp_core)
        assert {n.split(f"layers.{tiny.LAYERS}.")[1] for n in mtp_core} == {
            f"{leaf}.weight" for leaf in ("self_attn.q_a_proj", "self_attn.kv_a_proj_with_mqa", "self_attn.q_b_proj",
                                          "self_attn.o_proj", "mlp.shared_experts.gate_proj",
                                          "mlp.shared_experts.up_proj", "mlp.shared_experts.down_proj")}
        assert {record["effort"] for record in tensors.values() if record["kind"] == "packed"} == {EFFORT}
        assert sorted(experts) == [3, 4, tiny.LAYERS]              # every routed decoder layer and the drafter's
        for layer, chosen in experts.items():
            assert set(chosen.values()) <= set(widths)
            assert sum(Fraction(str(bits)) for bits in chosen.values()) == Fraction(str(target)) * len(chosen), layer
            assert all(chosen[n] == chosen[n.replace("gate_proj", "up_proj")] for n in chosen if "gate_proj" in n)
        if len(widths) > 1:
            assert any(len(set(chosen.values())) == 2 for chosen in experts.values())


def test_every_matrix_is_encoded_once_per_code_any_package_gives_it(reference):
    _, _, result, encodes = reference
    assert set(encodes.values()) == {1}
    wanted = set()
    for name in TARGETS:
        for record_name, record in manifest(result["packages"][name]["output"])["tensors"].items():
            if record["kind"] == "packed":
                wanted.add((record_name.removesuffix(".weight"), 6 if record["code"] == "fq6" else bits_of(record)))
    assert set(encodes) == wanted
    # fq3.5 serves every package that gives it a matrix: each such matrix once, the core's fq6 once for all three.
    uses = sum(record["code"] == "fq3p5" for name in TARGETS
               for record in manifest(result["packages"][name]["output"])["tensors"].values() if record["kind"] == "packed")
    assert sum(bits == 3.5 for _, bits in encodes) < uses
    core = [key for key in encodes if key[1] == 6]
    assert core and len(core) == len({key[0] for key in core})


def test_an_interrupted_pass_resumes_to_byte_identical_packages(reference, snapshot, tmp_path):
    _, _, result, _ = reference
    loaded = recipe(tmp_path, snapshot)

    class Stop(Exception):
        pass

    def stop(unit, done):
        if (unit, done) == ("layer-04", 1):
            raise Stop

    with pytest.MonkeyPatch.context() as patch:
        prepare(patch, tmp_path / "root")
        with pytest.raises(Stop):
            cli.run(loaded, tmp_path / "root", device="cpu", workers=2, budgets=tiny.BUDGETS, hooks=dict(group=stop))
        sealed = set(json.loads((tmp_path / "root/journal/frontier.json").read_text())["units"])
        assert {"layer-00", "layer-03"} <= sealed and "layer-04" not in sealed
        clear_encodes()
        resumed = cli.run(loaded, tmp_path / "root", device="cpu", workers=2, budgets=tiny.BUDGETS)
    encodes = snapshot_encodes()
    assert encodes and not any(f".layers.{layer}." in name for name, _ in encodes for layer in (0, 3))   # none sealed
    for name, row in resumed["packages"].items():
        first, second = Path(result["packages"][name]["output"]), Path(row["output"])
        assert sorted(path.name for path in first.iterdir()) == sorted(path.name for path in second.iterdir())
        for path in sorted(first.iterdir()):
            assert path.read_bytes() == (second / path.name).read_bytes(), (name, path.name)


def test_run_2_in_one_pass(snapshot, tmp_path):
    """Run 2's four packages (#1058) on the codes below 2 bits: a three-code mix and a two-code mix, each beside a plain
    package at its lowest code, from one pass. The tiny model routes a few rows per expert, which the prior pulls to the
    layer's median: with a prior of one use the stand-in's spread reaches the ladder."""
    path = tmp_path / "recipe.toml"
    path.write_text(RECIPE.format(snapshot=snapshot, panel=tiny.PANEL, output=tmp_path / "output").replace(
        "expert_bits = 3.5", "expert_bits = 1.25").replace(
        "expert_widths = [[2.5, 3.5], [3.5, 4.5], [3.5]]\nexpert_target = [3, 4, 3.5]",
        "expert_widths = [[1.25, 1.75, 2], [1.25], [0.5, 1], [0.5]]\nexpert_target = [1.5, 1.25, 0.75, 0.5]"))
    with pytest.MonkeyPatch.context() as patch:
        prepare(patch, tmp_path / "root")
        patch.setattr(allocate, "scores", functools.partial(allocate.scores, prior=1))
        clear_encodes()
        result = cli.run(cli.Recipe.load(path), tmp_path / "root", device="cpu", workers=1, budgets=tiny.BUDGETS)
        encodes = snapshot_encodes()
    assert sorted(result["packages"]) == ["glm5-flash-tiny-FITQ2-0.75bpw", "glm5-flash-tiny-FITQ2-1.5bpw",
                                          "glm5-flash-tiny-FITQ2-K0.5", "glm5-flash-tiny-FITQ2-K1.25"]
    assert all(row["verify_fitq2"] == "passed" for row in result["packages"].values()) and set(encodes.values()) == {1}
    for name, target, codes in (("glm5-flash-tiny-FITQ2-1.5bpw", Fraction(3, 2), {1.25, 1.75, 2}),
                                ("glm5-flash-tiny-FITQ2-0.75bpw", Fraction(3, 4), {0.5, 1}),
                                ("glm5-flash-tiny-FITQ2-K0.5", Fraction(1, 2), {0.5})):
        layers = {}
        for record in manifest(result["packages"][name]["output"])["tensors"].values():
            if record["kind"] == "packed" and record["role"] == "expert":
                layers.setdefault(record["layer"], []).append(Fraction(str(bits_of(record))))
        assert all(sum(chosen) == target * len(chosen) for chosen in layers.values()), name
        assert any({float(bits) for bits in chosen} == codes for chosen in layers.values()), name
    # One encode per (matrix, code): the flat packages' encodes serve the mixes.
    widths = collections.Counter(bits for _, bits in encodes)
    assert set(widths) <= {0.5, 1, 1.25, 1.75, 2, 6} and {0.5, 1.25} <= set(widths)


def test_fitq2_recipes_name_their_packages_and_refuse_what_cannot_be(tmp_path):
    source = SimpleNamespace(repo="Qwen/Qwen4-35B-A3B", revision="r")

    def load(extra):
        path = tmp_path / "recipe.toml"
        path.write_text(RECIPE.format(snapshot=tmp_path, panel=tiny.PANEL, output=tmp_path / "out").replace(
            "expert_widths = [[2.5, 3.5], [3.5, 4.5], [3.5]]\nexpert_target = [3, 4, 3.5]\n", extra))
        return cli.Recipe.load(path)

    run1 = load("expert_widths = [[2.5, 3.5], [3.5, 4.5], [3.5]]\nexpert_target = [3, 4, 3.5]\n")
    rows = cli.packages(run1, source, tmp_path / "root")
    assert [row.name for row in rows] == ["Qwen4-35B-A3B-FITQ2-3bpw", "Qwen4-35B-A3B-FITQ2-4bpw", "Qwen4-35B-A3B-FITQ2-K3.5"]
    assert [row.widths for row in rows] == [(2.5, 3.5), (3.5, 4.5), None]
    assert [cli._output_key(run1, row) for row in rows] == ["fitq2-k2p5-3p5m3", "fitq2-k3p5-4p5m4", "fitq2-k3p5"]
    assert run1.identity()["expert_target"] == [3, 4, 3.5]
    # Run 2 (#1058): the codes below 2 bits (#1051), four packages from one pass.
    run2 = load("expert_widths = [[1.25, 1.75, 2], [1.25], [0.5, 1], [0.5]]\nexpert_target = [1.5, 1.25, 0.75, 0.5]\n")
    rows = cli.packages(run2, source, tmp_path / "root")
    assert [row.name for row in rows] == ["Qwen4-35B-A3B-FITQ2-1.5bpw", "Qwen4-35B-A3B-FITQ2-K1.25",
                                          "Qwen4-35B-A3B-FITQ2-0.75bpw", "Qwen4-35B-A3B-FITQ2-K0.5"]
    assert [row.widths for row in rows] == [(1.25, 1.75, 2), None, (0.5, 1), None]
    assert [cli._output_key(run2, row) for row in rows] == ["fitq2-k1p25-1p75-2m1p5", "fitq2-k1p25", "fitq2-k0p5-1m0p75",
                                                            "fitq2-k0p5"]
    codec = encode.Fitq2Codec()
    assert codec.supports(8) and not codec.supports_expert(8) and codec.supports_expert(3.5)
    assert all(codec.supports_expert(bits) and codec.code(bits) == code for bits, code in (
        (0.5, "fq0p5"), (0.75, "fq0p75"), (1, "fq1"), (1.25, "fq1p25"), (1.5, "fq1p5"), (1.75, "fq1p75")))
    assert not codec.supports_expert(0.25) and not codec.supports_expert(1.125)
    one = load("expert_widths = [2.5, 3.5]\nexpert_target = 2.75\n")
    assert [row.name for row in cli.packages(one, source, tmp_path / "root")] == ["Qwen4-35B-A3B-FITQ2-2.75bpw"]
    assert [row.name for row in cli.packages(load("expert_widths = [[3, 4], [3.5]]\n"), source, tmp_path)] == [
        "Qwen4-35B-A3B-FITQ2-3.5bpw", "Qwen4-35B-A3B-FITQ2-K3.5"]
    for bad, match in (("expert_widths = [[2, 2.5, 3, 3.5]]\n", "one to 3 widths"),
                       ("expert_widths = [[3.5, 2.5]]\n", "lowest first"),
                       ("expert_widths = [[2.5, 3.5, 4.5]]\n", "three widths need an expert_target"),
                       ("expert_widths = [[2.5, 3.5], [3.5]]\nexpert_target = [3]\n", "1 numbers for 2 entries"),
                       ("expert_widths = [[3.5]]\nexpert_target = [3]\n", "takes that width"),
                       ("expert_widths = [[2.5, 3.5]]\nexpert_target = 3.5\n", "between the widths"),
                       ("expert_widths = [[2.5, 3.5], [2, 4]]\nexpert_target = 3\n", "same package"),
                       ("expert_target = 3\n", "needs expert_widths"),
                       ("expert_widths = [[6, 8]]\nexpert_target = 7\n", "no expert code at \\[8\\] bits"),
                       ("expert_widths = [[8]]\n", "plain8 is a core_code only")):
        with pytest.raises(ValueError, match=match):
            load(bad)


def test_the_codec_hands_a_real_encode_to_the_writer(tmp_path, monkeypatch):
    """The pinned fork's FITQ 2.0 encoder through ``Fitq2Codec`` (one and many, bit-identical) at a bounded CPU beam,
    then ``fitq2.Writer`` and ``verify-fitq2``: the record the codec carries as tensors is the fork's, bit for bit."""
    import contextlib
    from mcq import journal as journaling, verify
    quant = fork.fork_module("exllamav3.modules.quant.exl3_lib.quantize")
    monkeypatch.setattr(quant, "get_quant_stream", lambda device: torch.cpu.current_stream())
    monkeypatch.setattr(quant, "quant_stream_scope", lambda device: contextlib.nullcontext(torch.cpu.current_stream()))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: torch.cpu.current_stream())
    monkeypatch.setattr(torch.cuda, "stream", torch.cpu.stream)
    monkeypatch.setattr(encode, "FITQ_BEAM", 1)
    g = torch.Generator().manual_seed(4)
    rows = torch.randn(512, 256, generator=g)
    raw = dict(H=rows.T @ rows, count=512, identity_rows=0, finalized=False)
    weights = [torch.randn(128, 256, generator=g) * .02 for _ in range(2)]
    names = ["model.layers.0.mlp.experts.0.gate_proj", "model.layers.0.mlp.experts.0.up_proj"]
    items = [fitq2.Linear(f"{name}.weight", "fq3p5", (128, 256), "layer-00", 0, "experts", "expert") for name in names]
    plan = fitq2.Plan(items, names=dict(embedding="e", experts="mlp.experts", head="h", layers="model.layers."),
                      model_type="glm5_next", min_bytes=1)
    codec = encode.Fitq2Codec()
    codec.bind([plan])
    many = codec.encode_many([(weight, raw) for weight in weights], 3.5, "cpu", names=names)
    one = codec.encode(weights[1], raw, 3.5, "cpu", name=names[1])
    assert all(torch.equal(one[0][key], many[1][0][key]) for key in one[0])
    assert torch.equal(many[0][0]["sign_in"], many[1][0]["sign_in"])                # one sign group, one vector
    source = SimpleNamespace(repo="test/model", revision="0" * 40, snapshot=tmp_path)
    (tmp_path / "config.json").write_text(json.dumps(dict(model_type="glm5_next")))
    package = SimpleNamespace(source=source, document=dict(model_type="glm5_next"), assets=(), name="test",
                              complete=True)
    journal = journaling.Journal(tmp_path / "journal", tmp_path / "out", dict(test=1),
                                 [f"pkg/{name}" for name in plan.files])
    try:
        sink = fitq2.Writer(journal, plan, package, directory="pkg", provenance={})
        rows_ = [dict(record, module=name, bits=3.5) for name, (_, record) in zip(names, many)]
        sink.experts("layer-00", 0, {name: packed for name, (packed, _) in zip(names, many)}, rows_)
        sink.seal("layer-00")
        journal.seal("layer-00")
        sink.finalize(None)
    finally:
        journal.close()
    report = fitq2_verify.verify(sink.output, fork_decode=fitq2_verify.fork_decoder())
    assert report["codes"] == ["fq3p5"]
    restored = verify.fitq2_matrix(plan, sink.output, names[0] + ".weight", "cpu")
    nmse = float((restored - weights[0]).square().sum() / weights[0].square().sum())
    assert 0 < nmse < .1, nmse
