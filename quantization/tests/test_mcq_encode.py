"""Encoding: the codebook-generic fork codec, parity with the GLM Flash MUL1 encode, widths and the expert pool."""
from dataclasses import replace
import math
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, encode, fork
import mcq_synthetic as synthetic

MARKERS = {"mcg": None, "mul1": (".mul1", 0x83DCD12D)}


def raw_bytes(tensor):
    flat = torch.empty(tensor.numel(), dtype=tensor.dtype)       # a fresh unit-stride buffer
    flat.copy_(tensor.reshape(-1))
    return flat.view(torch.uint8)


def same_bits(a, b):
    """Bit-exact: same dtype and shape, and identical bytes (signed zeros and NaN payloads count)."""
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(raw_bytes(a), raw_bytes(b))


def raw_hessian(width, seed=1, rows=256):
    accumulator = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10").accumulator(width, "cpu")
    accumulator.add(torch.randn(rows, width, generator=torch.Generator().manual_seed(seed)))
    return calibrate.raw_hessian(accumulator)


def stub_fork(monkeypatch, errors=None):
    """The fork's projection entry points with a recording, deterministic stand-in."""
    calls = []

    def quantize_projection(weight, raw, *, bits, seed, sigma, device, codebook, rotation=None, fitq_keep=None):
        assert rotation is None and fitq_keep is None
        calls.append((bits, seed, sigma, device, codebook, id(raw)))
        packed = dict(trellis=(weight.float() * bits).to(torch.int16), svh=raw["H"].diagonal().to(torch.float16),
                      suh=torch.ones(weight.shape[1]))
        return packed, {"hessian_weighted_relative_error": (errors or {}).get(bits, 1e-5)}, {"rows": raw["count"]}

    def quantize_projections(items, *, bits, seed, sigma, device, codebook, max_batch, **extra):
        calls.append(("many", len(items), max_batch, *sorted(extra.items(), key=lambda item: item[0])))
        return [quantize_projection(weight, raw, bits=bits, seed=seed, sigma=sigma, device=device, codebook=codebook,
                                    rotation=extra.get("rotation"), fitq_keep=extra.get("fitq_keep"))
                for weight, raw in items]

    def reconstruct_core_projection(packed, shape, *, device, dtype, codebook):
        return (packed["trellis"].float() / 8).to(dtype).reshape(shape)

    modules = {"utils.glm5_core": SimpleNamespace(quantize_projection=quantize_projection,
                                                  quantize_projections=quantize_projections),
               "utils.kimi_k3_core_format": SimpleNamespace(reconstruct_core_projection=reconstruct_core_projection)}
    monkeypatch.setattr(fork, "fork_module", lambda name: modules[name])
    monkeypatch.setattr(fork, "codebook", lambda name: SimpleNamespace(
        name=name, supports=lambda bits: bits in (4, 6, 8), code=lambda bits: f"{name}_t{bits}",
        marker=lambda bits: MARKERS[name], marker_suffix=MARKERS[name] and MARKERS[name][0].removeprefix(".")))
    return calls


def legacy_mul1_encode(name, weight, raw, widths):
    """The GLM Flash MUL1 encode (glm5_flash/mul1_mc/numerics.py at f7d709ce88) over the installed fork:
    each width calls the fork with seed 787 and sigma 0.025; records carry the MUL1 multiplier."""
    quantize = fork.fork_module("utils.glm5_core").quantize_projection
    packed_by_width, records = {}, {}
    for width in widths:
        packed, metrics, evidence = quantize(weight, raw, bits=width, seed=787, sigma=.025, device="cpu",
                                             codebook="mul1")
        size = sum(value.numel() * value.element_size() for value in packed.values())
        record = dict(evidence | metrics, module=name, bits=width, side=1, codebook="mul1", multiplier=0x83DCD12D,
                      effective_bits_per_weight=8 * size / weight.numel())
        packed_by_width[width], records[width] = packed, record
    return SimpleNamespace(packed=packed_by_width, metrics=records)


@pytest.mark.parametrize("name", ["mcg", "mul1"])
def test_fork_codec_is_generic_over_registered_codebooks(monkeypatch, name):
    calls = stub_fork(monkeypatch)
    codec = encode.ForkCodec(name)
    weight = torch.randn(8, 128, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    raw = raw_hessian(128)
    result = encode.encode_capture({"m": weight}, raw, "cpu", codecs=(codec,))[name]["m"]
    assert [call[:5] for call in calls] == [(8, 787, .025, "cpu", name), (6, 787, .025, "cpu", name)]  # one encode each
    assert {call[5] for call in calls} == {id(raw)}                  # both widths from one Hessian

    record = result.metrics[6]
    assert (record["codebook"], record["code"], record["bits"], record["module"]) == (name, f"{name}_t6", 6, "m")
    assert record.get("marker") == (None if MARKERS[name] is None else {MARKERS[name][0][1:]: MARKERS[name][1]})


def test_the_scale_refit_reaches_the_fork_only_when_it_is_on(monkeypatch):
    seen = []

    def quantizer(items_or_weight, *args, **options):
        seen.append((options.get("refit_scales"), options.get("plain_scales")))
        result = {}, {"hessian_weighted_relative_error": 0.0}, {}
        return [result] if isinstance(items_or_weight, list) else result
    stub_fork(monkeypatch)
    module = fork.fork_module("utils.glm5_core")
    monkeypatch.setattr(module, "quantize_projection", quantizer)
    monkeypatch.setattr(module, "quantize_projections", quantizer)
    for options in ({}, {"refit_scales": 0}, {"refit_scales": 4}):
        codec = encode.ForkCodec("mul1", **options)
        codec.encode(torch.zeros(1), {}, 4, "cpu")
        codec.encode_many([(torch.zeros(1), {})], 4, "cpu")
    assert seen == [(None, None)] * 4 + [(4, True)] * 2       # with the refit, the plain scales too
    with pytest.raises(ValueError, match="Fitq2Codec"):
        encode.ForkCodec("fitq")


def test_one_hessian_feeds_every_codebook_module_and_width(monkeypatch):
    calls = stub_fork(monkeypatch)
    codecs = tuple(encode.ForkCodec(name) for name in ("mcg", "mul1"))
    g = torch.Generator().manual_seed(3)
    modules = {name: torch.randn(8, 128, generator=g).to(torch.bfloat16) for name in ("q", "k")}
    raw = raw_hessian(128)
    result = encode.encode_capture(modules, raw, "cpu", codecs=codecs, parallel=False)
    assert [call[4] for call in calls] == ["mcg"] * 4 + ["mul1"] * 4
    assert [call[0] for call in calls] == [8, 6] * 4 and {call[5] for call in calls} == {id(raw)}
    assert {codebook: {name: sorted(entry.packed) for name, entry in rows.items()}
            for codebook, rows in result.items()} == {name: dict(q=[6, 8], k=[6, 8]) for name in ("mcg", "mul1")}
    # Each codebook's result is the one it gets alone.
    for codec in codecs:
        alone = encode.encode_capture(modules, raw, "cpu", codecs=(codec,), parallel=False)[codec.name]
        for name in modules:
            for bits in (8, 6):
                assert all(same_bits(alone[name].packed[bits][k], result[codec.name][name].packed[bits][k])
                           for k in alone[name].packed[bits])
                assert alone[name].metrics[bits] == result[codec.name][name].metrics[bits]


def test_missing_registry_is_reported_as_the_pin(monkeypatch):
    def missing(name):
        raise ModuleNotFoundError(name)
    monkeypatch.setattr(fork, "fork_module", missing)
    with pytest.raises(RuntimeError, match="no codebook registry"):
        encode.ForkCodec("mul1")


def test_core_and_expert_encodes_match_the_glm_flash_mul1_encode(monkeypatch):
    stub_fork(monkeypatch)
    codec = encode.ForkCodec("mul1")
    weight = torch.randn(8, 128, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    raw = raw_hessian(128)
    # Exact on any host: both sides call the same stub fork on the same tensors in this runtime, so this
    # checks the wrapping (seed, sigma, widths, serialization, records), not FP arithmetic across hosts.
    ours = encode.encode_capture({"m": weight}, raw, "cpu", codecs=(codec,))["mul1"]["m"]
    theirs = legacy_mul1_encode("m", weight, raw, (8, 6))
    for bits in (8, 6):
        assert ours.packed[bits].keys() == theirs.packed[bits].keys()
        assert all(same_bits(ours.packed[bits][k], theirs.packed[bits][k]) for k in ours.packed[bits])
        shared = theirs.metrics[bits].keys() - {"multiplier"}
        assert {k: ours.metrics[bits][k] for k in shared} == {k: theirs.metrics[bits][k] for k in shared}
        assert ours.metrics[bits]["marker"] == dict(mul1=theirs.metrics[bits]["multiplier"])
    raw4 = calibrate.raw_hessian(SimpleNamespace(count=200, snapshot=lambda: raw["H"].clone()), 824)
    mine = encode.encode_projections({"e": weight}, raw4, "cpu", codecs=(codec,), widths=(4,), parallel=False)
    old = legacy_mul1_encode("e", weight, raw4, (4,))
    assert same_bits(mine["mul1"]["e"].packed[4]["trellis"], old.packed[4]["trellis"])


def test_contract_bars_are_enforced(monkeypatch):
    stub_fork(monkeypatch, errors={6: 2e-3})
    codec = encode.ForkCodec("mul1")
    weight = torch.randn(4, 128, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    raw = raw_hessian(128)
    with pytest.raises(ValueError, match="K6 training error"):
        encode.encode_capture({"m": weight}, raw, "cpu", codecs=(codec,))
    stub_fork(monkeypatch)
    with pytest.raises(ValueError, match="recovery rows"):
        encode.encode_capture({"m": weight}, dict(raw, identity_rows=1), "cpu", codecs=(codec,))
    with pytest.raises(ValueError, match="does not support"):
        encode.encode_capture({"m": weight}, raw, "cpu", codecs=(codec,), widths=(5,))


def test_every_expert_width_has_a_held_out_bar_that_tightens_with_width():
    # verify.py looks up ERROR_BARS[bits] for every routed width, K2 and K3 included (#607 second pass), and FITQp's
    # 2.5 and 3.5, and the 4.5, 5 and 5.5 widths, which take the 4-bit bar; the FITQ 2.0 codes below 2 bits (#1058).
    assert set(encode.ERROR_BARS) == {.5, .75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 8}
    widths = sorted(encode.ERROR_BARS)
    assert all(encode.ERROR_BARS[low] >= encode.ERROR_BARS[high] for low, high in zip(widths, widths[1:]))
    assert encode.ERROR_BARS[2] == 8e-2 and encode.ERROR_BARS[3] == 4e-2 and encode.ERROR_BARS[2.5] == 4e-2
    assert encode.ERROR_BARS[3.5] == 2.2e-2
    assert encode.ERROR_BARS[4.5] == encode.ERROR_BARS[5] == encode.ERROR_BARS[5.5] == encode.ERROR_BARS[4]


def test_two_streams_are_bit_exact_with_serial():
    codecs = (synthetic.Codec(), synthetic.Codec("other", -0.3))
    g = torch.Generator().manual_seed(6)
    modules = {name: (torch.randn(24, 32, generator=g) / 5).to(torch.bfloat16) for name in ("a", "b")}
    raw = raw_hessian(32)
    serial = encode.encode_capture(modules, raw, "cpu", codecs=codecs, parallel=False)
    threads = set()
    for codec in codecs:
        original = codec.encode
        codec.encode = lambda *a, original=original, **k: (threads.add(threading.current_thread().name),
                                                           original(*a, **k))[1]
    parallel = encode.encode_capture(modules, raw, "cpu", codecs=codecs, parallel=True)
    assert threads == {"mcq-slot-0", "mcq-slot-1"}
    for codec in codecs:
        for name in modules:
            for bits in (8, 6):
                assert all(torch.equal(serial[codec.name][name].packed[bits][k], parallel[codec.name][name].packed[bits][k])
                           for k in serial[codec.name][name].packed[bits])


def test_core_encodes_of_many_captures_match_each_capture_alone():
    codecs = (synthetic.Codec(), synthetic.Codec("other", -0.3))
    g = torch.Generator().manual_seed(7)
    captures = [({f"c{index}.{name}": (torch.randn(rows, 32, generator=g) / 5).to(torch.bfloat16)
                  for name in names}, raw_hessian(32), widths)
                for index, (names, rows, widths) in enumerate([(("a", "b"), 24, (8, 6)), (("o",), 8, (8, 6)),
                                                               (("d",), 40, (6,))])]
    threads = set()
    for codec in codecs:
        original = codec.encode
        codec.encode = lambda *a, original=original, **k: (threads.add(threading.current_thread().name),
                                                           original(*a, **k))[1]
    together = list(encode.CoreEncodes(captures, "cpu", codecs=codecs, parallel=True).results())
    assert threads == {"mcq-slot-0", "mcq-slot-1"}
    assert [list(modules) for modules, _ in together] == [list(modules) for modules, *_ in captures]
    for (modules, raw, widths), (_, encoded) in zip(captures, together):
        alone = encode.encode_capture(modules, raw, "cpu", codecs=codecs, widths=widths, parallel=False)
        for codec in codecs:
            for name in modules:
                assert sorted(encoded[codec.name][name].packed) == sorted(widths)
                for bits in widths:
                    assert all(torch.equal(alone[codec.name][name].packed[bits][k], encoded[codec.name][name].packed[bits][k])
                               for k in alone[codec.name][name].packed[bits])
                    assert alone[codec.name][name].metrics[bits] == encoded[codec.name][name].metrics[bits]


def test_core_encodes_schedule_the_largest_first_and_raise_in_capture_order():
    class Slow:
        name = "slow"

        def __init__(self):
            self.order = []

        def supports(self, bits):
            return True

        def encode(self, weight, raw, bits, device, *, name=None):
            self.order.append((threading.current_thread().name, weight.shape[0], bits))
            if weight.shape[0] in (16, 48):
                raise ValueError(f"rows {weight.shape[0]}")
            return {"w": weight.float()}, dict(hessian_weighted_relative_error=0.0)
    codec = Slow()
    captures = [({f"m{rows}": torch.zeros(rows, 32)}, raw_hessian(32), (8,)) for rows in (16, 64, 48, 40)]
    core = encode.CoreEncodes(captures, "cpu", codecs=(codec,), parallel=True)
    core.wait()
    lanes = {}
    for thread, rows, bits in codec.order:
        lanes.setdefault(thread, []).append(rows)
    # Largest first, each onto the less loaded lane: 64 | 48, then 40 joins 48 and 16 joins 64.
    assert sorted(lanes.values()) == [[48, 40], [64, 16]]
    with pytest.raises(ValueError, match="rows 16"):            # the first capture's failure, not the first to fail
        list(core.results())


def test_core_encodes_release_their_hessians_and_slots_after_any_failure(monkeypatch):
    codec = synthetic.Codec()
    captures = [({f"m{rows}": torch.randn(rows, 32)}, raw_hessian(32), (8,)) for rows in (16, 64)]
    # A failed encode: results() raises it and keeps no Hessian.
    failing = synthetic.Codec("failing")
    failing.encode = lambda *a, **k: (_ for _ in ()).throw(ValueError("encode"))
    for parallel in (True, False):
        core = encode.CoreEncodes(captures, "cpu", codecs=(failing,), parallel=parallel)
        with pytest.raises(ValueError, match="encode"):
            list(core.results())
        assert core.jobs is None and core._out is None
    # A slot that fails outside any encode is reported as itself.
    with monkeypatch.context() as patch:
        def broken(self, lane, ready):
            raise MemoryError("slot")
        patch.setattr(encode.CoreEncodes, "_lane", broken)
        core = encode.CoreEncodes(captures, "cpu", codecs=(codec,), parallel=True)
        with pytest.raises(MemoryError, match="slot"):
            list(core.results())
    # A caller that fails while they run: leaving the block waits for both slots and drops the Hessians.
    finished, original = [], codec.encode
    codec.encode = lambda *a, **k: (time.sleep(0.1), finished.append(1), original(*a, **k))[2]
    with pytest.raises(KeyError, match="caller"):
        with encode.CoreEncodes(captures, "cpu", codecs=(codec,), parallel=True) as core:
            raise KeyError("caller")
    assert len(finished) == 2 and core.jobs is None
    # The second slot cannot start: the first is waited for before the error leaves.
    finished.clear()
    start = encode.run_on_slot

    def second_fails(slot, *arguments):
        if slot == 1:
            raise RuntimeError("no slot")
        return start(slot, *arguments)
    monkeypatch.setattr(encode, "run_on_slot", second_fails)
    with pytest.raises(RuntimeError, match="no slot"):
        encode.CoreEncodes(captures, "cpu", codecs=(codec,), parallel=True)
    assert len(finished) == 1


def test_two_streams_leave_room_for_what_the_caller_allocates_meanwhile(monkeypatch):
    weight = SimpleNamespace(device=torch.device("cuda:0"), shape=(2048, 2048))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (24 << 30, 32 << 30))
    device = torch.device("cuda:0")
    assert encode._two_streams([weight], device)
    assert encode._two_streams([weight], device, 8 << 30) and not encode._two_streams([weight], device, 9 << 30)


def test_a_failed_stream_encode_is_synchronized_before_it_raises():
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    ready = torch.cuda.Event()
    ready.record()
    marks = []

    def failing():
        load = torch.randn(4096, 4096, device="cuda")
        for _ in range(50):
            load = load @ load / 64
        marks.append(torch.cuda.current_stream().record_event())
        raise ValueError("encode")
    with pytest.raises(ValueError, match="encode"):
        encode._on_stream(torch.device("cuda:0"), ready, failing)
    assert marks[0].query()


def test_ordered_streams_keeps_item_order_and_runs_two_at_once():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    items = [torch.full((64, 64), float(i), device=device) for i in range(9)]
    running, peak, lock = set(), [0], threading.Lock()

    def forward(x):
        with lock:
            running.add(threading.current_thread().name)
            peak[0] = max(peak[0], len(running))
        time.sleep(0.02)
        out = x @ x + 1
        with lock:
            running.discard(threading.current_thread().name)
        return dict(out=out)
    results = list(calibrate.ordered_streams(forward, iter(items), device))
    assert [float(result["out"][0, 0]) for result in results] == [64 * i * i + 1 for i in range(9)]
    assert all(torch.equal(result["out"], x @ x + 1) for result, x in zip(results, items))
    assert peak[0] == (2 if device != "cpu" else 1)


def test_ordered_streams_runs_the_first_record_alone():
    """PyTorch loads libraries such as CUDA linalg lazily, and that is not thread-safe: the first forward
    finishes before the second starts."""
    if not torch.cuda.is_available():
        pytest.skip("the threaded path needs CUDA")
    events = []

    def forward(x):
        events.append(("start", int(x[0])))
        time.sleep(0.02)
        events.append(("end", int(x[0])))
        return x
    list(calibrate.ordered_streams(forward, (torch.full((4,), float(i), device="cuda") for i in range(4)), "cuda:0"))
    assert events[:2] == [("start", 0), ("end", 0)]


def test_ordered_streams_surfaces_a_worker_error():
    if not torch.cuda.is_available():
        pytest.skip("the threaded path needs CUDA")

    def forward(x):
        if int(x[0]) == 3:
            raise RuntimeError("record 3")
        return x * 2
    seen = []
    with pytest.raises(RuntimeError, match="record 3"):
        for value in calibrate.ordered_streams(forward, (torch.full((4,), float(i), device="cuda") for i in range(8)),
                                               "cuda:0"):
            seen.append(int(value[0]))
    assert seen == [0, 2, 4]


class Leases:
    """A prefetcher stand-in that records what was taken and released."""
    def __init__(self, tensors):
        self.tensors, self.taken, self.released, self.events = tensors, [], [], {}
        self._lock = threading.Lock()    # slot threads release leases together when workers >= 2

    def take(self, unit_id, *, cancel=None):
        with self._lock:
            self.taken.append(unit_id)
        return SimpleNamespace(tensors=self.tensors, release=lambda after=None: self._release(unit_id, after))

    def _release(self, unit_id, after):
        with self._lock:
            self.released.append(unit_id)
            self.events[unit_id] = after

    events = None


def routed_layer(*, tranches=None, selected=slice(None)):
    g = torch.Generator().manual_seed(8)
    hidden = torch.randn(300, synthetic.HIDDEN, generator=g)
    scores = torch.sigmoid(torch.randn(300, synthetic.EXPERTS, generator=g))
    ids = scores.topk(synthetic.TOP_K, dim=1, sorted=False).indices
    gamma = scores.gather(1, ids)
    batch = tuple(t[selected] for t in (hidden, ids, gamma))
    bank = calibrate.ExpertBank([batch], tokens=len(batch[0]), width=synthetic.HIDDEN, tranches=tranches,
                                experts=synthetic.EXPERTS, top_k=synthetic.TOP_K, device="cpu", prior_weight=64)
    math = synthetic.Math(0)
    tensors = {}
    for expert in range(synthetic.EXPERTS):
        tensors[math.name(expert, "up")] = (torch.randn(1, synthetic.INNER, synthetic.HIDDEN, generator=g) / 5).to(torch.bfloat16)
        tensors[math.name(expert, "down")] = (torch.randn(1, synthetic.HIDDEN, synthetic.INNER, generator=g) / 5).to(torch.bfloat16)
    spec = calibrate.ExpertSpec(count=synthetic.EXPERTS, top_k=synthetic.TOP_K, width=synthetic.HIDDEN,
                                group_size=synthetic.GROUP, stages=(("up",), ("down",)), chunk_rows=48)
    units = [SimpleNamespace(id=f"g{index}") for index in range(synthetic.EXPERTS // synthetic.GROUP)]
    return bank, math, tensors, spec, units


@torch.inference_mode()
def test_panel_curve_matches_independent_expert_captures(tmp_path):
    from mcq.curve import PanelCurve, CurveStore, CurveVariant
    from mcq import journal as journaling

    lengths = dict(zip("ABCDE", (7, 63, 100, 20, 110)))
    indices = dict(zip(lengths, torch.arange(300).split(list(lengths.values()))))
    bank, math, tensors, spec, _ = routed_layer(tranches=lengths)
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10",
                                         min_expert_rows=64, expert_prior_samples=96)
    weights = {e: math.weights(tensors, e) for e in range(spec.count)}
    buffers = encode.GatherBuffers.allocate(spec, "cpu")
    slices, results = {}, {}

    def observe(unit, modules, name, h, count, routes):
        slices[next(iter(modules)), name] = h, count, routes

    def variant(unit, modules, name, raw, prior_info):
        results[next(iter(modules)), name] = raw, prior_info

    curve = PanelCurve([dict(tranche=name, tokens=n) for name, n in lengths.items()],
                       SimpleNamespace(slice=observe, variant=variant))
    curve.experts("layer-0", bank, spec, math, contract, list(weights), weights, buffers, None)
    assert any(count == 0 for _, count, _ in slices.values())
    store = CurveStore(tmp_path / "curve")
    journal = journaling.Journal(tmp_path / "journal", store.root, dict(test="curve"), store.files)
    store.resume(journal, contract)
    PanelCurve(curve.records, store).experts("layer-0", bank, spec, math, contract, list(weights),
                                             weights, buffers, None)
    # Missing stage-0 prior fails closed.
    s0_name, s0_entry = store.stage0_prior.popitem()
    with pytest.raises(ValueError, match="incomplete curve stage-0 prior inventory"):
        store.finish(set(tensors), lengths, curve.variants, "panel")
    store.stage0_prior[s0_name] = s0_entry
    # Missing stage-1 prior fails closed.
    prior_map = next(group["prior"] for group in store.groups.values() if group["prior"])
    variant_name, entry = prior_map.popitem()
    with pytest.raises(ValueError, match="incomplete curve prior inventory"):
        store.finish(set(tensors), lengths, curve.variants, "panel")
    prior_map[variant_name] = entry
    journal.seal("layer-0", dict(curve=store.finish(set(tensors), lengths, curve.variants, "panel")))
    journal.close()
    for name in ("A", "AB", "ABC", "AD", "ABDE"):
        selected = torch.cat([indices[key] for key in name])
        direct, *_ = routed_layer(selected=selected)
        offline = CurveVariant(store, name).receipts("layer-0", math, spec)
        for actual, expected in zip(offline, direct.receipts(), strict=True):
            assert actual == {key: expected[key] for key in actual}
        shared_prior = calibrate.global_input_hessian(direct.inputs, contract=contract)
        prior_indices = calibrate.uniform_prior_indices(len(direct.inputs), calibrate.prior_samples(contract),
                                                        direct.inputs.device)
        for stage, parts in enumerate(spec.stages):
            reference = encode.capture_stage(
                direct, list(weights), weights, stage, parts, math=math, contract=contract,
                buffers=buffers, workspace=None,
                shared_prior=shared_prior if stage == 0 else None,
                prior_indices=prior_indices if stage > 0 else None)
            expected_prior_count = len(selected) if stage == 0 else min(len(selected), 96)
            for expert, expected in reference.items():
                module = math.name(expert, parts[0])
                raw, prior_info = results[module, name]
                restored = store.raw("layer-0", module, name)
                torch.testing.assert_close(restored, raw, rtol=0, atol=0)
                assert raw["count"] == expected["count"] and raw["identity_rows"] == expected["identity_rows"]
                assert raw["finalized"] is False
                assert prior_info == dict(
                    prior_count=expected_prior_count,
                    prior_weight_rows=min(64, expected_prior_count),
                    identity_rows=max(0, 64 - expected_prior_count))
                # K128 products can be reassociated across tranche boundaries.
                torch.testing.assert_close(raw["H"], expected["H"], rtol=2e-5, atol=1e-5)
                natural, gamma = direct.natural(expert)
                entries = [slices[module, key] for key in name]
                assert sum(count for _, count, _ in entries) == len(natural)
                assert torch.equal(torch.cat([rows for _, _, (rows, _) in entries]), selected[natural])
                assert torch.equal(torch.cat([g for _, _, (_, g) in entries]), gamma)
                for h, count, _ in entries:
                    if count == 0:
                        assert h.count_nonzero() == 0


def fit_layer(workers, codecs=None, commit=None):
    bank, math, tensors, spec, units = routed_layer()
    leases, order, reducer = Leases(tensors), [], bank.reducer()
    def default_commit(group, results):
        order.append((group, [expert for expert, _ in results]))
    encode.fit_groups(bank, spec, math, units, leases, codecs=(synthetic.Codec(),) if codecs is None else codecs,
                      contract=calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64),
                      workers=workers, commit=commit or default_commit, reducer=reducer, device="cpu")
    return reducer.finish(), order, leases


def test_expert_pool_commits_in_order_and_is_independent_of_worker_count():
    serial, order, leases = fit_layer(1)
    assert order == [(g, list(range(4 * g, 4 * g + 4))) for g in range(6)]
    assert leases.taken == [f"g{g}" for g in range(6)] and sorted(leases.released) == leases.taken
    for workers in (2, 4, 9):
        combined, parallel_order, _ = fit_layer(workers)
        assert parallel_order == order and torch.equal(combined, serial)


def test_the_routed_sum_is_the_source_experts():
    """Replay runs the source experts: the same sum for any codebooks, and with none at all."""
    reference, _, _ = fit_layer(2)
    for codecs in ((synthetic.Codec("other", -0.4),), synthetic.TRIPLE, ()):
        combined, _, _ = fit_layer(3, codecs=codecs)
        assert torch.equal(combined, reference)
    bank, math, tensors, spec, _ = routed_layer()
    expected = bank.combine(lambda expert, rows: [math.forward(bank.inputs[rows], math.weights(tensors, expert), None)]
                            if len(rows) else [])
    assert (reference - expected).abs().max() <= 1e-6 * expected.abs().max()


def test_each_expert_is_fit_once_per_codebook_from_one_hessian_per_stage():
    found = []

    def commit(group, results):
        for expert, (packed, metrics, _) in results:
            assert packed.keys() == metrics.keys() == {codec.name for codec in synthetic.TRIPLE}
            for codebook in packed:
                assert packed[codebook].keys() == {"up", "down"}
                found.append((codebook, expert, metrics[codebook]["down"]["count"]))
    fit_layer(2, codecs=synthetic.TRIPLE, commit=commit)
    by_expert = {}
    for codebook, expert, count in found:
        by_expert.setdefault(expert, set()).add(count)
    assert len(found) == 3 * synthetic.EXPERTS and all(len(counts) == 1 for counts in by_expert.values())


def test_fork_codec_encode_many_is_encode_in_order(monkeypatch):
    calls = stub_fork(monkeypatch)
    codec = encode.ForkCodec("mul1")
    g = torch.Generator().manual_seed(3)
    items = [(torch.randn(16, 32, generator=g), raw_hessian(32, seed)) for seed in range(3)]
    many = codec.encode_many(items, 4, "cpu")
    assert calls[0] == ("many", 3, encode.EXPERT_BATCH, ("rotation", None))
    for (weight, raw), (packed, record) in zip(items, many, strict=True):
        alone, alone_record = codec.encode(weight, raw, 4, "cpu")
        assert packed.keys() == alone.keys() and all(same_bits(packed[key], alone[key]) for key in packed)
        assert record == alone_record


def test_a_group_is_encoded_stage_by_stage_like_one_expert_at_a_time():
    """Each target encodes each stage of the whole group in one call; the bytes and records are those of
    encoding every projection on its own, expert by expert."""
    class Recording(synthetic.Codec):
        def __init__(self, name, offset):
            super().__init__(name, offset)
            self.batches = []

        def encode_many(self, items, bits, device, *, names=None):
            self.batches.append((bits, [tuple(weight.shape) for weight, _ in items]))
            return super().encode_many(items, bits, device, names=names)

    bank, math, tensors, spec, _ = routed_layer()
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)
    experts = list(range(synthetic.GROUP))
    weights = {expert: math.weights(tensors, expert) for expert in experts}
    buffers, workspace = encode.GatherBuffers.allocate(spec, "cpu"), math.workspace("cpu")
    codecs = (Recording("alpha", 0.25), encode.ExpertTarget("beta-k6", Recording("beta", -0.2), bits=6))
    fitted = encode.fit_group(bank, experts, weights, spec=spec, math=math, codecs=codecs, contract=contract,
                              buffers=buffers, workspace=workspace, witness=True)
    assert [expert for expert, _ in fitted] == experts
    up, down = tuple(weights[0]["up"].shape), tuple(weights[0]["down"].shape)
    assert codecs[0].batches == [(spec.bits, [up] * len(experts)), (spec.bits, [down] * len(experts))]
    assert codecs[1].codec.batches == [(6, [up] * len(experts)), (6, [down] * len(experts))]
    for expert, (packed, metrics, witnesses) in fitted:
        alone = encode.fit_group(bank, [expert], {expert: weights[expert]}, spec=spec, math=math,
                                 codecs=(synthetic.Codec("alpha", 0.25),
                                         encode.ExpertTarget("beta-k6", synthetic.Codec("beta", -0.2), bits=6)),
                                 contract=contract, buffers=buffers, workspace=workspace, witness=True)[0][1]
        assert packed.keys() == alone[0].keys() == {"alpha", "beta-k6"}
        for target in packed:
            for part in ("up", "down"):
                assert all(same_bits(packed[target][part][key], alone[0][target][part][key])
                           for key in packed[target][part])
                assert metrics[target][part] == alone[1][target][part]
        assert witnesses == alone[2] and len(witnesses) == len(spec.stages)


class Traced(synthetic.Math):
    """Records every capture as (stage, expert); ``on_capture`` may act on it."""
    def __init__(self, log, on_capture=None):
        super().__init__(0)
        self.log, self.on_capture, self.current = log, on_capture, None

    def capture(self, stage, chunk, weights, gamma, workspace):
        expert = next(e for e, w in self.owners.items() if w is weights)
        if (stage, expert) != self.current:
            self.current = (stage, expert)
            self.log.append(("capture", stage, expert))
            if self.on_capture is not None:
                self.on_capture(stage, expert)
        return super().capture(stage, chunk, weights, gamma, workspace)


def traced_group(log, on_capture=None, stop=None, codecs=None):
    bank, math, tensors, spec, _ = routed_layer()
    math = Traced(log, on_capture)
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64)
    experts = list(range(synthetic.GROUP))
    weights = {expert: math.weights(tensors, expert) for expert in experts}
    math.owners = weights
    buffers, workspace = encode.GatherBuffers.allocate(spec, "cpu"), math.workspace("cpu")
    return encode.fit_group(bank, experts, weights, spec=spec, math=math, codecs=(synthetic.Codec(),) if codecs is None else codecs,
                            contract=contract, buffers=buffers, workspace=workspace, stop=stop), experts


def test_a_stage_is_encoded_and_released_before_the_next_is_captured():
    """At most one stage's Hessians are held: the group's stage-0 captures, its stage-0 encode, then stage 1."""
    log = []

    class Logged(synthetic.Codec):
        def encode_many(self, items, bits, device, *, names=None):
            log.append(("encode", tuple(items[0][0].shape)))
            return super().encode_many(items, bits, device, names=names)
    fitted, experts = traced_group(log, codecs=(Logged(),))
    assert fitted is not None
    up = (synthetic.INNER, synthetic.HIDDEN)
    down = (synthetic.HIDDEN, synthetic.INNER)
    assert log == ([("capture", 0, e) for e in experts] + [("encode", up)]
                   + [("capture", 1, e) for e in experts] + [("encode", down)])


def test_a_set_stop_ends_a_group_between_expert_captures():
    log, stop = [], threading.Event()
    fitted, experts = traced_group(log, on_capture=lambda stage, expert: expert == 1 and stop.set(), stop=stop)
    assert fitted is None and log == [("capture", 0, 0), ("capture", 0, 1)]
    stop.set()
    log.clear()
    assert traced_group(log, stop=stop)[0] is None and log == []


def test_a_group_with_no_targets_honours_a_set_stop():
    log, stop = [], threading.Event()
    assert traced_group(log, codecs=())[0] is not None
    stop.set()
    for codecs in ((), (synthetic.Codec(),)):
        assert traced_group(log, stop=stop, codecs=codecs)[0] is None
    assert log == []


@pytest.mark.parametrize("codecs", [(), (synthetic.Codec(),)], ids=["replay-only", "encode"])
def test_a_cancelled_pass_publishes_and_commits_nothing(codecs):
    """A stop set while the first group's weights are read (after its lease is taken): no group is
    published, committed or replayed, with or without codecs, and every lease taken is returned."""
    bank, math, tensors, spec, units = routed_layer()
    stop, commits = threading.Event(), []
    original = math.weights

    def weights(leased, expert):
        stop.set()
        return original(leased, expert)
    math.weights = weights
    leases, reducer = Leases(tensors), bank.reducer()
    encode.fit_groups(bank, spec, math, units, leases, codecs=codecs,
                      contract=calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10",
                                                         min_expert_rows=64),
                      workers=2, commit=lambda group, results: commits.append(group), reducer=reducer,
                      device="cpu", stop=stop)
    # A second slot may already hold the next lease when the stop is set; every lease taken is returned.
    assert commits == [] and leases.taken[0] == "g0" and sorted(leases.released) == sorted(leases.taken)


class Unstaged(Leases):
    """Only the first unit ever arrives: a take of any other blocks, as an unstaged unit does, until its
    cancel event is set."""
    def take(self, unit_id, *, cancel=None):
        if unit_id == "g0":
            return super().take(unit_id)
        self.waiting.set()
        while not cancel.is_set():
            time.sleep(0.005)
        return None


def test_stop_during_offline_prediction_cancels_remaining_loads_and_observation():
    _, math, tensors, spec, units = routed_layer()
    stop, leases = threading.Event(), Leases(tensors)
    loaded, seen, committed = [], [], []

    def stored(name, device):
        loaded.append(name)
        stop.set()

    observer = SimpleNamespace(take=lambda experts, stage: {}, seen=lambda *args, **kwargs: seen.append(args))
    encode.fit_groups(None, spec, math, units, leases, codecs=(), workers=1, device="cpu", contract=None,
                      reducer=None, commit=lambda index, results: committed.append(index), observer=observer,
                      stored=stored, receipts=[dict(natural_rows=0)] * spec.count, stop=stop)
    assert loaded == [math.name(0, "up")]
    assert not seen and not committed
    assert leases.taken == leases.released == [units[0].id]


def test_a_stop_set_while_the_dispatcher_waits_for_an_unstaged_unit_ends_the_pass():
    bank, math, tensors, spec, units = routed_layer()
    leases, stop, commits = Unstaged(tensors), threading.Event(), []
    leases.waiting = threading.Event()

    def commit(group, results):
        commits.append(group)
        assert leases.waiting.wait(10)          # the dispatcher is blocked on the next unit
        stop.set()
    thread = threading.Thread(target=lambda: encode.fit_groups(
        bank, spec, math, units, leases, codecs=(synthetic.Codec(),), workers=2, commit=commit,
        contract=calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64),
        reducer=bank.reducer(), device="cpu", stop=stop))
    started = time.monotonic()
    thread.start()
    thread.join(20)
    assert not thread.is_alive() and time.monotonic() - started < 20
    # g1 was waited on (``waiting``) but never arrived, so only g0 was taken, and it was returned.
    assert commits == [0] and leases.taken == ["g0"] and leases.released == ["g0"]


def test_the_next_group_is_captured_while_the_last_stage_of_a_group_encodes(monkeypatch):
    """One slot: group 1's first capture starts while group 0's last stage is still encoding."""
    overlapped, group_one = [], threading.Event()

    class Waiting(synthetic.Codec):
        def encode_many(self, items, bits, device, *, names=None):
            if items[0][0].shape[0] == synthetic.HIDDEN and not overlapped:     # group 0, down stage
                overlapped.append(group_one.wait(timeout=30))
            return super().encode_many(items, bits, device, names=names)
    capture_stage = encode.capture_stage

    def tracked(bank, experts, weights, stage, parts, **kw):
        if experts[0] == synthetic.GROUP:
            group_one.set()
        return capture_stage(bank, experts, weights, stage, parts, **kw)
    monkeypatch.setattr(encode, "capture_stage", tracked)
    bank, math, tensors, spec, units = routed_layer()
    order = []
    encode.fit_groups(bank, spec, math, units, Leases(tensors), codecs=(Waiting(),),
                      contract=calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10",
                                                         min_expert_rows=64),
                      workers=1, commit=lambda group, results: order.append(group), reducer=bank.reducer(),
                      device="cpu")
    assert overlapped == [True] and order == list(range(len(units)))


@pytest.mark.parametrize("workers", [1, 2])
def test_dispatched_groups_awaiting_replay_are_bounded_by_two_per_worker(workers):
    """Slots free as soon as a group's encodes are queued, so while the ordered replay is held
    on group 0 the dispatcher stops at the window of two groups per worker; it then finishes."""
    seen = []

    def commit(group, results):
        if group == 0:
            time.sleep(1.0)                     # every free slot keeps dispatching meanwhile
            seen.append(len(leases.taken))
    bank, math, tensors, spec, units = routed_layer()
    leases = Leases(tensors)
    encode.fit_groups(bank, spec, math, units, leases, codecs=(synthetic.Codec(),), workers=workers,
                      contract=calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10",
                                                         min_expert_rows=64),
                      commit=commit, reducer=bank.reducer(), device="cpu")
    assert seen == [2 * workers] and leases.taken == [unit.id for unit in units]


def test_expert_pool_surfaces_worker_and_commit_errors_and_releases_leases():
    class Broken(synthetic.Codec):
        def encode(self, weight, raw, bits, device, *, name=None):
            if raw["count"] and weight.shape[0] == synthetic.HIDDEN and threading.current_thread().name == "mcq-slot-encode-1":
                raise RuntimeError("encoder failed")
            return super().encode(weight, raw, bits, device)
    with pytest.raises(RuntimeError, match="encoder failed"):
        fit_layer(2, codecs=(Broken(),))

    def commit(group, results):
        if group == 2:
            raise OSError("disk full")
    with pytest.raises(OSError, match="disk full"):
        fit_layer(3, commit=commit)
    bank, math, tensors, spec, units = routed_layer()
    with pytest.raises(ValueError, match="different number of expert groups"):
        encode.fit_groups(bank, spec, math, units[:-1], Leases(tensors), codecs=(synthetic.Codec(),), contract=None,
                          workers=1, commit=None, reducer=None, device="cpu")


class LateAccumulator:
    """The fused accumulator's ``defer_status`` on the host: a bad chunk shows at the snapshot."""

    def __init__(self, width, device, *, defer_status):
        assert defer_status
        self.inner, self.error = calibrate._k128(width, device), None

    def add(self, rows):
        try:
            if self.error is None:
                self.inner.add(rows)
        except ValueError as error:
            self.error = error

    def snapshot(self):
        if self.error is not None:
            raise self.error
        return self.inner.snapshot()

    count = property(lambda self: 10000 if self.error is not None else self.inner.count)


@pytest.mark.parametrize("codecs", [(), (synthetic.Codec(),)])
def test_a_bad_chunk_in_the_middle_names_its_matrix_and_nothing_of_its_hessian_is_used(codecs):
    bank, math, tensors, spec, units = routed_layer()
    seen, committed, chunks, capture = [], [], [], math.capture

    def broken(stage, chunk, weights, gamma, workspace):
        rows = capture(stage, chunk, weights, gamma, workspace)
        if stage == 1 and torch.equal(weights["up"], tensors[math.name(5, "up")][0]):
            chunks.append(len(rows))
            if len(chunks) == 2:
                rows = torch.full_like(rows, float("nan"))
        return rows
    math.capture = broken
    observer = SimpleNamespace(take=lambda experts, stage: {}, seen=lambda expert, stage, *_, **__: seen.append((expert, stage)))
    with pytest.raises(ValueError, match=f"the Hessian of {math.name(5, 'down')}: nonfinite"):
        encode.fit_groups(bank, replace(spec, chunk_rows=16), math, units, Leases(tensors), codecs=codecs,
                          contract=SimpleNamespace(accumulator=LateAccumulator, min_expert_rows=64), workers=1,
                          commit=lambda group, results: committed.append(group), reducer=None, device="cpu", observer=observer)
    assert len(chunks) > 2                                                  # the fault was not in the last chunk
    assert (5, 0) in seen and (4, 1) not in seen and (5, 1) not in seen and committed in ([], [0])


def test_a_failed_drafter_source_write_releases_the_lease_before_dispatch():
    bank, math, tensors, spec, units = routed_layer()
    units[0].keep_original = True
    leases = Leases(tensors)

    def failed_write(lease):
        assert not leases.released
        raise OSError("original shard full")

    with pytest.raises(OSError, match="original shard full"):
        encode.fit_groups(bank, spec, math, units, leases, codecs=(), contract=None,
                          workers=2, commit=None, reducer=None, device="cpu", original=failed_write)
    assert leases.taken == leases.released == [units[0].id]


def test_a_failed_group_releases_its_lease_behind_the_queued_h2d_copies(monkeypatch):
    """Copies queued before the failure may still read the buffer: the release carries their event."""
    bank, math, tensors, spec, units = routed_layer()
    events = []
    monkeypatch.setattr(calibrate, "h2d_event", lambda device: events.append(object()) or events[-1])
    original = math.weights

    def weights(leased, expert):
        if expert == 1:                       # expert 0 of group 0 is already queued for the device
            raise RuntimeError("bad expert tensor")
        return original(leased, expert)
    math.weights = weights
    leases = Leases(tensors)
    with pytest.raises(RuntimeError, match="bad expert tensor"):
        encode.fit_groups(bank, spec, math, units, leases, codecs=(synthetic.Codec(),), workers=1,
                          contract=calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10",
                                                             min_expert_rows=64),
                          commit=lambda group, results: None, reducer=bank.reducer(), device="cpu")
    # A group dispatched before the failure was seen may also be taken; every lease is returned once.
    assert leases.released[0] == "g0" and sorted(leases.released) == leases.taken
    assert leases.events["g0"] is events[0] and all(leases.events[unit] in events for unit in leases.released)


def test_group_bytes_accounts_for_smooth_global_prior_peak(monkeypatch):
    """group_bytes budgets shared stage-0 H_all, per-worker stage-1 A_down snapshot, strided prior
    indices, GatherBuffers.ones, and bounded tiled FP64 blend scratch; capture_stage matches the
    exact smooth Bayesian shrinkage formula without mutating shared H_all; fit_groups frees H_all
    as soon as the last group finishes stage 0."""
    import gc
    import weakref

    for width, inter, workers, group_size, chunk_rows in (
        (4096, 2048, 4, 16, 2048),
        (4096, 1280, 2, 16, 2048),
        (2048, 512, 1, 16, 2048),
        (1024, 2048, 2, 8, 512),
        (4096, 2048, 1, 1, 2048),
        (2048, 2048, 2, 16, 2048),
    ):
        owners = encode.group_bytes(width, inter, workers=workers, group_size=group_size, chunk_rows=chunk_rows)
        stage_w = max(width, inter)
        exact_live = (width * width + workers * (group_size * (width * width + inter * inter) + inter * inter)) * 4
        expected_hessians = max(workers * (2 * group_size * stage_w * stage_w + inter * inter) * 4, exact_live)
        assert owners["hessians"] == expected_hessians
        assert owners["hessians"] >= exact_live
        row_bytes = width * (4 + 2 + 2 + 2) + inter * (4 + 2 + 2 + 4) + 4
        base_workspace = (workers + 1) * chunk_rows * row_bytes + workers * encode.batch_bytes(width, inter, 16)
        assert owners["workspace"] == (
            base_workspace + workers * calibrate.hessian_blend_scratch_bytes(stage_w) + calibrate.PRIOR_SAMPLES * 8)

    # Verify capture_stage smooth global prior parity on BOTH stage 0 and stage 1 (both N <= cap and N > cap).
    bank, math, tensors, spec, units = routed_layer()
    for prior_cap in (32_768, 96):
        contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10",
                                             min_expert_rows=64, expert_prior_samples=prior_cap)
        experts = list(range(spec.count))
        weights = {expert: math.weights(tensors, expert) for expert in experts}
        buffers, workspace = encode.GatherBuffers.allocate(spec, "cpu"), math.workspace("cpu")
        assert buffers.ones.shape == (spec.chunk_rows,) and torch.equal(buffers.ones, torch.ones(spec.chunk_rows))
        h_all, n_all = calibrate.global_input_hessian(bank.inputs, contract=contract)
        h_all_snap = h_all.clone()
        prior_indices = calibrate.uniform_prior_indices(len(bank.inputs), prior_cap, bank.inputs.device)

        stage0 = encode.capture_stage(bank, experts, weights, 0, spec.stages[0],
                                      math=math, contract=contract, buffers=buffers, workspace=workspace,
                                      shared_prior=(h_all, n_all))
        assert same_bits(h_all, h_all_snap)
        stage1 = encode.capture_stage(bank, experts, weights, 1, spec.stages[1],
                                      math=math, contract=contract, buffers=buffers, workspace=workspace,
                                      prior_indices=prior_indices)
        for expert in experts:
            assert stage0[expert]["H"].data_ptr() != h_all.data_ptr()
            nat_rows, nat_gamma = bank.natural(expert)
            w_nat = float(nat_gamma.sum(dtype=torch.float64).item()) if len(nat_rows) else 0.0
            h_nat0 = encode.expert_sum(bank, nat_rows, nat_gamma, weights[expert], 0, spec.width,
                                       math=math, contract=contract, buffers=buffers, workspace=workspace).snapshot() if len(nat_rows) else None
            expected0 = calibrate.combine_expert_hessians(
                h_nat0, len(nat_rows), h_all, n_all, width=spec.width, device="cpu",
                prior_weight_rows=64, weighted=True, w_nat=w_nat, identity_rows=0)
            assert same_bits(stage0[expert]["H"], expected0["H"])
            assert stage0[expert]["count"] == expected0["count"] == len(nat_rows) + 64

            h_nat1 = encode.expert_sum(bank, nat_rows, nat_gamma, weights[expert], 1, math.intermediate,
                                       math=math, contract=contract, buffers=buffers, workspace=workspace).snapshot() if len(nat_rows) else None
            h_prior1 = encode.expert_sum(bank, prior_indices, None, weights[expert], 1, math.intermediate,
                                         math=math, contract=contract, buffers=buffers, workspace=workspace).snapshot()
            expected1 = calibrate.combine_expert_hessians(
                h_nat1, len(nat_rows), h_prior1, len(prior_indices), width=math.intermediate, device="cpu",
                prior_weight_rows=min(64, len(prior_indices)), weighted=True, w_nat=w_nat,
                identity_rows=max(0, 64 - len(prior_indices)))
            assert same_bits(stage1[expert]["H"], expected1["H"])
            assert stage1[expert]["count"] == expected1["count"] == len(nat_rows) + 64

    # Verify fit_groups computes H_all exactly once and releases it right after the last group finishes stage 0.
    refs, stage1_alive = [], []
    real_global = calibrate.global_input_hessian
    real_capture = encode.capture_stage

    def tracked_global(inputs, *, contract):
        h_all, count = real_global(inputs, contract=contract)
        refs.append(weakref.ref(h_all))
        return h_all, count

    def tracked_capture(b, exps, w, stage, parts, **kw):
        res = real_capture(b, exps, w, stage, parts, **kw)
        if stage == 1 and exps[-1] == spec.count - 1:
            gc.collect()
            stage1_alive.append(refs[0]() is not None)
        return res

    with monkeypatch.context() as patch:
        patch.setattr(calibrate, "global_input_hessian", tracked_global)
        patch.setattr(encode, "capture_stage", tracked_capture)
        encode.fit_groups(
            bank, spec, math, units, Leases(tensors), codecs=(synthetic.Codec(),),
            contract=calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10", min_expert_rows=64),
            workers=1, commit=lambda group, results: None, reducer=bank.reducer(), device="cpu")
    assert len(refs) == 1
    assert stage1_alive == [False]  # H_all was freed before the final group's stage 1 completed


@torch.inference_mode()
def test_panel_curve_v5_smooth_global_prior_stage0_and_stage1(tmp_path):
    """PanelCurve + CurveStore v5 store per-tranche stage-0 H_all, per-variant strided stage-1
    A_down, and linear weight_sum, mark ALL routed stages weighted=True, and match exact FP64
    linear-g smooth Bayesian shrinkage oracles across tiny (N < alpha) and subsampled
    (N > prior_samples) variants."""
    from mcq.curve import CurveStore, PanelCurve
    from mcq import journal as journaling

    lengths = dict(zip("ABC", (30, 80, 190)))
    bank, math, tensors, spec, _ = routed_layer(tranches=lengths)
    prior_cap = 96
    alpha = 64
    contract = calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10",
                                         min_expert_rows=alpha, expert_prior_samples=prior_cap)
    weights = {e: math.weights(tensors, e) for e in range(spec.count)}
    buffers = encode.GatherBuffers.allocate(spec, "cpu")
    records = [dict(tranche=name, tokens=n) for name, n in lengths.items()]

    store = CurveStore(tmp_path / "curve")
    journal = journaling.Journal(tmp_path / "journal", store.root, dict(test="curve-v5-prior"), store.files)
    store.resume(journal, contract)
    PanelCurve(records, store).experts("layer-0", bank, spec, math, contract, list(weights),
                                       weights, buffers, None)
    assert all(group["weighted"] is True for group in store.groups.values())
    assert all("weight_sum" in s and "weight_sq_sum" not in s
               for group in store.groups.values() for s in group["slices"].values())
    assert set(store.stage0_prior) == {"A", "B", "C"}
    journal.seal("layer-0", dict(curve=store.finish(set(tensors), lengths, ("A", "AB", "ABC"), "panel")))
    assert store.index("layer-0")["schema"] == "mcq-panel-curve-v5"

    slices_idx = dict(zip("ABC", torch.arange(300).split([30, 80, 190])))
    for variant_name in ("A", "AB", "ABC"):
        selected = torch.cat([slices_idx[t] for t in variant_name])
        n_total = len(selected)
        direct, *_ = routed_layer(selected=selected)
        x_all = direct.inputs.double()
        h_all_f64 = x_all.T @ x_all
        p_idx = calibrate.uniform_prior_indices(n_total, prior_cap, torch.device("cpu"))
        p_count1 = len(p_idx)
        pw0, id0 = min(alpha, n_total), max(0, alpha - n_total)
        pw1, id1 = min(alpha, p_count1), max(0, alpha - p_count1)

        for e in range(spec.count):
            nat_rows, nat_gamma = direct.natural(e)
            n = len(nat_rows)
            w_nat = float(nat_gamma.sum(dtype=torch.float64).item()) if n else 0.0
            x_nat = direct.inputs[nat_rows].double()

            # Stage 0 FP64 linear-g smooth Bayesian shrinkage oracle:
            mod0 = math.name(e, spec.stages[0][0])
            restored0 = store.raw("layer-0", mod0, variant_name)
            assert restored0["count"] == n + alpha and restored0["identity_rows"] == id0
            h_nat0 = (x_nat.T * nat_gamma.double()) @ x_nat if n else None
            if n == 0:
                oracle0 = (float(pw0) / n_total) * h_all_f64 + id0 * torch.eye(spec.width, dtype=torch.float64)
            else:
                oracle0 = (h_nat0 + (w_nat / n) * (float(pw0) / n_total) * h_all_f64
                           + (w_nat / n) * id0 * torch.eye(spec.width, dtype=torch.float64))
            torch.testing.assert_close(restored0["H"].double(), oracle0, rtol=2e-5, atol=2e-5)

            # Stage 1 FP64 linear-g strided A_down smooth Bayesian shrinkage oracle:
            mod1 = math.name(e, spec.stages[1][0])
            restored1 = store.raw("layer-0", mod1, variant_name)
            assert restored1["count"] == n + alpha and restored1["identity_rows"] == id1
            w_up = weights[e]["up"]
            a_nat = torch.relu(direct.inputs[nat_rows].to(torch.bfloat16) @ w_up.T).float().double() if n else None
            a_prior = torch.relu(direct.inputs[p_idx].to(torch.bfloat16) @ w_up.T).float().double()
            h_nat1 = (a_nat.T * nat_gamma.double()) @ a_nat if n else None
            h_prior1 = a_prior.T @ a_prior
            if n == 0:
                oracle1 = (float(pw1) / p_count1) * h_prior1 + id1 * torch.eye(math.intermediate, dtype=torch.float64)
            else:
                oracle1 = (h_nat1 + (w_nat / n) * (float(pw1) / p_count1) * h_prior1
                           + (w_nat / n) * id1 * torch.eye(math.intermediate, dtype=torch.float64))
            torch.testing.assert_close(restored1["H"].double(), oracle1, rtol=2e-5, atol=2e-5)
    journal.close()
