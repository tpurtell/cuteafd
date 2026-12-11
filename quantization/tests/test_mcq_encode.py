"""Encoding: the codebook-generic fork codec, parity with the GLM Flash MUL1 encode, widths and the expert pool."""
import math
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcq import calibrate, encode, fork
import mcq_synthetic as synthetic

MARKERS = {"mcg": None, "mul1": (".mul1", 0x83DCD12D), "fitq": (".fitq", 6)}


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

    def quantize_projection(weight, raw, *, bits, seed, sigma, device, codebook):
        calls.append((bits, seed, sigma, device, codebook, id(raw)))
        packed = dict(trellis=(weight.float() * bits).to(torch.int16), svh=raw["H"].diagonal().to(torch.float16))
        if codebook == "fitq":
            packed["fitq_srow"] = weight.float().abs().amax(dim=1).to(torch.float16)
        return packed, {"hessian_weighted_relative_error": (errors or {}).get(bits, 1e-5)}, {"rows": raw["count"]}

    def reconstruct_core_projection(packed, shape, *, device, dtype, codebook):
        return (packed["trellis"].float() / 8).to(dtype).reshape(shape)

    modules = {"utils.glm5_core": SimpleNamespace(quantize_projection=quantize_projection),
               "utils.kimi_k3_core_format": SimpleNamespace(reconstruct_core_projection=reconstruct_core_projection)}
    monkeypatch.setattr(fork, "fork_module", lambda name: modules[name])
    monkeypatch.setattr(fork, "codebook", lambda name: SimpleNamespace(
        name=name, supports=lambda bits: bits in (4, 6, 8), code=lambda bits: f"{name}_t{bits}",
        marker=lambda bits: MARKERS[name]))
    return calls


def legacy_mul1_encode(name, weight, raw, widths, evaluate=None):
    """The GLM Flash MUL1 encode (glm5_flash/mul1_mc/numerics.py at f7d709ce88) over the installed fork.

    Each width calls the fork with seed 787 and sigma 0.025; the first width's serialized
    reconstruction is the causal one; records carry the MUL1 multiplier and the bar of each width.
    """
    bars = {8: 1e-4, 6: 1e-3, 4: 1e-2}
    quantize = fork.fork_module("utils.glm5_core").quantize_projection
    reconstruct = fork.fork_module("utils.kimi_k3_core_format").reconstruct_core_projection
    packed_by_width, records, causal = {}, {}, None
    for width in widths:
        packed, metrics, evidence = quantize(weight, raw, bits=width, seed=787, sigma=.025, device="cpu",
                                             codebook="mul1")
        size = sum(value.numel() * value.element_size() for value in packed.values())
        record = dict(evidence | metrics, module=name, bits=width, side=1, codebook="mul1", multiplier=0x83DCD12D,
                      effective_bits_per_weight=8 * size / weight.numel())
        restored = reconstruct(packed, weight.shape, device="cpu", dtype=torch.bfloat16, codebook="mul1")
        if width == widths[0]:
            causal = restored
        if evaluate is not None:
            heldout = float(evaluate(width, restored))
            assert math.isfinite(heldout)
            record.update(heldout_nmse=heldout, heldout_bar=bars[width])
        packed_by_width[width], records[width] = packed, record
    return SimpleNamespace(packed=packed_by_width, metrics=records, reconstruction=causal)


@pytest.mark.parametrize("name", ["mcg", "mul1", "fitq"])
def test_fork_codec_is_generic_over_registered_codebooks(monkeypatch, name):
    calls = stub_fork(monkeypatch)
    codec = encode.ForkCodec(name)
    weight = torch.randn(8, 128, generator=torch.Generator().manual_seed(2)).to(torch.bfloat16)
    raw = raw_hessian(128)
    result = encode.encode_core("m", weight, raw, "cpu", codec=codec)
    assert [call[:5] for call in calls] == [(8, 787, .025, "cpu", name), (6, 787, .025, "cpu", name)]
    assert calls[0][5] == calls[1][5] == id(raw)                     # both widths from one Hessian
    assert ("fitq_srow" in result.packed[8]) == (name == "fitq")     # extra tensors pass through untouched
    record = result.metrics[6]
    assert (record["codebook"], record["code"], record["bits"], record["module"]) == (name, f"{name}_t6", 6, "m")
    assert record.get("marker") == (None if MARKERS[name] is None else {MARKERS[name][0][1:]: MARKERS[name][1]})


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
    evaluate = lambda bits, restored: 1e-5
    # Exact on any host: both sides call the same stub fork on the same tensors in this runtime, so this
    # checks the wrapping (seed, sigma, widths, serialization, records), not FP arithmetic across hosts.
    ours = encode.encode_core("m", weight, raw, "cpu", codec=codec, evaluate=evaluate)
    theirs = legacy_mul1_encode("m", weight, raw, (8, 6), evaluate)
    assert same_bits(ours.reconstruction, theirs.reconstruction)
    for bits in (8, 6):
        assert ours.packed[bits].keys() == theirs.packed[bits].keys()
        assert all(same_bits(ours.packed[bits][k], theirs.packed[bits][k]) for k in ours.packed[bits])
        shared = theirs.metrics[bits].keys() - {"multiplier"}
        assert {k: ours.metrics[bits][k] for k in shared} == {k: theirs.metrics[bits][k] for k in shared}
        assert ours.metrics[bits]["marker"] == dict(mul1=theirs.metrics[bits]["multiplier"])
    raw4 = calibrate.raw_hessian(SimpleNamespace(count=200, snapshot=lambda: raw["H"].clone()), 824)
    mine = encode.encode_expert("e", weight, raw4, "cpu", codec=codec)
    old = legacy_mul1_encode("e", weight, raw4, (4,))
    assert same_bits(mine.packed[4]["trellis"], old.packed[4]["trellis"])
    assert same_bits(mine.reconstruction, old.reconstruction)


def test_contract_bars_are_enforced(monkeypatch):
    stub_fork(monkeypatch, errors={6: 2e-3})
    codec = encode.ForkCodec("mul1")
    weight = torch.randn(4, 128, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    raw = raw_hessian(128)
    with pytest.raises(ValueError, match="K6 training error"):
        encode.encode_core("m", weight, raw, "cpu", codec=codec)
    stub_fork(monkeypatch)
    with pytest.raises(ValueError, match="heldout NMSE"):
        encode.encode_core("m", weight, raw, "cpu", codec=codec, evaluate=lambda bits, restored: 5e-4)
    with pytest.raises(ValueError, match="recovery rows"):
        encode.encode_core("m", weight, dict(raw, identity_rows=1), "cpu", codec=codec)
    with pytest.raises(ValueError, match="at least 1024"):
        encode.encode_expert("e", weight, raw, "cpu", codec=codec)
    with pytest.raises(ValueError, match="does not support"):
        encode.encode_core("m", weight, raw, "cpu", codec=codec, widths=(5,))


def test_two_width_streams_are_bit_exact_with_serial():
    codec = synthetic.Codec()
    weight = (torch.randn(24, 32, generator=torch.Generator().manual_seed(6)) / 5).to(torch.bfloat16)
    raw = raw_hessian(32)
    serial = encode.encode_core("m", weight, raw, "cpu", codec=codec, parallel=False)
    threads = set()
    original = codec.encode
    codec.encode = lambda *a: (threads.add(threading.current_thread().name), original(*a))[1]
    parallel = encode.encode_core("m", weight, raw, "cpu", codec=codec, parallel=True)
    assert threads == {"mcq-slot-0", "mcq-slot-1"}
    assert torch.equal(serial.reconstruction, parallel.reconstruction)
    for bits in (8, 6):
        assert all(torch.equal(serial.packed[bits][k], parallel.packed[bits][k]) for k in serial.packed[bits])


class Leases:
    """A prefetcher stand-in that records what was taken and released."""
    def __init__(self, tensors):
        self.tensors, self.taken, self.released, self.events = tensors, [], [], {}

    def take(self, unit_id):
        self.taken.append(unit_id)
        return SimpleNamespace(tensors=self.tensors, release=lambda after=None: (
            self.released.append(unit_id), self.events.__setitem__(unit_id, after)))

    events = None


def routed_layer():
    g = torch.Generator().manual_seed(8)
    hidden = torch.randn(300, synthetic.HIDDEN, generator=g)
    scores = torch.sigmoid(torch.randn(300, synthetic.EXPERTS, generator=g))
    ids = scores.topk(synthetic.TOP_K, dim=1, sorted=False).indices
    gamma = scores.gather(1, ids)
    near, near_gamma = calibrate.candidate_routes(scores, scores, ids, norm_topk_prob=False, scale=1.0)
    bank = calibrate.ExpertBank([(hidden, ids, gamma, near, near_gamma)], tokens=300, width=synthetic.HIDDEN,
                                experts=synthetic.EXPERTS, top_k=synthetic.TOP_K, device="cpu", minimum=64)
    math = synthetic.Math(0)
    tensors = {}
    for expert in range(synthetic.EXPERTS):
        tensors[math.name(expert, "up")] = (torch.randn(1, synthetic.INNER, synthetic.HIDDEN, generator=g) / 5).to(torch.bfloat16)
        tensors[math.name(expert, "down")] = (torch.randn(1, synthetic.HIDDEN, synthetic.INNER, generator=g) / 5).to(torch.bfloat16)
    spec = calibrate.ExpertSpec(count=synthetic.EXPERTS, top_k=synthetic.TOP_K, width=synthetic.HIDDEN,
                                group_size=synthetic.GROUP, stages=(("up",), ("down",)), chunk_rows=48)
    units = [SimpleNamespace(id=f"g{index}") for index in range(synthetic.EXPERTS // synthetic.GROUP)]
    return bank, math, tensors, spec, units


def fit_layer(workers, codec=None, commit=None):
    bank, math, tensors, spec, units = routed_layer()
    leases, order, reducer = Leases(tensors), [], bank.reducer()
    def default_commit(group, results):
        order.append((group, [expert for expert, _ in results]))
        return {}
    encode.fit_groups(bank, spec, math, units, leases, codec=codec or synthetic.Codec(),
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


def test_expert_pool_surfaces_worker_and_commit_errors_and_releases_leases():
    class Broken(synthetic.Codec):
        def encode(self, weight, raw, bits, device):
            if raw["count"] and weight.shape[0] == synthetic.HIDDEN and threading.current_thread().name == "mcq-slot-1":
                raise RuntimeError("encoder failed")
            return super().encode(weight, raw, bits, device)
    with pytest.raises(RuntimeError, match="encoder failed"):
        fit_layer(2, codec=Broken())

    def commit(group, results):
        if group == 2:
            raise OSError("disk full")
        return {}
    with pytest.raises(OSError, match="disk full"):
        fit_layer(3, commit=commit)
    bank, math, tensors, spec, units = routed_layer()
    with pytest.raises(ValueError, match="different number of expert groups"):
        encode.fit_groups(bank, spec, math, units[:-1], Leases(tensors), codec=synthetic.Codec(), contract=None,
                          workers=1, commit=None, reducer=None, device="cpu")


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
        encode.fit_groups(bank, spec, math, units, leases, codec=synthetic.Codec(), workers=1,
                          contract=calibrate.NumericContract(covariance=calibrate.K128, host_class="gb10",
                                                             min_expert_rows=64),
                          commit=lambda group, results: {}, reducer=bank.reducer(), device="cpu")
    # A group dispatched before the failure was seen may also be taken; every lease is returned once.
    assert leases.released[0] == "g0" and sorted(leases.released) == leases.taken
    assert leases.events["g0"] is events[0] and all(leases.events[unit] in events for unit in leases.released)
