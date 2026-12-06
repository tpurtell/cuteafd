"""Admission against the pinned EXL3 fork, without allocating weights or using CUDA."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ergo import production_core as core


GIB = 1 << 30
CUDA = torch.device("cuda:0")
CPU = torch.device("cpu")
HEAD = (262144, 8192)
WIDTHS = (8, 6)


@pytest.fixture
def fork():
    modules = "exllamav3.modules.quant.exl3_lib."
    quant = core.numerical.fork_module(modules + "quantize")
    host = core.numerical.fork_module(modules + "host_memory")
    root = Path(__file__).resolve().parents[2] / "third_party/gptqmodel"
    for module in (quant, host):
        assert Path(module.__file__).resolve().is_relative_to(root.resolve())
    return quant, host


def matrix(shape=HEAD, device=CUDA):
    return SimpleNamespace(shape=shape, device=device)


def head_scratch(quant, cpu_hessian=False):
    return quant.exl3_cpu_offload_scratch_bytes(
        HEAD[1], HEAD[0], single_use=True, cpu_hessian=cpu_hessian, return_weight_q=False)


def budget(monkeypatch, host, *, ram, vram):
    # Only the OS observations are replaced. Production fork estimates,
    # reservations, and the dispatcher's geometry/format math all execute.
    monkeypatch.setattr(host._POOL, "headroom", lambda: ram)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (vram, 96*GIB))


def test_pinned_fork_host_api(fork):
    quant, host = fork
    # The production non-returning path releases weight_q before diagnostics.
    assert head_scratch(quant) == 28*GIB + (32 << 20) + (256 << 20)
    assert quant.exl3_cpu_offload_scratch_bytes(8192, 10240, single_use=True) == 0
    assert host.exl3_host_fits(0)


def test_tight_host_admission_preserves_serial_encoder_inputs(fork, monkeypatch):
    quant, host = fork
    budget(monkeypatch, host, ram=2*head_scratch(quant)-1, vram=96*GIB)
    monkeypatch.setattr(core, "_warmup_exl3_caches", lambda _: pytest.fail("entered dual-stream path"))
    calls = []
    sentinel = object()
    def encode(*args):
        calls.append(args)
        return sentinel
    monkeypatch.setattr(core, "encode", encode)
    args = ("output", matrix(), object(), WIDTHS, CUDA, [])
    assert core.encode_dual_width(*args) is sentinel
    assert calls == [args]


@pytest.mark.parametrize(("vram", "parallel"), [(16*GIB, False), (36*GIB-1, False), (36*GIB, True)])
def test_head_requires_both_streams_device_workspaces(fork, monkeypatch, vram, parallel):
    _, host = fork
    budget(monkeypatch, host, ram=78*GIB, vram=vram)
    assert core._fit_widths("output", matrix(), WIDTHS, CUDA) is parallel


def test_retained_first_width_can_rule_out_serial_completion(fork, monkeypatch):
    quant, host = fork
    k8 = 2*GIB + 2*(8192+262144) + 4  # trellis, both scales and MUL1 marker
    budget(monkeypatch, host, ram=head_scratch(quant) + k8 - 1, vram=32*GIB)
    with pytest.raises(MemoryError, match="output K6.*earlier packed widths"):
        core._fit_widths("output", matrix(), WIDTHS, CUDA)


def test_cpu_target_preflights_transpose_raw_hessian_and_stored_padding(fork, monkeypatch):
    quant, host = fork
    one = head_scratch(quant, cpu_hessian=True) + 8*GIB + (256 << 20)
    budget(monkeypatch, host, ram=one-1, vram=0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: pytest.fail("CPU queried CUDA"))
    monkeypatch.setattr(core, "encode", lambda *args: pytest.fail("started unaffordable fit"))
    with pytest.raises(MemoryError, match=f"output K8: EXL3 serial fit requires {one}"):
        core.encode_dual_width("output", matrix((262143, 8192), CPU), object(), WIDTHS, CPU, [])


def test_device_resident_fit_preserves_16_gib_minimum_without_host_probe(fork, monkeypatch):
    _, host = fork
    monkeypatch.setattr(host._POOL, "headroom", lambda: pytest.fail("unexpected host probe"))
    for free, parallel in [(16*GIB - 1, False), (16*GIB, True)]:
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (free, 96*GIB))
        assert core._fit_widths("projection", matrix((10240, 8192)), WIDTHS, CUDA) is parallel
