"""The exact fused chunk KDA: bit for bit the previous path (the fork's 4-head bounded vendor KDA)."""
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mcq import kda
from mcq.fork import fork_module


def inputs(length, heads, device, seed=0):
    generator = torch.Generator(device=device).manual_seed(seed)
    shape = (1, length, heads, kda.DIM)
    q, k, v = (torch.randn(shape, generator=generator, device=device).to(torch.bfloat16) for _ in range(3))
    g = -torch.nn.functional.softplus(torch.randn(shape, generator=generator, device=device)) * 0.5
    beta = torch.rand((1, length, heads), generator=generator, device=device).to(torch.bfloat16)
    return q, k, v, g, beta


def previous():
    return fork_module("utils.glm5_flash_core").bounded_kda(kda._vendor()[1])


def test_the_host_runs_the_previous_path():
    assert not kda.trusted("cpu")
    args = inputs(70, 4, "cpu")
    expected, _ = previous()(*args, use_qk_l2norm_in_kernel=True)
    actual, _ = kda.chunk_kda(*args, use_qk_l2norm_in_kernel=True)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("length", [1, 63, 64, 65, 200])
def test_the_fused_sums_give_the_previous_bits_on_the_device(length):
    assert kda.trusted("cuda")
    args = inputs(length, 8, "cuda", seed=length)
    with torch.inference_mode():
        expected, _ = previous()(*args, use_qk_l2norm_in_kernel=True)
        actual, _ = kda.chunk_kda(*args, use_qk_l2norm_in_kernel=True)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_install_keeps_the_fork_from_wrapping_it_again():
    from transformers.models.glm5_next import modeling_glm5_next as native
    saved = native.chunk_kimi_delta_attention
    try:
        kda.install()
        installed = native.chunk_kimi_delta_attention
        fork_module("utils.glm5_flash_core").install_bounded_kda()
        assert native.chunk_kimi_delta_attention is installed and installed._mcq_kda_original is kda._vendor()[1]
    finally:
        native.chunk_kimi_delta_attention = saved
