"""Native Ergo router/activation operator duel using the official checkpoint and fidelity token rows."""
import ctypes
import hashlib
import json
import os
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def native_inputs():
    snapshot = os.environ.get("ERGO_MXFP4_SNAPSHOT")
    panel = os.environ.get("ERGO_WINDOWS")
    dso = os.environ.get("ERGO_NATIVE_LIBRARY")
    if not all((snapshot, panel, dso)):
        pytest.skip("set ERGO_MXFP4_SNAPSHOT, ERGO_WINDOWS and ERGO_NATIVE_LIBRARY for the device duel")
    import torch
    from safetensors import safe_open
    from transformers.models.ergo import configuration_ergo, modeling_ergo as vendor

    assert hashlib.sha256(Path(vendor.__file__).read_bytes()).hexdigest() == (
        "66b912cc4ecb335f084195253c9a402552aa177e2eb42ba7510ebce67d92e9d3")
    panel_bytes = Path(panel).read_bytes()
    assert hashlib.sha256(panel_bytes).hexdigest() == "9c77ff969b48c77730bcacb8e48aa4dc00ccf9423961b8ffa9b1d426fea1ef88"

    snapshot = Path(snapshot)
    index = json.loads((snapshot / "model.safetensors.index.json").read_bytes())["weight_map"]
    config = configuration_ergo.ErgoConfig.from_dict(json.loads((snapshot / "config.json").read_bytes()))
    tokens = next(w["tokens"][:65] for w in json.loads(panel_bytes)["windows"] if len(w["tokens"]) >= 65)

    def read(key):
        with safe_open(str(snapshot / index[key]), "pt", device="cpu") as f:
            return f.get_tensor(key).cuda()

    with safe_open(str(snapshot / index["tok_embeddings.weight"]), "pt", device="cpu") as f:
        emb = f.get_slice("tok_embeddings.weight")
        x = torch.stack([emb[token] for token in tokens]).cuda().bfloat16()
    gate = read("layers.1.feed_forward.gate_kernel")
    bias = read("layers.1.feed_forward.router_bias")
    shared = read("layers.1.feed_forward.shared_up_proj")
    with torch.device("meta"):
        reference = vendor.ErgoTopkRouter(config)
    reference.linear.weight = torch.nn.Parameter(gate.T.contiguous(), requires_grad=False)
    reference.e_score_correction_bias = bias
    with torch.inference_mode():
        logits, weights, ids = reference(x)
        up = x @ shared
        activation = vendor.ACT2FN["relu2"](up)

    lib = ctypes.CDLL(str(Path(dso).resolve()))
    ptr = ctypes.c_void_p
    router = lib.cuteafd_ergo_router_select
    router.argtypes = [ptr, ptr, ptr, ptr, ctypes.c_int32, ptr]
    router.restype = ctypes.c_int32
    relu = lib.cuteafd_cuda_relu_squared_bf16_inplace_async
    relu.argtypes = [ptr, ctypes.c_size_t, ptr]
    relu.restype = ctypes.c_int32
    # Keep the DSO, inputs and producing stream alive through all device runs.
    return torch, lib, router, relu, logits, bias, ids, weights, up, activation


def test_ergo_vendor_router_slots_and_activation(native_inputs):
    torch, _lib, router, relu, logits, bias, ids, weights, up, activation = native_inputs
    stream = torch.cuda.current_stream().cuda_stream
    # Reuse identical vendor logits over packing boundaries to isolate the selector.
    for rows in (1, 8, 16, 17, 64, 65):
        work = logits[:rows].clone()
        actual_ids = torch.empty_like(ids[:rows], dtype=torch.int32)
        actual_weights = torch.empty_like(weights[:rows])
        assert router(work.data_ptr(), bias.data_ptr(), actual_ids.data_ptr(), actual_weights.data_ptr(),
                      rows, stream) == 0
        actual_up = up[:rows].clone()
        assert relu(actual_up.data_ptr(), actual_up.numel(), stream) == 0
        assert torch.equal(actual_ids.long(), ids[:rows])
        assert torch.equal(actual_weights, weights[:rows])
        assert torch.equal(actual_up, activation[:rows])
