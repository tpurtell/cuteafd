"""Record a CPU layer-0 FFN control using LiquidAI's checkpoint and its ModelOpt producer."""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
from pathlib import Path

import torch
from safetensors import safe_open

TARGET = "cfe4b5eabe33e828256f760f72c0af600ceff0ad"
PRODUCER = "4c1f813828cb9dd07b0d842d60ba35e3946237dc"
CODE = "25239bba6323a7a8663c2c6b646be154c7b9882a33fcf8e6069dba8d452349f1"
CONFIG = "3acd4108c6165aba0f1296a9b79ffa877972676e92a3eaf65e06f7369162db82"
QUANTIZER = "e128fd62f0d0c4aa179e057b53a615bccf42f30f8ed9ef7c8f7e3dc84c5eb61e"


def sha(path):
    with Path(path).open("rb") as reader:
        return hashlib.file_digest(reader, "sha256").hexdigest()


def save(root, name, tensor):
    value = tensor.detach().cpu().contiguous().view(torch.uint8)
    path = root / name
    path.write_bytes(value.numpy().tobytes())
    return sha(path)


def capture(args):
    from transformers import AutoConfig, __version__ as transformers_version
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    windows = json.loads(args.windows.read_bytes())
    win = next(w for w in windows["windows"] if w["id"] == args.window)
    ids = win["tokens"][:args.rows]
    if not (1 <= args.rows <= len(win["tokens"])) or sha(args.snapshot / "tokenizer.json") != windows["tokenizer_sha256"]:
        raise ValueError("invalid source coordinates or tokenizer")
    target_version = json.loads((args.snapshot / "config.json").read_bytes())["transformers_version"]
    if transformers_version != target_version:
        raise ValueError(f"checkpoint requires Transformers {target_version}, loaded {transformers_version}")
    module_dir = args.module_dir or args.snapshot
    for filename in ("config.json", "configuration_lfm3.py", "modeling_lfm3.py"):
        if sha(module_dir / filename) != sha(args.snapshot / filename):
            raise ValueError(f"staged source differs from the pinned checkpoint: {filename}")
    config = AutoConfig.from_pretrained(module_dir, trust_remote_code=True, local_files_only=True)
    block_type = get_class_from_dynamic_module("modeling_lfm3.Lfm3DecoderLayer", module_dir, local_files_only=True)
    if sha(inspect.getfile(block_type)) != CODE or sha(inspect.getfile(type(config))) != CONFIG:
        raise ValueError("loaded LiquidAI code differs from its target snapshot")
    with torch.device("meta"):
        block = block_type(config, 0).eval()
    recorded = []

    class CaptureInput(torch.nn.Module):
        def forward(self, x):
            recorded.append(x.detach().cpu().contiguous())
            raise StopIteration

    block.feed_forward = CaptureInput()
    with safe_open(args.snapshot / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        weights = {k: checkpoint.get_tensor("model.layers.0." + k) for k in block.state_dict()}
        block.load_state_dict(weights, assign=True, strict=True)
        embed = checkpoint.get_tensor("model.embed_tokens.weight")
        hidden = torch.nn.functional.embedding(torch.tensor([ids]), embed)
    try:
        block(hidden, position_embeddings=None)
    except StopIteration:
        pass
    if len(recorded) != 1 or tuple(recorded[0].shape) != (1, args.rows, 2048):
        raise ValueError("vendor layer failed to provide exactly the requested FFN input")
    data = recorded[0][0]
    if data.dtype != torch.bfloat16 or not data.isfinite().all():
        raise ValueError("vendor FFN input must be finite BF16")
    return dict(target=TARGET, set_sha256=windows["set_sha256"], window=win["id"], token_ids=ids,
                rows=len(ids), width=2048, layer=0, transformers=transformers_version, vendor_code_sha256=CODE,
                input_sha256=save(args.output, "input.bf16", data))


def reference(args):
    from modelopt.torch.quantization.qtensor.nvfp4_tensor import NVFP4QTensor

    if sha(inspect.getfile(NVFP4QTensor)) != QUANTIZER:
        raise ValueError("ModelOpt quantizer source differs from the checkpoint producer")
    receipt = json.loads((args.output / "capture.json").read_bytes())
    if receipt["target"] != TARGET or sha(args.output / "input.bf16") != receipt["input_sha256"]:
        raise ValueError("FFN control input integrity failure")
    rows = receipt["rows"]
    hidden = torch.from_file(str(args.output / "input.bf16"), size=rows * 2048, dtype=torch.bfloat16).reshape(rows, 2048)
    with safe_open(args.snapshot / "model.safetensors", framework="pt", device="cpu") as checkpoint:
        def tensor(layer, projection, name):
            return checkpoint.get_tensor(f"model.layers.{layer}.feed_forward.{projection}.{name}")

        for layer in range(24):
            gate = tensor(layer, "w1", "input_scale")
            up = tensor(layer, "w3", "input_scale")
            if not torch.equal(gate.view(torch.int32), up.view(torch.int32)):
                raise ValueError(f"distinct calibrated gate and up scales in layer {layer}")

        def project(x, name):
            decoder = tensor(0, name, "input_scale")
            quantized, scale, outer = NVFP4QTensor.quantize(x, 16, weights_scaling_factor_2=decoder)
            a = quantized.dequantize(dtype=torch.float32, scale=scale, double_scale=outer, block_sizes={-1: 16})
            packed = tensor(0, name, "weight")
            weight = NVFP4QTensor(torch.Size([packed.shape[0], 2 * packed.shape[1]]), torch.float32, packed)
            b = weight.dequantize(dtype=torch.float32, scale=tensor(0, name, "weight_scale"),
                                  double_scale=tensor(0, name, "weight_scale_2"), block_sizes={-1: 16})
            return torch.nn.functional.linear(a, b).to(torch.bfloat16)

        gate = project(hidden, "w1")
        up = project(hidden, "w3")
        activated = torch.nn.functional.silu(gate) * up
        out = project(activated, "w2")
    if tuple(out.shape) != (rows, 2048) or not out.isfinite().all():
        raise ValueError("invalid calibrated FFN output")
    receipt.update(producer=PRODUCER, quantizer_sha256=QUANTIZER, torch=str(torch.__version__),
                   math="ModelOpt E2M1/E4M3 W4A4, CPU F32 linear with BF16 projection and activation boundaries",
                   gate_up_equal_scale_layers=24, output_sha256=save(args.output, "output.bf16", out))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "reference"))
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--module-dir", type=Path, help="Regular-file copy of the exact snapshot Python sources")
    parser.add_argument("--windows", type=Path)
    parser.add_argument("--window", default="a00")
    parser.add_argument("--rows", type=int, default=64)
    args = parser.parse_args()
    if args.snapshot.name != TARGET or torch.cuda.is_available():
        raise ValueError("requires the pinned NVFP4 snapshot in a CPU-only environment")
    producer = json.loads((args.snapshot / "hf_quant_config.json").read_bytes())["producer"]
    if producer["name"] != "modelopt" or not producer["version"].endswith("+g" + PRODUCER[:9]):
        raise ValueError(f"unexpected producer {producer}")
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        record = capture(args) if args.mode == "capture" else reference(args)
    (args.output / (args.mode + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
