#!/usr/bin/env python3
"""GLM Flash and GLM-5.4 G2/G3, inside the matching architecture's CUDA container.

Only model.visual.* payloads are read. Compare pinned official FP32 stages and
an official BF16 floor; never hide strict verdicts. G3 repeats interleaved shapes
and uses the native allocation ledger, not GB10 free-memory fluctuations.

--random SEED draws every weight instead of reading a shard; the snapshot then
only supplies config.json and processor_config.json. Each run also breaks the
reference on purpose (CONTROLS); a broken reference that still passes the bar
fails the run. --rehearse runs everything without a card or a library, with the
reference's own BF16 output standing in for the native tower.

Two halves, so a card only runs the native tower: `--native-only --save-native
DIR` keeps its stages (ledger and G3 included); `--compare-native DIR` scores
them against the reference on the CPU.
"""
from __future__ import annotations
import argparse
import contextlib
import ctypes as C
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

_common_path = Path(__file__).resolve().parents[1] / "mimo_v2/qualify-vision.py"
_common_spec = importlib.util.spec_from_file_location("_vision_metrics", _common_path)
common = importlib.util.module_from_spec(_common_spec)
_common_spec.loader.exec_module(common)
Block, Ledger, OBSERVER = common.Block, common.Ledger, common.OBSERVER
NO_OFFSET = (1 << 64) - 1


Spec = common.Spec
class MediaTags(C.Structure):
    _fields_ = [("weight_kind", C.c_uint32), ("weight_owner", C.c_char_p),
        ("workspace_kind", C.c_uint32), ("workspace_owner", C.c_char_p)]


# LM width (and merger width), SwiGLU limit, largest image, geometry_reserved,
# reference module and the name of its rotary table.
TOWERS = {
    "glm5_next": dict(width=4096, limit=10, tokens=4096, reserved=0, module="glm5_next",
        model="Glm5NextVisionModel", config="Glm5NextVisionConfig", rotary="rotary_pos_emb"),
    "glm_loop": dict(width=6144, limit=None, tokens=8000, reserved=1, module="glm_loop",
        model="GlmLoopVisionModel", config="GlmLoopVisionConfig", rotary="rotary_emb"),
}
GRIDS = {16: (8, 8), 187: (22, 34), 256: (16, 64), 1024: (32, 128), 4096: (64, 256), 8000: (160, 200)}
# Swapped rows and columns look the same in a square image.
CONTROL_TOKENS = 187
# Patch embedding, every fourth block, post-layernorm, output.
STAGES = (0, 4, 8, 12, 16, 20, 24, 25, 26)


def image_sizes(args, tower):
    """The sizes of either half. Whatever meets the reference, now or later, has the image that the controls need."""
    sizes = list(args.tokens or [16, CONTROL_TOKENS, 1024, tower["tokens"]])
    if (args.save_native or not args.native_only) and CONTROL_TOKENS not in sizes:
        sizes.append(CONTROL_TOKENS)
    return sizes


def require_stages(**sides):
    """Without this a tower that reports only its output passes on the output alone."""
    for name, stages in sides.items():
        if sorted(stages) != list(STAGES):
            raise ValueError(f"{name} has stages {sorted(stages)}, need {list(STAGES)}")


def read_visual(snapshot):
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted({v for k, v in index.items() if k.startswith("model.visual.")}):
        if Path(shard).is_absolute() or any(p in ("", ".", "..") for p in shard.split("/")):
            raise ValueError("tower shard escapes snapshot")
        with (snapshot / shard).open("rb") as source:
            size = int.from_bytes(source.read(8), "little")
            header = json.loads(source.read(size))
            for name, entry in header.items():
                if not name.startswith("model.visual."):
                    continue
                if entry["dtype"] != "BF16" or name in tensors:
                    raise ValueError(f"unsupported or duplicate tower tensor: {name}")
                start, end = entry["data_offsets"]
                source.seek(8 + size + start)
                raw = source.read(end - start)
                if len(raw) != end - start:
                    raise ValueError(f"truncated tower tensor: {name}")
                tensors[name.removeprefix("model.visual.")] = np.frombuffer(raw, "<u2").reshape(entry["shape"]).copy()
    return tensors


def shapes(width):
    """Every tensor of the official tower."""
    result = {"patch_embed.proj.weight": [1024, 3, 2, 14, 14], "patch_embed.proj.bias": [1024]}
    for i in range(24):
        for name, shape in (("attn.qkv.weight", [3072, 1024]), ("attn.qkv.bias", [3072]),
            ("attn.proj.weight", [1024, 1024]), ("attn.proj.bias", [1024]), ("attn.q_norm.weight", [64]),
            ("attn.k_norm.weight", [64]), ("norm1.weight", [1024]), ("norm2.weight", [1024]),
            ("mlp.gate_proj.weight", [4096, 1024]), ("mlp.gate_proj.bias", [4096]),
            ("mlp.up_proj.weight", [4096, 1024]), ("mlp.up_proj.bias", [4096]),
            ("mlp.down_proj.weight", [1024, 4096]), ("mlp.down_proj.bias", [1024])):
            result[f"blocks.{i}.{name}"] = shape
    return result | {"post_layernorm.weight": [1024], "downsample.weight": [width, 1024, 2, 2],
        "downsample.bias": [width], "merger.proj.weight": [width, width],
        "merger.post_projection_norm.weight": [width], "merger.post_projection_norm.bias": [width],
        "merger.gate_proj.weight": [10240, width], "merger.up_proj.weight": [10240, width],
        "merger.down_proj.weight": [width, 10240]}


def random_tensors(width, seed):
    """BF16 weights that keep activations finite and use every branch: gate/up reach
    past 10, where a clamp would show, and attention is neither flat nor one-hot."""
    rng, result = np.random.default_rng(seed), {}
    for name, shape in shapes(width).items():
        value = rng.standard_normal(shape, np.float32)
        if name.endswith("bias"):
            value *= 0.05
        elif len(shape) == 1:
            value = (1.5 if ".q_norm." in name or ".k_norm." in name else 1.0) + 0.1 * value
        else:
            fan_in = int(np.prod(shape[1:]))
            gain = 4.0 if "gate_proj" in name or "up_proj" in name else 0.1 if "down_proj" in name else 1.0
            value *= gain / np.sqrt(fan_in)
        result[name] = (value.view(np.uint32) >> 16).astype(np.uint16)
    return result


def pack_spec(config, tensors):
    tower = TOWERS.get(config["model_type"])
    if tower is None:
        raise ValueError(f"no GLM tower for {config['model_type']}")
    width = tower["width"]
    vision = config["vision_config"]
    expected = {"depth": 24, "hidden_size": 1024, "intermediate_size": 4096,
        "num_heads": 16, "out_hidden_size": width, "patch_size": 14,
        "temporal_patch_size": 2, "spatial_merge_size": 2,
        "projection_intermediate_size": 10240, "in_channels": 3}
    if (config["text_config"]["hidden_size"] != width
            or any(vision[k] != v for k, v in expected.items())
            or vision["rms_norm_eps"] != 1e-5 or vision.get("swiglu_limit") != tower["limit"]
            or not vision["attention_bias"] or vision["hidden_act"] != "silu"):
        raise ValueError("unsupported official GLM vision geometry")
    spec = Spec(abi_version=2, reserved=3, max_tokens=tower["tokens"], output_width=width,
        hidden=1024, depth=24, heads=16, kv_heads=16, head_dim=64, intermediate=4096,
        patch_size=14, merger_width=width, norm_eps=1e-5, geometry_reserved=tower["reserved"])
    for name in ("patch_bias", "pos_embed", "merger_norm_bias", "merger_fc1_bias", "merger_fc2_bias"):
        setattr(spec, name, NO_OFFSET)
    for name, count in (("merger_extra", 8), ("norm1_bias", spec.depth), ("norm2_bias", spec.depth), ("q_norm", spec.depth), ("k_norm", spec.depth)):
        for i in range(count):
            getattr(spec, name)[i] = NO_OFFSET
    chunks, mapped, size = [], set(), 0

    def put(value):
        nonlocal size
        gap = -size % 256
        chunks.append(bytes(gap))
        size += gap
        offset = size
        data = value.tobytes()
        chunks.append(data)
        size += len(data)
        return offset

    def get(name, shape, vector=False):
        value = tensors[name]
        if list(value.shape) != list(shape) or value.dtype != np.uint16:
            raise ValueError(f"{name}: expected BF16 {shape}, got {value.dtype} {value.shape}")
        mapped.add(name)
        return (value.astype(np.uint32) << 16).view(np.float32) if vector else value

    spec.patch = put(get("patch_embed.proj.weight", [1024, 3, 2, 14, 14]))
    spec.patch_bias = put(get("patch_embed.proj.bias", [1024], True))
    for i in range(24):
        block, prefix = spec.blocks[i], f"blocks.{i}."
        for field, name, shape, vector in (
            ("qkv", "attn.qkv.weight", [3072, 1024], False),
            ("qkv_bias", "attn.qkv.bias", [3072], True),
            ("proj", "attn.proj.weight", [1024, 1024], False),
            ("proj_bias", "attn.proj.bias", [1024], True),
            ("down", "mlp.down_proj.weight", [1024, 4096], False),
            ("down_bias", "mlp.down_proj.bias", [1024], True),
            ("norm1", "norm1.weight", [1024], True), ("norm2", "norm2.weight", [1024], True)):
            setattr(block, field, put(get(prefix + name, shape, vector)))
        block.gate_up = put(np.concatenate([get(prefix + f"mlp.{name}_proj.weight", [4096, 1024]) for name in ("gate", "up")]))
        block.gate_up_bias = put(np.concatenate([get(prefix + f"mlp.{name}_proj.bias", [4096], True) for name in ("gate", "up")]))
        block.key0_bias = NO_OFFSET
        spec.q_norm[i] = put(get(prefix + "attn.q_norm.weight", [64], True))
        spec.k_norm[i] = put(get(prefix + "attn.k_norm.weight", [64], True))
    spec.merger_norm = put(get("post_layernorm.weight", [1024], True))
    for i, name, shape, vector in (
        (0, "downsample.weight", [width, 1024, 2, 2], False),
        (1, "downsample.bias", [width], True),
        (2, "merger.proj.weight", [width, width], False),
        (3, "merger.post_projection_norm.weight", [width], True),
        (6, "merger.down_proj.weight", [width, 10240], False)):
        spec.merger_extra[i] = put(get(name, shape, vector))
    spec.merger_norm_bias = put(get("merger.post_projection_norm.bias", [width], True))
    spec.merger_extra[4] = put(np.concatenate([get(f"merger.{name}_proj.weight", [10240, width]) for name in ("gate", "up")]))
    if mapped != set(tensors):
        raise ValueError(f"unmapped official tower tensors: {sorted(set(tensors) - mapped)}")
    spec.inv_freq = put((1 / np.power(np.float32(10000), np.arange(16, dtype=np.float32) / 16)).astype(np.float32))
    spec.weight_bytes = size
    return spec, b"".join(chunks)


def normalization_lut(snapshot):
    document = json.loads((snapshot / "processor_config.json").read_text())
    processor = document["image_processor"]
    if (processor["patch_size"] != 14 or processor["temporal_patch_size"] != 2
            or processor["merge_size"] != 2 or not processor.get("do_rescale", True)):
        raise ValueError("unsupported GLM processor geometry or rescaling")
    mean = np.asarray(processor["image_mean"], np.float32)
    std = np.asarray(processor["image_std"], np.float32)
    if (mean.shape != (3,) or std.shape != (3,) or not np.isfinite(mean).all()
            or not np.isfinite(std).all() or not (std > 0).all()):
        raise ValueError("invalid GLM normalization parameters")
    return np.ascontiguousarray((np.arange(256, dtype=np.float32)[None, :]
        * np.float32(processor.get("rescale_factor", 1 / 255)) - mean[:, None]) / std[:, None])


def fixture(tokens):
    gh, gw = GRIDS[tokens]
    yy, xx = np.indices((gh * 14, gw * 14), dtype=np.uint32)
    rgb = np.stack([(xx * 7 + yy * 3) % 256, (xx // 8 + yy * 11) % 256,
        ((xx // 32) ^ (yy // 16)) * 31 % 256], axis=-1).astype(np.uint8)
    return gh, gw, np.ascontiguousarray(rgb)


def patches(rgb, lut):
    h, w, _ = rgb.shape
    gh, gw = h // 14, w // 14
    values = np.stack([lut[c, rgb[:, :, c]] for c in range(3)])
    values = values.reshape(3, gh // 2, 2, 14, gw // 2, 2, 14).transpose(1, 4, 2, 5, 0, 3, 6)
    return np.ascontiguousarray(np.repeat(values[:, :, :, :, :, None], 2, axis=5).reshape(gh * gw, 1176))


def reference_model(config, tensors, device):
    import torch
    tower = TOWERS[config["model_type"]]
    package = f"transformers.models.{tower['module']}"
    settings = importlib.import_module(f"{package}.configuration_{tower['module']}")
    ref = importlib.import_module(f"{package}.modeling_{tower['module']}")
    vision = getattr(settings, tower["config"])(**config["vision_config"])
    vision._attn_implementation = "sdpa"
    model = getattr(ref, tower["model"])(vision)
    state = {key: torch.from_numpy((value.astype(np.uint32) << 16).view(np.float32)) for key, value in tensors.items()}
    model.load_state_dict(state, strict=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return model.to(device).float().eval(), Path(ref.__file__)


@contextlib.contextmanager
def clamp_flipped(model, config):
    """The other tower's SwiGLU: clamped where it must not be, and the reverse."""
    wrong = 10.0 if TOWERS[config["model_type"]]["limit"] is None else None
    layers = [block.mlp for block in model.blocks] + [model.merger]
    saved = [layer.swiglu_limit for layer in layers]
    try:
        for layer in layers:
            layer.swiglu_limit = wrong
        yield
    finally:
        for layer, value in zip(layers, saved):
            layer.swiglu_limit = value


@contextlib.contextmanager
def rows_and_columns_swapped(model, config):
    """Rotary H and W exchanged."""
    rotary = getattr(model, TOWERS[config["model_type"]]["rotary"])
    handle = rotary.register_forward_pre_hook(lambda _module, inputs: (inputs[0], inputs[1].flip(-1)))
    try:
        yield
    finally:
        handle.remove()


@contextlib.contextmanager
def merge_transposed(model, config):
    """The 2x2 downsample read column first."""
    weight = model.downsample.weight.data
    try:
        model.downsample.weight.data = weight.transpose(2, 3).contiguous()
        yield
    finally:
        model.downsample.weight.data = weight


# Applied to the CONTROL_TOKENS image. Past 16384 patches one more
# control drops the keys that the older full-image program could not reach.
CONTROLS = (clamp_flipped, rows_and_columns_swapped, merge_transposed)


def save_native(directory, tokens, stages):
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / f"{tokens}.npz", **{str(stage): value for stage, value in stages.items()})


def require_saved(directory, sizes):
    missing = [tokens for tokens in sizes if not (directory / f"{tokens}.npz").is_file()]
    if missing:
        raise SystemExit(f"{directory} has no native stages for {missing} image tokens; save them with --save-native first")


def load_native(directory, tokens):
    with np.load(directory / f"{tokens}.npz") as saved:
        return {int(stage): saved[stage] for stage in saved.files}


def calibrated_metrics(measured, floor, stage):
    result = dict(measured, strict_pass=measured["pass"])
    # GLM's official BF16 output misses the MiMo absolute bar too; G4 gates LM effect.
    minimum_mean = floor["mean_cosine"] - 0.00005
    result["pass"] = (measured["relative_l2"] <= floor["relative_l2"] + 0.002
        and measured["mean_cosine"] >= minimum_mean
        and measured["worst_cosine"] >= floor["worst_cosine"] - 0.001)
    return result


def run(args):
    import torch
    import torch.nn.functional as F
    config = json.loads((args.snapshot / "config.json").read_text())
    tower = TOWERS[config["model_type"]]
    width, device = tower["width"], "cuda" if args.library else "cpu"
    tokens_list = image_sizes(args, tower)
    if max(tokens_list) > tower["tokens"]:
        raise SystemExit(f"{config['model_type']} admits {tower['tokens']} tokens per image")
    if args.compare_native:
        require_saved(args.compare_native, tokens_list)
    tensors = read_visual(args.snapshot) if args.random is None else random_tensors(width, args.random)
    spec, blob = pack_spec(config, tensors)
    identity = dict(model_type=config["model_type"], weights_sha256=hashlib.sha256(blob).hexdigest(),
        processor_sha256=hashlib.sha256((args.snapshot / "processor_config.json").read_bytes()).hexdigest())
    if args.compare_native:
        native_half = json.loads((args.compare_native / "native.json").read_text())
        different = [key for key, value in identity.items() if native_half[key] != value]
        if different:
            raise SystemExit(f"{args.compare_native} belongs to another tower: {different} differ")
        failed = [key for key in ("g3_pass", "no_encode_device_allocation") if not native_half[key]]
        if failed:
            raise SystemExit(f"the native half in {args.compare_native} failed: {failed}")
    if args.library:
        library, cudart = C.CDLL(str(args.library)), C.CDLL("libcudart.so")
        library.cuteafd_vision_required.argtypes = [C.POINTER(Spec), C.POINTER(Ledger)]
        library.cuteafd_vision_create.argtypes = [C.POINTER(Spec), C.c_int32, C.c_uint64, C.POINTER(MediaTags), C.POINTER(C.c_void_p)]
        library.cuteafd_vision_upload.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64]
        library.cuteafd_vision_encode.argtypes = [C.c_void_p, C.c_void_p, C.c_uint64, C.c_void_p, C.c_int32, C.c_int32, C.c_void_p, C.c_uint64, OBSERVER, C.c_void_p]
        library.cuteafd_vision_get_ledger.argtypes = [C.c_void_p, C.POINTER(Ledger)]
        library.cuteafd_vision_destroy.argtypes = [C.c_void_p]
        cudart.cudaMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
        cudart.cudaMemGetInfo.argtypes = [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]

    def check(status):
        if status:
            raise RuntimeError(f"native GLM vision status {status}")

    lut = normalization_lut(args.snapshot)
    owner, required = C.c_void_p(), Ledger()
    result = dict(checkpoint=str(args.snapshot), **identity, random_seed=args.random,
        rehearsal=args.rehearse, numerics=1, calibration_policy="glm-bf16-relative-all-stages/2",
        g2={}, bf16_yardstick={}, controls={}, g3={}, encode_ms={})
    if args.library:
        tags = MediaTags(1, b"vision/glm-oracle/weights", 9, b"vision/glm-oracle/workspace")
        check(library.cuteafd_vision_required(C.byref(spec), C.byref(required)))
        check(library.cuteafd_vision_create(C.byref(spec), 0, required.weights + required.scratch + required.blas_workspace, C.byref(tags), C.byref(owner)))
        result.update(device=torch.cuda.get_device_name(0), sm=torch.cuda.get_device_capability(0),
            ledger=required.as_dict(), library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest())
    original, reach = F.scaled_dot_product_attention, [None]
    # Split independent query rows to bound official FP32 math scratch.
    def bounded(q, k, v, attn_mask=None, **kwargs):
        if attn_mask is not None or kwargs.get("is_causal", False):
            raise ValueError("GLM tower reference expects full noncausal attention")
        k, v = k[:, :, :reach[0]], v[:, :, :reach[0]]
        return torch.cat([original(q[:, :, start:start + 1024], k, v, **kwargs)
            for start in range(0, q.shape[-2], 1024)], dim=-2)
    F.scaled_dot_product_attention = bounded
    try:
        if args.library:
            check(library.cuteafd_vision_upload(owner, 0, blob, len(blob)))
        del blob
        model, source = reference_model(config, tensors, device) if not args.native_only else (None, None)
        if source:
            result["modeling_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
        del tensors

        def encode(tokens, observe=False):
            gh, gw, rgb = fixture(tokens)
            output, stages, errors = np.empty((tokens, width), np.uint16), {}, []
            def callback(_ctx, stage, pointer, rows, columns, column):
                try:
                    if stage == 26:
                        return 0
                    if column:
                        raise ValueError("GLM stage unexpectedly reordered columns")
                    value = np.empty((rows, columns), np.float32)
                    check(cudart.cudaMemcpy(value.ctypes.data, pointer, value.nbytes, 2))
                    stages[stage] = value
                    return 0
                except BaseException as error:
                    errors.append(repr(error))
                    return 1
            observer = OBSERVER(callback) if observe else OBSERVER()
            started = time.perf_counter()
            check(library.cuteafd_vision_encode(owner, rgb.ctypes.data, rgb.nbytes, lut.ctypes.data,
                gh, gw, output.ctypes.data, output.nbytes, observer, None))
            if errors:
                raise RuntimeError(errors)
            return output, stages, (time.perf_counter() - started) * 1000

        def reference(tokens):
            """The official tower at its present dtype: observed stages, 26 the output."""
            gh, gw, rgb = fixture(tokens)
            stages = {}
            def hook(stage):
                def capture(_module, _inputs, value):
                    stages[stage] = value.detach().float().cpu().numpy()
                return capture
            hooks = [model.patch_embed.register_forward_hook(hook(0)),
                model.post_layernorm.register_forward_hook(hook(25))]
            hooks += [block.register_forward_hook(hook(i + 1)) for i, block in enumerate(model.blocks) if (i + 1) % 4 == 0]
            try:
                with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                    stages[26] = model(torch.from_numpy(patches(rgb, lut)).to(device),
                        torch.tensor([[1, gh, gw]], device=device)).pooler_output.float().cpu().numpy()
            finally:
                for handle in hooks:
                    handle.remove()
            return stages

        def reference_bf16(tokens):
            rotary = getattr(model, tower["rotary"])
            inv_freq = rotary.inv_freq.detach().clone()
            model.bfloat16()
            # Rotary angles are computed in FP32 by the official tower.
            rotary.inv_freq = inv_freq
            try:
                return reference(tokens)
            finally:
                model.float()
                rotary.inv_freq = inv_freq

        def control(tokens, name, wrong, right, native, floor):
            """A reference broken on purpose must miss the bar the tower passes."""
            yardstick = common.metrics(floor[26], right[26])
            measured = calibrated_metrics(common.metrics(native[26], wrong[26]), yardstick, 26)
            result["controls"][f"{name}/{tokens}"] = dict(measured, caught=not measured["pass"])

        saved = {}
        for tokens in tokens_list:
            if args.library:
                encode(tokens)
                output, stages, _ = encode(tokens, model is not None or args.save_native is not None)
                saved[tokens] = output
                result.setdefault("output_sha256", {})[str(tokens)] = hashlib.sha256(output.tobytes()).hexdigest()
                native = {**stages, 26: (output.astype(np.uint32) << 16).view(np.float32)}
            if args.save_native:
                require_stages(native=native)
                save_native(args.save_native, tokens, native)
            if model is None:
                continue
            right, floor = reference(tokens), reference_bf16(tokens)
            if args.compare_native:
                native = load_native(args.compare_native, tokens)
            if args.rehearse:
                native = floor
            require_stages(native=native, reference=right, reference_bf16=floor)
            yardstick = {str(stage): common.metrics(value, right[stage]) for stage, value in floor.items()}
            result["bf16_yardstick"][str(tokens)] = yardstick
            result["g2"][str(tokens)] = {str(stage): calibrated_metrics(common.metrics(value, right[stage]), yardstick[str(stage)], stage)
                for stage, value in native.items()}
            print(json.dumps(dict(event="G2", tokens=tokens, stages=result["g2"][str(tokens)])), flush=True)
            if tokens == CONTROL_TOKENS:
                for broken in CONTROLS:
                    with broken(model, config):
                        control(tokens, broken.__name__, reference(tokens), right, native, floor)
            if tokens * 4 > 16384:
                reach[0] = 16384
                try:
                    control(tokens, "keys_past_16384_dropped", reference(tokens), right, native, floor)
                finally:
                    reach[0] = None
        result.update(g2_pass=bool(result["g2"]) and all(m["pass"] for stages in result["g2"].values() for m in stages.values()),
            controls_pass=bool(result["controls"]) and all(m["caught"] for m in result["controls"].values()))
        reference_pass = args.native_only or result["g2_pass"] and result["controls_pass"]
        if not args.library:
            args.output.write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(dict(event="rehearsal" if args.rehearse else "compared", g2_pass=result["g2_pass"], controls=result["controls"])), flush=True)
            return 0 if reference_pass else 1
        initial, final = Ledger(), Ledger()
        check(library.cuteafd_vision_get_ledger(owner, C.byref(initial)))
        def memory():
            free, total = C.c_size_t(), C.c_size_t()
            check(cudart.cudaMemGetInfo(C.byref(free), C.byref(total)))
            return dict(free=free.value, total=total.value,
                        cuda_free_scope="raw cudaMemGetInfo; GB10 under-reports reclaimable page cache")
        before = memory()
        for repeat in range(3):
            for tokens in reversed(tokens_list) if repeat % 2 else tokens_list:
                value, _, elapsed = encode(tokens)
                result["encode_ms"].setdefault(str(tokens), []).append(elapsed)
                result["g3"][str(tokens)] = result["g3"].get(str(tokens), True) and bool(np.array_equal(value, saved[tokens]))
        check(library.cuteafd_vision_get_ledger(owner, C.byref(final)))
        result.update(common.allocation_metrics(initial, final, before, memory(), result["sm"]))
        result.update(initial_ledger=initial.as_dict(), final_ledger=final.as_dict(),
            g3_pass=bool(result["g3"]) and all(result["g3"].values()))
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        if args.save_native:
            (args.save_native / "native.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)
        return 0 if result["no_encode_device_allocation"] and result["g3_pass"] and reference_pass else 1
    finally:
        F.scaled_dot_product_attention = original
        if owner.value:
            check(library.cuteafd_vision_destroy(owner))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, nargs="+", choices=sorted(GRIDS),
        help="default: 16, 187, 1024 and the tower's largest image; 187 is added for the controls")
    parser.add_argument("--random", type=int, metavar="SEED")
    parser.add_argument("--native-only", action="store_true")
    parser.add_argument("--save-native", type=Path, metavar="DIR", help="with --native-only: keep every stage here")
    parser.add_argument("--compare-native", type=Path, metavar="DIR", help="score the stages kept there, without a card")
    parser.add_argument("--rehearse", action="store_true")
    options = parser.parse_args()
    if sum(map(bool, (options.library, options.rehearse, options.compare_native))) != 1:
        parser.error("give one of --library, --rehearse and --compare-native")
    if options.native_only and not options.library or options.save_native and not options.native_only:
        parser.error("--native-only needs --library, and --save-native needs --native-only")
    raise SystemExit(run(options))
