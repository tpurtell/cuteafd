#!/usr/bin/env python3
"""Qwen G2/G3: pinned official FP32 tower, BF16 yardstick and native byte identity."""
import argparse
import ctypes as C
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "python/reference"))
from qwen_media import MOE_FAMILY, family_model, moe_reference, verify_moe_inventory, vision_profile
from fidelity_media import read_fixture
_spec = importlib.util.spec_from_file_location("mimo_tower_gate", ROOT / "python/tools/qualify/mimo_v2/qualify-vision.py")
common = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(common)
Block, Ledger, OBSERVER = common.Block, common.Ledger, common.OBSERVER


Spec = common.Spec

CUTEAFD_MEMORY_KIND_WEIGHTS = 1
CUTEAFD_MEMORY_KIND_WORKSPACE = 9

FLASHNEXT_CALIBRATION_POLICY = "qwen-bf16-relative-intermediates-final-mean-0.9995-v1"
MOE_CALIBRATION_POLICY = "qwen-moe-segment-bf16-and-panel-parity-v2"

MOE_SEGMENTS = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24), (24, 27))
MOE_SEGMENT_KEYS = ("0", *(f"{a}->{b}" for a, b in MOE_SEGMENTS), "27->29", "27->30")
MOE_SEGMENT_MAX_REL_L2 = 0.015
MOE_SEGMENT_MIN_MEAN_COSINE = 0.9999
MOE_SEGMENT_MIN_WORST_COSINE = 0.999

MOE_FINAL_MIN_MEAN_COSINE = 0.9985
MOE_FINAL_MAX_REL_L2 = 0.04
MOE_FINAL_MIN_WORST_COSINE = 0.75
MOE_FINAL_VS_BF16_MIN_MEAN_COSINE = 0.999

MOE_YARDSTICK_MIN_MEAN_COSINE = 0.998
MOE_YARDSTICK_MAX_REL_L2 = 0.06
MOE_YARDSTICK_MIN_WORST_COSINE = 0.75
MOE_YARDSTICK_PANEL_MIN_MEAN_COSINE = 0.999
MOE_YARDSTICK_PANEL_MAX_MEAN_REL_L2 = 0.04


class MediaTags(C.Structure):
    _fields_ = [
        ("weight_kind", C.c_uint32),
        ("weight_owner", C.c_char_p),
        ("workspace_kind", C.c_uint32),
        ("workspace_owner", C.c_char_p),
    ]


def default_media_tags():
    return MediaTags(
        CUTEAFD_MEMORY_KIND_WEIGHTS,
        b"vision/qwen4-qualify/weights",
        CUTEAFD_MEMORY_KIND_WORKSPACE,
        b"vision/qwen4-qualify/workspace",
    )


def bind_vision_library(lib):
    lib.cuteafd_vision_required.argtypes = [C.POINTER(Spec), C.POINTER(Ledger)]
    lib.cuteafd_vision_required.restype = C.c_int32
    lib.cuteafd_vision_create.argtypes = [
        C.POINTER(Spec), C.c_int32, C.c_uint64, C.POINTER(MediaTags), C.POINTER(C.c_void_p),
    ]
    lib.cuteafd_vision_create.restype = C.c_int32
    lib.cuteafd_vision_upload.argtypes = [C.c_void_p, C.c_uint64, C.c_void_p, C.c_uint64]
    lib.cuteafd_vision_upload.restype = C.c_int32
    lib.cuteafd_vision_encode.argtypes = [
        C.c_void_p, C.c_void_p, C.c_uint64, C.c_void_p,
        C.c_int32, C.c_int32, C.c_void_p, C.c_uint64, OBSERVER, C.c_void_p,
    ]
    lib.cuteafd_vision_encode.restype = C.c_int32
    lib.cuteafd_vision_get_ledger.argtypes = [C.c_void_p, C.POINTER(Ledger)]
    lib.cuteafd_vision_get_ledger.restype = C.c_int32
    lib.cuteafd_vision_destroy.argtypes = [C.c_void_p]
    lib.cuteafd_vision_destroy.restype = C.c_int32
    return lib


def bind_cudart(cudart):
    cudart.cudaMemcpy.argtypes = [C.c_void_p, C.c_void_p, C.c_size_t, C.c_int]
    cudart.cudaMemcpy.restype = C.c_int
    cudart.cudaMemGetInfo.argtypes = [C.POINTER(C.c_size_t), C.POINTER(C.c_size_t)]
    cudart.cudaMemGetInfo.restype = C.c_int
    return cudart


def read_visual(snapshot):
    weight_map = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted({f for name, f in weight_map.items() if name.startswith("model.visual.")}):
        with (snapshot / shard).open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
            for name, entry in header.items():
                if not name.startswith("model.visual."):
                    continue
                if entry["dtype"] != "BF16":
                    raise ValueError(f"{name}: need BF16, got {entry['dtype']}")
                a, b = entry["data_offsets"]
                f.seek(8 + n + a)
                raw = f.read(b-a)
                if len(raw) != b-a:
                    raise ValueError(f"truncated {name}")
                tensors[name[len("model.visual."):]] = np.frombuffer(raw, np.uint16).reshape(entry["shape"]).copy()
    return tensors


def pack_spec(cfg, tensors):
    _, width, cap = vision_profile(cfg)
    expected = dict(depth=27, hidden_size=1152, intermediate_size=4304, num_heads=16,
        patch_size=16, temporal_patch_size=2, spatial_merge_size=2, out_hidden_size=width,
        num_position_embeddings=2304)
    for name, want in expected.items():
        if cfg["vision_config"][name] != want:
            raise ValueError(f"vision_config.{name}: need {want}")
    spec = Spec(abi_version=2, reserved=2, max_tokens=cap, output_width=width,
        hidden=1152, depth=27, heads=16, kv_heads=16, head_dim=72,
        intermediate=4304, patch_size=16, merger_width=4608, norm_eps=1e-6)
    chunks, size, used = [], 0, set()
    def put(name, shape, vector=False):
        nonlocal size
        a = tensors[name]
        used.add(name)
        if list(a.shape) != shape:
            raise ValueError(f"{name}: {a.shape}, need {shape}")
        if vector:
            a = (a.astype(np.uint32) << 16).view(np.float32)
        gap = (-size) % 256
        chunks.append(bytes(gap)); size += gap
        offset = size
        chunks.append(a.tobytes()); size += a.nbytes
        return offset
    spec.patch = put("patch_embed.proj.weight", [1152,3,2,16,16])
    spec.patch_bias = put("patch_embed.proj.bias", [1152], True)
    spec.pos_embed = put("pos_embed.weight", [2304,1152])
    for i in range(27):
        b = spec.blocks[i]
        for field, suffix, shape, vector in [
            ("qkv","attn.qkv.weight",[3456,1152],False), ("qkv_bias","attn.qkv.bias",[3456],True),
            ("proj","attn.proj.weight",[1152,1152],False), ("proj_bias","attn.proj.bias",[1152],True),
            ("gate_up","mlp.linear_fc1.weight",[4304,1152],False), ("gate_up_bias","mlp.linear_fc1.bias",[4304],True),
            ("down","mlp.linear_fc2.weight",[1152,4304],False), ("down_bias","mlp.linear_fc2.bias",[1152],True),
            ("norm1","norm1.weight",[1152],True), ("norm2","norm2.weight",[1152],True),
        ]:
            setattr(b, field, put(f"blocks.{i}.{suffix}", shape, vector))
        spec.norm1_bias[i] = put(f"blocks.{i}.norm1.bias", [1152], True)
        spec.norm2_bias[i] = put(f"blocks.{i}.norm2.bias", [1152], True)
        b.key0_bias = common.NO_OFFSET
        spec.q_norm[i] = spec.k_norm[i] = common.NO_OFFSET
    for field, name, shape, vector in [
        ("merger_norm","merger.norm.weight",[1152],True), ("merger_norm_bias","merger.norm.bias",[1152],True),
        ("merger_fc1","merger.linear_fc1.weight",[4608,4608],False), ("merger_fc1_bias","merger.linear_fc1.bias",[4608],True),
        ("merger_fc2","merger.linear_fc2.weight",[width,4608],False), ("merger_fc2_bias","merger.linear_fc2.bias",[width],True),
    ]:
        setattr(spec, field, put(name, shape, vector))
    for i in range(8): spec.merger_extra[i] = common.NO_OFFSET
    gap = (-size) % 256; chunks.append(bytes(gap)); size += gap
    spec.inv_freq = size
    inv = (1 / np.power(np.float32(10000), np.arange(18, dtype=np.float32) / 18)).astype(np.float32)
    chunks.append(inv.tobytes()); size += inv.nbytes
    spec.weight_bytes = size
    if set(tensors) != used or len(used) != 333:
        raise ValueError("official Qwen tower tensor set differs")
    return spec, b"".join(chunks)


def fixture(tokens):
    if tokens not in (255, 2048):
        return common.fixture(tokens)
    gh, gw = (30, 34) if tokens == 255 else (32, 256)
    yy, xx = np.indices((gh*16, gw*16), dtype=np.uint32)
    rgb = np.stack([(xx*7+yy*3)%256, (xx//8+yy*11)%256,
        ((xx//32)^(yy//16))*31%256], axis=-1).astype(np.uint8)
    return gh, gw, np.ascontiguousarray(rgb)


def fixture_cases(tokens, manifest, cap):
    """Use existing generated RGB curves plus immutable real-panel images, not fake oracle rows."""
    cases = {str(n): fixture(n) for n in tokens}
    if manifest is None:
        return cases, None
    from PIL import Image, ImageOps
    raw = manifest.read_bytes()
    doc = json.loads(raw)
    if doc.get("schema") not in ("cuteafd.media.fixtures/1", "cuteafd.media.g6/1"):
        raise ValueError("unsupported real fixture manifest")
    if not doc.get("fixtures"):
        raise ValueError("empty real fixture manifest")
    for entry in doc["fixtures"]:
        name = "real-" + entry["id"]
        if not name.replace("-", "").replace("_", "").isalnum() or name in cases:
            raise ValueError("invalid or repeated fixture id")
        data = read_fixture(manifest.parent, {"fixture": entry})
        with Image.open(io.BytesIO(data)) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            if image.size != (entry["width"], entry["height"]):
                raise ValueError("real fixture dimensions differ")
            w, h = image.size
            if h % 32 or w % 32 or not (1 <= h*w//1024 <= cap):
                raise ValueError("native tower fixture requires a pre-sized, merged-grid image")
            cases[name] = (h//16, w//16, np.ascontiguousarray(np.asarray(image)))
    return cases, hashlib.sha256(raw).hexdigest()


def normalization_lut():
    # Host processor: f64 rescale then f32 subtraction/division, not f32 rescale.
    values = (np.arange(256, dtype=np.float64) * (1.0 / 255.0)).astype(np.float32)
    return np.ascontiguousarray(np.broadcast_to((values - np.float32(.5)) / np.float32(.5), (3,256)))


def reference_model(cfg, tensors):
    family, _, _ = vision_profile(cfg)
    if family != MOE_FAMILY:
        sys.path.insert(0, str(ROOT / "third_party/transformers/src"))
    import torch
    import torch.nn.functional as F
    if family == MOE_FAMILY:
        ref = moe_reference()
    else:
        from transformers.models.qwen4_exp import modeling_qwen4_exp as ref
    config = family_model(ref, family, "VisionConfig")(**cfg["vision_config"])
    config._attn_implementation = "sdpa"
    model = family_model(ref, family, "VisionModel")(config)
    state = {name: torch.from_numpy((bits.astype(np.uint32) << 16).view(np.float32)) for name, bits in tensors.items()}
    model.load_state_dict(state, strict=True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    original = F.scaled_dot_product_attention
    def bounded(q, k, v, attn_mask=None, **kwargs):
        return torch.cat([original(q[:,:,a:a+128], k, v,
            attn_mask=None if attn_mask is None else attn_mask[...,a:a+128,:], **kwargs)
            for a in range(0, q.shape[-2], 128)], dim=-2)
    F.scaled_dot_product_attention = bounded
    return model.cuda().float().eval()


def _finite_metrics(m):
    return all(math.isfinite(m[k]) for k in ("relative_l2", "mean_cosine", "worst_cosine"))


def calibrated_metrics(measured, floor, *, final_output):
    # Only merged feature rows reach the LM; intermediate drift uses the BF16 floor.
    result = dict(measured, strict_pass=measured["pass"])
    result["pass"] = (measured["relative_l2"] <= floor["relative_l2"] + 0.002
        and measured["mean_cosine"] >= floor["mean_cosine"] - 0.00005
        and measured["worst_cosine"] >= floor["worst_cosine"] - 0.001
        and (not final_output or measured["mean_cosine"] >= 0.9995))
    return result


def moe_segment_metrics(measured):
    """Strict teacher-forced BF16 kernel-equivalence gate for one tower segment."""
    result = dict(measured, strict_pass=measured["pass"])
    result["pass"] = (
        _finite_metrics(measured)
        and measured["relative_l2"] <= MOE_SEGMENT_MAX_REL_L2
        and measured["mean_cosine"] >= MOE_SEGMENT_MIN_MEAN_COSINE
        and measured["worst_cosine"] >= MOE_SEGMENT_MIN_WORST_COSINE
    )
    return result


def _moe_yardstick_fixture_valid(floor):
    return (
        _finite_metrics(floor)
        and floor["mean_cosine"] >= MOE_YARDSTICK_MIN_MEAN_COSINE
        and floor["relative_l2"] <= MOE_YARDSTICK_MAX_REL_L2
        and floor["worst_cosine"] >= MOE_YARDSTICK_MIN_WORST_COSINE
    )


def moe_final_fixture_metrics(measured, floor_def, floor_math, vs_bf16_def, vs_bf16_math):
    """Per-fixture MoE Stage 30 safety & direct BF16-parity gate (paired with moe_panel_gate)."""
    legacy = calibrated_metrics(measured, floor_def, final_output=True)
    result = dict(measured, strict_pass=measured["pass"], legacy_calibrated_pass=legacy["pass"])
    yardstick_ok = _moe_yardstick_fixture_valid(floor_def) and _moe_yardstick_fixture_valid(floor_math)
    vs_bf16_ok = (
        _finite_metrics(vs_bf16_def)
        and _finite_metrics(vs_bf16_math)
        and vs_bf16_def["mean_cosine"] >= MOE_FINAL_VS_BF16_MIN_MEAN_COSINE
        and vs_bf16_math["mean_cosine"] >= MOE_FINAL_VS_BF16_MIN_MEAN_COSINE
    )
    safety_ok = (
        _finite_metrics(measured)
        and measured["mean_cosine"] >= MOE_FINAL_MIN_MEAN_COSINE
        and measured["relative_l2"] <= MOE_FINAL_MAX_REL_L2
        and measured["worst_cosine"] >= MOE_FINAL_MIN_WORST_COSINE
    )
    result["yardstick_valid"] = yardstick_ok
    result["vs_bf16_pass"] = vs_bf16_ok
    result["safety_pass"] = safety_ok
    result["pass"] = yardstick_ok and safety_ok and vs_bf16_ok
    return result


def _panel_summary(items):
    n = len(items)
    return {
        "cases": n,
        "mean_cosine": sum(m["mean_cosine"] for m in items) / n,
        "min_mean_cosine": min(m["mean_cosine"] for m in items),
        "mean_relative_l2": sum(m["relative_l2"] for m in items) / n,
        "max_relative_l2": max(m["relative_l2"] for m in items),
        "min_worst_cosine": min(m["worst_cosine"] for m in items),
    }


def moe_panel_gate(g2, bf16_def_yardstick, bf16_math_yardstick, vs_bf16, segment_replay):
    """Panel-wide MoE G2 verdict: strict segment replay + dual-BF16 Stage 30 parity."""
    cases = sorted(g2)
    valid_shape = (
        bool(cases)
        and set(bf16_def_yardstick) == set(cases)
        and set(bf16_math_yardstick) == set(cases)
        and set(vs_bf16) == set(cases)
        and set(segment_replay) == set(cases)
        and all(
            "30" in g2[c] and "30" in bf16_def_yardstick[c] and "30" in bf16_math_yardstick[c]
            and "bf16_def" in vs_bf16[c] and "bf16_math" in vs_bf16[c]
            and set(segment_replay[c]) == set(MOE_SEGMENT_KEYS)
            for c in cases
        )
    )
    if not valid_shape:
        return {
            "policy": MOE_CALIBRATION_POLICY,
            "pass": False,
            "checks": {"valid_shape": False},
        }
    nat_items = [g2[c]["30"] for c in cases]
    def_items = [bf16_def_yardstick[c]["30"] for c in cases]
    math_items = [bf16_math_yardstick[c]["30"] for c in cases]
    nat_finite = all(_finite_metrics(m) for m in nat_items)
    nat_summary = _panel_summary(nat_items)
    def_summary = _panel_summary(def_items)
    math_summary = _panel_summary(math_items)
    yardstick_valid = (
        all(_moe_yardstick_fixture_valid(d) and _moe_yardstick_fixture_valid(m)
            for d, m in zip(def_items, math_items))
        and def_summary["mean_cosine"] >= MOE_YARDSTICK_PANEL_MIN_MEAN_COSINE
        and math_summary["mean_cosine"] >= MOE_YARDSTICK_PANEL_MIN_MEAN_COSINE
        and def_summary["mean_relative_l2"] <= MOE_YARDSTICK_PANEL_MAX_MEAN_REL_L2
        and math_summary["mean_relative_l2"] <= MOE_YARDSTICK_PANEL_MAX_MEAN_REL_L2
    )
    segment_replay_pass = all(
        m.get("pass", False) and moe_segment_metrics(m)["pass"]
        for c in cases
        for m in segment_replay[c].values()
    )
    per_fixture_pass = all(
        g2[c]["30"].get("pass", False)
        and moe_final_fixture_metrics(
            g2[c]["30"],
            bf16_def_yardstick[c]["30"],
            bf16_math_yardstick[c]["30"],
            vs_bf16[c]["bf16_def"],
            vs_bf16[c]["bf16_math"],
        )["pass"]
        for c in cases
    )
    min_ref_mean_cos = min(def_summary["mean_cosine"], math_summary["mean_cosine"])
    max_ref_mean_rel = max(def_summary["mean_relative_l2"], math_summary["mean_relative_l2"])
    max_ref_max_rel = max(def_summary["max_relative_l2"], math_summary["max_relative_l2"])
    min_ref_min_cos = min(def_summary["min_mean_cosine"], math_summary["min_mean_cosine"])
    min_ref_min_wcos = min(def_summary["min_worst_cosine"], math_summary["min_worst_cosine"])
    checks = {
        "valid_shape": True,
        "yardstick_valid": yardstick_valid,
        "segment_replay_pass": segment_replay_pass,
        "per_fixture_pass": per_fixture_pass,
        "panel_mean_cosine_pass": (
            nat_finite and yardstick_valid
            and nat_summary["mean_cosine"] >= max(0.9995, min_ref_mean_cos - 0.00005)
        ),
        "panel_mean_rel_l2_pass": (
            nat_finite and yardstick_valid
            and nat_summary["mean_relative_l2"] <= max_ref_mean_rel + 0.002
        ),
        "panel_max_rel_l2_pass": (
            nat_finite and yardstick_valid
            and nat_summary["max_relative_l2"] <= max_ref_max_rel + 0.002
        ),
        "panel_min_cosine_pass": (
            nat_finite and yardstick_valid
            and nat_summary["min_mean_cosine"] >= min_ref_min_cos - 0.0003
        ),
        "panel_min_worst_cosine_pass": (
            nat_finite and yardstick_valid
            and nat_summary["min_worst_cosine"] >= min_ref_min_wcos - 0.05
        ),
    }
    return {
        "policy": MOE_CALIBRATION_POLICY,
        "pass": all(checks.values()),
        "checks": checks,
        "native": nat_summary,
        "bf16_def": def_summary,
        "bf16_math": math_summary,
    }


def run(args):
    import torch
    cfg = json.loads((args.snapshot / "config.json").read_text())
    family, width, cap = vision_profile(cfg)
    is_moe = family == MOE_FAMILY
    if is_moe:
        verify_moe_inventory(args.snapshot)
        if not args.native_only:
            moe_reference()
    args.tokens = args.tokens if args.tokens is not None else ([255,256,1024] if is_moe else [256,1024,4096])
    if len(set(args.tokens)) != len(args.tokens) or any(t > cap for t in args.tokens):
        raise ValueError(f"token fixtures must be unique and at most {cap}")
    if is_moe and not args.native_only:
        if args.fixture_manifest is None or set(args.tokens) != {255, 256, 1024}:
            raise ValueError("MoE G2 gate requires the real fixture manifest and 255/256/1024-token curves")
    cases, fixture_sha = fixture_cases(args.tokens, args.fixture_manifest, cap)
    tensors = read_visual(args.snapshot)
    spec, blob = pack_spec(cfg, tensors)
    lib = bind_vision_library(C.CDLL(str(args.library)))
    cudart = bind_cudart(C.CDLL("libcudart.so"))
    def check(rc):
        if rc: raise RuntimeError(f"native vision status {rc}")
    required, owner = Ledger(), C.c_void_p()
    tags = default_media_tags()
    check(lib.cuteafd_vision_required(C.byref(spec), C.byref(required)))
    try:
        check(lib.cuteafd_vision_create(
            C.byref(spec), 0, required.weights+required.scratch+required.blas_workspace,
            C.byref(tags), C.byref(owner),
        ))
        result = dict(checkpoint=str(args.snapshot), family=family, output_width=width, max_tokens=cap, sm=torch.cuda.get_device_capability(0), numerics=1,
            ledger=required.as_dict(), g2={}, bf16_yardstick={}, g3={}, encode_ms={},
            calibration_policy=MOE_CALIBRATION_POLICY if is_moe else FLASHNEXT_CALIBRATION_POLICY,
            packed_weights_sha256=hashlib.sha256(blob).hexdigest(),
            fixture_manifest_sha256=fixture_sha, fixture_shapes={k: [gh,gw] for k,(gh,gw,_) in cases.items()},
            fixture_rgb_sha256={k: hashlib.sha256(rgb.tobytes()).hexdigest() for k,(_,_,rgb) in cases.items()})
        if is_moe:
            result.update(bf16_math_yardstick={}, vs_bf16={}, segment_replay={}, moe_panel_gate=None)
        lut = normalization_lut()
        check(lib.cuteafd_vision_upload(owner, 0, blob, len(blob)))
        del blob
        model = None if args.native_only else reference_model(cfg, tensors)
        del tensors
        def encode(case, observing=False):
            gh, gw, rgb = cases[case]
            tokens = gh*gw//4
            out = np.empty((tokens,width), np.uint16); stages, errors = {}, []
            def observe(_ctx, stage, ptr, rows, width, _col):
                try:
                    if stage != 30:
                        a = np.empty((rows,width), np.float32)
                        check(cudart.cudaMemcpy(a.ctypes.data, ptr, a.nbytes, 2)); stages[stage] = a
                    return 0
                except BaseException as error:
                    errors.append(repr(error)); return 1
            callback = OBSERVER(observe) if observing else OBSERVER()
            started = time.perf_counter()
            check(lib.cuteafd_vision_encode(owner, rgb.ctypes.data, rgb.nbytes, lut.ctypes.data,
                gh, gw, out.ctypes.data, out.nbytes, callback, None))
            if errors: raise RuntimeError(errors)
            if is_moe and not np.isfinite((out.astype(np.uint32)<<16).view(np.float32)).all():
                raise ValueError("non-finite Qwen MoE native vision output")
            return out, stages, (time.perf_counter()-started)*1000
        saved = {}
        for case in cases:
            encode(case)
            native, stages, _ = encode(case, model is not None); saved[case] = native
            result.setdefault("output_sha256", {})[case] = hashlib.sha256(native.tobytes()).hexdigest()
            if model is None: continue
            gh, gw, rgb = cases[case]
            grid = torch.tensor([[1,gh,gw]], device="cuda")
            patches_t = torch.from_numpy(common.patches(rgb,lut)).cuda()
            native_30 = (native.astype(np.uint32)<<16).view(np.float32)
            refs, hooks = {}, []
            def hook(stage):
                def capture(_module, _input, output):
                    refs[stage] = output.detach().float().cpu().numpy()
                return capture
            def pre_hook(_module, inputs):
                refs[0] = inputs[0].detach().float().cpu().numpy()
            hooks.append(model.blocks[0].register_forward_pre_hook(pre_hook))
            hooks.append(model.merger.norm.register_forward_hook(hook(29)))
            for i, block in enumerate(model.blocks):
                if (i+1)%4==0 or i==26: hooks.append(block.register_forward_hook(hook(i+1)))
            rotary = model.rotary_emb if is_moe else model.rotary_pos_emb
            inv = rotary.inv_freq.detach().clone()
            try:
                with torch.no_grad():
                    ref = model(patches_t, grid).pooler_output.float().cpu().numpy()
                fp32_refs, refs = refs, {}
                measured = {str(stage): common.metrics(value,fp32_refs[stage]) for stage,value in stages.items()}
                measured["30"] = common.metrics(native_30, ref)
                model.bfloat16(); rotary.inv_freq = inv
                with torch.no_grad():
                    floor = model(patches_t, grid).pooler_output.float().cpu().numpy()
                bf16_def_refs, refs = refs, {}
                yardstick = {str(stage): common.metrics(value,fp32_refs[stage]) for stage,value in bf16_def_refs.items()}
                yardstick["30"] = common.metrics(floor, ref)
                floor_math = None
                if is_moe:
                    from torch.nn.attention import SDPBackend, sdpa_kernel
                    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                        floor_math = model(patches_t, grid).pooler_output.float().cpu().numpy()
                    bf16_math_refs, refs = refs, {}
                    math_yardstick = {str(stage): common.metrics(value,fp32_refs[stage]) for stage,value in bf16_math_refs.items()}
                    math_yardstick["30"] = common.metrics(floor_math, ref)
                for h in hooks: h.remove()
                hooks.clear()
                if is_moe:
                    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
                        get_vision_attention_seqlens,
                        get_vision_position_ids,
                    )
                    pos_ids = get_vision_position_ids(grid, model.config.spatial_merge_size)
                    cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid, model.config)
                    pos_emb = rotary(torch.empty((1,), device="cuda", dtype=torch.bfloat16), pos_ids)
                    seg_results = {"0": moe_segment_metrics(common.metrics(stages[0], bf16_math_refs[0]))}
                    with torch.no_grad(), sdpa_kernel(SDPBackend.MATH):
                        for s0, s1 in MOE_SEGMENTS:
                            h = torch.from_numpy(stages[s0]).cuda().bfloat16()
                            for b in range(s0, s1):
                                h = model.blocks[b](h, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, position_embeddings=pos_emb)
                            seg_results[f"{s0}->{s1}"] = moe_segment_metrics(common.metrics(stages[s1], h.float().cpu().numpy()))
                        h27 = torch.from_numpy(stages[27]).cuda().bfloat16()
                        h29 = model.merger.norm(h27)
                        h30 = model.merger(h27)
                        seg_results["27->29"] = moe_segment_metrics(common.metrics(stages[29], h29.float().cpu().numpy()))
                        seg_results["27->30"] = moe_segment_metrics(common.metrics(native_30, h30.float().cpu().numpy()))
                if args.dump_stages is not None:
                    args.dump_stages.mkdir(parents=True, exist_ok=True)
                    extra = dict(bf16_math_30=floor_math) if floor_math is not None else {}
                    np.savez(args.dump_stages / f"stages-{case}.npz",
                        **{f"native_{stage}": value for stage, value in stages.items()},
                        **{f"fp32_{stage}": value for stage, value in fp32_refs.items()},
                        **{f"bf16_{stage}": value for stage, value in bf16_def_refs.items()},
                        native_30=native_30, fp32_30=ref, bf16_30=floor, **extra)
                result["bf16_yardstick"][case] = yardstick
                if is_moe:
                    vs_def = common.metrics(native_30, floor)
                    vs_math = common.metrics(native_30, floor_math)
                    result["bf16_math_yardstick"][case] = math_yardstick
                    result["vs_bf16"][case] = {
                        "bf16_def": vs_def,
                        "bf16_math": vs_math,
                        "bf16_def_vs_math": common.metrics(floor, floor_math),
                    }
                    result["segment_replay"][case] = seg_results
                    g2_case = {stage: calibrated_metrics(value, yardstick[stage], final_output=False)
                               for stage, value in measured.items() if stage != "30"}
                    g2_case["30"] = moe_final_fixture_metrics(
                        measured["30"], yardstick["30"], math_yardstick["30"], vs_def, vs_math
                    )
                    result["g2"][case] = g2_case
                else:
                    result["g2"][case] = {stage: calibrated_metrics(value, yardstick[stage], final_output=stage=="30")
                                          for stage, value in measured.items()}
            finally:
                for h in hooks: h.remove()
                model.float(); rotary.inv_freq.copy_(inv)
            event = dict(event="G2", fixture=case, tokens=gh*gw//4, stages=result["g2"][case])
            if is_moe:
                event["segment_replay_pass"] = all(m["pass"] for m in result["segment_replay"][case].values())
                event["vs_bf16"] = result["vs_bf16"][case]
            print(json.dumps(event), flush=True)
        initial = Ledger(); check(lib.cuteafd_vision_get_ledger(owner,C.byref(initial)))
        def cuda_memory():
            free,total = C.c_size_t(),C.c_size_t()
            check(cudart.cudaMemGetInfo(C.byref(free),C.byref(total)))
            return dict(free=free.value,total=total.value,
                        cuda_free_scope="raw cudaMemGetInfo; GB10 under-reports reclaimable page cache")
        before = cuda_memory()
        for repeat in range(3):
            for case in reversed(cases) if repeat%2 else cases:
                native, _, elapsed = encode(case)
                result["encode_ms"].setdefault(case,[]).append(elapsed)
                result["g3"][case] = result["g3"].get(case,True) and bool(np.array_equal(native,saved[case]))
        final = Ledger(); check(lib.cuteafd_vision_get_ledger(owner,C.byref(final)))
        result["initial_ledger"],result["final_ledger"] = initial.as_dict(),final.as_dict()
        result.update(common.allocation_metrics(initial,final,before,cuda_memory(),result["sm"]))
        if is_moe and result["g2"]:
            result["moe_panel_gate"] = moe_panel_gate(
                result["g2"],
                result["bf16_yardstick"],
                result["bf16_math_yardstick"],
                result["vs_bf16"],
                result["segment_replay"],
            )
            result["g2_pass"] = bool(result["moe_panel_gate"]["pass"])
        else:
            result["g2_pass"] = bool(result["g2"]) and all(m["pass"] for stages in result["g2"].values() for m in stages.values())
        result["g3_pass"] = all(result["g3"].values())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result,indent=2)+"\n")
        return 0 if result["no_encode_device_allocation"] and result["g3_pass"] and (args.native_only or result["g2_pass"]) else 1
    finally:
        if owner.value:
            check(lib.cuteafd_vision_destroy(owner))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot","library","output"): p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--tokens",type=int,nargs="+",choices=(255,256,1024,2048,4096),default=None)
    p.add_argument("--fixture-manifest",type=Path,help="pinned generate-media-fixtures or G6 manifest (required for MoE G2)")
    p.add_argument("--dump-stages",type=Path,help="diagnostic-only native/FP32/BF16 observer arrays")
    p.add_argument("--native-only",action="store_true")
    raise SystemExit(run(p.parse_args()))
