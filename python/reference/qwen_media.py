"""Pinned official Qwen vision arithmetic and native-id M-RoPE for media goldens."""
from __future__ import annotations

import hashlib
import io
import importlib
import json
from pathlib import Path
import subprocess
import types

from fidelity_media import publish_immutable, read_fixture, validate_media, write_features
from fidelity_windows import canonical

TRANSFORMERS_REVISION = "62d7ebd7de4938e072b7aaeb881593b79dc56835"
MODELING_SHA256 = "2a44aeadb215acbb5c75939fcc97e9f14bccff5a51c232826427594993f6a760"
IMAGE_ID, START_ID, END_ID = 248056, 248053, 248054
WIDTH = 2560
PROCESSOR_SOURCES = {
    "models.qwen2_vl.image_processing_pil_qwen2_vl": "f7403c897abd3c0b3ed678a3a208233cb4ab21fc030d45b8e16e6153de6a4e87",
    "image_utils": "24e1b8f65481a87f2d294473b238fe7ac3a5dbdf8fe64c4efac72a3616c66437",
    "image_transforms": "260fd1b2d3b23811f6be81da20777105d522c0213030580e6cf717a34492ef3b",
    "image_processing_backends": "5f3176903638125ee01af36e8c74741a7bab19581f3c13349a775b093cb1bbb0",
    "image_processing_utils": "3328a0e2b38e272e824cad64a50d3e84206dab13d31b96104afa6459e149f7c1",
    "image_processing_base": "c37174598b741995c505ff315c1562e8a7e9e0a216cad53a56615e103af0327a",
    "processing_utils": "53ffe4236eca38eea4142315c0b98bfebc18859812df620b136bac928723d6b5",
    "models.qwen4_exp.configuration_qwen4_exp": "b78132d8cd935437208ee281fa4569b771a63fcb58ebffe84f3e62f5b86235ca",
}


MOE_FAMILY = "qwen4_moe"
MOE_LOCK = Path(__file__).with_name("families") / MOE_FAMILY / "reference-lock.json"


def vision_profile(config):
    """Select only known Qwen tower geometry; never infer it from output width alone."""
    if config.get("model_type") == "qwen4_moe":
        expected = ("Qwen4MoeForConditionalGeneration", ("qwen4_moe_vision",), 2048)
        family, cap = MOE_FAMILY, 1024
    elif config.get("model_type") == "qwen4_exp":
        expected = ("Qwen4ExpForConditionalGeneration", ("qwen4_exp", "qwen4_exp_vision"), WIDTH)
        family, cap = "qwen4", 4096
    else:
        raise ValueError("unsupported official Qwen architecture")
    arch, vision_type, width = expected
    vision, text = config["vision_config"], config["text_config"]
    if (config.get("architectures") != [arch] or vision.get("model_type") not in vision_type
            or vision.get("out_hidden_size") != width or text.get("hidden_size") != width
            or text.get("hc_count", 4) != 4
            or (config.get("image_token_id"), config.get("vision_start_token_id"),
                config.get("vision_end_token_id")) != (IMAGE_ID, START_ID, END_ID)):
        raise ValueError("unsupported official Qwen tower/LM geometry")
    return family, width, cap


def family_geometry(family):
    if family == "qwen4":
        return WIDTH, 4096
    if family == MOE_FAMILY:
        return 2048, 1024
    raise ValueError("unsupported official Qwen media family")


def moe_lock():
    return json.loads(MOE_LOCK.read_text())


def verify_moe_snapshot(snapshot):
    from checkpoint_tokenizer import tokenizer_identity
    lock = moe_lock()
    if snapshot.name != lock["snapshot_revision"]:
        raise ValueError("Qwen MoE media requires the official snapshot revision")
    for name, expected in lock["snapshot_files"].items():
        if hashlib.sha256((snapshot / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Qwen MoE media snapshot source differs: {name}")
    if vision_profile(json.loads((snapshot / "config.json").read_text()))[0] != MOE_FAMILY:
        raise ValueError("Qwen MoE media requires the official MoE architecture")
    proc_cfg = json.loads((snapshot / "processor_config.json").read_text())
    pre_cfg = json.loads((snapshot / "preprocessor_config.json").read_text())
    expected_map = {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}
    if (proc_cfg.get("processor_class") != "Qwen4VLProcessor"
            or proc_cfg.get("auto_map") != expected_map
            or pre_cfg.get("processor_class") != "Qwen4VLProcessor"
            or pre_cfg.get("auto_map") != expected_map):
        raise ValueError("Qwen MoE media requires pinned Qwen4VLProcessor configuration")
    if "class Qwen4VLProcessor" not in (snapshot / "processing_qwen4.py").read_text():
        raise ValueError("Qwen MoE media processing_qwen4.py lacks Qwen4VLProcessor")
    identity = tokenizer_identity(snapshot)
    expected = {name: lock["snapshot_files"][name] for name in
                ("encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model", "tokenizer_config.json")}
    if identity.get("tokenizer_files") != expected:
        raise ValueError("Qwen MoE native tokenizer sources differ")
    return identity


def verify_moe_inventory(snapshot):
    # Reuse the text reference's exact index, header digest and file-extent checks.
    # Whole-shard payload hashes are checked by the full-model golden, not by the
    # tower-only exporter (which reads only official visual tensors).
    from families.qwen4_moe.golden import checkpoint
    return checkpoint(snapshot, full_weights=False)


def moe_reference():
    import torch
    import transformers
    lock = moe_lock()
    if (str(torch.__version__), torch.version.cuda, transformers.__version__) != (
            lock["torch_version"], lock["torch_cuda"], lock["transformers_version"]):
        raise ValueError("Qwen MoE media requires pinned vendor Torch, CUDA and Transformers")
    root = Path(transformers.__file__).resolve().parent
    for name, expected in lock["transformers_files"].items():
        actual = root / name
        if hashlib.sha256(actual.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Qwen MoE media source differs: {name}")
    from transformers.models.qwen4_moe import modeling_qwen4_moe as ref
    if Path(ref.__file__).resolve() != root / "models/qwen4_moe/modeling_qwen4_moe.py":
        raise ValueError("Qwen MoE media modeling import differs")
    for rel in (
        "models/qwen4_moe/configuration_qwen4_moe.py",
        "models/qwen2_vl/image_processing_pil_qwen2_vl.py",
        "image_utils.py",
        "image_transforms.py",
        "image_processing_backends.py",
        "image_processing_utils.py",
        "image_processing_base.py",
        "processing_utils.py",
        "vision_utils.py",
    ):
        mod_name = "transformers." + rel.removesuffix(".py").replace("/", ".")
        module = importlib.import_module(mod_name)
        if Path(module.__file__).resolve() != root / rel:
            raise ValueError(f"Qwen MoE media imported {mod_name} differs")
    return ref


def family_reference(family):
    family_geometry(family)
    return official_reference() if family == "qwen4" else moe_reference()


def family_model(ref, family, kind):
    family_geometry(family)
    return getattr(ref, ("Qwen4Exp" if family == "qwen4" else "Qwen4Moe") + kind)


def locked_moe_feature_identity():
    lock = moe_lock()
    files = lock["snapshot_files"]
    tokenizer_files = {name: files[name] for name in
                       ("encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model", "tokenizer_config.json")}
    tokenizer_sha = hashlib.sha256(json.dumps(tokenizer_files, sort_keys=True,
                                             separators=(",", ":")).encode()).hexdigest()
    return {"snapshot_revision": lock["snapshot_revision"],
            "transformers_revision": lock["transformers_revision"],
            "modeling_sha256": lock["transformers_files"]["models/qwen4_moe/modeling_qwen4_moe.py"],
            "config_sha256": files["config.json"],
            "tokenizer_kind": "checkpoint_python", "tokenizer_files": tokenizer_files,
            "tokenizer_sha256": tokenizer_sha,
            "preprocessor_sha256": files["preprocessor_config.json"],
            "processor_sha256": files["processor_config.json"],
            "processing_sha256": files["processing_qwen4.py"],
            "video_preprocessor_sha256": files["video_preprocessor_config.json"]}


def moe_feature_identity(snapshot):
    identity = verify_moe_snapshot(snapshot)
    moe_reference()
    expected = locked_moe_feature_identity()
    if any(expected.get(k) != v for k, v in identity.items()):
        raise ValueError("Qwen MoE media tokenizer identity differs")
    return expected


def verify_sources(ref):
    """Check actual imports and their clean checkout before claiming a full revision."""
    source = Path(ref.__file__).resolve()
    root = source.parents[2]
    checkout = root.parent.parent
    try:
        revision = subprocess.check_output(["git", "-C", str(checkout), "rev-parse", "HEAD"], text=True, timeout=10).strip()
        changes = subprocess.check_output(["git", "-C", str(checkout), "status", "--porcelain",
                                           "--untracked-files=no"], text=True, timeout=10)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as error:
        raise ValueError("Qwen media requires the pinned Transformers source checkout") from error
    if revision != TRANSFORMERS_REVISION or changes:
        raise ValueError("Qwen media requires the clean pinned Transformers source checkout")
    for name, expected in PROCESSOR_SOURCES.items():
        module = importlib.import_module("transformers." + name)
        actual = Path(module.__file__).resolve()
        if actual != root / (name.replace(".", "/") + ".py") or hashlib.sha256(actual.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Qwen media requires the pinned imported {name} source")
    # The PIL smart-resize implementation is copied from the Torchvision variant;
    # check its source too without importing the optional Torchvision dependency.
    copied = root / "models/qwen2_vl/image_processing_qwen2_vl.py"
    if hashlib.sha256(copied.read_bytes()).hexdigest() != "4e1da45f9e7e157ca08aa88243fcc1495ea6a333e40e0c5035ef17ef2747a97d":
        raise ValueError("Qwen media requires the pinned Qwen image processor source")


def official_reference():
    from transformers.models.qwen4_exp import modeling_qwen4_exp as ref
    digest = hashlib.sha256(Path(ref.__file__).read_bytes()).hexdigest()
    if digest != MODELING_SHA256:
        raise ValueError("Qwen media requires the pinned modeling_qwen4_exp.py")
    verify_sources(ref)
    return ref


def snapshot_identity(snapshot, family="qwen4"):
    family_geometry(family)
    if family == MOE_FAMILY:
        return moe_feature_identity(snapshot)
    ref = official_reference()
    return {"snapshot_revision": snapshot.name,
            "transformers_revision": TRANSFORMERS_REVISION,
            "modeling_sha256": hashlib.sha256(Path(ref.__file__).read_bytes()).hexdigest(),
            **{key + "_sha256": hashlib.sha256((snapshot / filename).read_bytes()).hexdigest()
               for key, filename in (("config", "config.json"), ("tokenizer", "tokenizer.json"),
                                     ("preprocessor", "preprocessor_config.json"))}}


def validate_window(window, family="qwen4"):
    """Reject cache keys, other families' ids, unbound placeholders and malformed brackets."""
    tokens, spans = window["tokens"], window.get("media", [])
    validate_media(spans, tokens, window["roles"], window["score_from"])
    _, cap = family_geometry(family)
    covered = set()
    starts, ends = [], []
    for span in spans:
        if span["kind"] != "image":
            raise ValueError("Qwen media export supports images only")
        start, end = span["start"], span["start"] + span["len"]
        if (start == 0 or end >= len(tokens) or tokens[start - 1] != START_ID
                or tokens[end] != END_ID or any(t != IMAGE_ID for t in tokens[start:end])):
            raise ValueError("Qwen image span requires native 248053/248056/248054 ids")
        if span["len"] > cap:
            raise ValueError(f"Qwen image span exceeds the {cap}-token cap")
        covered.update(range(start, end))
        starts.append(start - 1)
        ends.append(end)
    if family == MOE_FAMILY and 248057 in tokens:
        raise ValueError("Qwen MoE media export supports images only")
    if ({i for i, t in enumerate(tokens) if t == IMAGE_ID} != covered
            or [i for i, t in enumerate(tokens) if t == START_ID] != starts
            or [i for i, t in enumerate(tokens) if t == END_ID] != ends):
        raise ValueError("Qwen native image tokens differ from the pinned span list")
    return spans


def rope_positions(window, snapshot, *, device="cuda", family="qwen4"):
    """Use the official multimodal indexing methods without constructing the full LM."""
    import torch
    ref = family_reference(family)
    spans = validate_window(window, family)
    if family == MOE_FAMILY:
        verify_moe_snapshot(snapshot)
    config = json.loads((snapshot / "config.json").read_text())
    if (config.get("image_token_id"), config.get("vision_start_token_id"),
            config.get("vision_end_token_id")) != (IMAGE_ID, START_ID, END_ID):
        raise ValueError("unsupported Qwen native image ids")
    if config["vision_config"]["spatial_merge_size"] != 2:
        raise ValueError("unsupported Qwen spatial merge size")
    owner = types.SimpleNamespace(config=types.SimpleNamespace(
        vision_config=types.SimpleNamespace(spatial_merge_size=2)))
    model_class = family_model(ref, family, "Model")
    owner.get_vision_position_ids = types.MethodType(model_class.get_vision_position_ids, owner)
    ids = torch.tensor([window["tokens"]], dtype=torch.long, device=device)
    modality = torch.zeros_like(ids)
    for span in spans:
        modality[:, span["start"]:span["start"] + span["len"]] = 1
    grids = torch.tensor([s["grid"] for s in spans], dtype=torch.long, device=device).reshape(-1, 3)
    vision_positions, _ = model_class.get_rope_index(owner, ids, modality, image_grid_thw=grids)
    # Generation's four-row contract: causal/text row indices, then official T/H/W.
    text_positions = torch.arange(ids.shape[1], device=device).view(1, 1, -1)
    return torch.cat([text_positions, vision_positions], dim=0)


def inject_single_width_embeddings(embedding, window, features, *, family="qwen4"):
    """Replace single-width embeddings in place; caller keeps untouched native ids for PLE."""
    import torch
    width, _ = family_geometry(family)
    if embedding.shape != (1, len(window["tokens"]), width):
        raise ValueError("unsupported Qwen embedding/HC geometry")
    for span in validate_window(window, family):
        value = features[span["key"]]
        if value.shape != (span["len"], width) or value.dtype != torch.bfloat16 or not torch.isfinite(value).all():
            raise ValueError("invalid Qwen BF16 feature shape/dtype/values")
        embedding[0, span["start"]:span["start"] + span["len"]].copy_(value.to(embedding.device))
    return embedding


def inject_embeddings(embedding, window, features, hc_count, *, family="qwen4"):
    """Replace single-width embeddings first; PLE still receives the untouched native ids."""
    if hc_count != 4:
        raise ValueError("unsupported Qwen embedding/HC geometry")
    return inject_single_width_embeddings(embedding, window, features, family=family).repeat(1, 1, hc_count)


def load_tower(snapshot, family="qwen4"):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig
    width, _ = family_geometry(family)
    if family == MOE_FAMILY:
        verify_moe_inventory(snapshot)
    ref = family_reference(family)
    config = AutoConfig.from_pretrained(snapshot).vision_config
    if (config.hidden_size, config.out_hidden_size, config.depth, config.num_heads,
            config.spatial_merge_size) != (1152, width, 27, 16, 2):
        raise ValueError("unsupported official Qwen tower geometry")
    config._attn_implementation = "sdpa"
    default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        model = family_model(ref, family, "VisionModel")(config)
        if family == MOE_FAMILY:
            inv = model.rotary_emb.inv_freq.detach().clone()
        model.to(torch.bfloat16)
        if family == MOE_FAMILY:
            model.rotary_emb.inv_freq = inv
    finally:
        torch.set_default_dtype(default)
    expected = dict(model.named_parameters())
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    names = {name for name in index if name.startswith("model.visual.")}
    if names != {"model.visual." + name for name in expected} or len(names) != 333:
        raise ValueError("official Qwen tower tensor set differs (expected 333 parameters)")
    with torch.no_grad():
        for shard in sorted({index[name] for name in names}):
            with safe_open(str(snapshot / shard), framework="pt", device="cpu") as reader:
                for name in sorted(n for n in names if index[n] == shard):
                    key = name.removeprefix("model.visual.")
                    value = reader.get_tensor(name)
                    if value.dtype != torch.bfloat16 or value.shape != expected[key].shape:
                        raise ValueError(f"official Qwen tower tensor dtype/shape differs: {name}")
                    expected[key].copy_(value)
    return model.cuda().eval()


def processor(snapshot, family="qwen4"):
    _, cap = family_geometry(family)
    if family == MOE_FAMILY:
        verify_moe_snapshot(snapshot)
    family_reference(family)
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    config = json.loads((snapshot / "preprocessor_config.json").read_text())
    config.pop("image_processor_type", None)
    config.pop("processor_class", None)
    config.pop("auto_map", None)
    limit = cap * config["patch_size"] ** 2 * config["merge_size"] ** 2
    size = config.get("size", {})
    config["max_pixels"] = min(config.get("max_pixels", size.get("longest_edge", limit)), limit)
    return Qwen2VLImageProcessorPil(**config)


def encode_span(model, image_processor, root, span, *, family="qwen4"):
    width, _ = family_geometry(family)
    import sys
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from transformers.image_utils import load_image
    with Image.open(io.BytesIO(read_fixture(root, span))) as source:
        # Official load_image applies EXIF orientation, then drops alpha to RGB.
        prepared = image_processor(images=load_image(source), return_tensors="pt")
    if prepared["image_grid_thw"].tolist() != [span["grid"]]:
        raise ValueError("official Qwen PIL processor grid differs from engine span")
    invariant = sys.modules.get("shape_invariant")
    linear, einsum = F.linear, torch.einsum
    if invariant is not None:
        F.linear, torch.einsum = invariant._linear, invariant._einsum
    try:
        with torch.inference_mode(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            output = model(prepared["pixel_values"].cuda().to(torch.bfloat16),
                           prepared["image_grid_thw"].cuda(), return_dict=True)
            features = output.pooler_output
    finally:
        F.linear, torch.einsum = linear, einsum
    if features.shape != (span["len"], width) or features.dtype != torch.bfloat16 or not torch.isfinite(features).all():
        raise ValueError("invalid official Qwen tower feature rows")
    return features.cpu()


def window_features(args, manifest):
    import torch
    root = args.media_root or args.windows.parent
    family = manifest["family"]
    if family == MOE_FAMILY:
        if getattr(args, "tower_dtype", "bf16") != "bf16":
            raise ValueError("Qwen MoE media exports BF16 features only")
        if manifest["checkpoint"] != moe_lock()["checkpoint"]:
            raise ValueError("Qwen MoE media checkpoint identity differs")
    identity = snapshot_identity(args.snapshot, family)
    if family == MOE_FAMILY and manifest.get("tokenizer_sha256") != identity["tokenizer_sha256"]:
        raise ValueError("Qwen MoE media manifest tokenizer differs")
    for window in manifest["windows"]:
        validate_window(window, family)
    model, image_processor = load_tower(args.snapshot, family), processor(args.snapshot, family)
    features, bindings, entries = {}, {}, []
    try:
        for window in manifest["windows"]:
            for span in window.get("media", []):
                binding = (span["grid"], span["fixture"])
                if span["key"] in features:
                    if bindings[span["key"]] != binding:
                        raise ValueError("one Qwen media key binds different fixtures/grids")
                    continue
                output = encode_span(model, image_processor, root, span, family=family)
                bindings[span["key"]], features[span["key"]] = binding, output
                if args.media_features_out and not getattr(args, "_prefix_probe", False):
                    entries.append(write_features(args.media_features_out, span,
                        output.contiguous().view(torch.uint16).numpy(), tower_dtype="bf16", identity=identity))
    finally:
        del model
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    if args.media_features_out and not getattr(args, "_prefix_probe", False):
        index = {"schema": "cuteafd.media.features.index/1", "family": family,
                 "checkpoint": manifest["checkpoint"], "tokenizer_sha256": identity["tokenizer_sha256"],
                 "set_sha256": manifest["set_sha256"], "features": [entry["key"] for entry in entries]}
        path = args.media_features_out / "features.json"
        encoded = canonical(index) + b"\n"
        publish_immutable(path, encoded)
    return features, identity
