#!/usr/bin/env python3
"""Official Qwen4-35B-A3B-FP8 text reference, with an offline CPU preflight.

--check-only checks the checkpoint headers, vendor code, kernel and tokenizer.
--full-weights also reads and verifies every weight byte (mandatory for inference).
--pilot generates a diagnostic continuation for the published tokenizer example.
--windows scores a sealed text manifest with the official full-sequence forward.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from contextlib import nullcontext
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from families.qwen4_moe import mtp_oracle
from checkpoint_tokenizer import load_tokenizer, tokenizer_identity
from fidelity_media import require_media_flag
from fidelity_windows import canonical, finish_golden, load_set, validate_reference, verify_snapshot, write_scored_logits

LOCK = json.loads(Path(__file__).with_name("reference-lock.json").read_text())
EXAMPLE = "Write a Python function to merge two sorted linked lists. <think>"
EXAMPLE_IDS = LOCK["pilot_input_ids"]


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_files(root, expected):
    for name, digest in expected.items():
        if sha256(root / name) != digest:
            raise ValueError(f"source digest mismatch: {name}")


def checkpoint(snapshot, full_weights):
    if snapshot.name != LOCK["snapshot_revision"]:
        raise ValueError("snapshot directory must carry the official revision")
    verify_files(snapshot, LOCK["snapshot_files"])
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    if {p.name for p in snapshot.glob("*.safetensors")} != set(LOCK["shards"]):
        raise ValueError("shards differ from the official LFS inventory")
    header_digest, counts = hashlib.sha256(), Counter()
    tensors = {}
    for name in sorted(LOCK["shards"]):
        path = snapshot / name
        with path.open("rb") as f:
            width = int.from_bytes(f.read(8), "little")
            if not 0 < width <= 100_000_000:
                raise ValueError(f"invalid safetensors header length: {name}")
            raw = f.read(width)
        header_digest.update(f"{name}:{path.stat().st_size}:{hashlib.sha256(raw).hexdigest()}\n".encode())
        header = json.loads(raw)
        header.pop("__metadata__", None)
        if tensors.keys() & header.keys():
            raise ValueError(f"duplicate tensor in {name}")
        tensors.update(dict.fromkeys(header, name))
        counts.update(v["dtype"] for v in header.values())
    if header_digest.hexdigest() != LOCK["headers_sha256"] or tensors != index:
        raise ValueError("checkpoint headers or file extents differ from the official reference")
    if full_weights:
        verify_files(snapshot, LOCK["shards"])
    native = tokenizer_identity(snapshot)
    expected_tokenizer = {name: LOCK["snapshot_files"][name] for name in
                          ["encoding_qwen4.py", "tokenization_qwen4.py", "tiktoken.model", "tokenizer_config.json"]}
    if native.get("tokenizer_files") != expected_tokenizer:
        raise ValueError("unexpected tokenizer implementation or additional resources")
    return {"checkpoint": LOCK["checkpoint"], "snapshot_revision": snapshot.name,
            "config_sha256": LOCK["snapshot_files"]["config.json"], **native,
            "headers_sha256": header_digest.hexdigest(), "shards": len(LOCK["shards"]),
            "tensor_dtypes": dict(counts), "weight_payloads_verified": full_weights}


def runtime(kernel):
    import torch
    import transformers
    from transformers import Qwen4MoeForConditionalGeneration

    if (str(torch.__version__), torch.version.cuda, transformers.__version__) != (
            LOCK["torch_version"], LOCK["torch_cuda"], LOCK["transformers_version"]):
        raise ValueError("reference requires the pinned vendor Torch, CUDA and Transformers")
    verify_files(Path(transformers.__file__).parent, LOCK["transformers_files"])
    verify_files(kernel, {"metadata.json": LOCK["kernel_metadata_sha256"]})
    metadata = json.loads((kernel / "metadata.json").read_bytes())
    files = metadata["digest"]["files"]
    verify_files(kernel, {name: base64.b64decode(digest, validate=True).hex() for name, digest in files.items()})
    if {str(p.relative_to(kernel)) for p in kernel.rglob("*.py")} != {name for name in files if name.endswith(".py")}:
        raise ValueError("unexpected Python sources in finegrained-fp8 kernel")
    os.environ["LOCAL_KERNELS"] = f"kernels-community/finegrained-fp8={kernel.resolve()}"
    return {"reference": Qwen4MoeForConditionalGeneration.__name__,
            "transformers_revision": LOCK["transformers_revision"], "kernel_revision": LOCK["kernel_revision"],
            "kernel_metadata_sha256": LOCK["kernel_metadata_sha256"], "reference_image": LOCK["reference_image"],
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "packages": {p: importlib.metadata.version(p) for p in
                         ("transformers", "kernels", "tokenizers", "tiktoken", "accelerate", "safetensors")}}


def example(tokenizer):
    ids = tokenizer.apply_chat_template([{"role": "user", "content": EXAMPLE}], tools=[],
        tokenize=True, add_generation_prompt=True, reasoning_effort="high", preserve_thinking=True)
    if ids != EXAMPLE_IDS:
        raise ValueError("native chat encoding differs from the official README-tokenizer.md example")
    return ids


def model_from_snapshot(snapshot):
    import torch
    from transformers import Qwen4MoeForConditionalGeneration
    from transformers.integrations.finegrained_fp8 import FP8Embedding, FP8Experts, load_finegrained_fp8_kernel
    from transformers.integrations.deepgemm import is_deepgemm_loadable

    if is_deepgemm_loadable():
        raise ValueError("this source pin covers the finegrained-fp8 Triton path only")
    load_finegrained_fp8_kernel()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, info = Qwen4MoeForConditionalGeneration.from_pretrained(snapshot, local_files_only=True,
        device_map={"": "cuda:0"}, dtype="auto", attn_implementation="eager", experts_implementation="eager",
        use_kernels=False, output_loading_info=True)
    if any(info.values()) or model.hf_quantizer.quantization_config.dequantize:
        raise ValueError(f"incomplete or dequantized official FP8 load: {info}")
    layers = model.model.language_model.layers
    for layer in layers:
        expert = layer.mlp.experts
        if (not isinstance(expert, FP8Experts) or expert.activation_scheme != "dynamic"
                or tuple(expert.block_size) != (128, 128)
                or any(w.dtype != torch.float8_e4m3fn for w in (expert.gate_up_proj, expert.down_proj))
                or any(s.dtype != torch.float32 for s in (expert.gate_up_proj_scale_inv, expert.down_proj_scale_inv))):
            raise ValueError("loaded routed experts differ from native FP8 block weights and F32 scales")
    ple = layers[1].ple.ple_embedding.ngram_embedding
    if (len(layers) != 40 or not isinstance(ple, FP8Embedding) or ple.weight.dtype != torch.float8_e4m3fn
            or ple.weight_scale.dtype != torch.bfloat16):
        raise ValueError("native FP8 PLE table or decoder topology differs")
    return model.eval()


def score_window(model, window, out, *, snapshot=None, media=False, features=None):
    import torch
    ids = torch.tensor([window["tokens"]], dtype=torch.long, device="cuda")
    spans = window.get("media", []) if media else []
    if spans:
        import qwen_media
        qwen_media.validate_window(window, "qwen4_moe")
        if snapshot is None or features is None:
            raise ValueError("media scoring requires snapshot and official BF16 features")
        positions = qwen_media.rope_positions(window, snapshot, device="cuda", family="qwen4_moe")
        modality = torch.zeros_like(ids)
        for span in spans:
            modality[:, span["start"]:span["start"] + span["len"]] = 1
        grids = torch.tensor([span["grid"] for span in spans], dtype=torch.long, device="cuda").reshape(-1, 3)
        official_positions, _ = model.model.get_rope_index(ids, mm_token_type_ids=modality, image_grid_thw=grids)
        if not torch.equal(positions[1:], official_positions):
            raise ValueError("qwen_media M-RoPE positions differ from Qwen4MoeModel.get_rope_index")
        embeds = model.get_input_embeddings()(ids).clone()
        qwen_media.inject_single_width_embeddings(embeds, window, features, family="qwen4_moe")
        # Pass single-width BF16 inputs_embeds + 4-row M-RoPE position_ids + untouched native
        # ple_input_ids directly to language_model so PLE hashes native token ids and HC repeat
        # happens inside Qwen4MoeTextModel.forward without triggering reverse_embedding.
        hidden = model.model.language_model(
            input_ids=None, inputs_embeds=embeds, position_ids=positions,
            ple_input_ids=ids, use_cache=False).last_hidden_state
        logits = model.lm_head(hidden)[0]
    else:
        logits = model(input_ids=ids, use_cache=False).logits[0]
    if tuple(logits.shape) != (len(window["tokens"]), 248320):
        raise ValueError("official full head returned an unexpected extent")
    # Each position records the prediction made immediately before that token.
    scored = logits[window["score_from"] - 1:-1].float().cpu().numpy()
    return write_scored_logits(out, window, scored)


def score_windows(model, manifest, out, identity, source, *, snapshot=None, media=False, features=None):
    started = time.monotonic()
    rows, windows = [], {}
    for w in manifest["windows"]:
        rows.append(score_window(model, w, out, snapshot=snapshot, media=media, features=features))
        windows[w["id"]] = {"tokens": len(w["tokens"]),
                            "tokens_sha256": hashlib.sha256(canonical(w["tokens"])).hexdigest()}
    proof = dict(schema="cuteafd.reference.official-full/1", family=manifest["family"], set_sha256=manifest["set_sha256"],
                 snapshot_identity=identity, tiling=False, head="full-length", windows=windows, layers=40, completed_layers=40)
    meta = dict(geometry="official-full", official_full=proof, snapshot_identity=identity, attention="eager",
                source_pin=source, reference=source["reference"], mtp=False, use_cache=False, seconds=time.monotonic() - started)
    validate_reference({**meta, "windows": rows}, manifest)
    finish_golden(out, manifest, rows, **meta)


def run(args):
    import torch
    if args.capture_mtp_inputs and not args.pilot:
        raise ValueError("MTP input capture requires the exact local greedy pilot")
    if not args.check_only:
        if not args.out or args.out.exists():
            raise ValueError("reference generation requires a new output directory")
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
            raise ValueError("official FP8 inference requires an FP8-capable CUDA device")
    identity = checkpoint(args.snapshot, args.full_weights or not args.check_only)
    source = runtime(args.kernel)
    tokenizer = load_tokenizer(args.snapshot)
    prompt = example(tokenizer)
    receipt = {"snapshot_identity": identity, "source_pin": source,
               "prompt_source": "official README-tokenizer.md text-only example",
               "mtp": False, "prompt_ids": prompt, "reasoning_effort": "high", "preserve_thinking": True}
    if args.check_only:
        return {"mode": "cpu-preflight", **receipt}
    manifest, media, features = None, False, None
    if args.windows:
        manifest = load_set(args.windows, "qwen4_moe")
        media = require_media_flag(manifest, getattr(args, "media", False), "qwen4_moe",
                                   implemented_families=("qwen4_moe",))
        if manifest["checkpoint"] != LOCK["checkpoint"] or manifest.get("tokenizer_sha256") != identity["tokenizer_sha256"]:
            raise ValueError("fidelity set checkpoint/tokenizer differs")
        verify_snapshot(manifest, args.snapshot)
        if media:
            import qwen_media
            media_identity = qwen_media.snapshot_identity(args.snapshot, "qwen4_moe")
            for window in manifest["windows"]:
                qwen_media.validate_window(window, "qwen4_moe")
            if any(identity[k] != v for k, v in media_identity.items() if k in identity):
                raise ValueError("Qwen MoE media provenance differs from checkpoint lock")
            identity = {**identity, **media_identity}
    if (os.environ.get("CUTEAFD_REFERENCE_IMAGE") != LOCK["reference_image"]
            or os.environ.get("CUTEAFD_REFERENCE_IMAGE_SHA256", "").removeprefix("sha256:") != LOCK["reference_image"].split(":")[-1]):
        raise ValueError("set the reference image and digest to the pinned NGC image")
    if media:
        import qwen_media
        features, _ = qwen_media.window_features(args, manifest)
    model = model_from_snapshot(args.snapshot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), TemporaryDirectory(dir=args.out.parent) as temp:
        stage = Path(temp) / "golden"
        stage.mkdir()
        if manifest is None:
            from transformers import GenerationConfig
            generation = GenerationConfig(do_sample=False, max_new_tokens=args.max_new_tokens,
                eos_token_id=[248046, 248044], pad_token_id=248044, use_cache=True)
            ids = torch.tensor([prompt], device="cuda")
            with (mtp_oracle.target_hooks(model) if args.capture_mtp_inputs else nullcontext()) as captured:
                generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), generation_config=generation)
            continuation = generated[0, len(prompt):].tolist()
            if not continuation:
                raise ValueError("official model generated an empty continuation")
            window = {"id": "tokenizer-example", "tokens": prompt + continuation, "score_from": len(prompt)}
            rows = score_window(model, window, stage)
            pilot = {**receipt, "scored_rows": rows, "score_geometry": "official-full", "mode": "local-greedy-diagnostic", "generation_source": LOCK["checkpoint"],
                     "max_new_tokens": args.max_new_tokens, "generated_ids": continuation,
                     "generated_text": tokenizer.decode(continuation, skip_special_tokens=False)}
            if captured is not None:
                pilot["mtp_target_inputs"] = mtp_oracle.write_capture(stage, captured, prompt, continuation)
            payload = canonical(pilot) + b"\n"
            (stage / "pilot.json").write_bytes(payload)
            if captured is not None:
                # Producer-only validation of its own fresh private stage,
                # before publication. This is not an independent pilot seal.
                written = (stage / "pilot.json").read_bytes()
                if written != payload:
                    raise ValueError("fresh pilot payload changed before validation")
                mtp_oracle._inspect_pilot_payload(stage, written)
        else:
            score_windows(model, manifest, stage, identity, source,
                          snapshot=args.snapshot, media=media, features=features)
        stage.rename(args.out)
    return {"mode": "pilot" if manifest is None else "windows", "out": str(args.out)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path)
    parser.add_argument("--kernel", required=True, type=Path, help="pinned finegrained-fp8 build/torch-cuda directory")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--pilot", action="store_true")
    mode.add_argument("--windows", type=Path)
    parser.add_argument("--capture-mtp-inputs", action="store_true",
                        help="save actual target pre-mixer rows paired with next tokens during --pilot")
    parser.add_argument("--media", action="store_true",
                        help="inject the pinned official BF16 Qwen MoE tower for media windows")
    parser.add_argument("--media-root", type=Path, help="fixture root (default: windows manifest directory)")
    parser.add_argument("--media-features-out", type=Path, help="write immutable BF16 paired-probe feature files")
    parser.add_argument("--full-weights", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if (args.media or args.media_root or args.media_features_out) and not (args.media and args.windows):
        parser.error("media options require --media --windows")
    print(json.dumps(run(args), sort_keys=True), flush=True)
