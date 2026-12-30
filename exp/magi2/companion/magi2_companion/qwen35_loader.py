"""Pruned `Qwen/Qwen3.5-27B-FP8` encoder loader for Spark 0 (`25.23 GiB` resident):
keeps ONLY `embed_tokens + visual + layers[0..61]`, explicitly dropping `lm_head`,
`layers.62..63`, and `mtp.*`, pins cuDNN SDPA, and extracts layer-61 suffix hidden states
`[L_suffix, 5120]` BF16 with `use_cache=False`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PRUNED_KEEP_LAST_LAYER = 61  # Keep layers 0..61 inclusive (62 layers total, hidden_states[-3])
QWEN35_HIDDEN_DIM = 5120

_LAYER_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.")


def should_keep_qwen35_tensor(name: str, keep_last_layer: int = PRUNED_KEEP_LAST_LAYER) -> bool:
    """Returns True iff tensor `name` belongs to `embed_tokens`, `visual.*`, or `layers[0..61]`.

    Drops `lm_head.*`, `layers.62.*`, `layers.63.*`, final `norm.*` (unused for layer-61 tap),
    and `mtp.*` — cutting resident footprint from `28.75 GiB` down to `~25.23 GiB`!
    """
    if name.startswith("lm_head.") or name == "lm_head":
        return False
    if name.startswith("mtp.") or ".mtp." in name:
        return False
    if name in ("model.norm.weight", "model.language_model.norm.weight"):
        return False
    if "embed_tokens" in name or name.startswith("model.visual.") or name.startswith("visual."):
        return True
    m = _LAYER_RE.match(name)
    if m is not None:
        layer_idx = int(m.group(1))
        return 0 <= layer_idx <= keep_last_layer
    return False


@dataclass(frozen=True)
class PrunedQwenPlan:
    kept_tensors: Tuple[str, ...]
    dropped_tensors: Tuple[str, ...]
    kept_shards: Tuple[str, ...]


def plan_pruned_qwen35_weights(model_dir: Path, keep_last_layer: int = PRUNED_KEEP_LAST_LAYER) -> PrunedQwenPlan:
    """Inspects `model.safetensors.index.json` without touching GPU VRAM and lists exact kept/dropped keys."""
    idx_path = model_dir / "model.safetensors.index.json"
    with idx_path.open("r", encoding="utf-8") as f:
        index = json.load(f)
    weight_map: Dict[str, str] = index["weight_map"]
    kept: List[str] = []
    dropped: List[str] = []
    shards = set()
    for key, shard in sorted(weight_map.items()):
        if should_keep_qwen35_tensor(key, keep_last_layer):
            kept.append(key)
            shards.add(shard)
        else:
            dropped.append(key)
    return PrunedQwenPlan(
        kept_tensors=tuple(kept),
        dropped_tensors=tuple(dropped),
        kept_shards=tuple(sorted(shards)),
    )


def _expand_modules_to_not_convert_for_base_model(cfg) -> None:
    """`Qwen/Qwen3.5-27B-FP8/config.json` stores `modules_to_not_convert` with the
    `Qwen3_5ForConditionalGeneration` `"model."` prefix (`model.visual.*`,
    `model.language_model.layers.*.linear_attn.in_proj_{a,b}`). When loading `Qwen3_5Model`
    directly (no `model.` root wrapper), those prefixes must be stripped so BF16 modules are
    not erroneously converted into `FP8Linear` with missing `weight_scale_inv`!
    """
    qcfg = getattr(cfg, "quantization_config", None)
    if qcfg is None:
        return
    if isinstance(qcfg, dict):
        orig = qcfg.get("modules_to_not_convert")
        if isinstance(orig, list):
            seen = set(orig)
            expanded = list(orig)
            for name in orig:
                if isinstance(name, str) and name.startswith("model."):
                    stripped = name[len("model.") :]
                    if stripped not in seen:
                        expanded.append(stripped)
                        seen.add(stripped)
            qcfg["modules_to_not_convert"] = expanded
    elif hasattr(qcfg, "modules_to_not_convert") and isinstance(qcfg.modules_to_not_convert, list):
        orig = qcfg.modules_to_not_convert
        seen = set(orig)
        expanded = list(orig)
        for name in orig:
            if isinstance(name, str) and name.startswith("model."):
                stripped = name[len("model.") :]
                if stripped not in seen:
                    expanded.append(stripped)
                    seen.add(stripped)
        qcfg.modules_to_not_convert = expanded


def ensure_offline_finegrained_fp8_fallback() -> bool:
    """Installs a strictly quantized-storage offline fallback for `transformers`'s
    `finegrained_fp8_linear` when the optional HuggingFace `kernels` hub package is absent.

    Weights remain permanently in `float8_e4m3fn` + `weight_scale_inv` (zero dense weight cache);
    per-call dynamic `1x128` FP8 activation quantization + temporary `128x128` block-dequantized
    projection runs on-the-fly and immediately releases temporaries.
    Returns True if fallback was installed, False if `kernels` is available.
    """
    try:
        from transformers.integrations import finegrained_fp8 as ffp8
        from transformers.utils.import_utils import is_kernels_available
    except Exception:
        return False

    if is_kernels_available():
        return False
    if getattr(ffp8, "_magi2_offline_fallback_installed", False):
        return True

    import torch
    import torch.nn.functional as F

    _fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)

    def _offline_finegrained_fp8_linear(
        input: torch.Tensor,
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        block_size: Optional[List[int]] = None,
        bias: Optional[torch.Tensor] = None,
        activation_scale: Optional[torch.Tensor] = None,
        output_dtype: Optional[torch.dtype] = None,
    ) -> torch.Tensor:
        out_dtype = output_dtype if output_dtype is not None else input.dtype
        orig_shape = input.shape
        n, k = weight.shape
        x2d = input.reshape(-1, k)
        m = x2d.shape[0]

        bn = block_size[0] if block_size is not None else n
        bk = block_size[1] if block_size is not None else k

        # Dynamic per-1xBK FP8 activation quantization (matching Qwen3.5-27B-FP8 dynamic block scheme)
        if activation_scale is not None:
            x_q = (x2d.float() / activation_scale.float()).clamp(-_fp8_max, _fp8_max).to(
                torch.float8_e4m3fn
            )
            x_eff = (x_q.float() * activation_scale.float()).to(out_dtype)
        elif k % bk == 0:
            x_blk = x2d.float().reshape(m, k // bk, bk)
            x_scale = x_blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / _fp8_max
            x_q = (x_blk / x_scale).clamp(-_fp8_max, _fp8_max).to(torch.float8_e4m3fn)
            x_eff = (x_q.float() * x_scale).reshape(m, k).to(out_dtype)
        else:
            pad_k = (bk - (k % bk)) % bk
            x_pad = F.pad(x2d.float(), (0, pad_k))
            x_blk = x_pad.reshape(m, -1, bk)
            x_scale = x_blk.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / _fp8_max
            x_q = (x_blk / x_scale).clamp(-_fp8_max, _fp8_max).to(torch.float8_e4m3fn)
            x_eff = (x_q.float() * x_scale).reshape(m, -1)[:, :k].to(out_dtype)

        # Temporary block-wise weight dequantization (never cached on module!)
        scale_f = weight_scale_inv.float()
        if scale_f.ndim == 0 or (scale_f.numel() == 1):
            w_eff = (weight.float() * scale_f).to(out_dtype)
        elif n % bn == 0 and k % bk == 0:
            w_eff = (
                weight.float().reshape(n // bn, bn, k // bk, bk)
                * scale_f[:, None, :, None]
            ).reshape(n, k).to(out_dtype)
        else:
            s_exp = scale_f.repeat_interleave(bn, dim=0)[:n].repeat_interleave(bk, dim=1)[:k]
            w_eff = (weight.float() * s_exp).to(out_dtype)

        out = F.linear(x_eff, w_eff, bias.to(out_dtype) if bias is not None else None)
        del x_eff, w_eff
        return out.reshape(*orig_shape[:-1], n)

    ffp8.finegrained_fp8_linear = _offline_finegrained_fp8_linear
    ffp8._magi2_offline_fallback_installed = True
    return True


class PrunedQwen35Encoder:
    """Runtime pruned `Qwen/Qwen3.5-27B-FP8` encoder extracting layer-61 suffix `[L_suffix, 5120]` BF16.

    Pins cuDNN SDPA per `vllm-omni/text_encoder.py:104-125` because non-cuDNN SDP backends shift
    downstream DiT conditioning features by several percent.
    """

    def __init__(
        self,
        model_dir: Path,
        device: str = "cuda:0",
        keep_last_layer: int = PRUNED_KEEP_LAST_LAYER,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.device = device
        self.keep_last_layer = keep_last_layer
        self.model = None
        self.processor = None
        self.tokenizer = None

    def load(self) -> PrunedQwenPlan:
        import torch
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer

        plan = plan_pruned_qwen35_weights(self.model_dir, self.keep_last_layer)
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        try:
            self.processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        except Exception:
            self.processor = None

        ensure_offline_finegrained_fp8_fallback()
        cfg = AutoConfig.from_pretrained(str(self.model_dir), local_files_only=True)
        # Prune layer count & layer_types in config before instantiation so L62..63 and lm_head are never allocated!
        text_cfg = getattr(cfg, "text_config", cfg)
        target_layers = self.keep_last_layer + 1
        text_cfg.num_hidden_layers = target_layers
        if hasattr(text_cfg, "layer_types") and isinstance(text_cfg.layer_types, list):
            text_cfg.layer_types = text_cfg.layer_types[:target_layers]
        if hasattr(text_cfg, "mtp_num_hidden_layers"):
            text_cfg.mtp_num_hidden_layers = 0
        if hasattr(cfg, "num_hidden_layers"):
            cfg.num_hidden_layers = target_layers
        _expand_modules_to_not_convert_for_base_model(cfg)

        try:
            from transformers import Qwen3_5Model as ModelCls
        except ImportError:
            from transformers import AutoModel as ModelCls

        from transformers.utils.import_utils import is_accelerate_available

        if is_accelerate_available():
            load_kwargs = dict(
                config=cfg,
                attn_implementation="sdpa",
                device_map={"": self.device},
                local_files_only=True,
                ignore_mismatched_sizes=False,
            )
            # Use dtype="auto" so FP32 block scales (`weight_scale_inv`), GDN `A_log`, and
            # `linear_attn.norm.weight` preserve their native FP32 checkpoint precision while
            # BF16 and FP8 weights load natively without silent FP32->BF16 truncation!
            try:
                self.model = ModelCls.from_pretrained(
                    str(self.model_dir),
                    dtype="auto",
                    **load_kwargs,
                )
            except TypeError:
                self.model = ModelCls.from_pretrained(
                    str(self.model_dir),
                    torch_dtype="auto",
                    **load_kwargs,
                )
        else:
            # Accelerate-free direct safetensors streaming into meta-initialized `Qwen3_5Model`
            # with `FP8Linear` (strictly quantized persistent FP8 storage, zero dense cache,
            # reads ONLY `plan.kept_shards` and drops L62..63/lm_head/mtp before allocation!).
            import torch.nn as nn
            from safetensors import safe_open
            from transformers.integrations.finegrained_fp8 import replace_with_fp8_linear
            from transformers.utils.quantization_config import FineGrainedFP8Config

            cfg._attn_implementation = "sdpa"
            if hasattr(cfg, "text_config"):
                cfg.text_config._attn_implementation = "sdpa"
            if hasattr(cfg, "vision_config"):
                cfg.vision_config._attn_implementation = "sdpa"

            with torch.device("meta"):
                model = ModelCls(cfg)

            qcfg = getattr(cfg, "quantization_config", None)
            if qcfg is not None:
                fp8_cfg = (
                    FineGrainedFP8Config.from_dict(qcfg)
                    if isinstance(qcfg, dict)
                    else qcfg
                )
                model = replace_with_fp8_linear(
                    model,
                    modules_to_not_convert=fp8_cfg.modules_to_not_convert,
                    quantization_config=fp8_cfg,
                    pre_quantized=True,
                )

            # Materialize the two non-persistent rotary embedding buffer modules on target device.
            if hasattr(model, "visual") and hasattr(model.visual, "rotary_pos_emb"):
                model.visual.rotary_pos_emb = type(model.visual.rotary_pos_emb)(
                    cfg.vision_config
                ).to(self.device)
            if hasattr(model, "language_model") and hasattr(model.language_model, "rotary_emb"):
                model.language_model.rotary_emb = type(model.language_model.rotary_emb)(
                    config=cfg.text_config
                ).to(self.device)

            # Pruned L0..61 taps `layers[61]` before final norm; replace pruned norm with Identity
            # so no meta parameter remains on `language_model.norm`.
            if self.keep_last_layer < 63 and hasattr(model, "language_model"):
                model.language_model.norm = nn.Identity()

            idx_path = self.model_dir / "model.safetensors.index.json"
            with idx_path.open("r", encoding="utf-8") as f:
                weight_map: Dict[str, str] = json.load(f)["weight_map"]

            by_shard: Dict[str, List[str]] = {}
            for k, shard in weight_map.items():
                if should_keep_qwen35_tensor(k, self.keep_last_layer):
                    by_shard.setdefault(shard, []).append(k)
                elif self.keep_last_layer >= 63 and k in (
                    "model.norm.weight",
                    "model.language_model.norm.weight",
                ):
                    by_shard.setdefault(shard, []).append(k)

            for shard_name, keys in sorted(by_shard.items()):
                shard_sd = {}
                with safe_open(
                    str(self.model_dir / shard_name), framework="pt", device=str(self.device)
                ) as sf:
                    for orig_k in keys:
                        dst_k = orig_k[len("model.") :] if orig_k.startswith("model.") else orig_k
                        shard_sd[dst_k] = sf.get_tensor(orig_k)
                model.load_state_dict(shard_sd, strict=False, assign=True)
                del shard_sd

            meta_left = [
                n
                for n, t in list(model.named_parameters()) + list(model.named_buffers())
                if t.device.type == "meta"
            ]
            if meta_left:
                raise RuntimeError(
                    f"PrunedQwen35Encoder direct load left unmaterialized meta tensors: {meta_left[:8]}"
                )
            self.model = model

        self.model.eval()
        self.model.requires_grad_(False)
        return plan

    def encode_suffix_l61(
        self,
        input_ids: Sequence[int],
        prompt_start: int,
        pixel_values: Optional[object] = None,
        image_grid_thw: Optional[object] = None,
        pixel_values_videos: Optional[object] = None,
        video_grid_thw: Optional[object] = None,
        extract_layer_idx: Optional[int] = None,
        pin_cudnn_sdpa: bool = True,
    ):
        """Runs pruned forward (`use_cache=False`) under cuDNN SDPA and returns `[L_suffix, 5120]` BF16."""
        if self.model is None:
            raise RuntimeError("PrunedQwen35Encoder.load() must be called before encode_suffix_l61()")
        import torch

        captured = {}

        def _hook(_module, _inp, output):
            h = output[0] if isinstance(output, tuple) else output
            captured["l61"] = h.detach()

        layers = (
            self.model.language_model.layers
            if hasattr(self.model, "language_model")
            else self.model.layers
        )
        tap_idx = self.keep_last_layer if extract_layer_idx is None else extract_layer_idx
        handle = layers[tap_idx].register_forward_hook(_hook)
        try:
            ids_t = torch.tensor([list(input_ids)], dtype=torch.long, device=self.device)
            kwargs = {
                "input_ids": ids_t,
                "attention_mask": torch.ones_like(ids_t),
                "use_cache": False,
                "return_dict": True,
            }
            if pixel_values is not None:
                kwargs["pixel_values"] = pixel_values
            if image_grid_thw is not None:
                kwargs["image_grid_thw"] = image_grid_thw
            if pixel_values_videos is not None:
                kwargs["pixel_values_videos"] = pixel_values_videos
            if video_grid_thw is not None:
                kwargs["video_grid_thw"] = video_grid_thw

            with torch.inference_mode():
                # Pin cuDNN SDPA when supported (head_dim <= 128). Qwen3.5-27B uses head_dim=256
                # where PyTorch cuDNN SDPA rejects head_dim > 128, so fall back deterministically
                # to Flash / Efficient / Math SDPA without raising.
                head_dim = getattr(
                    getattr(self.model.config, "text_config", self.model.config),
                    "head_dim",
                    128,
                )
                if (
                    pin_cudnn_sdpa
                    and str(self.device).startswith("cuda")
                    and hasattr(torch.nn.attention, "sdpa_kernel")
                ):
                    from torch.nn.attention import SDPBackend, sdpa_kernel

                    if int(head_dim) <= 128:
                        backends = [SDPBackend.CUDNN_ATTENTION]
                    else:
                        backends = [
                            SDPBackend.FLASH_ATTENTION,
                            SDPBackend.EFFICIENT_ATTENTION,
                            SDPBackend.MATH,
                        ]
                    with sdpa_kernel(backends):
                        self.model(**kwargs)
                else:
                    self.model(**kwargs)
        finally:
            handle.remove()

        h_l61 = captured["l61"][0, prompt_start:, :].to(torch.bfloat16).contiguous()
        if h_l61.shape[-1] != QWEN35_HIDDEN_DIM:
            raise RuntimeError(f"unexpected layer-61 hidden dim {h_l61.shape}")
        return h_l61
