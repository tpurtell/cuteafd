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

        cfg = AutoConfig.from_pretrained(str(self.model_dir), local_files_only=True)
        # Prune layer count in config before instantiation so L62..63 and lm_head are never allocated!
        text_cfg = getattr(cfg, "text_config", cfg)
        text_cfg.num_hidden_layers = self.keep_last_layer + 1
        if hasattr(cfg, "num_hidden_layers"):
            cfg.num_hidden_layers = self.keep_last_layer + 1

        from transformers import AutoModel

        self.model = AutoModel.from_pretrained(
            str(self.model_dir),
            config=cfg,
            torch_dtype=torch.bfloat16,
            device_map={"": self.device},
            local_files_only=True,
            ignore_mismatched_sizes=False,
        )
        self.model.eval()
        return plan

    def encode_suffix_l61(
        self,
        input_ids: Sequence[int],
        prompt_start: int,
        pixel_values: Optional[object] = None,
        image_grid_thw: Optional[object] = None,
        pixel_values_videos: Optional[object] = None,
        video_grid_thw: Optional[object] = None,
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
        handle = layers[self.keep_last_layer].register_forward_hook(_hook)
        try:
            ids_t = torch.tensor([list(input_ids)], dtype=torch.long, device=self.device)
            kwargs = {"input_ids": ids_t, "use_cache": False, "return_dict": True}
            if pixel_values is not None:
                kwargs["pixel_values"] = pixel_values
            if image_grid_thw is not None:
                kwargs["image_grid_thw"] = image_grid_thw
            if pixel_values_videos is not None:
                kwargs["pixel_values_videos"] = pixel_values_videos
            if video_grid_thw is not None:
                kwargs["video_grid_thw"] = video_grid_thw

            with torch.inference_mode():
                # Pin cuDNN SDPA when on CUDA to avoid multi-percent feature drift
                if str(self.device).startswith("cuda") and hasattr(torch.nn.attention, "sdpa_kernel"):
                    from torch.nn.attention import SDPBackend, sdpa_kernel

                    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                        self.model(**kwargs)
                else:
                    self.model(**kwargs)
        finally:
            handle.remove()

        h_l61 = captured["l61"][0, prompt_start:, :].to(torch.bfloat16).contiguous()
        if h_l61.shape[-1] != QWEN35_HIDDEN_DIM:
            raise RuntimeError(f"unexpected layer-61 hidden dim {h_l61.shape}")
        return h_l61
