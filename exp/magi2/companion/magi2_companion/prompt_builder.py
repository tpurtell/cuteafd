"""Verbatim MAGI-2 Chinese RULES prompt builder, non-merging `\n`/prompt BPE token-ID rebuild,
suffix extraction (`[prompt_start:]` including `<|im_end|>`), and 2 fps `smart_resize` video
frame sampling for `Qwen/Qwen3.5-27B-FP8`.

Prompt and tokenization rules attributed to `SandAI-org/MAGI-2`
`inference/pipeline/text_encoder.py` (see `exp/magi2/NOTICE`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Sequence, Tuple

# Verbatim Chinese system rules block from SandAI-org/MAGI-2 `text_encoder.py`.
MAGI2_SYSTEM_RULES = (
    "你是一个专业的音视频生成提示词理解专家。请严格按照以下规则理解用户的文本提示词和参考素材：\n"
    "1. 准确解析用户描述的画面主体、动作、镜头运动、光影氛围、环境声音、人物对话及音效；\n"
    "2. 当提供参考素材（ref_1, ref_2, ...）时，精准绑定参考素材中的角色外貌、服装、场景、音色与音频内容；\n"
    "3. 保持时间顺序、空间关系与音画同步的一致性，不要遗漏关键视觉或听觉细节。"
)

USER_PROMPT_MARKER = "User Prompt:"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"

# Qwen3.5-VL smart_resize defaults for 2 fps reference videos (factor=32 matches patch=16 * merge=2)
SMART_RESIZE_FACTOR = 32
DEFAULT_MIN_PIXELS = 4 * 32 * 32
DEFAULT_MAX_PIXELS = 256 * 32 * 32
REF_VIDEO_SAMPLE_FPS = 2.0


@dataclass(frozen=True)
class ReferenceMediaSlot:
    """One ordered reference media slot (`ref_1`, `ref_2`, ...)."""

    index_1based: int
    kind: str  # "image" | "video" | "audio" | "video_audio"
    label: str = ""

    @property
    def tag(self) -> str:
        return f"ref_{self.index_1based}"


@dataclass(frozen=True)
class BuiltPrompt:
    prefix_text: str
    user_prompt: str
    suffix_tail: str
    full_text: str
    reference_tags: Tuple[str, ...]


def build_magi2_prompt(
    user_prompt: str,
    ref_slots: Sequence[ReferenceMediaSlot] = (),
    has_first_frame: bool = False,
) -> BuiltPrompt:
    """Formats the exact MAGI-2 chat prompt with Chinese RULES system block and reference markers.

    Splits explicitly at `User Prompt:` + `\\n` + `user_prompt` + `<|im_end|>` so tokenizers can
    rebuild `input_ids` without allowing `\\n` and `user_prompt` to BPE-merge across the boundary.
    """
    ref_lines: List[str] = []
    tags: List[str] = []
    if has_first_frame:
        ref_lines.append("First Frame: <|vision_start|><|image_pad|><|vision_end|>")
    for slot in ref_slots:
        tags.append(slot.tag)
        if slot.kind == "image":
            media_tok = "<|vision_start|><|image_pad|><|vision_end|>"
        elif slot.kind in ("video", "video_audio"):
            media_tok = "<|vision_start|><|video_pad|><|vision_end|>"
        elif slot.kind == "audio":
            media_tok = "[audio_reference]"
        else:
            raise ValueError(f"unsupported reference kind: {slot.kind!r}")
        desc = f" ({slot.label})" if slot.label else ""
        ref_lines.append(f"{slot.tag}{desc}: {media_tok}")

    ref_block = ("\n".join(ref_lines) + "\n") if ref_lines else ""
    prefix_text = (
        f"{IM_START}system\n{MAGI2_SYSTEM_RULES}{IM_END}\n"
        f"{IM_START}user\n{ref_block}{USER_PROMPT_MARKER}"
    )
    suffix_tail = f"{IM_END}\n"
    full_text = f"{prefix_text}\n{user_prompt}{suffix_tail}"
    return BuiltPrompt(
        prefix_text=prefix_text,
        user_prompt=user_prompt,
        suffix_tail=suffix_tail,
        full_text=full_text,
        reference_tags=tuple(tags),
    )


@dataclass(frozen=True)
class RebuiltTokens:
    input_ids: Tuple[int, ...]
    prompt_start: int
    suffix_length: int


def rebuild_input_ids_without_newline_merge(
    built: BuiltPrompt,
    encode_fn: Callable[[str], Sequence[int]],
) -> RebuiltTokens:
    """Rebuilds `input_ids` across `User Prompt:` | `\\n` | `user_prompt` | `<|im_end|>` so BPE
    cannot merge the boundary newline into the first token of `user_prompt` (`text_encoder.py:166-184`).

    `prompt_start` points to the first token of `user_prompt`, and the extracted layer-61 suffix
    is `hidden_states[prompt_start:]` (which includes `<|im_end|>`).
    """
    prefix_ids = list(encode_fn(built.prefix_text))
    nl_ids = list(encode_fn("\n"))
    prompt_ids = list(encode_fn(built.user_prompt))
    tail_ids = list(encode_fn(built.suffix_tail))

    prompt_start = len(prefix_ids) + len(nl_ids)
    full_ids = prefix_ids + nl_ids + prompt_ids + tail_ids
    suffix_len = len(full_ids) - prompt_start
    if suffix_len <= 0:
        raise ValueError("empty suffix after prompt_start")
    return RebuiltTokens(
        input_ids=tuple(full_ids),
        prompt_start=prompt_start,
        suffix_length=suffix_len,
    )


def smart_resize(
    height: int,
    width: int,
    factor: int = SMART_RESIZE_FACTOR,
    min_pixels: int = DEFAULT_MIN_PIXELS,
    max_pixels: int = DEFAULT_MAX_PIXELS,
) -> Tuple[int, int]:
    """Exact Qwen3.5-VL `smart_resize` aligning `(H, W)` to `factor=32` within `[min_pixels, max_pixels]`."""
    if height <= 0 or width <= 0:
        raise ValueError(f"invalid image dimensions ({height}, {width})")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"extreme aspect ratio ({height}, {width})")

    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def sample_ref_video_frame_indices(
    total_source_frames: int,
    source_fps: float,
    target_fps: float = REF_VIDEO_SAMPLE_FPS,
    temporal_patch_size: int = 2,
    max_frames: int = 64,
) -> List[int]:
    """Samples 2 fps reference video frame indices, padded to an even multiple of `temporal_patch_size=2`."""
    if total_source_frames <= 0 or source_fps <= 0.0 or target_fps <= 0.0:
        raise ValueError("total_source_frames, source_fps, and target_fps must be positive")
    duration = total_source_frames / source_fps
    n = max(temporal_patch_size, int(round(duration * target_fps)))
    n = min(n, max_frames)
    if n % temporal_patch_size != 0:
        n += temporal_patch_size - (n % temporal_patch_size)
    if n == 1:
        return [0]
    indices = [
        min(total_source_frames - 1, int(round(i * (total_source_frames - 1) / (n - 1))))
        for i in range(n)
    ]
    return indices
