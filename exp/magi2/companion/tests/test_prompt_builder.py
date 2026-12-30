import pytest

from magi2_companion.prompt_builder import (
    MAGI2_SYSTEM_RULES,
    USER_PROMPT_MARKER,
    ReferenceMediaSlot,
    build_magi2_prompt,
    rebuild_input_ids_without_newline_merge,
    sample_ref_video_frame_indices,
    smart_resize,
)
from magi2_companion.qwen35_loader import should_keep_qwen35_tensor


def test_magi2_prompt_contains_chinese_rules_and_prevents_newline_bpe_merge():
    slots = [
        ReferenceMediaSlot(1, "image", "hero"),
        ReferenceMediaSlot(2, "video_audio", "scene"),
        ReferenceMediaSlot(3, "audio", "voice"),
    ]
    built = build_magi2_prompt("hello world", ref_slots=slots, has_first_frame=True)
    assert built.prefix_text.startswith("<|im_start|>user\n")
    assert "<|im_start|>system" not in built.prefix_text
    assert MAGI2_SYSTEM_RULES in built.prefix_text
    assert USER_PROMPT_MARKER in built.prefix_text
    assert "First Frame:" in built.prefix_text
    assert "ref_1 / figure_1 (hero):" in built.prefix_text
    assert "ref_2 / video_1 (scene):" in built.prefix_text
    assert "ref_3 / audio_1 (voice): [音频素材]" in built.prefix_text
    assert built.reference_tags == ("ref_1", "ref_2", "ref_3")

    # Simulate a BPE tokenizer that would normally merge "\nhello" into a single token 999!
    def mock_bpe(s: str):
        if "\nhello" in s:
            return [999]
        if s == "\n":
            return [198]
        return [ord(ch) for ch in s]

    rebuilt = rebuild_input_ids_without_newline_merge(built, mock_bpe)
    # 999 MUST NOT appear because "\n" and "hello world" are tokenized separately!
    assert 999 not in rebuilt.input_ids
    assert rebuilt.input_ids[rebuilt.prompt_start - 1] == 198
    assert rebuilt.input_ids[rebuilt.prompt_start] == ord("h")
    # Suffix includes `<|im_end|>\n`
    assert rebuilt.suffix_length == len("hello world") + len("<|im_end|>\n")


def test_smart_resize_and_2fps_ref_video_sampling():
    h, w = smart_resize(720, 1280)
    assert h % 32 == 0 and w % 32 == 0
    assert h * w <= 256 * 32 * 32
    assert h * w >= 4 * 32 * 32

    # 5 seconds @ 25 fps (125 frames) sampled at 2 fps -> 10 frames (even multiple of patch=2)
    idxs = sample_ref_video_frame_indices(125, 25.0)
    assert len(idxs) == 10
    assert idxs[0] == 0 and idxs[-1] == 124
    assert all(idxs[i] <= idxs[i + 1] for i in range(len(idxs) - 1))


def test_qwen35_pruning_keeps_l0_61_visual_embed_and_drops_lm_head_l62_63_mtp():
    assert should_keep_qwen35_tensor("model.embed_tokens.weight")
    assert should_keep_qwen35_tensor("model.visual.blocks.0.attn.qkv.weight")
    assert should_keep_qwen35_tensor("model.language_model.layers.0.self_attn.q_proj.weight")
    assert should_keep_qwen35_tensor("model.language_model.layers.61.mlp.down_proj.weight")
    # Dropped tensors (saving ~3.52 GiB!)
    assert not should_keep_qwen35_tensor("model.language_model.layers.62.mlp.down_proj.weight")
    assert not should_keep_qwen35_tensor("model.language_model.layers.63.self_attn.q_proj.weight")
    assert not should_keep_qwen35_tensor("lm_head.weight")
    assert not should_keep_qwen35_tensor("mtp.layers.0.proj.weight")
    assert not should_keep_qwen35_tensor("model.language_model.norm.weight")
