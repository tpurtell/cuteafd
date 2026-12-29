import numpy as np
import pytest

from magi2_companion.editing import (
    inner_feather_alpha,
    plan_edit_region,
    pool_video_mask_causal_amax,
    quantize_edit_strength,
    restore_source_audio_pcm,
    restore_source_video_rgb,
    stream_edit_advance,
    stream_edit_prepare,
    validate_mask_array,
)
from magi2_companion.vaes import (
    append_25fps_tail_frame,
    normalize_ref_audio_rms,
    plan_turbo_vaed_chunks,
)


def test_mask_validator_rejects_booleans_nan_and_out_of_range():
    with pytest.raises(ValueError):
        validate_mask_array(True)
    with pytest.raises(ValueError):
        validate_mask_array(np.array([True, False]))
    with pytest.raises(ValueError):
        validate_mask_array([0.0, float("nan")])
    with pytest.raises(ValueError):
        validate_mask_array([-0.1, 0.5])
    with pytest.raises(ValueError):
        validate_mask_array([0.5, 1.01])


def test_stream_edit_exact_endpoints_and_causal_amax_pooling():
    x_clean = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
    x_state = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], dtype=np.float32)
    r = np.array([0.0, 1.0, 0.25], dtype=np.float32)
    x_tilde, t_tok = stream_edit_prepare(x_clean, x_state, r, sigma_i=0.8)
    np.testing.assert_array_equal(x_tilde[0], x_clean[0])
    np.testing.assert_array_equal(x_tilde[1], x_state[1])
    assert t_tok[0] == 0.0
    assert np.isclose(t_tok[1], 0.8)
    assert np.isclose(t_tok[2], 0.2)

    vel = np.array([[9.0, 9.0], [2.0, -1.0], [1.0, 2.0]], dtype=np.float32)
    x_next = stream_edit_advance(x_clean, x_state, x_tilde, vel, r, sigma_i=0.8, delta_sigma=0.2)
    np.testing.assert_array_equal(x_next[0], x_clean[0])  # r=0 exact!
    np.testing.assert_allclose(x_next[1], x_state[1] - vel[1] * 0.2, atol=1e-6)  # r=1 exact Euler!
    assert np.all(np.isfinite(x_next[2]))
    assert np.isclose(quantize_edit_strength(np.array([1e-5], dtype=np.float32))[0], 1.0 / 256.0)

    # Causal amax pooling with 25fps tail fold
    fm = np.zeros((10, 2, 2), dtype=np.float32)
    fm[0] = 0.1
    fm[3] = 0.4  # block 1..4 -> latent 1
    fm[9] = 0.9  # 25fps tail frame -> folds into latent 2
    pooled = pool_video_mask_causal_amax(fm, latent_t=3, latent_h=2, latent_w=2, has_tail_frame=True)
    assert pooled.shape == (3, 2, 2)
    assert np.allclose(pooled[0], 0.1)
    assert np.allclose(pooled[1], 0.4)
    assert np.allclose(pooled[2], 0.9)


def test_restore_source_inner_feather_zero_bleed_and_pcm_exact_copy():
    src = np.full((2, 16, 16, 3), 20, dtype=np.uint8)
    gen = np.full((2, 16, 16, 3), 220, dtype=np.uint8)
    noise = np.zeros((2, 16, 16), dtype=np.float32)
    noise[:, 4:12, 4:12] = 1.0

    # Inner feathering MUST NEVER bleed outside noise > 0, and center reaches 1.0!
    feathered = inner_feather_alpha(noise, np.ones_like(noise), feather_px=3)
    assert np.all(feathered[:, :4, :] == 0.0)
    assert np.all(feathered[:, 12:, :] == 0.0)
    assert np.all(feathered[:, :, :4] == 0.0)
    assert np.all(feathered[:, :, 12:] == 0.0)
    # Interior deep pixels reach full opacity
    assert feathered[0, 8, 8] == pytest.approx(1.0)
    # Border pixel inside mask is strictly between 0 and 1
    assert 0.0 < feathered[0, 4, 8] < 1.0

    comp = restore_source_video_rgb(src, gen, noise, feather_px=3)
    np.testing.assert_array_equal(comp[:, :4, :, :], src[:, :4, :, :])
    np.testing.assert_array_equal(comp[:, 8, 8, :], gen[:, 8, 8, :])

    # Audio hop-exact PCM restore + RMS norm skip on source_audio edits
    src_pcm = np.linspace(-0.5, 0.5, 2 * 3072, dtype=np.float32).reshape(2, 3072)
    gen_pcm = np.full_like(src_pcm, 0.9)
    hop_mask = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    restored = restore_source_audio_pcm(src_pcm, gen_pcm, hop_mask, hop_samples=1024)
    np.testing.assert_array_equal(restored[:, :1024], src_pcm[:, :1024])
    np.testing.assert_array_equal(restored[:, 1024:2048], gen_pcm[:, 1024:2048])
    np.testing.assert_array_equal(restored[:, 2048:3072], src_pcm[:, 2048:3072])

    # source_audio edit skips -31 dB RMS norm; ref_audio applies it
    untouched = normalize_ref_audio_rms(src_pcm, apply_rms_norm=False)
    np.testing.assert_array_equal(untouched, src_pcm)
    normed = normalize_ref_audio_rms(src_pcm, apply_rms_norm=True)
    rms_db = 20.0 * np.log10(np.sqrt(np.mean(normed.astype(np.float64) ** 2)))
    assert abs(rms_db - (-31.0)) < 0.1


def test_edit_region_bucketing_and_turbo_vaed_chunks():
    plan = plan_edit_region([100, 100, 400, 400], 1280, 720, resolution="720p")
    assert plan.bucket_aspect == "1:1"
    assert (plan.bucket_width, plan.bucket_height) == (960, 960)
    assert plan.content_width % 16 == 0 and plan.content_height % 16 == 0

    # 63 latents (10s @ 25fps) -> 9 chunks (first=7, step=7, 1-latent overlap -> 4 dropped frames)
    chunks = plan_turbo_vaed_chunks(63)
    assert len(chunks) == 9
    assert chunks[0] == (0, 7, 0)
    assert chunks[1] == (6, 14, 4)
    assert chunks[-1][1] == 63

    # 25fps tail frame duplication
    f = np.zeros((5, 8, 8, 3), dtype=np.uint8)
    assert append_25fps_tail_frame(f, 25.0).shape[0] == 6
    assert append_25fps_tail_frame(f, 12.5).shape[0] == 5
