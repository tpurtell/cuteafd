"""Replay real Ling-3.3 projections against the equivalent expanded KV equations."""
import os
from pathlib import Path
import sys

import pytest


@pytest.mark.skipif(not os.environ.get("CUTEAFD_LING33_SNAPSHOT"), reason="requires Ling-3.3 FP8")
def test_stored_mla_and_csa():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python/reference"))
    import torch
    from tokenizers import Tokenizer
    from families.ling33 import golden, model
    from families.ling3 import model as ling

    snapshot = Path(os.environ["CUTEAFD_LING33_SNAPSHOT"])
    family = golden.Family(snapshot, "cpu")
    family.configure()
    c = family.config
    assert [i for i in range(family.layers) if c.is_mla(i)] == list(range(7, 72, 8))
    assert c.swiglu_limits(63, family.numerics.swiglu_limit) == (None, None)
    assert c.swiglu_limits(64, family.numerics.swiglu_limit) == (10., 10.)
    assert family.check_all() == 211321
    p = "model.layers.7."
    w = {key.removeprefix(p): family.checkpoint.weight(key)
         for key in family.tensors(7) if key.startswith(p + "attention.") and not key.endswith("_inv")}
    tokenizer = Tokenizer.from_file(str(snapshot / "tokenizer.json"))
    ids = tokenizer.encode((snapshot / "README.md").read_text()).ids[:2055]
    assert len(ids) == 2055
    x = family.embed(ids)[0]
    family.release_outer()
    pos = ling.text_positions(len(x))
    cos, sin = ling.mrope_phase(pos, c, family.numerics)
    low = ling.latent_norm(ling.linear(x, w["attention.q_a_proj.weight"]),
                           w["attention.q_a_layernorm.weight"], c.rms_norm_eps, family.numerics)
    features = model.index_features(x, low, cos, sin, w, c)
    mask = model.sparse_mask(2047, len(x), features, c, x.device)
    for row, valid in enumerate(mask, 2048):
        assert valid.sum().item() == 2048 + row % 4
        assert valid[row - row % 4:row].all() and not valid[row:].any()
        blocks = valid[:row // 4 * 4].reshape(-1, 4)
        assert (blocks.all(-1) == blocks.any(-1)).all()

    # In the uncompressed arm, first reconstruct kv_b [H*(Dk+Dv), R].
    w["attention.kv_b_proj.weight"] = torch.cat(
        [w["attention.w_kc"], w["attention.w_vc"].transpose(1, 2)], dim=1).flatten(0, 1)
    for length in (7, 129):
        actual = model.attention(x[:length], w, c, pos[:, :length], family.numerics)
        with family.official_geometry():
            expected = ling.mla_attention(x[:length], w, c, pos[:, :length], numerics=family.numerics)
        assert (actual - expected).norm() / expected.norm() < 1e-4

    # Tiled CSA attention must be bit-exact prefix-invariant across partial tail tiles
    # in both the dense (<=2048) and sparse (>2048) regimes, including across the 2048 boundary.
    long_ids = (ids * 2)[:2176]
    x_long = family.embed(long_ids)[0]
    family.release_outer()
    pos_long = ling.text_positions(len(x_long))
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for short_len, ext_len in ((576, 640), (2050, 2176), (2112, 2176)):
            out_short = model.attention(x_long[:short_len], w, c, pos_long[:, :short_len], family.numerics)
            out_ext = model.attention(x_long[:ext_len], w, c, pos_long[:, :ext_len], family.numerics)
            assert torch.isfinite(out_short).all() and torch.isfinite(out_ext).all()
            assert torch.equal(out_short, out_ext[:short_len]), (
                f"tiled CSA prefix mismatch for {short_len} vs {ext_len}: "
                f"max_abs={(out_short - out_ext[:short_len]).abs().max().item()}"
            )
    finally:
        torch.set_num_threads(prev_threads)


@pytest.mark.skipif(not os.environ.get("CUTEAFD_LING33_SNAPSHOT"), reason="requires Ling-3.3 FP8")
def test_ling33_media():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python/reference"))
    from PIL import Image
    import torch
    from families.ling33 import golden, media

    family = golden.Family(os.environ["CUTEAFD_LING33_SNAPSHOT"], "cpu")
    family.configure()
    indices, fps = media.video_samples(12000, 24)
    assert len(indices) == 512 and indices[0] == 0 and indices[-1] == 11999
    assert fps == 512 * 24 / 12000
    with Image.open(root / "third_party/transformers/tests/fixtures/tests_samples/COCO/apple.jpg") as image:
        pixels, grid = media.image_pixels(image)
    paired = pixels.view(-1, 3, 2, 16, 16)
    assert torch.equal(paired[:, :, 0], paired[:, :, 1])
    features = media.encode(family, pixels, grid)
    assert features.shape == (len(pixels) // 4, 4096) and torch.isfinite(features).all()
