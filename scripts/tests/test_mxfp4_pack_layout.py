"""Focused V4.1 native decode geometry, rejection and scratch contract."""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "mxfp4_layouts", ROOT / "python/tools/lib/mxfp4_layouts.py")
LAYOUTS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(LAYOUTS)


def test_only_qualified_hardware_recipes_override_matching_arithmetic():
    assert LAYOUTS.native_slice_width(5120, 288, 121, 1, 192) == 128
    assert LAYOUTS.native_slice_width(5120, 288, 121, 16, 192) == 128
    assert LAYOUTS.native_slice_width(5120, 288, 121, 256, 192) == 192
    assert LAYOUTS.native_slice_width(5120, 288, 120, 1, 192) == 192
    assert LAYOUTS.native_slice_width(4096, 352, 121, 16, 128) == 32
    assert LAYOUTS.native_slice_width(4096, 352, 121, 256, 128) == 128
    assert LAYOUTS.native_slice_width(4096, 352, 120, 16, 128) == 128
    assert LAYOUTS.native_slice_width(5120, 576, 121, 80, 192) == 128
    assert LAYOUTS.native_slice_width(5120, 576, 121, 256, 192) == 192
    assert LAYOUTS.ownership_unit(2304, 5) == 64
    assert LAYOUTS.ownership_unit(2304, 7) == 32
    for width in (320, 352, 1024, 2048):
        assert LAYOUTS.generic_stored_width(6144, width) == width
    assert LAYOUTS.generic_stored_width(4096, 352) == 352


def test_s384_split_recipe_is_explicit_decode_only_and_hardware_scoped():
    for capacity in (1, 16, 80):
        assert LAYOUTS.native_slice_width(5120, 384, 121, capacity, 192) == 128
        assert LAYOUTS.native_fc1_k_splits(5120, 384, 121, capacity) == 2
    for sm, hidden, width, capacity in [(120, 5120, 384, 1), (121, 5120, 576, 16),
                                      (121, 4096, 384, 16), (121, 5120, 384, 256),
                                      (121, 5120, 384, 1024), (121, 5120, 384, 4096)]:
        assert LAYOUTS.native_fc1_k_splits(hidden, width, sm, capacity) == 1
    assert LAYOUTS.native_slice_width(5120, 384, 121, 256, 192) == 192


def test_native_plan_rejects_mixed_decode_splits_and_prefill_splits():
    data = LAYOUTS.layouts()
    row = next(row for row in data["native_slices"]
               if (row["hidden"], row["width"], row["sm"]) == (5120, 384, 121))
    row["fc1_k_splits"][1] = 1
    with pytest.raises(ValueError, match="share one FC1 K split"):
        LAYOUTS.validate(data)
    row["fc1_k_splits"][1] = 2
    row["capacities"].append(256)
    row["slices"].append(192)
    row["fc1_k_splits"].append(2)
    with pytest.raises(ValueError, match="prefill FC1 K splitting is unqualified"):
        LAYOUTS.validate(data)


@pytest.mark.parametrize("width,role", [(576, "spark"), (384, "spark_tp6"), (288, "spark_tp8")])
def test_v41_wide_native_scratch_variant(width, role):
    # Independent plane dimensions for m128's decode recipe, not a measured artifact.
    experts, hidden, topk, capacity, tile = 384, 5120, 6, 128, 128
    routes = capacity * topk
    partial = ((width + tile - 1) // tile) * routes * (tile + tile // 8)
    end = 0
    for size in (4, experts * routes * 4, experts * 4, experts * 8,
                 routes * 76, routes * 4, routes * 4, partial,
                 routes * hidden * 4, experts * 4, experts * 4):
        end = (end + 15) // 16 * 16 + size
    variant = dict(capacity_rows=capacity, core_scratch_nbytes=end, output_kind="fp32_routes")
    LAYOUTS.assert_native_scratch_variant(variant, hidden, width, experts, topk, 121, role, True)
    with pytest.raises(ValueError, match="differs from planner census"):
        LAYOUTS.assert_native_scratch_variant({**variant, "core_scratch_nbytes": end - 1},
                                              hidden, width, experts, topk, 121, role, True)
