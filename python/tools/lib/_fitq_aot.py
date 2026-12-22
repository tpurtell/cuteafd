"""Native FITQ marker order and row-scale ABI shared by the offline exporters."""

# The mixed compiler uses None for the non-Q t4 tier. Keep marker identity
# through planning. A half-step marker is not a packed (version, K) tuple.
FITQ_Q_CODES = {
    2020: "fitq_fq2", 2030: "fitq_fq3",
    10325: "fitq_q3k2p5", 10235: "fitq_q2k3p5", 4: None,
    10345: "fitq_q3k4p5", 1035: "fitq_q3k5", 1046: "fitq_q4k6",
}
FITQ_K4_PAIR = (4, 1046)
FITQ_NATIVE_PAIRS = (
    (2020, 2030), (2020, 10325), (10325, 2030), (2030, 10235), (2030, 4),
    (10325, 10235), (10235, 4), (10235, 10345),
    (4, 10345), (4, 1035), (10345, 1035),
)
FITQ_Q_BITS = FITQ_NATIVE_PAIRS
# The routed INT8 decode kernel (#1064): its row cap, and the exports that cover 1..64 rows. fq5's half-step
# centre has no INT8 form.
FITQ_A8_DECODE_CAPACITIES = (1, 16, 64)
# What the engine runs: the geometries with INT8 decode, and FITQ 2.0's FP32 row scales.
FITQ_A8_DECODE_GEOMETRIES = ("qwen4moe",)
FITQ_A8_DECODE_SROW_BYTES = 4
FITQ_A8_DECODE_PAIRS = tuple(pair for pair in (*FITQ_NATIVE_PAIRS, FITQ_K4_PAIR) if 1035 not in pair)
# Mirror exl3_storage::tier_tag.
FITQ_NATIVE_TAGS = {
    pair: "".join((FITQ_Q_CODES[key] or str(key)).removeprefix("fitq_") for key in pair)
    for pair in (*FITQ_NATIVE_PAIRS, FITQ_K4_PAIR)
}
# The FITQ 2.0 slot packages (#1053) hold one width class: programs that serve every layer of up to four codes of its
# menu. A package is named by the class menu of the routed INT8 decode, the narrowest of the kernel tables; each
# program records the menu it was compiled with. Mirrors cuteafd-loader-io `fitq2::slots::SlotClass`.
_SLOT_L = (20050, 20075, 20100, 20125, 20150, 20175, 2020, 10325)
_SLOT_M = (*_SLOT_L, 2030, 10235)
# Only the families whose loader binds slot layers have one.
FITQ_SLOT_GEOMETRIES = ("qwen4moe", "nemochonk_nano", "nemochonk_flash")
FITQ_SLOT_CLASSES = {"L": _SLOT_L, "M": _SLOT_M, "H": (*_SLOT_M, 4, 10345, 1046)}
_LOW_TAGS = {20050: "fq0p5", 20075: "fq0p75", 20100: "fq1", 20125: "fq1p25", 20150: "fq1p5", 20175: "fq1p75"}
FITQ_SLOT_TAGS = {
    menu: "".join(_LOW_TAGS.get(key) or (FITQ_Q_CODES[key] or str(key)).removeprefix("fitq_") for key in menu)
    for menu in FITQ_SLOT_CLASSES.values()
}


def fitq_slot_class(codebook, bits):
    """The width class of a slot package, or None for every other package."""
    return next((name for name, menu in FITQ_SLOT_CLASSES.items()
                 if codebook == "fitq" and tuple(bits) == menu), None)


def fitq_slot_arguments(int8_prefill):
    """The runtime arguments of a slot program's core and of its top-k sum, (pointers, scalars) each, in call order.
    All slot kernels share them; only the INT8 prefill also reduces inside the core. The engine passes values in the
    order a manifest lists them, so the exporter and the packager both compare the whole lists with these."""
    slots = range(4)
    pointers = ["rotation_input_ptr", "rotation_gate", "rotation_up",
                *(f"t{s}_{part}_ptr" for s in slots
                  for part in ("w13", "w2", "w13_scales", "w2_scales", "w13_global", "w2_global")),
                "fc1", "activated", "fc2", "packed_route_indices", "raw_topk_ids", "block_expert_ids",
                "packed_route_count", "descriptor_map_ptr", "global_to_combined_ptr", "topk_weights_ptr", "fc1_scratch",
                "fc2_scratch", "workspace", "intermediate_rotations_ptr", "gate_suh_ptr", "up_suh_ptr", "trellis_lut_ptr"]
    scalars = ["total_experts", "active_m", "grid_x",
               *(f"tier{s}_{part}" for part in ("code", "gate_experts", "up_experts", "fc2_experts") for s in slots),
               "route_num_experts"]
    total = (["fc2_ptr", "output_ptr", "topk_weights_ptr", "route_expert_ids_ptr", "expert_map_ptr", "svh_ptr"],
             ["weight_num_experts", "route_num_experts", "active_m"])
    if int8_prefill:
        pointers += ["down_svh_ptr", "output_ptr"]
        scalars.append("accum_shift")
        total[1].append("accum_shift")
    return [(pointers, scalars), total]


def validate_srow(codebook, bits, width):
    """Require the stored row-scale ABI for every native FITQ pair."""
    if width is not None and (codebook != "fitq" or type(width) is not int or width not in (2, 4)):
        raise ValueError("fitq_srow_bytes requires a FITQ package with 2 or 4 bytes per row")
    if codebook == "fitq" and tuple(bits) in FITQ_NATIVE_TAGS and width is None:
        raise ValueError("native FITQ pairs require an explicit fitq_srow_bytes")
    if fitq_slot_class(codebook, bits) and width != 4:
        raise ValueError("FITQ 2.0 slot packages store FP32 row scales (fitq_srow_bytes 4)")


if __name__ == "__main__":
    # CMake configures before SparkInfer or a CUDA runtime is available.
    import sys

    tiers = {tag: bits for bits, tag in {**FITQ_NATIVE_TAGS, **FITQ_SLOT_TAGS}.items()}
    if len(sys.argv) != 2 or sys.argv[1] not in tiers:
        raise SystemExit("expected a native FITQ tier tag")
    print(*tiers[sys.argv[1]], sep=";")
