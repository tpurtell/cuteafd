"""Native FITQ marker order and row-scale ABI shared by the offline exporters."""

# Additional dense target codes beyond fq6 and plain8. Routed experts have their own code sets.
QWEN4_MOE_EXTRA_DENSE_CODES = ("fq4p5", "fq5", "fq5p5")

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
# The routed INT8 decode kernel (#1064): its row cap, and the exports that cover 1..64 rows. fq5 and fq5p5 have a body
# in slot class X only (#1193).
FITQ_A8_DECODE_CAPACITIES = (1, 16, 64)
# What the engine runs: the geometries with paired routed INT8 decode, and FITQ 2.0's FP32 row scales.
FITQ_A8_DECODE_GEOMETRIES = ("qwen4moe", "glmf", "nemochonk_nano", "nemochonk_flash")
# Native compute capability and top-k reply type of both paired and slot decode programs.
FITQ_A8_DECODE_TARGETS = {"coordinator": ((12, 0), "fp32"), "spark": ((12, 1), "bf16")}
# The geometries whose slot packages can hold routed INT8 decode, by role (NemoChonk's waits on paired 2x RTX
# measurements on the coordinator), and the classes whose kernel exists.
LING33_EXPERTS = ("ling33_unclamped", "ling33_clamp10")
# World -> (EP groups, TP ranks per group). Ranks within each group share the expert subset.
LING33_SPARK_LAYOUTS = {1: (1, 1), 2: (1, 2), 4: (2, 2)}
FITQ_SLOT_A8_DECODE_GEOMETRIES = {
    "coordinator": ("qwen4moe", "glmf", "hy4f", "glm", *LING33_EXPERTS),
    "spark": (*FITQ_A8_DECODE_GEOMETRIES, "hy4f", "glm", *LING33_EXPERTS),
}
FITQ_SLOT_A8_DECODE_CLASSES = ("L", "M", "H", "X")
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
FITQ_SLOT_CLASSES = {"L": _SLOT_L, "M": _SLOT_M, "H": (*_SLOT_M, 4, 10345, 1046),
                     "X": (*_SLOT_M, 4, 10345, 1035, 10355, 1046)}
# The geometries with packages of a class: only those whose loader binds slot layers. X, which is H and fq5p5, serves
# GLM Flash, Hy4-flash and both Ling-3.3 activation classes.
# The experts of glm (GLM-5.4) run in INT8 only, so it has no class X and no pair packages, and its slot packages hold
# no 16-bit program.
_SLOT_GEOMETRIES = ("glmf", "qwen4moe", "nemochonk_nano", "nemochonk_flash", "hy4f", "glm", *LING33_EXPERTS)
FITQ_SLOT_CLASS_GEOMETRIES = {"L": _SLOT_GEOMETRIES, "M": _SLOT_GEOMETRIES, "H": _SLOT_GEOMETRIES,
                              "X": ("glmf", "hy4f", *LING33_EXPERTS)}
# Preserve the INT8-only policy separately from the checkpoint layout. Ling supports A16 too.
FITQ_SLOT_ONLY_GEOMETRIES = ("glm",)
FITQ_NO_PAIRS = (*FITQ_SLOT_ONLY_GEOMETRIES, *LING33_EXPERTS)
# Gated geometries with a SwiGLU clamp (swiglu_limit=10.0): SparkInfer compiles INT8 prefill for
# their native FITQ Q pairs on both SM120 coordinator and SM121 Spark.
FITQ_CLAMPED_PAIR_A8_GEOMETRIES = ("glmf", "hy4f")
# The codes that no pair program decodes.
_SLOT_ONLY_TAGS = {20050: "fq0p5", 20075: "fq0p75", 20100: "fq1", 20125: "fq1p25", 20150: "fq1p5", 20175: "fq1p75",
                   10355: "q3k5p5"}
FITQ_SLOT_TAGS = {
    menu: "".join(_SLOT_ONLY_TAGS.get(key) or (FITQ_Q_CODES[key] or str(key)).removeprefix("fitq_") for key in menu)
    for menu in FITQ_SLOT_CLASSES.values()
}


def fitq_slot_class(codebook, bits):
    """The width class of a slot package, or None for every other package."""
    return next((name for name, menu in FITQ_SLOT_CLASSES.items()
                 if codebook == "fitq" and tuple(bits) == menu), None)


def fitq_slot_classes(geometry):
    """The slot classes, by name, that this geometry has packages of."""
    return {name: menu for name, menu in FITQ_SLOT_CLASSES.items() if geometry in FITQ_SLOT_CLASS_GEOMETRIES[name]}


def fitq_slot_bits(path, slot_class, bits):
    """Whether a package of these `bits` may hold a program of this path and class: its own class, or in a class H
    package the INT8 decode of class X (:func:`fitq_slot_a8_decode`)."""
    package = fitq_slot_class("fitq", bits)
    return package is not None and (package == slot_class or (package, path, slot_class) == ("H", "a8_decode", "X"))


def fitq_slot_a8_decode(geometry, slot_class, *, role="coordinator"):
    """The class of the routed INT8 decode programs in this role's packages of this geometry and class, or None: the
    package's own, except that a class H package takes X's where the geometry has X. Class H serves fq5 on every other
    path, and only X's INT8 decode has a body for it (#1193, on the Sparks #1246)."""
    if (geometry not in FITQ_SLOT_A8_DECODE_GEOMETRIES.get(role, ())
            or geometry not in FITQ_SLOT_CLASS_GEOMETRIES.get(slot_class, ())):
        return None
    return "X" if slot_class == "H" and geometry in FITQ_SLOT_CLASS_GEOMETRIES["X"] else slot_class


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


if __name__ == "__main__":
    # CMake configures before SparkInfer or a CUDA runtime is available.
    import sys

    if len(sys.argv) != 3:
        raise SystemExit("usage: _fitq_aot.py GEOMETRY TAG")
    geometry, tag = sys.argv[1:]
    tiers = {tag: bits for bits, tag in {
        **({} if geometry in FITQ_NO_PAIRS else FITQ_NATIVE_TAGS), **{menu: FITQ_SLOT_TAGS[menu] for menu in fitq_slot_classes(geometry).values()}}.items()}
    if tag not in tiers:
        raise SystemExit(f"expected a native FITQ tier tag of {geometry}, got {tag}")
    print(*tiers[tag], sep=";")
