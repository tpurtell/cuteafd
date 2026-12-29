"""FITQ 2.0 codes and slot packages, shared by the offline exporters."""
import math

EXL3_SLOT_MENUS = {"mul1": (2, 25, 3, 4, 5, 6), "mcg": (2, 3, 4, 5, 6)}

# The routed INT8 decode kernel (#1064): its row cap, and the exports that cover 1..64 rows.
FITQ_A8_DECODE_CAPACITIES = (1, 16, 64)
# Native compute capability and top-k reply type of the INT8 decode programs.
FITQ_A8_DECODE_TARGETS = {"coordinator": ((12, 0), "fp32"), "spark": ((12, 1), "bf16")}
LING33_EXPERTS = ("ling33_unclamped", "ling33_clamp10")
# Every FITQ 2.0 family serves 1..=8 Sparks by one rule (#1505): tp = gcd(N, U), ep = N // tp.
FITQ_SPARK_WORLDS = tuple(range(1, 9))


def fitq_spark_split(world: int, intermediate: int) -> tuple[int, int, int]:
    """Universal FITQ 2.0 Spark layout rule (#1505): (ep, tp, width) for 1..=8 Sparks.

    Mirrors ``cuteafd_core::tp_units::fitq_spark_split``.
    """
    if type(world) is not int or not 1 <= world <= 8:
        raise ValueError(f"FITQ 2.0 Spark layout requires 1..=8 Sparks, got {world!r}")
    if type(intermediate) is not int or intermediate <= 0 or intermediate % 128 != 0:
        raise ValueError(f"FITQ 2.0 intermediate must be a positive multiple of 128, got {intermediate!r}")
    units = intermediate // 128
    tp = math.gcd(world, units)
    ep = world // tp
    return ep, tp, (units // tp) * 128


def fitq_ep_compiled_experts(total_experts: int, ep: int) -> int:
    """Upper-limit expert count compiled into a slot program: ceil(E / ep)."""
    if type(total_experts) is not int or type(ep) is not int or ep < 1 or total_experts < ep:
        raise ValueError(f"invalid FITQ EP partition: total_experts={total_experts!r}, ep={ep!r}")
    return (total_experts + ep - 1) // ep


def fitq_auto_spark_worlds(family: str, intermediate: int | None = None) -> tuple[int, ...] | None:
    """Per-family default auto-selected FITQ 2.0 Spark counts when SPARK_COUNT is unset.

    Mirrors ``cuteafd_core::tp_units::fitq_auto_spark_worlds`` (the even-split counts each
    family accepted prior to #1505; not every count has a live hardware measurement yet).
    Explicit ``SPARK_COUNT=1..=8`` is always admitted.
    """
    if family in ("glm5_flash", "qwen4_moe"):
        return (1, 2, 4, 8)
    if family in ("hy4_flash", "ling33"):
        return (1, 2, 4)
    if family == "glm54":
        return (2, 4)
    if family == "nemochonk":
        return (1, 2, 4, 7, 8) if intermediate == 7168 else (1, 2, 4, 8)
    return None


# The geometries whose slot packages can hold routed INT8 decode, by role.
FITQ_SLOT_A8_DECODE_GEOMETRIES = {
    role: ("qwen4moe", "glmf", "nemochonk_nano", "nemochonk_flash", "hy4f", "glm", "v41", *LING33_EXPERTS)
    for role in ("coordinator", "spark")
}
# The FITQ 2.0 slot packages (#1053) hold one width class: programs that serve every layer of up to four codes of its
# menu. Class M ends at fq3p5, class X holds every code (#1477). A package is named by the class menu of the routed
# INT8 decode; each program records the menu it was compiled with. Mirrors cuteafd-loader-io `fitq2::slots::SlotClass`.
_SLOT_M = (20050, 20075, 20100, 20125, 20150, 20175, 2020, 10325, 2030, 10235)
FITQ_SLOT_CLASSES = {"M": _SLOT_M, "X": (*_SLOT_M, 4, 10345, 1035, 10355, 1046)}
# The geometries with slot packages, each of both classes: only those whose loader binds slot layers.
FITQ_SLOT_GEOMETRIES = ("glmf", "qwen4moe", "nemochonk_nano", "nemochonk_flash", "hy4f", "glm", "v41", *LING33_EXPERTS)
# The experts of glm (GLM-5.4) run in INT8 only: its slot packages hold no 16-bit program. Ling supports A16 too.
FITQ_SLOT_ONLY_GEOMETRIES = ("glm",)
# Mirror exl3_storage::tier_tag.
_CODE_TAGS = {20050: "fq0p5", 20075: "fq0p75", 20100: "fq1", 20125: "fq1p25", 20150: "fq1p5", 20175: "fq1p75",
              2020: "fq2", 10325: "q3k2p5", 2030: "fq3", 10235: "q2k3p5", 4: "4", 10345: "q3k4p5", 1035: "q3k5",
              10355: "q3k5p5", 1046: "q4k6"}
FITQ_SLOT_TAGS = {menu: "".join(_CODE_TAGS[key] for key in menu) for menu in FITQ_SLOT_CLASSES.values()}


def fitq_slot_class(codebook, bits):
    """The width class of a slot package, or None for every other package."""
    return next((name for name, menu in FITQ_SLOT_CLASSES.items()
                 if codebook == "fitq" and tuple(bits) == menu), None)


def fitq_slot_arguments(int8_prefill, *, ragged: bool = False):
    """The runtime arguments of a slot program's core and of its top-k sum, (pointers, scalars) each, in call order.
    All slot kernels share them; only the INT8 prefill also reduces inside the core. Ragged programs (#1537) append
    ``ragged_map_ptr`` as the core's final pointer argument. The engine passes values in the order a manifest lists
    them, so the exporter and the packager both compare the whole lists with these."""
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
    if ragged:
        pointers.append("ragged_map_ptr")
    return [(pointers, scalars), total]


if __name__ == "__main__":
    # CMake configures before SparkInfer or a CUDA runtime is available.
    import sys

    if len(sys.argv) != 3:
        raise SystemExit("usage: _fitq_aot.py GEOMETRY TAG")
    geometry, tag = sys.argv[1:]
    tiers = {tag: menu for menu, tag in FITQ_SLOT_TAGS.items()}
    if geometry not in FITQ_SLOT_GEOMETRIES or tag not in tiers:
        raise SystemExit(f"expected a FITQ 2.0 slot class tag of {geometry}, got {tag}")
    print(*tiers[tag], sep=";")
