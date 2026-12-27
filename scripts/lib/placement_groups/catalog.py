"""Ownership, job partitioning and catalog input selection."""
from __future__ import annotations

from .identity import relative

FAMILIES = {
    "shared-core": ("dense_trellis_k6", "native_attention", "draft_bf16", "nvfp4_w4a16", "exlr8_dense",
                    "expert_partial", "expert_reply", "fir"),
    "v4": ("dsv4f", "dsv4f2", "dsv4p", "dsv4p2", "native_experts"),
    "v41": ("v41", "v41_dspark"),
    "glm": ("glm", "glm2", "glm_stage", "glm2_stage", "exlr8"),
    "glmf": ("glmf", "glmf2", "glmf_stage", "glmf2_stage", "exlr8_glmf"),
    "glm54": ("glm54", "glm54_tp2"),
    "mimo": ("mimo", "mimo2", "mimop", "mimop2", "mimof", "mimof2"),
    "qwen": ("qwen4", "qwen42", "qwen35", "qwen38", "qwen4moe"),
    "step5": ("step5", "step52"),
    "kimi": ("kimik3", "kimik31", "kimi_split", "kimi_pmul1x_k2_shared", "kimi_bms_candidate"),
    "muse": ("muse", "muse2"),
    "ml4": ("ml4", "ml42"),
    "hy4": ("hy4", "hy42", "hy4f", "hy4f2"),
    "minimax": ("minimax",),
    "inkling2": ("inkling2", "inkling2_mini", "inkling_draft"),
    "ergo": ("ergo_attention", "ergo_mxfp4", "ergo_exl3", "ergo_tp"),
    "ernie55f": ("ernie55", "ernie55f"),
    "lfm3": ("lfm3",),
    "ling3": ("ling3", "ling32"),
    "ling33": ("ling33", "ling332", "ling33_post10", "ling33_unclamped", "ling33_clamp10"),
    "nemochonk": ("nemochonk", "nemochonk_nano"),
}
OWNERS = {family: owner for owner, families in FAMILIES.items() for family in families}
V41 = {"v41-fp8": "V41_FP8_AOT.json", "v41-experts": "V41_EXPERT_AOT.json",
       **{"v41-" + role: f"V41_EXPERT_WORKSPACES/mxfp4_{role}.json"
          for role in ("rtx_backbone", "rtx_tp2", "dspark_tp2")}}
CONTEXTS = ("131072", "1048576")
PRO_PACKAGE = "exl3/exl3-dsv4p-k23"


def package_owner(job):
    name, exporter, args = job
    if name in V41:
        return "v41"
    if exporter not in ("package_fp8_moe_aot.py", "package_exl3_aot.py"):
        raise ValueError(f"unassigned package {name}")
    geometry = args[args.index("--geometry") + 1]
    if geometry.startswith(("inkling2_mini_", "inkling2_")):
        geometry = "inkling2"
    if geometry not in OWNERS:
        raise ValueError(f"unassigned geometry {geometry}")
    return OWNERS[geometry]


def _job(program, scope):
    family = program["family"]
    if family not in OWNERS:
        raise ValueError(f"unknown generic family {family}")
    owner = OWNERS[family]
    if family == "native_experts":
        if program["name"].startswith("native_experts_v41_"):
            owner = "v41"
        elif not program["name"].startswith(("native_experts_dsv4f_", "native_experts_dsv4p_")):
            raise ValueError("unassigned expert width")
    suffix = owner
    if owner == "shared-core":
        suffix += "/" + family
    if owner == "mimo":
        suffix += "/" + family + ("/attention" if program["op"] == "attention" else "/base")
    if scope != "all" and (scope not in CONTEXTS or owner != "v4"):
        raise ValueError("unexpected V4 program")
    return relative(scope + "/programs/" + suffix)


def local_owner(name):
    return name.split("/")[2]


def dense_recipe(dense, families, a8_decode=(), fitq_codes=()):
    """Use the native reducer with every contributor, including non-winning prefixes.

    `a8_decode`: the families whose core has INT8 decode programs (`--fitq-a8-decode-families`).
    `fitq_codes`: the FITQ codes that the core has programs of besides fq6 and plain8 (`--fitq-dense-codes`)."""
    families = list(families)
    if len(families) != len(set(families)) or not families:
        raise ValueError("invalid dense family order")
    shared = dense.shared_codebooks(families)
    policies = dense.row_policies(families)
    # Ergo shares transforms, but has a separate static MUL1 projection policy.
    static = dense.static_row_policies(families) if "ergo" in families else []
    for item in dense.shapes_for(tuple(f for f in families if f != "ergo")):
        name, bits = item[0], dense._bits(item)
        actual = [p["codebook"] for p in policies if p["shape"] == name and p.get("bits", 6) == bits]
        if actual != list(dense._codebooks(name, bits, shared)):
            raise ValueError(f"incomplete shared codebooks for {name}")
    decode = {"row_policies": policies}
    if fitq_codes:
        dense.add_fitq_extra_codes([], decode, families, fitq_codes)
    if a8_decode:
        dense.add_fitq_a8_decode([], decode, families, a8_families=a8_decode)
    # This catalog is built for SM120 alone (`normalizer.split`).
    v41 = dense.v41_program_names(families, dense.V41_ARCH) if hasattr(dense, "v41_program_names") else []
    mul1 = dense.mul1_program_names(families, dense.MUL1_DECODE_ARCH) if hasattr(dense, "mul1_program_names") else []
    return {
        "architectures": families,
        **decode,
        **({"static_row_policies": static} if static else {}),
        **({"v41_programs": v41} if v41 else {}),
        **({"mul1_programs": mul1} if mul1 else {}),
    }
