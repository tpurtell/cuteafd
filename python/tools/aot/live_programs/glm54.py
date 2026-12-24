"""``*_live`` decode programs of GLM 5.4 (namespace ``glm54``): the twins of ``glm54_programs``."""
from __future__ import annotations

from live_programs import LiveExportContext, _shared


def append_live_work(work: list, ctx: LiveExportContext) -> None:
    import glm54_programs

    for family in glm54_programs.FAMILIES:
        if family in ctx.geometries:
            records = [("", "fp8")] + [(f"_kv{tag}", kernel) for (tag, kernel), _ in
                                       (_shared.MLA_KV_FORMATS[kv] for kv in ctx.kv_caches[family] if kv != "fp8")]
            work += [(family, *item) for item in glm54_programs.programs(
                family, ctx.decode_rows, ctx.prefill_rows, ctx.geometry_context(family, ctx.max_context), records,
                context_split=ctx.context_split == "on", live=True)]
    shapes = {shape for family in glm54_programs.FAMILIES if family in ctx.geometries
              for shape in glm54_programs.bf16_shapes(family)}

    def core_bf16(entry) -> bool:
        family, suffix, *_ = entry
        match = _shared.DRAFT_BF16_SUFFIX.fullmatch(suffix) if family == "draft_bf16" else None
        return match is not None and (int(match[1]), int(match[2]), "f32" if match[3] else "bf16") in shapes

    _shared.append_live_twins(work, core_bf16)
