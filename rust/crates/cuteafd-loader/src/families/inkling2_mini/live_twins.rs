//! Which programs an Inkling 2 Mini bucketed decode graph launches (#650), and the proof that
//! an installed package carries all their `*_live` twins. The planner
//! ([`crate::families::inkling2::buckets_resolved`]) and the engine's startup decision
//! (`cuteafd-daemon` `families/inkling2_mini/live.rs`) both read [`proof`], and the engine
//! binds from these lists.
use crate::families::inkling2::live_twins::tile_edges;
use crate::serving_capacity::decode_graph_buckets::{LiveProof, PackagedTwins};
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout as Kv;
use cuteafd_ffi::{draft_projection::ProjectionOutput, inkling2::producers::Precision, inkling2_mini::producers::Op};
use std::collections::BTreeSet;

/// The export capacity of the decode programs the twins mirror, and the widest bucketed decode.
pub const LIVE_DECODE_ROWS: usize = crate::families::inkling2::live_twins::LIVE_DECODE_ROWS;

/// The BF16 projections the graph launches at bucket rows: `wo` and the router logits.
/// The relative-bias `(64, 1024)` projection keeps its exact program (`cuteafd-daemon` `inkling2_mini/layers.rs` `begin_visit`).
pub const SECTION_PROJECTIONS: [(usize, usize, ProjectionOutput); 2] =
    [(3072, 2304, ProjectionOutput::Bf16), (2304, 128, ProjectionOutput::F32)];

/// Whether the visit's attention input runs the fused `attn_prep` (local `bf16`, global
/// `bf16` / `fp8`); the integer records run the unfused clip / FIR / norm / KV-writer chain.
/// The same predicate as `begin_visit`'s fused branch.
pub fn fused_attention_input(local: bool, kv_format: Kv, swa_format: Kv) -> bool {
    if local { swa_format == Kv::Bf16 } else { kv_format.legacy().is_some() }
}

/// The producer ops the bucketed graph launches for these formats; every one has a `*_live` twin.
pub fn section_ops(kv_format: Kv, swa_format: Kv) -> Vec<Op> {
    let mut ops = vec![
        Op::FastNorm,
        Op::ResidualNorm { queries: 1 },
        Op::ResidualNorm { queries: 3 },
        Op::AttnCrossPairNorm { broadcast_dest: true },
        Op::AttnCrossPairNorm { broadcast_dest: false },
        Op::ResidualPairNorm,
        Op::LoopBlendNormFast { slots: 1, broadcast_dest: false, broadcast_weight: false },
        Op::LoopBlendNormFast { slots: 3, broadcast_dest: true, broadcast_weight: true },
        Op::LoopBlendNormFast { slots: 3, broadcast_dest: false, broadcast_weight: false },
        Op::ControllerDown,
        Op::ControllerUp,
        Op::AttnInProjLocal,
        Op::AttnInProjGlobal,
        Op::Gate { precision: Precision::Bf16 },
        Op::Router,
    ];
    for replay in [true, false] {
        for starts_block in [true, false] {
            ops.push(Op::PostAttnConv { starts_block, replay });
        }
        ops.push(Op::PostMlpConvResidual { replay });
    }
    let mut unfused = false;
    for local in [true, false] {
        if fused_attention_input(local, kv_format, swa_format) {
            for replay in [true, false] {
                ops.push(Op::AttnPrep { local, fp8: !local && kv_format == Kv::Fp8, replay });
            }
            continue;
        }
        unfused = true;
        ops.push(Op::Clip { relative: false, key: false, global: !local, precision: Precision::Bf16 });
        ops.push(Op::Clip { relative: true, key: false, global: !local, precision: Precision::Bf16 });
        let pack = Op::KvPack { precision: Precision::Bf16, format: if local { swa_format } else { kv_format } };
        if !ops.contains(&pack) { ops.push(pack); }
    }
    if unfused {
        ops.push(Op::Clip { relative: false, key: true, global: false, precision: Precision::Bf16 });
        ops.push(Op::Norm { value: true, precision: Precision::Bf16 });
    }
    ops
}

/// The `(width, global)` FIR (strided and replay) the unfused integer-KV attention input
/// launches: static `h1024` for local, dynamic `h1024` for global.
pub fn section_convolutions(kv_format: Kv, swa_format: Kv) -> Vec<(usize, bool)> {
    [true, false].into_iter().filter(|&local| !fused_attention_input(local, kv_format, swa_format))
        .map(|local| (1024, !local)).collect()
}

/// Every exact family and BF16 projection program the bucketed graph launches for these
/// formats (`DECODE_ROWS <= 64`); each needs its `*_live` twin.
pub fn section_programs(kv_format: Kv, swa_format: Kv) -> Result<BTreeSet<String>> {
    let mut programs = BTreeSet::new();
    for op in section_ops(kv_format, swa_format) {
        programs.insert(op.name()?);
    }
    for (width, global) in section_convolutions(kv_format, swa_format) {
        let kind = if global { "dynamic" } else { "static" };
        programs.insert(format!("inkling2_conv_{kind}_h{width}_f32_strided"));
        programs.insert(format!("inkling2_conv_{kind}_h{width}_f32_replay"));
    }
    programs.insert(format!("inkling2_mini_local_attention_decode_{}_v2_m{LIVE_DECODE_ROWS}", swa_format.program_tag()));
    programs.insert(format!("inkling2_mini_global_attention_decode_{}_v2_m{LIVE_DECODE_ROWS}", kv_format.program_tag()));
    programs.insert("inkling2_mini_expert_input_quant".into());
    for (k, n, output) in SECTION_PROJECTIONS {
        programs.insert(output.program_name(k, n));
    }
    Ok(programs)
}

/// What `manifest` lacks for a bucketed launch: the twins of [`section_programs`] and every
/// route edge the ladder may not straddle: the BF16 projections' and the controller up's row
/// tiles, the fused attention-input projections' small-row kernel limit, and two limits fixed
/// in the pinned kernels and absent from their export geometry (the controller-down split-K
/// decode route, `decode_limit=16` in `inkling2_loop_controller.py`, and the attention-input
/// stock TMA tile, `STOCK_TILES` rows 16 in `inkling2_mini_projections.py`). The routed-expert
/// packages' edges need the loaded modules and stay the engine's. No manifest proves nothing.
pub fn proof(manifest: Option<&serde_json::Value>, kv_format: Kv, swa_format: Kv, decode_rows: usize) -> LiveProof {
    let prove = || -> Result<LiveProof, String> {
        let twins = PackagedTwins::new(manifest.ok_or("no installed PROGRAMS.json")?)?;
        let name = |op: Op| op.name().map_err(|error| format!("{error:#}"));
        let mut missing = BTreeSet::new();
        let mut edges = BTreeSet::from([("Inkling 2 Mini controller down decode route", 16),
            ("Inkling 2 Mini attention-input stock tile", 16)]);
        for program in section_programs(kv_format, swa_format).map_err(|error| format!("{error:#}"))? {
            missing.extend(twins.check(&program).err());
        }
        let tiled = SECTION_PROJECTIONS.into_iter()
            .map(|(k, n, output)| ("Inkling 2 Mini BF16 projection tile", output.program_name(k, n)))
            .chain([("Inkling 2 Mini controller up tile", name(Op::ControllerUp)?)]);
        for (label, program) in tiled {
            match twins.spec(&program) {
                Ok(spec) => edges.extend(tile_edges(&spec, decode_rows).into_iter().map(|edge| (label, edge))),
                Err(error) => { missing.insert(error); }
            }
        }
        for op in [Op::AttnInProjLocal, Op::AttnInProjGlobal] {
            let program = name(op)?;
            match twins.spec(&program).and_then(|spec| spec.geometry["small_row_max"].as_u64()
                .and_then(|rows| usize::try_from(rows).ok()).ok_or_else(|| format!("{program} lacks small_row_max"))) {
                Ok(small) => { edges.insert(("Inkling 2 Mini attention-input small-row kernel", small)); }
                Err(error) => { missing.insert(error); }
            }
        }
        Ok(LiveProof { missing: missing.into_iter().collect(), edges: edges.into_iter().collect() })
    };
    prove().unwrap_or_else(|error| LiveProof { missing: vec![error], edges: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `*_live` twin names of [`section_programs`].
    fn required_programs(kv: Kv, swa: Kv) -> Result<BTreeSet<String>> {
        Ok(section_programs(kv, swa)?.iter().map(|name| cuteafd_ffi::live_program_name(name)).collect())
    }

    /// The twins name the exact programs `MiniKernels` binds: the fused glue on every launch,
    /// `attn_prep` for the fused records and the BF16 clip / norm / KV writer / `h1024` FIR
    /// chain for the integer ones, both decode attentions at `m64`, the quantizer and the
    /// two BF16 projections (never the relative-bias projection).
    #[test]
    fn required_twins_follow_formats() -> Result<()> {
        let always = ["inkling2_mini_fast_norm_h2304_bf16_live", "inkling2_mini_residual_norm_q1_c5_live",
            "inkling2_mini_residual_norm_q3_c5_live", "inkling2_mini_attn_cross_pair_norm_live",
            "inkling2_mini_attn_cross_pair_norm_bcast_live", "inkling2_mini_residual_pair_norm_s1_live",
            "inkling2_mini_loop_blend_norm_fast_s1_live", "inkling2_mini_loop_blend_norm_fast_s3_live",
            "inkling2_mini_loop_blend_norm_fast_s3_bcast_live", "inkling2_mini_controller_down_live",
            "inkling2_mini_controller_up_live", "inkling2_mini_attn_in_proj_local_live",
            "inkling2_mini_attn_in_proj_global_live", "inkling2_mini_gate_h3072_bf16_live",
            "inkling2_mini_router_e128_k8_live", "inkling2_mini_post_attn_conv_start_replay_live",
            "inkling2_mini_post_attn_conv_cont_strided_live", "inkling2_mini_post_mlp_conv_residual_replay_live",
            "inkling2_mini_post_mlp_conv_residual_strided_live", "inkling2_mini_expert_input_quant_live",
            "draft_bf16_k3072_n2304_live", "draft_bf16_k2304_n128_f32_live"];
        // Fused records: `attn_prep` packs, so no clip, value norm, KV writer or FIR twin.
        let fused = required_programs(Kv::Fp8, Kv::Bf16)?;
        for name in always.iter().copied().chain(["inkling2_mini_attn_prep_local_bf16_replay_live",
            "inkling2_mini_attn_prep_local_bf16_strided_live", "inkling2_mini_attn_prep_global_fp8_replay_live",
            "inkling2_mini_attn_prep_global_fp8_strided_live", "inkling2_mini_local_attention_decode_bf16_v2_m64_live",
            "inkling2_mini_global_attention_decode_fp8_v2_m64_live"]) {
            assert!(fused.contains(name), "{name} not in {fused:?}");
        }
        assert!(!fused.iter().any(|name| name.contains("clip") || name.contains("kv_pack") || name.contains("inkling2_conv_")
            || name.contains("norm_v") || name.contains("k64_n1024") || name.contains("m128") || name.contains("fast_router")));
        assert_eq!(required_programs(Kv::Bf16, Kv::Bf16)?.iter().filter(|n| n.contains("attn_prep_global_bf16")).count(), 2);
        // The launcher defaults (`GQA_KV_CACHE=i8`, `SWA_KV_CACHE=i8`): no `attn_prep`.
        let default = required_programs(Kv::I8, Kv::I8)?;
        for name in always.iter().copied().chain(["inkling2_mini_clip_local_q_bf16_live",
            "inkling2_mini_clip_local_r_bf16_live", "inkling2_mini_clip_global_q_bf16_live",
            "inkling2_mini_clip_global_r_bf16_live", "inkling2_mini_clip_local_k_bf16_live",
            "inkling2_mini_norm_v_h8_d128_bf16_live", "inkling2_mini_kv_pack_i8_bf16_v2_live",
            "inkling2_conv_static_h1024_f32_strided_live", "inkling2_conv_static_h1024_f32_replay_live",
            "inkling2_conv_dynamic_h1024_f32_strided_live", "inkling2_conv_dynamic_h1024_f32_replay_live",
            "inkling2_mini_local_attention_decode_i8_v2_m64_live", "inkling2_mini_global_attention_decode_i8_v2_m64_live"]) {
            assert!(default.contains(name), "{name} not in {default:?}");
        }
        assert!(!default.iter().any(|name| name.contains("attn_prep") || name.contains("h2304_f32")));
        assert_eq!(default.iter().filter(|name| name.contains("kv_pack")).count(), 1, "one shared i8 writer");
        // Mixed: a fused local ring with an integer global record, and the reverse.
        let mixed = required_programs(Kv::I8I4, Kv::Bf16)?;
        assert!(mixed.contains("inkling2_mini_attn_prep_local_bf16_strided_live")
            && mixed.contains("inkling2_mini_kv_pack_i8_i4_bf16_v2_live")
            && mixed.contains("inkling2_conv_dynamic_h1024_f32_replay_live")
            && !mixed.iter().any(|name| name.contains("conv_static") || name.contains("clip_local_q")));
        let reverse = required_programs(Kv::Fp8, Kv::I8)?;
        assert!(reverse.contains("inkling2_mini_attn_prep_global_fp8_replay_live")
            && reverse.contains("inkling2_mini_kv_pack_i8_bf16_v2_live")
            && reverse.contains("inkling2_conv_static_h1024_f32_strided_live")
            && !reverse.iter().any(|name| name.contains("conv_dynamic") || name.contains("clip_global")));
        assert_eq!(required_programs(Kv::I4, Kv::I8)?.iter().filter(|name| name.contains("kv_pack")).count(), 2);
        Ok(())
    }
}
