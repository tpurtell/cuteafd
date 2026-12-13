//! Which programs an Inkling 2 (Small) bucketed decode section launches (#650), and the proof
//! that an installed package carries all their `*_live` twins. The planner
//! ([`super::buckets_resolved`]) and the engine's startup decision (`cuteafd-daemon`
//! `families/inkling2/live.rs`) both read [`proof`], and the engine binds from these lists.
use super::weight_layout::{CoordinatorWeights, HEAD};
use crate::formats::dense_trellis::TrellisSide;
use crate::serving_capacity::decode_graph_buckets::{effective_zero_waste_row_buckets, LiveProof, PackagedTwins};
use anyhow::Result;
use cuteafd_core::GqaRowServingLayout as Kv;
use cuteafd_ffi::{dense_trellis::{package_live_route, TrellisDType, TrellisRoute}, draft_projection::ProjectionOutput,
    inkling2::producers::{Op, Precision}};
use std::collections::BTreeSet;

/// The export capacity of the decode programs the twins mirror, and the widest bucketed decode.
pub const LIVE_DECODE_ROWS: usize = 64;

/// The producer ops a bucketed section launches (attention input, clips, gate, value norm,
/// the F32 KV writers, the residual mix and the router); every one has a `*_live` twin.
pub fn section_ops(kv_format: Kv, swa_format: Kv) -> Vec<Op> {
    let mut ops = vec![
        Op::Norm { value: false, precision: Precision::Bf16 },
        Op::Norm { value: true, precision: Precision::F32 },
        Op::Gate { situ: false, precision: Precision::F32 },
        Op::Residual { queries: 1, addend: false },
        Op::Router,
        Op::KvPack { precision: Precision::F32, format: swa_format },
    ];
    for (relative, key, global) in [(false, false, false), (false, false, true), (true, false, false),
        (true, false, true), (false, true, false)] {
        ops.push(Op::Clip { relative, key, global, precision: Precision::F32 });
    }
    if kv_format != swa_format && kv_format.bms_layout().is_none() {
        ops.push(Op::KvPack { precision: Precision::F32, format: kv_format });
    }
    ops
}

/// The BF16 ordered-K16 projections a section launches at bucket rows (`DraftProjections`):
/// every target shape except the relative-bias `(64, 1024)` projection, which keeps its
/// exact program over `rows * heads` rows.
pub fn section_projections(parts: usize) -> [(usize, usize); 7] {
    [(4608, 6144 / parts), (4608, 768 / parts), (4608, 1024 / parts), (4608, 48 / parts),
        (4608, 32 / parts), (4608, 384), (6144 / parts, 4608)]
}

/// Every exact family and BF16 projection program bucketed sections launch for these formats,
/// head parts and decode capacity (`_m64` / `_m128` for attention and FIR replay); each needs
/// its `*_live` twin. The compact projections follow the checkpoint ([`proof`]).
pub fn section_programs(kv_format: Kv, swa_format: Kv, parts: usize, decode_rows: usize) -> Result<BTreeSet<String>> {
    let cap = super::execution::replay_capacity(decode_rows);
    let tp = if parts == 2 { "_tp2" } else { "" };
    let mut programs = BTreeSet::new();
    for op in section_ops(kv_format, swa_format) {
        programs.insert(op.rank_name(parts)?);
    }
    let kv = 1024 / parts;
    let replay = if cap == 64 { "" } else { "_m128" };
    for (width, dynamic) in [(4608, false), (kv, false), (kv, true)] {
        let kind = if dynamic { "dynamic" } else { "static" };
        programs.insert(format!("inkling2_conv_{kind}_h{width}_f32_strided"));
        programs.insert(format!("inkling2_conv_{kind}_h{width}_f32_replay{replay}"));
    }
    programs.insert(format!("inkling2_local_attention_decode_{}_v2_m{cap}{tp}", swa_format.program_tag()));
    programs.insert(format!("inkling2_global_attention_decode_{}_v2_m{cap}{tp}", kv_format.program_tag()));
    programs.insert("inkling2_expert_input_quant".into());
    for (k, n) in section_projections(parts) {
        programs.insert(ProjectionOutput::F32.program_name(k, n));
    }
    Ok(programs)
}

/// The compact trellis route a section launches: a TP2 input-sharded `W_O` writes its F32
/// core for the peer reduction, every other projection its own egress.
pub fn trellis_route(side: TrellisSide) -> TrellisRoute {
    match side { TrellisSide::Input => TrellisRoute::Core, TrellisSide::Output => TrellisRoute::Local }
}

/// Row-tile edges below `max_rows` a program declares (`tiles_by_rows`): the ordered-K16
/// BF16 projections pick a tile by `rows`.
pub fn tile_edges(spec: &cuteafd_ffi::programs::ProgramSpec, max_rows: usize) -> Vec<usize> {
    let mut edges = spec.geometry.get("tiles_by_rows").and_then(|v| v.as_array()).into_iter().flatten()
        .filter_map(|entry| entry.as_array()?.first()?.as_u64())
        .filter_map(|rows| usize::try_from(rows).ok()).filter(|&rows| rows > 0 && rows < max_rows)
        .collect::<Vec<_>>();
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// What `manifest` lacks for a bucketed launch over the ranks' `targets`: the twins of
/// [`section_programs`], the compact (trellis / FP8) projections' twins on the routes the
/// sections launch, and every route edge the ladder may not straddle. The vocabulary head
/// runs outside the sections and needs none. No manifest proves nothing.
pub fn proof(manifest: Option<&serde_json::Value>, kv_format: Kv, swa_format: Kv, decode_rows: usize,
    targets: &[CoordinatorWeights]) -> LiveProof {
    let prove = || -> Result<LiveProof, String> {
        let manifest = manifest.ok_or("no installed PROGRAMS.json")?;
        let twins = PackagedTwins::new(manifest)?;
        let parts = targets.len();
        let mut missing = BTreeSet::new();
        // The native FP8 projections take their decode program through 64 rows.
        let mut edges = BTreeSet::from([("Inkling FP8 decode route", LIVE_DECODE_ROWS)]);
        for name in section_programs(kv_format, swa_format, parts, decode_rows).map_err(|error| format!("{error:#}"))? {
            missing.extend(twins.check(&name).err());
        }
        for (k, n) in section_projections(parts) {
            match twins.spec(&ProjectionOutput::F32.program_name(k, n)) {
                Ok(spec) => edges.extend(tile_edges(&spec, decode_rows).into_iter()
                    .map(|edge| ("Inkling BF16 projection tile", edge))),
                Err(error) => { missing.insert(error); }
            }
        }
        let ladder = effective_zero_waste_row_buckets(decode_rows);
        for l in targets.iter().flat_map(|target| target.core.values()).filter(|l| l.stem != HEAD) {
            let [n, k] = l.shape;
            let side = if l.side == TrellisSide::Input { 2 } else { 1 };
            match package_live_route(manifest, k, n, side, l.bits, l.codebook.marker(), TrellisDType::F32,
                Some(&format!("dense_trellis_k6_trellis_output_n{n}_f32")), trellis_route(l.side), &ladder) {
                Ok(route) => {
                    missing.extend(route.missing);
                    edges.extend(route.edges.into_iter().map(|edge| ("Inkling trellis route", edge)));
                }
                Err(error) => { missing.insert(format!("{}: {error}", l.stem)); }
            }
        }
        for p in targets.iter().flat_map(|target| target.fp8.values()).filter(|p| p.stem != HEAD) {
            let [n, k] = p.shape;
            match cuteafd_ffi::native_attention::validate_package_geometry(manifest, k, n, LIVE_DECODE_ROWS, ProjectionOutput::F32) {
                Ok((name, _)) => missing.extend(twins.check(&name).err()),
                Err(error) => { missing.insert(format!("{}: {error}", p.stem)); }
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
    fn required_programs(kv: Kv, swa: Kv, parts: usize, decode_rows: usize) -> Result<BTreeSet<String>> {
        Ok(section_programs(kv, swa, parts, decode_rows)?.iter().map(|name| cuteafd_ffi::live_program_name(name)).collect())
    }

    /// The twins name the exact programs `Kernels` binds: rank producers, strided and replay
    /// FIR, both decode attentions at the decode capacity, the quantizer and the section
    /// projections (never the relative-bias projection).
    #[test]
    fn required_twins_follow_formats_parts_and_capacity() -> Result<()> {
        let whole = required_programs(Kv::Fp8, Kv::Bf16, 1, 64)?;
        for name in ["inkling2_norm_h4608_bf16_live", "inkling2_norm_v_h8_d128_f32_live", "inkling2_gate_h6144_f32_live",
            "inkling2_clip_local_k_f32_live", "inkling2_clip_global_r_f32_live", "inkling2_residual_q1_keep_live",
            "inkling2_router_e384_k8_live", "inkling2_kv_pack_bf16_f32_v2_live", "inkling2_kv_pack_fp8_f32_v2_live",
            "inkling2_conv_static_h4608_f32_strided_live", "inkling2_conv_dynamic_h1024_f32_replay_live",
            "inkling2_local_attention_decode_bf16_v2_m64_live", "inkling2_global_attention_decode_fp8_v2_m64_live",
            "inkling2_expert_input_quant_live", "draft_bf16_k4608_n6144_f32_live", "draft_bf16_k6144_n4608_f32_live"] {
            assert!(whole.contains(name), "{name} not in {whole:?}");
        }
        assert!(!whole.iter().any(|name| name.contains("k64_n1024") || name.contains("_tp2") || name.contains("_m128")));
        let split = required_programs(Kv::Bf16, Kv::Bf16, 2, 48)?;
        for name in ["inkling2_gate_h3072_f32_live", "inkling2_clip_local_q_f32_tp2_live", "inkling2_kv_pack_bf16_f32_v2_tp2_live",
            "inkling2_norm_v_h4_d128_f32_live", "inkling2_conv_dynamic_h512_f32_strided_live",
            "inkling2_global_attention_decode_bf16_v2_m64_tp2_live", "draft_bf16_k3072_n4608_f32_live"] {
            assert!(split.contains(name), "{name} not in {split:?}");
        }
        // One shared format packs once.
        assert_eq!(split.iter().filter(|name| name.contains("kv_pack")).count(), 1);
        // The launcher defaults (`GQA_KV_CACHE=i8`, `SWA_KV_CACHE=i8`) and the other integer records.
        for parts in [1, 2] {
            let tp = if parts == 2 { "_tp2" } else { "" };
            let default = required_programs(Kv::I8, Kv::I8, parts, 64)?;
            for name in [format!("inkling2_kv_pack_i8_f32_v2{tp}_live"),
                format!("inkling2_local_attention_decode_i8_v2_m64{tp}_live"),
                format!("inkling2_global_attention_decode_i8_v2_m64{tp}_live")] {
                assert!(default.contains(&name), "{name} not in {default:?}");
            }
            assert_eq!(default.iter().filter(|name| name.contains("kv_pack")).count(), 1);
            for (kv, tag) in [(Kv::I8I4, "i8_i4"), (Kv::I4, "i4")] {
                let integer = required_programs(kv, Kv::I8, parts, 64)?;
                for name in [format!("inkling2_kv_pack_{tag}_f32_v2{tp}_live"), format!("inkling2_kv_pack_i8_f32_v2{tp}_live"),
                    format!("inkling2_global_attention_decode_{tag}_v2_m64{tp}_live")] {
                    assert!(integer.contains(&name), "{name} not in {integer:?}");
                }
            }
        }
        Ok(())
    }
}
