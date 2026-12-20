//! Qwen4 MoE native FITQ 2.0 `#1061` streaming staging planner and
//! `Family::fitq2_executable_plan` admission (#930 Part 2).
//!
//! Connects Qwen4 MoE's catalog, memory table, and program-bank verifier cleanly
//! to `#1061`'s shared staging descriptors (`plan_exact_staging`,
//! `plan_dense_staging`, `plan_routed_layer_staging`, `resident_accounting`) and
//! `Family::fitq2_executable_plan`, preserving zero `"other"` bytes and exact
//! byte parity across `1/2` RTX and `1/2/4/8` Sparks (including EP2 x TP4 on 8
//! Sparks).

use super::{
    layer_routed_arena_layout, manifest_shard_inventory_sha256, resolve_bank_prefill_policy,
    resolve_exact_tensor_layer, resolve_routed_pair, verify_program_bank, ProgramBankVerification,
    Qwen4Fitq2Catalog, Qwen4Fitq2MemoryTable, Qwen4Fitq2RankPartition, Qwen4Fitq2Topology,
    ResolvedFitq2Prefill, FITQ2_DECODE_ROWS, FITQ2_RTX_WORLDS, FITQ2_SPARK_WORLDS,
};
use crate::{
    families::qwen4::{
        core::expected as keep_list_expected,
        core_admission::stem_layer,
        Qwen4Config,
    },
    placement::families::qwen4::moe_plan::{is_public_rht128_i4mr, MountMode},
    serving_capacity::{
        qwen_cache_geometry_placed_rows, qwen_cache_geometry_placed_rows_bms_candidate,
        qwen_cache_geometry_rows_for_moe_rht128, qwen_step_scratch_rows,
        qwen_step_workspace_requests, qwen4_moe_resolve_reserve_for_cut, QwenGraphShapeKey,
        QWEN_UNIT_ROWS,
    },
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{
    memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item as MemoryItem, MemoryLayout},
    memory_policy::MemoryPolicy,
    Exl3RowPolicy, ExpertGeometry, SparkReplyFormat,
};
use cuteafd_loader_io::formats::{
    exl3_contract::{mtp, routed},
    exl3_storage::{fitq_fixed_factor, fitq_srow_header_bytes, FITQ_Q4K6},
    fitq2::{check_n64_major_geometry, check_slice, fitq2_marker_tile_bytes, Kind, Manifest, Record},
};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{
            dense_staging_arena_layout, plan_dense_staging, plan_exact_staging,
            plan_routed_layer_staging, resident_accounting,
            routed_projections_peak_transient_bytes, DenseProjectionStaging, ExactTensorStaging,
            ExpertTileOrder, MatrixBytes, PhysicalPart, ResidentAccounting, RoutedLayerStaging,
            RoutedProjectionKind, RoutedProjectionSource, RoutedTierStaging, RoutedWordTransform,
        },
        trellis_core::CoreSplit,
    },
    placement::{
        inventory::loaded_code_allowance, reserve, ArchContext, AttentionPlacement, Onboard,
    },
    plan::{
        checkpoint::{CheckpointView, CoreView},
        fitq_prefill::{Policy, Request},
    },
    serving_capacity::{
        decode_graph_buckets::BucketsMode,
        prefill_waves::{prefill_shape, PrefillOverrides},
        WeightArenaLayout,
    },
};
use cuteafd_loader_plan::plan::{
    family::{Hint, RuntimeStatus},
    fitq2::{ExecutablePlan, Fitq2PlanContext},
    layout::LayoutOptions,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::PathBuf,
};

const INSTALLED_MANIFEST: &str = "/opt/cuteafd/share/PROGRAMS.json";

/// Complete `#1061`-backed native FITQ 2.0 staging plan for Qwen4 MoE across `1/2` RTX
/// coordinator ranks and `0/1/2/4/8` Spark ranks.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Fitq2StagingPlan {
    /// Model geometry from which this staging plan was constructed.
    pub geometry: Qwen4Config,
    /// Cluster topology (`rtx_ranks`, `spark_ranks`, `onboard_layers`, `total_layers`, etc.).
    pub topology: Qwen4Fitq2Topology,
    /// Optional 2-RTX contiguous layer split cut (`None` = default midpoint split).
    pub split_cut: Option<usize>,
    /// Declared manifest identity string (`catalog.weights_sha256`).
    pub weights_sha256: String,
    /// Canonical two-tier routed code pair (`catalog.routed_pair`).
    pub routed_pair: [usize; 2],
    /// Active dense keep-list core code markers (`catalog.core_codes_present`).
    pub core_codes_present: BTreeSet<usize>,
    /// Resolved FITQ 2.0 prefill policy used to build this staging plan.
    pub resolved_prefill: ResolvedFitq2Prefill,
    /// Active non-quantized (`Kind::Exact`) checkpoint tensors owned by each RTX rank.
    pub rtx_exact: Vec<Vec<ExactTensorStaging>>,
    /// Dense keep-list projections (`fq6` / `plain8`, `CoreSplit::Whole`) owned by each RTX rank.
    pub rtx_dense: Vec<Vec<DenseProjectionStaging>>,
    /// Onboarded routed MoE layers (`0..onboard_layers`) staged on each RTX rank.
    pub rtx_routed: Vec<Vec<(usize, RoutedLayerStaging)>>,
    /// Remote routed MoE layers (`onboard_layers..total_layers`) staged on each Spark rank
    /// (supports pure TP `1/2/4` AND EP2 x TP4 `8` Sparks).
    pub spark_routed: Vec<Vec<(usize, RoutedLayerStaging)>>,
    /// Cluster-wide `#1061` exact resident accounting (`other_bytes == 0`).
    pub accounting: ResidentAccounting,
    /// Per-RTX-rank `#1061` exact resident accounting (`other_bytes == 0`).
    pub rtx_accounting: Vec<ResidentAccounting>,
    /// Per-Spark-rank `#1061` exact resident accounting (`other_bytes == 0`).
    pub spark_accounting: Vec<ResidentAccounting>,
    /// Routed expert tile storage order (`InputMajor` default, or `N64Major`).
    pub tile_order: ExpertTileOrder,
}

enum Fc1Source<'a> {
    Split {
        gate: (&'a str, &'a Record),
        up: (&'a str, &'a Record),
    },
    Fused((&'a str, &'a Record)),
}

struct ExpertRaw<'a> {
    gate: Option<(&'a str, &'a Record)>,
    up: Option<(&'a str, &'a Record)>,
    fused: Option<(&'a str, &'a Record)>,
    down: Option<(&'a str, &'a Record)>,
}

struct LayerRoutedRecords<'a> {
    prefix: String,
    codes: BTreeSet<usize>,
    experts: BTreeMap<usize, ExpertRaw<'a>>,
}

fn index_routed_records<'a>(
    manifest: &'a Manifest,
    num_layers: usize,
) -> Result<BTreeMap<usize, LayerRoutedRecords<'a>>> {
    let mut by_layer = BTreeMap::<usize, LayerRoutedRecords<'a>>::new();
    for (name, r) in &manifest.records {
        let Kind::Linear { marker, .. } = &r.kind else {
            continue;
        };
        if mtp(name, num_layers) || !routed(name) {
            continue;
        }
        let Some((layer_prefix, tail)) = name.split_once(".experts.") else {
            bail!("{name}: routed FITQ 2.0 record missing .experts. separator");
        };
        let layer_token = layer_prefix
            .strip_prefix("model.language_model.layers.")
            .or_else(|| layer_prefix.strip_prefix("model.layers."))
            .and_then(|rest| rest.strip_suffix(".mlp"))
            .with_context(|| format!("{name}: unexpected Qwen4 MoE routed layer prefix {layer_prefix}"))?;
        let layer: usize = layer_token
            .parse()
            .with_context(|| format!("{name}: invalid layer index {layer_token:?}"))?;
        ensure!(
            layer < num_layers,
            "{name}: routed layer {layer} >= num_layers {num_layers}"
        );
        let (exp_str, proj_raw) = tail
            .split_once('.')
            .with_context(|| format!("{name}: missing expert projection suffix"))?;
        let expert: usize = exp_str
            .parse()
            .with_context(|| format!("{name}: invalid expert index {exp_str:?}"))?;
        let proj = proj_raw.strip_suffix(".weight").unwrap_or(proj_raw);
        ensure!(
            r.parts.contains_key("streams"),
            "{name}: routed FITQ 2.0 requires packed streams"
        );
        let entry = by_layer.entry(layer).or_insert_with(|| LayerRoutedRecords {
            prefix: layer_prefix.to_owned(),
            codes: BTreeSet::new(),
            experts: BTreeMap::new(),
        });
        ensure!(
            entry.prefix == layer_prefix,
            "layer {layer}: mixed routed prefixes ({} vs {layer_prefix})",
            entry.prefix
        );
        entry.codes.insert(*marker as usize);
        let exp = entry.experts.entry(expert).or_insert(ExpertRaw {
            gate: None,
            up: None,
            fused: None,
            down: None,
        });
        match proj {
            "gate_proj" | "gate" | "w1" => {
                ensure!(exp.gate.replace((name.as_str(), r)).is_none(), "{name}: duplicate gate");
            }
            "up_proj" | "up" | "w3" => {
                ensure!(exp.up.replace((name.as_str(), r)).is_none(), "{name}: duplicate up");
            }
            "gate_up_proj" | "gate_up" => {
                ensure!(
                    exp.fused.replace((name.as_str(), r)).is_none(),
                    "{name}: duplicate gate_up"
                );
            }
            "down_proj" | "down" | "w2" => {
                ensure!(exp.down.replace((name.as_str(), r)).is_none(), "{name}: duplicate down");
            }
            _ => bail!("{name}: unknown routed projection {proj:?}"),
        }
    }
    Ok(by_layer)
}

fn add_u64(total: &mut u64, n: u64) -> Result<()> {
    *total = total
        .checked_add(n)
        .context("FITQ 2.0 routed staging byte overflow")?;
    Ok(())
}

/// Build the `#1061`-compatible [`RoutedLayerStaging`] descriptor for one Qwen4 MoE layer on
/// `part` (supporting both pure-TP `1/2` RTX / `1/2/4` Sparks AND EP2 x TP4 `8` Sparks, plus
/// mixed-pair checkpoints where an individual layer uses a single-code subset of
/// `catalog.routed_pair`).
pub fn plan_qwen4_routed_layer_staging(
    view: &CheckpointView,
    catalog: &Qwen4Fitq2Catalog,
    layer: usize,
    part: &Qwen4Fitq2RankPartition,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<RoutedLayerStaging> {
    let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
    if a8 {
        manifest.a8.require_a8()?;
    }
    let index = index_routed_records(manifest, catalog.geometry.layers)?;
    let layer_rec = index
        .get(&layer)
        .with_context(|| format!("missing FITQ 2.0 routed records for layer {layer}"))?;
    // When this partition owns all experts (`ep_world == 1`) and the layer's own code set
    // resolves to `catalog.routed_pair`, delegate directly to `#1061`'s shared
    // `plan_routed_layer_staging`.
    if part.ep_world == 1
        && part.expert_start == 0
        && part.expert_count == catalog.geometry.experts
        && resolve_routed_pair(&layer_rec.codes).ok() == Some(catalog.routed_pair)
    {
        return plan_routed_layer_staging(
            view,
            &layer_rec.prefix,
            part.tp_world,
            part.tp_rank,
            spark,
            a8,
            tile_order,
        );
    }
    build_routed_layer_staging_from_indexed(
        manifest, catalog, layer_rec, part, spark, a8, tile_order,
    )
}

fn build_routed_layer_staging_from_indexed(
    manifest: &Manifest,
    catalog: &Qwen4Fitq2Catalog,
    layer_rec: &LayerRoutedRecords<'_>,
    part: &Qwen4Fitq2RankPartition,
    spark: bool,
    a8: bool,
    tile_order: ExpertTileOrder,
) -> Result<RoutedLayerStaging> {
    if a8 {
        manifest.a8.require_a8()?;
    }
    let layer_prefix = &layer_rec.prefix;
    let experts = part.expert_count;
    let expert_end = part
        .expert_start
        .checked_add(experts)
        .context("EP expert range overflow")?;
    ensure!(
        experts > 0 && experts <= 1024 && expert_end <= catalog.geometry.experts,
        "{layer_prefix}: invalid partition expert range {}..{} (total {})",
        part.expert_start,
        expert_end,
        catalog.geometry.experts
    );

    let hidden = catalog.geometry.hidden;
    let global_intermediate = catalog.geometry.moe_intermediate;
    let local_intermediate = part.width;
    let intermediate_start = part.intermediate_start;
    ensure!(
        global_intermediate == local_intermediate * part.tp_world
            && intermediate_start == part.tp_rank * local_intermediate,
        "{layer_prefix}: inconsistent TP partition {part:?}"
    );
    check_slice(local_intermediate, hidden)?;
    check_slice(hidden, local_intermediate)?;

    let tiers_markers: [usize; 2] = catalog.routed_pair;
    let mut parsed_experts = Vec::with_capacity(experts);
    for (local_expert, global_expert) in (part.expert_start..expert_end).enumerate() {
        let raw = layer_rec.experts.get(&global_expert).with_context(|| {
            format!("{layer_prefix}.experts.{global_expert}: missing routed expert")
        })?;
        let down = raw.down.with_context(|| {
            format!("{layer_prefix}.experts.{global_expert}: missing down projection")
        })?;
        let fc1 = match (raw.fused, raw.gate, raw.up) {
            (Some(fused), None, None) => Fc1Source::Fused(fused),
            (None, Some(gate), Some(up)) => Fc1Source::Split { gate, up },
            _ => bail!(
                "{layer_prefix}.experts.{global_expert}: Qwen4 MoE requires gated split gate/up or fused gate_up"
            ),
        };
        ensure!(
            down.1.shape == [hidden, global_intermediate],
            "{}: expected down shape [{hidden}, {global_intermediate}], got {:?}",
            down.0,
            down.1.shape
        );
        match &fc1 {
            Fc1Source::Fused((name, r)) => {
                ensure!(
                    r.shape == [global_intermediate * 2, hidden],
                    "{name}: expected fused shape [{}, {hidden}], got {:?}",
                    global_intermediate * 2,
                    r.shape
                );
            }
            Fc1Source::Split { gate, up } => {
                ensure!(
                    gate.1.shape == [global_intermediate, hidden]
                        && up.1.shape == [global_intermediate, hidden],
                    "{}: expected FC1 shape [{global_intermediate}, {hidden}]",
                    gate.0
                );
                let Kind::Linear {
                    marker: gm,
                    sign_in: gs,
                } = &gate.1.kind
                else {
                    unreachable!()
                };
                let Kind::Linear {
                    marker: um,
                    sign_in: us,
                } = &up.1.kind
                else {
                    unreachable!()
                };
                ensure!(
                    gm == um && gs == us,
                    "{}: gate and up require matching codes and input signs",
                    up.0
                );
            }
        }
        parsed_experts.push((local_expert, fc1, down));
    }

    let gated = true;
    let kinds_len = 3usize;
    let stride = experts * tiers_markers.len();
    let descriptor_bits = if experts <= 512 { 9 } else { 10 };
    let mut descriptor_map = vec![-1i32; 3 * stride];
    let mut counts = [[0usize; 3]; 2];
    let mut locals = vec![[0usize; 3]; experts];
    let mut expert_fc1_tiers = vec![0u8; experts];
    let mut expert_fc2_tiers = vec![0u8; experts];

    let marker_of = |r: &Record| -> u32 {
        match r.kind {
            Kind::Linear { marker, .. } => marker,
            _ => unreachable!(),
        }
    };
    let tier_of = |marker: u32| -> Result<usize> {
        tiers_markers
            .iter()
            .position(|&t| t == marker as usize)
            .with_context(|| {
                format!("{layer_prefix}: code marker {marker} absent from pair {tiers_markers:?}")
            })
    };

    for (local_expert, fc1, down) in &parsed_experts {
        let fc1_marker = match fc1 {
            Fc1Source::Fused((_, r)) => marker_of(r),
            Fc1Source::Split { up: (_, r), .. } => marker_of(r),
        };
        let fc2_marker = marker_of(down.1);
        let fc1_tier = tier_of(fc1_marker)?;
        let fc2_tier = tier_of(fc2_marker)?;
        expert_fc1_tiers[*local_expert] = fc1_tier as u8;
        expert_fc2_tiers[*local_expert] = fc2_tier as u8;

        for (kind, tier) in [
            (RoutedProjectionKind::Gate, fc1_tier),
            (RoutedProjectionKind::Up, fc1_tier),
            (RoutedProjectionKind::Down, fc2_tier),
        ] {
            let slot = kind.slot();
            let local = counts[tier][slot];
            ensure!(
                local < (1 << descriptor_bits),
                "{layer_prefix}: expert descriptor slot overflow"
            );
            locals[*local_expert][slot] = local;
            descriptor_map[slot * stride + *local_expert] =
                ((tier << descriptor_bits) | local) as i32;
            counts[tier][slot] += 1;
        }
    }

    for &marker_bits in &tiers_markers {
        let tbytes = fitq2_marker_tile_bytes(marker_bits as u32)
            .with_context(|| format!("{layer_prefix}: unknown FITQ 2.0 marker {marker_bits}"))?;
        if tile_order == ExpertTileOrder::N64Major {
            check_n64_major_geometry(local_intermediate, hidden, tbytes)?;
            check_n64_major_geometry(hidden, local_intermediate, tbytes)?;
        }
    }

    let mut tiers = Vec::with_capacity(2);
    let mut arena_regions = Vec::<(String, usize)>::with_capacity(16);
    let mut srow_header_bytes = 0u64;
    let mut empty_tier_guard_bytes = 0u64;

    for (tier_idx, &marker_bits) in tiers_markers.iter().enumerate() {
        let tbytes = fitq2_marker_tile_bytes(marker_bits as u32)
            .with_context(|| format!("{layer_prefix}: unknown FITQ 2.0 marker {marker_bits}"))?;
        let one = (hidden / 16) * (local_intermediate / 16) * tbytes;
        let gate_count = counts[tier_idx][0];
        let up_count = counts[tier_idx][1];
        let down_count = counts[tier_idx][2];
        let w13_logical = (gate_count + up_count) * one;
        let w2_logical = down_count * one;
        let w13_arena = w13_logical.max(16);
        let w2_arena = w2_logical.max(16);
        if w13_logical == 0 {
            add_u64(&mut empty_tier_guard_bytes, 16)?;
        }
        if w2_logical == 0 {
            add_u64(&mut empty_tier_guard_bytes, 16)?;
        }
        arena_regions.push((format!("tier{tier_idx}_w13"), w13_arena));
        arena_regions.push((format!("tier{tier_idx}_w2"), w2_arena));

        let header = fitq_srow_header_bytes(marker_bits);
        let fixed_factor = if header > 0 {
            Some(fitq_fixed_factor(marker_bits).with_context(|| {
                format!("{layer_prefix}: FITQ tier {marker_bits} lacks canonical unit factor")
            })?)
        } else {
            None
        };
        let w13_rows_bytes = (gate_count + up_count) * local_intermediate * 4;
        let w2_rows_bytes = down_count * hidden * 4;
        let srow_arena = |rows_bytes: usize,
                          guard_acc: &mut u64,
                          hdr_acc: &mut u64|
         -> Result<(usize, usize)> {
            add_u64(hdr_acc, header as u64)?;
            let logical = header + rows_bytes;
            let arena = if rows_bytes == 0 {
                add_u64(guard_acc, 16)?;
                header + 16
            } else {
                logical
            };
            Ok((logical, arena))
        };
        let (w13_srow_logical, w13_srow_arena) =
            srow_arena(w13_rows_bytes, &mut empty_tier_guard_bytes, &mut srow_header_bytes)?;
        let (w2_srow_logical, w2_srow_arena) =
            srow_arena(w2_rows_bytes, &mut empty_tier_guard_bytes, &mut srow_header_bytes)?;

        tiers.push(RoutedTierStaging {
            tier_index: tier_idx,
            marker: marker_bits as u32,
            tile_bytes: tbytes,
            word_transform: RoutedWordTransform::from_marker(marker_bits as u32)?,
            tile_order,
            srow_header_bytes: header,
            srow_fixed_factor_bits: fixed_factor,
            gate_count,
            up_count,
            down_count,
            w13_logical_bytes: w13_logical,
            w13_arena_bytes: w13_arena,
            w2_logical_bytes: w2_logical,
            w2_arena_bytes: w2_arena,
            w13_srow_logical_bytes: w13_srow_logical,
            w13_srow_arena_bytes: w13_srow_arena,
            w2_srow_logical_bytes: w2_srow_logical,
            w2_srow_arena_bytes: w2_srow_arena,
        });
    }

    let gate_suh_bytes = stride * hidden * 2;
    let up_suh_bytes = stride * hidden * 2;
    let down_svh_bytes = stride * hidden * 2;
    let inter_rot_bytes = stride * local_intermediate * kinds_len * 2;
    arena_regions.push(("gate_suh".into(), gate_suh_bytes));
    arena_regions.push(("up_suh".into(), up_suh_bytes));
    arena_regions.push(("down_svh".into(), down_svh_bytes));
    arena_regions.push(("intermediate_rotations".into(), inter_rot_bytes));

    let global_to_combined: Vec<i32> = (0..experts as i32).collect();
    let dummy_scales = vec![0i32];
    let unit_scales = vec![0x3f80_0000u32 as i32; experts];
    let descriptor_map_bytes = descriptor_map.len() * 4;
    let g2c_bytes = global_to_combined.len() * 4;
    let dummy_bytes = dummy_scales.len() * 4;
    let unit_bytes = unit_scales.len() * 4;
    arena_regions.push(("descriptor_map".into(), descriptor_map_bytes));
    arena_regions.push(("global_to_combined".into(), g2c_bytes));
    arena_regions.push(("dummy_scales".into(), dummy_bytes));
    arena_regions.push(("unit_scales".into(), unit_bytes));
    let descriptor_bytes = (descriptor_map_bytes + g2c_bytes + dummy_bytes + unit_bytes) as u64;

    for tier in &tiers {
        arena_regions.push((
            format!("tier{}_w13_srow", tier.tier_index),
            tier.w13_srow_arena_bytes,
        ));
        arena_regions.push((
            format!("tier{}_w2_srow", tier.tier_index),
            tier.w2_srow_arena_bytes,
        ));
    }

    let mut projections = Vec::with_capacity(experts * kinds_len);
    let mut matrix_bytes = MatrixBytes::default();

    let mut push_proj = |local_expert: usize,
                         kind: RoutedProjectionKind,
                         slot_idx: usize,
                         record_name: &str,
                         record: &Record,
                         n_offset: usize,
                         k_offset: usize,
                         local_n: usize,
                         local_k: usize|
     -> Result<()> {
        let Kind::Linear { marker, sign_in } = &record.kind else {
            unreachable!()
        };
        let tier_index = tier_of(*marker)?;
        let tier = &tiers[tier_index];
        let proj_slot = kind.slot();
        let tier_slot = locals[local_expert][proj_slot]
            + if kind == RoutedProjectionKind::Up {
                counts[tier_index][0]
            } else {
                0
            };
        let tiles_bytes = (local_k / 16) * (local_n / 16) * tier.tile_bytes;
        let row_scales_bytes = local_n * 4;
        let input_signs_bytes = local_k * 2;
        let output_signs_bytes = local_n * 2;

        let sign_record = manifest
            .records
            .get(sign_in)
            .with_context(|| format!("{record_name}: missing sign_in {sign_in}"))?;

        let (tiles_buffer, srow_buffer) = if kind.is_down() {
            (
                format!("tier{tier_index}_w2"),
                format!("tier{tier_index}_w2_srow"),
            )
        } else {
            (
                format!("tier{tier_index}_w13"),
                format!("tier{tier_index}_w13_srow"),
            )
        };
        let tiles_offset = tier_slot * tiles_bytes;
        let srow_offset = tier.srow_header_bytes + tier_slot * row_scales_bytes;

        let make_rot_dests = |is_hidden: bool, buf_name: &str, bytes: usize| -> Vec<(String, usize)> {
            (0..tiers_markers.len())
                .map(|copy| {
                    let global = copy * experts + local_expert;
                    let off = if is_hidden {
                        global * bytes
                    } else {
                        (global * kinds_len + slot_idx) * bytes
                    };
                    (buf_name.to_owned(), off)
                })
                .collect()
        };

        let (in_signs_destinations, out_signs_destinations) = match kind {
            RoutedProjectionKind::Gate => (
                make_rot_dests(true, "gate_suh", input_signs_bytes),
                make_rot_dests(false, "intermediate_rotations", output_signs_bytes),
            ),
            RoutedProjectionKind::Up => (
                make_rot_dests(true, "up_suh", input_signs_bytes),
                make_rot_dests(false, "intermediate_rotations", output_signs_bytes),
            ),
            RoutedProjectionKind::Down => (
                make_rot_dests(false, "intermediate_rotations", input_signs_bytes),
                make_rot_dests(true, "down_svh", output_signs_bytes),
            ),
        };

        add_u64(&mut matrix_bytes.tiles, tiles_bytes as u64)?;
        add_u64(&mut matrix_bytes.row_scales, row_scales_bytes as u64)?;
        add_u64(&mut matrix_bytes.input_signs, input_signs_bytes as u64)?;
        add_u64(&mut matrix_bytes.output_signs, output_signs_bytes as u64)?;

        projections.push(RoutedProjectionSource {
            record_name: record_name.to_owned(),
            expert: local_expert,
            kind,
            tier_index,
            tier_slot,
            marker: *marker,
            word_transform: tier.word_transform,
            tile_order,
            tile_bytes: tier.tile_bytes,
            global_shape: [record.shape[0], record.shape[1]],
            local_shape: [local_n, local_k],
            k_tile_range: k_offset / 16..(k_offset + local_k) / 16,
            n_tile_range: n_offset / 16..(n_offset + local_n) / 16,
            s_row_range: n_offset..n_offset + local_n,
            in_sign_range: k_offset..k_offset + local_k,
            out_sign_range: n_offset..n_offset + local_n,
            sign_in_record: sign_in.clone(),
            weights_part: PhysicalPart::from_record(record, "streams")?,
            s_row_part: PhysicalPart::from_record(record, "s_row")?,
            out_signs_part: PhysicalPart::from_record(record, "out_signs")?,
            in_signs_part: PhysicalPart::from_record(sign_record, "bits")?,
            tiles_bytes,
            row_scales_bytes,
            input_signs_bytes,
            output_signs_bytes,
            tiles_buffer,
            tiles_offset,
            srow_buffer,
            srow_offset,
            in_signs_destinations,
            out_signs_destinations,
        });
        Ok(())
    };

    for (local_expert, fc1, down) in parsed_experts {
        match fc1 {
            Fc1Source::Fused((name, r)) => {
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Gate,
                    0,
                    name,
                    r,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Up,
                    1,
                    name,
                    r,
                    global_intermediate + intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Down,
                    2,
                    down.0,
                    down.1,
                    0,
                    intermediate_start,
                    hidden,
                    local_intermediate,
                )?;
            }
            Fc1Source::Split { gate, up } => {
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Gate,
                    0,
                    gate.0,
                    gate.1,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Up,
                    1,
                    up.0,
                    up.1,
                    intermediate_start,
                    0,
                    local_intermediate,
                    hidden,
                )?;
                push_proj(
                    local_expert,
                    RoutedProjectionKind::Down,
                    2,
                    down.0,
                    down.1,
                    0,
                    intermediate_start,
                    hidden,
                    local_intermediate,
                )?;
            }
        }
    }

    let transient_expert_staging_bytes = routed_projections_peak_transient_bytes(&projections)?;
    let total_rotation_arena_bytes =
        (gate_suh_bytes + up_suh_bytes + down_svh_bytes + inter_rot_bytes) as u64;
    let unique_rotation_bytes = matrix_bytes
        .input_signs
        .checked_add(matrix_bytes.output_signs)
        .context("FITQ 2.0 unique rotation overflow")?;
    let replicated_rotation_bytes = total_rotation_arena_bytes
        .checked_sub(unique_rotation_bytes)
        .context("FITQ 2.0 replicated rotation underflow")?;

    let arena = WeightArenaLayout::new(format!("fitq2/{layer_prefix}"), arena_regions.clone())?;
    let arena_bytes = arena.bytes() as u64;
    let arena_alignment_bytes = arena.padding_bytes() as u64;

    let plan = RoutedLayerStaging {
        layer_prefix: layer_prefix.clone(),
        spark,
        world: part.tp_world,
        rank: part.tp_rank,
        experts,
        hidden,
        global_intermediate,
        local_intermediate,
        intermediate_start,
        gated,
        tile_order,
        tiers,
        descriptor_map,
        global_to_combined,
        dummy_scales,
        unit_scales,
        expert_fc1_tiers,
        expert_fc2_tiers,
        projections,
        arena_regions,
        matrix_bytes,
        replicated_rotation_bytes,
        srow_header_bytes,
        empty_tier_guard_bytes,
        descriptor_bytes,
        arena_alignment_bytes,
        arena_bytes,
        transient_expert_staging_bytes,
    };
    plan.verify_accounting()?;
    Ok(plan)
}

impl Qwen4Fitq2StagingPlan {
    /// Build the complete `#1061` staging plan (exact, dense, routed, and `ResidentAccounting`)
    /// for `catalog` and `topology`.
    pub fn build(
        view: &CheckpointView,
        catalog: &Qwen4Fitq2Catalog,
        topology: &Qwen4Fitq2Topology,
        split_cut: Option<usize>,
        resolved_prefill: ResolvedFitq2Prefill,
        tile_order: ExpertTileOrder,
    ) -> Result<Self> {
        ensure!(
            topology.total_layers == catalog.geometry.layers,
            "topology layers ({}) != catalog layers ({})",
            topology.total_layers,
            catalog.geometry.layers
        );
        let manifest = view.fitq2().context("missing FITQ 2.0 manifest")?;
        let owners = topology.layer_owners(split_cut)?;

        // 1. Exact (`Kind::Exact`) tensors via `#1061` `plan_exact_staging`, partitioned by owning RTX rank.
        let all_exact = plan_exact_staging(view)?;
        let mut rtx_exact: Vec<Vec<ExactTensorStaging>> = vec![Vec::new(); topology.rtx_ranks];
        for tensor in &all_exact {
            let owner = resolve_exact_tensor_layer(
                &tensor.record_name,
                tensor.layer,
                catalog.geometry.layers,
            )?
            .map_or(0, |layer| owners[layer]);
            rtx_exact[owner].push(tensor.clone());
        }

        // 2. Dense keep-list projections via `#1061` `plan_dense_staging` (`CoreSplit::Whole`),
        //    partitioned by owning RTX rank.
        let expected_dense = keep_list_expected(&catalog.geometry);
        let all_dense =
            plan_dense_staging(view, &expected_dense, 0, 1, |_| Some(CoreSplit::Whole))?;
        ensure!(
            all_dense.len() == catalog.core_projections.len(),
            "FITQ 2.0 dense staging projection count ({}) differs from catalog ({})",
            all_dense.len(),
            catalog.core_projections.len()
        );
        let mut rtx_dense: Vec<Vec<DenseProjectionStaging>> = vec![Vec::new(); topology.rtx_ranks];
        for proj in &all_dense {
            let owner = match stem_layer(&proj.stem) {
                Some(layer) => owners[layer],
                None => {
                    ensure!(proj.stem == "lm_head", "unexpected non-layer dense stem {}", proj.stem);
                    0
                }
            };
            rtx_dense[owner].push(proj.clone());
        }

        // 3. Index routed records once and build per-rank `#1061` `RoutedLayerStaging` descriptors.
        let routed_index = index_routed_records(manifest, catalog.geometry.layers)?;
        let rtx_a8 = resolved_prefill.rtx_routed == Policy::Int8;
        let spark_a8 = resolved_prefill.spark_routed == Some(Policy::Int8);

        let mut rtx_routed: Vec<Vec<(usize, RoutedLayerStaging)>> =
            vec![Vec::new(); topology.rtx_ranks];
        for rank in 0..topology.rtx_ranks {
            let part = topology.rtx_partition(&catalog.geometry, rank)?;
            for layer in 0..topology.onboard_layers {
                let layer_rec = routed_index
                    .get(&layer)
                    .with_context(|| format!("missing FITQ 2.0 routed layer {layer}"))?;
                let staged = build_routed_layer_staging_from_indexed(
                    manifest,
                    catalog,
                    layer_rec,
                    &part,
                    false,
                    rtx_a8,
                    tile_order,
                )?;
                rtx_routed[rank].push((layer, staged));
            }
        }

        let mut spark_routed: Vec<Vec<(usize, RoutedLayerStaging)>> =
            vec![Vec::new(); topology.spark_ranks];
        if topology.has_spark_layers() {
            for rank in 0..topology.spark_ranks {
                let part = topology.spark_partition(&catalog.geometry, rank)?;
                for layer in topology.onboard_layers..topology.total_layers {
                    let layer_rec = routed_index
                        .get(&layer)
                        .with_context(|| format!("missing FITQ 2.0 routed layer {layer}"))?;
                    let staged = build_routed_layer_staging_from_indexed(
                        manifest,
                        catalog,
                        layer_rec,
                        &part,
                        true,
                        spark_a8,
                        tile_order,
                    )?;
                    spark_routed[rank].push((layer, staged));
                }
            }
        }

        // 4. Exact `#1061` resident accounting (`other_bytes == 0`) per rank and cluster-wide.
        let mut rtx_accounting = Vec::with_capacity(topology.rtx_ranks);
        for rank in 0..topology.rtx_ranks {
            let routed_refs: Vec<&RoutedLayerStaging> =
                rtx_routed[rank].iter().map(|(_, l)| l).collect();
            rtx_accounting.push(resident_accounting(
                &rtx_exact[rank],
                &rtx_dense[rank],
                &routed_refs,
            )?);
        }
        let mut spark_accounting = Vec::with_capacity(topology.spark_ranks);
        for rank in 0..topology.spark_ranks {
            let routed_refs: Vec<&RoutedLayerStaging> =
                spark_routed[rank].iter().map(|(_, l)| l).collect();
            spark_accounting.push(resident_accounting(&[], &[], &routed_refs)?);
        }
        let all_routed_refs: Vec<&RoutedLayerStaging> = rtx_routed
            .iter()
            .flat_map(|layers| layers.iter().map(|(_, l)| l))
            .chain(
                spark_routed
                    .iter()
                    .flat_map(|layers| layers.iter().map(|(_, l)| l)),
            )
            .collect();
        let accounting = resident_accounting(&all_exact, &all_dense, &all_routed_refs)?;

        Ok(Self {
            geometry: catalog.geometry.clone(),
            topology: topology.clone(),
            split_cut,
            weights_sha256: catalog.weights_sha256.clone(),
            routed_pair: catalog.routed_pair,
            core_codes_present: catalog.core_codes_present.clone(),
            resolved_prefill,
            rtx_exact,
            rtx_dense,
            rtx_routed,
            spark_routed,
            accounting,
            rtx_accounting,
            spark_accounting,
            tile_order,
        })
    }

    /// Validate that all per-rank vectors on this staging plan have consistent lengths matching
    /// `self.topology`.
    pub fn validate_rank_vectors(&self) -> Result<()> {
        ensure!(
            self.rtx_exact.len() == self.topology.rtx_ranks
                && self.rtx_dense.len() == self.topology.rtx_ranks
                && self.rtx_routed.len() == self.topology.rtx_ranks
                && self.rtx_accounting.len() == self.topology.rtx_ranks,
            "FITQ 2.0 staging plan RTX vector lengths disagree with topology \
             (topology.rtx_ranks={}, exact={}, dense={}, routed={}, accounting={})",
            self.topology.rtx_ranks,
            self.rtx_exact.len(),
            self.rtx_dense.len(),
            self.rtx_routed.len(),
            self.rtx_accounting.len()
        );
        ensure!(
            self.spark_routed.len() == self.topology.spark_ranks
                && self.spark_accounting.len() == self.topology.spark_ranks,
            "FITQ 2.0 staging plan Spark vector lengths disagree with topology \
             (topology.spark_ranks={}, routed={}, accounting={})",
            self.topology.spark_ranks,
            self.spark_routed.len(),
            self.spark_accounting.len()
        );
        Ok(())
    }

    /// Verify strict structural binding between this staging plan and a verified
    /// `(view, catalog, topology, bank)` tuple before any device upload is authorized.
    ///
    /// Checks `view` against `catalog`'s declared manifest identity (`fitq_manifest.json`
    /// `weights_sha256`), `CheckpointView::fingerprint()` (`config.json`, `fitq_manifest.json`,
    /// `model.safetensors.index.json`, optional `cuteafd.json`), and validated safetensors
    /// shard-header inventory (`manifest_shard_inventory_sha256`), then re-derives the
    /// canonical [`Qwen4Fitq2StagingPlan`] directly from `(view, catalog, topology, bank)`
    /// (including recomputed [`resident_accounting`] per rank and cluster-wide) and requires
    /// exact structural equality across every rank's `rtx_exact`, `rtx_dense`, `rtx_routed`,
    /// `rtx_accounting`, `spark_routed`, `spark_accounting`, and cluster `accounting`.
    ///
    /// **Scope of snapshot identity verification:** this check verifies manifest identity
    /// (`weights_sha256`), checkpoint metadata digests, and safetensors shard-header tensor
    /// layout/inventory without re-hashing multi-GiB shard payloads on rank load; raw shard
    /// payload integrity against `weights_sha256` is verified out-of-band by checkpoint
    /// publication/verification (`cuteafd-loader-io/src/formats/fitq2/integrity.rs`).
    pub fn verify_binding(
        &self,
        view: &CheckpointView,
        catalog: &Qwen4Fitq2Catalog,
        topology: &Qwen4Fitq2Topology,
        bank: &ProgramBankVerification,
    ) -> Result<()> {
        self.validate_rank_vectors()?;
        self.accounting.validate()?;
        ensure!(
            self.topology == *topology,
            "FITQ 2.0 staging plan topology ({:?}) differs from verified topology ({:?})",
            self.topology,
            topology
        );
        ensure!(
            self.topology.total_layers == catalog.geometry.layers,
            "FITQ 2.0 verified topology total_layers ({}) != catalog layers ({})",
            self.topology.total_layers,
            catalog.geometry.layers
        );
        ensure!(
            self.geometry == catalog.geometry,
            "FITQ 2.0 staging plan model geometry (layers={}, hidden={}, experts={}, intermediate={}) \
             differs from verified catalog (layers={}, hidden={}, experts={}, intermediate={})",
            self.geometry.layers,
            self.geometry.hidden,
            self.geometry.experts,
            self.geometry.moe_intermediate,
            catalog.geometry.layers,
            catalog.geometry.hidden,
            catalog.geometry.experts,
            catalog.geometry.moe_intermediate
        );
        ensure!(
            self.split_cut.is_none(),
            "FITQ 2.0 staging plan split_cut ({:?}) differs from verified bank default layer split (None)",
            self.split_cut
        );
        ensure!(
            self.weights_sha256 == catalog.weights_sha256,
            "FITQ 2.0 staging plan manifest identity (weights_sha256={}) differs from verified catalog ({})",
            self.weights_sha256,
            catalog.weights_sha256
        );
        ensure!(
            self.core_codes_present == catalog.core_codes_present,
            "FITQ 2.0 staging plan dense core codes ({:?}) differ from verified catalog ({:?})",
            self.core_codes_present,
            catalog.core_codes_present
        );
        ensure!(
            self.routed_pair == catalog.routed_pair,
            "FITQ 2.0 staging plan routed pair ({:?}) differs from verified catalog ({:?})",
            self.routed_pair,
            catalog.routed_pair
        );
        ensure!(
            bank.package_name == catalog.package_name(),
            "FITQ 2.0 verified program bank package ({}) differs from catalog package ({})",
            bank.package_name,
            catalog.package_name()
        );
        ensure!(
            self.resolved_prefill == bank.resolved_prefill,
            "FITQ 2.0 staging plan resolved prefill policy ({:?}) differs from verified program bank ({:?})",
            self.resolved_prefill,
            bank.resolved_prefill
        );

        // Verify snapshot view metadata and safetensors shard-header inventory against catalog
        // before re-deriving the canonical staging plan.
        ensure!(
            view.mode() == CoreView::Original,
            "FITQ 2.0 snapshot view mode ({}) must be original (no MC views)",
            view.mode().name()
        );
        let snap_manifest = view
            .fitq2()
            .context("FITQ 2.0 snapshot view missing fitq_manifest.json")?;
        ensure!(
            snap_manifest.weights_sha256 == catalog.weights_sha256,
            "FITQ 2.0 snapshot manifest identity (weights_sha256={}) differs from verified catalog ({})",
            snap_manifest.weights_sha256,
            catalog.weights_sha256
        );
        ensure!(
            view.fingerprint() == catalog.view_fingerprint,
            "FITQ 2.0 snapshot metadata fingerprint ({}) differs from verified catalog ({})",
            view.fingerprint(),
            catalog.view_fingerprint
        );
        let snap_inventory = manifest_shard_inventory_sha256(snap_manifest);
        ensure!(
            snap_inventory == catalog.shard_inventory_sha256,
            "FITQ 2.0 snapshot safetensors shard-header inventory differs from verified catalog"
        );

        // Re-derive the canonical staging plan directly from `(view, catalog, topology, bank)`
        // (including per-rank and cluster `resident_accounting`) and verify exact structural
        // equality across every exact, dense, routed, and accounting descriptor.
        let canonical = Self::build(
            view,
            catalog,
            topology,
            None,
            bank.resolved_prefill,
            self.tile_order,
        )?;

        for rank in 0..topology.rtx_ranks {
            let got_exact = &self.rtx_exact[rank];
            let exp_exact = &canonical.rtx_exact[rank];
            if got_exact != exp_exact {
                ensure!(
                    got_exact.len() == exp_exact.len(),
                    "RTX rank {rank} exact staging entry count ({}) differs from canonical plan ({})",
                    got_exact.len(),
                    exp_exact.len()
                );
                for (idx, (got, exp)) in got_exact.iter().zip(exp_exact).enumerate() {
                    ensure!(
                        got == exp,
                        "RTX rank {rank} exact staging entry [{idx}] ({} <- {}:{}) differs from \
                         canonical entry ({} <- {}:{})",
                        got.record_name,
                        got.part.shard,
                        got.part.tensor_name,
                        exp.record_name,
                        exp.part.shard,
                        exp.part.tensor_name
                    );
                }
            }

            let got_dense = &self.rtx_dense[rank];
            let exp_dense = &canonical.rtx_dense[rank];
            if got_dense != exp_dense {
                ensure!(
                    got_dense.len() == exp_dense.len(),
                    "RTX rank {rank} dense staging projection count ({}) differs from canonical plan ({})",
                    got_dense.len(),
                    exp_dense.len()
                );
                for (idx, (got, exp)) in got_dense.iter().zip(exp_dense).enumerate() {
                    ensure!(
                        got == exp,
                        "RTX rank {rank} dense staging descriptor [{idx}] ({} <- {}:{}) differs \
                         from canonical descriptor ({} <- {}:{})",
                        got.stem,
                        got.weights_part.shard,
                        got.weights_part.tensor_name,
                        exp.stem,
                        exp.weights_part.shard,
                        exp.weights_part.tensor_name
                    );
                }
            }

            let got_routed = &self.rtx_routed[rank];
            let exp_routed = &canonical.rtx_routed[rank];
            ensure!(
                got_routed.len() == exp_routed.len(),
                "RTX rank {rank} routed layer count ({}) differs from canonical plan ({})",
                got_routed.len(),
                exp_routed.len()
            );
            for ((got_layer, got_staged), (exp_layer, exp_staged)) in
                got_routed.iter().zip(exp_routed)
            {
                ensure!(
                    got_layer == exp_layer,
                    "RTX rank {rank} routed layer {got_layer} != canonical layer {exp_layer}"
                );
                got_staged.verify_accounting()?;
                ensure!(
                    got_staged == exp_staged,
                    "RTX rank {rank} routed layer {got_layer} staging descriptor (prefix {}) \
                     differs from canonical descriptor (prefix {})",
                    got_staged.layer_prefix,
                    exp_staged.layer_prefix
                );
            }

            let got_acc = &self.rtx_accounting[rank];
            let exp_acc = &canonical.rtx_accounting[rank];
            got_acc.validate()?;
            ensure!(
                got_acc == exp_acc,
                "RTX rank {rank} resident/transient accounting ({got_acc:?}) differs from \
                 canonical descriptor accounting ({exp_acc:?})"
            );
        }

        for rank in 0..topology.spark_ranks {
            let got_routed = &self.spark_routed[rank];
            let exp_routed = &canonical.spark_routed[rank];
            ensure!(
                got_routed.len() == exp_routed.len(),
                "Spark rank {rank} routed layer count ({}) differs from canonical plan ({})",
                got_routed.len(),
                exp_routed.len()
            );
            for ((got_layer, got_staged), (exp_layer, exp_staged)) in
                got_routed.iter().zip(exp_routed)
            {
                ensure!(
                    got_layer == exp_layer,
                    "Spark rank {rank} routed layer {got_layer} != canonical layer {exp_layer}"
                );
                got_staged.verify_accounting()?;
                ensure!(
                    got_staged == exp_staged,
                    "Spark rank {rank} routed layer {got_layer} staging descriptor (prefix {}) \
                     differs from canonical descriptor (prefix {})",
                    got_staged.layer_prefix,
                    exp_staged.layer_prefix
                );
            }

            let got_acc = &self.spark_accounting[rank];
            let exp_acc = &canonical.spark_accounting[rank];
            got_acc.validate()?;
            ensure!(
                got_acc == exp_acc,
                "Spark rank {rank} resident/transient accounting ({got_acc:?}) differs from \
                 canonical descriptor accounting ({exp_acc:?})"
            );
        }

        ensure!(
            self.accounting == canonical.accounting,
            "FITQ 2.0 cluster resident/transient accounting ({:?}) differs from canonical \
             descriptor accounting ({:?})",
            self.accounting,
            canonical.accounting
        );
        ensure!(
            self == &canonical,
            "FITQ 2.0 staging plan differs structurally from canonical plan derived from \
             verified snapshot/catalog/topology/bank"
        );
        Ok(())
    }

    /// Assert exact byte-for-byte, offset-for-offset parity between this `#1061` staging plan
    /// and a [`Qwen4Fitq2MemoryTable`].
    pub fn verify_memory_table_parity(
        &self,
        catalog: &Qwen4Fitq2Catalog,
        table: &Qwen4Fitq2MemoryTable,
    ) -> Result<()> {
        self.validate_rank_vectors()?;
        self.accounting.validate()?;
        let expected_table_sparks = if self.topology.has_spark_layers() {
            self.topology.spark_ranks
        } else {
            0
        };
        ensure!(
            self.topology.rtx_ranks == table.rtx_ranks.len()
                && expected_table_sparks == table.spark_ranks.len(),
            "FITQ 2.0 staging plan rank counts differ from memory table"
        );

        let mut sum_resident = 0u64;
        for (rank, rtx_mem) in table.rtx_ranks.iter().enumerate() {
            let acc = self
                .rtx_accounting
                .get(rank)
                .with_context(|| format!("missing RTX rank {rank} accounting"))?;
            let dense = self
                .rtx_dense
                .get(rank)
                .with_context(|| format!("missing RTX rank {rank} dense plan"))?;
            let routed = self
                .rtx_routed
                .get(rank)
                .with_context(|| format!("missing RTX rank {rank} routed plan"))?;
            acc.validate()?;
            sum_resident = sum_resident
                .checked_add(acc.total_resident_bytes)
                .context("FITQ 2.0 RTX resident sum overflow")?;
            ensure!(
                acc.exact_bytes == rtx_mem.exact_weight_bytes,
                "RTX rank {rank} exact bytes mismatch: staging {} vs memory table {}",
                acc.exact_bytes,
                rtx_mem.exact_weight_bytes
            );
            let staged_dense_arena = dense_staging_arena_layout(
                format!("qwen4moe:fitq2.core.rtx{rank}.weights"),
                dense,
            )?;
            ensure!(
                staged_dense_arena == rtx_mem.core.weight_arena,
                "RTX rank {rank} dense core WeightArenaLayout differs between #1061 staging \
                 ({} bytes, {} views) and Qwen4Fitq2MemoryTable ({} bytes, {} views)",
                staged_dense_arena.bytes(),
                staged_dense_arena.views().len(),
                rtx_mem.core.weight_arena.bytes(),
                rtx_mem.core.weight_arena.views().len()
            );
            ensure!(
                routed.len() == rtx_mem.onboard_layers.len(),
                "RTX rank {rank} routed layer count mismatch"
            );
            for ((layer, staged), (&mem_layer, &mem_bytes)) in routed
                .iter()
                .zip(
                    rtx_mem
                        .onboard_layers
                        .iter()
                        .zip(&rtx_mem.per_layer_routed_bytes),
                )
            {
                ensure!(*layer == mem_layer, "RTX rank {rank} routed layer order mismatch");
                verify_routed_layer_parity(catalog, *layer, &rtx_mem.partition, staged, mem_bytes)?;
            }
        }

        if table.spark_ranks.is_empty() {
            for rank in 0..self.topology.spark_ranks {
                let acc = self
                    .spark_accounting
                    .get(rank)
                    .with_context(|| format!("missing Spark rank {rank} accounting"))?;
                let routed = self
                    .spark_routed
                    .get(rank)
                    .with_context(|| format!("missing Spark rank {rank} routed plan"))?;
                acc.validate()?;
                ensure!(
                    routed.is_empty() && acc.total_resident_bytes == 0,
                    "Spark rank {rank} has unexpected routed weights with zero Spark table ranks"
                );
            }
        } else {
            for (rank, spark_mem) in table.spark_ranks.iter().enumerate() {
                let acc = self
                    .spark_accounting
                    .get(rank)
                    .with_context(|| format!("missing Spark rank {rank} accounting"))?;
                let routed = self
                    .spark_routed
                    .get(rank)
                    .with_context(|| format!("missing Spark rank {rank} routed plan"))?;
                acc.validate()?;
                sum_resident = sum_resident
                    .checked_add(acc.total_resident_bytes)
                    .context("FITQ 2.0 Spark resident sum overflow")?;
                ensure!(
                    routed.len() == spark_mem.layers.len(),
                    "Spark rank {rank} routed layer count mismatch"
                );
                for ((layer, staged), (&mem_layer, &mem_bytes)) in routed
                    .iter()
                    .zip(
                        spark_mem
                            .layers
                            .iter()
                            .zip(&spark_mem.per_layer_arena_bytes),
                    )
                {
                    ensure!(*layer == mem_layer, "Spark rank {rank} routed layer order mismatch");
                    verify_routed_layer_parity(
                        catalog,
                        *layer,
                        &spark_mem.partition,
                        staged,
                        mem_bytes,
                    )?;
                }
            }
        }

        ensure!(
            sum_resident == self.accounting.total_resident_bytes,
            "FITQ 2.0 per-rank resident sum ({sum_resident}) != cluster accounting ({})",
            self.accounting.total_resident_bytes
        );
        Ok(())
    }
}

fn verify_routed_layer_parity(
    catalog: &Qwen4Fitq2Catalog,
    layer: usize,
    part: &Qwen4Fitq2RankPartition,
    staged: &RoutedLayerStaging,
    table_layer_bytes: usize,
) -> Result<()> {
    staged.verify_accounting()?;
    let arena = staged.arena_layout(format!("parity/layer{layer}/rank{}", part.rank))?;
    let (table_bufs, table_total) = layer_routed_arena_layout(catalog, layer, part)?;
    ensure!(
        table_total == table_layer_bytes,
        "layer {layer} table bytes mismatch"
    );
    ensure!(
        table_bufs.len() == staged.arena_regions.len(),
        "layer {layer}: buffer count mismatch ({} vs {})",
        table_bufs.len(),
        staged.arena_regions.len()
    );
    for (name, table_off, table_bytes) in &table_bufs {
        let view = arena
            .view(name)
            .with_context(|| format!("layer {layer}: staged arena missing view {name}"))?;
        ensure!(
            view.offset() == *table_off,
            "layer {layer} view {name}: offset {} != table offset {table_off}",
            view.offset()
        );
        ensure!(
            view.bytes() == *table_bytes,
            "layer {layer} view {name}: size {} != table size {table_bytes}",
            view.bytes()
        );
    }
    let page = 2usize * 1024 * 1024;
    let rounded = usize::try_from(staged.arena_bytes)?
        .checked_next_multiple_of(page)
        .context("layer arena 2 MiB rounding overflow")?;
    ensure!(
        rounded == table_total,
        "layer {layer}: rounded staged arena ({rounded}) != memory table ({table_total})"
    );
    Ok(())
}

fn is_incomplete_fixture_error(err: &anyhow::Error) -> bool {
    let msg = format!("{err:#}");
    msg.contains("missing dense core keep-list projection")
        || msg.contains("missing layer ")
        || msg.contains("has no active routed-expert codes")
}

fn core_format_label(catalog: &Qwen4Fitq2Catalog) -> String {
    if catalog.core_codes_present.len() == 1 {
        if catalog.core_codes_present.contains(&FITQ_Q4K6) {
            return "fitq2-fq6".into();
        }
        if catalog.core_codes_present.contains(&8) {
            return "fitq2-plain8".into();
        }
    }
    "fitq2-dense".into()
}

/// Resolve `Family::fitq2_executable_plan` for `Qwen4Moe` (`#930` Part 2).
///
/// - Returns `Ok(None)` for incomplete/minimal inventory fixtures (preserving
///   `fitq2_native_plan_reports_stored_weights_without_authorizing_launch` and
///   inventory-only fail-closed behavior).
/// - Fails closed (`fits = false`, `placement_supported = false`, `runtime = Planned`)
///   when `--layout` is omitted, when the installed FITQ 2.0 AOT program bank
///   (`fitq_srow_bytes = 4` + 7 compact-core stages + `exl3-qwen4moe-k<tag>-fitq`) is
///   missing or incompatible (e.g. pre-C5/C6 `fitq_srow_bytes = 2`), or when launch
///   options violate Qwen4 MoE FITQ 2.0 invariants.
/// - Produces the full solved [`MemoryLayout`] (exact tensors, dense `fq6`/`plain8` core,
///   routed expert arenas/workspaces, compact stages & trellis projection scratch, GDN/GQA
///   step workspaces, GDN/PLE state & marks, CUDA graph reserve, GQA KV pool, and Spark
///   arenas/owners/RDMA/process resident, with `other_bytes == 0`) when verified.
pub fn executable_plan(ctx: &Fitq2PlanContext<'_>) -> Result<Option<ExecutablePlan>> {
    // Minimal/partial inventory fixtures (no dense keep-list) remain inventory-only (`Ok(None)`).
    if ctx.inventory.dense_bytes == 0 {
        return Ok(None);
    }
    let catalog = match Qwen4Fitq2Catalog::open(ctx.view) {
        Ok(cat) => cat,
        Err(err) if is_incomplete_fixture_error(&err) => return Ok(None),
        Err(err) => return Err(err),
    };

    let rtx = ctx.rtx_gpus;
    let sparks = ctx.options.placement.spark_ranks();
    ensure!(
        FITQ2_RTX_WORLDS.contains(&rtx),
        "Qwen4 MoE FITQ 2.0 supports 1 or 2 RTX coordinator ranks, got {rtx}"
    );
    ensure!(
        sparks == 0 || FITQ2_SPARK_WORLDS.contains(&sparks),
        "Qwen4 MoE FITQ 2.0 supports 0, 1, 2, 4 or 8 Spark ranks (even H128 / EP2xTP4 only), got {sparks}"
    );

    let tile_order = ExpertTileOrder::InputMajor;

    // Without `--layout` (no RTX device budgets / manifest), report exact `#1061` resident
    // accounting while keeping launch unauthorized (`fits = false`, `runtime = Planned`).
    let Some(layout) = ctx.options.layout.as_ref() else {
        let prefill_rows = if sparks == 0 { 4096 } else { 2752 };
        let prefill_waves = if sparks == 0 { 1 } else { 3 };
        let onboard = if sparks == 0 { catalog.geometry.layers } else { 0 };
        let topology = Qwen4Fitq2Topology::new(
            rtx,
            sparks,
            onboard,
            catalog.geometry.layers,
            prefill_rows,
            prefill_waves,
            FITQ2_DECODE_ROWS,
            MountMode::DirectMount,
        )?;
        let spark_reply =
            SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false);
        let caps = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE)
            .capacities(topology.bound_rows())?;
        let prefill = resolve_bank_prefill_policy(
            &catalog,
            &topology,
            None,
            &caps,
            ctx.options.fitq_prefill,
            spark_reply,
        )
        .unwrap_or(ResolvedFitq2Prefill {
            core: Policy::Exact,
            rtx_routed: Policy::Exact,
            spark_routed: topology.has_spark_layers().then_some(Policy::Exact),
        });
        let staging =
            Qwen4Fitq2StagingPlan::build(ctx.view, &catalog, &topology, None, prefill, tile_order)?;
        return Ok(Some(ExecutablePlan {
            runtime: RuntimeStatus::Planned,
            accounting: staging.accounting,
            expert_tile_order: staging.tile_order,
            memory_layout: None,
            placement_supported: false,
            fits: false,
            hints: vec![Hint {
                what: "Qwen4 MoE native FITQ 2.0 executable admission requires --layout (device budgets and verified FITQ 2.0 PROGRAMS.json)".into(),
                how: format!(
                    "Supply --layout with RTX{} budgets and --workspace-manifest pointing to verified \
                     C5/C6 FITQ 2.0 PROGRAMS.json (fitq_srow_bytes=4) beside exl3/{}.",
                    if sparks > 0 { "/Spark" } else { "" },
                    catalog.package_name()
                ),
            }],
        }));
    };

    ensure!(
        layout.rtx_bytes.len() == rtx,
        "FITQ 2.0 layout RTX budget count ({}) != ctx.rtx_gpus ({rtx})",
        layout.rtx_bytes.len()
    );

    // Resolve prefill shape and onboarding before program-bank & memory verification.
    let limits = crate::plan::families::qwen4_moe::prefill_limits(sparks == 0);
    let resolved_prefill_shape = prefill_shape(
        sparks,
        limits,
        PrefillOverrides {
            unit_rows: layout
                .prefill_unit_rows
                .or((layout.prefill_rows > 0).then_some(layout.prefill_rows)),
            waves: (layout.prefill_waves > 1).then_some(layout.prefill_waves),
            span_rows: layout.prefill_span_rows,
            reserve_rows: layout.prefill_reserve_rows,
        },
    )?;
    let onboard_layers = if sparks == 0 {
        catalog.geometry.layers
    } else {
        match layout.resolve_onboard(catalog.geometry.layers) {
            Some(Onboard::Layers(n)) => n.min(catalog.geometry.layers),
            None | Some(Onboard::Auto) => 0,
        }
    };
    let topology = Qwen4Fitq2Topology::new(
        rtx,
        sparks,
        onboard_layers,
        catalog.geometry.layers,
        usize::try_from(resolved_prefill_shape.unit_rows)?,
        usize::try_from(resolved_prefill_shape.waves)?,
        FITQ2_DECODE_ROWS,
        MountMode::DirectMount,
    )?;

    let request = layout.fitq_prefill;
    let spark_reply = layout.resolved_spark_reply_format(false);
    let rank_sms: Vec<usize> = (0..rtx).map(|r| layout.coordinator_sms(r) as usize).collect();

    // Helper for computing exact staging accounting on non-launchable refusals.
    let refusal_plan = |what: String, how: String| -> Result<Option<ExecutablePlan>> {
        let caps = Exl3RowPolicy::for_geometry(ExpertGeometry::QWEN4_MOE)
            .capacities(topology.bound_rows())?;
        let offline_prefill = resolve_bank_prefill_policy(
            &catalog,
            &topology,
            None,
            &caps,
            Request::Exact,
            SparkReplyFormat::Bf16,
        )
        .unwrap_or(ResolvedFitq2Prefill {
            core: Policy::Exact,
            rtx_routed: Policy::Exact,
            spark_routed: topology.has_spark_layers().then_some(Policy::Exact),
        });
        let staging = Qwen4Fitq2StagingPlan::build(
            ctx.view,
            &catalog,
            &topology,
            None,
            offline_prefill,
            tile_order,
        )?;
        Ok(Some(ExecutablePlan {
            runtime: RuntimeStatus::Planned,
            accounting: staging.accounting,
            expert_tile_order: staging.tile_order,
            memory_layout: None,
            placement_supported: false,
            fits: false,
            hints: vec![Hint { what, how }],
        }))
    };

    // Enforce Qwen4 MoE native FITQ 2.0 placement & contract guards fail-closed.
    // On 1 RTX, `ExecutorModes::check_attention(None, 1, _)` resolves auto to `Heads`
    // (single-GPU whole-layer owner); match `qwen4_moe/placement.rs` by refusing any
    // explicit non-`Layers` request on 1+ RTX and any non-`Layers` resolved mode on 2 RTX.
    if matches!(
        ctx.options.attention_placement,
        Some(other) if other != AttentionPlacement::Layers
    ) || (rtx > 1 && ctx.attention_placement != AttentionPlacement::Layers)
    {
        let bad = ctx
            .options
            .attention_placement
            .unwrap_or(ctx.attention_placement);
        return refusal_plan(
            format!(
                "Qwen4 MoE native FITQ 2.0 requires whole-layer attention (got {bad})"
            ),
            "Use ATTENTION_PLACEMENT=auto or layers.".into(),
        );
    }
    if layout.native_mtp_layers > 0 {
        return refusal_plan(
            "Qwen4 MoE native FITQ 2.0 leaves stored MTP weights inactive".into(),
            "Set SPECULATOR=dflash2 or off (native_mtp_layers=0).".into(),
        );
    }
    if layout.host_embedding {
        return refusal_plan(
            "Qwen4 MoE native FITQ 2.0 keeps embed_tokens on coordinator GPU 0".into(),
            "Use --embedding-placement gpu.".into(),
        );
    }
    if layout.decode_graph_buckets == BucketsMode::On {
        return refusal_plan(
            "Qwen4 MoE native FITQ 2.0 trellis core requires exact-row decode graphs".into(),
            "Disable --decode-graph-buckets=on.".into(),
        );
    }
    if let Err(err) = qwen_cache_geometry_rows_for_moe_rht128(
        &catalog.geometry,
        catalog.geometry.layers,
        false,
        layout.qwen_kv,
        FITQ2_DECODE_ROWS,
        rtx,
        sparks,
    ) {
        return refusal_plan(
            format!("Qwen4 MoE native FITQ 2.0 unsupported KV cache layout {}: {err}", layout.qwen_kv),
            "Use a supported Qwen4 MoE KV format (fp8, bf16, i8, i4m, i8:i4m, or i4mr).".into(),
        );
    }

    // Verify installed FITQ 2.0 AOT program bank (`fitq_srow_bytes == 4` + C5/C6 ABI +
    // 7 compact-core stages + RTX/Spark `v41_exl3.json` manifests).
    let manifest_path = layout
        .workspace_manifest
        .clone()
        .unwrap_or_else(|| PathBuf::from(INSTALLED_MANIFEST));
    let bank = match verify_program_bank(
        &catalog,
        &topology,
        &manifest_path,
        request,
        spark_reply,
        &rank_sms,
    ) {
        Ok(bank) => bank,
        Err(err) => {
            return refusal_plan(
                format!("Qwen4 MoE native FITQ 2.0 program bank missing or incompatible: {err:#}"),
                format!(
                    "Install verified C5/C6 FITQ 2.0 PROGRAMS.json (fitq_srow_bytes=4) and exl3/{} \
                     beside --workspace-manifest.",
                    catalog.package_name()
                ),
            );
        }
    };

    // Build exact memory table + `#1061` staging plan and assert byte-for-byte parity.
    let table = Qwen4Fitq2MemoryTable::build(
        &catalog,
        &topology,
        None,
        request,
        Some(&manifest_path),
        spark_reply,
    )?;
    let staging = Qwen4Fitq2StagingPlan::build(
        ctx.view,
        &catalog,
        &topology,
        None,
        bank.resolved_prefill,
        tile_order,
    )?;
    staging.verify_memory_table_parity(&catalog, &table)?;

    let (memory_layout, fits, hints) = solve_fitq2_memory_layout(
        &catalog,
        &topology,
        &bank,
        &table,
        &staging,
        layout,
        &manifest_path,
        ctx.options.spark_budget_bytes,
    )?;

    Ok(Some(ExecutablePlan {
        runtime: RuntimeStatus::Serving,
        accounting: staging.accounting,
        expert_tile_order: staging.tile_order,
        memory_layout: Some(memory_layout),
        placement_supported: true,
        fits,
        hints,
    }))
}

#[allow(clippy::too_many_arguments)]
fn solve_fitq2_memory_layout(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    table: &Qwen4Fitq2MemoryTable,
    staging: &Qwen4Fitq2StagingPlan,
    layout: &LayoutOptions,
    manifest_path: &std::path::Path,
    spark_budget_fallback: Option<u64>,
) -> Result<(MemoryLayout, bool, Vec<Hint>)> {
    let policy = MemoryPolicy::current();
    let rtx = topology.rtx_ranks;
    let sparks = topology.spark_ranks;
    let split_cut = (rtx == 2).then_some(catalog.geometry.layers / 2);
    let owners = topology.layer_owners(None)?;

    let manifest_json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(manifest_path)
            .with_context(|| format!("read {}", manifest_path.display()))?,
    )
    .with_context(|| format!("parse {}", manifest_path.display()))?;

    let cache_geom = if rtx == 1 {
        qwen_cache_geometry_rows_for_moe_rht128(
            &catalog.geometry,
            catalog.geometry.layers,
            false,
            layout.qwen_kv,
            FITQ2_DECODE_ROWS,
            rtx,
            sparks,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 cache geometry: {e}"))?
    } else if is_public_rht128_i4mr(rtx, sparks, layout.qwen_kv) {
        qwen_cache_geometry_placed_rows_bms_candidate(
            &catalog.geometry,
            &owners,
            false,
            layout.qwen_kv,
            FITQ2_DECODE_ROWS,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 dual cache geometry: {e}"))?
    } else {
        qwen_cache_geometry_placed_rows(
            &catalog.geometry,
            &owners,
            false,
            layout.qwen_kv,
            FITQ2_DECODE_ROWS,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 dual cache geometry: {e}"))?
    };

    let sequences = layout.resolved_state_slots(catalog.geometry.family_id());
    let entries = layout.prefix_entries(catalog.geometry.family_id());
    let mark_stride = cache_geom.ranks[0].retained_mark_bytes;
    let retained_marks = if entries == 0 {
        0u64
    } else {
        layout.prefix_slots.unwrap_or_else(|| {
            cuteafd_core::prefix::mark_slots_with_host(
                layout.resolved_concurrency(catalog.geometry.family_id()),
                entries,
                mark_stride,
                layout.mimo_prefix_mark_bytes,
                layout.host_cache_bytes != Some(0),
            )
        })
    };

    let (dec_scratch, dec_topk) = qwen_step_scratch_rows(
        &manifest_json,
        true,
        FITQ2_DECODE_ROWS,
        false,
        layout.qwen_kv,
    );
    let (pre_scratch, pre_topk) = qwen_step_scratch_rows(
        &manifest_json,
        false,
        FITQ2_DECODE_ROWS,
        false,
        layout.qwen_kv,
    );
    let decode_step_bytes = qwen_step_workspace_requests(
        &catalog.geometry,
        FITQ2_DECODE_ROWS as u64,
        1,
        true,
        0,
        None,
        dec_scratch,
        dec_topk,
    )
    .bytes();
    let prefill_step_bytes = qwen_step_workspace_requests(
        &catalog.geometry,
        topology.prefill_rows as u64,
        topology.prefill_waves as u64,
        false,
        0,
        None,
        pre_scratch,
        pre_topk,
    )
    .bytes();

    let core_format = core_format_label(catalog);
    let graph_key = QwenGraphShapeKey::resolve(rtx, sparks > 0);
    let gpu_reserve = reserve::gpu(catalog.geometry.family_id());
    let tables_per_unit = (1 + FITQ2_DECODE_ROWS as u64) * 5 * 4;

    let mut rtx_fixed_items: Vec<Vec<MemoryItem>> = Vec::with_capacity(rtx);
    let mut rtx_caps = Vec::with_capacity(rtx);
    let mut rtx_fixed_totals = Vec::with_capacity(rtx);
    let mut rtx_per_unit = Vec::with_capacity(rtx);
    let mut hints = Vec::new();
    let mut fits = true;

    for rank in 0..rtx {
        let physical = layout.rtx_bytes[rank];
        let effective_cap = policy.gpu_cap_bytes(physical);
        let arch = ArchContext::coordinator(physical, None);
        let code_bytes = loaded_code_allowance("qwen4moe", "fp8", rtx == 2, rank as u8, &arch, None).bytes;
        let rtx_mem = &table.rtx_ranks[rank];
        let rank_geom = &cache_geom.ranks[rank];

        let mut items = vec![
            MemoryItem::new(
                Category::Runtime,
                "CUDA context",
                "sm_120",
                arch.context_bytes,
                Basis::Calibrated,
            ),
            MemoryItem::new(
                Category::Runtime,
                "GPU reserve headroom",
                "policy",
                gpu_reserve,
                Basis::Calibrated,
            ),
            MemoryItem::new(
                Category::Runtime,
                "loaded native code",
                "qwen4moe-fitq2",
                code_bytes,
                Basis::Calibrated,
            ),
            MemoryItem::new(
                Category::Weights,
                "FITQ2 dense core weight arena",
                core_format.clone(),
                rtx_mem.core.weight_arena.bytes() as u64,
                Basis::Exact,
            ),
        ];
        if rtx_mem.exact_weight_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Weights,
                "FITQ2 exact checkpoint tensors",
                "exact",
                rtx_mem.exact_weight_bytes,
                Basis::Exact,
            ));
        }
        if let Some(arena) = &rtx_mem.routed_arena {
            items.push(MemoryItem::new(
                Category::Experts,
                "FITQ2 RTX routed weight arena",
                format!("fitq2-{}", rtx_mem.partition.layout_name),
                arena.bytes() as u64,
                Basis::Exact,
            ));
            if rtx_mem.routed_workspace_bytes > 0 {
                items.push(MemoryItem::new(
                    Category::Experts,
                    "FITQ2 RTX routed workspace",
                    format!("{:?}", rtx_mem.prefill_policy),
                    rtx_mem.routed_workspace_bytes,
                    Basis::Exact,
                ));
            }
        }
        items.push(MemoryItem::new(
            Category::Workspace,
            "FITQ2 compact-core decode stages",
            "bf16",
            rtx_mem.core.decode_stage_bytes,
            Basis::Exact,
        ));
        items.push(MemoryItem::new(
            Category::Workspace,
            "FITQ2 compact-core prefill stages",
            "bf16",
            rtx_mem.core.prefill_stage_bytes,
            Basis::Exact,
        ));

        // Add exact dense trellis projection & LM-head scratch from `CoreCharges` (excluding
        // `*.stage.*` which are already charged above).
        let proj_scratch_bytes: u64 = bank.core_charges.ranks[rank]
            .requests()?
            .into_iter()
            .filter(|(name, _)| !name.contains(".stage."))
            .try_fold(0u64, |acc, (_, bytes)| {
                acc.checked_add(bytes)
                    .context("FITQ 2.0 trellis projection scratch overflow")
            })?;
        if proj_scratch_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Workspace,
                "FITQ2 dense trellis projection scratch",
                core_format.clone(),
                proj_scratch_bytes,
                Basis::Exact,
            ));
        }

        items.push(MemoryItem::new(
            Category::Workspace,
            "decode step workspace",
            "gdn-gqa",
            decode_step_bytes,
            Basis::Exact,
        ));
        items.push(MemoryItem::new(
            Category::Workspace,
            "prefill step workspace",
            format!("{}x{}", topology.prefill_waves, topology.prefill_rows),
            prefill_step_bytes,
            Basis::Exact,
        ));

        let active_state = sequences
            .checked_mul(rank_geom.active_state_per_sequence_bytes)
            .and_then(|v| v.checked_add(rank_geom.fixed_state_bytes))
            .context("FITQ 2.0 active sequence state overflow")?;
        if active_state > 0 {
            items.push(MemoryItem::new(
                Category::Kv,
                "GDN/PLE active sequence state",
                format!("{sequences} slots"),
                active_state,
                Basis::Exact,
            ));
        }
        if rank_geom.speculative_replay_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Kv,
                "GDN/PLE replay workspace",
                format!("m{FITQ2_DECODE_ROWS}"),
                rank_geom.speculative_replay_bytes,
                Basis::Exact,
            ));
        }
        if retained_marks > 0 && rank_geom.retained_mark_bytes > 0 {
            let mark_bytes = retained_marks
                .checked_mul(rank_geom.retained_mark_bytes)
                .context("FITQ 2.0 prefix mark arena overflow")?;
            items.push(MemoryItem::new(
                Category::Prefix,
                "prefix mark arena",
                format!("{retained_marks} marks"),
                mark_bytes,
                Basis::Exact,
            ));
        }
        if layout.decode_graphs {
            let reserve_graph = qwen4_moe_resolve_reserve_for_cut(graph_key, rank, split_cut)
                .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 graph reserve: {e}"))?;
            items.push(MemoryItem::new(
                Category::Runtime,
                "decode CUDA graph reserve",
                reserve_graph.source,
                reserve_graph.bytes,
                Basis::Calibrated,
            ));
        }

        let fixed_used: u64 = items.iter().map(|i| i.bytes).sum();
        let per_unit = if rank_geom.persistent_unit_bytes > 0 {
            rank_geom
                .persistent_unit_bytes
                .checked_add(rank_geom.pool_metadata_unit_bytes)
                .and_then(|v| v.checked_add(tables_per_unit))
                .context("FITQ 2.0 KV unit bytes overflow")?
        } else {
            0
        };
        if fixed_used > effective_cap {
            fits = false;
            hints.push(Hint {
                what: format!(
                    "Qwen4 MoE FITQ 2.0 RTX rank {rank} fixed weights/workspaces require {fixed_used} \
                     bytes > capacity {effective_cap} bytes"
                ),
                how: "Use larger RTX memory, add a second RTX GPU, or offload routed experts to 1/2/4/8 Sparks.".into(),
            });
        }
        rtx_fixed_items.push(items);
        rtx_caps.push(effective_cap);
        rtx_fixed_totals.push(fixed_used);
        rtx_per_unit.push(per_unit);
    }

    // Solve GQA KV record pool across all RTX coordinator ranks.
    let unit_rows = QWEN_UNIT_ROWS as u64;
    let mut max_units = u64::MAX;
    for rank in 0..rtx {
        if rtx_per_unit[rank] > 0 {
            let free = rtx_caps[rank].saturating_sub(rtx_fixed_totals[rank]);
            max_units = max_units.min(free / rtx_per_unit[rank]);
        }
    }
    if max_units == u64::MAX {
        max_units = 0;
    }

    let target_tokens = layout.target_pool_tokens.unwrap_or(2_000_000);
    let pinned_pool = layout.pool_tokens.filter(|&t| t > 0);
    let chosen_units = if let Some(pin) = pinned_pool {
        let req_units = pin.div_ceil(unit_rows);
        if req_units > max_units {
            fits = false;
            hints.push(Hint {
                what: format!(
                    "Qwen4 MoE FITQ 2.0 pinned KV pool ({pin} tokens / {req_units} units) exceeds \
                     available RTX capacity ({max_units} units)"
                ),
                how: "Lower --pool-tokens or offload routed experts to Sparks.".into(),
            });
            max_units
        } else {
            req_units
        }
    } else {
        let target_units = target_tokens.div_ceil(unit_rows);
        max_units.min(target_units)
    };

    let pool_tokens = chosen_units
        .checked_mul(unit_rows)
        .context("FITQ 2.0 KV pool token count overflow")?;
    let selected_kv_tokens = pinned_pool.map_or(pool_tokens, |pin| pin.min(pool_tokens));
    if layout.context_tokens > 0 && selected_kv_tokens < layout.context_tokens {
        fits = false;
        hints.push(Hint {
            what: match pinned_pool {
                Some(pin) => format!(
                    "Qwen4 MoE FITQ 2.0 pinned KV pool ({pin} tokens, admitted {pool_tokens} \
                     tokens) cannot hold requested context ({} tokens)",
                    layout.context_tokens
                ),
                None => format!(
                    "Qwen4 MoE FITQ 2.0 available KV pool ({pool_tokens} tokens) cannot hold \
                     requested context ({} tokens)",
                    layout.context_tokens
                ),
            },
            how: if pinned_pool.is_some() {
                "Raise --pool-tokens to at least --context-tokens or lower --context-tokens."
                    .into()
            } else {
                "Lower --context-tokens or add RTX/Spark memory.".into()
            },
        });
    }
    if chosen_units == 0 && fits {
        fits = false;
        hints.push(Hint {
            what: "Qwen4 MoE FITQ 2.0 leaves zero room for GQA KV pool on RTX".into(),
            how: "Add RTX memory or offload routed experts to 1/2/4/8 Sparks.".into(),
        });
    }
    let mut devices = Vec::with_capacity(rtx + sparks);
    for rank in 0..rtx {
        let mut items = std::mem::take(&mut rtx_fixed_items[rank]);
        let kv_bytes = chosen_units
            .checked_mul(rtx_per_unit[rank])
            .context("FITQ 2.0 KV pool byte overflow")?;
        if kv_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Kv,
                "GQA KV record pool",
                layout.qwen_kv.to_string(),
                kv_bytes,
                Basis::Exact,
            ));
        }
        let dev = DeviceLayout {
            kind: DeviceKind::Rtx,
            index: rank as u32,
            capacity_bytes: rtx_caps[rank],
            worker_budget_bytes: 0,
            items,
            kv_tokens: pool_tokens,
        };
        ensure!(
            dev.items
                .iter()
                .all(|i| !i.group.eq_ignore_ascii_case("other")),
            "FITQ 2.0 RTX rank {rank} emitted forbidden 'other' item"
        );
        devices.push(dev);
    }

    // Price Spark ranks with exact `#1061` arenas, execution owners, RDMA, process resident, and reserve.
    let spark_reserve = reserve::spark();
    for (rank, spark_mem) in table.spark_ranks.iter().enumerate() {
        let raw_cap = layout.spark_capacity(rank);
        let physical = if raw_cap > 0 {
            raw_cap
        } else {
            spark_budget_fallback.unwrap_or(0)
        };
        let effective_cap = match policy.spark_cap {
            Some(cap) if cap == 0 || cap > physical => {
                fits = false;
                hints.push(Hint {
                    what: format!(
                        "SPARK_MEMORY_CAP ({cap}) exceeds Spark rank {rank} physical capacity ({physical})"
                    ),
                    how: "Set SPARK_MEMORY_CAP within physical Spark memory.".into(),
                });
                physical
            }
            Some(cap) => cap,
            None => physical,
        };
        let mut items = spark_mem.memory_items();
        items.push(MemoryItem::new(
            Category::Runtime,
            "Spark reserve headroom",
            "policy",
            spark_reserve,
            Basis::Calibrated,
        ));
        let serving_total: u64 = items.iter().map(|i| i.bytes).sum();
        let load_peak_total = spark_mem
            .load_peak_bytes()
            .checked_add(spark_reserve)
            .context("FITQ 2.0 Spark load peak overflow")?;
        let spark_staging_transient = staging
            .spark_accounting
            .get(rank)
            .with_context(|| format!("missing FITQ 2.0 Spark rank {rank} staging accounting"))?
            .peak_transient_staging_bytes;
        let staging_peak_total = (spark_mem.weight_arena.bytes() as u64)
            .checked_add(spark_mem.driver_page_table_bytes)
            .and_then(|v| v.checked_add(spark_staging_transient))
            .and_then(|v| v.checked_add(spark_mem.process_resident_bytes))
            .and_then(|v| v.checked_add(spark_reserve))
            .context("FITQ 2.0 Spark staging peak overflow")?;
        let peak_need = serving_total.max(load_peak_total).max(staging_peak_total);
        if peak_need > effective_cap {
            fits = false;
            hints.push(Hint {
                what: format!(
                    "Qwen4 MoE FITQ 2.0 Spark rank {rank} ({}) requires {peak_need} bytes \
                     (serving {serving_total}, load peak {load_peak_total}, #1061 transient peak {spark_staging_transient}) \
                     > budget {effective_cap} bytes",
                    spark_mem.partition.layout_name
                ),
                how: "Use more Spark ranks (1, 2, 4, or 8) or increase Spark memory budget.".into(),
            });
        }
        let dev = DeviceLayout {
            kind: DeviceKind::Spark,
            index: rank as u32,
            capacity_bytes: effective_cap,
            worker_budget_bytes: effective_cap,
            items,
            kv_tokens: 0,
        };
        ensure!(
            dev.items
                .iter()
                .all(|i| !i.group.eq_ignore_ascii_case("other")),
            "FITQ 2.0 Spark rank {rank} emitted forbidden 'other' item"
        );
        devices.push(dev);
    }

    let notes = vec![format!(
        "Qwen4 MoE native FITQ 2.0 ({}, pair {:?}, {}): pool {} tokens; {} of {} routed layers on RTX; \
         prefill {} x {} rows; kv {}; #1061 transient peak {} bytes",
        catalog.package_name(),
        catalog.routed_pair,
        core_format,
        pool_tokens,
        topology.onboard_layers,
        topology.total_layers,
        topology.prefill_waves,
        topology.prefill_rows,
        layout.qwen_kv,
        staging.accounting.peak_transient_staging_bytes
    )];

    Ok((
        MemoryLayout {
            devices,
            pool_tokens,
            waste: Vec::new(),
            notes,
        },
        fits,
        hints,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::qwen4::fitq2::{
        test_fixture::{
            install_fitq2_program_bank, install_fitq2_program_bank_for_core,
            write_compact_qwen4_fitq2_patterned_snapshot, write_qwen4_fitq2_snapshot,
            Qwen4Fitq2FixtureSpec,
        },
        QWEN4_FITQ2_3BPW_PAIR, QWEN4_FITQ2_4BPW_PAIR, QWEN4_FITQ2_FLAT_3P5_PAIR,
    };
    use cuteafd_loader_io::formats::exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q4K6};
    use cuteafd_loader_placement::plan::checkpoint::CoreView;
    use cuteafd_loader_plan::plan::{
        family::Family,
        testing::SimulatedHost,
        ExpertPlacement, PlanInput, PlanOptions,
    };

    fn make_layout_options(
        rtx_bytes: Vec<u64>,
        spark_bytes: u64,
        manifest: Option<PathBuf>,
    ) -> LayoutOptions {
        let mut layout = SimulatedHost::raptor().layout();
        layout.rtx_bytes = rtx_bytes;
        layout.spark_bytes = spark_bytes;
        layout.spark_rank_bytes = vec![spark_bytes; 8];
        layout.workspace_manifest = manifest;
        layout.fitq_prefill = Request::Auto;
        layout.native_mtp_layers = 0;
        layout
    }

    #[test]
    fn indexed_routed_staging_equals_shared_1061_plan_routed_layer_staging() -> Result<()> {
        for (label, spec) in [
            ("split fq2p5+fq3p5", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR)),
            ("split fq3p5+fq4p5", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR)),
            ("flat fq3p5", Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5)),
            ("fused fq4+fq6", {
                let mut s = Qwen4Fitq2FixtureSpec::for_pair([4, FITQ_Q4K6]);
                s.fused_gate_up = true;
                s
            }),
        ] {
            let dir = tempfile::tempdir()?;
            let (cfg, _) =
                write_compact_qwen4_fitq2_patterned_snapshot(dir.path(), 2, 4, 2, &spec)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open_with_config(&view, cfg)?;
            let manifest = view.fitq2().unwrap();
            let index = index_routed_records(manifest, catalog.geometry.layers)?;
            for (tp, tile_order) in [
                (1usize, ExpertTileOrder::InputMajor),
                (2, ExpertTileOrder::N64Major),
                (4, ExpertTileOrder::N64Major),
            ] {
                let topo = Qwen4Fitq2Topology::new(
                    1,
                    tp,
                    0,
                    catalog.geometry.layers,
                    2048,
                    1,
                    64,
                    MountMode::DirectMount,
                )?;
                for rank in 0..tp {
                    let part = topo.spark_partition(&catalog.geometry, rank)?;
                    for layer in 0..catalog.geometry.layers {
                        let via_indexed = build_routed_layer_staging_from_indexed(
                            manifest,
                            &catalog,
                            &index[&layer],
                            &part,
                            true,
                            false,
                            tile_order,
                        )?;
                        let via_shared = plan_routed_layer_staging(
                            &view,
                            &index[&layer].prefix,
                            part.tp_world,
                            part.tp_rank,
                            true,
                            false,
                            tile_order,
                        )?;
                        let via_public = plan_qwen4_routed_layer_staging(
                            &view,
                            &catalog,
                            layer,
                            &part,
                            true,
                            false,
                            tile_order,
                        )?;
                        assert_eq!(
                            via_indexed, via_shared,
                            "{label} tp={tp} rank={rank} layer={layer} {tile_order:?}"
                        );
                        assert_eq!(
                            via_public, via_shared,
                            "{label} public spark tp={tp} rank={rank} layer={layer} {tile_order:?}"
                        );
                    }
                }
                let rtx_part = topo.rtx_partition(&catalog.geometry, 0)?;
                let rtx_plan = plan_qwen4_routed_layer_staging(
                    &view,
                    &catalog,
                    0,
                    &rtx_part,
                    false,
                    false,
                    tile_order,
                )?;
                assert!(!rtx_plan.spark, "{label} rtx plan must carry spark=false");
            }
        }
        Ok(())
    }

    #[test]
    fn plan_input_end_to_end_rtx_all_pairs_and_sparks_4_6_and_plain8_core() -> Result<()> {
        // 1. Full 40-layer Qwen4 MoE FITQ 2.0 through `PlanInput::plan_spark_count`:
        //    - 1x RTX & 2x RTX local across fq2p5+fq3p5, fq3p5+fq4p5, flat fq3p5, fq4+fq6, and plain8 core.
        let rtx_cases: &[(&str, Qwen4Fitq2FixtureSpec, [usize; 2])] = &[
            ("3bpw fq2p5+fq3p5 (fq6 core)", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR), QWEN4_FITQ2_3BPW_PAIR),
            ("4bpw fq3p5+fq4p5 (fq6 core)", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR), QWEN4_FITQ2_4BPW_PAIR),
            ("flat fq3p5 (fq6 core)", Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5), QWEN4_FITQ2_FLAT_3P5_PAIR),
            ("fq4+fq6 (plain8 core)", {
                let mut s = Qwen4Fitq2FixtureSpec::for_pair([4, FITQ_Q4K6]);
                s.core_code = "plain8";
                s
            }, [4, FITQ_Q4K6]),
        ];

        for (label, spec, pair) in rtx_cases {
            let snap_dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap_dir.path(), spec)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank_for_core(
                bank_dir.path(),
                *pair,
                spec.core_code,
                true,
                *pair == [4, FITQ_Q4K6],
                4,
                true,
            )?;

            let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;
            for rtx in [1usize, 2] {
                let options = PlanOptions {
                    layout: Some(make_layout_options(
                        vec![96 << 30; rtx],
                        128 << 30,
                        Some(manifest.clone()),
                    )),
                    inventory_host_memory: Some((256 << 30, 128 << 30)),
                    ..Default::default()
                };
                let report = input.plan_spark_count(&options, 0, Some(0))?;
                assert_eq!(report.family.as_deref(), Some("qwen4_moe"), "{label} {rtx}rtx");
                assert_eq!(report.runtime, Some(RuntimeStatus::Serving), "{label} {rtx}rtx");
                assert!(
                    report.fits && report.placement_supported && report.executable(),
                    "{label} {rtx}rtx: expected executable plan, hints={:?}",
                    report.hints
                );
                let inv = report.fitq2.as_ref().unwrap();
                let acc = inv.resident_accounting.as_ref().unwrap();
                assert_eq!(acc.other_bytes, 0, "{label} {rtx}rtx");
                assert!(acc.total_resident_bytes > 0 && acc.peak_transient_staging_bytes > 0);
                let mem = report.memory_layout.as_ref().unwrap();
                assert_eq!(mem.devices.len(), rtx);
                assert!(mem.pool_tokens > 0, "{label} {rtx}rtx must admit positive KV pool");
                for dev in &mem.devices {
                    assert!(dev.used_bytes() <= dev.capacity_bytes);
                    assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                    assert!(dev.items.iter().any(|i| i.category == Category::Kv && i.group == "GQA KV record pool" && i.bytes > 0));
                    assert!(dev.items.iter().any(|i| i.group == "FITQ2 dense core weight arena"));
                    assert!(dev.items.iter().any(|i| i.group == "FITQ2 exact checkpoint tensors"));
                    assert!(dev.items.iter().any(|i| i.group == "FITQ2 RTX routed weight arena"));
                    assert!(dev.items.iter().any(|i| i.group == "decode step workspace"));
                    assert!(dev.items.iter().any(|i| i.group == "prefill step workspace"));
                }
                assert!(cuteafd_loader_plan::plan::render(&report).contains("native FITQ executable"));

                // Tight RTX budget that covers weights only (omitting KV + coordinator workspaces)
                // MUST set `fits = false` and refuse launch!
                let weights_only_budgets: Vec<u64> = mem
                    .devices
                    .iter()
                    .map(|dev| {
                        dev.items
                            .iter()
                            .filter(|item| item.category == Category::Weights)
                            .map(|item| item.bytes)
                            .sum::<u64>()
                            .saturating_add(1 << 20)
                    })
                    .collect();
                let tight_opts = PlanOptions {
                    layout: Some(make_layout_options(
                        weights_only_budgets,
                        128 << 30,
                        Some(manifest.clone()),
                    )),
                    inventory_host_memory: Some((256 << 30, 128 << 30)),
                    ..Default::default()
                };
                let tight = input.plan_spark_count(&tight_opts, 0, Some(0))?;
                assert!(!tight.fits && !tight.executable(), "{label} {rtx}rtx tight weights-only budget must fail");
                assert!(tight.memory_layout.is_some());

                // Explicit `Heads` attention placement and active native MTP must both fail closed.
                let bad_attn = PlanOptions {
                    attention_placement: Some(AttentionPlacement::Heads),
                    layout: Some(make_layout_options(
                        vec![96 << 30; rtx],
                        128 << 30,
                        Some(manifest.clone()),
                    )),
                    inventory_host_memory: Some((256 << 30, 128 << 30)),
                    ..Default::default()
                };
                let bad_attn_report = input.plan_spark_count(&bad_attn, 0, Some(0))?;
                assert!(
                    !bad_attn_report.fits && !bad_attn_report.executable(),
                    "{label} {rtx}rtx explicit Heads must fail closed"
                );
                let mut mtp_layout = make_layout_options(
                    vec![96 << 30; rtx],
                    128 << 30,
                    Some(manifest.clone()),
                );
                mtp_layout.native_mtp_layers = 1;
                let bad_mtp = PlanOptions {
                    layout: Some(mtp_layout),
                    inventory_host_memory: Some((256 << 30, 128 << 30)),
                    ..Default::default()
                };
                let bad_mtp_report = input.plan_spark_count(&bad_mtp, 0, Some(0))?;
                assert!(
                    !bad_mtp_report.fits && !bad_mtp_report.executable(),
                    "{label} {rtx}rtx native_mtp_layers>0 must fail closed"
                );
            }

            // For `4+6` (`FITQ_SPLIT_TIERS`), also run `PlanInput::plan_spark_count` end-to-end
            // on 1, 2, and 4 Sparks!
            if *pair == [4, FITQ_Q4K6] {
                for sparks in [1usize, 2, 4] {
                    let options = PlanOptions {
                        layout: Some(make_layout_options(
                            vec![96 << 30],
                            128 << 30,
                            Some(manifest.clone()),
                        )),
                        inventory_host_memory: Some((256 << 30, 128 << 30)),
                        ..Default::default()
                    };
                    let report = input.plan_spark_count(&options, sparks, Some(sparks))?;
                    assert!(
                        report.fits && report.placement_supported && report.executable(),
                        "{label} {sparks}sparks: hints={:?}",
                        report.hints
                    );
                    let mem = report.memory_layout.as_ref().unwrap();
                    assert_eq!(mem.devices.len(), 1 + sparks);
                    assert!(mem.pool_tokens > 0);
                    assert_eq!(report.fitq2.as_ref().unwrap().resident_accounting.as_ref().unwrap().other_bytes, 0);
                    for dev in &mem.devices {
                        assert!(dev.used_bytes() <= dev.capacity_bytes);
                        assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_executable_plan_direct_covers_1_2_rtx_and_1_2_4_8_sparks_with_exact_parity_and_abi_guards(
    ) -> Result<()> {
        let pairs: &[(&str, Qwen4Fitq2FixtureSpec, [usize; 2], bool)] = &[
            ("3bpw fq2p5+fq3p5", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR), QWEN4_FITQ2_3BPW_PAIR, false),
            ("4bpw fq3p5+fq4p5", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR), QWEN4_FITQ2_4BPW_PAIR, false),
            ("flat fq3p5", Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5), QWEN4_FITQ2_FLAT_3P5_PAIR, false),
            ("legacy fq2+fq3", Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]), [FITQ_FQ2, FITQ_FQ3], true),
        ];

        for (label, spec, pair, spark_a8) in pairs {
            let snap_dir = tempfile::tempdir()?;
            write_qwen4_fitq2_snapshot(snap_dir.path(), spec)?;
            let bank_dir = tempfile::tempdir()?;
            let manifest = install_fitq2_program_bank(
                bank_dir.path(),
                *pair,
                true,
                *spark_a8,
                4,
                true,
            )?;

            let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;
            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;

            // Build a lightweight synthetic `Inventory` (since `fitq2::inspect` currently restricts
            // non-[4,1046] Spark pairs & EP2xTP4 8-Spark `routed_tp` before calling `fitq2_executable_plan`).
            let inv = cuteafd_loader_plan::plan::fitq2::Inventory {
                exact_bytes: catalog.stored_exact_bytes,
                dense_bytes: catalog.stored_dense_bytes,
                routed_bytes: catalog.stored_routed_bytes,
                input_sign_bytes: catalog.stored_sign_bytes,
                inactive_bytes: catalog.stored_inactive_bytes,
                stored_bytes: catalog.stored_exact_bytes
                    + catalog.stored_dense_bytes
                    + catalog.stored_routed_bytes
                    + catalog.stored_sign_bytes
                    + catalog.stored_inactive_bytes,
                routed_tp: 1,
                ..Default::default()
            };

            // Exercise 1/2 RTX (0 Sparks) AND 1/2/4/8 Sparks (1 RTX coordinator).
            for (rtx, sparks) in [(1usize, 0usize), (2, 0), (1, 1), (1, 2), (1, 4), (1, 8)] {
                let options = PlanOptions {
                    placement: ExpertPlacement::from_spark_ranks(sparks),
                    layout: Some(make_layout_options(
                        vec![96 << 30; rtx],
                        128 << 30,
                        Some(manifest.clone()),
                    )),
                    spark_budget_bytes: Some(128 << 30),
                    ..Default::default()
                };
                let ctx = Fitq2PlanContext {
                    input: &input,
                    view: &view,
                    options: &options,
                    inventory: &inv,
                    rtx_gpus: rtx,
                    attention_placement: AttentionPlacement::Layers,
                };
                let exec = crate::plan::families::qwen4_moe::QWEN4_MOE
                    .fitq2_executable_plan(&ctx)?
                    .with_context(|| format!("{label} rtx={rtx} sparks={sparks}: expected Some"))?;
                assert_eq!(exec.runtime, RuntimeStatus::Serving, "{label} rtx={rtx} sparks={sparks}");
                assert!(
                    exec.fits && exec.placement_supported,
                    "{label} rtx={rtx} sparks={sparks}: hints={:?}",
                    exec.hints
                );
                exec.accounting.validate()?;
                assert_eq!(exec.accounting.other_bytes, 0);
                assert_eq!(exec.accounting.exact_bytes, catalog.stored_exact_bytes);
                let mem = exec.memory_layout.as_ref().unwrap();
                assert_eq!(mem.devices.len(), rtx + sparks);
                assert!(mem.pool_tokens > 0);
                for dev in &mem.devices {
                    assert!(dev.used_bytes() <= dev.capacity_bytes);
                    assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                }

                // Verify exact byte parity between `Qwen4Fitq2MemoryTable` and `ExecutablePlan.memory_layout`.
                let onboard = if sparks == 0 { 40 } else { 0 };
                let prefill_rows = if sparks == 0 { 4096 } else { 2752 };
                let prefill_waves = if sparks == 0 { 1 } else { 3 };
                let topo = Qwen4Fitq2Topology::new(
                    rtx,
                    sparks,
                    onboard,
                    40,
                    prefill_rows,
                    prefill_waves,
                    64,
                    MountMode::DirectMount,
                )?;
                let table = Qwen4Fitq2MemoryTable::build(
                    &catalog,
                    &topo,
                    None,
                    Request::Auto,
                    Some(&manifest),
                    SparkReplyFormat::Bf16,
                )?;
                for r in 0..rtx {
                    let dev = &mem.devices[r];
                    let dense_item = dev
                        .items
                        .iter()
                        .find(|i| i.group == "FITQ2 dense core weight arena")
                        .unwrap();
                    assert_eq!(dense_item.bytes, table.rtx_ranks[r].core.weight_arena.bytes() as u64);
                    let exact_item = dev
                        .items
                        .iter()
                        .find(|i| i.group == "FITQ2 exact checkpoint tensors")
                        .unwrap();
                    assert_eq!(exact_item.bytes, table.rtx_ranks[r].exact_weight_bytes);
                    if let Some(routed_arena) = &table.rtx_ranks[r].routed_arena {
                        let routed_item = dev
                            .items
                            .iter()
                            .find(|i| i.group == "FITQ2 RTX routed weight arena")
                            .unwrap();
                        assert_eq!(routed_item.bytes, routed_arena.bytes() as u64);
                    }
                }
                for s in 0..sparks {
                    let dev = &mem.devices[rtx + s];
                    let spark_arena = dev
                        .items
                        .iter()
                        .find(|i| i.group == "weight arena")
                        .unwrap();
                    assert_eq!(spark_arena.bytes, table.spark_ranks[s].weight_arena.bytes() as u64);
                }

                // Tight Spark budget must fail closed (`fits = false`).
                if sparks > 0 {
                    let tight_opts = PlanOptions {
                        placement: ExpertPlacement::from_spark_ranks(sparks),
                        layout: Some(make_layout_options(
                            vec![96 << 30; rtx],
                            1 << 30,
                            Some(manifest.clone()),
                        )),
                        spark_budget_bytes: Some(1 << 30),
                        ..Default::default()
                    };
                    let tight_ctx = Fitq2PlanContext {
                        input: &input,
                        view: &view,
                        options: &tight_opts,
                        inventory: &inv,
                        rtx_gpus: rtx,
                        attention_placement: AttentionPlacement::Layers,
                    };
                    let tight_exec = crate::plan::families::qwen4_moe::QWEN4_MOE
                        .fitq2_executable_plan(&tight_ctx)?
                        .unwrap();
                    assert!(!tight_exec.fits, "{label} sparks={sparks} 1GiB budget must fail");
                }
            }

            // Pre-C5/C6 MC-FITQ program bank (`fitq_srow_bytes = 2`) MUST fail closed
            // (`fits = false`, `placement_supported = false`, `runtime = Planned`).
            let old_bank = tempfile::tempdir()?;
            let old_manifest = install_fitq2_program_bank(
                old_bank.path(),
                *pair,
                true,
                *spark_a8,
                2, // legacy pre-C5/C6 FP16 row scales!
                true,
            )?;
            let old_opts = PlanOptions {
                placement: ExpertPlacement::from_spark_ranks(2),
                layout: Some(make_layout_options(
                    vec![96 << 30],
                    128 << 30,
                    Some(old_manifest),
                )),
                spark_budget_bytes: Some(128 << 30),
                ..Default::default()
            };
            let old_ctx = Fitq2PlanContext {
                input: &input,
                view: &view,
                options: &old_opts,
                inventory: &inv,
                rtx_gpus: 1,
                attention_placement: AttentionPlacement::Layers,
            };
            let old_exec = crate::plan::families::qwen4_moe::QWEN4_MOE
                .fitq2_executable_plan(&old_ctx)?
                .unwrap();
            assert_eq!(old_exec.runtime, RuntimeStatus::Planned, "{label} pre-C5/C6 bank must not authorize");
            assert!(!old_exec.fits && !old_exec.placement_supported);
            assert!(old_exec.memory_layout.is_none());
            assert!(
                old_exec
                    .hints
                    .iter()
                    .any(|h| h.what.contains("program bank") && h.how.contains("fitq_srow_bytes=4")),
                "expected clear FITQ 2.0 bank refusal hint, got {:?}",
                old_exec.hints
            );
        }
        Ok(())
    }

    /// Review #3758 Finding 2: `verify_memory_table_parity` must check every view's exact
    /// unpadded size (`view.bytes() == table_bytes`), not only offsets and 2 MiB rounded totals.
    #[test]
    fn verify_memory_table_parity_rejects_unequal_view_size_with_same_aligned_offsets() -> Result<()>
    {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let topo = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let table = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo,
            None,
            Request::Exact,
            None,
            SparkReplyFormat::Bf16,
        )?;
        let mut staging = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo,
            None,
            table.resolved_prefill,
            ExpertTileOrder::InputMajor,
        )?;
        staging.verify_memory_table_parity(&catalog, &table)?;

        // Grow `dummy_scales` from 4 -> 8 bytes (+4 bytes) while reducing `arena_alignment_bytes`
        // by 4 bytes so `staged.verify_accounting()`, every 256-byte-aligned subsequent view
        // offset, and the 2 MiB rounded arena total all remain identical!
        let (_, layer0) = &mut staging.rtx_routed[0][0];
        let dummy = layer0
            .arena_regions
            .iter_mut()
            .find(|(name, _)| name == "dummy_scales")
            .context("missing dummy_scales region")?;
        assert_eq!(dummy.1, 4);
        dummy.1 = 8;
        layer0.descriptor_bytes += 4;
        layer0.arena_alignment_bytes -= 4;
        layer0.verify_accounting()?;

        let err = staging
            .verify_memory_table_parity(&catalog, &table)
            .expect_err("unequal view size with identical aligned offsets must fail parity");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("dummy_scales") && msg.contains("size 8 != table size 4"),
            "expected explicit view size mismatch diagnostic, got: {msg}"
        );
        Ok(())
    }

    /// Review #3758 Finding 4: a pinned KV pool smaller than `layout.context_tokens` (even when
    /// it fits in RTX VRAM, and even when rounding up to `QWEN_UNIT_ROWS` would reach context)
    /// must fail closed (`!fits` / `!executable`).
    #[test]
    fn pinned_kv_pool_smaller_than_context_tokens_fails_closed() -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;

        // 1. Pinned pool (4096 tokens) fits comfortably in 96 GiB VRAM but < context (32768).
        let mut small_pin_layout = make_layout_options(vec![96 << 30], 128 << 30, Some(manifest.clone()));
        small_pin_layout.context_tokens = 32_768;
        small_pin_layout.pool_tokens = Some(4_096);
        let small_pin_opts = PlanOptions {
            layout: Some(small_pin_layout),
            inventory_host_memory: Some((256 << 30, 128 << 30)),
            ..Default::default()
        };
        let small_pin_report = input.plan_spark_count(&small_pin_opts, 0, Some(0))?;
        assert!(
            !small_pin_report.fits && !small_pin_report.executable(),
            "pinned KV pool < context_tokens must fail closed: hints={:?}",
            small_pin_report.hints
        );
        assert!(
            small_pin_report
                .hints
                .iter()
                .any(|h| h.what.contains("pinned KV pool") && h.what.contains("requested context")),
            "expected clear pinned-pool-vs-context hint, got: {:?}",
            small_pin_report.hints
        );

        // 2. Raw pin (200 tokens) < context (250 tokens) must NOT round up to 256 into validity.
        let mut sub_unit_layout = make_layout_options(vec![96 << 30], 128 << 30, Some(manifest.clone()));
        sub_unit_layout.context_tokens = 250;
        sub_unit_layout.pool_tokens = Some(200);
        let sub_unit_opts = PlanOptions {
            layout: Some(sub_unit_layout),
            inventory_host_memory: Some((256 << 30, 128 << 30)),
            ..Default::default()
        };
        let sub_unit_report = input.plan_spark_count(&sub_unit_opts, 0, Some(0))?;
        assert!(
            !sub_unit_report.fits && !sub_unit_report.executable(),
            "raw pinned KV pool < context_tokens must not round into validity: hints={:?}",
            sub_unit_report.hints
        );

        // 3. Matching pinned pool (32768 tokens) == context (32768 tokens) admits cleanly.
        let mut ok_pin_layout = make_layout_options(vec![96 << 30], 128 << 30, Some(manifest));
        ok_pin_layout.context_tokens = 32_768;
        ok_pin_layout.pool_tokens = Some(32_768);
        let ok_pin_opts = PlanOptions {
            layout: Some(ok_pin_layout),
            inventory_host_memory: Some((256 << 30, 128 << 30)),
            ..Default::default()
        };
        let ok_pin_report = input.plan_spark_count(&ok_pin_opts, 0, Some(0))?;
        assert!(
            ok_pin_report.fits && ok_pin_report.executable(),
            "pinned KV pool == context_tokens must succeed: hints={:?}",
            ok_pin_report.hints
        );
        assert_eq!(
            ok_pin_report.memory_layout.as_ref().unwrap().pool_tokens,
            32_768
        );
        Ok(())
    }

    /// Review #3762 Findings #1, #3, #4, and #5: canonical whole-plan `verify_binding`
    /// must reject stale transient accounting bounds, exact source-tensor swaps/ownership
    /// tampering, dense source-part/slice tampering, swapped same-layout routed layer
    /// descriptors (RTX and Spark), and same-`weights_sha256` metadata/shard-header drift.
    #[test]
    fn verify_binding_enforces_canonical_structural_equality_across_all_descriptors_and_accounting(
    ) -> Result<()> {
        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir()?;
        let manifest_path = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        // 2 RTX + 2 Sparks with 2 onboarded routed layers so BOTH `rtx_routed` (layers 0..2)
        // and `spark_routed` (layers 2..40) carry multiple identical-layout layers!
        let topo = Qwen4Fitq2Topology::new(2, 2, 2, 40, 2752, 3, 64, MountMode::DirectMount)?;
        let bank = verify_program_bank(
            &catalog,
            &topo,
            &manifest_path,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
        )?;
        let valid_plan = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo,
            None,
            bank.resolved_prefill,
            ExpertTileOrder::InputMajor,
        )?;
        valid_plan.verify_binding(&view, &catalog, &topo, &bank)?;

        // Finding #1: stale transient staging bound in `rtx_accounting`, `spark_accounting`,
        // and cluster `accounting` must fail `verify_binding` even though `validate()` passes.
        {
            let mut stale_rtx = valid_plan.clone();
            stale_rtx.rtx_accounting[0].peak_transient_staging_bytes -= 1;
            stale_rtx.rtx_accounting[0].validate()?;
            let err = stale_rtx
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("stale RTX peak_transient_staging_bytes must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 0 resident/transient accounting"),
                "unexpected stale RTX accounting error: {err:#}"
            );

            let mut stale_spark = valid_plan.clone();
            stale_spark.spark_accounting[1].peak_transient_staging_bytes += 4096;
            stale_spark.spark_accounting[1].validate()?;
            let err = stale_spark
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("stale Spark peak_transient_staging_bytes must fail verify_binding");
            assert!(
                format!("{err:#}").contains("Spark rank 1 resident/transient accounting"),
                "unexpected stale Spark accounting error: {err:#}"
            );

            let mut stale_cluster = valid_plan.clone();
            stale_cluster.accounting.peak_transient_staging_bytes -= 1;
            stale_cluster.accounting.validate()?;
            let err = stale_cluster
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("stale cluster peak_transient_staging_bytes must fail verify_binding");
            assert!(
                format!("{err:#}").contains("cluster resident/transient accounting"),
                "unexpected stale cluster accounting error: {err:#}"
            );
        }

        // Finding #3: swapping an exact entry's source `PhysicalPart` to a same-sized tensor
        // (keeping destination `record_name` and total `exact_bytes` unchanged), or moving
        // ownership across ranks while keeping cluster total identical, must fail `verify_binding`.
        {
            let mut swapped_exact_source = valid_plan.clone();
            assert!(swapped_exact_source.rtx_exact[1].len() >= 2);
            assert_eq!(
                swapped_exact_source.rtx_exact[1][0].part.byte_length,
                swapped_exact_source.rtx_exact[1][1].part.byte_length
            );
            swapped_exact_source.rtx_exact[1][0].part =
                swapped_exact_source.rtx_exact[1][1].part.clone();
            let err = swapped_exact_source
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("same-sized exact source tensor swap must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 1 exact staging entry"),
                "unexpected exact swap error: {err:#}"
            );

            let mut moved_exact_owner = valid_plan.clone();
            let moved = moved_exact_owner.rtx_exact[1].pop().unwrap();
            moved_exact_owner.rtx_exact[0].push(moved);
            let err = moved_exact_owner
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("exact tensor rank ownership swap must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 0 exact staging entry count"),
                "unexpected exact ownership error: {err:#}"
            );
        }

        // Finding #4 (dense): swapping a dense descriptor's source `weights_part` with a
        // same-shaped projection's part, or tampering its `output_bands`/`input_range`, must
        // fail `verify_binding`.
        {
            let mut swapped_dense_part = valid_plan.clone();
            let same_shape_pair = (0..swapped_dense_part.rtx_dense[1].len())
                .find_map(|i| {
                    let s = swapped_dense_part.rtx_dense[1][i].global_shape;
                    let m = swapped_dense_part.rtx_dense[1][i].marker;
                    ((i + 1)..swapped_dense_part.rtx_dense[1].len())
                        .find(|&j| {
                            swapped_dense_part.rtx_dense[1][j].global_shape == s
                                && swapped_dense_part.rtx_dense[1][j].marker == m
                        })
                        .map(|j| (i, j))
                })
                .context("expected two same-shaped dense projections on RTX rank 1")?;
            let (i, j) = same_shape_pair;
            swapped_dense_part.rtx_dense[1][i].weights_part =
                swapped_dense_part.rtx_dense[1][j].weights_part.clone();
            let err = swapped_dense_part
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("same-sized dense weights_part swap must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 1 dense staging descriptor"),
                "unexpected dense weights_part swap error: {err:#}"
            );

            let mut tampered_dense_slice = valid_plan.clone();
            let band = tampered_dense_slice.rtx_dense[1][0].output_bands[0].clone();
            tampered_dense_slice.rtx_dense[1][0].output_bands[0] =
                band.start + 128..band.end + 128;
            let err = tampered_dense_slice
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("tampered dense output_bands slice must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 1 dense staging descriptor"),
                "unexpected dense slice tamper error: {err:#}"
            );
        }

        // Finding #4 (routed): swapping two same-layout routed layer descriptors while keeping
        // outer layer keys intact (on RTX and Spark), or tampering a single routed projection's
        // source `weights_part`, must fail `verify_binding`.
        {
            let mut swapped_rtx_routed = valid_plan.clone();
            assert_eq!(swapped_rtx_routed.rtx_routed[0].len(), 2);
            let l0_desc = swapped_rtx_routed.rtx_routed[0][0].1.clone();
            let l1_desc = swapped_rtx_routed.rtx_routed[0][1].1.clone();
            swapped_rtx_routed.rtx_routed[0][0].1 = l1_desc;
            swapped_rtx_routed.rtx_routed[0][1].1 = l0_desc;
            let err = swapped_rtx_routed
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("swapping two same-layout RTX routed descriptors must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 0 routed layer 0 staging descriptor"),
                "unexpected RTX routed layer swap error: {err:#}"
            );

            let mut tampered_routed_part = valid_plan.clone();
            let alt_part = tampered_routed_part.rtx_routed[0][1].1.projections[0]
                .weights_part
                .clone();
            tampered_routed_part.rtx_routed[0][0].1.projections[0].weights_part = alt_part;
            let err = tampered_routed_part
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("tampered routed projection weights_part must fail verify_binding");
            assert!(
                format!("{err:#}").contains("RTX rank 0 routed layer 0 staging descriptor"),
                "unexpected routed projection part error: {err:#}"
            );

            let mut swapped_spark_routed = valid_plan.clone();
            assert!(swapped_spark_routed.spark_routed[0].len() >= 2);
            let s0_desc = swapped_spark_routed.spark_routed[0][0].1.clone();
            let s1_desc = swapped_spark_routed.spark_routed[0][1].1.clone();
            swapped_spark_routed.spark_routed[0][0].1 = s1_desc;
            swapped_spark_routed.spark_routed[0][1].1 = s0_desc;
            let err = swapped_spark_routed
                .verify_binding(&view, &catalog, &topo, &bank)
                .expect_err("swapping two same-layout Spark routed descriptors must fail verify_binding");
            assert!(
                format!("{err:#}").contains("Spark rank 0 routed layer 2 staging descriptor"),
                "unexpected Spark routed layer swap error: {err:#}"
            );
        }

        // Finding #5: even when `weights_sha256` AND all JSON metadata files (`config.json`,
        // `fitq_manifest.json`, `model.safetensors.index.json`) are byte-for-byte identical,
        // swapping two same-sized tensors' `data_offsets` inside a safetensors shard header
        // must fail `verify_binding` on shard-header inventory verification.
        {
            let drifted_dir = tempfile::tempdir()?;
            for entry in std::fs::read_dir(snap_dir.path())? {
                let entry = entry?;
                let dst = drifted_dir.path().join(entry.file_name());
                let src_meta = entry.metadata()?;
                if src_meta.is_file() {
                    if entry.file_name().to_string_lossy().ends_with(".safetensors") {
                        // Sparse copy: copy header bytes and set exact file length.
                        use std::io::{Read, Write};
                        let mut src = std::fs::File::open(entry.path())?;
                        let mut len_buf = [0u8; 8];
                        src.read_exact(&mut len_buf)?;
                        let header_len = u64::from_le_bytes(len_buf) as usize;
                        let mut hdr = vec![0u8; header_len];
                        src.read_exact(&mut hdr)?;
                        let mut out = std::fs::File::create(&dst)?;
                        out.write_all(&len_buf)?;
                        out.write_all(&hdr)?;
                        out.flush()?;
                        out.set_len(src_meta.len())?;
                    } else {
                        std::fs::copy(entry.path(), &dst)?;
                    }
                }
            }
            // Swap `data_offsets` of layer 0 and layer 1 `input_layernorm.weight` in shard 0.
            let orig_manifest = view.fitq2().unwrap();
            let l0_rec = &orig_manifest.records["model.language_model.layers.0.input_layernorm.weight"];
            let l1_rec = &orig_manifest.records["model.language_model.layers.1.input_layernorm.weight"];
            assert_eq!(l0_rec.shard, l1_rec.shard);
            let k0 = &l0_rec.parts["data"].name;
            let k1 = &l1_rec.parts["data"].name;
            let shard_path = drifted_dir.path().join(&l0_rec.shard);
            {
                use std::io::{Read, Seek, SeekFrom, Write};
                let mut f = std::fs::OpenOptions::new()
                    .read(true)
                    .write(true)
                    .open(&shard_path)?;
                let mut len_buf = [0u8; 8];
                f.read_exact(&mut len_buf)?;
                let header_len = u64::from_le_bytes(len_buf) as usize;
                let mut hdr = vec![0u8; header_len];
                f.read_exact(&mut hdr)?;
                let hdr_str = String::from_utf8(hdr)?;
                let find_offsets_span = |key: &str| -> Result<std::ops::Range<usize>> {
                    let needle = format!("\"{key}\":{{");
                    let entry_start = hdr_str
                        .find(&needle)
                        .with_context(|| format!("missing shard header key {key}"))?;
                    let off_marker = "\"data_offsets\":[";
                    let rel = hdr_str[entry_start..]
                        .find(off_marker)
                        .with_context(|| format!("missing data_offsets for {key}"))?;
                    let start = entry_start + rel;
                    let close = hdr_str[start..]
                        .find(']')
                        .with_context(|| format!("unterminated data_offsets for {key}"))?;
                    Ok(start..start + close + 1)
                };
                let r0 = find_offsets_span(k0)?;
                let r1 = find_offsets_span(k1)?;
                let (first, second) = if r0.start < r1.start { (r0, r1) } else { (r1, r0) };
                assert_ne!(&hdr_str[first.clone()], &hdr_str[second.clone()]);
                let mut swapped = String::with_capacity(hdr_str.len());
                swapped.push_str(&hdr_str[..first.start]);
                swapped.push_str(&hdr_str[second.clone()]);
                swapped.push_str(&hdr_str[first.end..second.start]);
                swapped.push_str(&hdr_str[first.clone()]);
                swapped.push_str(&hdr_str[second.end..]);
                assert_eq!(swapped.len(), header_len);
                f.seek(SeekFrom::Start(8))?;
                f.write_all(swapped.as_bytes())?;
                f.flush()?;
            }
            let drifted_view = CheckpointView::select(drifted_dir.path(), CoreView::Original)?;
            assert_eq!(
                drifted_view.fitq2().unwrap().weights_sha256,
                catalog.weights_sha256
            );
            assert_eq!(drifted_view.fingerprint(), catalog.view_fingerprint);
            let err = valid_plan
                .verify_binding(&drifted_view, &catalog, &topo, &bank)
                .expect_err("swapped shard-header data_offsets with identical manifest must fail");
            assert!(
                format!("{err:#}").contains("safetensors shard-header inventory"),
                "unexpected shard-header inventory error: {err:#}"
            );

            // Also verify `view_fingerprint` rejects modified metadata files even with the same
            // `weights_sha256` string.
            let mut manifest_bytes =
                std::fs::read(drifted_dir.path().join("fitq_manifest.json"))?;
            manifest_bytes.push(b'\n');
            std::fs::write(
                drifted_dir.path().join("fitq_manifest.json"),
                &manifest_bytes,
            )?;
            let meta_drifted_view =
                CheckpointView::select(drifted_dir.path(), CoreView::Original)?;
            assert_eq!(
                meta_drifted_view.fitq2().unwrap().weights_sha256,
                catalog.weights_sha256
            );
            assert_ne!(meta_drifted_view.fingerprint(), catalog.view_fingerprint);
            let err = valid_plan
                .verify_binding(&meta_drifted_view, &catalog, &topo, &bank)
                .expect_err("modified fitq_manifest.json with same weights_sha256 must fail");
            assert!(
                format!("{err:#}").contains("snapshot metadata fingerprint"),
                "unexpected metadata fingerprint error: {err:#}"
            );
        }

        Ok(())
    }
}
