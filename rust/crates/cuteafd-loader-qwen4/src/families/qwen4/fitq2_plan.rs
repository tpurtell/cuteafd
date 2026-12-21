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
        Qwen4Attention, Qwen4Config,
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
    memory_layout::{
        Basis, Category, DeviceKind, DeviceLayout, Item as MemoryItem, ItemLifetime, MemoryLayout,
        SPARK_WORKER_PROCESS_RESIDENT_GROUP,
    },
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
            plan_routed_layer_staging_ep, resident_accounting,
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
        checkpoint::{Checkpoint, CheckpointView, CoreView},
        fitq_prefill::{Policy, Request},
    },
    serving_capacity::{
        decode_graph_buckets::BucketsMode,
        prefill_waves::{prefill_shape, PrefillOverrides, RESERVE_ROWS},
        WeightArenaLayout,
    },
};
use cuteafd_loader_plan::plan::{
    family::{ExpertContract, Hint, RuntimeStatus},
    fitq2::{ExecutableDeployment, ExecutablePlan, Fitq2PlanContext},
    layout::LayoutOptions,
    spec::{
        AttentionKind, FfnKind, LayerSpec, MappedTableSpec, ModelSpec, MoeSpec, RopeSpec,
        SpeculatorSpec,
    },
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
    // When this partition owns a canonical contiguous EP group (`ep_rank * expert_count ..
    // (ep_rank + 1) * expert_count`, covering both pure-TP `ep_world == 1` and EP2 x TP4
    // `ep_world == 2`) and the layer's own code set resolves to `catalog.routed_pair`,
    // delegate directly to `#1061` / `#1081`'s shared `plan_routed_layer_staging_ep`.
    if part.ep_world > 0
        && part.ep_rank < part.ep_world
        && part.expert_count.checked_mul(part.ep_world) == Some(catalog.geometry.experts)
        && part.expert_start == part.ep_rank * part.expert_count
        && resolve_routed_pair(&layer_rec.codes).ok() == Some(catalog.routed_pair)
    {
        return plan_routed_layer_staging_ep(
            view,
            &layer_rec.prefix,
            part.tp_world,
            part.tp_rank,
            part.ep_world,
            part.ep_rank,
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
        ensure!(
            self.tile_order == bank.tile_order,
            "FITQ 2.0 staging plan Option-C tile order ({:?}) differs from verified program bank ({:?})",
            self.tile_order,
            bank.tile_order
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

fn qwen4_fitq2_model_spec(cfg: &Qwen4Config, checkpoint: &Checkpoint) -> ModelSpec {
    let layers = (0..cfg.layers)
        .map(|layer| match cfg.attention[layer] {
            Qwen4Attention::Gdn => LayerSpec {
                attention: AttentionKind::GatedDeltaNet,
                ffn: FfnKind::Moe,
                rope: None,
            },
            Qwen4Attention::Full => LayerSpec {
                attention: AttentionKind::Gqa {
                    heads: cfg.heads,
                    kv_heads: cfg.kv_heads,
                    head_dim: cfg.head_dim,
                },
                ffn: FfnKind::Moe,
                rope: Some(RopeSpec {
                    dims: cfg.rope_dim,
                    theta: cfg.rope_theta,
                }),
            },
        })
        .collect();
    ModelSpec {
        family: "qwen4_moe",
        architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
        hidden: cfg.hidden,
        vocab: cfg.vocab_size,
        layers,
        moe: Some(MoeSpec {
            experts: cfg.experts,
            top_k: cfg.topk,
            intermediate: cfg.moe_intermediate,
            shared_experts: 1,
            shared_intermediate: cfg.shared_intermediate,
            scoring: "softmax".into(),
            routed_scaling: None,
            groups: None,
        }),
        speculator: (cfg.mtp_layers > 0).then_some(SpeculatorSpec::NativeMtp {
            layers: cfg.mtp_layers,
        }),
        tables: vec![MappedTableSpec {
            name: "ple-ngram".into(),
            layers: cfg.ple_layers.clone(),
        }],
        vision: checkpoint.config.get("vision_config").is_some(),
        notes: vec![format!(
            "hyper-connections {} (low rank {}), indexer budget {}; routed experts native FITQ 2.0 \
             (fitq_manifest.json, single fq6/plain8 core, rot_in=rot_out=128, FP32 row scales)",
            cfg.hc_count, cfg.hc_lowrank, cfg.index_budget
        )],
    }
}

#[allow(clippy::too_many_arguments)]
fn qwen4_fitq2_deployment(
    catalog: &Qwen4Fitq2Catalog,
    checkpoint: &Checkpoint,
    prefill_unit_rows: u64,
    prefill_waves: u64,
    prefill_span_rows: u64,
    prefill_reserve_rows: u64,
    onboard_layers: usize,
    sparks: usize,
) -> ExecutableDeployment {
    let solved_spark_expert_layers = if sparks > 0 {
        (onboard_layers..catalog.geometry.layers)
            .map(|l| l as u32)
            .collect()
    } else {
        Vec::new()
    };
    let has_remote_experts = !solved_spark_expert_layers.is_empty();
    ExecutableDeployment {
        prefill_unit_rows: Some(prefill_unit_rows),
        prefill_waves: Some(prefill_waves),
        prefill_span_rows: Some(prefill_span_rows),
        prefill_reserve_rows: Some(prefill_reserve_rows),
        prefill_transports: Some(u64::from(has_remote_experts)),
        onboard_layers: Some(onboard_layers),
        solved_spark_expert_layers: Some(solved_spark_expert_layers),
        experts: Some(ExpertContract {
            package: catalog.planner_package_key(),
            block: 128,
            spark_worlds: FITQ2_SPARK_WORLDS.to_vec(),
            local: Ok("serve-qwen4 (native FITQ 2.0 Option-C RTX executor)".into()),
        }),
        spec: Some(qwen4_fitq2_model_spec(&catalog.geometry, checkpoint)),
        speculator: None,
    }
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
    if sparks > 0 && !FITQ2_SPARK_WORLDS.contains(&sparks) {
        return Ok(None);
    }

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
        let span_rows = (prefill_rows as u64).saturating_mul(prefill_waves as u64);
        return Ok(Some(ExecutablePlan {
            runtime: RuntimeStatus::Planned,
            accounting: staging.accounting,
            expert_tile_order: staging.tile_order,
            host_ledger: None,
            unqualified_work_warnings: Vec::new(),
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
            deployment: qwen4_fitq2_deployment(
                &catalog,
                ctx.input.checkpoint(),
                prefill_rows as u64,
                prefill_waves as u64,
                span_rows,
                RESERVE_ROWS,
                onboard,
                sparks,
            ),
        }));
    };

    ensure!(
        layout.rtx_bytes.len() == rtx,
        "FITQ 2.0 layout RTX budget count ({}) != ctx.rtx_gpus ({rtx})",
        layout.rtx_bytes.len()
    );

    // Resolve prefill shape and onboarding before program-bank & memory verification.
    let limits = crate::plan::families::qwen4_moe::prefill_limits(sparks == 0);
    let prefill_reserve_rows = layout.prefill_reserve_rows.unwrap_or(RESERVE_ROWS);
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
            host_ledger: None,
            unqualified_work_warnings: Vec::new(),
            memory_layout: None,
            placement_supported: false,
            fits: false,
            hints: vec![Hint { what, how }],
            deployment: qwen4_fitq2_deployment(
                &catalog,
                ctx.input.checkpoint(),
                resolved_prefill_shape.unit_rows,
                resolved_prefill_shape.waves,
                resolved_prefill_shape.span_rows,
                prefill_reserve_rows,
                onboard_layers,
                sparks,
            ),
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
        bank.tile_order,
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
        host_ledger: None,
        unqualified_work_warnings: Vec::new(),
        memory_layout: Some(memory_layout),
        placement_supported: true,
        fits,
        hints,
        deployment: qwen4_fitq2_deployment(
            &catalog,
            ctx.input.checkpoint(),
            resolved_prefill_shape.unit_rows,
            resolved_prefill_shape.waves,
            resolved_prefill_shape.span_rows,
            prefill_reserve_rows,
            onboard_layers,
            sparks,
        ),
    }))
}

/// Live post-program-load, pre-weight memory sample for one RTX coordinator rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitq2LiveRtxSample {
    /// Live allocatable free VRAM sampled after CUDA context creation and coordinator
    /// program module load, before any weight arena or KV allocation (`free_bytes <= total_bytes`).
    pub free_bytes: u64,
    /// Total physical allocatable VRAM on this rank (must match `layout.rtx_bytes[rank]`).
    pub total_bytes: u64,
    /// Already-tracked device allocations owned by this process at sample time
    /// (`memory_ledger::Space::Device`), excluded from untracked startup residency.
    pub tracked_bytes: u64,
    /// Measured bytes consumed by this process's `PreWeight` program module loads
    /// (`RuntimeInventory::measure`'s `module_bytes`). Pending unloaded native code is
    /// computed strictly from this process measurement (`code_allowance` minus
    /// `loaded_module_bytes.saturating_sub(tracked_bytes).min(occupied)`), never inferred
    /// from global VRAM occupancy so unrelated CUDA processes cannot mask unloaded code.
    pub loaded_module_bytes: u64,
}

impl Fitq2LiveRtxSample {
    /// Construct a live RTX sample carrying measured pre-weight loaded module bytes and
    /// already-tracked device allocations.
    pub const fn with_startup_measurements(
        free_bytes: u64,
        total_bytes: u64,
        tracked_bytes: u64,
        loaded_module_bytes: u64,
    ) -> Self {
        Self {
            free_bytes,
            total_bytes,
            tracked_bytes,
            loaded_module_bytes,
        }
    }
}

/// Live pre-weight memory sample for one Spark worker rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Fitq2LiveSparkSample {
    /// Live allocatable free memory sampled after worker startup / CUDA context bind,
    /// before expert weights load (`free_bytes <= total_bytes`).
    pub free_bytes: u64,
    /// Physical memory reported by this Spark rank.
    pub total_bytes: u64,
}

/// Optional live per-rank pre-weight memory samples supplied by live runtime admission to
/// [`solve_fitq2_memory_layout_with_live`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Fitq2LiveSamples<'a> {
    pub rtx: Option<&'a [Fitq2LiveRtxSample]>,
    pub spark: Option<&'a [Fitq2LiveSparkSample]>,
}

/// Modeled `(cuda_context_bytes, loaded_code_bytes)` for an SM120 Qwen4 MoE FITQ 2.0
/// coordinator rank before live sampling.
pub fn fitq2_rtx_modeled_startup_bytes(
    physical_bytes: u64,
    rtx_ranks: usize,
    rank: usize,
) -> (u64, u64) {
    let arch = ArchContext::coordinator(physical_bytes, None);
    let code = loaded_code_allowance("qwen4moe", "fp8", rtx_ranks == 2, rank as u8, &arch, None);
    (arch.context_bytes, code.bytes)
}

/// The combined cache geometry includes MTP KV payload. Add only its rounding
/// and the separate MTP-prefill record and pool page maps.
fn draft_pool_overhead(units: u64, unit_bytes: u64) -> Result<u64> {
    use cuteafd_loader_placement::placement::planner::sm120_request_backing;
    use crate::serving_capacity::QWEN_UNIT_PAGES;
    if units == 0 { return Ok(0); }
    let payload = units.checked_mul(unit_bytes).context("MTP KV size overflow")?;
    let mut extra = sm120_request_backing(payload)? - payload;
    for pages in [QWEN_UNIT_PAGES as u64, 1] {
        let bytes = units.checked_mul(pages * 4).context("MTP page map overflow")?;
        extra = extra.checked_add(sm120_request_backing(bytes.max(256))?)
            .context("MTP KV backing overflow")?;
    }
    Ok(extra)
}

#[allow(clippy::too_many_arguments)]
pub fn solve_fitq2_memory_layout(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    table: &Qwen4Fitq2MemoryTable,
    staging: &Qwen4Fitq2StagingPlan,
    layout: &LayoutOptions,
    manifest_path: &std::path::Path,
    spark_budget_fallback: Option<u64>,
) -> Result<(MemoryLayout, bool, Vec<Hint>)> {
    solve_fitq2_memory_layout_with_live(
        catalog,
        topology,
        bank,
        table,
        staging,
        layout,
        manifest_path,
        spark_budget_fallback,
        Fitq2LiveSamples::default(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn solve_fitq2_memory_layout_with_live(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    table: &Qwen4Fitq2MemoryTable,
    staging: &Qwen4Fitq2StagingPlan,
    layout: &LayoutOptions,
    manifest_path: &std::path::Path,
    spark_budget_fallback: Option<u64>,
    live: Fitq2LiveSamples<'_>,
) -> Result<(MemoryLayout, bool, Vec<Hint>)> {
    solve_fitq2_memory_layout_with_draft(
        catalog, topology, bank, table, staging, layout, manifest_path, spark_budget_fallback, live, None,
    )
}

/// Physical draft inputs from the mounted package and entry rank's selected programs.
#[derive(Clone, Copy)]
pub struct Fitq2DraftMemory<'a> {
    pub plan: &'a super::MtpNative,
    pub workspace: cuteafd_loader_placement::formats::fitq2::RtxWorkspace,
    pub prefill_scratch: (u64, u64),
}

/// Private execution candidates supply the same immutable plan and TP1 requests they mount.
/// Public planning still refuses native MTP until inventory and hardware qualification.
#[allow(clippy::too_many_arguments)]
pub fn solve_fitq2_memory_layout_with_draft(
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    bank: &ProgramBankVerification,
    table: &Qwen4Fitq2MemoryTable,
    staging: &Qwen4Fitq2StagingPlan,
    layout: &LayoutOptions,
    manifest_path: &std::path::Path,
    spark_budget_fallback: Option<u64>,
    live: Fitq2LiveSamples<'_>,
    draft: Option<Fitq2DraftMemory<'_>>,
) -> Result<(MemoryLayout, bool, Vec<Hint>)> {
    let policy = MemoryPolicy::current();
    let rtx = topology.rtx_ranks;
    let sparks = topology.spark_ranks;
    let split_cut = (rtx == 2).then_some(catalog.geometry.layers / 2);
    let owners = topology.layer_owners(None)?;

    ensure!(
        layout.rtx_bytes.len() == rtx,
        "FITQ 2.0 layout RTX budget count ({}) != topology.rtx_ranks ({rtx})",
        layout.rtx_bytes.len()
    );
    if let Some(rtx_samples) = live.rtx {
        ensure!(
            rtx_samples.len() == rtx,
            "FITQ 2.0 live RTX sample count ({}) != topology.rtx_ranks ({rtx})",
            rtx_samples.len()
        );
    }
    if let Some(spark_samples) = live.spark {
        ensure!(
            spark_samples.len() == table.spark_ranks.len(),
            "FITQ 2.0 live Spark sample count ({}) != active Spark rank count ({})",
            spark_samples.len(),
            table.spark_ranks.len()
        );
    }

    let manifest_json: serde_json::Value = serde_json::from_slice(
        &std::fs::read(manifest_path)
            .with_context(|| format!("read {}", manifest_path.display()))?,
    )
    .with_context(|| format!("parse {}", manifest_path.display()))?;

    let geometry = |native: bool| if rtx == 1 {
        qwen_cache_geometry_rows_for_moe_rht128(
            &catalog.geometry,
            catalog.geometry.layers,
            native,
            layout.qwen_kv,
            FITQ2_DECODE_ROWS,
            rtx,
            sparks,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 cache geometry: {e}"))
    } else if is_public_rht128_i4mr(rtx, sparks, layout.qwen_kv) {
        qwen_cache_geometry_placed_rows_bms_candidate(
            &catalog.geometry,
            &owners,
            native,
            layout.qwen_kv,
            FITQ2_DECODE_ROWS,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 dual cache geometry: {e}"))
    } else {
        qwen_cache_geometry_placed_rows(
            &catalog.geometry,
            &owners,
            native,
            layout.qwen_kv,
            FITQ2_DECODE_ROWS,
        )
        .map_err(|e| anyhow::anyhow!("Qwen4 MoE FITQ 2.0 dual cache geometry: {e}"))
    };

    let target = geometry(false)?;
    let combined = draft.map(|_| geometry(true)).transpose()?;
    let cache_geom = combined.as_ref().unwrap_or(&target);
    let draft_unit = cache_geom.ranks[0].persistent_unit_bytes
        .checked_sub(target.ranks[0].persistent_unit_bytes)
        .context("FITQ 2.0 combined KV unit smaller than target unit")?;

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
    let graph_key = QwenGraphShapeKey::resolve(rtx, topology.has_spark_layers());
    let gpu_reserve_items = reserve::gpu_item(catalog.geometry.family_id());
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
        let code_allowance =
            loaded_code_allowance("qwen4moe", "fp8", rtx == 2, rank as u8, &arch, None);
        let rtx_mem = &table.rtx_ranks[rank];
        let rank_geom = &cache_geom.ranks[rank];
        let live_sample = live.rtx.map(|samples| samples[rank]);

        let mut items = Vec::new();
        if let Some(sample) = live_sample {
            ensure!(
                sample.total_bytes == physical,
                "FITQ 2.0 RTX rank {rank} live sample total ({}) != layout physical ({physical})",
                sample.total_bytes
            );
            ensure!(
                sample.free_bytes <= sample.total_bytes,
                "FITQ 2.0 RTX rank {rank} live sample free ({}) exceeds total ({})",
                sample.free_bytes,
                sample.total_bytes
            );
            let occupied = sample.total_bytes - sample.free_bytes;
            // `occupied` already includes our CUDA context, any loaded program modules,
            // already-tracked startup allocations, and any external CUDA processes on this
            // rank. Charge `occupied` once (avoiding double-charging resident startup bytes)
            // plus only the remaining pending native code measured against this process's
            // `loaded_module_bytes` (never inferred from global `occupied`).
            let module_only = sample
                .loaded_module_bytes
                .saturating_sub(sample.tracked_bytes)
                .min(occupied);
            let pending_code = code_allowance.pending(
                arch.context_bytes.saturating_add(module_only),
                arch.context_bytes,
            );
            items.push(MemoryItem::new(
                Category::Runtime,
                "pre-weight occupied VRAM",
                "post-program-load sample",
                occupied,
                Basis::Exact,
            ));
            if pending_code > 0 {
                items.push(MemoryItem::new(
                    Category::Runtime,
                    "pending native code",
                    "qwen4moe-fitq2",
                    pending_code,
                    Basis::Calibrated,
                ));
            }
            items.extend(gpu_reserve_items.iter().cloned());
        } else {
            items.push(MemoryItem::new(
                Category::Runtime,
                "CUDA context",
                "sm_120",
                arch.context_bytes,
                Basis::Calibrated,
            ));
            items.extend(gpu_reserve_items.iter().cloned());
            items.push(MemoryItem::new(
                Category::Runtime,
                "loaded native code",
                "qwen4moe-fitq2",
                code_allowance.bytes,
                Basis::Calibrated,
            ));
        }
        items.push(MemoryItem::new(
            Category::Weights,
            "FITQ2 dense core weight arena",
            core_format.clone(),
            rtx_mem.core.weight_arena.bytes() as u64,
            Basis::Exact,
        ));
        if rtx_mem.exact_weight_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Weights,
                "FITQ2 exact checkpoint tensors",
                "exact",
                rtx_mem.exact_weight_bytes,
                Basis::Exact,
            ));
        }
        rtx_mem.append_routed_items(&mut items);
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

        let target_rank = &target.ranks[rank];
        let active_state = sequences
            .checked_mul(target_rank.active_state_per_sequence_bytes)
            .and_then(|v| v.checked_add(target_rank.fixed_state_bytes))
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
            items.push(
                MemoryItem::new(
                    Category::Runtime,
                    cuteafd_loader_placement::placement::graph_reserve::source(&format!(
                        "qwen4moe.graphs.rtx{rank}"
                    )),
                    reserve_graph.source,
                    reserve_graph.bytes,
                    Basis::Calibrated,
                )
                .with_lifetime(ItemLifetime::PostReadyReserve),
            );
        }

        if let Some(Fitq2DraftMemory { plan, workspace, prefill_scratch }) = draft.filter(|_| rank == 0) {
            use crate::serving_capacity::QWEN_MTP_INDEX_TAIL_BYTES;
            use cuteafd_loader_placement::placement::planner::independent_backing_slack;
            ensure!(
                plan.geometry() == &catalog.geometry && workspace.rows == topology.bound_rows()
                    && workspace.policy == Policy::Exact && workspace.requests.iter().all(|&n| n > 0),
                "FITQ 2.0 MTP admission differs from the target or TP1 workspace"
            );
            let rows = topology.prefill_rows as u64;
            let step = qwen_step_workspace_requests(
                &catalog.geometry, rows, 1, false, 0, None, prefill_scratch.0, prefill_scratch.1,
            );
            // The target workspace already owns all planes except the retained terminal rows.
            let terminal = rows.checked_mul(topology.prefill_waves as u64)
                .and_then(|n| n.checked_mul(catalog.geometry.hc_width() as u64 * 2))
                .context("MTP terminal streams overflow")?;
            let mut requests = step.non_table_requests();
            let [first, second] = workspace.requests.map(|n| n as u64);
            items.push(MemoryItem::new(Category::Workspace, "MTP prefill workspace",
                "unit", step.non_table_bytes(), Basis::Exact));
            let state = rank_geom.active_state_per_sequence_bytes
                .checked_sub(target_rank.active_state_per_sequence_bytes)
                .context("FITQ 2.0 combined per-sequence state smaller than target state")?
                .checked_mul(sequences)
                .context("MTP sequence state overflow")?;
            let tails = QWEN_MTP_INDEX_TAIL_BYTES.checked_mul(sequences).context("MTP index overflow")?;
            let stash = state.checked_sub(tails).context("MTP index tails exceed state")?;
            let drafts = rank_geom.fixed_state_bytes
                .checked_sub(target_rank.fixed_state_bytes)
                .context("FITQ 2.0 combined fixed state smaller than target state")?;
            for (category, group, bytes) in [
                (Category::Weights, "MTP core arena", plan.arena().bytes() as u64),
                (Category::Weights, "MTP routed arena", plan.expert_arena().bytes() as u64),
                (Category::Workspace, "MTP routed workspace 0", first),
                (Category::Workspace, "MTP routed workspace 1", second),
                (Category::Workspace, "MTP terminal streams", terminal),
                (Category::Kv, "MTP stash", stash),
                (Category::Kv, "MTP index tails", tails),
                (Category::Workspace, "MTP deferred draft IDs", drafts),
            ] {
                items.push(MemoryItem::new(category, group, "rank zero", bytes, Basis::Exact));
                requests.push(bytes);
            }
            items.push(MemoryItem::new(Category::Runtime, "MTP independent backing tails",
                "sm_120", independent_backing_slack(requests)?, Basis::Calibrated));
        }
        let fixed_used = items.iter().try_fold(0u64, |sum, i| sum.checked_add(i.bytes))
            .context("FITQ 2.0 fixed memory overflow")?;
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
            let what = match live_sample {
                Some(s) => format!(
                    "Qwen4 MoE FITQ 2.0 RTX rank {rank} requires {fixed_used} bytes \
                     (including {} bytes pre-weight occupied VRAM; live free {} / {} bytes) \
                     > capacity {effective_cap} bytes",
                    s.total_bytes - s.free_bytes,
                    s.free_bytes,
                    s.total_bytes,
                ),
                None => format!(
                    "Qwen4 MoE FITQ 2.0 RTX rank {rank} fixed weights/workspaces require {fixed_used} \
                     bytes > capacity {effective_cap} bytes"
                ),
            };
            hints.push(Hint {
                what,
                how: "Free VRAM from other CUDA processes, use larger RTX memory, add a second \
                      RTX GPU, or offload routed experts to 1/2/4/8 Sparks."
                    .into(),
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
            let mut limit = free / rtx_per_unit[rank];
            if rank == 0 && draft.is_some() {
                // The extra MTP page maps and KV backing are independent allocations.
                // Their physical size is monotonic but not linear in the pool size.
                let mut lo = 0;
                while lo < limit {
                    let mid = lo + (limit - lo).div_ceil(2);
                    if draft_pool_overhead(mid, draft_unit)? <= free - mid * rtx_per_unit[rank] {
                        lo = mid;
                    } else {
                        limit = mid - 1;
                    }
                }
            }
            max_units = max_units.min(limit);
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
        let draft_bytes = if rank == 0 { chosen_units * draft_unit } else { 0 };
        if draft_bytes > 0 {
            items.push(MemoryItem::new(Category::Kv, "MTP KV record pool",
                layout.qwen_kv.to_string(), draft_bytes, Basis::Exact));
            items.push(MemoryItem::new(Category::Kv, "MTP prefill maps and KV backing tail",
                "sm_120", draft_pool_overhead(chosen_units, draft_unit)?, Basis::Calibrated));
        }
        if kv_bytes > 0 {
            items.push(MemoryItem::new(
                Category::Kv,
                "GQA KV record pool",
                layout.qwen_kv.to_string(),
                kv_bytes - draft_bytes,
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
        let live_spark_sample = live.spark.map(|samples| samples[rank]);
        let resident_baseline_bytes = if let Some(sample) = live_spark_sample {
            ensure!(
                sample.total_bytes == physical,
                "FITQ 2.0 Spark rank {rank} live sample total ({}) != layout physical ({physical})",
                sample.total_bytes
            );
            ensure!(
                sample.free_bytes <= sample.total_bytes,
                "FITQ 2.0 Spark rank {rank} live sample free ({}) exceeds total ({})",
                sample.free_bytes,
                sample.total_bytes
            );
            let occupied = sample.total_bytes - sample.free_bytes;
            // Replace the modeled worker-resident estimate with the live pre-weight occupied
            // sample so already-resident worker/context bytes are not double-charged while
            // external processes on the Spark reduce the effective budget honestly.
            items.retain(|item| item.group != SPARK_WORKER_PROCESS_RESIDENT_GROUP);
            items.push(MemoryItem {
                category: Category::Runtime,
                group: "pre-weight occupied Spark memory".into(),
                format: "post-context sample".into(),
                bytes: occupied,
                basis: Basis::Exact,
                lifetime: ItemLifetime::ReadyResident,
            });
            occupied
        } else {
            spark_mem.process_resident_bytes
        };
        if spark_reserve > 0 {
            items.push(
                MemoryItem::new(
                    Category::Reserved,
                    "SPARK_RESERVE",
                    "",
                    spark_reserve,
                    Basis::Formula,
                )
                .with_lifetime(ItemLifetime::PostReadyReserve),
            );
        }
        let serving_total: u64 = items.iter().map(|i| i.bytes).sum();
        let load_peak_total = (spark_mem.weight_arena.bytes() as u64)
            .checked_add(spark_mem.driver_page_table_bytes)
            .and_then(|v| v.checked_add(spark_mem.load_staging_bytes))
            .and_then(|v| v.checked_add(resident_baseline_bytes))
            .and_then(|v| v.checked_add(spark_reserve))
            .context("FITQ 2.0 Spark load peak overflow")?;
        let spark_staging_transient = staging
            .spark_accounting
            .get(rank)
            .with_context(|| format!("missing FITQ 2.0 Spark rank {rank} staging accounting"))?
            .peak_transient_staging_bytes;
        let staging_peak_total = (spark_mem.weight_arena.bytes() as u64)
            .checked_add(spark_mem.driver_page_table_bytes)
            .and_then(|v| v.checked_add(spark_staging_transient))
            .and_then(|v| v.checked_add(resident_baseline_bytes))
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
            // 1. RTX ranks (`spark = false`): 1x Whole and 2x TP2 match `plan_routed_layer_staging_ep`.
            for (rtx, tile_order) in [
                (1usize, ExpertTileOrder::InputMajor),
                (2, ExpertTileOrder::N64Major),
            ] {
                let topo = Qwen4Fitq2Topology::new(
                    rtx,
                    0,
                    catalog.geometry.layers,
                    catalog.geometry.layers,
                    2048,
                    1,
                    64,
                    MountMode::DirectMount,
                )?;
                for rank in 0..rtx {
                    let part = topo.rtx_partition(&catalog.geometry, rank)?;
                    for layer in 0..catalog.geometry.layers {
                        let via_indexed = build_routed_layer_staging_from_indexed(
                            manifest,
                            &catalog,
                            &index[&layer],
                            &part,
                            false,
                            false,
                            tile_order,
                        )?;
                        let via_shared = plan_routed_layer_staging_ep(
                            &view,
                            &index[&layer].prefix,
                            part.tp_world,
                            part.tp_rank,
                            part.ep_world,
                            part.ep_rank,
                            false,
                            false,
                            tile_order,
                        )?;
                        let via_qwen4 = plan_qwen4_routed_layer_staging(
                            &view, &catalog, layer, &part, false, false, tile_order,
                        )?;
                        assert!(!via_indexed.spark, "RTX routed staging must set spark=false");
                        assert_eq!(
                            via_indexed, via_shared,
                            "{label} rtx={rtx} rank={rank} layer={layer} {tile_order:?}"
                        );
                        assert_eq!(
                            via_qwen4, via_shared,
                            "{label} rtx={rtx} rank={rank} layer={layer} {tile_order:?}"
                        );
                    }
                }
            }

            // 2. Spark ranks (`spark = true`): pure-TP (1, 2, 4) AND EP2 x TP4 (8) match
            //    `plan_routed_layer_staging_ep` byte-for-byte.
            for (sparks, tile_order) in [
                (1usize, ExpertTileOrder::InputMajor),
                (2, ExpertTileOrder::N64Major),
                (4, ExpertTileOrder::N64Major),
                (8, ExpertTileOrder::InputMajor),
                (8, ExpertTileOrder::N64Major),
            ] {
                let topo = Qwen4Fitq2Topology::new(
                    1,
                    sparks,
                    0,
                    catalog.geometry.layers,
                    2048,
                    1,
                    64,
                    MountMode::DirectMount,
                )?;
                for rank in 0..sparks {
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
                        let via_shared = plan_routed_layer_staging_ep(
                            &view,
                            &index[&layer].prefix,
                            part.tp_world,
                            part.tp_rank,
                            part.ep_world,
                            part.ep_rank,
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
                        assert!(via_indexed.spark, "Spark routed staging must set spark=true");
                        assert!(via_public.spark, "public Spark routed staging must set spark=true");
                        assert_eq!(
                            via_indexed, via_shared,
                            "{label} sparks={sparks} rank={rank} layer={layer} {tile_order:?}"
                        );
                        assert_eq!(
                            via_public, via_shared,
                            "{label} public spark sparks={sparks} rank={rank} layer={layer} {tile_order:?}"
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
                        let [scratch, output] = table.rtx_ranks[r].routed_workspace.unwrap().requests;
                        for (name, expected) in [
                            ("FITQ2 RTX routed scratch", scratch),
                            ("FITQ2 RTX routed output", output),
                        ] {
                            let owners: Vec<_> = dev.items.iter().filter(|i| i.group == name).collect();
                            assert_eq!(owners.len(), 1);
                            assert_eq!(owners[0].bytes, expected as u64);
                        }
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

    /// Deliverable 1 / Review #3783 NIT #34828 regression test:
    /// `Qwen4Moe::fitq2_routed_tp` returns `4` on 8 Sparks (EP2 x TP4, `width = 512 / 4 = 128`),
    /// unblocking `PlanInput::plan_spark_count(..., 8, ...)` end-to-end on full 40-layer
    /// Qwen4-35B-A3B (`moe_intermediate = 512`, `experts = 256`), AND verifying that each Spark
    /// rank in 8-Spark EP2 x TP4 is charged ONLY its EP group's 128 experts (~half of a 4-Spark
    /// TP4 rank, NOT equal / 2x overcharged!), with `fits == true`, `executable() == true`,
    /// `other_bytes == 0`, and fail-closed rejection on missing Option-C `fitq2_routed_layout`.
    #[test]
    fn plan_input_end_to_end_8_spark_ep2_tp4_charges_half_experts_per_rank() -> Result<()> {
        let fam = &crate::plan::families::qwen4_moe::QWEN4_MOE;
        assert_eq!(fam.fitq2_routed_tp(0, 1), 1);
        assert_eq!(fam.fitq2_routed_tp(0, 2), 2);
        assert_eq!(fam.fitq2_routed_tp(1, 1), 1);
        assert_eq!(fam.fitq2_routed_tp(2, 1), 2);
        assert_eq!(fam.fitq2_routed_tp(4, 2), 4);
        assert_eq!(fam.fitq2_routed_tp(8, 1), 4);
        assert_eq!(fam.fitq2_routed_tp(8, 2), 4);

        let snap_dir = tempfile::tempdir()?;
        let spec = Qwen4Fitq2FixtureSpec::for_pair([4, FITQ_Q4K6]);
        write_qwen4_fitq2_snapshot(snap_dir.path(), &spec)?;
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            [4, FITQ_Q4K6],
            true,
            true,
            4,
            true,
        )?;

        let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;

        for rtx in [1usize, 2] {
            let options = PlanOptions {
                layout: Some(make_layout_options(
                    vec![96 << 30; rtx],
                    128 << 30,
                    Some(manifest.clone()),
                )),
                spark_budget_bytes: Some(128 << 30),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            };

            let report4 = input.plan_spark_count(&options, 4, Some(4))?;
            assert_eq!(report4.runtime, Some(RuntimeStatus::Serving), "{rtx}rtx+4sparks");
            assert!(
                report4.fits && report4.placement_supported && report4.executable(),
                "{rtx}rtx+4sparks: hints={:?}",
                report4.hints
            );
            let inv4 = report4.fitq2.as_ref().unwrap();
            let acc4 = inv4.resident_accounting.as_ref().unwrap();
            assert_eq!(inv4.routed_tp, 4);
            assert_eq!(inv4.routed_ep, 1);
            assert_eq!(acc4.other_bytes, 0);
            let mem4 = report4.memory_layout.as_ref().unwrap();
            let spark4_arenas: Vec<u64> = mem4
                .devices
                .iter()
                .filter(|d| d.kind == DeviceKind::Spark)
                .map(|d| {
                    d.items
                        .iter()
                        .find(|i| i.group == "weight arena")
                        .expect("4-Spark weight arena")
                        .bytes
                })
                .collect();
            assert_eq!(spark4_arenas.len(), 4);

            // End-to-end 8-Spark EP2 x TP4 through `PlanInput::plan_spark_count(..., 8, ...)`:
            let report8 = input.plan_spark_count(&options, 8, Some(8))?;
            assert_eq!(report8.family.as_deref(), Some("qwen4_moe"));
            assert_eq!(report8.runtime, Some(RuntimeStatus::Serving), "{rtx}rtx+8sparks");
            assert!(
                report8.fits && report8.placement_supported && report8.executable(),
                "{rtx}rtx+8sparks: expected Serving/executable EP2xTP4 plan, hints={:?}",
                report8.hints
            );
            let inv8 = report8.fitq2.as_ref().unwrap();
            let acc8 = inv8.resident_accounting.as_ref().unwrap();
            assert_eq!(inv8.routed_tp, 4, "8-Spark EP2xTP4 must inspect at routed_tp=4 (width=128)");
            assert_eq!(inv8.routed_ep, 2, "8-Spark EP2xTP4 must report routed_ep=2");
            assert_eq!(
                inv8.per_rank_routed_bytes()? * 2,
                inv4.per_rank_routed_bytes()?,
                "8-Spark EP2xTP4 Inventory::per_rank_routed_bytes must be exact half of 4-Spark TP4"
            );
            assert_eq!(acc8.other_bytes, 0, "8-Spark EP2xTP4 must have zero other_bytes");
            assert_eq!(
                acc8.routed_matrix_bytes, acc4.routed_matrix_bytes,
                "cluster-wide routed matrix bytes across 8 EP2xTP4 ranks (128 experts/rank) must \
                 equal 4 TP4 ranks (256 experts/rank), NOT 2x overcharged"
            );

            let mem8 = report8.memory_layout.as_ref().unwrap();
            assert_eq!(mem8.devices.len(), rtx + 8);
            assert!(mem8.pool_tokens > 0);
            let mut spark8_arenas = Vec::new();
            for dev in &mem8.devices {
                assert!(dev.used_bytes() <= dev.capacity_bytes);
                assert!(dev.items.iter().all(|i| !i.group.eq_ignore_ascii_case("other")));
                if dev.kind == DeviceKind::Spark {
                    let arena_bytes = dev
                        .items
                        .iter()
                        .find(|i| i.group == "weight arena")
                        .expect("8-Spark weight arena")
                        .bytes;
                    spark8_arenas.push(arena_bytes);
                }
            }
            assert_eq!(spark8_arenas.len(), 8);

            // Each 8-Spark EP2xTP4 rank owns 128 experts vs 256 on 4-Spark TP4: arena must be
            // ~half of a 4-Spark rank (never equal / 2x overcharged).
            let ref4 = spark4_arenas[0];
            for (rank, &arena8) in spark8_arenas.iter().enumerate() {
                assert!(
                    arena8 < ref4 * 55 / 100 && arena8 > ref4 * 45 / 100,
                    "{rtx}rtx 8-Spark rank {rank} weight arena ({arena8} B) must be ~half of \
                     4-Spark TP4 rank ({ref4} B), not equal/2x overcharged"
                );
            }

            // Confirm exact per-rank half-expert matrix byte parity directly in `Qwen4Fitq2StagingPlan`.
            let topo4 = Qwen4Fitq2Topology::new(rtx, 4, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
            let topo8 = Qwen4Fitq2Topology::new(rtx, 8, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
            let bank4 = verify_program_bank(&catalog, &topo4, &manifest, Request::Auto, SparkReplyFormat::Bf16, &vec![188; rtx])?;
            let bank8 = verify_program_bank(&catalog, &topo8, &manifest, Request::Auto, SparkReplyFormat::Bf16, &vec![188; rtx])?;
            let st4 = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topo4, None, bank4.resolved_prefill, bank4.tile_order)?;
            let st8 = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topo8, None, bank8.resolved_prefill, bank8.tile_order)?;
            let rank4_mat = st4.spark_accounting[0].routed_matrix_bytes.total()?;
            for rank in 0..8 {
                assert_eq!(
                    st8.spark_accounting[rank].routed_matrix_bytes.total()? * 2,
                    rank4_mat,
                    "{rtx}rtx 8-Spark rank {rank} routed matrix bytes must be exact half of 4-Spark rank"
                );
                assert_eq!(
                    st8.spark_accounting[rank].routed_matrix_bytes.total()?,
                    inv8.per_rank_routed_bytes()?,
                    "{rtx}rtx 8-Spark rank {rank} staging matrix bytes must match Wave 43 Inventory::per_rank_routed_bytes"
                );
                for (_, staged) in &st8.spark_routed[rank] {
                    assert!(staged.spark, "8-Spark routed staging must carry spark=true");
                    assert_eq!(
                        staged.matrix_bytes,
                        inv8.routed_per_rank[&staged.layer_prefix],
                        "8-Spark per-layer matrix_bytes must agree with Inventory::routed_per_rank"
                    );
                }
            }

            // Verify spark provenance tampering fails `verify_binding` fail-closed.
            let mut bad_spark_flag = st8.clone();
            bad_spark_flag.spark_routed[0][0].1.spark = false;
            assert!(
                bad_spark_flag
                    .verify_binding(&view, &catalog, &topo8, &bank8)
                    .is_err(),
                "tampering spark=false on Spark routed staging must fail verify_binding"
            );
            let topo_rtx = Qwen4Fitq2Topology::new(rtx, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
            let bank_rtx = verify_program_bank(&catalog, &topo_rtx, &manifest, Request::Auto, SparkReplyFormat::Bf16, &vec![188; rtx])?;
            let st_rtx = Qwen4Fitq2StagingPlan::build(&view, &catalog, &topo_rtx, None, bank_rtx.resolved_prefill, bank_rtx.tile_order)?;
            assert!(st_rtx.rtx_routed.iter().flatten().all(|(_, p)| !p.spark));
            let mut bad_rtx_flag = st_rtx.clone();
            bad_rtx_flag.rtx_routed[0][0].1.spark = true;
            assert!(
                bad_rtx_flag
                    .verify_binding(&view, &catalog, &topo_rtx, &bank_rtx)
                    .is_err(),
                "tampering spark=true on RTX routed staging must fail verify_binding"
            );
        }

        // Missing Option-C `fitq2_routed_layout` in a Spark manifest MUST fail closed!
        let bad_bank = tempfile::tempdir()?;
        let bad_manifest = install_fitq2_program_bank(
            bad_bank.path(),
            [4, FITQ_Q4K6],
            true,
            true,
            4,
            true,
        )?;
        let pkg = crate::families::qwen4::fitq2::package_name([4, FITQ_Q4K6]);
        let target_manifest = bad_bank
            .path()
            .join("exl3")
            .join(&pkg)
            .join("tp8-rank7/m2752/v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&target_manifest)?)?;
        doc.as_object_mut().unwrap().remove("fitq2_routed_layout");
        std::fs::write(&target_manifest, serde_json::to_vec(&doc)?)?;
        let bad_opts = PlanOptions {
            placement: cuteafd_loader_plan::plan::ExpertPlacement::Sparks { ranks: 8 },
            layout: Some(make_layout_options(vec![96 << 30], 128 << 30, Some(bad_manifest))),
            spark_budget_bytes: Some(128 << 30),
            inventory_host_memory: Some((256 << 30, 128 << 30)),
            ..Default::default()
        };
        let bad_report = input.plan(&bad_opts)?;
        assert!(
            !bad_report.fits && !bad_report.executable(),
            "missing fitq2_routed_layout must fail closed"
        );
        assert!(
            bad_report.hints.iter().any(|h| h.what.contains("fitq2_routed_layout")),
            "expected explicit fitq2_routed_layout hint, got {:?}",
            bad_report.hints
        );
        Ok(())
    }

    /// Review `#3796` NIT B + `#1076` R2 agreement regression test:
    /// Explicitly proves that Qwen4's `Qwen4Fitq2Topology::spark_partition` contiguous EP
    /// expert assignment (`group = expert / (E / routed_ep)`: EP0 owns `0..128`, EP1 owns
    /// `128..256`) agrees identically with:
    /// 1. `#1076` R2's `plan_routed_layer_staging_ep(..., world=4, rank=rank%4, ep_groups=2, ep_rank=rank/4, spark=true)`
    /// 2. Wave 43's `cuteafd-loader-plan` `ep_routed_per_rank` (`Inventory.routed_ep == 2`,
    ///    `Inventory.routed_per_rank[layer]`) — including on ASYMMETRIC mixed-code layers
    ///    where EP0 (`0..128`) is all `fq6` and EP1 (`128..256`) is all `fq4` (and vice versa),
    ///    where an interleaved `expert % 2` partition would strictly disagree with `ep_routed_per_rank`!
    #[test]
    fn ep2_tp4_contiguous_expert_assignment_agrees_across_spark_partition_loader_plan_and_1076_ep_staging(
    ) -> Result<()> {
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            [4, FITQ_Q4K6],
            true,
            true,
            4,
            true,
        )?;

        for (label, ep0_code, ep1_code, widest_ep) in [
            ("EP0=fq6 (widest), EP1=fq4", FITQ_Q4K6, 4usize, 0usize),
            ("EP0=fq4, EP1=fq6 (widest)", 4usize, FITQ_Q4K6, 1usize),
        ] {
            let snap_dir = tempfile::tempdir()?;
            let mut spec = Qwen4Fitq2FixtureSpec::for_pair([ep0_code, ep1_code]);
            spec.routed_codes_by_contiguous_ep_half = true;
            write_qwen4_fitq2_snapshot(snap_dir.path(), &spec)?;

            let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open(&view)?;
            let topo8 = Qwen4Fitq2Topology::new(1, 8, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
            let bank8 = verify_program_bank(
                &catalog,
                &topo8,
                &manifest,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188],
            )?;
            let st8 = Qwen4Fitq2StagingPlan::build(
                &view,
                &catalog,
                &topo8,
                None,
                bank8.resolved_prefill,
                bank8.tile_order,
            )?;

            // 1. Verify `spark_partition` == `group = expert / (E / routed_ep)` and exact
            //    byte-for-byte agreement with `#1076` R2 `plan_routed_layer_staging_ep` on layer 0.
            let layer0_prefix = "model.language_model.layers.0.mlp";
            for rank in 0..8usize {
                let part = topo8.spark_partition(&catalog.geometry, rank)?;
                let expected_ep = rank / 4;
                let expected_tp = rank % 4;
                let experts_per_ep = catalog.geometry.experts / 2;
                assert_eq!((part.ep_world, part.tp_world), (2, 4), "{label} rank {rank}");
                assert_eq!((part.ep_rank, part.tp_rank), (expected_ep, expected_tp), "{label} rank {rank}");
                assert_eq!(part.expert_count, experts_per_ep, "{label} rank {rank}");
                assert_eq!(part.expert_start, expected_ep * experts_per_ep, "{label} rank {rank}");
                for global_expert in 0..catalog.geometry.experts {
                    let belongs = (part.expert_start..part.expert_start + part.expert_count)
                        .contains(&global_expert);
                    assert_eq!(
                        belongs,
                        global_expert / experts_per_ep == expected_ep,
                        "{label} rank {rank} expert {global_expert}"
                    );
                }

                let via_1076_ep = plan_routed_layer_staging_ep(
                    &view,
                    layer0_prefix,
                    4,
                    expected_tp,
                    2,
                    expected_ep,
                    true,
                    false,
                    bank8.tile_order,
                )?;
                let via_qwen4 = &st8.spark_routed[rank][0].1;
                assert!(via_qwen4.spark && via_1076_ep.spark);
                assert_eq!(
                    via_qwen4, &via_1076_ep,
                    "{label}: Qwen4Fitq2StagingPlan rank {rank} must equal #1076 plan_routed_layer_staging_ep"
                );
                // Confirm exact global expert IDs referenced by projections match `group = e / 128`.
                let expected_range = expected_ep * experts_per_ep..(expected_ep + 1) * experts_per_ep;
                let mut seen_globals = BTreeSet::new();
                for proj in &via_qwen4.projections {
                    let tail = proj
                        .record_name
                        .strip_prefix(&format!("{layer0_prefix}.experts."))
                        .expect("layer0 expert prefix");
                    let g: usize = tail.split_once('.').unwrap().0.parse().unwrap();
                    assert!(
                        expected_range.contains(&g),
                        "{label}: rank {rank} referenced global expert {g} outside {expected_range:?}"
                    );
                    seen_globals.insert(g);
                }
                assert_eq!(seen_globals.len(), experts_per_ep);
            }

            // Confirm EP0 and EP1 genuinely have distinct tile sizes (proving asymmetry is live).
            let ep0_l0_mat = &st8.spark_routed[0][0].1.matrix_bytes;
            let ep1_l0_mat = &st8.spark_routed[4][0].1.matrix_bytes;
            assert_ne!(
                ep0_l0_mat.tiles, ep1_l0_mat.tiles,
                "{label}: asymmetric EP0 vs EP1 fixture must have distinct tile bytes"
            );

            // 2. Confirm Wave 43 `cuteafd-loader-plan` `Inventory` (`ep_routed_per_rank`) prices
            //    the EXACT widest contiguous EP group (matching `spark_partition` + `plan_routed_layer_staging_ep`)!
            let input = PlanInput::open_with_families(snap_dir.path(), crate::FAMILIES)?;
            let options = PlanOptions {
                layout: Some(make_layout_options(
                    vec![96 << 30],
                    128 << 30,
                    Some(manifest.clone()),
                )),
                spark_budget_bytes: Some(128 << 30),
                inventory_host_memory: Some((256 << 30, 128 << 30)),
                ..Default::default()
            };
            let report8 = input.plan_spark_count(&options, 8, Some(8))?;
            assert!(report8.fits && report8.executable(), "{label}: hints={:?}", report8.hints);
            let inv8 = report8.fitq2.as_ref().unwrap();
            assert_eq!((inv8.routed_ep, inv8.routed_tp), (2, 4), "{label}");
            let expected_widest = &st8.spark_routed[widest_ep * 4][0].1.matrix_bytes;
            assert_eq!(
                &inv8.routed_per_rank[layer0_prefix], expected_widest,
                "{label}: loader-plan ep_routed_per_rank must match widest contiguous EP group \
                 from spark_partition + plan_routed_layer_staging_ep (never interleaved expert % 2)"
            );
            assert_eq!(
                inv8.per_rank_routed_bytes()?,
                st8.spark_accounting[widest_ep * 4].routed_matrix_bytes.total()?,
                "{label}: Inventory::per_rank_routed_bytes must match widest EP rank total"
            );
        }
        Ok(())
    }

    /// Review #3813 Finding 2: live post-program-load free VRAM samples must cap/refuse busy
    /// RTX (and Spark) ranks honestly WITHOUT double-charging already-resident startup bytes
    /// on an idle GPU, across both 1x RTX and 2x RTX topologies (and under GPU_MEMORY_CAP).
    #[test]
    fn solve_fitq2_memory_layout_with_live_samples_enforces_free_vram_without_double_charging()
    -> Result<()> {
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
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;

        let total = 96u64 << 30;
        let (ctx_bytes, code_bytes) = fitq2_rtx_modeled_startup_bytes(total, 1, 0);
        let startup_resident = ctx_bytes + code_bytes;
        assert!(ctx_bytes > 0 && code_bytes > 0);

        // --- 1. Single RTX (all 40 layers local) ---
        let topo1 = Qwen4Fitq2Topology::new(1, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let bank1 = verify_program_bank(
            &catalog,
            &topo1,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
        )?;
        let table1 = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo1,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging1 = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo1,
            None,
            bank1.resolved_prefill,
            bank1.tile_order,
        )?;
        let mut layout1 = make_layout_options(vec![total], 128 << 30, Some(manifest.clone()));
        layout1.context_tokens = 32_768;

        // Baseline clean offline layout.
        let (offline_mem, offline_fits, offline_hints) = solve_fitq2_memory_layout(
            &catalog,
            &topo1,
            &bank1,
            &table1,
            &staging1,
            &layout1,
            &manifest,
            None,
        )?;
        assert!(offline_fits, "baseline 96 GiB 1x RTX must fit: {offline_hints:?}");
        let offline_used = offline_mem.devices[0].used_bytes();
        let offline_kv = offline_mem.pool_tokens;
        let offline_non_kv = offline_used
            - offline_mem.devices[0]
                .items
                .iter()
                .find(|i| i.group == "GQA KV record pool")
                .unwrap()
                .bytes;

        // (b) Idle GPU (`free == total - startup_resident`): startup bytes are NOT double-charged!
        for sample in [
            Fitq2LiveRtxSample::with_startup_measurements(
                total - startup_resident,
                total,
                0,
                code_bytes,
            ),
            // Partially loaded modules (`code_bytes / 2` resident + `code_bytes / 2` pending):
            // total startup charge still equals `startup_resident` without double-charging.
            Fitq2LiveRtxSample::with_startup_measurements(
                total - ctx_bytes - (code_bytes / 2),
                total,
                0,
                code_bytes / 2,
            ),
            // Zero modules loaded yet (`loaded_module_bytes == 0`): full `code_bytes` charged as pending.
            Fitq2LiveRtxSample::with_startup_measurements(
                total - ctx_bytes,
                total,
                0,
                0,
            ),
        ] {
            let (idle_mem, idle_fits, idle_hints) = solve_fitq2_memory_layout_with_live(
                &catalog,
                &topo1,
                &bank1,
                &table1,
                &staging1,
                &layout1,
                &manifest,
                None,
                Fitq2LiveSamples {
                    rtx: Some(&[sample]),
                    spark: None,
                },
            )?;
            assert!(idle_fits, "idle live GPU must fit: {idle_hints:?}");
            assert_eq!(
                idle_mem.pool_tokens, offline_kv,
                "idle live GPU must not shrink KV pool by double-charging startup bytes"
            );
            assert_eq!(
                idle_mem.devices[0].used_bytes(),
                offline_used,
                "idle live GPU total used bytes must match clean offline budget"
            );
            assert!(
                idle_mem.devices[0]
                    .items
                    .iter()
                    .all(|i| !i.group.eq_ignore_ascii_case("other")),
                "live layout must emit zero 'other' bytes"
            );
        }

        // (a) Busy GPU: another CUDA process consumes VRAM so live free < needed fixed + KV.
        // Case a1: external process leaves just enough room for weights/workspaces minus 2 GiB -> refused!
        let external_too_big = total.saturating_sub(offline_non_kv).saturating_add(2 << 30);
        let busy_free = total - startup_resident - external_too_big;
        let (_busy_mem, busy_fits, busy_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo1,
            &bank1,
            &table1,
            &staging1,
            &layout1,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    busy_free,
                    total,
                    0,
                    code_bytes,
                )]),
                spark: None,
            },
        )?;
        assert!(
            !busy_fits,
            "busy RTX with another CUDA process occupying VRAM must be refused before mount"
        );
        assert!(
            busy_hints
                .iter()
                .any(|h| h.what.contains("RTX rank 0") && h.what.contains("pre-weight occupied VRAM")),
            "expected explicit occupied-VRAM refusal hint, got: {busy_hints:?}"
        );

        // Case a2: moderately busy GPU where weights fit and context fits, but external process
        // leaves only half of the idle KV pool's bytes so KV pool shrinks strictly below the
        // idle KV pool; and with `loaded_module_bytes = 0` on a busy GPU, unloaded
        // `code_bytes` is STILL reserved (never masked by unrelated external occupancy).
        let offline_kv_bytes = offline_used - offline_non_kv;
        let external_mod = total - offline_non_kv - (offline_kv_bytes / 2);
        let mod_busy_free = total - ctx_bytes - external_mod;
        let (mod_mem, mod_fits, mod_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo1,
            &bank1,
            &table1,
            &staging1,
            &layout1,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    mod_busy_free,
                    total,
                    0,
                    0,
                )]),
                spark: None,
            },
        )?;
        assert!(mod_fits, "moderately busy RTX should still fit reduced KV: {mod_hints:?}");
        assert!(
            mod_mem.pool_tokens < offline_kv,
            "moderately busy RTX must shrink KV pool ({}) below idle ({offline_kv})",
            mod_mem.pool_tokens
        );
        assert!(
            mod_mem.devices[0]
                .items
                .iter()
                .any(|i| i.group == "pending native code" && i.bytes == code_bytes),
            "external CUDA allocations must not mask unloaded pending native code"
        );
        assert!(mod_mem.devices[0].used_bytes() <= total);

        // Case a2b: stale earlier module-load measurement (`loaded_module_bytes - tracked_bytes`)
        // exceeds current `occupied` VRAM while `occupied < code_bytes` (e.g. another process freed
        // VRAM between inventory delta and the live sample). Clamping `module_only` to `occupied`
        // MUST keep `pending native code == code_bytes - occupied` rather than underreserving to 0.
        assert!(code_bytes >= 8, "expected positive Qwen4 code allowance");
        let stale_occupied = code_bytes / 4;
        let stale_tracked = code_bytes / 8;
        let stale_loaded_mod = code_bytes + stale_tracked;
        assert!(stale_loaded_mod - stale_tracked > stale_occupied && stale_occupied < code_bytes);
        let (stale_mem, stale_fits, stale_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo1,
            &bank1,
            &table1,
            &staging1,
            &layout1,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    total - stale_occupied,
                    total,
                    stale_tracked,
                    stale_loaded_mod,
                )]),
                spark: None,
            },
        )?;
        assert!(stale_fits, "stale-delta regression fixture must fit: {stale_hints:?}");
        let expected_pending = code_bytes - stale_occupied;
        let stale_pending = stale_mem.devices[0]
            .items
            .iter()
            .find(|i| i.group == "pending native code")
            .map(|i| i.bytes)
            .unwrap_or(0);
        assert_eq!(
            stale_pending, expected_pending,
            "clamping module_only to occupied must reserve exact remaining pending native code"
        );
        let stale_occ_item = stale_mem.devices[0]
            .items
            .iter()
            .find(|i| i.group == "pre-weight occupied VRAM")
            .map(|i| i.bytes)
            .unwrap_or(0);
        assert_eq!(stale_occ_item + stale_pending, code_bytes);

        // (a3) GPU_MEMORY_CAP combines cleanly with live occupied VRAM (`logical_cap - occupied`).
        let cap_bytes = offline_non_kv + (10 << 30);
        let cap_policy = MemoryPolicy {
            gpu_cap: Some(cap_bytes),
            ..Default::default()
        };
        let (_, cap_busy_fits, _) = cap_policy.scoped(|| {
            solve_fitq2_memory_layout_with_live(
                &catalog,
                &topo1,
                &bank1,
                &table1,
                &staging1,
                &layout1,
                &manifest,
                None,
                Fitq2LiveSamples {
                    rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                        total - startup_resident - (12 << 30),
                        total,
                        0,
                        code_bytes,
                    )]),
                    spark: None,
                },
            )
        })?;
        assert!(
            !cap_busy_fits,
            "GPU_MEMORY_CAP minus 12 GiB external process must refuse 1x RTX local layout"
        );

        // --- 2. Multi-GPU (`2x RTX`) respects per-rank live free samples ---
        let topo2 = Qwen4Fitq2Topology::new(2, 0, 40, 40, 4096, 1, 64, MountMode::DirectMount)?;
        let bank2 = verify_program_bank(
            &catalog,
            &topo2,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
        )?;
        let table2 = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo2,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging2 = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo2,
            None,
            bank2.resolved_prefill,
            bank2.tile_order,
        )?;
        let mut layout2 = make_layout_options(vec![total, total], 128 << 30, Some(manifest.clone()));
        layout2.context_tokens = 32_768;

        let (ctx2_0, code2_0) = fitq2_rtx_modeled_startup_bytes(total, 2, 0);
        let (ctx2_1, code2_1) = fitq2_rtx_modeled_startup_bytes(total, 2, 1);
        let idle_r0 = Fitq2LiveRtxSample::with_startup_measurements(
            total - ctx2_0 - code2_0,
            total,
            0,
            code2_0,
        );
        let idle_r1 = Fitq2LiveRtxSample::with_startup_measurements(
            total - ctx2_1 - code2_1,
            total,
            0,
            code2_1,
        );

        let (off2_mem, off2_fits, _) = solve_fitq2_memory_layout(
            &catalog,
            &topo2,
            &bank2,
            &table2,
            &staging2,
            &layout2,
            &manifest,
            None,
        )?;
        assert!(off2_fits);

        let (idle2_mem, idle2_fits, _) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo2,
            &bank2,
            &table2,
            &staging2,
            &layout2,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[idle_r0, idle_r1]),
                spark: None,
            },
        )?;
        assert!(idle2_fits);
        assert_eq!(idle2_mem.pool_tokens, off2_mem.pool_tokens);

        // GPU 0 idle, GPU 1 heavily busy (only 4 GiB free) -> MUST refuse naming RTX rank 1!
        let busy_r1 = Fitq2LiveRtxSample::with_startup_measurements(4 << 30, total, 0, code2_1);
        let (_, gpu1_busy_fits, gpu1_busy_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo2,
            &bank2,
            &table2,
            &staging2,
            &layout2,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[idle_r0, busy_r1]),
                spark: None,
            },
        )?;
        assert!(!gpu1_busy_fits, "2x RTX with GPU 1 busy must refuse launch");
        assert!(
            gpu1_busy_hints.iter().any(|h| h.what.contains("RTX rank 1")),
            "expected RTX rank 1 refusal hint, got: {gpu1_busy_hints:?}"
        );

        // GPU 0 idle, GPU 1 moderately busy (leaves half of rank 1's idle KV bytes) -> KV pool capped by GPU 1!
        let off2_r1_kv = off2_mem.devices[1]
            .items
            .iter()
            .find(|i| i.group == "GQA KV record pool")
            .unwrap()
            .bytes;
        let off2_r1_non_kv = off2_mem.devices[1].used_bytes() - off2_r1_kv;
        let r1_external = total - off2_r1_non_kv - (off2_r1_kv / 2);
        let tight_r1 = Fitq2LiveRtxSample::with_startup_measurements(
            total - ctx2_1 - code2_1 - r1_external,
            total,
            0,
            code2_1,
        );
        let (tight2_mem, tight2_fits, tight2_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo2,
            &bank2,
            &table2,
            &staging2,
            &layout2,
            &manifest,
            None,
            Fitq2LiveSamples {
                rtx: Some(&[idle_r0, tight_r1]),
                spark: None,
            },
        )?;
        assert!(tight2_fits, "moderately busy GPU 1 should fit with smaller KV pool: {tight2_hints:?}");
        assert!(tight2_mem.pool_tokens < off2_mem.pool_tokens);
        assert!(tight2_mem.devices[1].used_bytes() <= total);

        // --- 3. Live Spark samples (1x RTX + 2 Sparks): idle has zero double-charge, busy refuses ---
        let topo_sp = Qwen4Fitq2Topology::new(1, 2, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
        let bank_sp = verify_program_bank(
            &catalog,
            &topo_sp,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
        )?;
        let table_sp = Qwen4Fitq2MemoryTable::build(
            &catalog,
            &topo_sp,
            None,
            Request::Auto,
            Some(&manifest),
            SparkReplyFormat::Bf16,
        )?;
        let staging_sp = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo_sp,
            None,
            bank_sp.resolved_prefill,
            bank_sp.tile_order,
        )?;
        let spark_total = 128u64 << 30;
        let layout_sp = make_layout_options(vec![total], spark_total, Some(manifest.clone()));
        let (off_sp, off_sp_fits, _) = solve_fitq2_memory_layout(
            &catalog,
            &topo_sp,
            &bank_sp,
            &table_sp,
            &staging_sp,
            &layout_sp,
            &manifest,
            Some(spark_total),
        )?;
        assert!(off_sp_fits);
        let sp_proc = table_sp.spark_ranks[0].process_resident_bytes;
        let idle_sp = [
            Fitq2LiveSparkSample {
                free_bytes: spark_total - sp_proc,
                total_bytes: spark_total,
            },
            Fitq2LiveSparkSample {
                free_bytes: spark_total - sp_proc,
                total_bytes: spark_total,
            },
        ];
        let (live_sp, live_sp_fits, _) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo_sp,
            &bank_sp,
            &table_sp,
            &staging_sp,
            &layout_sp,
            &manifest,
            Some(spark_total),
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    total - startup_resident,
                    total,
                    0,
                    code_bytes,
                )]),
                spark: Some(&idle_sp),
            },
        )?;
        assert!(live_sp_fits);
        assert_eq!(live_sp.devices[1].used_bytes(), off_sp.devices[1].used_bytes());
        assert_eq!(live_sp.devices[2].used_bytes(), off_sp.devices[2].used_bytes());

        // Spark rank 1 busy (only 4 GiB free) -> MUST refuse!
        let busy_sp = [
            idle_sp[0],
            Fitq2LiveSparkSample {
                free_bytes: 4 << 30,
                total_bytes: spark_total,
            },
        ];
        let (_, busy_sp_fits, busy_sp_hints) = solve_fitq2_memory_layout_with_live(
            &catalog,
            &topo_sp,
            &bank_sp,
            &table_sp,
            &staging_sp,
            &layout_sp,
            &manifest,
            Some(spark_total),
            Fitq2LiveSamples {
                rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                    total - startup_resident,
                    total,
                    0,
                    code_bytes,
                )]),
                spark: Some(&busy_sp),
            },
        )?;
        assert!(!busy_sp_fits, "busy Spark rank 1 must refuse launch");
        assert!(
            busy_sp_hints.iter().any(|h| h.what.contains("Spark rank 1")),
            "expected Spark rank 1 refusal hint, got: {busy_sp_hints:?}"
        );

        // --- 4. Invalid live samples fail closed with Err ---
        assert!(
            solve_fitq2_memory_layout_with_live(
                &catalog,
                &topo1,
                &bank1,
                &table1,
                &staging1,
                &layout1,
                &manifest,
                None,
                Fitq2LiveSamples {
                    rtx: Some(&[Fitq2LiveRtxSample::with_startup_measurements(
                        total + 1,
                        total,
                        0,
                        0,
                    )]),
                    spark: None,
                },
            )
            .is_err(),
            "free_bytes > total_bytes must fail closed"
        );
        assert!(
            solve_fitq2_memory_layout_with_live(
                &catalog,
                &topo2,
                &bank2,
                &table2,
                &staging2,
                &layout2,
                &manifest,
                None,
                Fitq2LiveSamples {
                    rtx: Some(&[idle_r0]),
                    spark: None,
                },
            )
            .is_err(),
            "mismatched RTX live sample count must fail closed"
        );
        Ok(())
    }

    #[test]
    fn fitq2_deployment_spec_coordinator_only_bank_and_auto_spark_fallback() -> Result<()> {
        use cuteafd_loader_plan::plan::deployment::{DeploymentOptions, DeploymentSpec};

        let snap_dir = tempfile::tempdir()?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;

        // Build a separated SM120-only coordinator bank (only rtx-tp1/rtx-tp2; zero tp*-rank*).
        let bank_dir = tempfile::tempdir()?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let pkg = super::super::package_name(QWEN4_FITQ2_3BPW_PAIR);
        let pkg_root = bank_dir.path().join("exl3").join(&pkg);
        for entry in std::fs::read_dir(&pkg_root)? {
            let entry = entry?;
            let name = entry.file_name();
            if name.to_string_lossy().starts_with("tp") {
                std::fs::remove_dir_all(entry.path())?;
            }
        }
        for world in [1usize, 2, 4, 8] {
            assert!(!super::super::pkg_root_has_spark_layouts(&pkg_root, world)?);
        }

        static FAMILIES: [&dyn Family; 1] = [&crate::plan::families::qwen4_moe::QWEN4_MOE];
        let input = PlanInput::open_with_families(snap_dir.path(), &FAMILIES)?;
        let base_layout = make_layout_options(vec![96 << 30], 128 << 30, Some(manifest.clone()));
        let base_opts = PlanOptions {
            spark_budget_bytes: Some(128 << 30),
            inventory_host_memory: Some((256 << 30, 192 << 30)),
            layout: Some(base_layout),
            ..Default::default()
        };

        // 1. 1x RTX (0 Sparks) + 1x RTX + 2 Sparks + 1x RTX + 4 Sparks all build valid DeploymentSpecs.
        for (sparks, expected_unit, expected_waves, expected_span) in [
            (0usize, 4096u64, 1u64, 4096u64),
            (2, 2752, 3, 8256),
            (4, 2752, 3, 8256),
        ] {
            let report = input.plan_spark_count(&base_opts, 6, Some(sparks))?;
            assert!(report.fits && report.placement_supported && report.executable(), "sparks={sparks}: {:?}", report.hints);
            assert_eq!(report.max_image_tokens, Some(1024));
            assert_eq!(report.encoder_plan_hash.len(), 64);
            assert!(report.encoder_plan_hash.bytes().all(|b| b.is_ascii_hexdigit()));
            let deploy_opts = DeploymentOptions {
                rtx_gpus: 1,
                speculator: "off".into(),
                ..Default::default()
            };
            let deploy = DeploymentSpec::from_report(&report, &deploy_opts)?;
            assert_eq!(deploy.family, "qwen4_moe");
            assert_eq!(deploy.prefill_unit_rows, expected_unit);
            assert_eq!(deploy.prefill_waves, expected_waves);
            assert_eq!(deploy.prefill_span_rows, expected_span);
            assert_eq!(deploy.prefill_reserve_rows, RESERVE_ROWS);
            assert!(deploy.prefill_reserve_rows <= RESERVE_ROWS);
            // Round-trip: feeding `deploy.prefill_reserve_rows` back into both `prefill_shape`
            // and the planner must validate and yield the identical prefill shape.
            let roundtrip_shape = prefill_shape(
                sparks,
                crate::plan::families::qwen4_moe::prefill_limits(sparks == 0),
                PrefillOverrides {
                    reserve_rows: Some(deploy.prefill_reserve_rows),
                    ..Default::default()
                },
            )?;
            assert_eq!(
                (
                    roundtrip_shape.unit_rows,
                    roundtrip_shape.waves,
                    roundtrip_shape.span_rows,
                ),
                (expected_unit, expected_waves, expected_span),
                "sparks={sparks} prefill_shape round-trip mismatch"
            );
            let mut roundtrip_opts = base_opts.clone();
            roundtrip_opts.layout.as_mut().unwrap().prefill_reserve_rows =
                Some(deploy.prefill_reserve_rows);
            let roundtrip_report = input.plan_spark_count(&roundtrip_opts, 6, Some(sparks))?;
            assert!(
                roundtrip_report.fits
                    && roundtrip_report.placement_supported
                    && roundtrip_report.executable(),
                "sparks={sparks} planner round-trip failed: {:?}",
                roundtrip_report.hints
            );
            let roundtrip_deploy = DeploymentSpec::from_report(&roundtrip_report, &deploy_opts)?;
            assert_eq!(
                (
                    roundtrip_deploy.prefill_unit_rows,
                    roundtrip_deploy.prefill_waves,
                    roundtrip_deploy.prefill_span_rows,
                    roundtrip_deploy.prefill_reserve_rows,
                ),
                (expected_unit, expected_waves, expected_span, RESERVE_ROWS)
            );
            assert_eq!(deploy.spark_expert_world, sparks);
            assert_eq!(deploy.spark_roles.len(), sparks);
            if sparks == 0 {
                assert!(deploy.artifact_requirements.spark_packages.is_empty());
            } else {
                assert_eq!(deploy.spark_roles[0].layers.len(), 40);
                let expected_layouts: Vec<String> =
                    (0..sparks).map(|r| format!("tp{sparks}-rank{r}/m1")).collect();
                assert_eq!(
                    deploy.artifact_requirements.spark_packages.get(&format!("exl3/{pkg}")),
                    Some(&expected_layouts)
                );
            }
        }

        // 1b. Explicit fitted reserves stay distinct from `prefill_span_rows` and round-trip cleanly:
        //     - 2 Sparks with reserve=6080 -> 3 x 2048 = 6144 span, reserve=6080 (<= 8192).
        //     - 0 Sparks with reserve=4096 -> 1 x 2048 = 2048 span, reserve=4096 (<= 8192).
        for (sparks, explicit_reserve, want_unit, want_waves, want_span) in [
            (2usize, 6080u64, 2048u64, 3u64, 6144u64),
            (0usize, 4096u64, 2048u64, 1u64, 2048u64),
        ] {
            let mut explicit_opts = base_opts.clone();
            explicit_opts.layout.as_mut().unwrap().prefill_reserve_rows = Some(explicit_reserve);
            let report = input.plan_spark_count(&explicit_opts, 6, Some(sparks))?;
            assert!(
                report.fits && report.placement_supported && report.executable(),
                "sparks={sparks} reserve={explicit_reserve}: {:?}",
                report.hints
            );
            let deploy_opts = DeploymentOptions {
                rtx_gpus: 1,
                speculator: "off".into(),
                ..Default::default()
            };
            let deploy = DeploymentSpec::from_report(&report, &deploy_opts)?;
            assert_eq!(
                (
                    deploy.prefill_unit_rows,
                    deploy.prefill_waves,
                    deploy.prefill_span_rows,
                    deploy.prefill_reserve_rows,
                ),
                (want_unit, want_waves, want_span, explicit_reserve)
            );
            let rt_shape = prefill_shape(
                sparks,
                crate::plan::families::qwen4_moe::prefill_limits(sparks == 0),
                PrefillOverrides {
                    reserve_rows: Some(deploy.prefill_reserve_rows),
                    ..Default::default()
                },
            )?;
            assert_eq!(
                (rt_shape.unit_rows, rt_shape.waves, rt_shape.span_rows),
                (want_unit, want_waves, want_span)
            );
        }

        // 1c. Layout-omitted staging plan also reports `RESERVE_ROWS` (8192) separately from 8256 span.
        let mut no_layout_opts = base_opts.clone();
        no_layout_opts.layout = None;
        let no_layout_report = input.plan_spark_count(&no_layout_opts, 6, Some(2))?;
        assert_eq!(no_layout_report.prefill_span_rows, Some(8256));
        assert_eq!(no_layout_report.prefill_reserve_rows, Some(RESERVE_ROWS));

        // 2. Auto Spark selection with --available-sparks 6 skips non-dividing 6 & 5 and lands on 4 Sparks!
        let auto = input.plan_spark_count(&base_opts, 6, None)?;
        assert_eq!(auto.spark_ranks, 4);
        assert!(auto.fits && auto.placement_supported && auto.executable(), "{:?}", auto.hints);
        assert!(auto.spark_count_warning.is_some());

        // 3. Explicit non-dividing Spark counts (3 and 6) fail closed.
        for bad in [3usize, 6] {
            assert!(
                input.plan_spark_count(&base_opts, 6, Some(bad)).is_err(),
                "explicit --sparks {bad} must fail closed"
            );
        }

        // 4. World-scoped Spark layout scan: leftover broken `tp2-rank0` (without `tp2-rank1`)
        //    alongside valid `rtx-tp1` does NOT block a 4-Spark remote deployment, while
        //    a 2-Spark plan still fails closed on the incomplete local TP2 bank.
        std::fs::create_dir_all(pkg_root.join("tp2-rank0"))?;
        assert!(super::super::pkg_root_has_spark_layouts(&pkg_root, 2)?);
        assert!(!super::super::pkg_root_has_spark_layouts(&pkg_root, 4)?);
        assert!(!super::super::pkg_root_has_spark_layouts(&pkg_root, 8)?);
        let remote_4 = input.plan_spark_count(&base_opts, 6, Some(4))?;
        assert!(
            remote_4.fits && remote_4.placement_supported && remote_4.executable(),
            "leftover tp2-rank0 must not block 4-Spark remote plan: {:?}",
            remote_4.hints
        );
        let broken_2 = input.plan_spark_count(&base_opts, 6, Some(2))?;
        assert!(
            !broken_2.fits && !broken_2.placement_supported,
            "incomplete local tp2-rank0 must fail closed for 2-Spark plan"
        );
        std::fs::remove_dir_all(pkg_root.join("tp2-rank0"))?;

        // 5. `pkg_root_has_spark_layouts` propagates I/O errors (missing dir, non-dir, and
        //    non-listable chmod 0111 dir) instead of silently downgrading to census-only.
        assert!(super::super::pkg_root_has_spark_layouts(&pkg_root.join("does-not-exist"), 4).is_err());
        let file_path = bank_dir.path().join("not-a-dir");
        std::fs::write(&file_path, b"x")?;
        assert!(super::super::pkg_root_has_spark_layouts(&file_path, 4).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            struct ModeGuard {
                path: std::path::PathBuf,
                mode: u32,
            }
            impl Drop for ModeGuard {
                fn drop(&mut self) {
                    let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(self.mode));
                }
            }
            let orig_mode = std::fs::metadata(&pkg_root)?.permissions().mode();
            // Searchable (execute-only) but non-listable: `rtx-tp1` is still reachable by direct
            // path, so silently swallowing `read_dir` EACCES would bypass Spark verification!
            let _guard = ModeGuard {
                path: pkg_root.clone(),
                mode: orig_mode,
            };
            std::fs::set_permissions(&pkg_root, std::fs::Permissions::from_mode(0o111))?;
            if std::fs::read_dir(&pkg_root).is_err() {
                assert!(
                    super::super::pkg_root_has_spark_layouts(&pkg_root, 4).is_err(),
                    "non-listable pkg_root must propagate EACCES instead of returning Ok(false)"
                );
                let refused = input.plan_spark_count(&base_opts, 6, Some(4))?;
                assert!(
                    !refused.fits && !refused.placement_supported,
                    "non-listable pkg_root must fail verification closed"
                );
            }
        }

        // 6. Coordinator-only bank still fails closed if coordinator rtx-tp1 manifest is missing!
        std::fs::remove_file(pkg_root.join("rtx-tp1/m2752/v41_exl3.json"))?;
        let broken = input.plan_spark_count(&base_opts, 6, Some(2))?;
        assert!(!broken.fits && !broken.placement_supported);
        Ok(())
    }
}
