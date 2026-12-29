//! Native FITQ 2.0 inventory and executable staging planner seam.
//! Physical part names are opaque and cannot be classified as HF module suffixes.
//! Families stay fail-closed (inventory-only) until they explicitly opt into
//! executable native FITQ 2.0 staging via [`super::family::Family::fitq2_executable_plan`].
pub mod catalog;
pub mod layout;

use super::{
    spec::Component, ComponentPlan, Family, Hint, Owner, PlanInput, PlanOptions, PlanReport, Rejection, RuntimeStatus, Status,
};
use anyhow::{ensure, Context};
use cuteafd_core::memory_layout::MemoryLayout;
use cuteafd_loader_io::formats::{
    exl3_contract::{mtp, routed},
    fitq2::{check_slice, slots::code_kind, Kind, Manifest, Record},
};
pub use cuteafd_loader_placement::formats::fitq2::{
    DenseProjectionStaging, ExpertTileOrder, ResidentAccounting, RoutedLayerStaging,
};
use cuteafd_loader_placement::{
    formats::fitq2::{
        fitq2_layer_codes, fitq2_routed_programs_of, local_routed_slice, routed_record_halves,
        routed_slices, DenseSlice, MatrixBytes,
    },
    placement::AttentionPlacement,
    plan::{
        checkpoint::{
            header_policy::{detect_header_family, HeaderFamily},
            CheckpointView,
        },
        fitq_prefill::Request,
    },
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

pub(super) const UNAVAILABLE_HINT: &str = "Native FITQ 2.0 weight staging is unavailable in this build";

/// Log when a dense INT8 decode 2-way pair stack program is absent and falls back to individual
/// matrix INT8 decode programs (fires during both `cuteafd plan` and server startup).
pub fn log_dense_stack_fallback(family: &str, gpu: usize, detail: &str) {
    tracing::info!(
        target: "cuteafd::dense_stack",
        family,
        gpu,
        detail,
        "dense INT8 decode pair stack program unavailable; using individual matrix programs"
    );
}

/// Layout on one participating device for each dense projection.
pub type DenseSlices = BTreeMap<String, DenseSlice>;

/// Stored tensor bytes, excluding file headers and alignment pads. Input
/// bitsets can be shared across routed and dense groups, so count them in
/// their own bucket. The routed code list is ordered by effective width.
///
/// `routed_ep` and `routed_tp` record the EP×TP sharding geometry across the
/// routed expert world (`routed_world = routed_ep * routed_tp`). Each entry in
/// `routed_per_rank` holds the active per-rank `MatrixBytes` for one routed
/// layer (TP-sliced by `routed_tp` and scoped to one EP group of
/// `experts / routed_ep` experts; on asymmetric mixed-code layers across EP
/// groups, the widest EP group's exact `MatrixBytes`). For uneven contiguous
/// TP, rank zero is the widest. Admission prices each physical rank separately.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Inventory {
    pub exact_bytes: u64,
    pub dense_bytes: u64,
    pub routed_bytes: u64,
    pub input_sign_bytes: u64,
    pub inactive_bytes: u64,
    pub stored_bytes: u64,
    pub routed_tp: usize,
    pub routed_ep: usize,
    pub routed_per_rank: BTreeMap<String, MatrixBytes>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dense_slices: Option<DenseSlices>,
    pub routed_codes: BTreeMap<String, Vec<usize>>,
    /// Routed expert tile storage order once a family opts into executable native staging.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert_tile_order: Option<ExpertTileOrder>,
    /// Exact resident weight accounting (`other_bytes == 0`) for an executable native plan.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resident_accounting: Option<ResidentAccounting>,
}

impl Inventory {
    /// Total active routed matrix bytes on one participating rank across all
    /// routed layers (already accounting for both `routed_tp` and `routed_ep`,
    /// excluding arena alignment, decoder tables, and workspaces).
    pub fn per_rank_routed_bytes(&self) -> anyhow::Result<u64> {
        let mut total = 0u64;
        for slice in self.routed_per_rank.values() {
            total = total
                .checked_add(slice.total()?)
                .context("FITQ per-rank routed bytes overflow")?;
        }
        Ok(total)
    }
}

/// Inputs supplied to [`super::family::Family::fitq2_executable_plan`].
pub struct Fitq2PlanContext<'a> {
    pub input: &'a PlanInput,
    pub view: &'a CheckpointView,
    pub options: &'a PlanOptions,
    pub inventory: &'a Inventory,
    pub rtx_gpus: usize,
    pub attention_placement: AttentionPlacement,
}

/// Typed error indicating that a candidate Spark count cannot evenly partition
/// a FITQ 2.0 checkpoint's active routed experts (e.g. `I=512` across 3 or 6
/// Sparks), as opposed to a malformed checkpoint or invalid family override.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub(crate) struct InfeasibleFitq2SparkWorld(pub String);

/// Typed error of a package whose routed codes no program decodes together.
#[derive(Debug, thiserror::Error)]
#[error("no routed program decodes every expert of this package")]
struct UnsupportedRoutedCodes;

/// Deployment metadata populated by an executable native FITQ 2.0 plan so
/// `PlanReport` and `DeploymentSpec::build` observe the exact resolved prefill
/// shape, onboarding cut, routed contract, model geometry, and media encoder placement.
#[derive(Clone, Debug, Default)]
pub struct ExecutableDeployment {
    pub prefill_unit_rows: Option<u64>,
    pub prefill_waves: Option<u64>,
    pub prefill_span_rows: Option<u64>,
    pub prefill_reserve_rows: Option<u64>,
    pub prefill_transports: Option<u64>,
    pub onboard_layers: Option<usize>,
    pub solved_spark_expert_layers: Option<Vec<u32>>,
    pub experts: Option<super::ExpertContract>,
    pub spec: Option<super::spec::ModelSpec>,
    pub speculator: Option<&'static str>,
    pub encoder: Option<super::encoder::EncoderPlacement>,
    /// `EXL3_DECODE` as this plan resolved it.
    pub exl3_decode: Option<cuteafd_loader_placement::plan::fitq_decode::Decision>,
}

/// Executable native FITQ 2.0 staging and memory admission plan returned by an opting-in family.
#[derive(Clone, Debug)]
pub struct ExecutablePlan {
    pub runtime: RuntimeStatus,
    pub accounting: ResidentAccounting,
    pub expert_tile_order: ExpertTileOrder,
    pub memory_layout: Option<MemoryLayout>,
    pub host_ledger: Option<cuteafd_core::memory_layout::HostLayout>,
    pub unqualified_work_warnings: Vec<cuteafd_core::unqualified_work::UnqualifiedWorkWarning>,
    pub placement_supported: bool,
    pub fits: bool,
    pub hints: Vec<Hint>,
    pub deployment: ExecutableDeployment,
}

/// The name of a code by its program marker, as packages spell it.
pub fn code_name(marker: u32) -> String {
    match marker {
        8 => "plain8".into(),
        _ => code_kind(marker as usize).map_or_else(|| format!("code {marker}"), str::to_owned),
    }
}

/// A tensor that has no program, and the part of the model it belongs to.
pub struct Refused<'a> {
    pub component: Component,
    pub tensor: &'a str,
    pub reason: &'a str,
}

/// A package by component, for [`Family::fitq2_components`]. `component` names the part a record belongs to; `unused`
/// says which parts this build never reads.
pub fn components<'a>(
    manifest: &Manifest,
    component: impl Fn(&str, &Record) -> anyhow::Result<Component>,
    unused: impl Fn(Component) -> bool,
    refused: impl IntoIterator<Item = Refused<'a>>,
) -> anyhow::Result<Vec<ComponentPlan>> {
    const SHOWN: usize = 3;
    let mut out = BTreeMap::<Component, ComponentPlan>::new();
    let mut signs = BTreeSet::new();
    for (name, record) in manifest.records.iter().filter(|(_, record)| record.kind != Kind::Signs) {
        let component = component(name, record)?;
        let plan = out.entry(component).or_insert_with(|| ComponentPlan {
            component,
            owner: match component {
                Component::MappedTable => Owner::HostMapped,
                Component::RoutedExpert => Owner::SparkSliced,
                _ => Owner::Rtx,
            },
            tensors: 0, bytes: 0, formats: BTreeMap::new(), rejected: 0, rejections: Vec::new(),
            status: if unused(component) { Status::Unused } else { Status::Planned },
        });
        let mut add = |record: &Record| {
            plan.tensors += record.parts.len();
            plan.bytes += record.parts.values().map(|part| part.byte_length).sum::<u64>();
        };
        add(record);
        let format = match &record.kind {
            Kind::Linear { marker, sign_in }
            | Kind::InputRotated { marker, sign_in }
            | Kind::Decoded { marker, sign_in, .. }
            | Kind::NativeVisionFq6 { marker, sign_in, .. } => {
                if signs.insert(sign_in) { add(&manifest.records[sign_in]); }
                format!("FITQ {}", code_name(*marker))
            }
            Kind::Plain8Rot64 { sign_in } => {
                if signs.insert(sign_in) { add(&manifest.records[sign_in]); }
                "FITQ plain8 (rot_out=64)".into()
            }
            Kind::Int8Row => "int8row".into(),
            Kind::PackedRow { marker, .. } => format!("packedrow ({})", code_name(*marker)),
            Kind::Unused => {
                plan.status = Status::Unused;
                "FITQ (not used)".into()
            }
            Kind::Exact | Kind::Signs => format!("{:?}", record.parts["data"].dtype).to_uppercase(),
        };
        *plan.formats.entry(format).or_default() += 1;
    }
    for Refused { component, tensor, reason } in refused {
        let plan = out.get_mut(&component).context("a refused tensor without a component")?;
        plan.status = Status::MissingKernel;
        plan.rejected += 1;
        if plan.rejections.len() < SHOWN {
            plan.rejections.push(Rejection { tensor: tensor.to_owned(), reason: reason.to_owned() });
        }
    }
    Ok(out.into_values().collect())
}

fn add_bytes(total: &mut u64, n: u64) -> anyhow::Result<()> {
    *total = total
        .checked_add(n)
        .context("FITQ per-rank routed byte count overflow")?;
    Ok(())
}

fn accumulate_matrix_bytes(dst: &mut MatrixBytes, src: &MatrixBytes) -> anyhow::Result<()> {
    add_bytes(&mut dst.tiles, src.tiles)?;
    add_bytes(&mut dst.row_scales, src.row_scales)?;
    add_bytes(&mut dst.input_signs, src.input_signs)?;
    add_bytes(&mut dst.output_signs, src.output_signs)
}

fn ep_routed_per_rank(
    manifest: &Manifest,
    layers: usize,
    routed_tp: usize,
    tp_rank: Option<usize>,
    routed_ep: usize,
    sparks: usize,
    rtx: usize,
    family_gated: Option<bool>,
    all_routed_slices: &BTreeMap<String, MatrixBytes>,
) -> anyhow::Result<BTreeMap<String, MatrixBytes>> {
    ensure!(routed_ep > 1, "ep_routed_per_rank expects routed_ep > 1");
    let mut by_layer: BTreeMap<String, BTreeMap<usize, MatrixBytes>> = BTreeMap::new();
    for (name, r) in &manifest.records {
        if !matches!(r.kind, Kind::Linear { .. }) || mtp(name, layers) || !routed(name) {
            continue;
        }
        let (layer, tail) = name
            .split_once(".experts.")
            .with_context(|| format!("{name}: missing FITQ expert layer"))?;
        let (expert_str, proj_raw) = tail
            .split_once('.')
            .with_context(|| format!("{name}: missing FITQ projection"))?;
        let expert: usize = expert_str.parse().with_context(|| {
            format!("{name}: invalid FITQ routed expert index {expert_str:?}")
        })?;
        let proj = proj_raw.strip_suffix(".weight").unwrap_or(proj_raw);
        let slice = local_routed_slice(manifest, layer, expert_str, proj, r, routed_tp, tp_rank, family_gated)
            .with_context(|| name.clone())?;
        accumulate_matrix_bytes(
            by_layer
                .entry(layer.to_owned())
                .or_default()
                .entry(expert)
                .or_default(),
            &slice,
        )?;
    }

    ensure!(
        by_layer.len() == all_routed_slices.len()
            && by_layer.keys().eq(all_routed_slices.keys()),
        "FITQ routed layer mismatch between manifest and routed_slices"
    );

    let mut per_rank = BTreeMap::new();
    for (layer, by_expert) in by_layer {
        let experts = by_expert.len();
        ensure!(experts > 0, "{layer}: no active FITQ routed experts");
        ensure!(
            by_expert.keys().copied().eq(0..experts),
            "{layer}: FITQ routed experts must be contiguous 0..{experts} for \
             EP{routed_ep}xTP{routed_tp}"
        );
        ensure!(
            experts % routed_ep == 0,
            "{layer}: FITQ routed expert count {experts} is not divisible by \
             routed_ep {routed_ep} (sparks={sparks}, rtx={rtx}, routed_tp={routed_tp})"
        );
        let experts_per_ep = experts / routed_ep;
        let mut ep_groups = vec![MatrixBytes::default(); routed_ep];
        for (expert, expert_bytes) in by_expert {
            let ep_rank = expert / experts_per_ep;
            accumulate_matrix_bytes(&mut ep_groups[ep_rank], &expert_bytes)?;
        }

        // Cross-check exact conservation across all EP groups against `routed_slices`.
        let mut conserved = MatrixBytes::default();
        for group in &ep_groups {
            accumulate_matrix_bytes(&mut conserved, group)?;
        }
        let expected_all = &all_routed_slices[&layer];
        ensure!(
            &conserved == expected_all,
            "{layer}: EP-partitioned routed bytes ({conserved:?}) differ from \
             routed_slices total ({expected_all:?})"
        );

        // On homogeneous or balanced layers every EP group has identical `MatrixBytes`
        // (`expected_all / routed_ep`). On asymmetric mixed-code layers, report the
        // widest EP group so no participating rank is ever under-priced.
        let mut widest = ep_groups[0].clone();
        let mut widest_total = widest.total()?;
        for group in ep_groups.into_iter().skip(1) {
            let group_total = group.total()?;
            if group_total > widest_total {
                widest = group;
                widest_total = group_total;
            }
        }
        per_rank.insert(layer, widest);
    }

    Ok(per_rank)
}

fn check_spark_routed_divisibility(
    manifest: &Manifest,
    layers: usize,
    sparks: usize,
    routed_tp: usize,
    routed_ep: usize,
    family_gated: Option<bool>,
) -> anyhow::Result<Option<String>> {
    let mut experts_per_layer: BTreeMap<String, BTreeSet<usize>> = BTreeMap::new();
    let mut first_infeasible: Option<String> = None;
    for (name, r) in &manifest.records {
        if !matches!(r.kind, Kind::Linear { .. }) || mtp(name, layers) || !routed(name) {
            continue;
        }
        let [n, k] = r.shape.as_slice() else {
            anyhow::bail!("{name}: expected routed matrix");
        };
        // Validate unsplit checkpoint geometry on every record before ever classifying
        // a topology split as infeasible, so a later malformed record always reports the
        // checkpoint defect instead of masking it behind an uneven split.
        check_slice(*n, *k).with_context(|| name.clone())?;
        let (layer, tail) = name
            .split_once(".experts.")
            .with_context(|| format!("{name}: missing FITQ expert layer"))?;
        let (expert_str, proj_raw) = tail
            .split_once('.')
            .with_context(|| format!("{name}: missing FITQ projection"))?;
        let expert: usize = expert_str.parse().with_context(|| {
            format!("{name}: invalid FITQ routed expert index {expert_str:?}")
        })?;
        let proj = proj_raw.strip_suffix(".weight").unwrap_or(proj_raw);
        let down = match proj {
            "down_proj" | "down" | "w2" => true,
            "gate_proj" | "up_proj" | "gate_up_proj" | "gate" | "up" | "gate_up" | "w1" | "w3" => {
                false
            }
            _ => anyhow::bail!("{name}: unknown routed projection {proj}"),
        };
        let halves = routed_record_halves(manifest, layer, expert_str, proj, &r.shape, family_gated)
            .with_context(|| name.clone())?;
        if let Some(summary) = manifest.ragged_layer(layer) {
            let n_e = summary.expert_blocks(expert).with_context(|| {
                format!("{name}: missing ragged block count for expert {expert}")
            })?;
            let full_inter = summary.full_intermediate();
            if full_inter % routed_tp != 0 {
                first_infeasible.get_or_insert_with(|| {
                    format!(
                        "{name}: uneven ragged full_intermediate split for {sparks} Sparks (I={full_inter}, routed_tp={routed_tp})"
                    )
                });
            } else {
                let local_inter = full_inter / routed_tp;
                if local_inter == 0 || local_inter % 128 != 0 {
                    first_infeasible.get_or_insert_with(|| {
                        format!(
                            "{name}: Spark count {sparks} splits ragged full_intermediate={full_inter} into {local_inter} (must be a positive multiple of 128)"
                        )
                    });
                } else if n_e < routed_tp {
                    first_infeasible.get_or_insert_with(|| {
                        format!(
                            "{name}: ragged expert {expert} has only {n_e} block(s) across routed_tp={routed_tp} for {sparks} Sparks (zero-block rank slice unsupported; see #1615)"
                        )
                    });
                }
            }
        } else {
            let divisor = routed_tp
                .checked_mul(halves)
                .context("invalid FITQ routed_tp")?;
            if down {
                if *k % routed_tp != 0 {
                    first_infeasible.get_or_insert_with(|| {
                        format!(
                            "{name}: uneven routed K split for {sparks} Sparks (K={k}, routed_tp={routed_tp})"
                        )
                    });
                } else {
                    let local_k = *k / routed_tp;
                    if local_k == 0 || local_k % 128 != 0 {
                        first_infeasible.get_or_insert_with(|| {
                            format!(
                                "{name}: Spark count {sparks} splits K={k} into {local_k} (must be a positive multiple of 128)"
                            )
                        });
                    }
                }
            } else if *n % divisor != 0 {
                first_infeasible.get_or_insert_with(|| {
                    format!(
                        "{name}: uneven routed N split for {sparks} Sparks (N={n}, divisor={divisor})"
                    )
                });
            } else {
                let local_n = *n / divisor;
                if local_n == 0 || local_n % 128 != 0 {
                    first_infeasible.get_or_insert_with(|| {
                        format!(
                            "{name}: Spark count {sparks} splits N={n} into {local_n} (must be a positive multiple of 128)"
                        )
                    });
                }
            }
        }
        experts_per_layer
            .entry(layer.to_owned())
            .or_default()
            .insert(expert);
    }
    if routed_ep > 1 {
        for (layer, experts) in experts_per_layer {
            if !experts.is_empty() {
                ensure!(
                    experts.iter().copied().eq(0..experts.len()),
                    "{layer}: FITQ routed experts must be contiguous 0..{} for \
                     EP{routed_ep}xTP{routed_tp}",
                    experts.len()
                );
                if experts.len() % routed_ep != 0 {
                    first_infeasible.get_or_insert_with(|| {
                        format!(
                            "{layer}: FITQ routed expert count {} is not divisible by routed_ep {routed_ep} for {sparks} Sparks",
                            experts.len()
                        )
                    });
                }
            }
        }
    }
    Ok(first_infeasible)
}

fn inventory(
    view: &CheckpointView,
    options: &PlanOptions,
    family: Option<&dyn Family>,
) -> anyhow::Result<Inventory> {
    let manifest = view.fitq2().context("missing native FITQ inventory")?;
    let sparks = options.placement.spark_ranks();
    let prefill = options
        .layout
        .as_ref()
        .map_or(options.fitq_prefill, |layout| layout.fitq_prefill);
    // Auto can use A16 if the checkpoint requests another A8 block.
    let rtx = options
        .layout
        .as_ref()
        .map_or(1, |layout| layout.rtx_bytes.len());
    ensure!(
        matches!(rtx, 1 | 2),
        "FITQ expects one or two local RTX devices"
    );
    let routed_world = if sparks == 0 { rtx } else { sparks };
    let routed_tp = family.map_or(routed_world, |family| family.fitq2_routed_tp(sparks, rtx));
    ensure!(
        routed_tp > 0,
        "invalid FITQ routed_tp 0 for sparks={sparks}, rtx={rtx}: must be positive"
    );
    ensure!(
        routed_tp <= routed_world,
        "invalid FITQ routed_tp {routed_tp} for sparks={sparks}, rtx={rtx}: \
         exceeds routed world {routed_world}"
    );
    ensure!(
        routed_world % routed_tp == 0,
        "invalid FITQ routed_tp {routed_tp} for sparks={sparks}, rtx={rtx}: \
         must divide routed world {routed_world}"
    );
    let routed_ep = routed_world / routed_tp;
    let count = cuteafd_loader_placement::formats::fitq2::layers(view)?;
    let uneven = routed_ep == 1 && family.is_some_and(|f| f.fitq2_uneven_tp());
    let family_gated =
        detect_header_family(&view.config()?).map(HeaderFamily::routed_experts_are_gated);
    if sparks > 0 && !uneven {
        if let Some(infeasible) = check_spark_routed_divisibility(
            manifest,
            count,
            sparks,
            routed_tp,
            routed_ep,
            family_gated,
        )? {
            // Validate full checkpoint integrity independently of the Spark world split
            // (including dense core codes, gate/up code+sign matching, fused halves,
            // packed stream parts, and per-layer tiers) before returning a topology error.
            let _ = routed_slices(view, 1, true, prefill == Request::Int8)?;
            return Err(anyhow::Error::new(InfeasibleFitq2SparkWorld(infeasible)));
        }
    }
    // First, so that a package no routed program decodes is refused by the name the family gives it.
    let codes = fitq2_layer_codes(view)?;
    if !codes.is_empty() {
        fitq2_routed_programs_of(&codes, family_gated.unwrap_or(true)).context(UnsupportedRoutedCodes)?;
    }
    let ragged_asymmetric = routed_tp > 1
        && manifest
            .ragged
            .as_ref()
            .is_some_and(cuteafd_loader_io::formats::fitq2::RaggedExpertIntermediate::has_ragged_layers);
    let (routed_layers, routed_per_rank) = if ragged_asymmetric {
        let mut layers_map = BTreeMap::new();
        let mut widest_per_layer: BTreeMap<String, MatrixBytes> = BTreeMap::new();
        for tp_rank in 0..routed_tp {
            let (l, rank_slices) = cuteafd_loader_placement::formats::fitq2::routed_rank_slices(
                view,
                routed_tp,
                tp_rank,
                sparks != 0,
                prefill == Request::Int8,
            )?;
            let rank_per = if routed_ep == 1 {
                rank_slices
            } else {
                ep_routed_per_rank(
                    manifest,
                    count,
                    routed_tp,
                    Some(tp_rank),
                    routed_ep,
                    sparks,
                    rtx,
                    family_gated,
                    &rank_slices,
                )?
            };
            if tp_rank == 0 {
                layers_map = l;
                widest_per_layer = rank_per;
            } else {
                for (layer, mb) in rank_per {
                    let cur = widest_per_layer.entry(layer).or_default();
                    if mb.total()? > cur.total()? {
                        *cur = mb;
                    }
                }
            }
        }
        (layers_map, widest_per_layer)
    } else {
        let (routed_layers, all_routed_slices) = if uneven {
            cuteafd_loader_placement::formats::fitq2::routed_rank_slices(
                view, routed_tp, 0, sparks != 0, prefill == Request::Int8)?
        } else {
            routed_slices(view, routed_tp, sparks != 0, prefill == Request::Int8)?
        };
        let routed_per_rank = if routed_ep == 1 {
            all_routed_slices
        } else {
            ep_routed_per_rank(
                manifest,
                count,
                routed_tp,
                None,
                routed_ep,
                sparks,
                rtx,
                family_gated,
                &all_routed_slices,
            )?
        };
        (routed_layers, routed_per_rank)
    };
    let mut inventory = Inventory {
        routed_tp,
        routed_ep,
        routed_per_rank,
        routed_codes: routed_layers
            .into_iter()
            .map(|(name, layer)| (name, layer.codes))
            .collect(),
        ..Default::default()
    };
    let active_signs = manifest
        .records
        .iter()
        .filter_map(|(name, r)| match &r.kind {
            Kind::Linear { sign_in, .. }
            | Kind::InputRotated { sign_in, .. }
            | Kind::Decoded { sign_in, .. }
            | Kind::NativeVisionFq6 { sign_in, .. }
            | Kind::Plain8Rot64 { sign_in }
                if !mtp(name, count) => Some(sign_in),
            _ => None,
        })
        .collect::<BTreeSet<_>>();
    for (name, r) in &manifest.records {
        let bucket = match r.kind {
            Kind::Signs if active_signs.contains(name) => &mut inventory.input_sign_bytes,
            Kind::Signs => &mut inventory.inactive_bytes,
            _ if mtp(name, count) => &mut inventory.inactive_bytes,
            Kind::Exact => &mut inventory.exact_bytes,
            Kind::Linear { .. } if routed(name) => &mut inventory.routed_bytes,
            Kind::Linear { .. }
            | Kind::InputRotated { .. }
            | Kind::Decoded { .. }
            | Kind::NativeVisionFq6 { .. }
            | Kind::Plain8Rot64 { .. }
            | Kind::Int8Row
            | Kind::PackedRow { .. } => &mut inventory.dense_bytes,
            Kind::Unused => &mut inventory.inactive_bytes,
        };
        for part in r.parts.values() {
            inventory.stored_bytes = inventory
                .stored_bytes
                .checked_add(part.byte_length)
                .context("FITQ stored bytes overflow")?;
            *bucket += part.byte_length;
        }
    }
    ensure!(
        inventory.stored_bytes > inventory.inactive_bytes,
        "no active FITQ tensors"
    );
    Ok(inventory)
}

pub(super) fn inspect(
    report: &mut PlanReport,
    view: &CheckpointView,
    options: &PlanOptions,
    family: Option<&dyn Family>,
) -> anyhow::Result<()> {
    report.quantization = Some("FITQ 2.0".into());
    report.runtime = Some(RuntimeStatus::Planned);
    report.placement_supported = false;
    report.fits = false;
    // For routed codes without a program the family names the tensor or layer; the inventory only knows the codes.
    let expert = report.components.iter().filter(|part| part.component == super::spec::Component::RoutedExpert)
        .flat_map(|part| &part.rejections).next();
    let inventory = inventory(view, options, family).map_err(|error| match expert {
        Some(first) if error.is::<UnsupportedRoutedCodes>() => error.context(format!("{}: {}", first.tensor, first.reason)),
        _ => error,
    })?;
    report.fitq2 = Some(inventory);
    report.hints.push(Hint {
        what: UNAVAILABLE_HINT.into(),
        how: "Serving requires native dense and routed loaders. Matrix slices exclude arena alignment, decoder tables and workspaces.".into(),
    });
    Ok(())
}

pub(super) fn apply_executable(
    report: &mut PlanReport,
    executable: ExecutablePlan,
) -> anyhow::Result<()> {
    executable.accounting.validate()?;
    if executable.fits {
        let layout = executable.memory_layout.as_ref().context(
            "FITQ 2.0 executable plan claims fits=true without a solved memory_layout",
        )?;
        ensure!(
            !layout.devices.is_empty(),
            "FITQ 2.0 executable plan claims fits=true with an empty memory_layout"
        );
        ensure!(
            layout
                .devices
                .iter()
                .all(|device| device.used_bytes() <= device.capacity_bytes),
            "FITQ 2.0 executable plan claims fits=true while exceeding device capacity"
        );
    }
    report.hints.retain(|h| h.what != UNAVAILABLE_HINT);
    report.runtime = Some(executable.runtime);
    report.placement_supported = executable.placement_supported;
    report.fits = executable.fits;
    report.memory_layout = executable.memory_layout;
    if let Some(host) = executable.host_ledger {
        report.host_budget_bytes = host.host_budget_bytes;
        report.host_ledger = Some(host);
    }
    report.unqualified_work_warnings.extend(executable.unqualified_work_warnings);
    report.hints.extend(executable.hints);
    let ExecutableDeployment {
        prefill_unit_rows,
        prefill_waves,
        prefill_span_rows,
        prefill_reserve_rows,
        prefill_transports,
        onboard_layers,
        solved_spark_expert_layers,
        experts,
        spec,
        speculator,
        encoder,
        exl3_decode,
    } = executable.deployment;
    if let Some(reserve) = prefill_reserve_rows {
        use cuteafd_loader_placement::serving_capacity::prefill_waves::{RESERVE_ROWS, ROW_PAGE};
        ensure!(
            reserve > 0 && reserve <= RESERVE_ROWS && reserve % ROW_PAGE == 0,
            "FITQ 2.0 executable deployment prefill_reserve_rows ({reserve}) must be a positive {ROW_PAGE}-row multiple <= {RESERVE_ROWS}"
        );
    }
    report.prefill_unit_rows = prefill_unit_rows;
    report.prefill_waves = prefill_waves;
    report.prefill_span_rows = prefill_span_rows;
    report.prefill_reserve_rows = prefill_reserve_rows;
    report.prefill_transports = prefill_transports;
    report.onboard_layers = onboard_layers;
    report.solved_spark_expert_layers = solved_spark_expert_layers;
    report.experts = experts;
    report.spec = spec;
    if let Some(speculator) = speculator {
        report.speculator = Some(speculator);
    }
    report.encoder = encoder;
    report.exl3_decode = exl3_decode;
    let inventory = report
        .fitq2
        .as_mut()
        .context("missing FITQ 2.0 inventory on executable apply")?;
    inventory.expert_tile_order = Some(executable.expert_tile_order);
    inventory.resident_accounting = Some(executable.accounting);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::{
        family::{ConfigError, Family, FamilyModel},
        spec::{Component, ModelSpec, TensorRole},
        PlanOptions,
    };
    use cuteafd_core::memory_layout::{Basis, Category, DeviceKind, DeviceLayout, Item};
    use cuteafd_loader_io::formats::fitq2::fixture::{
        generate_custom_checkpoint, FixtureLinearSpec,
    };
    use cuteafd_loader_placement::{
        formats::{
            fitq2::{
                plan_dense_staging, plan_exact_staging, plan_routed_staging, resident_accounting,
            },
            trellis_core::CoreSplit,
        },
        plan::checkpoint::Checkpoint,
    };

    /// #1053 ticket (a): Inventory prices the real writer's 3-code package per layer (run 2's
    /// fq1p25 + fq1p75 + fq2, a low pair and a flat low layer); the executor refuses the 3-code layer at bind.
    #[test]
    fn inventory_prices_the_writer_three_code_package() -> anyhow::Result<()> {
        use cuteafd_loader_io::formats::exl3_storage::{tile_bytes, FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2};
        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::formats::fitq2_writer_fixture::materialize_fitq2_writer_3code(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        for (sparks, world) in [(0, 1), (2, 2)] {
            let options = PlanOptions {
                placement: crate::plan::ExpertPlacement::from_spark_ranks(sparks),
                ..Default::default()
            };
            let inventory = inventory(&view, &options, None)?;
            assert_eq!((inventory.routed_tp, inventory.routed_ep), (world, 1));
            assert_eq!(inventory.routed_codes["model.layers.0.mlp"], [FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2]);
            assert_eq!(inventory.routed_codes["model.layers.1.mlp"], [FITQ_FQ1P25, FITQ_FQ2]);
            assert_eq!(inventory.routed_codes["model.layers.2.mlp"], [FITQ_FQ1P25]);
            // 256 / world tiles per rank of a 256 x 256 matrix; layer 0 FC1 codes fq1p25/fq1p75/fq2/fq2,
            // FC2 fq1p25/fq1p75/fq2/fq1p75.
            let tiles = |fc1: &[usize], fc2: &[usize]| -> u64 {
                (256 / world * (fc1.iter().map(|&c| 2 * tile_bytes(c)).sum::<usize>()
                    + fc2.iter().map(|&c| tile_bytes(c)).sum::<usize>())) as u64
            };
            let (a, b, c) = (FITQ_FQ1P25, FITQ_FQ1P75, FITQ_FQ2);
            assert_eq!(inventory.routed_per_rank["model.layers.0.mlp"].tiles, tiles(&[a, b, c, c], &[a, b, c, b]));
            assert_eq!(inventory.routed_per_rank["model.layers.1.mlp"].tiles, tiles(&[a, c, a, c], &[a, c, a, c]));
            assert_eq!(inventory.routed_per_rank["model.layers.2.mlp"].tiles, tiles(&[a; 4], &[a; 4]));
        }
        Ok(())
    }

    /// #1157: the forms only some families take. The embedding and the head are dense weights, the head's
    /// signs are in use, and the encoded vision tower with its signs takes no memory.
    #[test]
    fn inventory_counts_every_form() -> anyhow::Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::generate_every_form;
        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        let dir = tempfile::tempdir()?;
        generate_every_form(dir.path(), serde_json::json!({"model_type":"hy_v4_flash","num_hidden_layers":1}), |_| {});
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let inventory = inventory(&view, &PlanOptions::default(), None)?;
        let embedding = 128 * 2 + 128 * 256;
        let head = 128 * 4 + 24576; // [128, 256] at 6 bits, no output signs
        let core = 128 * 4 + 128 / 8 + 24576;
        assert_eq!(inventory.dense_bytes, embedding + head + core);
        assert_eq!(inventory.input_sign_bytes, 2 * 256 / 8);
        assert_eq!(inventory.exact_bytes, 2 * (256 + 16 * 3 * 4 * 4));
        // q_proj [128, 256], fc1 [144, 128], fc2 [128, 144]: 144 signs take five words.
        let vision = (512 + 16 + 24576) + (576 + 20 + 13824) + (512 + 16 + 13824);
        assert_eq!(inventory.inactive_bytes, vision + 16 + 20 + 32);
        assert_eq!(inventory.routed_bytes, 0);
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum LayoutMode {
        UnevenInventory,
        MissingKernel,
        Solved,
        Missing,
        EmptyDevices,
        OverCapacity,
        Refused,
    }

    struct TestFitq2Family {
        opt_in: bool,
        tamper_other_bytes: bool,
        layout_mode: LayoutMode,
        tile_order: ExpertTileOrder,
    }

    impl Family for TestFitq2Family {
        fn id(&self) -> &'static str {
            "qwen4_moe"
        }
        fn detect(&self, checkpoint: &Checkpoint) -> bool {
            checkpoint.model_type() == Some("qwen4_moe")
        }
        fn runtime(&self) -> RuntimeStatus {
            if self.opt_in {
                RuntimeStatus::Serving
            } else {
                RuntimeStatus::Planned
            }
        }
        fn open(&self, _checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
            Err(ConfigError("test family only".into()))
        }
        fn classify(&self, _spec: &ModelSpec, _name: &str) -> Option<TensorRole> {
            None
        }
        fn component_hint(&self, _component: Component) -> Option<Hint> {
            None
        }
        fn fitq2_uneven_tp(&self) -> bool {
            matches!(self.layout_mode, LayoutMode::UnevenInventory)
        }
        fn fitq2_staged_layout(&self, _: &Fitq2PlanContext<'_>) -> bool {
            matches!(self.layout_mode, LayoutMode::MissingKernel)
        }
        fn fitq2_components(&self, view: &CheckpointView) -> anyhow::Result<Vec<ComponentPlan>> {
            if !matches!(self.layout_mode, LayoutMode::MissingKernel) {
                return Ok(Vec::new());
            }
            components(view.fitq2().unwrap(), |_, _| Ok(Component::RoutedExpert), |_| false,
                [Refused { component: Component::RoutedExpert, tensor: "model.layers.0.mlp.experts.0.gate_proj.weight",
                    reason: "missing gate program" }])
        }
        fn fitq2_executable_plan(
            &self,
            ctx: &Fitq2PlanContext<'_>,
        ) -> anyhow::Result<Option<ExecutablePlan>> {
            if !self.opt_in {
                return Ok(None);
            }
            let expected = BTreeMap::from([(
                "model.layers.0.self_attn.q_proj.weight".to_owned(),
                vec![256usize, 256],
            )]);
            let dense = plan_dense_staging(ctx.view, &expected, &[6, 8], 0, ctx.rtx_gpus, |_| {
                Some(CoreSplit::Whole)
            })?;
            let routed = plan_routed_staging(
                ctx.view,
                ctx.inventory.routed_tp,
                0,
                ctx.options.placement.spark_ranks() != 0,
                false,
                self.tile_order,
            )?;
            let exact = plan_exact_staging(ctx.view)?;
            let routed_refs: Vec<&RoutedLayerStaging> = routed.values().collect();
            let mut accounting = resident_accounting(&exact, &dense, &routed_refs)?;
            if self.tamper_other_bytes {
                accounting.other_bytes = 64;
            }
            let dense_resident = accounting.exact_bytes
                + accounting.dense_matrix_bytes.total()?
                + accounting.dense_arena_alignment_bytes;
            let routed_resident = accounting.total_resident_bytes - dense_resident;
            let memory_layout = match self.layout_mode {
                LayoutMode::UnevenInventory => unreachable!(),
                LayoutMode::MissingKernel => panic!("missing kernel must stop before staging"),
                LayoutMode::Missing | LayoutMode::Refused => None,
                LayoutMode::EmptyDevices => Some(MemoryLayout {
                    devices: Vec::new(),
                    pool_tokens: 0,
                    waste: Vec::new(),
                    notes: Vec::new(),
                }),
                LayoutMode::Solved | LayoutMode::OverCapacity => {
                    let cap = if matches!(self.layout_mode, LayoutMode::OverCapacity) {
                        dense_resident.saturating_sub(1)
                    } else {
                        1 << 30
                    };
                    let mut devices = vec![DeviceLayout {
                        kind: DeviceKind::Rtx,
                        index: 0,
                        capacity_bytes: cap,
                        worker_budget_bytes: 0,
                        items: vec![Item::new(
                            Category::Weights,
                            "fitq2_core",
                            "fitq2",
                            dense_resident,
                            Basis::Exact,
                        )],
                        kv_tokens: 0,
                    }];
                    let sparks = ctx.options.placement.spark_ranks();
                    if sparks == 0 {
                        devices[0].items.push(Item::new(
                            Category::Experts,
                            "fitq2_routed",
                            "fitq2",
                            routed_resident,
                            Basis::Exact,
                        ));
                    } else {
                        let spark_cap = ctx.options.spark_budget_bytes.unwrap_or(1 << 30);
                        for rank in 0..sparks {
                            devices.push(DeviceLayout {
                                kind: DeviceKind::Spark,
                                index: rank as u32,
                                capacity_bytes: spark_cap,
                                worker_budget_bytes: spark_cap,
                                items: vec![Item::new(
                                    Category::Experts,
                                    "fitq2_routed",
                                    "fitq2",
                                    routed_resident,
                                    Basis::Exact,
                                )],
                                kv_tokens: 0,
                            });
                        }
                    }
                    Some(MemoryLayout {
                        devices,
                        pool_tokens: 0,
                        waste: Vec::new(),
                        notes: Vec::new(),
                    })
                }
            };
            let refused = matches!(self.layout_mode, LayoutMode::Refused);
            Ok(Some(ExecutablePlan {
                runtime: RuntimeStatus::Serving,
                accounting,
                expert_tile_order: self.tile_order,
                host_ledger: None,
                unqualified_work_warnings: Vec::new(),
                memory_layout,
                placement_supported: !refused,
                fits: !refused,
                hints: Vec::new(),
                deployment: ExecutableDeployment::default(),
            }))
        }
    }

    fn write_fixture_with_expert_codes(
        dir: &std::path::Path,
        moe_intermediate: usize,
        expert_ids_and_codes: &[(usize, &str)],
    ) {
        let mut owned_signs: Vec<(String, usize, i64, usize)> = vec![
            ("L0.in.attn".into(), 256, 0, 0),
            ("L0.in.mlp".into(), 256, 0, 0),
        ];
        let mut linears = vec![FixtureLinearSpec {
            record_name: "model.layers.0.self_attn.q_proj.weight".into(),
            layer: 0,
            role: "proj".into(),
            shape: [256, 256],
            code: "fq6".into(),
            sign_in: "L0.in.attn".into(),
            shard: 0,
        }];
        for &(expert_id, code) in expert_ids_and_codes {
            let down_sign = format!("L0.in.e{expert_id}.down");
            owned_signs.push((down_sign.clone(), moe_intermediate, 0, 0));
            linears.push(FixtureLinearSpec {
                record_name: format!("model.layers.0.mlp.experts.{expert_id}.gate_proj.weight"),
                layer: 0,
                role: "proj".into(),
                shape: [moe_intermediate, 256],
                code: code.into(),
                sign_in: "L0.in.mlp".into(),
                shard: 0,
            });
            linears.push(FixtureLinearSpec {
                record_name: format!("model.layers.0.mlp.experts.{expert_id}.up_proj.weight"),
                layer: 0,
                role: "proj".into(),
                shape: [moe_intermediate, 256],
                code: code.into(),
                sign_in: "L0.in.mlp".into(),
                shard: 0,
            });
            linears.push(FixtureLinearSpec {
                record_name: format!("model.layers.0.mlp.experts.{expert_id}.down_proj.weight"),
                layer: 0,
                role: "proj".into(),
                shape: [256, moe_intermediate],
                code: code.into(),
                sign_in: down_sign,
                shard: 0,
            });
        }
        let signs: Vec<(&str, usize, i64, usize)> = owned_signs
            .iter()
            .map(|(n, len, layer, shard)| (n.as_str(), *len, *layer, *shard))
            .collect();
        let exacts = [("model.norm.weight", "BF16", vec![256], -1i64, "norm", 0usize)];
        generate_custom_checkpoint(dir, 1, 1, Some(Some(128)), &signs, &linears, &exacts);
    }

    fn write_fixture_with_experts(
        dir: &std::path::Path,
        moe_intermediate: usize,
        num_experts: usize,
    ) {
        let specs: Vec<(usize, &str)> = (0..num_experts).map(|e| (e, "fq6")).collect();
        write_fixture_with_expert_codes(dir, moe_intermediate, &specs);
    }

    fn write_fixture(dir: &std::path::Path) {
        write_fixture_with_experts(dir, 256, 1);
    }

    fn assert_half_matrix_bytes(half: &MatrixBytes, full: &MatrixBytes) {
        assert_eq!(half.tiles * 2, full.tiles, "tiles mismatch: {half:?} vs {full:?}");
        assert_eq!(
            half.row_scales * 2,
            full.row_scales,
            "row_scales mismatch: {half:?} vs {full:?}"
        );
        assert_eq!(
            half.input_signs * 2,
            full.input_signs,
            "input_signs mismatch: {half:?} vs {full:?}"
        );
        assert_eq!(
            half.output_signs * 2,
            full.output_signs,
            "output_signs mismatch: {half:?} vs {full:?}"
        );
    }

    struct RoutedTpOverrideFamily {
        inner: TestFitq2Family,
        routed_tp: fn(usize, usize) -> usize,
    }

    impl Family for RoutedTpOverrideFamily {
        fn id(&self) -> &'static str {
            self.inner.id()
        }
        fn detect(&self, checkpoint: &Checkpoint) -> bool {
            self.inner.detect(checkpoint)
        }
        fn runtime(&self) -> RuntimeStatus {
            self.inner.runtime()
        }
        fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
            self.inner.open(checkpoint)
        }
        fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole> {
            self.inner.classify(spec, name)
        }
        fn component_hint(&self, component: Component) -> Option<Hint> {
            self.inner.component_hint(component)
        }
        fn fitq2_routed_tp(&self, sparks: usize, rtx: usize) -> usize {
            (self.routed_tp)(sparks, rtx)
        }
        fn fitq2_executable_plan(
            &self,
            ctx: &Fitq2PlanContext<'_>,
        ) -> anyhow::Result<Option<ExecutablePlan>> {
            self.inner.fitq2_executable_plan(ctx)
        }
    }

    #[test]
    fn staged_layout_refuses_missing_kernel_before_admission() -> anyhow::Result<()> {
        static FAMILY: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::MissingKernel,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static REG: [&dyn Family; 1] = [&FAMILY];
        let dir = tempfile::tempdir()?;
        write_fixture(dir.path());
        let input = PlanInput::open_with_families(dir.path(), &REG)?;
        let report = input.plan_spark_count(&PlanOptions::default(), 2, Some(0))?;
        assert!(report.components.iter().any(|c| c.status == Status::MissingKernel));
        assert!(!report.placement_supported && !report.fits && !report.wip_launchable());
        Ok(())
    }

    #[test]
    fn default_family_stays_fail_closed_and_opt_in_family_enables_executable_plan()
    -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_fixture(dir.path());
        let options = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };

        // 1. Default non-opting-in family: inventory-only fail-closed.
        static CLOSED: TestFitq2Family = TestFitq2Family {
            opt_in: false,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static CLOSED_REG: [&dyn Family; 1] = [&CLOSED];
        let input = PlanInput::open_with_families(dir.path(), &CLOSED_REG)?;
        let report = input.plan_spark_count(&options, 2, Some(0))?;
        assert!(!report.fits && !report.placement_supported);
        assert_eq!(report.runtime, Some(RuntimeStatus::Planned));
        assert!(report.hints.iter().any(|h| h.what == UNAVAILABLE_HINT));
        let inv = report.fitq2.as_ref().unwrap();
        assert_eq!(inv.routed_ep, 1);
        assert_eq!(inv.routed_tp, 1);
        assert!(inv.resident_accounting.is_none());
        assert!(inv.expert_tile_order.is_none());
        assert!(crate::plan::render(&report).contains("native FITQ inventory only"));

        // 2. Opting-in family with N64Major + solved memory_layout: executable plan with other_bytes == 0.
        static OPEN: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::N64Major,
        };
        static OPEN_REG: [&dyn Family; 1] = [&OPEN];
        let input = PlanInput::open_with_families(dir.path(), &OPEN_REG)?;
        let report = input.plan_spark_count(&options, 2, Some(0))?;
        assert!(report.fits && report.placement_supported);
        assert!(report.memory_layout.is_some());
        assert_eq!(report.runtime, Some(RuntimeStatus::Serving));
        assert!(!report.hints.iter().any(|h| h.what == UNAVAILABLE_HINT));
        let inv = report.fitq2.as_ref().unwrap();
        assert_eq!(inv.routed_ep, 1);
        assert_eq!(inv.routed_tp, 1);
        assert_eq!(inv.expert_tile_order, Some(ExpertTileOrder::N64Major));
        let acc = inv.resident_accounting.as_ref().unwrap();
        assert_eq!(acc.other_bytes, 0);
        assert!(acc.total_resident_bytes > 0);
        assert!(crate::plan::render(&report).contains("native FITQ executable"));

        // 3. Opting-in family with nonzero other_bytes fails closed!
        static BAD: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: true,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static BAD_REG: [&dyn Family; 1] = [&BAD];
        let input = PlanInput::open_with_families(dir.path(), &BAD_REG)?;
        assert!(input
            .plan_spark_count(&options, 2, Some(0))
            .unwrap_err()
            .to_string()
            .contains("other_bytes"));
        Ok(())
    }

    #[test]
    fn executable_plan_rejects_fits_true_without_solved_memory_layout() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_fixture(dir.path());
        let options = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };

        // 1. fits=true with memory_layout=None MUST fail closed so launchable() cannot authorize.
        static NO_LAYOUT: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Missing,
            tile_order: ExpertTileOrder::N64Major,
        };
        static NO_LAYOUT_REG: [&dyn Family; 1] = [&NO_LAYOUT];
        let input = PlanInput::open_with_families(dir.path(), &NO_LAYOUT_REG)?;
        let err = input.plan_spark_count(&options, 2, Some(0)).unwrap_err();
        assert!(
            err.to_string().contains("without a solved memory_layout"),
            "unexpected error: {err:#}"
        );

        // 2. fits=true with an empty devices list MUST fail closed.
        static EMPTY_LAYOUT: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::EmptyDevices,
            tile_order: ExpertTileOrder::N64Major,
        };
        static EMPTY_LAYOUT_REG: [&dyn Family; 1] = [&EMPTY_LAYOUT];
        let input = PlanInput::open_with_families(dir.path(), &EMPTY_LAYOUT_REG)?;
        let err = input.plan_spark_count(&options, 2, Some(0)).unwrap_err();
        assert!(
            err.to_string().contains("empty memory_layout"),
            "unexpected error: {err:#}"
        );

        // 3. fits=true exceeding device capacity MUST fail closed.
        static OVER_CAP: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::OverCapacity,
            tile_order: ExpertTileOrder::N64Major,
        };
        static OVER_CAP_REG: [&dyn Family; 1] = [&OVER_CAP];
        let input = PlanInput::open_with_families(dir.path(), &OVER_CAP_REG)?;
        let err = input.plan_spark_count(&options, 2, Some(0)).unwrap_err();
        assert!(
            err.to_string().contains("exceeding device capacity"),
            "unexpected error: {err:#}"
        );
        Ok(())
    }

    #[test]
    fn uneven_fitq2_inventory_prices_the_widest_contiguous_rank_only_when_enabled() -> anyhow::Result<()> {
        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        let dir = tempfile::tempdir()?;
        write_fixture_with_expert_codes(dir.path(), 2304, &[(0, "fq2"), (1, "fq4")]);
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let options = PlanOptions {
            placement: crate::plan::ExpertPlacement::Sparks { ranks: 4 },
            fitq_prefill: Request::Exact,
            ..Default::default()
        };
        let enabled = TestFitq2Family {
            opt_in: false, tamper_other_bytes: false, layout_mode: LayoutMode::UnevenInventory,
            tile_order: ExpertTileOrder::InputMajor,
        };
        assert!(inventory(&view, &options, None).unwrap_err().is::<InfeasibleFitq2SparkWorld>());
        let got = inventory(&view, &options, Some(&enabled))?;
        assert_eq!((got.routed_tp, got.routed_ep), (4, 1));
        let (_, full) = routed_slices(&view, 1, true, false)?;
        let key = "model.layers.0.mlp";
        assert_eq!(got.routed_per_rank[key].tiles * 2304, full[key].tiles * 640);
        Ok(())
    }

    #[test]
    fn default_fitq2_routed_tp_preserves_existing_behavior() -> anyhow::Result<()> {
        static DEFAULT: TestFitq2Family = TestFitq2Family {
            opt_in: false,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        assert_eq!(DEFAULT.fitq2_routed_tp(0, 1), 1);
        assert_eq!(DEFAULT.fitq2_routed_tp(0, 2), 2);
        assert_eq!(DEFAULT.fitq2_routed_tp(1, 1), 1);
        assert_eq!(DEFAULT.fitq2_routed_tp(2, 2), 2);
        assert_eq!(DEFAULT.fitq2_routed_tp(4, 2), 4);
        assert_eq!(DEFAULT.fitq2_routed_tp(8, 2), 8);

        let dir = tempfile::tempdir()?;
        write_fixture_with_experts(dir.path(), 512, 1);
        static DEFAULT_REG: [&dyn Family; 1] = [&DEFAULT];
        let input = PlanInput::open_with_families(dir.path(), &DEFAULT_REG)?;
        let view = input.checkpoint().view.as_ref().expect("FITQ 2.0 view");

        let mut layout_2rtx = crate::plan::testing::SimulatedHost::raptor().layout();
        layout_2rtx.fitq_prefill = Request::Exact;
        let mut layout_1rtx = layout_2rtx.clone();
        layout_1rtx.rtx_bytes.truncate(1);

        for (sparks, layout, expected_tp) in [
            (0usize, layout_1rtx, 1usize),
            (0, layout_2rtx.clone(), 2),
            (1, layout_2rtx.clone(), 1),
            (2, layout_2rtx.clone(), 2),
            (4, layout_2rtx, 4),
        ] {
            let options = PlanOptions {
                placement: crate::plan::ExpertPlacement::from_spark_ranks(sparks),
                spark_budget_bytes: Some(1 << 30),
                inventory_host_memory: Some((16 << 30, 8 << 30)),
                layout: Some(layout),
                ..Default::default()
            };
            let (_, expected_slices) = routed_slices(view, expected_tp, sparks != 0, false)?;

            let mut none_report = crate::plan::empty_report(&input, &options)?;
            inspect(&mut none_report, view, &options, None)?;
            let none_inv = none_report.fitq2.as_ref().unwrap();
            assert_eq!(none_inv.routed_tp, expected_tp);
            assert_eq!(none_inv.routed_ep, 1);
            assert_eq!(none_inv.routed_per_rank, expected_slices);

            let planned = input.plan(&options)?;
            let inv = planned.fitq2.as_ref().unwrap();
            assert_eq!(inv.routed_tp, expected_tp);
            assert_eq!(inv.routed_ep, 1);
            assert_eq!(inv.routed_per_rank, expected_slices);
            let manual_sum: u64 = expected_slices
                .values()
                .map(|m| m.total().unwrap())
                .sum();
            assert_eq!(inv.per_rank_routed_bytes()?, manual_sum);
            assert!(crate::plan::render(&planned).contains(&format!(
                "FITQ routed EP1xTP{expected_tp} ({manual_sum} bytes/rank matrix slices)"
            )));
        }
        Ok(())
    }

    #[test]
    fn custom_fitq2_routed_tp_override_unblocks_ep2_tp4_on_8_sparks() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_fixture_with_experts(dir.path(), 512, 4);

        let mut layout = crate::plan::testing::SimulatedHost::raptor().layout();
        layout.fitq_prefill = Request::Exact;
        let options_8 = PlanOptions {
            placement: crate::plan::ExpertPlacement::Sparks { ranks: 8 },
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            layout: Some(layout.clone()),
            ..Default::default()
        };
        let options_4 = PlanOptions {
            placement: crate::plan::ExpertPlacement::Sparks { ranks: 4 },
            ..options_8.clone()
        };

        // 1. Default Family (`routed_tp = 8`, `width = 512 / 8 = 64`) refuses cleanly on check_slice.
        static DEFAULT_OPEN: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::N64Major,
        };
        static DEFAULT_OPEN_REG: [&dyn Family; 1] = [&DEFAULT_OPEN];
        let default_input = PlanInput::open_with_families(dir.path(), &DEFAULT_OPEN_REG)?;
        let view = default_input
            .checkpoint()
            .view
            .as_ref()
            .expect("FITQ 2.0 view");

        let mut direct_default = crate::plan::empty_report(&default_input, &options_8)?;
        let direct_err = inspect(&mut direct_default, view, &options_8, Some(&DEFAULT_OPEN))
            .expect_err("default routed_tp=8 on moe_intermediate=512 must fail check_slice");
        let direct_msg = format!("{direct_err:#}");
        assert!(
            direct_msg.contains("64") && direct_msg.contains("positive multiple of 128"),
            "unexpected check_slice error: {direct_msg}"
        );
        let plan_err = default_input
            .plan(&options_8)
            .expect_err("plan with default routed_tp=8 must fail check_slice");
        let plan_msg = format!("{plan_err:#}");
        assert!(
            plan_msg.contains("64") && plan_msg.contains("positive multiple of 128"),
            "unexpected plan error: {plan_msg}"
        );
        assert!(default_input
            .plan_spark_count(&options_8, 8, Some(8))
            .is_err());

        // Reference TP4 slice on 4 Sparks (width = 128, EP1xTP4) to compare against 8-Spark EP2xTP4.
        let baseline_tp4 = default_input.plan(&options_4)?;
        let tp4_inv = baseline_tp4.fitq2.as_ref().unwrap();
        assert_eq!(tp4_inv.routed_tp, 4);
        assert_eq!(tp4_inv.routed_ep, 1);
        let tp4_per_rank = tp4_inv.per_rank_routed_bytes()?;
        assert!(tp4_per_rank > 0);

        // 2. Custom Family overriding `fitq2_routed_tp(8, 2) -> 4` passes inspect and full plan,
        //    and prices per-rank routed bytes at exact half of 4-Spark TP4 while preserving
        //    identical cluster-wide routed bytes.
        fn ep2_tp4(sparks: usize, rtx: usize) -> usize {
            match sparks {
                0 => rtx,
                8 => 4,
                n => n,
            }
        }
        static EP2_TP4: RoutedTpOverrideFamily = RoutedTpOverrideFamily {
            inner: TestFitq2Family {
                opt_in: true,
                tamper_other_bytes: false,
                layout_mode: LayoutMode::Solved,
                tile_order: ExpertTileOrder::N64Major,
            },
            routed_tp: ep2_tp4,
        };
        static EP2_TP4_REG: [&dyn Family; 1] = [&EP2_TP4];
        assert_eq!(EP2_TP4.fitq2_routed_tp(8, 2), 4);
        assert_eq!(EP2_TP4.fitq2_routed_tp(4, 2), 4);
        assert_eq!(EP2_TP4.fitq2_routed_tp(0, 2), 2);

        let override_input = PlanInput::open_with_families(dir.path(), &EP2_TP4_REG)?;
        let override_view = override_input
            .checkpoint()
            .view
            .as_ref()
            .expect("FITQ 2.0 view");

        let mut direct_override = crate::plan::empty_report(&override_input, &options_8)?;
        inspect(&mut direct_override, override_view, &options_8, Some(&EP2_TP4))?;
        let direct_inv = direct_override.fitq2.as_ref().unwrap();
        assert_eq!(direct_inv.routed_tp, 4);
        assert_eq!(direct_inv.routed_ep, 2);
        assert_half_matrix_bytes(
            &direct_inv.routed_per_rank["model.layers.0.mlp"],
            &tp4_inv.routed_per_rank["model.layers.0.mlp"],
        );
        assert_eq!(direct_inv.per_rank_routed_bytes()? * 2, tp4_per_rank);
        assert_eq!(direct_inv.routed_bytes, tp4_inv.routed_bytes);
        assert_eq!(
            direct_inv.per_rank_routed_bytes()? * (direct_inv.routed_ep * direct_inv.routed_tp) as u64,
            tp4_per_rank * (tp4_inv.routed_ep * tp4_inv.routed_tp) as u64
        );

        let planned = override_input.plan(&options_8)?;
        assert!(planned.fits && planned.placement_supported);
        assert_eq!(planned.runtime, Some(RuntimeStatus::Serving));
        let inv = planned.fitq2.as_ref().unwrap();
        assert_eq!(inv.routed_tp, 4);
        assert_eq!(inv.routed_ep, 2);
        assert_half_matrix_bytes(
            &inv.routed_per_rank["model.layers.0.mlp"],
            &tp4_inv.routed_per_rank["model.layers.0.mlp"],
        );
        let ep2_per_rank = inv.per_rank_routed_bytes()?;
        assert_eq!(ep2_per_rank * 2, tp4_per_rank);
        assert_eq!(inv.routed_bytes, tp4_inv.routed_bytes);
        assert_eq!(ep2_per_rank * 8, tp4_per_rank * 4);
        assert_eq!(inv.resident_accounting.as_ref().unwrap().other_bytes, 0);
        let json = serde_json::to_value(&planned)?;
        assert_eq!(json["fitq2"]["routed_tp"], 4);
        assert_eq!(json["fitq2"]["routed_ep"], 2);
        assert!(crate::plan::render(&baseline_tp4).contains(&format!(
            "FITQ routed EP1xTP4 ({tp4_per_rank} bytes/rank matrix slices)"
        )));
        assert!(crate::plan::render(&planned).contains(&format!(
            "FITQ routed EP2xTP4 ({ep2_per_rank} bytes/rank matrix slices)"
        )));
        let spark_devices = planned
            .memory_layout
            .as_ref()
            .unwrap()
            .devices
            .iter()
            .filter(|d| d.kind == DeviceKind::Spark)
            .count();
        assert_eq!(spark_devices, 8);

        let spark_count_planned = override_input.plan_spark_count(&options_8, 8, Some(8))?;
        assert!(spark_count_planned.fits && spark_count_planned.placement_supported);
        let sc_inv = spark_count_planned.fitq2.as_ref().unwrap();
        assert_eq!(sc_inv.routed_tp, 4);
        assert_eq!(sc_inv.routed_ep, 2);
        assert_eq!(sc_inv.per_rank_routed_bytes()?, ep2_per_rank);
        Ok(())
    }

    #[test]
    fn invalid_fitq2_routed_tp_overrides_fail_closed() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_fixture_with_experts(dir.path(), 512, 2);

        let mut layout_2rtx = crate::plan::testing::SimulatedHost::raptor().layout();
        layout_2rtx.fitq_prefill = Request::Exact;
        let mut layout_1rtx = layout_2rtx.clone();
        layout_1rtx.rtx_bytes.truncate(1);

        let make_options = |sparks: usize, layout: crate::plan::layout::LayoutOptions| PlanOptions {
            placement: crate::plan::ExpertPlacement::from_spark_ranks(sparks),
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            layout: Some(layout),
            ..Default::default()
        };

        fn ret_zero(_: usize, _: usize) -> usize { 0 }
        fn ret_three(_: usize, _: usize) -> usize { 3 }
        fn ret_sixteen(_: usize, _: usize) -> usize { 16 }
        fn ret_two(_: usize, _: usize) -> usize { 2 }
        fn ret_four(_: usize, _: usize) -> usize { 4 }
        fn ret_one(_: usize, _: usize) -> usize { 1 }

        const BASE_INNER: TestFitq2Family = TestFitq2Family {
            opt_in: false,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static ZERO: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_zero };
        static NON_DIVISOR: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_three };
        static TOO_LARGE_SPARK: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_sixteen };
        static TOO_LARGE_RTX1: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_two };
        static TOO_LARGE_RTX2: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_four };
        static LOCAL_EP2_TP1: RoutedTpOverrideFamily = RoutedTpOverrideFamily { inner: BASE_INNER, routed_tp: ret_one };

        static ZERO_REG: [&dyn Family; 1] = [&ZERO];
        static NON_DIVISOR_REG: [&dyn Family; 1] = [&NON_DIVISOR];
        static TOO_LARGE_SPARK_REG: [&dyn Family; 1] = [&TOO_LARGE_SPARK];
        static TOO_LARGE_RTX1_REG: [&dyn Family; 1] = [&TOO_LARGE_RTX1];
        static TOO_LARGE_RTX2_REG: [&dyn Family; 1] = [&TOO_LARGE_RTX2];
        static LOCAL_EP2_TP1_REG: [&dyn Family; 1] = [&LOCAL_EP2_TP1];

        let cases: &[(&'static [&'static dyn Family], usize, crate::plan::layout::LayoutOptions, &str)] = &[
            (&ZERO_REG, 8, layout_2rtx.clone(), "must be positive"),
            (&ZERO_REG, 0, layout_2rtx.clone(), "must be positive"),
            (&NON_DIVISOR_REG, 8, layout_2rtx.clone(), "must divide routed world 8"),
            (&TOO_LARGE_SPARK_REG, 8, layout_2rtx.clone(), "exceeds routed world 8"),
            (&TOO_LARGE_RTX1_REG, 0, layout_1rtx.clone(), "exceeds routed world 1"),
            (&TOO_LARGE_RTX2_REG, 0, layout_2rtx.clone(), "exceeds routed world 2"),
        ];
        for (reg, sparks, layout, expected_substr) in cases {
            let input = PlanInput::open_with_families(dir.path(), reg)?;
            let view = input.checkpoint().view.as_ref().expect("FITQ 2.0 view");
            let options = make_options(*sparks, layout.clone());

            let mut report = crate::plan::empty_report(&input, &options)?;
            let err = inspect(&mut report, view, &options, Some(reg[0]))
                .expect_err("invalid routed_tp override must fail inspect");
            assert!(
                err.to_string().contains(expected_substr),
                "sparks={sparks}: expected `{expected_substr}` in `{err:#}`"
            );

            let plan_err = input
                .plan(&options)
                .expect_err("invalid routed_tp override must fail plan");
            assert!(
                plan_err.to_string().contains(expected_substr),
                "sparks={sparks}: expected `{expected_substr}` in `{plan_err:#}`"
            );
        }

        // Valid divisor on local 2xRTX (`sparks=0, rtx=2, routed_tp=1` -> EP2xTP1) succeeds cleanly
        // and holds exact half the per-rank routed bytes of 1xRTX (`routed_tp=1, routed_ep=1`).
        let local_input = PlanInput::open_with_families(dir.path(), &LOCAL_EP2_TP1_REG)?;
        let single_rtx_report = local_input.plan(&make_options(0, layout_1rtx))?;
        let single_inv = single_rtx_report.fitq2.as_ref().unwrap();
        assert_eq!((single_inv.routed_ep, single_inv.routed_tp), (1, 1));

        let local_report = local_input.plan(&make_options(0, layout_2rtx))?;
        let local_inv = local_report.fitq2.as_ref().unwrap();
        assert_eq!((local_inv.routed_ep, local_inv.routed_tp), (2, 1));
        assert_half_matrix_bytes(
            &local_inv.routed_per_rank["model.layers.0.mlp"],
            &single_inv.routed_per_rank["model.layers.0.mlp"],
        );
        assert_eq!(
            local_inv.per_rank_routed_bytes()? * 2,
            single_inv.per_rank_routed_bytes()?
        );
        assert_eq!(local_inv.routed_bytes, single_inv.routed_bytes);
        Ok(())
    }

    #[test]
    fn ep_indivisible_or_noncontiguous_experts_fail_closed() -> anyhow::Result<()> {
        fn ep2_tp4(sparks: usize, rtx: usize) -> usize {
            match sparks {
                0 => 1.min(rtx),
                8 => 4,
                n => n,
            }
        }
        fn ep4_tp2(sparks: usize, rtx: usize) -> usize {
            match sparks {
                0 => rtx,
                8 => 2,
                n => n,
            }
        }
        const BASE_INNER: TestFitq2Family = TestFitq2Family {
            opt_in: false,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static EP2_TP4: RoutedTpOverrideFamily = RoutedTpOverrideFamily {
            inner: BASE_INNER,
            routed_tp: ep2_tp4,
        };
        static EP4_TP2: RoutedTpOverrideFamily = RoutedTpOverrideFamily {
            inner: BASE_INNER,
            routed_tp: ep4_tp2,
        };
        static EP2_TP4_REG: [&dyn Family; 1] = [&EP2_TP4];
        static EP4_TP2_REG: [&dyn Family; 1] = [&EP4_TP2];

        let mut layout = crate::plan::testing::SimulatedHost::raptor().layout();
        layout.fitq_prefill = Request::Exact;
        let make_options = |sparks: usize| PlanOptions {
            placement: crate::plan::ExpertPlacement::from_spark_ranks(sparks),
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            layout: Some(layout.clone()),
            ..Default::default()
        };

        // 1. Odd expert counts (1 and 3) fail closed under EP2 (both 8-Spark EP2xTP4 and 2xRTX EP2xTP1),
        //    and 2 experts fail closed under 8-Spark EP4xTP2.
        for (num_experts, reg, sparks, expected_ep) in [
            (1usize, &EP2_TP4_REG as &'static [&'static dyn Family], 8usize, 2usize),
            (3, &EP2_TP4_REG, 8, 2),
            (3, &EP2_TP4_REG, 0, 2),
            (2, &EP4_TP2_REG, 8, 4),
        ] {
            let dir = tempfile::tempdir()?;
            write_fixture_with_experts(dir.path(), 512, num_experts);
            let input = PlanInput::open_with_families(dir.path(), reg)?;
            let view = input.checkpoint().view.as_ref().expect("FITQ 2.0 view");
            let options = make_options(sparks);

            let mut report = crate::plan::empty_report(&input, &options)?;
            let inspect_err = inspect(&mut report, view, &options, Some(reg[0]))
                .expect_err("indivisible expert count must fail inspect");
            let inspect_msg = format!("{inspect_err:#}");
            assert!(
                inspect_msg.contains(&format!("expert count {num_experts}"))
                    && inspect_msg.contains(&format!("not divisible by routed_ep {expected_ep}")),
                "unexpected inspect error: {inspect_msg}"
            );

            let plan_err = input
                .plan(&options)
                .expect_err("indivisible expert count must fail plan");
            let plan_msg = format!("{plan_err:#}");
            assert!(
                plan_msg.contains(&format!("expert count {num_experts}"))
                    && plan_msg.contains(&format!("not divisible by routed_ep {expected_ep}")),
                "unexpected plan error: {plan_msg}"
            );
        }

        // 2. Odd expert count (3) still succeeds cleanly whenever routed_ep == 1 (4 Sparks TP4).
        let odd_dir = tempfile::tempdir()?;
        write_fixture_with_experts(odd_dir.path(), 512, 3);
        let odd_input = PlanInput::open_with_families(odd_dir.path(), &EP2_TP4_REG)?;
        let tp4_report = odd_input.plan(&make_options(4))?;
        let tp4_inv = tp4_report.fitq2.as_ref().unwrap();
        assert_eq!((tp4_inv.routed_ep, tp4_inv.routed_tp), (1, 4));
        assert!(tp4_inv.per_rank_routed_bytes()? > 0);

        // 3. Non-contiguous expert indices (e.g. {0, 2}) fail closed under routed_ep > 1.
        let gap_dir = tempfile::tempdir()?;
        write_fixture_with_expert_codes(gap_dir.path(), 512, &[(0, "fq6"), (2, "fq6")]);
        let gap_input = PlanInput::open_with_families(gap_dir.path(), &EP2_TP4_REG)?;
        let gap_err = gap_input
            .plan(&make_options(8))
            .expect_err("non-contiguous experts must fail closed under EP2");
        assert!(
            format!("{gap_err:#}").contains("must be contiguous 0..2"),
            "unexpected non-contiguous error: {gap_err:#}"
        );
        Ok(())
    }

    #[test]
    fn ep_mixed_code_layer_prices_balanced_exact_half_and_asymmetric_widest_group()
    -> anyhow::Result<()> {
        fn ep2_tp4(sparks: usize, rtx: usize) -> usize {
            match sparks {
                0 => rtx,
                8 => 4,
                n => n,
            }
        }
        const BASE_INNER: TestFitq2Family = TestFitq2Family {
            opt_in: false,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static EP2_TP4: RoutedTpOverrideFamily = RoutedTpOverrideFamily {
            inner: BASE_INNER,
            routed_tp: ep2_tp4,
        };
        static EP2_TP4_REG: [&dyn Family; 1] = [&EP2_TP4];

        let mut layout = crate::plan::testing::SimulatedHost::raptor().layout();
        layout.fitq_prefill = Request::Exact;
        let options_4 = PlanOptions {
            placement: crate::plan::ExpertPlacement::Sparks { ranks: 4 },
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            layout: Some(layout.clone()),
            ..Default::default()
        };
        let options_8 = PlanOptions {
            placement: crate::plan::ExpertPlacement::Sparks { ranks: 8 },
            ..options_4.clone()
        };

        // 1. Balanced 2-tier mixed-code checkpoint: each EP group owns 1x fq6 + 1x fq4.
        let bal_dir = tempfile::tempdir()?;
        write_fixture_with_expert_codes(
            bal_dir.path(),
            512,
            &[(0, "fq6"), (1, "fq4"), (2, "fq6"), (3, "fq4")],
        );
        let bal_input = PlanInput::open_with_families(bal_dir.path(), &EP2_TP4_REG)?;
        let bal_tp4 = bal_input.plan(&options_4)?.fitq2.unwrap();
        let bal_ep2 = bal_input.plan(&options_8)?.fitq2.unwrap();
        assert_eq!((bal_tp4.routed_ep, bal_tp4.routed_tp), (1, 4));
        assert_eq!((bal_ep2.routed_ep, bal_ep2.routed_tp), (2, 4));
        assert_half_matrix_bytes(
            &bal_ep2.routed_per_rank["model.layers.0.mlp"],
            &bal_tp4.routed_per_rank["model.layers.0.mlp"],
        );
        assert_eq!(
            bal_ep2.per_rank_routed_bytes()? * 2,
            bal_tp4.per_rank_routed_bytes()?
        );
        assert_eq!(bal_ep2.routed_bytes, bal_tp4.routed_bytes);

        // 2. Asymmetric 2-tier mixed-code checkpoint: EP0 owns 2x fq6, EP1 owns 2x fq4.
        //    `routed_per_rank` must price the widest EP group (2x fq6) so EP0 is never
        //    under-charged, while vector fields remain exact half and total < all-experts.
        let asym_dir = tempfile::tempdir()?;
        write_fixture_with_expert_codes(
            asym_dir.path(),
            512,
            &[(0, "fq6"), (1, "fq6"), (2, "fq4"), (3, "fq4")],
        );
        let ref_two_fq6_dir = tempfile::tempdir()?;
        write_fixture_with_expert_codes(
            ref_two_fq6_dir.path(),
            512,
            &[(0, "fq6"), (1, "fq6")],
        );
        let asym_input = PlanInput::open_with_families(asym_dir.path(), &EP2_TP4_REG)?;
        let asym_tp4 = asym_input.plan(&options_4)?.fitq2.unwrap();
        let asym_ep2 = asym_input.plan(&options_8)?.fitq2.unwrap();
        let ref_two_fq6_input =
            PlanInput::open_with_families(ref_two_fq6_dir.path(), &EP2_TP4_REG)?;
        let ref_two_fq6_tp4 = ref_two_fq6_input.plan(&options_4)?.fitq2.unwrap();

        let asym_layer = &asym_ep2.routed_per_rank["model.layers.0.mlp"];
        let asym_all_layer = &asym_tp4.routed_per_rank["model.layers.0.mlp"];
        let ref_layer = &ref_two_fq6_tp4.routed_per_rank["model.layers.0.mlp"];
        assert_eq!(asym_layer, ref_layer);
        assert!(asym_ep2.per_rank_routed_bytes()? * 2 > asym_tp4.per_rank_routed_bytes()?);
        assert!(asym_ep2.per_rank_routed_bytes()? < asym_tp4.per_rank_routed_bytes()?);
        assert_eq!(asym_layer.row_scales * 2, asym_all_layer.row_scales);
        assert_eq!(asym_layer.input_signs * 2, asym_all_layer.input_signs);
        assert_eq!(asym_layer.output_signs * 2, asym_all_layer.output_signs);
        assert_eq!(asym_ep2.routed_bytes, asym_tp4.routed_bytes);
        Ok(())
    }

    #[test]
    fn plan_spark_count_skips_infeasible_fitq2_spark_worlds_and_fails_closed_explicit()
        -> anyhow::Result<()>
    {
        static SOLVED: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static SOLVED_REG: [&dyn Family; 1] = [&SOLVED];

        let dir = tempfile::tempdir()?;
        // intermediate = 512 => H128 blocks = 4 => valid Spark worlds are {1, 2, 4}; 3, 5, 6 do NOT divide 512.
        write_fixture_with_experts(dir.path(), 512, 1);
        let input = PlanInput::open_with_families(dir.path(), &SOLVED_REG)?;
        let options = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };

        // Auto search with available=6 skips infeasible 6 and 5, landing cleanly on 4 Sparks!
        let auto = input.plan_spark_count(&options, 6, None)?;
        assert_eq!(auto.spark_ranks, 4);
        assert!(auto.fits && auto.placement_supported);
        assert!(
            auto.spark_count_warning
                .as_deref()
                .is_some_and(|w| w.contains("6") && w.contains("4")),
            "expected warning noting fallback from 6 to 4 Sparks, got {:?}",
            auto.spark_count_warning
        );

        // Explicit non-dividing Spark counts (3 and 6) MUST still fail closed!
        for bad in [3usize, 6] {
            let err = input
                .plan_spark_count(&options, 6, Some(bad))
                .expect_err(&format!("explicit --sparks {bad} must fail closed"));
            let msg = format!("{err:#}");
            assert!(
                msg.contains("uneven routed"),
                "explicit --sparks {bad} error should mention uneven routed split, got: {msg}"
            );
        }

        // When auto search skips infeasible 6 & 5 and NO lower Spark count is launchable,
        // the diagnostic candidate warning must say no Spark count is launchable and NOT
        // claim "using N Sparks".
        static UNLAUNCHABLE: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Refused,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static UNLAUNCHABLE_REG: [&dyn Family; 1] = [&UNLAUNCHABLE];
        let unlaunchable_input = PlanInput::open_with_families(dir.path(), &UNLAUNCHABLE_REG)?;
        let diag = unlaunchable_input.plan_spark_count(&options, 6, None)?;
        assert_eq!(diag.spark_ranks, 4);
        assert!(!diag.wip_launchable());
        let warn = diag
            .spark_count_warning
            .as_deref()
            .expect("expected diagnostic warning when no Spark count is launchable");
        assert!(
            warn.contains("no Spark count is launchable")
                && warn.contains("4 Sparks candidate")
                && !warn.contains("using 4 Sparks"),
            "unexpected unlaunchable diagnostic warning: {warn}"
        );
        // A named count's own refusal survives an error in the counts tried after it.
        let named = crate::plan::plan_spark_count_with(&unlaunchable_input, &options, 6, Some(0), |candidate| {
            if candidate.placement.spark_ranks() > 0 {
                return Err(crate::plan::PlanError::InvalidOption { option: "--other-count", reason: "does not apply to Sparks".into() });
            }
            unlaunchable_input.plan(candidate)
        })?;
        assert!(named.spark_ranks == 0 && !named.wip_launchable());
        assert!(named.hints.iter().any(|hint| hint.what.contains("Spark count 0 refused")), "{:?}", named.hints);
        Ok(())
    }

    #[test]
    fn infeasible_spark_world_does_not_mask_later_checkpoint_defects() -> anyhow::Result<()> {
        static SOLVED: TestFitq2Family = TestFitq2Family {
            opt_in: true,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Solved,
            tile_order: ExpertTileOrder::InputMajor,
        };
        static SOLVED_REG: [&dyn Family; 1] = [&SOLVED];
        let options = PlanOptions {
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };

        // 1. Unknown projection appearing AFTER `down_proj` (which triggers uneven K=512 for 3 Sparks).
        let bad_proj_dir = tempfile::tempdir()?;
        generate_custom_checkpoint(
            bad_proj_dir.path(),
            1,
            1,
            Some(Some(128)),
            &[
                ("L0.in.attn", 256, 0, 0),
                ("L0.in.mlp", 256, 0, 0),
                ("L0.in.e0.down", 512, 0, 0),
            ],
            &[
                FixtureLinearSpec {
                    record_name: "model.layers.0.self_attn.q_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [256, 256],
                    code: "fq6".into(),
                    sign_in: "L0.in.attn".into(),
                    shard: 0,
                },
                FixtureLinearSpec {
                    record_name: "model.layers.0.mlp.experts.0.down_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [256, 512],
                    code: "fq6".into(),
                    sign_in: "L0.in.e0.down".into(),
                    shard: 0,
                },
                FixtureLinearSpec {
                    record_name: "model.layers.0.mlp.experts.0.gate_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [512, 256],
                    code: "fq6".into(),
                    sign_in: "L0.in.mlp".into(),
                    shard: 0,
                },
                FixtureLinearSpec {
                    record_name: "model.layers.0.mlp.experts.0.up_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [512, 256],
                    code: "fq6".into(),
                    sign_in: "L0.in.mlp".into(),
                    shard: 0,
                },
                FixtureLinearSpec {
                    record_name: "model.layers.0.mlp.experts.0.zzz_bad_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [512, 256],
                    code: "fq6".into(),
                    sign_in: "L0.in.mlp".into(),
                    shard: 0,
                },
            ],
            &[("model.norm.weight", "BF16", vec![256], -1, "norm", 0)],
        );
        let err = PlanInput::open_with_families(bad_proj_dir.path(), &SOLVED_REG)?
            .plan_spark_count(&options, 6, Some(3))
            .expect_err("later unknown projection must report checkpoint defect");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("unknown routed projection zzz_bad_proj"),
            "expected unknown projection defect instead of uneven split, got: {msg}"
        );
        assert!(
            !msg.contains("uneven routed"),
            "uneven split must not mask unknown projection defect: {msg}"
        );

        // 2. Invalid geometry on a later record (`gate_up_proj` [128, 256] has valid unsplit
        //    alignment 128x256, so `Manifest::read` succeeds, but each half is 64x256 which
        //    violates H128 alignment in `routed_slices`) must report checkpoint defect.
        let bad_shape_dir = tempfile::tempdir()?;
        generate_custom_checkpoint(
            bad_shape_dir.path(),
            1,
            1,
            Some(Some(128)),
            &[
                ("L0.in.attn", 256, 0, 0),
                ("L0.in.mlp", 256, 0, 0),
                ("L0.in.e0.down", 512, 0, 0),
            ],
            &[
                FixtureLinearSpec {
                    record_name: "model.layers.0.self_attn.q_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [256, 256],
                    code: "fq6".into(),
                    sign_in: "L0.in.attn".into(),
                    shard: 0,
                },
                FixtureLinearSpec {
                    record_name: "model.layers.0.mlp.experts.0.down_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [256, 512],
                    code: "fq6".into(),
                    sign_in: "L0.in.e0.down".into(),
                    shard: 0,
                },
                FixtureLinearSpec {
                    record_name: "model.layers.0.mlp.experts.0.gate_up_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [128, 256],
                    code: "fq6".into(),
                    sign_in: "L0.in.mlp".into(),
                    shard: 0,
                },
            ],
            &[("model.norm.weight", "BF16", vec![256], -1, "norm", 0)],
        );
        let err = PlanInput::open_with_families(bad_shape_dir.path(), &SOLVED_REG)?
            .plan_spark_count(&options, 6, Some(3))
            .expect_err("later invalid fused gate_up_proj geometry must report checkpoint defect");
        let msg = format!("{err:#}");
        assert!(
            !msg.contains("uneven routed") && msg.contains("gate_up_proj.weight"),
            "expected geometry defect on gate_up_proj instead of uneven split, got: {msg}"
        );

        // 3. Mismatched gate/up codes (validated by `routed_slices`) must report checkpoint defect
        //    rather than an uneven Spark world split.
        let bad_fc1_dir = tempfile::tempdir()?;
        generate_custom_checkpoint(
            bad_fc1_dir.path(),
            1,
            1,
            Some(Some(128)),
            &[
                ("L0.in.attn", 256, 0, 0),
                ("L0.in.mlp", 256, 0, 0),
                ("L0.in.e0.down", 512, 0, 0),
            ],
            &[
                FixtureLinearSpec {
                    record_name: "model.layers.0.self_attn.q_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [256, 256],
                    code: "fq6".into(),
                    sign_in: "L0.in.attn".into(),
                    shard: 0,
                },
                FixtureLinearSpec {
                    record_name: "model.layers.0.mlp.experts.0.down_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [256, 512],
                    code: "fq6".into(),
                    sign_in: "L0.in.e0.down".into(),
                    shard: 0,
                },
                FixtureLinearSpec {
                    record_name: "model.layers.0.mlp.experts.0.gate_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [512, 256],
                    code: "fq6".into(),
                    sign_in: "L0.in.mlp".into(),
                    shard: 0,
                },
                FixtureLinearSpec {
                    record_name: "model.layers.0.mlp.experts.0.up_proj.weight".into(),
                    layer: 0,
                    role: "proj".into(),
                    shape: [512, 256],
                    code: "fq4".into(),
                    sign_in: "L0.in.mlp".into(),
                    shard: 0,
                },
            ],
            &[("model.norm.weight", "BF16", vec![256], -1, "norm", 0)],
        );
        let err = PlanInput::open_with_families(bad_fc1_dir.path(), &SOLVED_REG)?
            .plan_spark_count(&options, 6, Some(3))
            .expect_err("gate/up code mismatch must report checkpoint defect");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("gate and up require matching codes"),
            "expected routed_slices gate/up mismatch defect instead of uneven split, got: {msg}"
        );
        Ok(())
    }

    #[test]
    fn apply_executable_rejects_invalid_prefill_reserve_rows() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        write_fixture_with_expert_codes(dir.path(), 512, &[(0, "fq6")]);
        static INV_REG: [&dyn Family; 1] = [&TestFitq2Family {
            opt_in: false,
            tamper_other_bytes: false,
            layout_mode: LayoutMode::Missing,
            tile_order: ExpertTileOrder::InputMajor,
        }];
        let input = PlanInput::open_with_families(dir.path(), &INV_REG)?;
        let options = PlanOptions {
            placement: crate::plan::ExpertPlacement::from_spark_ranks(2),
            spark_budget_bytes: Some(1 << 30),
            inventory_host_memory: Some((16 << 30, 8 << 30)),
            ..Default::default()
        };
        let base_report = input.plan(&options)?;
        let base_accounting = ResidentAccounting::default();
        let make_exec = |reserve: Option<u64>| ExecutablePlan {
            runtime: RuntimeStatus::Planned,
            accounting: base_accounting.clone(),
            expert_tile_order: ExpertTileOrder::InputMajor,
            memory_layout: None,
            host_ledger: None,
            unqualified_work_warnings: Vec::new(),
            placement_supported: false,
            fits: false,
            hints: Vec::new(),
            deployment: ExecutableDeployment {
                prefill_unit_rows: Some(2752),
                prefill_waves: Some(3),
                prefill_span_rows: Some(8256),
                prefill_reserve_rows: reserve,
                ..Default::default()
            },
        };

        for bad in [0u64, 100, 8256] {
            let mut report = base_report.clone();
            let err = apply_executable(&mut report, make_exec(Some(bad)))
                .expect_err("invalid prefill_reserve_rows must fail closed");
            assert!(
                err.to_string().contains("prefill_reserve_rows"),
                "bad={bad}: unexpected error {err}"
            );
        }

        let mut report = base_report.clone();
        apply_executable(&mut report, make_exec(Some(8192)))?;
        assert_eq!(report.prefill_span_rows, Some(8256));
        assert_eq!(report.prefill_reserve_rows, Some(8192));
        assert!(report.encoder.is_none());

        let spark_encoder = super::super::encoder::EncoderPlacement {
            kind: super::super::encoder::EncoderKind::Spark { rank: 0 },
            replicas: Vec::new(),
            weights: 3 << 30,
            scratch: 1 << 30,
            shortfall: 0,
            reason: "spark0 vision".into(),
        };
        let mut with_encoder = make_exec(Some(8192));
        with_encoder.deployment.encoder = Some(spark_encoder.clone());
        let mut report_with_encoder = base_report;
        apply_executable(&mut report_with_encoder, with_encoder)?;
        assert_eq!(report_with_encoder.encoder, Some(spark_encoder));
        Ok(())
    }

    #[test]
    fn log_dense_stack_fallback_emits_info_event() {
        use std::sync::{Arc, Mutex};
        use tracing::{
            field::{Field, Visit},
            level_filters::LevelFilter,
            span::{Attributes, Id, Record},
            Event, Level, Metadata, Subscriber,
        };

        struct Capture(Arc<Mutex<Vec<(String, String)>>>);
        struct Fields(Vec<String>);
        impl Visit for Fields {
            fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                self.0.push(format!("{}={value:?}", field.name()));
            }
            fn record_str(&mut self, field: &Field, value: &str) {
                self.0.push(format!("{}={value}", field.name()));
            }
        }
        impl Subscriber for Capture {
            fn enabled(&self, metadata: &Metadata<'_>) -> bool {
                *metadata.level() <= Level::INFO
            }
            fn max_level_hint(&self) -> Option<LevelFilter> {
                Some(LevelFilter::INFO)
            }
            fn new_span(&self, _: &Attributes<'_>) -> Id {
                Id::from_u64(1)
            }
            fn record(&self, _: &Id, _: &Record<'_>) {}
            fn record_follows_from(&self, _: &Id, _: &Id) {}
            fn event(&self, event: &Event<'_>) {
                let mut f = Fields(Vec::new());
                event.record(&mut f);
                self.0
                    .lock()
                    .unwrap()
                    .push((event.metadata().target().to_owned(), f.0.join(" ")));
            }
            fn enter(&self, _: &Id) {}
            fn exit(&self, _: &Id) {}
        }

        let captured = Arc::new(Mutex::new(Vec::new()));
        cuteafd_core::test_tracing::with_default(Capture(Arc::clone(&captured)), || {
            log_dense_stack_fallback("ling33", 1, "card 1: fitq_q4k6 K4096 N[5120, 5120] fallback");
        });
        let events = captured.lock().unwrap();
        assert!(
            events.iter().any(|(target, body)| {
                target == "cuteafd::dense_stack"
                    && body.contains("family=ling33")
                    && body.contains("gpu=1")
                    && body.contains("fitq_q4k6 K4096 N[5120, 5120]")
            }),
            "expected cuteafd::dense_stack INFO event, captured: {events:?}"
        );
    }

    /// Regression tests for Review #5415 `[IMPORTANT] 5` & `[IMPORTANT] 6`:
    /// - Finding 6: the native FITQ `EXPERT_SWAP_BOUNDARY` allowlist check runs BEFORE the
    ///   `fitq2_family_layout` / `fitq2_staged_layout` / `fitq2_dense_accounting` / `else` branch
    ///   split so Muse Glimmer (dense FITQ accounting) and all other unsupported native FITQ
    ///   families reject `static` and `on` without running admission or marking the plan fitting,
    ///   while `off` continues to succeed and NemoChonk native FITQ passes the allowlist.
    /// - Finding 5: `family_layout` does not reject `nemochonk` by family name before checkpoint
    ///   format validation; it explicitly refuses non-FITQ2 NemoChonk checkpoints by format while
    ///   letting native FITQ2 NemoChonk reach `model.placement`, and still refuses unsupported
    ///   families by family allowlist.
    #[test]
    fn expert_swap_boundary_native_fitq_dense_and_family_layout_allowlist_and_nemochonk_format()
        -> anyhow::Result<()>
    {
        use crate::plan::{
            empty_report, family_layout,
            testing::{t, write_safetensors},
            ExpertPlacement,
        };
        use cuteafd_core::expert_cache::ExpertSwapBoundary;
        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct StubModel {
            spec: ModelSpec,
            placement_calls: &'static AtomicUsize,
        }
        impl FamilyModel for StubModel {
            fn spec(&self) -> &ModelSpec {
                &self.spec
            }
            fn native_serving_admission(&self) -> bool {
                true
            }
            fn placement(
                &self,
                _input: &PlanInput,
                _report: &mut PlanReport,
                _options: &mut crate::plan::layout::LayoutOptions,
                _requested: ExpertPlacement,
            ) -> Option<anyhow::Result<MemoryLayout>> {
                self.placement_calls.fetch_add(1, Ordering::SeqCst);
                Some(Ok(MemoryLayout {
                    devices: Vec::new(),
                    pool_tokens: 0,
                    waste: Vec::new(),
                    notes: Vec::new(),
                }))
            }
        }

        fn dummy_spec(family: &'static str) -> ModelSpec {
            ModelSpec {
                family,
                architecture: family.into(),
                hidden: 256,
                vocab: 256,
                layers: Vec::new(),
                moe: None,
                speculator: None,
                tables: Vec::new(),
                vision: false,
                notes: Vec::new(),
            }
        }

        // Dense-only FITQ 2.0 checkpoint (zero routed experts) for Muse Glimmer / HY4 / NemoChonk tests.
        let dense_fitq_dir = tempfile::tempdir()?;
        generate_custom_checkpoint(
            dense_fitq_dir.path(),
            1,
            1,
            Some(Some(128)),
            &[("L0.in.attn", 256, 0, 0)],
            &[FixtureLinearSpec {
                record_name: "model.layers.0.self_attn.q_proj.weight".into(),
                layer: 0,
                role: "proj".into(),
                shape: [256, 256],
                code: "fq6".into(),
                sign_in: "L0.in.attn".into(),
                shard: 0,
            }],
            &[("model.norm.weight", "BF16", vec![256], -1, "norm", 0)],
        );

        // --- Finding 6a: Muse Glimmer dense FITQ accounting branch refuses `static` and `on`
        //     BEFORE `fitq2_dense_accounting` runs, while `off` runs and succeeds. ---
        static GLIMMER_DENSE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static GLIMMER_PLACEMENT_CALLS: AtomicUsize = AtomicUsize::new(0);
        struct DenseGlimmerFamily;
        impl Family for DenseGlimmerFamily {
            fn id(&self) -> &'static str {
                "muse_glimmer"
            }
            fn detect(&self, _: &Checkpoint) -> bool {
                true
            }
            fn runtime(&self) -> RuntimeStatus {
                RuntimeStatus::Serving
            }
            fn open(&self, _: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
                Ok(Box::new(StubModel {
                    spec: dummy_spec("muse_glimmer"),
                    placement_calls: &GLIMMER_PLACEMENT_CALLS,
                }))
            }
            fn classify(&self, _: &ModelSpec, _: &str) -> Option<TensorRole> {
                Some(TensorRole::new(Component::Attention))
            }
            fn component_hint(&self, _: Component) -> Option<Hint> {
                None
            }
            fn fitq2_dense_slices(
                &self,
                view: &CheckpointView,
                ranks: usize,
                _: AttentionPlacement,
            ) -> anyhow::Result<Option<DenseSlices>> {
                let expected = BTreeMap::from([(
                    "model.layers.0.self_attn.q_proj.weight".to_owned(),
                    vec![256usize, 256],
                )]);
                cuteafd_loader_placement::formats::fitq2::dense_slices(
                    view,
                    ranks,
                    &expected,
                    &[6],
                    |_| Some(CoreSplit::Whole),
                )
                .map(Some)
            }
            fn fitq2_dense_accounting(
                &self,
                ctx: &Fitq2PlanContext<'_>,
            ) -> anyhow::Result<Option<ResidentAccounting>> {
                GLIMMER_DENSE_CALLS.fetch_add(1, Ordering::SeqCst);
                let expected = BTreeMap::from([(
                    "model.layers.0.self_attn.q_proj.weight".to_owned(),
                    vec![256usize, 256],
                )]);
                let dense = plan_dense_staging(ctx.view, &expected, &[6], 0, ctx.rtx_gpus, |_| {
                    Some(CoreSplit::Whole)
                })?;
                let exact = plan_exact_staging(ctx.view)?;
                let accounting = resident_accounting(&exact, &dense, &[])?;
                Ok(Some(accounting))
            }
        }
        static GLIMMER_REG: [&dyn Family; 1] = [&DenseGlimmerFamily];
        let glimmer_view = CheckpointView::select(dense_fitq_dir.path(), CoreView::Original)?;
        let glimmer_input = PlanInput::open_view_with_families(&glimmer_view, &GLIMMER_REG)?;

        let make_dense_opts = |boundary: ExpertSwapBoundary| {
            let mut layout = crate::plan::testing::SimulatedHost::raptor().layout();
            layout.fitq_prefill = Request::Exact;
            layout.host_cache_bytes = Some(0);
            layout.expert_swap_boundary = boundary;
            PlanOptions {
                placement: ExpertPlacement::Local,
                inventory_host_memory: Some((16 << 30, 8 << 30)),
                layout: Some(layout),
                ..Default::default()
            }
        };

        GLIMMER_DENSE_CALLS.store(0, Ordering::SeqCst);
        let glimmer_off = glimmer_input.plan(&make_dense_opts(ExpertSwapBoundary::Off))?;
        assert!(
            glimmer_off.placement_supported && glimmer_off.fits,
            "muse_glimmer dense FITQ off must succeed: {:?}",
            glimmer_off.hints
        );
        assert_eq!(GLIMMER_DENSE_CALLS.load(Ordering::SeqCst), 1);
        assert!(glimmer_off
            .fitq2
            .as_ref()
            .unwrap()
            .resident_accounting
            .is_some());

        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            GLIMMER_DENSE_CALLS.store(0, Ordering::SeqCst);
            let refused = glimmer_input.plan(&make_dense_opts(boundary))?;
            assert!(
                !refused.placement_supported && !refused.fits,
                "muse_glimmer dense FITQ must refuse EXPERT_SWAP_BOUNDARY={boundary}: {:?}",
                refused.hints
            );
            assert_eq!(
                GLIMMER_DENSE_CALLS.load(Ordering::SeqCst),
                0,
                "muse_glimmer {boundary} must fail closed BEFORE fitq2_dense_accounting runs"
            );
            assert!(
                refused
                    .fitq2
                    .as_ref()
                    .unwrap()
                    .resident_accounting
                    .is_none(),
                "muse_glimmer {boundary} must not populate resident_accounting"
            );
            assert!(
                refused.hints.iter().any(|h| {
                    h.what.contains(&format!("muse_glimmer: EXPERT_SWAP_BOUNDARY={boundary}"))
                }),
                "muse_glimmer {boundary}: expected allowlist refusal hint, got {:?}",
                refused.hints
            );
        }

        // --- Finding 6b: `fitq2_family_layout` branch (for an unlisted registered family) also
        //     enforces the same native FITQ allowlist BEFORE entering the branch. (`hy4_flash` is
        //     allowlisted since #1572.) ---
        static UNLISTED_OPEN_CALLS: AtomicUsize = AtomicUsize::new(0);
        struct UnlistedFitq2LayoutFamily;
        impl Family for UnlistedFitq2LayoutFamily {
            fn id(&self) -> &'static str {
                "ernie55_flash"
            }
            fn detect(&self, _: &Checkpoint) -> bool {
                true
            }
            fn runtime(&self) -> RuntimeStatus {
                RuntimeStatus::Serving
            }
            fn open(&self, _: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
                UNLISTED_OPEN_CALLS.fetch_add(1, Ordering::SeqCst);
                Err(ConfigError("stub".into()))
            }
            fn classify(&self, _: &ModelSpec, _: &str) -> Option<TensorRole> {
                None
            }
            fn component_hint(&self, _: Component) -> Option<Hint> {
                None
            }
            fn fitq2_family_layout(&self) -> bool {
                true
            }
        }
        static UNLISTED_REG: [&dyn Family; 1] = [&UnlistedFitq2LayoutFamily];
        let unlisted_input = PlanInput::open_view_with_families(&glimmer_view, &UNLISTED_REG)?;
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            UNLISTED_OPEN_CALLS.store(0, Ordering::SeqCst);
            let refused = unlisted_input.plan(&make_dense_opts(boundary))?;
            assert!(!refused.placement_supported && !refused.fits);
            assert_eq!(UNLISTED_OPEN_CALLS.load(Ordering::SeqCst), 0);
            assert!(
                refused.hints.iter().any(|h| {
                    h.what.contains(&format!("ernie55_flash: EXPERT_SWAP_BOUNDARY={boundary}"))
                }),
                "ernie55_flash {boundary}: expected allowlist refusal hint, got {:?}",
                refused.hints
            );
        }

        // --- Finding 6c: NemoChonk native FITQ passes the allowlist and reaches `fitq2_executable_plan`. ---
        static NEMO_EXEC_CALLS: AtomicUsize = AtomicUsize::new(0);
        static NEMO_PLACEMENT_CALLS: AtomicUsize = AtomicUsize::new(0);
        struct StubNemoChonkFamily;
        impl Family for StubNemoChonkFamily {
            fn id(&self) -> &'static str {
                "nemochonk"
            }
            fn detect(&self, _: &Checkpoint) -> bool {
                true
            }
            fn runtime(&self) -> RuntimeStatus {
                RuntimeStatus::Serving
            }
            fn open(&self, _: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
                Ok(Box::new(StubModel {
                    spec: dummy_spec("nemochonk"),
                    placement_calls: &NEMO_PLACEMENT_CALLS,
                }))
            }
            fn classify(&self, _: &ModelSpec, _: &str) -> Option<TensorRole> {
                None
            }
            fn component_hint(&self, _: Component) -> Option<Hint> {
                None
            }
            fn fitq2_executable_plan(
                &self,
                _ctx: &Fitq2PlanContext<'_>,
            ) -> anyhow::Result<Option<ExecutablePlan>> {
                NEMO_EXEC_CALLS.fetch_add(1, Ordering::SeqCst);
                Ok(None)
            }
        }
        static NEMO_REG: [&dyn Family; 1] = [&StubNemoChonkFamily];
        let nemo_fitq_input = PlanInput::open_view_with_families(&glimmer_view, &NEMO_REG)?;
        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            NEMO_EXEC_CALLS.store(0, Ordering::SeqCst);
            let _ = nemo_fitq_input.plan(&make_dense_opts(boundary))?;
            assert_eq!(
                NEMO_EXEC_CALLS.load(Ordering::SeqCst),
                1,
                "nemochonk native FITQ {boundary} must pass allowlist and reach fitq2_executable_plan"
            );
        }

        // --- Finding 5: `family_layout` rejects non-FITQ2 NemoChonk by checkpoint format (NOT family
        //     name), allows native FITQ2 NemoChonk through to `model.placement`, and refuses
        //     unsupported families by family allowlist. ---
        let non_fitq_dir = tempfile::tempdir()?;
        std::fs::write(
            non_fitq_dir.path().join("config.json"),
            serde_json::to_vec(&serde_json::json!({
                "model_type": "nemochonk",
                "architectures": ["NemoChonkForCausalLM"]
            }))?,
        )?;
        write_safetensors(
            &non_fitq_dir.path().join("model.safetensors"),
            &[t("model.norm.weight", "BF16", &[256])],
        );
        let non_fitq_input = PlanInput::open_with_families(non_fitq_dir.path(), &NEMO_REG)?;
        let nemo_model = StubModel {
            spec: dummy_spec("nemochonk"),
            placement_calls: &NEMO_PLACEMENT_CALLS,
        };

        for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
            // 5a. Non-FITQ2 NemoChonk: explicitly rejected for non-FITQ2 checkpoint format (not family allowlist).
            NEMO_PLACEMENT_CALLS.store(0, Ordering::SeqCst);
            let mut opts = make_dense_opts(boundary);
            let mut report = empty_report(&non_fitq_input, &opts)?;
            report.family = Some("nemochonk".into());
            let mut layout_opts = opts.layout.take().unwrap();
            let mem = family_layout(
                &nemo_model,
                &non_fitq_input,
                &mut report,
                &mut layout_opts,
                ExpertPlacement::Local,
            )?;
            assert!(!report.placement_supported && !report.fits);
            assert_eq!(NEMO_PLACEMENT_CALLS.load(Ordering::SeqCst), 0);
            assert!(
                report.hints.iter().any(|h| {
                    h.what.contains(&format!("nemochonk: EXPERT_SWAP_BOUNDARY={boundary}"))
                        && h.what.contains("requires a native FITQ 2.0 checkpoint")
                        && !h.what.contains("currently supported only for")
                }),
                "non-FITQ2 nemochonk {boundary} must refuse checkpoint format, got {:?}",
                report.hints
            );
            assert!(mem.notes.iter().any(|n| n.contains("requires a native FITQ 2.0 checkpoint")));

            // 5b. Native FITQ2 NemoChonk reaching `family_layout`: NOT rejected by family name; reaches model.placement!
            NEMO_PLACEMENT_CALLS.store(0, Ordering::SeqCst);
            let mut fitq_opts = make_dense_opts(boundary);
            let mut fitq_report = empty_report(&nemo_fitq_input, &fitq_opts)?;
            fitq_report.family = Some("nemochonk".into());
            let mut fitq_layout_opts = fitq_opts.layout.take().unwrap();
            let _ = family_layout(
                &nemo_model,
                &nemo_fitq_input,
                &mut fitq_report,
                &mut fitq_layout_opts,
                ExpertPlacement::Local,
            )?;
            assert_eq!(
                NEMO_PLACEMENT_CALLS.load(Ordering::SeqCst),
                1,
                "native FITQ2 nemochonk {boundary} in family_layout must reach model.placement"
            );
            assert!(fitq_report.placement_supported);

            // 5c. Unsupported family in `family_layout`: rejected by family allowlist before model.placement.
            GLIMMER_PLACEMENT_CALLS.store(0, Ordering::SeqCst);
            let glimmer_model = StubModel {
                spec: dummy_spec("muse_glimmer"),
                placement_calls: &GLIMMER_PLACEMENT_CALLS,
            };
            let mut g_opts = make_dense_opts(boundary);
            let mut g_report = empty_report(&glimmer_input, &g_opts)?;
            g_report.family = Some("muse_glimmer".into());
            let mut g_layout_opts = g_opts.layout.take().unwrap();
            let _ = family_layout(
                &glimmer_model,
                &glimmer_input,
                &mut g_report,
                &mut g_layout_opts,
                ExpertPlacement::Local,
            )?;
            assert!(!g_report.placement_supported && !g_report.fits);
            assert_eq!(GLIMMER_PLACEMENT_CALLS.load(Ordering::SeqCst), 0);
            assert!(g_report.hints.iter().any(|h| {
                h.what.contains(&format!("muse_glimmer: EXPERT_SWAP_BOUNDARY={boundary}"))
                    && h.what.contains("currently supported only for")
            }));
        }

        // 5d. `Off` on non-FITQ2 NemoChonk reaches `model.placement` normally.
        NEMO_PLACEMENT_CALLS.store(0, Ordering::SeqCst);
        let mut off_opts = make_dense_opts(ExpertSwapBoundary::Off);
        let mut off_report = empty_report(&non_fitq_input, &off_opts)?;
        off_report.family = Some("nemochonk".into());
        let mut off_layout_opts = off_opts.layout.take().unwrap();
        let _ = family_layout(
            &nemo_model,
            &non_fitq_input,
            &mut off_report,
            &mut off_layout_opts,
            ExpertPlacement::Local,
        )?;
        assert_eq!(NEMO_PLACEMENT_CALLS.load(Ordering::SeqCst), 1);
        assert!(off_report.placement_supported);

        Ok(())
    }
}
