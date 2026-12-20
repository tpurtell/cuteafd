//! Qwen4 MoE native FITQ 2.0 streaming weight staging wired onto `#1061`
//! (`cuteafd_daemon_shared::shared::fitq2_staging`).
//!
//! Streams exact (`Kind::Exact`), dense keep-list (`fq6` / `plain8`, `CoreSplit::Whole`),
//! and routed MoE (`fq2p5+fq3p5`, `fq3p5+fq4p5`, flat `fq3p5`, `fq4+fq6`, `fq2+fq3`, etc.,
//! both split `gate/up` and fused `gate_up`, `1/2` RTX and `1/2/4/8` Sparks including
//! EP2 x TP4 on 8 Sparks) directly into preplanned `HostArenaSink` or `DeviceWeightArena`
//! views using bounded transient scratch (`peak_transient_bytes <= planned`), zero
//! whole-projection host `Vec`s, zero resident overhead, and zero double-staging.

use crate::shared::{
    dense_trellis::CoreWeights,
    fitq2_staging::{
        stage_dense_projections, stage_dense_projections_to_device_arena, stage_exact_tensors,
        stage_routed_layer, stage_routed_layer_to_device_arena, DeviceWeightArenaSink,
        HostArenaSink, StagedRoutedLayer, StagingStats,
    },
    memory::{
        device::{Allocation, Device},
        weight_arena::DeviceWeightArena,
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::ArenaTag, SparkReplyFormat};
use cuteafd_loader_placement::{
    formats::fitq2::{
        dense_batch_peak_transient_bytes, dense_staging_arena_layout, DenseProjectionStaging,
        ExactTensorStaging, ResidentAccounting, RoutedLayerStaging, EXACT_STREAM_CHUNK_BYTES,
    },
    plan::{
        checkpoint::{CheckpointView, CoreView},
        fitq_prefill::Request,
    },
    serving_capacity::WeightArenaLayout,
};
use cuteafd_loader_qwen4::families::qwen4::fitq2::{
    verify_program_bank, ProgramBankVerification, Qwen4Fitq2Catalog, Qwen4Fitq2StagingPlan,
    Qwen4Fitq2Topology,
};
use std::{collections::BTreeMap, path::Path};

/// Build the preplanned [`WeightArenaLayout`] for an RTX rank's `Kind::Exact` tensors.
/// Returns `Ok(None)` if the rank owns zero exact tensors.
pub fn exact_arena_layout(
    id: impl Into<String>,
    exacts: &[ExactTensorStaging],
) -> Result<Option<WeightArenaLayout>> {
    if exacts.is_empty() {
        return Ok(None);
    }
    let regions = exacts
        .iter()
        .map(|t| -> Result<(String, usize)> {
            let len = usize::try_from(t.part.byte_length)
                .with_context(|| format!("{}: exact tensor length overflow", t.record_name))?;
            Ok((t.record_name.clone(), len))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(Some(WeightArenaLayout::new(id, regions)?))
}

/// Preplanned arena layouts for one Qwen4 MoE FITQ 2.0 RTX coordinator rank.
#[derive(Debug, Clone)]
pub struct Qwen4Fitq2RtxArenaLayouts {
    pub rank: usize,
    pub exact: Option<WeightArenaLayout>,
    pub dense: WeightArenaLayout,
    pub routed: BTreeMap<usize, WeightArenaLayout>,
}

/// Preplanned arena layouts for one Qwen4 MoE FITQ 2.0 Spark rank.
#[derive(Debug, Clone)]
pub struct Qwen4Fitq2SparkArenaLayouts {
    pub rank: usize,
    pub routed: BTreeMap<usize, WeightArenaLayout>,
}

struct ValidatedRtxRankPlan<'a> {
    exact: &'a [ExactTensorStaging],
    dense: &'a [DenseProjectionStaging],
    routed: &'a [(usize, RoutedLayerStaging)],
    accounting: &'a ResidentAccounting,
}

struct ValidatedSparkRankPlan<'a> {
    routed: &'a [(usize, RoutedLayerStaging)],
    accounting: &'a ResidentAccounting,
}

fn resolve_rtx_rank_plan<'a>(
    plan: &'a Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<ValidatedRtxRankPlan<'a>> {
    plan.validate_rank_vectors()?;
    let exact = plan.rtx_exact.get(rank).with_context(|| {
        format!(
            "Qwen4 FITQ 2.0 RTX rank {rank} out of bounds for rtx_exact (len {})",
            plan.rtx_exact.len()
        )
    })?;
    let dense = plan.rtx_dense.get(rank).with_context(|| {
        format!(
            "Qwen4 FITQ 2.0 RTX rank {rank} out of bounds for rtx_dense (len {})",
            plan.rtx_dense.len()
        )
    })?;
    let routed = plan.rtx_routed.get(rank).with_context(|| {
        format!(
            "Qwen4 FITQ 2.0 RTX rank {rank} out of bounds for rtx_routed (len {})",
            plan.rtx_routed.len()
        )
    })?;
    let accounting = plan.rtx_accounting.get(rank).with_context(|| {
        format!(
            "Qwen4 FITQ 2.0 RTX rank {rank} out of bounds for rtx_accounting (len {})",
            plan.rtx_accounting.len()
        )
    })?;
    Ok(ValidatedRtxRankPlan {
        exact,
        dense,
        routed,
        accounting,
    })
}

fn resolve_spark_rank_plan<'a>(
    plan: &'a Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<ValidatedSparkRankPlan<'a>> {
    plan.validate_rank_vectors()?;
    let routed = plan.spark_routed.get(rank).with_context(|| {
        format!(
            "Qwen4 FITQ 2.0 Spark rank {rank} out of bounds for spark_routed (len {})",
            plan.spark_routed.len()
        )
    })?;
    let accounting = plan.spark_accounting.get(rank).with_context(|| {
        format!(
            "Qwen4 FITQ 2.0 Spark rank {rank} out of bounds for spark_accounting (len {})",
            plan.spark_accounting.len()
        )
    })?;
    Ok(ValidatedSparkRankPlan { routed, accounting })
}

fn build_rtx_rank_arena_layouts(
    rank: usize,
    rp: &ValidatedRtxRankPlan<'_>,
) -> Result<Qwen4Fitq2RtxArenaLayouts> {
    let exact = exact_arena_layout(
        format!("qwen4moe:fitq2.exact.rtx{rank}.weights"),
        rp.exact,
    )?;
    let dense = dense_staging_arena_layout(
        format!("qwen4moe:fitq2.core.rtx{rank}.weights"),
        rp.dense,
    )?;
    let mut routed = BTreeMap::new();
    for (layer, layer_plan) in rp.routed {
        let layout =
            layer_plan.arena_layout(format!("qwen4moe:fitq2.routed.rtx{rank}.layer{layer}"))?;
        ensure!(
            routed.insert(*layer, layout).is_none(),
            "duplicate RTX rank {rank} routed layer {layer}"
        );
    }
    Ok(Qwen4Fitq2RtxArenaLayouts {
        rank,
        exact,
        dense,
        routed,
    })
}

fn build_spark_rank_arena_layouts(
    rank: usize,
    sp: &ValidatedSparkRankPlan<'_>,
) -> Result<Qwen4Fitq2SparkArenaLayouts> {
    let mut routed = BTreeMap::new();
    for (layer, layer_plan) in sp.routed {
        let layout =
            layer_plan.arena_layout(format!("qwen4moe:fitq2.routed.spark{rank}.layer{layer}"))?;
        ensure!(
            routed.insert(*layer, layout).is_none(),
            "duplicate Spark rank {rank} routed layer {layer}"
        );
    }
    Ok(Qwen4Fitq2SparkArenaLayouts { rank, routed })
}

/// Derive all preplanned [`WeightArenaLayout`]s for RTX coordinator `rank` from `plan`.
pub fn rtx_rank_arena_layouts(
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<Qwen4Fitq2RtxArenaLayouts> {
    let rp = resolve_rtx_rank_plan(plan, rank)?;
    build_rtx_rank_arena_layouts(rank, &rp)
}

/// Derive all preplanned [`WeightArenaLayout`]s for Spark `rank` from `plan`.
pub fn spark_rank_arena_layouts(
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<Qwen4Fitq2SparkArenaLayouts> {
    let sp = resolve_spark_rank_plan(plan, rank)?;
    build_spark_rank_arena_layouts(rank, &sp)
}

fn planned_exact_transient_bytes(exacts: &[ExactTensorStaging]) -> u64 {
    exacts
        .iter()
        .map(|t| t.part.byte_length.min(EXACT_STREAM_CHUNK_BYTES as u64))
        .max()
        .unwrap_or(0)
}

/// Completed pure-CPU [`HostArenaSink`] staging result for one Qwen4 MoE RTX coordinator rank.
pub struct StagedQwen4Fitq2RtxHost {
    pub rank: usize,
    pub exact_sink: Option<HostArenaSink>,
    pub exact_peak_transient_bytes: usize,
    pub dense_sink: HostArenaSink,
    pub dense_stats: StagingStats,
    pub routed_sinks: BTreeMap<usize, HostArenaSink>,
    pub routed_stats: BTreeMap<usize, StagingStats>,
    pub peak_transient_bytes: usize,
}

/// Completed pure-CPU [`HostArenaSink`] staging result for one Qwen4 MoE Spark rank.
pub struct StagedQwen4Fitq2SparkHost {
    pub rank: usize,
    pub routed_sinks: BTreeMap<usize, HostArenaSink>,
    pub routed_stats: BTreeMap<usize, StagingStats>,
    pub peak_transient_bytes: usize,
}

/// Stream one Qwen4 MoE RTX coordinator rank (exact + dense core + onboarded routed layers)
/// through `#1061`'s streaming pipeline into verified [`HostArenaSink`]s.
pub fn stage_rtx_rank_to_host(
    snapshot: &Path,
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<StagedQwen4Fitq2RtxHost> {
    let rp = resolve_rtx_rank_plan(plan, rank)?;
    rp.accounting.validate()?;
    let layouts = build_rtx_rank_arena_layouts(rank, &rp)?;

    // 1. Exact tensors (`stage_exact_tensors`).
    let (exact_sink, exact_peak_transient_bytes) = match layouts.exact {
        Some(layout) => {
            let mut sink = HostArenaSink::new(layout);
            let peak = stage_exact_tensors(snapshot, rp.exact, &mut sink)?;
            sink.verify_complete()?;
            let bound = planned_exact_transient_bytes(rp.exact);
            ensure!(
                peak as u64 <= bound,
                "RTX rank {rank} exact staging transient peak ({peak}) exceeded planned bound ({bound})"
            );
            (Some(sink), peak)
        }
        None => (None, 0),
    };

    // 2. Dense keep-list projections (`stage_dense_projections`).
    let mut dense_sink = HostArenaSink::new(layouts.dense);
    let dense_stats = stage_dense_projections(snapshot, rp.dense, &mut dense_sink)?;
    dense_sink.verify_complete()?;
    let dense_bound = dense_batch_peak_transient_bytes(rp.dense)?;
    ensure!(
        dense_stats.peak_transient_bytes as u64 <= dense_bound,
        "RTX rank {rank} dense staging transient peak ({}) exceeded planned bound ({dense_bound})",
        dense_stats.peak_transient_bytes
    );

    // 3. Onboarded routed MoE layers (`stage_routed_layer`).
    let mut routed_sinks = BTreeMap::new();
    let mut routed_stats = BTreeMap::new();
    let mut peak_transient_bytes = exact_peak_transient_bytes.max(dense_stats.peak_transient_bytes);
    for (layer, layer_plan) in rp.routed {
        let layout = layouts
            .routed
            .get(layer)
            .with_context(|| format!("missing RTX rank {rank} routed arena layout for layer {layer}"))?
            .clone();
        let mut sink = HostArenaSink::new(layout);
        let stats = stage_routed_layer(snapshot, layer_plan, &mut sink)?;
        sink.verify_complete()?;
        ensure!(
            stats.peak_transient_bytes as u64 <= layer_plan.transient_expert_staging_bytes,
            "RTX rank {rank} layer {layer} routed transient peak ({}) exceeded planned bound ({})",
            stats.peak_transient_bytes,
            layer_plan.transient_expert_staging_bytes
        );
        peak_transient_bytes = peak_transient_bytes.max(stats.peak_transient_bytes);
        routed_sinks.insert(*layer, sink);
        routed_stats.insert(*layer, stats);
    }

    ensure!(
        peak_transient_bytes as u64 <= rp.accounting.peak_transient_staging_bytes,
        "RTX rank {rank} overall transient peak ({peak_transient_bytes}) exceeded planned accounting ({})",
        rp.accounting.peak_transient_staging_bytes
    );

    Ok(StagedQwen4Fitq2RtxHost {
        rank,
        exact_sink,
        exact_peak_transient_bytes,
        dense_sink,
        dense_stats,
        routed_sinks,
        routed_stats,
        peak_transient_bytes,
    })
}

/// Stream one Qwen4 MoE Spark rank's routed MoE layers through `#1061`'s `stage_routed_layer`
/// into verified [`HostArenaSink`]s.
pub fn stage_spark_rank_to_host(
    snapshot: &Path,
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<StagedQwen4Fitq2SparkHost> {
    let sp = resolve_spark_rank_plan(plan, rank)?;
    sp.accounting.validate()?;
    let layouts = build_spark_rank_arena_layouts(rank, &sp)?;

    let mut routed_sinks = BTreeMap::new();
    let mut routed_stats = BTreeMap::new();
    let mut peak_transient_bytes = 0usize;
    for (layer, layer_plan) in sp.routed {
        let layout = layouts
            .routed
            .get(layer)
            .with_context(|| format!("missing Spark rank {rank} routed arena layout for layer {layer}"))?
            .clone();
        let mut sink = HostArenaSink::new(layout);
        let stats = stage_routed_layer(snapshot, layer_plan, &mut sink)?;
        sink.verify_complete()?;
        ensure!(
            stats.peak_transient_bytes as u64 <= layer_plan.transient_expert_staging_bytes,
            "Spark rank {rank} layer {layer} routed transient peak ({}) exceeded planned bound ({})",
            stats.peak_transient_bytes,
            layer_plan.transient_expert_staging_bytes
        );
        peak_transient_bytes = peak_transient_bytes.max(stats.peak_transient_bytes);
        routed_sinks.insert(*layer, sink);
        routed_stats.insert(*layer, stats);
    }

    ensure!(
        peak_transient_bytes as u64 <= sp.accounting.peak_transient_staging_bytes,
        "Spark rank {rank} overall transient peak ({peak_transient_bytes}) exceeded planned accounting ({})",
        sp.accounting.peak_transient_staging_bytes
    );

    Ok(StagedQwen4Fitq2SparkHost {
        rank,
        routed_sinks,
        routed_stats,
        peak_transient_bytes,
    })
}

/// Preplanned device weight arenas allocated once for one Qwen4 MoE FITQ 2.0 RTX rank.
pub struct Qwen4Fitq2RtxDeviceArenas<'a> {
    pub rank: usize,
    pub exact: Option<DeviceWeightArena<'a>>,
    pub dense: DeviceWeightArena<'a>,
    pub routed: BTreeMap<usize, DeviceWeightArena<'a>>,
}

impl<'a> Qwen4Fitq2RtxDeviceArenas<'a> {
    /// Allocate exact, dense, and onboarded routed device arenas for RTX `rank` before any
    /// weight streaming begins.
    pub fn allocate(
        device: Device<'a>,
        plan: &Qwen4Fitq2StagingPlan,
        rank: usize,
    ) -> Result<Self> {
        let layouts = rtx_rank_arena_layouts(plan, rank)?;
        let exact = layouts
            .exact
            .map(|layout| {
                DeviceWeightArena::new(device, layout, ArenaTag::weights("qwen4/fitq2/exact"))
            })
            .transpose()?;
        let dense = DeviceWeightArena::new(
            device,
            layouts.dense,
            ArenaTag::weights("qwen4/fitq2/dense"),
        )?;
        let mut routed = BTreeMap::new();
        for (layer, layout) in layouts.routed {
            let arena = DeviceWeightArena::new(
                device,
                layout,
                ArenaTag::experts("qwen4/fitq2/routed"),
            )?;
            routed.insert(layer, arena);
        }
        Ok(Self {
            rank,
            exact,
            dense,
            routed,
        })
    }
}

/// Preplanned device weight arenas allocated once for one Qwen4 MoE FITQ 2.0 Spark rank.
pub struct Qwen4Fitq2SparkDeviceArenas<'a> {
    pub rank: usize,
    pub routed: BTreeMap<usize, DeviceWeightArena<'a>>,
}

impl<'a> Qwen4Fitq2SparkDeviceArenas<'a> {
    /// Allocate all remote routed layer device arenas for Spark `rank` before streaming.
    pub fn allocate(
        device: Device<'a>,
        plan: &Qwen4Fitq2StagingPlan,
        rank: usize,
    ) -> Result<Self> {
        let layouts = spark_rank_arena_layouts(plan, rank)?;
        let mut routed = BTreeMap::new();
        for (layer, layout) in layouts.routed {
            let arena = DeviceWeightArena::new(
                device,
                layout,
                ArenaTag::experts("qwen4/fitq2/spark_routed"),
            )?;
            routed.insert(layer, arena);
        }
        Ok(Self { rank, routed })
    }
}

/// Completed device-resident staged weights for one Qwen4 MoE FITQ 2.0 RTX coordinator rank.
pub struct StagedQwen4Fitq2RtxDevice<'a> {
    pub rank: usize,
    pub exact_allocations: BTreeMap<String, Allocation<'a>>,
    pub exact_peak_transient_bytes: usize,
    /// Typed dense core weights (`CoreWeights`: `payload`, `suh`, `svh`) keyed by stem.
    pub dense_weights: BTreeMap<String, CoreWeights<'a>>,
    pub dense_stats: StagingStats,
    /// Onboarded routed MoE layer buffers (`StagedRoutedLayer`), keyed by layer index.
    pub routed_layers: BTreeMap<usize, StagedRoutedLayer<'a>>,
    pub peak_transient_bytes: usize,
}

/// Completed device-resident staged weights for one Qwen4 MoE FITQ 2.0 Spark rank.
pub struct StagedQwen4Fitq2SparkDevice<'a> {
    pub rank: usize,
    pub routed_layers: BTreeMap<usize, StagedRoutedLayer<'a>>,
    pub peak_transient_bytes: usize,
}

/// Stream one Qwen4 MoE RTX coordinator rank straight into preplanned [`DeviceWeightArena`]s
/// via `#1061` (`stage_exact_tensors`, `stage_dense_projections_to_device_arena`, and
/// `stage_routed_layer_to_device_arena`).
pub fn stage_rtx_rank_to_device_arenas<'a>(
    device: Device<'a>,
    snapshot: &Path,
    arenas: &'a Qwen4Fitq2RtxDeviceArenas<'a>,
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<StagedQwen4Fitq2RtxDevice<'a>> {
    ensure!(
        arenas.rank == rank,
        "RTX device arenas rank ({}) disagrees with staging rank {rank}",
        arenas.rank
    );
    let rp = resolve_rtx_rank_plan(plan, rank)?;
    rp.accounting.validate()?;

    // 1. Exact tensors straight into preplanned exact DeviceWeightArena.
    let (exact_allocations, exact_peak_transient_bytes) = match &arenas.exact {
        Some(arena) => {
            let mut sink = DeviceWeightArenaSink::new(device, arena)?;
            let peak = stage_exact_tensors(snapshot, rp.exact, &mut sink)?;
            let allocs = sink.into_allocations()?;
            let bound = planned_exact_transient_bytes(rp.exact);
            ensure!(
                peak as u64 <= bound,
                "RTX rank {rank} exact device upload transient peak ({peak}) exceeded planned bound ({bound})"
            );
            (allocs, peak)
        }
        None => {
            ensure!(
                rp.exact.is_empty(),
                "RTX rank {rank} missing exact DeviceWeightArena for {} exact tensors",
                rp.exact.len()
            );
            (BTreeMap::new(), 0)
        }
    };

    // 2. Dense keep-list projections (`fq6` / `plain8`) straight into dense DeviceWeightArena.
    let (dense_weights, dense_stats) = stage_dense_projections_to_device_arena(
        device,
        snapshot,
        &arenas.dense,
        rp.dense,
    )?;
    let dense_bound = dense_batch_peak_transient_bytes(rp.dense)?;
    ensure!(
        dense_stats.peak_transient_bytes as u64 <= dense_bound,
        "RTX rank {rank} dense device upload transient peak ({}) exceeded planned bound ({dense_bound})",
        dense_stats.peak_transient_bytes
    );

    // 3. Onboarded routed MoE layers straight into per-layer routed DeviceWeightArenas.
    let mut routed_layers = BTreeMap::new();
    let mut peak_transient_bytes = exact_peak_transient_bytes.max(dense_stats.peak_transient_bytes);
    for (layer, layer_plan) in rp.routed {
        let arena = arenas
            .routed
            .get(layer)
            .with_context(|| format!("missing RTX rank {rank} routed DeviceWeightArena for layer {layer}"))?;
        let staged = stage_routed_layer_to_device_arena(device, snapshot, arena, layer_plan)?;
        ensure!(
            staged.stats.peak_transient_bytes as u64 <= layer_plan.transient_expert_staging_bytes,
            "RTX rank {rank} layer {layer} routed device upload transient peak ({}) exceeded planned bound ({})",
            staged.stats.peak_transient_bytes,
            layer_plan.transient_expert_staging_bytes
        );
        peak_transient_bytes = peak_transient_bytes.max(staged.stats.peak_transient_bytes);
        routed_layers.insert(*layer, staged);
    }

    ensure!(
        peak_transient_bytes as u64 <= rp.accounting.peak_transient_staging_bytes,
        "RTX rank {rank} overall device upload transient peak ({peak_transient_bytes}) exceeded planned accounting ({})",
        rp.accounting.peak_transient_staging_bytes
    );

    Ok(StagedQwen4Fitq2RtxDevice {
        rank,
        exact_allocations,
        exact_peak_transient_bytes,
        dense_weights,
        dense_stats,
        routed_layers,
        peak_transient_bytes,
    })
}

/// Stream one Qwen4 MoE Spark rank's remote routed layers straight into preplanned
/// [`DeviceWeightArena`]s via `#1061`'s `stage_routed_layer_to_device_arena`.
pub fn stage_spark_rank_to_device_arenas<'a>(
    device: Device<'a>,
    snapshot: &Path,
    arenas: &'a Qwen4Fitq2SparkDeviceArenas<'a>,
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<StagedQwen4Fitq2SparkDevice<'a>> {
    ensure!(
        arenas.rank == rank,
        "Spark device arenas rank ({}) disagrees with staging rank {rank}",
        arenas.rank
    );
    let sp = resolve_spark_rank_plan(plan, rank)?;
    sp.accounting.validate()?;

    let mut routed_layers = BTreeMap::new();
    let mut peak_transient_bytes = 0usize;
    for (layer, layer_plan) in sp.routed {
        let arena = arenas
            .routed
            .get(layer)
            .with_context(|| format!("missing Spark rank {rank} routed DeviceWeightArena for layer {layer}"))?;
        let staged = stage_routed_layer_to_device_arena(device, snapshot, arena, layer_plan)?;
        ensure!(
            staged.stats.peak_transient_bytes as u64 <= layer_plan.transient_expert_staging_bytes,
            "Spark rank {rank} layer {layer} routed device upload transient peak ({}) exceeded planned bound ({})",
            staged.stats.peak_transient_bytes,
            layer_plan.transient_expert_staging_bytes
        );
        peak_transient_bytes = peak_transient_bytes.max(staged.stats.peak_transient_bytes);
        routed_layers.insert(*layer, staged);
    }

    ensure!(
        peak_transient_bytes as u64 <= sp.accounting.peak_transient_staging_bytes,
        "Spark rank {rank} overall device upload transient peak ({peak_transient_bytes}) exceeded planned accounting ({})",
        sp.accounting.peak_transient_staging_bytes
    );

    Ok(StagedQwen4Fitq2SparkDevice {
        rank,
        routed_layers,
        peak_transient_bytes,
    })
}

/// Fail-closed ABI-guarded staging entrypoint: verifies the installed C5/C6 FITQ 2.0
/// program bank (`fitq_srow_bytes == 4`, all 7 compact-core stage programs, and RTX/Spark
/// `v41_exl3.json` manifests), verifies strict binding between `plan`, `catalog`, `topology`,
/// `snapshot`, and the verified program bank, and ONLY then stages FITQ 2.0 weights into device
/// arenas.
///
/// Guarantees FITQ 2.0 staged weights can NEVER be loaded against pre-C5/C6 MC-FITQ kernels
/// (`fitq_srow_bytes == 2` / omitted) or against a mismatched staging plan / checkpoint.
#[allow(clippy::too_many_arguments)]
pub fn stage_rtx_rank_with_verified_bank<'a>(
    device: Device<'a>,
    snapshot: &Path,
    manifest_path: &Path,
    catalog: &Qwen4Fitq2Catalog,
    topology: &Qwen4Fitq2Topology,
    request: Request,
    spark_reply: SparkReplyFormat,
    rank_sms: &[usize],
    arenas: &'a Qwen4Fitq2RtxDeviceArenas<'a>,
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<(ProgramBankVerification, StagedQwen4Fitq2RtxDevice<'a>)> {
    let bank = verify_program_bank(
        catalog,
        topology,
        manifest_path,
        request,
        spark_reply,
        rank_sms,
    )
    .context("refusing to stage FITQ 2.0 weights without verified C5/C6 (fitq_srow_bytes=4) program bank")?;
    plan.verify_binding(catalog, topology, &bank)
        .context("refusing to stage FITQ 2.0 weights: staging plan does not match verified catalog/topology/program bank")?;
    let snap_view = CheckpointView::select(snapshot, CoreView::Original)
        .with_context(|| format!("refusing to stage FITQ 2.0 weights from invalid snapshot {}", snapshot.display()))?;
    let snap_manifest = snap_view
        .fitq2()
        .context("refusing to stage FITQ 2.0 weights: snapshot missing FITQ 2.0 manifest")?;
    ensure!(
        snap_manifest.weights_sha256 == catalog.weights_sha256,
        "refusing to stage FITQ 2.0 weights: snapshot checkpoint identity ({}) differs from verified catalog ({})",
        snap_manifest.weights_sha256,
        catalog.weights_sha256
    );
    let staged = stage_rtx_rank_to_device_arenas(device, snapshot, arenas, plan, rank)?;
    Ok((bank, staged))
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_io::formats::{
        dense_trellis::validate_fitq_input_signs,
        exl3_storage::{FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q4K6},
        fitq2::{
            restage_expert_n64_major_into, restage_expert_n64_major_to_input_major_into,
            stage_dense_packed_shard_into, stage_dense_plain8_shard_into, stage_fq4_tiles_into,
            stage_fq6_tiles_into, unpack_signs_f16, unstage_fq4_tiles_into, unstage_fq6_tiles_into,
        },
    };
    use cuteafd_loader_placement::{
        formats::fitq2::{DenseTileTransform, ExpertTileOrder, RoutedWordTransform},
        plan::fitq_prefill::Policy,
    };
    use cuteafd_loader_qwen4::{
        families::qwen4::fitq2::{
            test_fixture::{
                install_fitq2_program_bank, write_compact_qwen4_fitq2_patterned_snapshot,
                write_qwen4_fitq2_snapshot, Qwen4Fitq2FixtureSpec,
            },
            ResolvedFitq2Prefill, QWEN4_FITQ2_3BPW_PAIR, QWEN4_FITQ2_4BPW_PAIR,
        },
        placement::families::qwen4::moe_plan::MountMode,
    };

    fn assert_dense_host_matches_oracle(
        plan: &Qwen4Fitq2StagingPlan,
        rank: usize,
        staged: &StagedQwen4Fitq2RtxHost,
        raw_parts: &BTreeMap<String, Vec<u8>>,
    ) -> Result<()> {
        for p in &plan.rtx_dense[rank] {
            let got_trellis = staged.dense_sink.view_bytes(&format!("{}.trellis", p.stem))?;
            let got_suh = staged.dense_sink.view_bytes(&format!("{}.suh", p.stem))?;
            let got_svh = staged.dense_sink.view_bytes(&format!("{}.svh", p.stem))?;
            validate_fitq_input_signs(&p.stem, got_suh)?;
            validate_fitq_input_signs(&p.stem, got_svh)?;

            let want_suh = unpack_signs_f16(&raw_parts[&p.in_signs_part.tensor_name], p.global_shape[1])?;
            assert_eq!(got_suh, &want_suh[p.input_range.start * 2..p.input_range.end * 2]);
            let want_svh = unpack_signs_f16(&raw_parts[&p.out_signs_part.tensor_name], p.global_shape[0])?;
            let band = &p.output_bands[0];
            assert_eq!(got_svh, &want_svh[band.start * 2..band.end * 2]);

            // FP32 s_row tail verbatim (including negative scales per R8!).
            let raw_srow = &raw_parts[&p.s_row_part.tensor_name];
            let want_srow = &raw_srow[band.start * 4..band.end * 4];
            assert_eq!(&got_trellis[p.tiles_bytes..], want_srow);
            assert!(
                want_srow
                    .chunks_exact(4)
                    .any(|w| f32::from_le_bytes(w.try_into().unwrap()) < 0.0),
                "{}: fixture must exercise negative FITQ 2.0 FP32 s_row values",
                p.stem
            );

            let raw_w = &raw_parts[&p.weights_part.tensor_name];
            let mut want_tiles = vec![0u8; p.tiles_bytes];
            match p.tile_transform {
                DenseTileTransform::Plain8LaneOrder => {
                    stage_dense_plain8_shard_into(
                        raw_w,
                        p.global_shape,
                        p.side,
                        p.rank,
                        p.ranks,
                        &mut want_tiles,
                    )?;
                    assert_ne!(&got_trellis[..p.tiles_bytes], raw_w.as_slice());
                }
                DenseTileTransform::Fq6StagedOrder => {
                    stage_dense_packed_shard_into(
                        p.marker,
                        raw_w,
                        p.global_shape,
                        p.side,
                        p.rank,
                        p.ranks,
                        &mut want_tiles,
                    )?;
                    // Double-staging guard: staged once != planar and != double-staged!
                    let mut double_staged = vec![0u8; p.tiles_bytes];
                    stage_fq6_tiles_into(&got_trellis[..p.tiles_bytes], &mut double_staged)?;
                    assert_ne!(double_staged.as_slice(), &got_trellis[..p.tiles_bytes]);
                    assert_ne!(raw_w.as_slice(), &got_trellis[..p.tiles_bytes]);
                }
                DenseTileTransform::Fq4StagedOrder | DenseTileTransform::Planar => {
                    stage_dense_packed_shard_into(
                        p.marker,
                        raw_w,
                        p.global_shape,
                        p.side,
                        p.rank,
                        p.ranks,
                        &mut want_tiles,
                    )?;
                }
            }
            assert_eq!(&got_trellis[..p.tiles_bytes], want_tiles.as_slice(), "dense {}", p.stem);
        }
        Ok(())
    }

    fn assert_routed_host_matches_oracle(
        layer_plan: &cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging,
        sink: &HostArenaSink,
        raw_parts: &BTreeMap<String, Vec<u8>>,
    ) -> Result<()> {
        for proj in &layer_plan.projections {
            let dst_buf = sink.view_bytes(&proj.tiles_buffer)?;
            let got = &dst_buf[proj.tiles_offset..proj.tiles_offset + proj.tiles_bytes];

            let raw_w = &raw_parts[&proj.weights_part.tensor_name];
            let n_tiles_global = proj.global_shape[0] / 16;
            let tbytes = proj.tile_bytes;
            let mut planar = Vec::with_capacity(proj.tiles_bytes);
            for kt in proj.k_tile_range.clone() {
                let off = (kt * n_tiles_global + proj.n_tile_range.start) * tbytes;
                planar.extend_from_slice(&raw_w[off..off + proj.n_tile_range.len() * tbytes]);
            }
            assert_eq!(planar.len(), proj.tiles_bytes);

            let mut word_staged = vec![0u8; proj.tiles_bytes];
            match proj.word_transform {
                RoutedWordTransform::Fq6StagedOrder => {
                    stage_fq6_tiles_into(&planar, &mut word_staged)?;
                    let mut twice = vec![0u8; proj.tiles_bytes];
                    stage_fq6_tiles_into(&word_staged, &mut twice)?;
                    assert_ne!(word_staged, planar, "routed fq6 must not stay planar");
                    assert_ne!(twice, word_staged, "routed fq6 double-stage guard");
                }
                RoutedWordTransform::Fq4StagedOrder => {
                    stage_fq4_tiles_into(&planar, &mut word_staged)?;
                    let mut twice = vec![0u8; proj.tiles_bytes];
                    stage_fq4_tiles_into(&word_staged, &mut twice)?;
                    assert_ne!(word_staged, planar, "routed fq4 must not stay planar");
                    assert_ne!(twice, word_staged, "routed fq4 double-stage guard");
                }
                RoutedWordTransform::Planar => {
                    word_staged.copy_from_slice(&planar);
                }
            }

            let mut want = vec![0u8; proj.tiles_bytes];
            match proj.tile_order {
                ExpertTileOrder::InputMajor => want.copy_from_slice(&word_staged),
                ExpertTileOrder::N64Major => {
                    restage_expert_n64_major_into(
                        &word_staged,
                        proj.local_shape[0],
                        proj.local_shape[1],
                        tbytes,
                        &mut want,
                    )?;
                    let mut inv = vec![0u8; proj.tiles_bytes];
                    restage_expert_n64_major_to_input_major_into(
                        got,
                        proj.local_shape[0],
                        proj.local_shape[1],
                        tbytes,
                        &mut inv,
                    )?;
                    assert_eq!(inv, word_staged);
                    if proj.word_transform == RoutedWordTransform::Fq6StagedOrder {
                        let mut inv_planar = vec![0u8; proj.tiles_bytes];
                        unstage_fq6_tiles_into(&inv, &mut inv_planar)?;
                        assert_eq!(inv_planar, planar);
                    } else if proj.word_transform == RoutedWordTransform::Fq4StagedOrder {
                        let mut inv_planar = vec![0u8; proj.tiles_bytes];
                        unstage_fq4_tiles_into(&inv, &mut inv_planar)?;
                        assert_eq!(inv_planar, planar);
                    }
                }
            }
            assert_eq!(got, want.as_slice(), "routed {} {:?}", proj.record_name, proj.kind);

            // Verify FP32 s_row verbatim (including negative values).
            let srow_buf = sink.view_bytes(&proj.srow_buffer)?;
            let got_srow = &srow_buf[proj.srow_offset..proj.srow_offset + proj.row_scales_bytes];
            let raw_srow = &raw_parts[&proj.s_row_part.tensor_name];
            assert_eq!(
                got_srow,
                &raw_srow[proj.s_row_range.start * 4..proj.s_row_range.end * 4]
            );
        }
        Ok(())
    }

    #[test]
    fn qwen4_fitq2_host_streaming_covers_all_pairs_plain8_fused_and_1_2_4_8_sparks() -> Result<()> {
        let cases: &[(&str, Qwen4Fitq2FixtureSpec)] = &[
            ("fq6 + fq2p5+fq3p5 split", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR)),
            ("fq6 + fq3p5+fq4p5 split", Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR)),
            ("fq6 + flat fq3p5", Qwen4Fitq2FixtureSpec::for_flat(FITQ_Q2K3P5)),
            ("fq6 + fq4+fq6 fused gate_up", {
                let mut s = Qwen4Fitq2FixtureSpec::for_pair([4, FITQ_Q4K6]);
                s.fused_gate_up = true;
                s
            }),
            ("plain8 + fq2+fq3 split", {
                let mut s = Qwen4Fitq2FixtureSpec::for_pair([FITQ_FQ2, FITQ_FQ3]);
                s.core_code = "plain8";
                s
            }),
        ];

        for (label, spec) in cases {
            let dir = tempfile::tempdir()?;
            let (cfg, raw_parts) =
                write_compact_qwen4_fitq2_patterned_snapshot(dir.path(), 2, 4, 2, spec)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open_with_config(&view, cfg)?;

            // Test 1x RTX & 2x RTX all-local, plus 1/2/4/8 Sparks (EP2 x TP4 on 8 Sparks!),
            // across both InputMajor and N64Major tile orders.
            for (rtx, sparks, tile_order) in [
                (1usize, 0usize, ExpertTileOrder::InputMajor),
                (2, 0, ExpertTileOrder::N64Major),
                (1, 1, ExpertTileOrder::InputMajor),
                (1, 2, ExpertTileOrder::N64Major),
                (1, 4, ExpertTileOrder::InputMajor),
                (1, 8, ExpertTileOrder::N64Major),
            ] {
                let onboard = if sparks == 0 { catalog.geometry.layers } else { 0 };
                let topo = Qwen4Fitq2Topology::new(
                    rtx,
                    sparks,
                    onboard,
                    catalog.geometry.layers,
                    2048,
                    1,
                    64,
                    MountMode::DirectMount,
                )?;
                let prefill = ResolvedFitq2Prefill {
                    core: Policy::Exact,
                    rtx_routed: Policy::Exact,
                    spark_routed: topo.has_spark_layers().then_some(Policy::Exact),
                };
                let plan = Qwen4Fitq2StagingPlan::build(
                    &view,
                    &catalog,
                    &topo,
                    None,
                    prefill,
                    tile_order,
                )?;
                assert_eq!(plan.accounting.other_bytes, 0, "{label} rtx={rtx} sparks={sparks}");

                for rank in 0..rtx {
                    let staged = stage_rtx_rank_to_host(dir.path(), &plan, rank)?;
                    assert!(staged.dense_stats.sign_cache_hits > 0, "{label} rtx={rtx} rank={rank}");
                    assert_dense_host_matches_oracle(&plan, rank, &staged, &raw_parts)?;
                    if let Some(exact_sink) = &staged.exact_sink {
                        for t in &plan.rtx_exact[rank] {
                            assert_eq!(
                                exact_sink.view_bytes(&t.record_name)?,
                                raw_parts[&t.part.tensor_name].as_slice()
                            );
                        }
                    }
                    for (layer, layer_plan) in &plan.rtx_routed[rank] {
                        assert_routed_host_matches_oracle(
                            layer_plan,
                            &staged.routed_sinks[layer],
                            &raw_parts,
                        )?;
                    }
                }

                for rank in 0..sparks {
                    let staged = stage_spark_rank_to_host(dir.path(), &plan, rank)?;
                    for (layer, layer_plan) in &plan.spark_routed[rank] {
                        if sparks == 8 {
                            assert_eq!(layer_plan.experts, 2, "8-Spark EP2 x TP4 splits 4 experts -> 2/rank");
                            assert_eq!(layer_plan.local_intermediate, 128);
                        }
                        assert_routed_host_matches_oracle(
                            layer_plan,
                            &staged.routed_sinks[layer],
                            &raw_parts,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn qwen4_fitq2_device_arena_upload_matches_host_oracle_via_lifetime_fixture() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        let cases: &[(&str, Qwen4Fitq2FixtureSpec, usize, usize, ExpertTileOrder)] = &[
            (
                "rtx1 fq6 + fq2p5+fq3p5 InputMajor",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
                1,
                0,
                ExpertTileOrder::InputMajor,
            ),
            (
                "rtx2 plain8 + fq4+fq6 fused N64Major",
                {
                    let mut s = Qwen4Fitq2FixtureSpec::for_pair([4, FITQ_Q4K6]);
                    s.core_code = "plain8";
                    s.fused_gate_up = true;
                    s
                },
                2,
                0,
                ExpertTileOrder::N64Major,
            ),
            (
                "sparks8 EP2xTP4 fq6 + fq3p5+fq4p5 N64Major",
                Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_4BPW_PAIR),
                1,
                8,
                ExpertTileOrder::N64Major,
            ),
        ];

        for (label, spec, rtx, sparks, tile_order) in cases {
            let dir = tempfile::tempdir_in(fixture.directory())?;
            let (cfg, _) =
                write_compact_qwen4_fitq2_patterned_snapshot(dir.path(), 2, 4, 2, spec)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Qwen4Fitq2Catalog::open_with_config(&view, cfg)?;
            let onboard = if *sparks == 0 { catalog.geometry.layers } else { 0 };
            let topo = Qwen4Fitq2Topology::new(
                *rtx,
                *sparks,
                onboard,
                catalog.geometry.layers,
                2048,
                1,
                64,
                MountMode::DirectMount,
            )?;
            let prefill = ResolvedFitq2Prefill {
                core: Policy::Exact,
                rtx_routed: Policy::Exact,
                spark_routed: topo.has_spark_layers().then_some(Policy::Exact),
            };
            let plan =
                Qwen4Fitq2StagingPlan::build(&view, &catalog, &topo, None, prefill, *tile_order)?;

            // Stage RTX ranks into real `DeviceWeightArena`s and compare D2H byte-for-byte with HostArenaSink.
            for rank in 0..*rtx {
                let host = stage_rtx_rank_to_host(dir.path(), &plan, rank)?;
                let arenas = Qwen4Fitq2RtxDeviceArenas::allocate(device, &plan, rank)?;
                let dev = stage_rtx_rank_to_device_arenas(device, dir.path(), &arenas, &plan, rank)?;
                assert_eq!(dev.peak_transient_bytes, host.peak_transient_bytes, "{label} rtx rank {rank}");
                assert_eq!(dev.dense_weights.len(), plan.rtx_dense[rank].len());

                if let Some(host_exact) = &host.exact_sink {
                    for t in &plan.rtx_exact[rank] {
                        let buf = dev.exact_allocations[&t.record_name].buffer;
                        let mut got = vec![0u8; buf.bytes];
                        library.copy_d2h_quiescent(&mut got, buf)?;
                        assert_eq!(got, host_exact.view_bytes(&t.record_name)?, "{label} exact {}", t.record_name);
                    }
                }
                for p in &plan.rtx_dense[rank] {
                    let w = &dev.dense_weights[&p.stem];
                    for (suffix, buf) in [
                        ("trellis", w.payload.buffer),
                        ("suh", w.suh.buffer),
                        ("svh", w.svh.buffer),
                    ] {
                        let mut got = vec![0u8; buf.bytes];
                        library.copy_d2h_quiescent(&mut got, buf)?;
                        assert_eq!(
                            got,
                            host.dense_sink.view_bytes(&format!("{}.{suffix}", p.stem))?,
                            "{label} dense {}.{suffix}",
                            p.stem
                        );
                    }
                }
                for (layer, layer_plan) in &plan.rtx_routed[rank] {
                    let staged_layer = &dev.routed_layers[layer];
                    let host_layer = &host.routed_sinks[layer];
                    for (buf_name, _) in &layer_plan.arena_regions {
                        let buf = staged_layer.buffer(buf_name)?;
                        let mut got = vec![0u8; buf.bytes];
                        library.copy_d2h_quiescent(&mut got, buf)?;
                        assert_eq!(got, host_layer.view_bytes(buf_name)?, "{label} rtx routed L{layer} {buf_name}");
                    }
                }
            }

            // Stage Spark ranks (including rank 0 and rank 7 of 8-Spark EP2 x TP4!) into DeviceWeightArenas.
            let sample_sparks: Vec<usize> = if *sparks == 8 {
                vec![0, 4, 7]
            } else {
                (0..*sparks).collect()
            };
            for rank in sample_sparks {
                let host = stage_spark_rank_to_host(dir.path(), &plan, rank)?;
                let arenas = Qwen4Fitq2SparkDeviceArenas::allocate(device, &plan, rank)?;
                let dev =
                    stage_spark_rank_to_device_arenas(device, dir.path(), &arenas, &plan, rank)?;
                assert_eq!(dev.peak_transient_bytes, host.peak_transient_bytes, "{label} spark rank {rank}");
                for (layer, layer_plan) in &plan.spark_routed[rank] {
                    let staged_layer = &dev.routed_layers[layer];
                    let host_layer = &host.routed_sinks[layer];
                    for (buf_name, _) in &layer_plan.arena_regions {
                        let buf = staged_layer.buffer(buf_name)?;
                        let mut got = vec![0u8; buf.bytes];
                        library.copy_d2h_quiescent(&mut got, buf)?;
                        assert_eq!(got, host_layer.view_bytes(buf_name)?, "{label} spark{rank} L{layer} {buf_name}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn verified_bank_guard_refuses_pre_c5_c6_mc_fitq_program_bank_before_staging() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        // Real 40-layer Qwen4-35B-A3B checkpoint, catalog, topology, staging plan, and arenas
        // (2x RTX + 2 Sparks, onboard=0; rank 1 holds layers 20..40 dense core + exact norms,
        // keeping the verified bank and staged plan on the exact same 40-layer geometry).
        let full_snap = tempfile::tempdir_in(fixture.directory())?;
        write_qwen4_fitq2_snapshot(
            full_snap.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let full_view = CheckpointView::select(full_snap.path(), CoreView::Original)?;
        let full_catalog = Qwen4Fitq2Catalog::open(&full_view)?;
        let topo = Qwen4Fitq2Topology::new(2, 2, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
        let full_plan = Qwen4Fitq2StagingPlan::build(
            &full_view,
            &full_catalog,
            &topo,
            None,
            ResolvedFitq2Prefill {
                core: Policy::Int8,
                rtx_routed: Policy::Exact,
                spark_routed: Some(Policy::Exact),
            },
            ExpertTileOrder::InputMajor,
        )?;
        let arenas = Qwen4Fitq2RtxDeviceArenas::allocate(device, &full_plan, 1)?;

        // 1. Pre-C5/C6 dense `fitq_srow_bytes = 2` bank -> MUST refuse fail-closed!
        let old_dense_bank = tempfile::tempdir()?;
        let old_dense_manifest = install_fitq2_program_bank(
            old_dense_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            2, // pre-C5/C6 FP16 row scales!
            true,
        )?;
        let err = stage_rtx_rank_with_verified_bank(
            device,
            full_snap.path(),
            &old_dense_manifest,
            &full_catalog,
            &topo,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
            &arenas,
            &full_plan,
            1,
        )
        .err()
        .context("pre-C5/C6 fitq_srow_bytes=2 bank must be refused")?;
        let msg = format!("{err:#}");
        assert!(
            msg.contains("fitq_srow_bytes=4") && msg.contains("row-scale width"),
            "unexpected error for pre-C5/C6 dense bank: {msg}"
        );

        // 2. Pre-C5/C6 routed `v41_exl3.json` with `fitq_srow_bytes = 2` -> MUST refuse fail-closed!
        let old_routed_bank = tempfile::tempdir()?;
        let old_routed_manifest = install_fitq2_program_bank(
            old_routed_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let pkg = full_catalog.package_name();
        let routed_json_path = old_routed_bank
            .path()
            .join("exl3")
            .join(&pkg)
            .join("tp2-rank0/m128/v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&routed_json_path)?)?;
        doc["fitq_srow_bytes"] = serde_json::json!(2);
        std::fs::write(&routed_json_path, serde_json::to_vec(&doc)?)?;
        let err = stage_rtx_rank_with_verified_bank(
            device,
            full_snap.path(),
            &old_routed_manifest,
            &full_catalog,
            &topo,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
            &arenas,
            &full_plan,
            1,
        )
        .err()
        .context("pre-C5/C6 routed fitq_srow_bytes=2 bank must be refused")?;
        let msg = format!("{err:#}");
        assert!(
            msg.contains("Fitq") && msg.contains("FitqF32"),
            "unexpected error for pre-C5/C6 routed bank: {msg}"
        );

        // 3. Verified `fitq_srow_bytes = 4` bank passes the gate and stages the SAME 40-layer plan cleanly!
        let good_bank = tempfile::tempdir()?;
        let good_manifest = install_fitq2_program_bank(
            good_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;
        let (verified, staged) = stage_rtx_rank_with_verified_bank(
            device,
            full_snap.path(),
            &good_manifest,
            &full_catalog,
            &topo,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
            &arenas,
            &full_plan,
            1,
        )?;
        assert_eq!(verified.package_name, pkg);
        assert_eq!(staged.rank, 1);
        assert_eq!(staged.dense_weights.len(), full_plan.rtx_dense[1].len());
        assert_eq!(staged.exact_allocations.len(), full_plan.rtx_exact[1].len());
        Ok(())
    }

    /// Review #3758 Finding 3: a verified 40-layer program bank must refuse a mismatched 2-layer
    /// staging plan, a plan with a mismatched resolved prefill policy, a mismatched topology, or a
    /// mismatched on-disk snapshot directory.
    #[test]
    fn verified_bank_guard_refuses_mismatched_plan_geometry_and_policy() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        let full_snap = tempfile::tempdir_in(fixture.directory())?;
        write_qwen4_fitq2_snapshot(
            full_snap.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let full_view = CheckpointView::select(full_snap.path(), CoreView::Original)?;
        let full_catalog = Qwen4Fitq2Catalog::open(&full_view)?;
        let full_topo_1rtx =
            Qwen4Fitq2Topology::new(1, 2, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;
        let full_topo_2rtx =
            Qwen4Fitq2Topology::new(2, 2, 0, 40, 2752, 3, 64, MountMode::DirectMount)?;

        let good_bank = tempfile::tempdir()?;
        let good_manifest = install_fitq2_program_bank(
            good_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            4,
            true,
        )?;

        // 1. Verified 40-layer bank MUST refuse a mismatched 2-layer staging plan!
        let compact_dir = tempfile::tempdir_in(fixture.directory())?;
        let (cfg, _) = write_compact_qwen4_fitq2_patterned_snapshot(
            compact_dir.path(),
            2,
            4,
            1,
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let compact_view = CheckpointView::select(compact_dir.path(), CoreView::Original)?;
        let compact_cat = Qwen4Fitq2Catalog::open_with_config(&compact_view, cfg)?;
        let compact_topo =
            Qwen4Fitq2Topology::new(1, 2, 0, 2, 2048, 1, 64, MountMode::DirectMount)?;
        let compact_plan = Qwen4Fitq2StagingPlan::build(
            &compact_view,
            &compact_cat,
            &compact_topo,
            None,
            ResolvedFitq2Prefill {
                core: Policy::Int8,
                rtx_routed: Policy::Exact,
                spark_routed: Some(Policy::Exact),
            },
            ExpertTileOrder::InputMajor,
        )?;
        let compact_arenas = Qwen4Fitq2RtxDeviceArenas::allocate(device, &compact_plan, 0)?;

        let err = stage_rtx_rank_with_verified_bank(
            device,
            compact_dir.path(),
            &good_manifest,
            &full_catalog,
            &full_topo_1rtx,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
            &compact_arenas,
            &compact_plan,
            0,
        )
        .err()
        .context("40-layer verified bank must refuse mismatched 2-layer plan")?;
        let msg = format!("{err:#}");
        assert!(
            msg.contains("staging plan does not match verified catalog/topology/program bank"),
            "unexpected mismatch error: {msg}"
        );

        // 2. Verified 40-layer bank (Request::Auto -> core Policy::Int8) MUST refuse a 40-layer
        //    plan built with mismatched resolved_prefill (core Policy::Exact).
        let exact_prefill_plan = Qwen4Fitq2StagingPlan::build(
            &full_view,
            &full_catalog,
            &full_topo_2rtx,
            None,
            ResolvedFitq2Prefill {
                core: Policy::Exact,
                rtx_routed: Policy::Exact,
                spark_routed: Some(Policy::Exact),
            },
            ExpertTileOrder::InputMajor,
        )?;
        let arenas_r1 = Qwen4Fitq2RtxDeviceArenas::allocate(device, &exact_prefill_plan, 1)?;
        let err = stage_rtx_rank_with_verified_bank(
            device,
            full_snap.path(),
            &good_manifest,
            &full_catalog,
            &full_topo_2rtx,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
            &arenas_r1,
            &exact_prefill_plan,
            1,
        )
        .err()
        .context("mismatched resolved_prefill must be refused")?;
        assert!(
            format!("{err:#}").contains("resolved prefill policy"),
            "unexpected prefill mismatch error: {err:#}"
        );

        // 3. Valid 40-layer plan MUST still refuse a mismatched on-disk snapshot directory.
        let matched_plan = Qwen4Fitq2StagingPlan::build(
            &full_view,
            &full_catalog,
            &full_topo_2rtx,
            None,
            ResolvedFitq2Prefill {
                core: Policy::Int8,
                rtx_routed: Policy::Exact,
                spark_routed: Some(Policy::Exact),
            },
            ExpertTileOrder::InputMajor,
        )?;
        let err = stage_rtx_rank_with_verified_bank(
            device,
            compact_dir.path(),
            &good_manifest,
            &full_catalog,
            &full_topo_2rtx,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
            &arenas_r1,
            &matched_plan,
            1,
        )
        .err()
        .context("mismatched on-disk snapshot directory must be refused")?;
        assert!(
            format!("{err:#}").contains("snapshot checkpoint identity"),
            "unexpected snapshot identity error: {err:#}"
        );
        Ok(())
    }

    /// Review #3758 Finding 1: truncated or mismatched per-rank vectors on `Qwen4Fitq2StagingPlan`
    /// must return clean `Err` across ALL RTX & Spark layout, host-staging, device-arena
    /// allocation, and device-upload entrypoints without panicking.
    #[test]
    fn truncated_or_mismatched_per_rank_plan_vectors_return_err_without_panicking() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        let dir = tempfile::tempdir_in(fixture.directory())?;
        let (cfg, _) = write_compact_qwen4_fitq2_patterned_snapshot(
            dir.path(),
            2,
            4,
            1,
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open_with_config(&view, cfg)?;
        let topo = Qwen4Fitq2Topology::new(2, 2, 1, 2, 2048, 1, 64, MountMode::DirectMount)?;
        let prefill = ResolvedFitq2Prefill {
            core: Policy::Exact,
            rtx_routed: Policy::Exact,
            spark_routed: Some(Policy::Exact),
        };
        let valid_plan = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo,
            None,
            prefill,
            ExpertTileOrder::InputMajor,
        )?;
        let valid_rtx_arenas_r1 = Qwen4Fitq2RtxDeviceArenas::allocate(device, &valid_plan, 1)?;
        let valid_spark_arenas_r1 = Qwen4Fitq2SparkDeviceArenas::allocate(device, &valid_plan, 1)?;

        // Truncate each RTX per-rank vector independently while keeping the others at len 2.
        for (label, mutate) in [
            ("rtx_exact truncated", Box::new(|p: &mut Qwen4Fitq2StagingPlan| { p.rtx_exact.pop(); }) as Box<dyn Fn(&mut Qwen4Fitq2StagingPlan)>),
            ("rtx_dense truncated", Box::new(|p: &mut Qwen4Fitq2StagingPlan| { p.rtx_dense.pop(); })),
            ("rtx_routed truncated", Box::new(|p: &mut Qwen4Fitq2StagingPlan| { p.rtx_routed.pop(); })),
            ("rtx_accounting truncated", Box::new(|p: &mut Qwen4Fitq2StagingPlan| { p.rtx_accounting.pop(); })),
        ] {
            let mut bad = valid_plan.clone();
            mutate(&mut bad);
            for rank in [0usize, 1] {
                assert!(
                    rtx_rank_arena_layouts(&bad, rank).is_err(),
                    "{label} rank={rank}: rtx_rank_arena_layouts must return Err"
                );
                assert!(
                    stage_rtx_rank_to_host(dir.path(), &bad, rank).is_err(),
                    "{label} rank={rank}: stage_rtx_rank_to_host must return Err"
                );
                assert!(
                    Qwen4Fitq2RtxDeviceArenas::allocate(device, &bad, rank).is_err(),
                    "{label} rank={rank}: Qwen4Fitq2RtxDeviceArenas::allocate must return Err"
                );
            }
            assert!(
                stage_rtx_rank_to_device_arenas(device, dir.path(), &valid_rtx_arenas_r1, &bad, 1)
                    .is_err(),
                "{label}: stage_rtx_rank_to_device_arenas must return Err"
            );
        }

        // Truncate each Spark per-rank vector independently while keeping the other at len 2.
        for (label, mutate) in [
            ("spark_routed truncated", Box::new(|p: &mut Qwen4Fitq2StagingPlan| { p.spark_routed.pop(); }) as Box<dyn Fn(&mut Qwen4Fitq2StagingPlan)>),
            ("spark_accounting truncated", Box::new(|p: &mut Qwen4Fitq2StagingPlan| { p.spark_accounting.pop(); })),
        ] {
            let mut bad = valid_plan.clone();
            mutate(&mut bad);
            for rank in [0usize, 1] {
                assert!(
                    spark_rank_arena_layouts(&bad, rank).is_err(),
                    "{label} rank={rank}: spark_rank_arena_layouts must return Err"
                );
                assert!(
                    stage_spark_rank_to_host(dir.path(), &bad, rank).is_err(),
                    "{label} rank={rank}: stage_spark_rank_to_host must return Err"
                );
                assert!(
                    Qwen4Fitq2SparkDeviceArenas::allocate(device, &bad, rank).is_err(),
                    "{label} rank={rank}: Qwen4Fitq2SparkDeviceArenas::allocate must return Err"
                );
            }
            assert!(
                stage_spark_rank_to_device_arenas(
                    device,
                    dir.path(),
                    &valid_spark_arenas_r1,
                    &bad,
                    1,
                )
                .is_err(),
                "{label}: stage_spark_rank_to_device_arenas must return Err"
            );
        }
        Ok(())
    }
}
