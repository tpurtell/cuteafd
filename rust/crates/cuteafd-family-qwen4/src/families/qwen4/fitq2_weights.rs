//! Qwen4 MoE native FITQ 2.0 streaming weight staging wired onto `#1061`
//! (`cuteafd_daemon_shared::shared::fitq2_staging`).
//!
//! Streams exact (`Kind::Exact`), dense keep-list (`fq6` / `plain8`, `CoreSplit::Whole`),
//! and routed MoE (`fq2p5+fq3p5`, `fq3p5+fq4p5`, flat `fq3p5`, `fq4+fq6`, `fq2+fq3`, etc.,
//! both split `gate/up` and fused `gate_up`, `1/2` RTX and `1/2/4/8` Sparks including
//! EP2 x TP4 on 8 Sparks) directly into preplanned `HostArenaSink` or `DeviceWeightArena`
//! views using bounded transient scratch (`peak_transient_bytes <= planned`), zero
//! whole-projection host `Vec`s, zero resident overhead, and zero double-staging.

#[path = "fitq2_dense_push.rs"]
pub mod dense_push;

use super::weights::{
    Qwen4Head, Qwen4Layer, Qwen4Weights, SplitWeights, COMPACT_PROJECTIONS, PREFIX,
};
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
    token_io::{EmbedPlacement, EmbedSource, TokenEmbedding},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{memory_layout::ArenaTag, DType, SparkReplyFormat};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::{
    formats::fitq2::{
        dense_batch_peak_transient_bytes, dense_staging_arena_layout, resident_accounting,
        DenseProjectionStaging, ExactTensorStaging, PhysicalPart, ResidentAccounting,
        RoutedLayerStaging, EXACT_STREAM_CHUNK_BYTES,
    },
    plan::{
        checkpoint::{CheckpointView, CoreView},
        fitq_prefill::Request,
    },
    serving_capacity::WeightArenaLayout,
};
use cuteafd_loader_qwen4::families::qwen4::{
    fitq2::{
        fitq2_exact_view_key, plan_fitq2_exact_coordinator_arenas, verify_program_bank,
        Fitq2ExactIndex, ProgramBankVerification, Qwen4Fitq2Catalog, Qwen4Fitq2StagingPlan,
        Qwen4Fitq2ExactCoordinatorSpec,
        Qwen4Fitq2Topology,
    },
    resident, Qwen4Attention, Qwen4Config,
};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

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
    preflight_rtx_rank_accounting(plan, rank, &rp)?;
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
    preflight_spark_rank_accounting(rank, &sp)?;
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

fn preflight_rtx_rank_accounting(
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
    rp: &ValidatedRtxRankPlan<'_>,
) -> Result<()> {
    rp.accounting.validate()?;
    let expected = plan.recompute_rtx_accounting(rank)?;
    ensure!(
        *rp.accounting == expected,
        "RTX rank {rank} resident/transient accounting ({:?}) disagrees with recomputed descriptor \
         accounting ({expected:?})",
        rp.accounting
    );
    Ok(())
}

fn preflight_spark_rank_accounting(rank: usize, sp: &ValidatedSparkRankPlan<'_>) -> Result<()> {
    sp.accounting.validate()?;
    let routed_refs: Vec<&RoutedLayerStaging> = sp.routed.iter().map(|(_, l)| l).collect();
    let expected = resident_accounting(&[], &[], &routed_refs)?;
    ensure!(
        *sp.accounting == expected,
        "Spark rank {rank} resident/transient accounting ({:?}) disagrees with recomputed descriptor \
         accounting ({expected:?})",
        sp.accounting
    );
    Ok(())
}

fn verify_device_arena_matches_layout(
    label: &str,
    device: Device<'_>,
    arena: &DeviceWeightArena<'_>,
    expected: &WeightArenaLayout,
) -> Result<()> {
    let alloc = arena.allocation();
    ensure!(
        alloc.device.id == device.id && std::ptr::eq(alloc.device.library, device.library),
        "{label}: device arena belongs to device {} (expected device {})",
        alloc.device.id,
        device.id
    );
    ensure!(
        arena.layout() == expected,
        "{label}: supplied DeviceWeightArena layout (id={}, bytes={}, views={}) differs from \
         planned layout (id={}, bytes={}, views={})",
        arena.layout().id(),
        arena.layout().bytes(),
        arena.layout().views().len(),
        expected.id(),
        expected.bytes(),
        expected.views().len()
    );
    ensure!(
        alloc.raw_buffer().bytes == expected.bytes() && alloc.buffer.bytes == expected.view_bytes(),
        "{label}: physical allocation extent ({} / {}) differs from planned layout ({} / {})",
        alloc.raw_buffer().bytes,
        alloc.buffer.bytes,
        expected.bytes(),
        expected.view_bytes()
    );
    Ok(())
}

/// Preflight every supplied RTX device arena (`exact`, `dense`, and the complete planned set
/// of onboarded `routed` layer arenas) plus recomputed rank accounting BEFORE the first H2D
/// upload so any rejected input leaves all device arenas completely untouched.
fn preflight_rtx_device_arenas(
    device: Device<'_>,
    arenas: &Qwen4Fitq2RtxDeviceArenas<'_>,
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
    rp: &ValidatedRtxRankPlan<'_>,
) -> Result<()> {
    ensure!(
        arenas.rank == rank,
        "RTX device arenas rank ({}) disagrees with staging rank {rank}",
        arenas.rank
    );
    preflight_rtx_rank_accounting(plan, rank, rp)?;
    let expected = build_rtx_rank_arena_layouts(rank, rp)?;

    match (&arenas.exact, &expected.exact) {
        (Some(arena), Some(layout)) => verify_device_arena_matches_layout(
            &format!("RTX rank {rank} exact arena"),
            device,
            arena,
            layout,
        )?,
        (None, None) => {}
        (None, Some(layout)) => bail!(
            "RTX rank {rank} missing required exact DeviceWeightArena (planned {} bytes, {} views)",
            layout.bytes(),
            layout.views().len()
        ),
        (Some(arena), None) => bail!(
            "RTX rank {rank} supplied unexpected exact DeviceWeightArena (id={}, {} bytes) when \
             rank plan owns zero exact tensors",
            arena.layout().id(),
            arena.layout().bytes()
        ),
    }

    verify_device_arena_matches_layout(
        &format!("RTX rank {rank} dense arena"),
        device,
        &arenas.dense,
        &expected.dense,
    )?;

    ensure!(
        arenas.routed.len() == expected.routed.len()
            && arenas.routed.keys().eq(expected.routed.keys()),
        "RTX rank {rank} routed DeviceWeightArena layers ({:?}) differ from planned layers ({:?})",
        arenas.routed.keys().copied().collect::<Vec<_>>(),
        expected.routed.keys().copied().collect::<Vec<_>>()
    );
    for (layer, expected_layout) in &expected.routed {
        let arena = arenas.routed.get(layer).with_context(|| {
            format!("missing RTX rank {rank} routed DeviceWeightArena for layer {layer}")
        })?;
        verify_device_arena_matches_layout(
            &format!("RTX rank {rank} routed layer {layer} arena"),
            device,
            arena,
            expected_layout,
        )?;
    }

    Ok(())
}

/// Preflight every supplied Spark routed layer arena plus recomputed rank accounting BEFORE
/// the first H2D upload so any rejected input leaves all device arenas completely untouched.
fn preflight_spark_device_arenas(
    device: Device<'_>,
    arenas: &Qwen4Fitq2SparkDeviceArenas<'_>,
    rank: usize,
    sp: &ValidatedSparkRankPlan<'_>,
) -> Result<()> {
    ensure!(
        arenas.rank == rank,
        "Spark device arenas rank ({}) disagrees with staging rank {rank}",
        arenas.rank
    );
    preflight_spark_rank_accounting(rank, sp)?;
    let expected = build_spark_rank_arena_layouts(rank, sp)?;

    ensure!(
        arenas.routed.len() == expected.routed.len()
            && arenas.routed.keys().eq(expected.routed.keys()),
        "Spark rank {rank} routed DeviceWeightArena layers ({:?}) differ from planned layers ({:?})",
        arenas.routed.keys().copied().collect::<Vec<_>>(),
        expected.routed.keys().copied().collect::<Vec<_>>()
    );
    for (layer, expected_layout) in &expected.routed {
        let arena = arenas.routed.get(layer).with_context(|| {
            format!("missing Spark rank {rank} routed DeviceWeightArena for layer {layer}")
        })?;
        verify_device_arena_matches_layout(
            &format!("Spark rank {rank} routed layer {layer} arena"),
            device,
            arena,
            expected_layout,
        )?;
    }

    Ok(())
}

/// Stream one Qwen4 MoE RTX coordinator rank straight into preplanned [`DeviceWeightArena`]s
/// via `#1061` (`stage_exact_tensors`, `stage_dense_projections_to_device_arena`, and
/// `stage_routed_layer_to_device_arena`).
///
/// Preflights rank accounting and every supplied device arena (`exact`, `dense`, and all
/// planned onboarded `routed` layers) before issuing the first H2D upload so rejected inputs
/// leave every arena untouched.
pub fn stage_rtx_rank_to_device_arenas<'a>(
    device: Device<'a>,
    snapshot: &Path,
    arenas: &'a Qwen4Fitq2RtxDeviceArenas<'a>,
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<StagedQwen4Fitq2RtxDevice<'a>> {
    let rp = resolve_rtx_rank_plan(plan, rank)?;
    preflight_rtx_device_arenas(device, arenas, plan, rank, &rp)?;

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
        None => (BTreeMap::new(), 0),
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
///
/// Preflights rank accounting and every supplied Spark routed layer arena before issuing the
/// first H2D upload so rejected inputs leave every arena untouched.
pub fn stage_spark_rank_to_device_arenas<'a>(
    device: Device<'a>,
    snapshot: &Path,
    arenas: &'a Qwen4Fitq2SparkDeviceArenas<'a>,
    plan: &Qwen4Fitq2StagingPlan,
    rank: usize,
) -> Result<StagedQwen4Fitq2SparkDevice<'a>> {
    let sp = resolve_spark_rank_plan(plan, rank)?;
    preflight_spark_device_arenas(device, arenas, rank, &sp)?;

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

/// Fail-closed ABI-guarded staging entrypoint:
/// 1. Verifies the installed C5/C6 FITQ 2.0 program bank (`fitq_abi == 1`, all 7
///    compact-core stage programs, dense `fq6`/`plain8` programs, and RTX/Spark
///    `v41_exl3.json` manifests).
/// 2. Opens `snapshot` via [`CheckpointView::select`] (`CoreView::Original`), validating
///    `config.json`, `fitq_manifest.json`, `model.safetensors.index.json`, optional
///    `cuteafd.json`, and every safetensors shard header.
/// 3. Runs canonical whole-plan structural binding (`plan.verify_binding`): verifies
///    `snapshot`'s declared manifest identity (`fitq_manifest.json` `weights_sha256`),
///    metadata fingerprint (`CheckpointView::fingerprint`), and safetensors shard-header
///    tensor inventory against the trusted `catalog`, then re-derives the canonical
///    [`Qwen4Fitq2StagingPlan`] from `(snap_view, catalog, topology, bank)` and checks exact
///    structural equality across every rank's `rtx_exact`, `rtx_dense`, `rtx_routed`,
///    `spark_routed`, and recomputed `resident_accounting`.
/// 4. Preflights every supplied device arena (`exact`, `dense`, and all planned onboarded
///    `routed` layers) against the verified rank plan BEFORE issuing the first H2D upload so
///    any rejected call leaves every arena untouched.
///
/// **Scope of snapshot identity verification:** rank staging verifies declared manifest
/// identity (`fitq_manifest.json` `weights_sha256`), checkpoint metadata digests, and
/// safetensors shard-header tensor inventory/layout binding against the trusted
/// [`Qwen4Fitq2Catalog`] without re-hashing multi-GiB shard payloads on every rank load.
/// Cryptographic integrity verification of raw shard payload bytes against `weights_sha256`
/// is performed by checkpoint publication/verification outside rank staging (consistent with
/// `cuteafd-loader-io/src/formats/fitq2/integrity.rs`).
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
    .context("refusing to stage FITQ 2.0 weights without verified C5/C6 (fitq_abi=1) program bank")?;
    let snap_view = CheckpointView::select(snapshot, CoreView::Original)
        .with_context(|| format!("refusing to stage FITQ 2.0 weights from invalid snapshot {}", snapshot.display()))?;
    plan.verify_binding(&snap_view, catalog, topology, &bank)
        .context("refusing to stage FITQ 2.0 weights: staging plan does not match verified catalog/topology/program bank")?;
    let staged = stage_rtx_rank_to_device_arenas(device, snapshot, arenas, plan, rank)?;
    Ok((bank, staged))
}

/// Preplanned per-RTX-rank dense (`fq6` / `plain8`) and exact coordinator [`DeviceWeightArena`]s
/// allocated once BEFORE any FITQ 2.0 H2D weight streaming begins.
pub struct Qwen4Fitq2CoreArenas<'a> {
    pub dense: Vec<DeviceWeightArena<'a>>,
    pub exact: Vec<DeviceWeightArena<'a>>,
    pub embedding_bytes: usize,
}

impl<'a> Qwen4Fitq2CoreArenas<'a> {
    pub fn allocate(
        devices: &[Device<'a>],
        view: &CheckpointView,
        cfg: &Qwen4Config,
        plan: &Qwen4Fitq2StagingPlan,
        owners: &[usize],
        include_gpu_embedding: bool,
    ) -> Result<Self> {
        plan.validate_rank_vectors()?;
        ensure!(
            devices.len() == plan.topology.rtx_ranks,
            "Qwen4 FITQ 2.0 core arena device count ({}) != topology.rtx_ranks ({})",
            devices.len(),
            plan.topology.rtx_ranks
        );
        let (exact_layouts, embedding_bytes) = plan_fitq2_exact_coordinator_arenas(
            view,
            cfg,
            owners,
            devices.len(),
            include_gpu_embedding,
        )?;
        let mut dense = Vec::with_capacity(devices.len());
        let mut exact = Vec::with_capacity(devices.len());
        for (rank, &device) in devices.iter().enumerate() {
            let dense_layout = dense_staging_arena_layout(
                format!("qwen4moe:fitq2.core.rtx{rank}.weights"),
                &plan.rtx_dense[rank],
            )?;
            dense.push(DeviceWeightArena::new(
                device,
                dense_layout,
                ArenaTag::weights("qwen4/fitq2/dense"),
            )?);
            exact.push(DeviceWeightArena::new(
                device,
                exact_layouts[rank].clone(),
                ArenaTag::weights("qwen4/fitq2/exact"),
            )?);
        }
        Ok(Self {
            dense,
            exact,
            embedding_bytes,
        })
    }
}

/// Completed live native FITQ 2.0 coordinator core mount (dense `fq6`/`plain8` keep-list +
/// exact coordinator operands + GPU `TokenEmbedding`), with ZERO legacy `Exl3Catalog` and
/// single-representation compact residency verified.
pub struct MountedFitq2Core<'a> {
    pub embedding: TokenEmbedding<'a>,
    pub model_weights: Qwen4Weights<'a>,
    pub dense_peak_transient_bytes: usize,
    pub exact_peak_transient_bytes: usize,
}

struct ExactStreamUploader<'a> {
    committed: Option<&'a Qwen4Fitq2ExactCoordinatorSpec>,
    snapshot: &'a Path,
    files: HashMap<String, File>,
    raw_buf: Vec<u8>,
    f32_buf: Vec<u8>,
    peak_transient_bytes: usize,
}

impl<'a> ExactStreamUploader<'a> {
    fn new(snapshot: &'a Path, committed: Option<&'a Qwen4Fitq2ExactCoordinatorSpec>) -> Self {
        Self {
            committed,
            snapshot,
            files: HashMap::new(),
            raw_buf: Vec::new(),
            f32_buf: Vec::new(),
            peak_transient_bytes: 0,
        }
    }

    fn read_chunk(&mut self, part: &PhysicalPart, rel_offset: u64, len: usize) -> Result<()> {
        if self.raw_buf.len() < len {
            self.raw_buf.resize(len, 0);
        }
        if !self.files.contains_key(&part.shard) {
            let path = self.snapshot.join(&part.shard);
            let file = File::open(&path)
                .with_context(|| format!("opening FITQ 2.0 exact shard {}", path.display()))?;
            self.files.insert(part.shard.clone(), file);
        }
        let file = self.files.get_mut(&part.shard).expect("opened exact shard");
        file.seek(SeekFrom::Start(part.byte_offset.checked_add(rel_offset).context("exact read offset overflow")?))
            .with_context(|| format!("seeking {} in {}", part.tensor_name, part.shard))?;
        file.read_exact(&mut self.raw_buf[..len])
            .with_context(|| format!("reading {} from {}", part.tensor_name, part.shard))?;
        self.peak_transient_bytes = self
            .peak_transient_bytes
            .max(self.raw_buf.len().saturating_add(self.f32_buf.len()));
        Ok(())
    }

    fn copy_part_into(
        &mut self,
        device: Device<'_>,
        part: &PhysicalPart,
        dst: &Allocation<'_>,
        dst_offset: usize,
    ) -> Result<usize> {
        let total = usize::try_from(part.byte_length)
            .with_context(|| format!("{}: exact part size overflow", part.tensor_name))?;
        let mut copied = 0usize;
        while copied < total {
            let step = (total - copied).min(EXACT_STREAM_CHUNK_BYTES);
            self.read_chunk(part, copied as u64, step)?;
            let slice = CuteafdDeviceBuffer {
                // SAFETY: `dst_offset + copied + step <= dst.buffer.bytes` is checked by arena layout.
                ptr: unsafe { dst.buffer.ptr.cast::<u8>().add(dst_offset + copied) }.cast(),
                bytes: step,
                ..dst.buffer
            };
            device.library.copy_h2d(slice, &self.raw_buf[..step])?;
            copied += step;
        }
        Ok(total)
    }

    fn load_bf16<'b>(
        &mut self,
        device: Device<'b>,
        arena: &DeviceWeightArena<'b>,
        exact: &Fitq2ExactIndex<'_>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Allocation<'b>> {
        let (part, raw_len) = exact.bf16_exact(name, expected_shape)?;
        let extent = resident::native_operand_bytes(raw_len);
        let alloc = arena.view(name, extent)?;
        if self.committed.is_some() { return Ok(alloc); }
        if extent > raw_len {
            device.library.cuda_zero_bytes(alloc.buffer, alloc.buffer.bytes)?;
        }
        self.copy_part_into(device, part, &alloc, 0)?;
        Ok(alloc)
    }

    fn load_rows_bf16<'b>(
        &mut self,
        device: Device<'b>,
        arena: &DeviceWeightArena<'b>,
        exact: &Fitq2ExactIndex<'_>,
        specs: &[(String, [usize; 2])],
    ) -> Result<Allocation<'b>> {
        let raw_len = exact.rows_bf16_bytes(specs)?;
        let extent = resident::native_operand_bytes(raw_len);
        let view_name = fitq2_exact_view_key(specs);
        let alloc = arena.view(&view_name, extent)?;
        if self.committed.is_some() { return Ok(alloc); }
        if extent > raw_len {
            device.library.cuda_zero_bytes(alloc.buffer, alloc.buffer.bytes)?;
        }
        let mut at = 0usize;
        for (name, expected_shape) in specs {
            let (part, _) = exact.bf16_exact(name, expected_shape)?;
            at += self.copy_part_into(device, part, &alloc, at)?;
        }
        ensure!(at == raw_len, "{view_name}: row concat byte count mismatch");
        Ok(alloc)
    }

    fn load_f32<'b>(
        &mut self,
        device: Device<'b>,
        arena: &DeviceWeightArena<'b>,
        exact: &Fitq2ExactIndex<'_>,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Allocation<'b>> {
        let (dtype, part, raw_len, f32_len) = exact.f32_exact(name, expected_shape)?;
        let extent = resident::native_operand_bytes(f32_len);
        let alloc = arena.view(name, extent)?;
        if self.committed.is_some() { return Ok(alloc); }
        if extent > f32_len {
            device.library.cuda_zero_bytes(alloc.buffer, alloc.buffer.bytes)?;
        }
        match dtype {
            DType::F32 => {
                self.copy_part_into(device, part, &alloc, 0)?;
            }
            DType::Bf16 => {
                ensure!(raw_len % 2 == 0, "{name}: odd BF16 byte length {raw_len}");
                let max_raw_chunk = (EXACT_STREAM_CHUNK_BYTES / 3).max(2) & !1;
                let mut done = 0usize;
                while done < raw_len {
                    let step = (raw_len - done).min(max_raw_chunk);
                    self.read_chunk(part, done as u64, step)?;
                    let out_bytes = step * 2;
                    if self.f32_buf.len() < out_bytes {
                        self.f32_buf.resize(out_bytes, 0);
                    }
                    for (idx, chunk) in self.raw_buf[..step].chunks_exact(2).enumerate() {
                        let bits = u32::from(u16::from_le_bytes([chunk[0], chunk[1]])) << 16;
                        self.f32_buf[idx * 4..idx * 4 + 4].copy_from_slice(&bits.to_le_bytes());
                    }
                    self.peak_transient_bytes = self
                        .peak_transient_bytes
                        .max(self.raw_buf.len().saturating_add(self.f32_buf.len()));
                    let slice = CuteafdDeviceBuffer {
                        // SAFETY: `done * 2 + out_bytes <= f32_len <= alloc.buffer.bytes`.
                        ptr: unsafe { alloc.buffer.ptr.cast::<u8>().add(done * 2) }.cast(),
                        bytes: out_bytes,
                        ..alloc.buffer
                    };
                    device.library.copy_h2d(slice, &self.f32_buf[..out_bytes])?;
                    done += step;
                }
            }
            _ => unreachable!(),
        }
        Ok(alloc)
    }

    fn load_ple_scale<'b>(
        &mut self,
        device: Device<'b>,
        arena: &DeviceWeightArena<'b>,
        exact: &Fitq2ExactIndex<'_>,
        p: &str,
    ) -> Result<Allocation<'b>> {
        let alloc = arena.view(&format!("{p}.ple.scale"), 256)?;
        if let Some(spec) = self.committed {
            // Match the packed recipe's physical/unit choice against the
            // validated scalar and table dtype without rereading the payload.
            ensure!(exact.ple_scale_exact(p)?.is_some() == spec.ple_scale_record(p).is_some(),
                "FITQ PLE scale provenance mismatch for {p}");
            return Ok(alloc);
        }
        let mut initial = [0u8; 256];
        let scalar = match exact.ple_scale_exact(p)? {
            None => 1.0f32,
            Some((dtype, part)) => match dtype {
                DType::F32 => {
                    self.read_chunk(part, 0, 4)?;
                    f32::from_le_bytes(self.raw_buf[..4].try_into().unwrap())
                }
                DType::Bf16 => {
                    self.read_chunk(part, 0, 2)?;
                    f32::from_bits(
                        u32::from(u16::from_le_bytes([self.raw_buf[0], self.raw_buf[1]])) << 16,
                    )
                }
                _ => unreachable!(),
            },
        };
        initial[..4].copy_from_slice(&scalar.to_le_bytes());
        device.library.copy_h2d(alloc.buffer, &initial)?;
        Ok(alloc)
    }
}

/// Mount all Qwen4 MoE native FITQ 2.0 dense keep-list (`fq6`/`plain8`, FP32 `s_row`,
/// single-owner `#1061` streaming), exact coordinator operands (norms, HC mixers, GDN `w_ba`
/// and F32-widened `conv_w`/`a_log`/`dt_bias`, router `gate`, `shared.w_gate`, optional PLE
/// exact operands), and GPU `TokenEmbedding` into preplanned [`Qwen4Fitq2CoreArenas`] with
/// ZERO legacy `Exl3Catalog` and ZERO retained dense/planar copies.
#[allow(clippy::too_many_arguments)]
pub fn mount_fitq2_core_and_exact<'a>(
    library: &'a NativeLibrary,
    devices: &[Device<'a>],
    arenas: &'a Qwen4Fitq2CoreArenas<'a>,
    view: &CheckpointView,
    cfg: &Qwen4Config,
    plan: &Qwen4Fitq2StagingPlan,
    owners: &[usize],
    embed_source: EmbedSource,
) -> Result<MountedFitq2Core<'a>> {
    plan.validate_rank_vectors()?;
    ensure!(devices.len() == plan.topology.rtx_ranks, "FITQ device count mismatch");
    assemble_core(library, devices, arenas, view, cfg, &plan.rtx_dense, owners,
        CoreSource::Mount(embed_source))
}

enum CoreSource<'v> {
    Mount(EmbedSource),
    Committed(EmbedSource, &'v Qwen4Fitq2ExactCoordinatorSpec),
}

impl CoreSource<'_> {
    fn with_embedding<'a, T>(
        self,
        library: &'a NativeLibrary,
        arenas: &Qwen4Fitq2CoreArenas<'a>,
        assemble: impl FnOnce() -> Result<T>,
    ) -> Result<(TokenEmbedding<'a>, T)> {
        match self {
            Self::Mount(source) => TokenEmbedding::load_with(
                library, source, EmbedPlacement::Gpu, assemble,
                |name, bytes| arenas.exact[0].view(name, bytes),
            ),
            Self::Committed(source, _) => {
                let owner = arenas.exact[0].view("embedding.table", arenas.embedding_bytes)?;
                Ok((TokenEmbedding::committed_bf16(source, owner)?, assemble()?))
            }
        }
    }
}

// All typed views retain their backing allocations independently of the
// arena containers. Only the mounted path may populate those allocations.
fn assemble_core<'a>(
    library: &'a NativeLibrary,
    devices: &[Device<'a>],
    arenas: &Qwen4Fitq2CoreArenas<'a>,
    view: &CheckpointView,
    cfg: &Qwen4Config,
    dense: &[Vec<DenseProjectionStaging>],
    owners: &[usize],
    source: CoreSource<'_>,
) -> Result<MountedFitq2Core<'a>> {
    let committed = match &source {
        CoreSource::Mount(_) => None,
        CoreSource::Committed(_, spec) => Some(*spec),
    };
    ensure!(
        !devices.is_empty() && dense.len() == devices.len()
            && arenas.dense.len() == devices.len()
            && arenas.exact.len() == devices.len()
            && owners.len() == cfg.layers
            && owners.iter().all(|&rank| rank < devices.len()),
        "Qwen4 FITQ 2.0 core mount rank/owner mismatch"
    );
    let exact = Fitq2ExactIndex::from_view(view, cfg.layers)?;
    let h = cfg.hidden;
    let hc = cfg.hc_width();
    let hc_lowrank = cfg.hc_lowrank;
    let _entry = devices[0].enter()?;

    let (embedding, (model_weights, dense_peak_transient_bytes, exact_peak_transient_bytes)) =
        source.with_embedding(
            library,
            arenas,
            || {
                let _scope = cuteafd_ffi::memory_ledger::scope("weights");
                let mut dense_by_rank: Vec<BTreeMap<String, CoreWeights<'a>>> =
                    Vec::with_capacity(devices.len());
                let mut dense_peak = 0usize;
                for (rank, &device) in devices.iter().enumerate() {
                    if committed.is_some() {
                        let arena = &arenas.dense[rank];
                        let mut allocations = arena.layout().views().iter()
                            .map(|(name, region)| Ok((name.clone(), arena.view(name, region.bytes())?)))
                            .collect::<Result<BTreeMap<_, _>>>()?;
                        dense_by_rank.push(crate::shared::fitq2_staging::take_dense_weights(
                            &dense[rank], &mut allocations,
                        )?);
                        ensure!(allocations.is_empty(), "unclaimed FITQ dense views on rank {rank}");
                        continue;
                    }
                    let (staged, stats) = device.run(|| {
                        stage_dense_projections_to_device_arena(
                            device,
                            view.snapshot(),
                            &arenas.dense[rank],
                            &dense[rank],
                        )
                    })?;
                    let bound = dense_batch_peak_transient_bytes(&dense[rank])?;
                    ensure!(
                        stats.peak_transient_bytes as u64 <= bound,
                        "Qwen4 FITQ 2.0 RTX rank {rank} dense staging peak ({}) exceeded bound ({bound})",
                        stats.peak_transient_bytes
                    );
                    dense_peak = dense_peak.max(stats.peak_transient_bytes);
                    dense_by_rank.push(staged);
                }

                let mut uploader = ExactStreamUploader::new(view.snapshot(), committed);
                let mixer = devices[0].run(|| -> Result<[Allocation<'a>; 3]> {
                    let mp = format!("{PREFIX}hyper_connection_mixer");
                    Ok([
                        uploader.load_bf16(
                            devices[0],
                            &arenas.exact[0],
                            &exact,
                            &format!("{mp}.hc_norm.weight"),
                            &[hc],
                        )?,
                        uploader.load_bf16(
                            devices[0],
                            &arenas.exact[0],
                            &exact,
                            &format!("{mp}.input_mix_weight_down.weight"),
                            &[hc_lowrank, hc],
                        )?,
                        uploader.load_bf16(
                            devices[0],
                            &arenas.exact[0],
                            &exact,
                            &format!("{mp}.input_mix_weight_up.weight"),
                            &[hc, hc_lowrank],
                        )?,
                    ])
                })?;

                let lm_head = dense_by_rank[0]
                    .remove("lm_head")
                    .context("Qwen4 FITQ 2.0 rank 0 dense arena missing lm_head")?;
                let head = Qwen4Head::Trellis(lm_head);

                let mut layers = Vec::with_capacity(cfg.layers);
                for (layer, &owner) in owners.iter().enumerate() {
                    let device = devices[owner];
                    let exact_arena = &arenas.exact[owner];
                    let p = format!("{PREFIX}layers.{layer}");
                    let attention = cfg.attention[layer];

                    let ops = device.run(|| -> Result<HashMap<&'static str, Allocation<'a>>> {
                        let mut ops = HashMap::new();
                        for (site, names) in [
                            ("attn_hyper_connection", ["attn.norm", "attn.w_di", "attn.w_up"]),
                            ("mlp_hyper_connection", ["mlp.norm", "mlp.w_di", "mlp.w_up"]),
                        ] {
                            let sp = format!("{p}.{site}");
                            ops.insert(
                                names[0],
                                uploader.load_bf16(
                                    device,
                                    exact_arena,
                                    &exact,
                                    &format!("{sp}.hc_norm.weight"),
                                    &[hc],
                                )?,
                            );
                            ops.insert(
                                names[1],
                                uploader.load_rows_bf16(
                                    device,
                                    exact_arena,
                                    &exact,
                                    &[
                                        (
                                            format!("{sp}.input_mix_weight_down.weight"),
                                            [hc_lowrank, hc],
                                        ),
                                        (
                                            format!("{sp}.block_inject_weight.weight"),
                                            [cfg.hc_count, hc],
                                        ),
                                    ],
                                )?,
                            );
                            ops.insert(
                                names[2],
                                uploader.load_bf16(
                                    device,
                                    exact_arena,
                                    &exact,
                                    &format!("{sp}.input_mix_weight_up.weight"),
                                    &[hc, hc_lowrank],
                                )?,
                            );
                        }

                        match attention {
                            Qwen4Attention::Gdn => {
                                let a = |leaf: &str| format!("{p}.linear_attn.{leaf}");
                                ops.insert(
                                    "w_ba",
                                    uploader.load_rows_bf16(
                                        device,
                                        exact_arena,
                                        &exact,
                                        &[
                                            (a("in_proj_b.weight"), [cfg.gdn_value_heads, h]),
                                            (a("in_proj_a.weight"), [cfg.gdn_value_heads, h]),
                                        ],
                                    )?,
                                );
                                ops.insert(
                                    "conv_w",
                                    uploader.load_f32(
                                        device,
                                        exact_arena,
                                        &exact,
                                        &a("conv1d.weight"),
                                        &[cfg.gdn_conv_width(), 1, cfg.conv_kernel],
                                    )?,
                                );
                                ops.insert(
                                    "a_log",
                                    uploader.load_f32(
                                        device,
                                        exact_arena,
                                        &exact,
                                        &a("A_log"),
                                        &[cfg.gdn_value_heads],
                                    )?,
                                );
                                ops.insert(
                                    "dt_bias",
                                    uploader.load_f32(
                                        device,
                                        exact_arena,
                                        &exact,
                                        &a("dt_bias"),
                                        &[cfg.gdn_value_heads],
                                    )?,
                                );
                                ops.insert(
                                    "norm_w",
                                    uploader.load_bf16(
                                        device,
                                        exact_arena,
                                        &exact,
                                        &a("norm.weight"),
                                        &[cfg.gdn_head_dim],
                                    )?,
                                );
                            }
                            Qwen4Attention::Full => {
                                let a = |leaf: &str| format!("{p}.self_attn.{leaf}");
                                ops.insert(
                                    "q_norm",
                                    uploader.load_bf16(
                                        device,
                                        exact_arena,
                                        &exact,
                                        &a("q_norm.weight"),
                                        &[cfg.head_dim],
                                    )?,
                                );
                                ops.insert(
                                    "k_norm",
                                    uploader.load_bf16(
                                        device,
                                        exact_arena,
                                        &exact,
                                        &a("k_norm.weight"),
                                        &[cfg.head_dim],
                                    )?,
                                );
                                ops.insert(
                                    "iq_norm",
                                    uploader.load_bf16(
                                        device,
                                        exact_arena,
                                        &exact,
                                        &a("indexer.q_layernorm.weight"),
                                        &[cfg.index_head_dim],
                                    )?,
                                );
                                ops.insert(
                                    "ik_norm",
                                    uploader.load_bf16(
                                        device,
                                        exact_arena,
                                        &exact,
                                        &a("indexer.k_layernorm.weight"),
                                        &[cfg.index_head_dim],
                                    )?,
                                );
                            }
                        }

                        ops.insert(
                            "gate",
                            uploader.load_bf16(
                                device,
                                exact_arena,
                                &exact,
                                &format!("{p}.mlp.gate.weight"),
                                &[cfg.experts, h],
                            )?,
                        );
                        ops.insert(
                            "shared.w_gate",
                            uploader.load_bf16(
                                device,
                                exact_arena,
                                &exact,
                                &format!("{p}.mlp.shared_expert_gate.weight"),
                                &[1, h],
                            )?,
                        );

                        if cfg.ple_layers.contains(&layer) {
                            let e = |leaf: &str| format!("{p}.ple.{leaf}");
                            ops.insert(
                                "ple.w_kv",
                                uploader.load_rows_bf16(
                                    device,
                                    exact_arena,
                                    &exact,
                                    &[
                                        (e("key_proj.weight"), [hc, cfg.ple_dim]),
                                        (e("value_proj.weight"), [h, cfg.ple_dim]),
                                    ],
                                )?,
                            );
                            ops.insert(
                                "ple.norm_key",
                                uploader.load_bf16(
                                    device,
                                    exact_arena,
                                    &exact,
                                    &e("norm_key.weight"),
                                    &[hc],
                                )?,
                            );
                            ops.insert(
                                "ple.norm_query",
                                uploader.load_bf16(
                                    device,
                                    exact_arena,
                                    &exact,
                                    &e("norm_query.weight"),
                                    &[hc],
                                )?,
                            );
                            ops.insert(
                                "ple.norm_conv",
                                uploader.load_bf16(
                                    device,
                                    exact_arena,
                                    &exact,
                                    &e("norm_conv.weight"),
                                    &[hc],
                                )?,
                            );
                            ops.insert(
                                "ple.conv_w",
                                uploader.load_f32(
                                    device,
                                    exact_arena,
                                    &exact,
                                    &e("conv1d.weight"),
                                    &[hc, 1, cfg.ple_conv],
                                )?,
                            );
                            ops.insert(
                                "ple.scale",
                                uploader.load_ple_scale(device, exact_arena, &exact, &p)?,
                            );
                        }
                        Ok(ops)
                    })?;

                    let mut split = BTreeMap::new();
                    let short_names: &[&str] = match attention {
                        Qwen4Attention::Gdn => {
                            &["qkv", "z", "out", "shared.gate", "shared.up", "shared.down"]
                        }
                        Qwen4Attention::Full => &[
                            "q",
                            "k",
                            "v",
                            "index_qk",
                            "o",
                            "shared.gate",
                            "shared.up",
                            "shared.down",
                        ],
                    };
                    for &short in short_names {
                        let (_, leaf) = COMPACT_PROJECTIONS
                            .iter()
                            .find(|(name, _)| *name == short)
                            .expect("Qwen4 compact projection name");
                        let stem = format!("{p}.{leaf}");
                        let weights = dense_by_rank[owner].remove(&stem).with_context(|| {
                            format!("Qwen4 FITQ 2.0 rank {owner} dense arena missing {stem}")
                        })?;
                        split.insert(short, SplitWeights::Trellis(weights));
                    }

                    layers.push(Qwen4Layer::from_fitq2_parts(attention, ops, split)?);
                }

                for (rank, remaining) in dense_by_rank.iter().enumerate() {
                    ensure!(
                        remaining.is_empty(),
                        "Qwen4 FITQ 2.0 rank {rank} left unconsumed dense projections: {:?}",
                        remaining.keys().collect::<Vec<_>>()
                    );
                }

                let model_weights = Qwen4Weights {
                    layers,
                    peer_layers: Vec::new(),
                    mixer,
                    head,
                    mtp: None,
                };
                model_weights.check_compact_residency()?;
                let exact_peak = uploader.peak_transient_bytes;
                Ok((model_weights, dense_peak, exact_peak))
            },
        )?;

    embedding.validate_residency(devices[0].id, u64::try_from(arenas.embedding_bytes)?)?;
    Ok(MountedFitq2Core {
        embedding,
        model_weights,
        dense_peak_transient_bytes,
        exact_peak_transient_bytes,
    })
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

        // 1. Unsupported dense `fitq_abi = 2` bank -> MUST refuse fail-closed!
        let old_dense_bank = tempfile::tempdir()?;
        let old_dense_manifest = install_fitq2_program_bank(
            old_dense_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            2, // unsupported FITQ ABI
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
        .context("pre-C5/C6 fitq_abi=2 bank must be refused")?;
        let msg = format!("{err:#}");
        assert!(
            msg.contains("fitq_abi=1") && msg.contains("fitq_abi mismatch"),
            "unexpected error for pre-C5/C6 dense bank: {msg}"
        );

        // 2. Routed `v41_exl3.json` with unsupported `fitq_abi = 2` -> MUST refuse fail-closed!
        let old_routed_bank = tempfile::tempdir()?;
        let old_routed_manifest = install_fitq2_program_bank(
            old_routed_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let pkg = full_catalog.package_name();
        let routed_json_path = old_routed_bank
            .path()
            .join("exl3")
            .join(&pkg)
            .join("tp2-rank0/m128/v41_exl3.json");
        let mut doc: serde_json::Value = serde_json::from_slice(&std::fs::read(&routed_json_path)?)?;
        doc["fitq_abi"] = serde_json::json!(2);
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
        .context("pre-C5/C6 routed fitq_abi=2 bank must be refused")?;
        let msg = format!("{err:#}");
        assert!(
            msg.contains("FitqF32") && msg.contains("fitq_abi"),
            "unexpected error for pre-C5/C6 routed bank: {msg}"
        );

        // 3. Verified `fitq_abi = 1` bank passes the gate and stages the SAME 40-layer plan cleanly!
        let good_bank = tempfile::tempdir()?;
        let good_manifest = install_fitq2_program_bank(
            good_bank.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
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
            1,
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

        // 3. Valid 40-layer plan MUST still refuse a mismatched on-disk snapshot directory
        //    (manifest identity `weights_sha256` and checkpoint metadata/shard-header inventory
        //    binding; raw shard payload integrity is verified outside rank staging).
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
            format!("{err:#}").contains("snapshot manifest identity"),
            "unexpected snapshot manifest identity error: {err:#}"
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

    fn poison_arena_view(
        device: Device<'_>,
        arena: &DeviceWeightArena<'_>,
        view_name: &str,
        max_bytes: usize,
        sentinel: u8,
    ) -> Result<usize> {
        let view = arena
            .layout()
            .view(view_name)
            .with_context(|| format!("missing arena view {view_name}"))?;
        let alloc = arena.view(view_name, view.bytes())?;
        let len = view.bytes().min(max_bytes);
        let mut dst = alloc.buffer;
        dst.bytes = len;
        let pattern = vec![sentinel; len];
        device.run(|| device.library.copy_h2d(dst, &pattern))?;
        Ok(len)
    }

    fn assert_arena_view_sentinel(
        device: Device<'_>,
        arena: &DeviceWeightArena<'_>,
        view_name: &str,
        len: usize,
        sentinel: u8,
        context: &str,
    ) -> Result<()> {
        let view = arena
            .layout()
            .view(view_name)
            .with_context(|| format!("missing arena view {view_name}"))?;
        let alloc = arena.view(view_name, view.bytes())?;
        let mut src = alloc.buffer;
        src.bytes = len;
        let mut got = vec![0u8; len];
        device.library.copy_d2h_quiescent(&mut got, src)?;
        ensure!(
            got.iter().all(|&b| b == sentinel),
            "{context}: arena view {view_name} was modified despite rejection"
        );
        Ok(())
    }

    /// Review #3762 Findings #1, #2, #3, #4, and #5:
    /// - Supplied device arenas (`exact`, `dense`, and the complete planned set of `routed`
    ///   layers) MUST be preflighted before the first H2D upload so missing/wrong-sized/extra
    ///   arenas return `Err` while leaving poisoned sentinel bytes in `exact`, `dense`, and
    ///   surviving `routed` arenas completely untouched.
    /// - Tampered plan accounting (stale transient bound), swapped exact source tensors,
    ///   tampered dense source parts, swapped same-layout routed layer descriptors, and
    ///   same-`weights_sha256` shard-header offset drift MUST all fail BEFORE the first upload
    ///   and leave every arena's sentinel bytes untouched.
    #[test]
    fn verified_bank_preflights_all_arenas_and_rejects_tampered_plans_leaving_arenas_untouched(
    ) -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 3 << 30)?;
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
        // 2x RTX + 2 Sparks with 2 onboarded routed layers (layers 0 and 1 on RTX) so rank 1
        // owns exact norms (layers 20..40), dense core (layers 20..40), AND 2 routed layers.
        let topo = Qwen4Fitq2Topology::new(2, 2, 2, 40, 2752, 3, 64, MountMode::DirectMount)?;
        let bank_dir = tempfile::tempdir()?;
        let good_manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let valid_plan = Qwen4Fitq2StagingPlan::build(
            &full_view,
            &full_catalog,
            &topo,
            None,
            ResolvedFitq2Prefill {
                core: Policy::Int8,
                rtx_routed: Policy::Int8,
                spark_routed: Some(Policy::Exact),
            },
            ExpertTileOrder::InputMajor,
        )?;

        const SENTINEL: u8 = 0xA5;
        let full_arenas = Qwen4Fitq2RtxDeviceArenas::allocate(device, &valid_plan, 1)?;
        let exact_views: Vec<String> = valid_plan.rtx_exact[1]
            .iter()
            .map(|t| t.record_name.clone())
            .collect();
        let first_dense = &valid_plan.rtx_dense[1][0].stem;
        let last_dense = &valid_plan.rtx_dense[1].last().unwrap().stem;
        let dense_sample_views = [
            format!("{first_dense}.trellis"),
            format!("{first_dense}.suh"),
            format!("{first_dense}.svh"),
            format!("{last_dense}.trellis"),
            format!("{last_dense}.suh"),
            format!("{last_dense}.svh"),
        ];
        let routed_sample_views = ["tier0_w13", "descriptor_map", "dummy_scales", "unit_scales"];

        let poison_rtx_arenas = |arenas: &Qwen4Fitq2RtxDeviceArenas<'_>| -> Result<(Vec<(String, usize)>, Vec<(String, usize)>, Vec<(usize, String, usize)>)> {
            let mut exact_lens = Vec::new();
            if let Some(exact_arena) = &arenas.exact {
                for name in &exact_views {
                    let len = poison_arena_view(device, exact_arena, name, usize::MAX, SENTINEL)?;
                    exact_lens.push((name.clone(), len));
                }
            }
            let mut dense_lens = Vec::new();
            for name in &dense_sample_views {
                let len = poison_arena_view(device, &arenas.dense, name, 4096, SENTINEL)?;
                dense_lens.push((name.clone(), len));
            }
            let mut routed_lens = Vec::new();
            for (&layer, arena) in &arenas.routed {
                for &vname in &routed_sample_views {
                    if arena.layout().view(vname).is_some() {
                        let len = poison_arena_view(device, arena, vname, 4096, SENTINEL)?;
                        routed_lens.push((layer, vname.to_owned(), len));
                    }
                }
            }
            Ok((exact_lens, dense_lens, routed_lens))
        };

        let assert_rtx_untouched = |arenas: &Qwen4Fitq2RtxDeviceArenas<'_>,
                                    exact_lens: &[(String, usize)],
                                    dense_lens: &[(String, usize)],
                                    routed_lens: &[(usize, String, usize)],
                                    ctx: &str|
         -> Result<()> {
            if let Some(exact_arena) = &arenas.exact {
                for (name, len) in exact_lens {
                    assert_arena_view_sentinel(device, exact_arena, name, *len, SENTINEL, ctx)?;
                }
            }
            for (name, len) in dense_lens {
                assert_arena_view_sentinel(device, &arenas.dense, name, *len, SENTINEL, ctx)?;
            }
            for (layer, vname, len) in routed_lens {
                assert_arena_view_sentinel(
                    device,
                    &arenas.routed[layer],
                    vname,
                    *len,
                    SENTINEL,
                    ctx,
                )?;
            }
            Ok(())
        };

        let (exact_lens, dense_lens, routed_lens) = poison_rtx_arenas(&full_arenas)?;

        // --- Finding #1: stale transient bound in `rtx_accounting` leaves arenas untouched ---
        {
            let mut stale = valid_plan.clone();
            stale.rtx_accounting[1].peak_transient_staging_bytes -= 1;
            let err = stage_rtx_rank_with_verified_bank(
                device,
                full_snap.path(),
                &good_manifest,
                &full_catalog,
                &topo,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188, 188],
                &full_arenas,
                &stale,
                1,
            )
            .err()
            .context("stale rtx_accounting transient bound must be refused")?;
            assert!(format!("{err:#}").contains("RTX rank 1 resident/transient accounting"), "{err:#}");
            assert_rtx_untouched(&full_arenas, &exact_lens, &dense_lens, &routed_lens, "stale accounting")?;
        }

        // --- Finding #3: swapped same-sized exact source tensor leaves arenas untouched ---
        {
            let mut swapped_exact = valid_plan.clone();
            let i0 = swapped_exact.rtx_exact[1]
                .iter()
                .position(|t| t.record_name == "model.language_model.layers.20.attn_hyper_connection.hc_norm.weight")
                .context("missing layer 20 hc_norm exact staging entry")?;
            let i1 = swapped_exact.rtx_exact[1]
                .iter()
                .position(|t| t.record_name == "model.language_model.layers.21.attn_hyper_connection.hc_norm.weight")
                .context("missing layer 21 hc_norm exact staging entry")?;
            assert_eq!(
                swapped_exact.rtx_exact[1][i0].part.byte_length,
                swapped_exact.rtx_exact[1][i1].part.byte_length
            );
            swapped_exact.rtx_exact[1][i0].part = swapped_exact.rtx_exact[1][i1].part.clone();
            let err = stage_rtx_rank_with_verified_bank(
                device,
                full_snap.path(),
                &good_manifest,
                &full_catalog,
                &topo,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188, 188],
                &full_arenas,
                &swapped_exact,
                1,
            )
            .err()
            .context("swapped exact source tensor must be refused")?;
            assert!(format!("{err:#}").contains("RTX rank 1 exact staging entry"), "{err:#}");
            assert_rtx_untouched(&full_arenas, &exact_lens, &dense_lens, &routed_lens, "swapped exact")?;
        }

        // --- Finding #4: swapped same-layout routed layers & tampered dense source part ---
        {
            let mut swapped_routed = valid_plan.clone();
            let l0 = swapped_routed.rtx_routed[1][0].1.clone();
            let l1 = swapped_routed.rtx_routed[1][1].1.clone();
            swapped_routed.rtx_routed[1][0].1 = l1;
            swapped_routed.rtx_routed[1][1].1 = l0;
            let err = stage_rtx_rank_with_verified_bank(
                device,
                full_snap.path(),
                &good_manifest,
                &full_catalog,
                &topo,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188, 188],
                &full_arenas,
                &swapped_routed,
                1,
            )
            .err()
            .context("swapped same-layout routed layer descriptors must be refused")?;
            assert!(format!("{err:#}").contains("RTX rank 1 routed layer 0 staging descriptor"), "{err:#}");
            assert_rtx_untouched(&full_arenas, &exact_lens, &dense_lens, &routed_lens, "swapped routed")?;

            let mut tampered_dense = valid_plan.clone();
            let (i, j) = (0..tampered_dense.rtx_dense[1].len())
                .find_map(|i| {
                    let s = tampered_dense.rtx_dense[1][i].global_shape;
                    let m = tampered_dense.rtx_dense[1][i].marker;
                    ((i + 1)..tampered_dense.rtx_dense[1].len())
                        .find(|&j| {
                            tampered_dense.rtx_dense[1][j].global_shape == s
                                && tampered_dense.rtx_dense[1][j].marker == m
                        })
                        .map(|j| (i, j))
                })
                .context("expected two same-shaped dense projections")?;
            tampered_dense.rtx_dense[1][i].weights_part =
                tampered_dense.rtx_dense[1][j].weights_part.clone();
            let err = stage_rtx_rank_with_verified_bank(
                device,
                full_snap.path(),
                &good_manifest,
                &full_catalog,
                &topo,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188, 188],
                &full_arenas,
                &tampered_dense,
                1,
            )
            .err()
            .context("tampered dense source part must be refused")?;
            assert!(format!("{err:#}").contains("RTX rank 1 dense staging descriptor"), "{err:#}");
            assert_rtx_untouched(&full_arenas, &exact_lens, &dense_lens, &routed_lens, "tampered dense")?;
        }

        // --- Finding #5: same `weights_sha256` & byte-identical JSON metadata with swapped
        //     safetensors shard-header `data_offsets` leaves arenas untouched ---
        {
            let drifted_snap = tempfile::tempdir_in(fixture.directory())?;
            for entry in std::fs::read_dir(full_snap.path())? {
                let entry = entry?;
                let dst = drifted_snap.path().join(entry.file_name());
                let src_meta = entry.metadata()?;
                if src_meta.is_file() {
                    if entry.file_name().to_string_lossy().ends_with(".safetensors") {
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
            let orig_manifest = full_view.fitq2().unwrap();
            let l0 = &orig_manifest.records["model.language_model.layers.0.attn_hyper_connection.hc_norm.weight"];
            let l1 = &orig_manifest.records["model.language_model.layers.1.attn_hyper_connection.hc_norm.weight"];
            let k0 = &l0.parts["data"].name;
            let k1 = &l1.parts["data"].name;
            let shard_path = drifted_snap.path().join(&l0.shard);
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
            let err = stage_rtx_rank_with_verified_bank(
                device,
                drifted_snap.path(),
                &good_manifest,
                &full_catalog,
                &topo,
                Request::Auto,
                SparkReplyFormat::Bf16,
                &[188, 188],
                &full_arenas,
                &valid_plan,
                1,
            )
            .err()
            .context("same weights_sha256 with drifted shard-header offsets must be refused")?;
            assert!(
                format!("{err:#}").contains("safetensors shard-header inventory"),
                "unexpected shard-header inventory error: {err:#}"
            );
            assert_rtx_untouched(&full_arenas, &exact_lens, &dense_lens, &routed_lens, "drifted shard header")?;
        }

        // --- Finding #2: missing / wrong-sized / extra routed arenas MUST fail preflight
        //     BEFORE the first upload, leaving `exact`, `dense`, and `routed[0]` untouched ---
        let mut incomplete_arenas = full_arenas;
        let saved_layer1 = incomplete_arenas
            .routed
            .remove(&1)
            .context("expected planned routed layer 1")?;
        let (exact_lens_inc, dense_lens_inc, routed_lens_inc) =
            poison_rtx_arenas(&incomplete_arenas)?;

        // 2a. Same-rank arena set missing planned routed layer 1.
        let err = stage_rtx_rank_with_verified_bank(
            device,
            full_snap.path(),
            &good_manifest,
            &full_catalog,
            &topo,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
            &incomplete_arenas,
            &valid_plan,
            1,
        )
        .err()
        .context("same-rank arena set missing planned routed layer 1 must be refused")?;
        assert!(
            format!("{err:#}").contains("routed DeviceWeightArena layers"),
            "unexpected missing routed layer error: {err:#}"
        );
        assert_rtx_untouched(
            &incomplete_arenas,
            &exact_lens_inc,
            &dense_lens_inc,
            &routed_lens_inc,
            "missing routed layer 1",
        )?;

        // 2b. Wrong-sized routed layer 1 arena.
        let wrong_layout = WeightArenaLayout::new(
            "qwen4moe:fitq2.routed.rtx1.layer1",
            vec![("dummy_scales".into(), 256)],
        )?;
        let wrong_routed_arena = DeviceWeightArena::new(
            device,
            wrong_layout,
            ArenaTag::experts("qwen4/fitq2/routed"),
        )?;
        incomplete_arenas.routed.insert(1, wrong_routed_arena);
        let err = stage_rtx_rank_with_verified_bank(
            device,
            full_snap.path(),
            &good_manifest,
            &full_catalog,
            &topo,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
            &incomplete_arenas,
            &valid_plan,
            1,
        )
        .err()
        .context("wrong-sized routed layer 1 arena must be refused before upload")?;
        assert!(
            format!("{err:#}").contains("routed layer 1 arena")
                && format!("{err:#}").contains("differs from planned layout"),
            "unexpected wrong-sized routed arena error: {err:#}"
        );
        assert_rtx_untouched(
            &incomplete_arenas,
            &exact_lens_inc,
            &dense_lens_inc,
            &routed_lens_inc,
            "wrong-sized routed layer 1",
        )?;

        // 2c. Unexpected extra routed layer 2 arena alongside valid layers 0 and 1.
        let extra_arena = incomplete_arenas.routed.remove(&1).unwrap();
        incomplete_arenas.routed.insert(1, saved_layer1);
        incomplete_arenas.routed.insert(2, extra_arena);
        let err = stage_rtx_rank_with_verified_bank(
            device,
            full_snap.path(),
            &good_manifest,
            &full_catalog,
            &topo,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
            &incomplete_arenas,
            &valid_plan,
            1,
        )
        .err()
        .context("extra unexpected routed layer 2 arena must be refused before upload")?;
        assert!(
            format!("{err:#}").contains("routed DeviceWeightArena layers"),
            "unexpected extra routed layer error: {err:#}"
        );
        assert_rtx_untouched(
            &incomplete_arenas,
            &exact_lens_inc,
            &dense_lens_inc,
            &routed_lens_inc,
            "extra routed layer 2",
        )?;

        // 2d. Missing exact arena when rank owns exact tensors must leave dense & routed untouched.
        let _ = incomplete_arenas.routed.remove(&2);
        let saved_exact = incomplete_arenas.exact.take();
        let err = stage_rtx_rank_with_verified_bank(
            device,
            full_snap.path(),
            &good_manifest,
            &full_catalog,
            &topo,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
            &incomplete_arenas,
            &valid_plan,
            1,
        )
        .err()
        .context("missing exact arena must be refused before dense/routed uploads")?;
        assert!(
            format!("{err:#}").contains("missing required exact DeviceWeightArena"),
            "unexpected missing exact arena error: {err:#}"
        );
        assert_rtx_untouched(
            &incomplete_arenas,
            &[],
            &dense_lens_inc,
            &routed_lens_inc,
            "missing exact arena",
        )?;
        incomplete_arenas.exact = saved_exact;
        Ok(())
    }

    /// Review #3762 Finding #2 (Spark path): preflighting all Spark routed layer arenas before
    /// the first upload ensures a missing/wrong-sized layer 1 arena or stale Spark accounting
    /// leaves layer 0's arena completely untouched (100% sentinel-byte verification).
    #[test]
    fn spark_device_staging_preflights_all_layers_before_first_upload() -> Result<()> {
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
        let topo = Qwen4Fitq2Topology::new(1, 2, 0, 2, 2048, 1, 64, MountMode::DirectMount)?;
        let prefill = ResolvedFitq2Prefill {
            core: Policy::Exact,
            rtx_routed: Policy::Exact,
            spark_routed: Some(Policy::Exact),
        };
        let plan = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo,
            None,
            prefill,
            ExpertTileOrder::InputMajor,
        )?;
        let mut spark_arenas = Qwen4Fitq2SparkDeviceArenas::allocate(device, &plan, 0)?;

        const SENTINEL: u8 = 0x5A;
        let layer0_views: Vec<(String, usize)> = spark_arenas.routed[&0]
            .layout()
            .views()
            .keys()
            .map(|name| {
                let len =
                    poison_arena_view(device, &spark_arenas.routed[&0], name, usize::MAX, SENTINEL)?;
                Ok((name.clone(), len))
            })
            .collect::<Result<_>>()?;

        let assert_layer0_untouched = |arenas: &Qwen4Fitq2SparkDeviceArenas<'_>, ctx: &str| -> Result<()> {
            for (name, len) in &layer0_views {
                assert_arena_view_sentinel(device, &arenas.routed[&0], name, *len, SENTINEL, ctx)?;
            }
            Ok(())
        };

        // 1. Stale Spark transient accounting bound fails before touching layer 0.
        let mut stale_spark = plan.clone();
        stale_spark.spark_accounting[0].peak_transient_staging_bytes -= 1;
        let err = stage_spark_rank_to_device_arenas(device, dir.path(), &spark_arenas, &stale_spark, 0)
            .err()
            .context("stale Spark transient accounting must fail preflight")?;
        assert!(format!("{err:#}").contains("Spark rank 0 resident/transient accounting"), "{err:#}");
        assert_layer0_untouched(&spark_arenas, "stale spark accounting")?;

        // 2. Missing planned routed layer 1 fails before touching layer 0.
        let _saved_l1 = spark_arenas.routed.remove(&1).unwrap();
        let err = stage_spark_rank_to_device_arenas(device, dir.path(), &spark_arenas, &plan, 0)
            .err()
            .context("Spark arena set missing layer 1 must fail preflight")?;
        assert!(format!("{err:#}").contains("Spark rank 0 routed DeviceWeightArena layers"), "{err:#}");
        assert_layer0_untouched(&spark_arenas, "missing spark layer 1")?;

        // 3. Wrong-sized layer 1 arena fails before touching layer 0.
        let wrong_layout = WeightArenaLayout::new(
            "qwen4moe:fitq2.routed.spark0.layer1",
            vec![("dummy_scales".into(), 256)],
        )?;
        spark_arenas.routed.insert(
            1,
            DeviceWeightArena::new(device, wrong_layout, ArenaTag::experts("qwen4/fitq2/spark_routed"))?,
        );
        let err = stage_spark_rank_to_device_arenas(device, dir.path(), &spark_arenas, &plan, 0)
            .err()
            .context("wrong-sized Spark layer 1 arena must fail preflight")?;
        assert!(
            format!("{err:#}").contains("Spark rank 0 routed layer 1 arena")
                && format!("{err:#}").contains("differs from planned layout"),
            "{err:#}"
        );
        assert_layer0_untouched(&spark_arenas, "wrong-sized spark layer 1")?;
        Ok(())
    }

    /// Write a self-contained 2-layer (GDN layer 0 + Full layer 1) Qwen4 MoE native FITQ 2.0
    /// snapshot containing EVERY coordinator exact operand (`embed_tokens`, `hyper_connection_mixer`,
    /// per-layer HC sites, GDN `in_proj_b`/`in_proj_a`/BF16 `conv1d`/`A_log`/F32 `dt_bias`/`norm`,
    /// Full norms, router `gate`, `shared_expert_gate`, plus an extra host-mapped PLE shard),
    /// EVERY dense keep-list `fq6` projection (`lm_head` + layer 0/1 keep-list), and routed experts.
    fn write_full_coordinator_fitq2_snapshot(
        dir: &Path,
    ) -> Result<(Qwen4Config, BTreeMap<String, Vec<u8>>)> {
        write_full_coordinator_fitq2_snapshot_with_overrides(dir, &HashMap::new())
    }

    fn write_full_coordinator_fitq2_snapshot_with_overrides(
        dir: &Path,
        overrides: &HashMap<String, (&str, Vec<usize>)>,
    ) -> Result<(Qwen4Config, BTreeMap<String, Vec<u8>>)> {
        use std::io::Write;

        let spec = Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR);
        let (cfg, mut raw_parts) =
            write_compact_qwen4_fitq2_patterned_snapshot(dir, 2, 4, 1, &spec)?;

        // Append every missing exact coordinator operand required by `mount_fitq2_core_and_exact`
        // into shard 2 (`model-00002-of-00002.safetensors`, renaming shard 1 to
        // `model-00001-of-00002.safetensors` per FITQ 2.0 canonical shard naming) and register
        // them cleanly in `fitq_manifest.json` + `model.safetensors.index.json`.
        let shard0_name = "model-00001-of-00002.safetensors";
        let shard1_name = "model-00002-of-00002.safetensors";
        std::fs::rename(dir.join("model.safetensors"), dir.join(shard0_name))?;

        let mut st_header = serde_json::Map::new();
        let mut payload = Vec::<u8>::new();
        let mut exact_records = serde_json::Map::new();
        let mut extra_weight_map = serde_json::Map::new();
        let mut pad_idx = 0usize;
        let mut seed = 0x517c_c1b7_2722_0a95u64;
        let mut next_byte = || -> u8 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 24) as u8
        };

        let mut add_exact = |record_name: String, default_dtype: &str, default_shape: Vec<usize>, layer: i64, role: &str| {
            let (dtype, shape) = match overrides.get(&record_name) {
                Some((ov_dtype, ov_shape)) => (*ov_dtype, ov_shape.clone()),
                None => (default_dtype, default_shape),
            };
            let elem_bytes: usize = match dtype {
                "BF16" => 2,
                "F32" => 4,
                _ => unreachable!(),
            };
            let elems: usize = shape.iter().product();
            let byte_len = elems * elem_bytes;
            let bytes: Vec<u8> = match dtype {
                "BF16" => (0..elems)
                    .flat_map(|i| {
                        let val = 0.0625 * ((i % 13) as f32 - 6.0) + (next_byte() as f32) * 1e-4;
                        ((val.to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect(),
                "F32" => (0..elems)
                    .flat_map(|i| {
                        let val = -0.25 + 0.03125 * (i % 17) as f32 + (next_byte() as f32) * 1e-5;
                        val.to_le_bytes()
                    })
                    .collect(),
                _ => unreachable!(),
            };
            assert_eq!(bytes.len(), byte_len);
            if byte_len >= 256 && payload.len() % 256 != 0 {
                let pad_start = payload.len() as u64;
                let pad = 256 - (payload.len() % 256);
                payload.resize(payload.len() + pad, 0);
                st_header.insert(
                    format!("__fitq_pad_{pad_idx}"),
                    serde_json::json!({
                        "dtype": "U8",
                        "shape": [pad],
                        "data_offsets": [pad_start, payload.len() as u64],
                    }),
                );
                pad_idx += 1;
            }
            let start = payload.len() as u64;
            payload.extend_from_slice(&bytes);
            let end = payload.len() as u64;
            let part_key = format!("exact_{}", exact_records.len());
            st_header.insert(
                part_key.clone(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
            extra_weight_map.insert(part_key.clone(), serde_json::json!(shard1_name));
            exact_records.insert(
                record_name.clone(),
                serde_json::json!({
                    "kind": "exact",
                    "dtype": dtype,
                    "shape": shape,
                    "layer": layer,
                    "role": role,
                    "shard": 1,
                    "parts": { "data": part_key },
                }),
            );
            raw_parts.insert(record_name, bytes);
        };

        let h = cfg.hidden;
        let hc = cfg.hc_width();
        let hc_lowrank = cfg.hc_lowrank;
        let mp = format!("{PREFIX}hyper_connection_mixer");
        add_exact(format!("{mp}.hc_norm.weight"), "BF16", vec![hc], -1, "norm");
        add_exact(
            format!("{mp}.input_mix_weight_down.weight"),
            "BF16",
            vec![hc_lowrank, hc],
            -1,
            "hc",
        );
        add_exact(
            format!("{mp}.input_mix_weight_up.weight"),
            "BF16",
            vec![hc, hc_lowrank],
            -1,
            "hc",
        );

        for layer in 0..cfg.layers {
            let p = format!("{PREFIX}layers.{layer}");
            for site in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let sp = format!("{p}.{site}");
                add_exact(format!("{sp}.hc_norm.weight"), "BF16", vec![hc], layer as i64, "norm");
                add_exact(
                    format!("{sp}.input_mix_weight_down.weight"),
                    "BF16",
                    vec![hc_lowrank, hc],
                    layer as i64,
                    "hc",
                );
                add_exact(
                    format!("{sp}.block_inject_weight.weight"),
                    "BF16",
                    vec![cfg.hc_count, hc],
                    layer as i64,
                    "hc",
                );
                add_exact(
                    format!("{sp}.input_mix_weight_up.weight"),
                    "BF16",
                    vec![hc, hc_lowrank],
                    layer as i64,
                    "hc",
                );
            }
            match cfg.attention[layer] {
                Qwen4Attention::Gdn => {
                    let a = |leaf: &str| format!("{p}.linear_attn.{leaf}");
                    add_exact(a("in_proj_b.weight"), "BF16", vec![cfg.gdn_value_heads, h], layer as i64, "gdn");
                    add_exact(a("in_proj_a.weight"), "BF16", vec![cfg.gdn_value_heads, h], layer as i64, "gdn");
                    // Exercise BOTH BF16->F32 widening (`conv1d`, `A_log`) AND native F32 (`dt_bias`).
                    add_exact(
                        a("conv1d.weight"),
                        "BF16",
                        vec![cfg.gdn_conv_width(), 1, cfg.conv_kernel],
                        layer as i64,
                        "gdn",
                    );
                    add_exact(a("A_log"), "BF16", vec![cfg.gdn_value_heads], layer as i64, "gdn");
                    add_exact(a("dt_bias"), "F32", vec![cfg.gdn_value_heads], layer as i64, "gdn");
                    add_exact(a("norm.weight"), "BF16", vec![cfg.gdn_head_dim], layer as i64, "gdn");
                }
                Qwen4Attention::Full => {
                    let a = |leaf: &str| format!("{p}.self_attn.{leaf}");
                    add_exact(a("q_norm.weight"), "BF16", vec![cfg.head_dim], layer as i64, "attn");
                    add_exact(a("k_norm.weight"), "BF16", vec![cfg.head_dim], layer as i64, "attn");
                    add_exact(
                        a("indexer.q_layernorm.weight"),
                        "BF16",
                        vec![cfg.index_head_dim],
                        layer as i64,
                        "attn",
                    );
                    add_exact(
                        a("indexer.k_layernorm.weight"),
                        "BF16",
                        vec![cfg.index_head_dim],
                        layer as i64,
                        "attn",
                    );
                }
            }
            // Note: `mlp.gate.weight` is already written into shard 0 by
            // `write_compact_qwen4_fitq2_patterned_snapshot`; if an override targets it,
            // emit the overridden replacement in shard 1 and keep shard 0's part referenced
            // under an unconsumed exact record name so the snapshot stays self-consistent.
            let gate_name = format!("{p}.mlp.gate.weight");
            if overrides.contains_key(&gate_name) {
                add_exact(gate_name, "BF16", vec![cfg.experts, h], layer as i64, "router");
            }
            add_exact(format!("{p}.mlp.shared_expert_gate.weight"), "BF16", vec![1, h], layer as i64, "shared");
            if cfg.ple_layers.contains(&layer) {
                let e = |leaf: &str| format!("{p}.ple.{leaf}");
                add_exact(e("key_proj.weight"), "BF16", vec![hc, cfg.ple_dim], layer as i64, "ple");
                add_exact(e("value_proj.weight"), "BF16", vec![h, cfg.ple_dim], layer as i64, "ple");
                add_exact(e("norm_key.weight"), "BF16", vec![hc], layer as i64, "ple");
                add_exact(e("norm_query.weight"), "BF16", vec![hc], layer as i64, "ple");
                add_exact(e("norm_conv.weight"), "BF16", vec![hc], layer as i64, "ple");
                add_exact(e("conv1d.weight"), "BF16", vec![hc, 1, cfg.ple_conv], layer as i64, "ple");
                add_exact(
                    e("ple_embedding.ngram_embedding.weight_scale"),
                    "BF16",
                    vec![1],
                    layer as i64,
                    "ple",
                );
            }
        }
        // Extra host-mapped PLE table shard: must stay off GPU coordinator exact arenas!
        add_exact(
            format!("{PREFIX}layers.0.ple.ple_embedding.ngram_embedding.shard_0.weight"),
            "BF16",
            vec![16, 160],
            0,
            "ple_host_table",
        );

        st_header.insert(
            "__metadata__".into(),
            serde_json::json!({
                "format": "fitq",
                "version": "2.0",
                "tile_order": "input_major",
                "manifest": "fitq_manifest.json",
            }),
        );
        let base_hdr = serde_json::to_vec(&st_header)?;
        let data_offset = ((8 + base_hdr.len() + 128) as u64).next_multiple_of(256);
        let total_bytes = (data_offset + payload.len() as u64).next_multiple_of(16384);
        let final_pad = total_bytes - data_offset - payload.len() as u64;
        if final_pad > 0 {
            let pad_start = payload.len() as u64;
            st_header.insert(
                "__fitq_shard_pad".into(),
                serde_json::json!({
                    "dtype": "U8",
                    "shape": [final_pad],
                    "data_offsets": [pad_start, pad_start + final_pad],
                }),
            );
        }
        let mut hdr = serde_json::to_vec(&st_header)?;
        hdr.resize(data_offset as usize - 8, b' ');
        let mut f = File::create(dir.join(shard1_name))?;
        f.write_all(&(hdr.len() as u64).to_le_bytes())?;
        f.write_all(&hdr)?;
        f.write_all(&payload)?;
        f.set_len(total_bytes)?;

        // Update `fitq_manifest.json` and `model.safetensors.index.json`.
        let manifest_path = dir.join("fitq_manifest.json");
        let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest_path)?)?;
        let shards_arr = manifest["meta"]["shards"].as_array_mut().unwrap();
        shards_arr[0]["file"] = serde_json::json!(shard0_name);
        shards_arr.push(serde_json::json!({
            "file": shard1_name,
            "bytes": total_bytes,
            "data_offset": data_offset,
        }));
        let tensors = manifest["tensors"].as_object_mut().unwrap();
        for (k, v) in exact_records {
            if let Some(prev) = tensors.insert(k.clone(), v) {
                tensors.insert(format!("{k}.__orig_shard0"), prev);
            }
        }
        std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;

        let index_path = dir.join("model.safetensors.index.json");
        let mut index: serde_json::Value = serde_json::from_slice(&std::fs::read(&index_path)?)?;
        let wm = index["weight_map"].as_object_mut().unwrap();
        for v in wm.values_mut() {
            *v = serde_json::json!(shard0_name);
        }
        for (k, v) in extra_weight_map {
            wm.insert(k, v);
        }
        std::fs::write(&index_path, serde_json::to_vec_pretty(&index)?)?;

        // Also stash `embed_tokens.weight` raw bytes from shard 0 for D2H verification.
        let view = CheckpointView::select(dir, CoreView::Original)?;
        let emb_rec = view
            .fitq2()
            .unwrap()
            .records
            .get(&format!("{PREFIX}embed_tokens.weight"))
            .unwrap();
        let emb_part = PhysicalPart::from_record(emb_rec, "data")?;
        let mut emb_bytes = vec![0u8; emb_part.byte_length as usize];
        let mut sf = File::open(dir.join(&emb_part.shard))?;
        sf.seek(SeekFrom::Start(emb_part.byte_offset))?;
        sf.read_exact(&mut emb_bytes)?;
        raw_parts.insert(format!("{PREFIX}embed_tokens.weight"), emb_bytes);

        Ok((cfg, raw_parts))
    }

    /// `#930` Part 3: verify `Qwen4Fitq2CoreArenas::allocate` + `mount_fitq2_core_and_exact`
    /// end-to-end on real CPU `Fixture::build_for_tests()` across `1x RTX` and `2x RTX`:
    /// - `Qwen4Weights::check_compact_residency()` passes (all keep-list projections `fq6`
    ///   `Exl3Codebook::FitqF32` with FP32 `s_row`, ZERO BF16/E4M3 duplicate copies).
    /// - `TokenEmbedding` lands verbatim in rank 0's exact arena (`embedding.table`).
    /// - Packed BF16 pairs (`w_ba`, `attn.w_di`), BF16->F32 widened tensors (`conv_w`, `a_log`),
    ///   and native F32 tensors (`dt_bias`) match D2H byte-for-byte.
    /// - Host-mapped PLE table shards are excluded from GPU coordinator exact arenas.
    #[test]
    fn mount_fitq2_core_and_exact_mounts_dense_and_exact_operands_across_1x_and_2x_rtx() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.quiet_events(&library, true)?;
        for gpu in [0, 1] {
            fixture.configure_memory(&library, gpu, 1 << 30)?;
        }

        let dir = tempfile::tempdir_in(fixture.directory())?;
        let (cfg, raw_parts) = write_full_coordinator_fitq2_snapshot(dir.path())?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open_with_config(&view, cfg.clone())?;
        let exact_ckpt = super::super::fitq2_startup::fitq2_exact_checkpoint(&view, cfg.layers)?;
        let emb_name = format!("{PREFIX}embed_tokens.weight");
        let emb_idx = exact_ckpt
            .tensors
            .binary_search_by(|t| t.meta.name.as_str().cmp(&emb_name))
            .map_err(|_| anyhow::anyhow!("missing embed_tokens in fitq2_exact_checkpoint"))?;
        let emb_tensor = &exact_ckpt.tensors[emb_idx];
        let embed_source = EmbedSource::new(
            &exact_ckpt.snapshot,
            &emb_tensor.shard,
            &emb_tensor.meta,
            cfg.hidden,
        )?;

        let read_d2h = |device: Device<'_>, alloc: &Allocation<'_>, len: usize| -> Result<Vec<u8>> {
            let mut out = vec![0u8; len];
            device.run(|| {
                library.copy_d2h_quiescent(
                    &mut out,
                    CuteafdDeviceBuffer {
                        bytes: len,
                        ..alloc.buffer
                    },
                )
            })?;
            Ok(out)
        };

        for rtx in [1usize, 2] {
            let devices: Vec<Device<'_>> = (0..rtx)
                .map(|id| Device {
                    library: &library,
                    id: id as i32,
                })
                .collect();
            let topo = Qwen4Fitq2Topology::new(rtx, 0, 2, 2, 2048, 1, 64, MountMode::DirectMount)?;
            let owners = topo.layer_owners(None)?;
            let prefill = ResolvedFitq2Prefill {
                core: Policy::Exact,
                rtx_routed: Policy::Exact,
                spark_routed: None,
            };
            let plan = Qwen4Fitq2StagingPlan::build(
                &view,
                &catalog,
                &topo,
                None,
                prefill,
                ExpertTileOrder::InputMajor,
            )?;

            let arenas =
                Qwen4Fitq2CoreArenas::allocate(&devices, &view, &cfg, &plan, &owners, true)?;
            // Host-mapped PLE shard must NEVER be placed in GPU coordinator exact arenas.
            for arena in &arenas.exact {
                assert!(
                    arena
                        .layout()
                        .views()
                        .keys()
                        .all(|k| !k.contains("ngram_embedding.shard_")),
                    "host-mapped PLE shard leaked into GPU exact arena: {:?}",
                    arena.layout().views().keys().collect::<Vec<_>>()
                );
            }

            let mounted = mount_fitq2_core_and_exact(
                &library,
                &devices,
                &arenas,
                &view,
                &cfg,
                &plan,
                &owners,
                embed_source.clone(),
            )?;
            mounted.model_weights.check_compact_residency()?;
            assert_eq!(mounted.model_weights.layers.len(), 2);
            assert_eq!(mounted.model_weights.layers[0].device()?, 0);
            assert_eq!(mounted.model_weights.layers[1].device()?, if rtx == 2 { 1 } else { 0 });

            // 1. Embedding table landed verbatim in rank 0's exact arena (`embedding.table`).
            assert_eq!(mounted.embedding.verify_resident()?, raw_parts[&emb_name].len());
            let emb_alloc = arenas.exact[0].view("embedding.table", raw_parts[&emb_name].len())?;
            let got_emb = read_d2h(devices[0], &emb_alloc, raw_parts[&emb_name].len())?;
            assert_eq!(got_emb, raw_parts[&emb_name], "rtx={rtx} embed_tokens mismatch");

            // 2. GDN layer 0 exact packed pairs (`w_ba`, `attn.w_di`), widened BF16->F32
            //    (`conv_w`, `a_log`), and native F32 (`dt_bias`).
            let l0 = &mounted.model_weights.layers[0];
            let p0 = format!("{PREFIX}layers.0");
            let want_w_ba: Vec<u8> = raw_parts[&format!("{p0}.linear_attn.in_proj_b.weight")]
                .iter()
                .chain(&raw_parts[&format!("{p0}.linear_attn.in_proj_a.weight")])
                .copied()
                .collect();
            let got_w_ba = read_d2h(
                devices[0],
                l0.operands().find(|(n, _)| *n == "w_ba").unwrap().1,
                want_w_ba.len(),
            )?;
            assert_eq!(got_w_ba, want_w_ba, "rtx={rtx} w_ba concat mismatch");

            let want_w_di: Vec<u8> = raw_parts
                [&format!("{p0}.attn_hyper_connection.input_mix_weight_down.weight")]
                .iter()
                .chain(&raw_parts[&format!("{p0}.attn_hyper_connection.block_inject_weight.weight")])
                .copied()
                .collect();
            let got_w_di = read_d2h(
                devices[0],
                l0.operands().find(|(n, _)| *n == "attn.w_di").unwrap().1,
                want_w_di.len(),
            )?;
            assert_eq!(got_w_di, want_w_di, "rtx={rtx} attn.w_di concat mismatch");

            let widen_bf16 = |src: &[u8]| -> Vec<u8> {
                src.chunks_exact(2)
                    .flat_map(|c| {
                        let bits = u32::from(u16::from_le_bytes([c[0], c[1]])) << 16;
                        bits.to_le_bytes()
                    })
                    .collect()
            };
            let want_conv = widen_bf16(&raw_parts[&format!("{p0}.linear_attn.conv1d.weight")]);
            let got_conv = read_d2h(
                devices[0],
                l0.operands().find(|(n, _)| *n == "conv_w").unwrap().1,
                want_conv.len(),
            )?;
            assert_eq!(got_conv, want_conv, "rtx={rtx} conv_w BF16->F32 widening mismatch");

            let want_alog = widen_bf16(&raw_parts[&format!("{p0}.linear_attn.A_log")]);
            let got_alog = read_d2h(
                devices[0],
                l0.operands().find(|(n, _)| *n == "a_log").unwrap().1,
                want_alog.len(),
            )?;
            assert_eq!(got_alog, want_alog, "rtx={rtx} a_log BF16->F32 widening mismatch");

            let want_dt = &raw_parts[&format!("{p0}.linear_attn.dt_bias")];
            let got_dt = read_d2h(
                devices[0],
                l0.operands().find(|(n, _)| *n == "dt_bias").unwrap().1,
                want_dt.len(),
            )?;
            assert_eq!(got_dt.as_slice(), want_dt.as_slice(), "rtx={rtx} dt_bias F32 mismatch");

            // 2b. Full/PLE layer 1 exact operands (`ple.w_kv` concat, `ple.conv_w` widened,
            //     and 256-byte `ple.scale` with BF16->F32 scalar) on its owning rank.
            if let Some(&ple_layer) = cfg.ple_layers.first() {
                let ple_dev = devices[owners[ple_layer]];
                let lp = &mounted.model_weights.layers[ple_layer];
                let pp = format!("{PREFIX}layers.{ple_layer}");
                let want_ple_kv: Vec<u8> = raw_parts[&format!("{pp}.ple.key_proj.weight")]
                    .iter()
                    .chain(&raw_parts[&format!("{pp}.ple.value_proj.weight")])
                    .copied()
                    .collect();
                let got_ple_kv = read_d2h(
                    ple_dev,
                    lp.operands().find(|(n, _)| *n == "ple.w_kv").unwrap().1,
                    want_ple_kv.len(),
                )?;
                assert_eq!(got_ple_kv, want_ple_kv, "rtx={rtx} ple.w_kv concat mismatch");
                let want_ple_conv = widen_bf16(&raw_parts[&format!("{pp}.ple.conv1d.weight")]);
                let got_ple_conv = read_d2h(
                    ple_dev,
                    lp.operands().find(|(n, _)| *n == "ple.conv_w").unwrap().1,
                    want_ple_conv.len(),
                )?;
                assert_eq!(got_ple_conv, want_ple_conv, "rtx={rtx} ple.conv_w widening mismatch");
                let mut want_scale = vec![0u8; 256];
                let scale_bf16 = &raw_parts[&format!("{pp}.ple.ple_embedding.ngram_embedding.weight_scale")];
                let scale_f32 = f32::from_bits(
                    u32::from(u16::from_le_bytes([scale_bf16[0], scale_bf16[1]])) << 16,
                );
                want_scale[..4].copy_from_slice(&scale_f32.to_le_bytes());
                let got_scale = read_d2h(
                    ple_dev,
                    lp.operands().find(|(n, _)| *n == "ple.scale").unwrap().1,
                    256,
                )?;
                assert_eq!(got_scale, want_scale, "rtx={rtx} ple.scale mismatch");
            }

            // 3. `lm_head` staged as `Qwen4Head::Trellis(CoreWeights)` (`Exl3Codebook::FitqF32`,
            //    bits == FITQ_Q4K6) matching `#1061` host oracle byte-for-byte!
            let Qwen4Head::Trellis(head) = &mounted.model_weights.head else {
                bail!("expected Qwen4Head::Trellis on native FITQ 2.0");
            };
            assert_eq!(head.codebook, cuteafd_loader_io::Exl3Codebook::FitqF32);
            assert_eq!(head.bits, FITQ_Q4K6);
            let host_r0 = stage_rtx_rank_to_host(dir.path(), &plan, 0)?;
            let want_head_trellis = host_r0.dense_sink.view_bytes("lm_head.trellis")?;
            let got_head_trellis = read_d2h(devices[0], &head.payload, want_head_trellis.len())?;
            assert_eq!(got_head_trellis.as_slice(), want_head_trellis, "rtx={rtx} lm_head trellis mismatch");
        }
        Ok(())
    }

    /// `#930` Part 3: real CPU `Fixture::build_for_tests()` mount of Qwen4 MoE native FITQ 2.0
    /// RTX routed experts through shared `Exl3Tp2Weights::load_fitq2` for BOTH `1x RTX`
    /// (`RtxShard::Whole`, `rtx-tp1`) and `2x RTX` (`RtxShard::Tp2`, `rtx-tp2`), verifying:
    /// - ZERO legacy `Exl3Catalog`,
    /// - fail-closed refusal BEFORE any CUDA allocation on undersized budget,
    /// - single rank-wide `DeviceWeightArena` allocation per rank on admitted budget,
    /// - zero device-free mismatches on teardown.
    #[test]
    fn qwen4_fitq2_rtx_routed_load_fitq2_mounts_whole_and_tp2_without_exl3_catalog() -> Result<()> {
        const CHILD: &str = "CUTEAFD_TEST_QWEN4_LOAD_FITQ2_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "families::qwen4::fitq2_weights::tests::qwen4_fitq2_rtx_routed_load_fitq2_mounts_whole_and_tp2_without_exl3_catalog",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success(),
                "qwen4 load_fitq2 child failed: status={}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        use crate::shared::experts::rtx::{exl3::Exl3Tp2Weights, RtxShard};
        use cuteafd_core::ExpertGeometry;
        use cuteafd_loader_placement::V41Exl3Layer;
        use cuteafd_loader_plan::plan::fitq_bank::package_root_beside;

        let geom = ExpertGeometry::QWEN4_MOE;
        cuteafd_core::set_expert_geometry(geom).map_err(|g| anyhow::anyhow!("geometry already {g:?}"))?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;
        for gpu in [0, 1] {
            fixture.configure_memory(&library, gpu, 4 << 30)?;
        }

        let snap_dir = tempfile::tempdir_in(fixture.directory())?;
        write_qwen4_fitq2_snapshot(
            snap_dir.path(),
            &Qwen4Fitq2FixtureSpec::for_pair(QWEN4_FITQ2_3BPW_PAIR),
        )?;
        let bank_dir = tempfile::tempdir_in(fixture.directory())?;
        let manifest = install_fitq2_program_bank(
            bank_dir.path(),
            QWEN4_FITQ2_3BPW_PAIR,
            true,
            false,
            1,
            true,
        )?;
        let view = CheckpointView::select(snap_dir.path(), CoreView::Original)?;
        let catalog = Qwen4Fitq2Catalog::open(&view)?;
        let pkg_root = package_root_beside(&manifest, &catalog.package_name())?;

        // 1. 1x RTX (`RtxShard::Whole`, `rtx-tp1`), onboard 2 layers (`layers 0..2`) to verify
        //    both `spark == false` provenance and non-positional layer-prefix checks.
        let topo1 = Qwen4Fitq2Topology::new(1, 2, 2, 40, 2048, 1, 64, MountMode::DirectMount)?;
        let bank1 = verify_program_bank(
            &catalog,
            &topo1,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188],
        )?;
        let plan1 = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo1,
            None,
            bank1.resolved_prefill,
            bank1.tile_order,
        )?;
        let dev0 = Device {
            library: &library,
            id: 0,
        };
        let rtx_tp1_pkg = pkg_root.join("rtx-tp1");
        let preflight1 = crate::families::qwen4::fitq2_startup::preflight_fitq2_rtx_routed(
            &view, &catalog, &topo1, &bank1, &plan1, &manifest,
            &[0], &[usize::MAX; 1],
        )?;
        assert!(!plan1.rtx_routed[0][0].1.spark && !plan1.rtx_routed[0][1].1.spark);
        assert!(plan1.spark_routed[0][0].1.spark);
        let l0_whole = vec![(V41Exl3Layer::Backbone(0), plan1.rtx_routed[0][0].1.clone())];

        // 1a. BLOCKER 1 (`spark=true` plan) and IMPORTANT 3 (swapped layer-prefix plan) fail
        //     closed inside `Exl3Tp2Weights::load_fitq2` BEFORE any CUDA allocation.
        let allocs_before = fixture.events()?.matches('D').count();
        let mut spark_tagged = plan1.rtx_routed[0][0].1.clone();
        spark_tagged.spark = true;
        assert!(
            Exl3Tp2Weights::load_fitq2(
                dev0,
                geom,
                &view,
                &rtx_tp1_pkg,
                RtxShard::Whole,
                vec![(V41Exl3Layer::Backbone(0), spark_tagged)],
                preflight1[0].workspace,
                2 << 30,
            )
            .is_err(),
            "Exl3Tp2Weights::load_fitq2 must reject spark=true plan before allocation"
        );
        assert!(
            Exl3Tp2Weights::load_fitq2(
                dev0,
                geom,
                &view,
                &rtx_tp1_pkg,
                RtxShard::Whole,
                vec![
                    (V41Exl3Layer::Backbone(0), plan1.rtx_routed[0][1].1.clone()),
                    (V41Exl3Layer::Backbone(1), plan1.rtx_routed[0][0].1.clone()),
                ],
                preflight1[0].workspace,
                2 << 30,
            )
            .is_err(),
            "Exl3Tp2Weights::load_fitq2 must reject swapped layer prefixes before allocation"
        );
        assert_eq!(fixture.events()?.matches('D').count(), allocs_before);

        // 1b. Undersized budget fails closed BEFORE any CUDA allocation.
        let err = Exl3Tp2Weights::load_fitq2(
            dev0,
            geom,
            &view,
            &rtx_tp1_pkg,
            RtxShard::Whole,
            l0_whole.clone(),
            preflight1[0].workspace,
            1 << 20,
        )
        .err()
        .context("1 MiB budget must reject Qwen4 MoE Whole layer 0 before allocation")?
        .to_string();
        assert!(err.contains("resident") || err.contains("budget"), "{err}");
        assert_eq!(fixture.events()?.matches('D').count(), allocs_before);

        // 1c. Full budget mounts cleanly into exactly ONE rank-wide `DeviceWeightArena`.
        let whole = Exl3Tp2Weights::load_fitq2(
            dev0,
            geom,
            &view,
            &rtx_tp1_pkg,
            RtxShard::Whole,
            l0_whole,
            preflight1[0].workspace,
            2 << 30,
        )?;
        assert_eq!(whole.layers(), &[0]);
        assert_eq!(fixture.events()?.matches('D').count() - allocs_before, 1);
        drop(whole);
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);

        // 2. 2x RTX (`RtxShard::Tp2`, `rtx-tp2`), onboard 1 layer (`layer 0`) across GPUs 0 & 1.
        let topo2 = Qwen4Fitq2Topology::new(2, 2, 1, 40, 2048, 1, 64, MountMode::DirectMount)?;
        let bank2 = verify_program_bank(
            &catalog,
            &topo2,
            &manifest,
            Request::Auto,
            SparkReplyFormat::Bf16,
            &[188, 188],
        )?;
        let plan2 = Qwen4Fitq2StagingPlan::build(
            &view,
            &catalog,
            &topo2,
            None,
            bank2.resolved_prefill,
            bank2.tile_order,
        )?;
        let rtx_tp2_pkg = pkg_root.join("rtx-tp2");
        let preflight2 = crate::families::qwen4::fitq2_startup::preflight_fitq2_rtx_routed(
            &view, &catalog, &topo2, &bank2, &plan2, &manifest,
            &[0, 1], &[usize::MAX; 2],
        )?;
        let mut tp2_weights = Vec::with_capacity(2);
        for rank in 0..2 {
            let dev = Device {
                library: &library,
                id: rank as i32,
            };
            let before = fixture.events()?.matches('D').count();
            let w = Exl3Tp2Weights::load_fitq2(
                dev,
                geom,
                &view,
                &rtx_tp2_pkg,
                RtxShard::Tp2 { rank: rank as u8 },
                vec![(V41Exl3Layer::Backbone(0), plan2.rtx_routed[rank][0].1.clone())],
                preflight2[rank].workspace,
                2 << 30,
            )?;
            assert_eq!(w.layers(), &[0]);
            assert_eq!(fixture.events()?.matches('D').count() - before, 1);
            tp2_weights.push(w);
        }
        drop(tp2_weights);
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        Ok(())
    }

    /// Review #3813 Finding 1: every consumed exact coordinator operand — including each
    /// component of packed row operands (`w_di`, `w_ba`, `ple.w_kv`) and PLE scale — must have
    /// its exact shape validated against `cfg` strictly BEFORE arena sizing or any GPU
    /// allocation. A self-consistent, correctly typed, undersized tensor (e.g. F32
    /// `linear_attn.conv1d.weight` with shape `[1]`) passes `CheckpointView` and catalog load
    /// and MUST be rejected by `Qwen4Fitq2CoreArenas::allocate` with zero CUDA allocations.
    #[test]
    fn fitq2_exact_coordinator_arenas_reject_undersized_exact_and_packed_operands_before_allocation(
    ) -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        for gpu in [0, 1] {
            fixture.configure_memory(&library, gpu, 1 << 30)?;
        }
        let devices = [Device {
            library: &library,
            id: 0,
        }];

        // Read compact fixture geometry once to construct exact undersized shape mutations.
        let base_dir = tempfile::tempdir_in(fixture.directory())?;
        let (base_cfg, _) = write_full_coordinator_fitq2_snapshot(base_dir.path())?;
        let h = base_cfg.hidden;
        let hc = base_cfg.hc_width();
        let ple_dim = base_cfg.ple_dim;
        let l0 = format!("{PREFIX}layers.0");
        let l1 = format!("{PREFIX}layers.1");
        let mp = format!("{PREFIX}hyper_connection_mixer");

        let cases: Vec<(&str, String, &str, Vec<usize>)> = vec![
            // Exact repro from Review #3813 Finding 1: self-consistent F32 conv1d with shape [1].
            (
                "GDN conv1d F32 [1]",
                format!("{l0}.linear_attn.conv1d.weight"),
                "F32",
                vec![1],
            ),
            // Packed row operand components (`w_ba`, `w_di`, `ple.w_kv`) with matching columns!
            (
                "GDN packed w_ba in_proj_b undersized rows",
                format!("{l0}.linear_attn.in_proj_b.weight"),
                "BF16",
                vec![1, h],
            ),
            (
                "GDN packed w_ba in_proj_a undersized rows",
                format!("{l0}.linear_attn.in_proj_a.weight"),
                "BF16",
                vec![1, h],
            ),
            (
                "HC packed w_di block_inject undersized rows",
                format!("{l0}.attn_hyper_connection.block_inject_weight.weight"),
                "BF16",
                vec![1, hc],
            ),
            (
                "HC packed w_di input_mix_weight_down undersized rows",
                format!("{l0}.mlp_hyper_connection.input_mix_weight_down.weight"),
                "BF16",
                vec![1, hc],
            ),
            (
                "PLE packed w_kv key_proj undersized rows",
                format!("{l1}.ple.key_proj.weight"),
                "BF16",
                vec![h, ple_dim],
            ),
            (
                "PLE packed w_kv value_proj undersized rows",
                format!("{l1}.ple.value_proj.weight"),
                "BF16",
                vec![1, ple_dim],
            ),
            // Representative single exact operands across mixer, GDN, Full, router, shared gate, PLE.
            (
                "final mixer hc_norm undersized",
                format!("{mp}.hc_norm.weight"),
                "BF16",
                vec![h],
            ),
            (
                "final mixer input_mix_weight_up undersized",
                format!("{mp}.input_mix_weight_up.weight"),
                "BF16",
                vec![hc, 1],
            ),
            (
                "GDN A_log F32 [1]",
                format!("{l0}.linear_attn.A_log"),
                "F32",
                vec![1],
            ),
            (
                "GDN dt_bias F32 [1]",
                format!("{l0}.linear_attn.dt_bias"),
                "F32",
                vec![1],
            ),
            (
                "GDN norm.weight BF16 [1]",
                format!("{l0}.linear_attn.norm.weight"),
                "BF16",
                vec![1],
            ),
            (
                "Full q_norm BF16 [1]",
                format!("{l1}.self_attn.q_norm.weight"),
                "BF16",
                vec![1],
            ),
            (
                "Full indexer.q_layernorm BF16 [1]",
                format!("{l1}.self_attn.indexer.q_layernorm.weight"),
                "BF16",
                vec![1],
            ),
            (
                "router mlp.gate undersized rows",
                format!("{l0}.mlp.gate.weight"),
                "BF16",
                vec![1, h],
            ),
            (
                "shared_expert_gate wrong rows",
                format!("{l0}.mlp.shared_expert_gate.weight"),
                "BF16",
                vec![2, h],
            ),
            (
                "PLE norm_key undersized",
                format!("{l1}.ple.norm_key.weight"),
                "BF16",
                vec![h],
            ),
            (
                "PLE conv1d F32 [1]",
                format!("{l1}.ple.conv1d.weight"),
                "F32",
                vec![1],
            ),
            (
                "PLE weight_scale non-scalar BF16 [2]",
                format!("{l1}.ple.ple_embedding.ngram_embedding.weight_scale"),
                "BF16",
                vec![2],
            ),
        ];

        let topo = Qwen4Fitq2Topology::new(1, 0, 2, 2, 2048, 1, 64, MountMode::DirectMount)?;
        let owners = topo.layer_owners(None)?;
        let prefill = ResolvedFitq2Prefill {
            core: Policy::Exact,
            rtx_routed: Policy::Exact,
            spark_routed: None,
        };

        let good_dir = tempfile::tempdir_in(fixture.directory())?;
        let (good_cfg, _) = write_full_coordinator_fitq2_snapshot(good_dir.path())?;
        let good_view = CheckpointView::select(good_dir.path(), CoreView::Original)?;
        let good_catalog = Qwen4Fitq2Catalog::open_with_config(&good_view, good_cfg)?;
        let good_plan = Qwen4Fitq2StagingPlan::build(
            &good_view,
            &good_catalog,
            &topo,
            None,
            prefill,
            ExpertTileOrder::InputMajor,
        )?;

        for (label, record_name, dtype, bad_shape) in cases {
            let dir = tempfile::tempdir_in(fixture.directory())?;
            let mut overrides = HashMap::new();
            overrides.insert(record_name.clone(), (dtype, bad_shape));
            let (cfg, _) =
                write_full_coordinator_fitq2_snapshot_with_overrides(dir.path(), &overrides)?;

            // Both `Qwen4Fitq2Catalog::open_with_config` AND `Qwen4Fitq2CoreArenas::allocate`
            // must reject every malformed exact coordinator operand fail-closed BEFORE any GPU
            // arena allocation.
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let cat_err = Qwen4Fitq2Catalog::open_with_config(&view, cfg.clone())
                .err()
                .with_context(|| format!("{label}: expected catalog open validation refusal"))?;
            assert!(
                format!("{cat_err:#}").contains(&record_name),
                "{label}: catalog error must name offending tensor {record_name}, got: {cat_err:#}"
            );

            let allocs_before = fixture.events()?.matches('D').count();
            let err =
                Qwen4Fitq2CoreArenas::allocate(&devices, &view, &cfg, &good_plan, &owners, true)
                    .err()
                    .with_context(|| format!("{label}: expected shape validation refusal"))?;
            let msg = format!("{err:#}");
            assert!(
                msg.contains(&record_name),
                "{label}: error must name offending tensor {record_name}, got: {msg}"
            );
            assert_eq!(
                fixture.events()?.matches('D').count(),
                allocs_before,
                "{label}: rejected exact operand must not allocate any GPU arena"
            );
        }
        Ok(())
    }
}
