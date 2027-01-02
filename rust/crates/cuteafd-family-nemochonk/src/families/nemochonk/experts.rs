//! NemoChonk routed MXFP4 expert execution (`W4A8` ungated `clamped_relu2` in latent space).
//!
//! Trunk routed sublayers (`layers.{sublayer}.experts.{e}.w{1,2}.*`) run either:
//! - Onboarded on RTX GPU 0 through the shared `Whole<'a>` owner over
//!   `<libdir>/fp8/fp8-nemochonk_{nano,flash}/tp1` (BF16 latent input), OR
//! - Offloaded to Sparks over `SparkLink<'a>` (`SparkIngress::Fp8K32`: coordinator
//!   quantizes BF16 latent rows via `NemoChonkExpertInputQuant`, sends over RDMA/verbs
//!   via `shared::latent_moe`, Sparks run SM121 W4A8 MXFP4 `clamped_relu2`, and
//!   coordinator lands & FP32-reduces rank partials into BF16 latent sum).
//!
//! Native MTP routed experts (`mtp_layers.0.experts.{e}.w{1,2}.*`, logical layer
//! `cfg.n_layers`) share the coordinator MXFP4 package with their own weight arena,
//! scratch, and completion fence (`MtpExperts<'a>`).
use crate::shared::{
    dense_trellis::retain_partial,
    experts::{
        cache::{
            in_online_step, ExpertMapState, Fitq2LayerDeviceTarget, FixedMapUse, OnlineCacheTelemetry, OnlineStepDriver, PrefillSplit,
            RepackDestOwner, SplitWave, SwapEpoch, WaveRouteObserver,
        },
        exl3::{
            self,
            execution::{Exl3Modules, Exl3Prefill},
        },
        fp8::{self, Fp8Experts, Fp8Modules, Fp8Weights},
        rtx::{
            exl3::{
                fitq2::{fitq2_rtx_packages_workspace_requests, fitq2_rtx_workspace_requests},
                Exl3Tp2, Exl3Tp2Weights,
            },
            fp8moe::Fp8MoeTp2,
            whole::Whole,
            ExpertInput, Routes, RtxExpertLayer, RtxSelectionPolicy, RtxShard,
        },
    },
    fitq2_staging::{
        stage_routed_layer, stage_routed_layer_to_device_arena, Fitq2ArenaSink, StagedRoutedLayer,
        StagingStats,
    },
    latent_moe::{
        abort_latent_wave, land_and_reduce_latent_wave_with_residual, row_view, send_latent_wave,
        send_latent_wave_masked, LatentExpertRoute, LatentMoeGeometry, LatentNormMode,
        LatentSparkSource,
    },
    memory::{
        device::{copy_device_ordered, Allocation, Device, DeviceOwner},
        weight_arena::DeviceWeightArena,
        Tag,
    },
    prefill_pipeline::ReplyOrigins,
    prefix::view,
    spark_intake::SparkLink,
    spark_waves::{single_reply_eligible, RequestPlane, Waves, WaveTicket, IN_PLACE_MIN_BYTES, MAX_CARDS},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{ExpertGeometry, ExpertPackage, SparkIngress};
use cuteafd_ffi::{
    expert_usage::UsagePhase, nemochonk::NemoChonkExpertInputQuant, CuteafdDeviceBuffer as Buffer, F32Bf16Narrow,
    NativeLibrary,
};
use cuteafd_loader_io::Exl3Codebook;
use cuteafd_loader_nemochonk::{
    families::nemochonk::config::NemoChonkConfig,
    plan::families::nemochonk as plan,
};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{ExpertTileOrder, RtxWorkspace},
        fp8_experts::{ExpertFormat, Fp8ExpertTensors},
    },
    placement::expert_cache::{Fitq2PartialCacheAdmission},
    plan::{
        checkpoint::CheckpointView,
        fitq_decode::{self, RoutedPrograms},
        fitq_prefill,
    },
    OfficialV41Catalog, V41Exl3Layer,
};
use cuteafd_transport::ExpertV2SourceKind;
use std::{
    collections::BTreeMap,
    ffi::c_void,
    net::SocketAddr,
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Resolve `<libdir>/fp8/fp8-nemochonk_{nano,flash}/tp<tp>` for the process expert geometry.
pub fn package_directory(native_lib: &Path, tp: usize) -> PathBuf {
    fp8::package_directory(native_lib, tp, ExpertFormat::Mxfp4)
}

/// Resolve and fail-closed verify the installed RTX EXL3/FITQ ungated routed-expert package
/// directory (`<libdir>/exl3/exl3-nemochonk_{nano,flash}-k<tiers>[-mul1|-fitq]/rtx-tp<tp>`).
/// Refuses cleanly (no BF16 dequant fallback) whenever the ungated package is not yet exported.
pub fn exl3_package_directory(
    native_lib: &Path,
    cfg: &NemoChonkConfig,
    codebook: Exl3Codebook,
    tiers: &[usize],
    tp: usize,
) -> Result<PathBuf> {
    let family = plan::exl3_package_family(cfg).with_context(|| {
        format!(
            "NemoChonk EXL3/FITQ routed experts require Nano or Flash geometry (dim={}, latent={}, inter={})",
            cfg.dim, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim
        )
    })?;
    let pkg_name = exl3::package_name_for(family, tiers, codebook);
    let root = native_lib.parent().unwrap_or(Path::new("."));
    let layout = format!("rtx-tp{tp}");
    let dir = exl3::aot_package_layout(root, &pkg_name, &layout);
    ensure!(
        dir.is_dir(),
        "NemoChonk ungated EXL3/{} routed-expert package {} is not installed at {} \
         (refusing fallback; build {pkg_name} with `package_exl3_aot.py build --codebook {}` \
         and install it with `package_exl3_aot.py install`)",
        codebook.marker(),
        pkg_name,
        dir.display(),
        codebook.marker(),
    );
    Ok(dir)
}

/// Fail-closed pure-CPU validation of an exported `v41_exl3.json` manifest for NemoChonk
/// native FITQ 2.0 ungated `clamped_relu2` routed experts (delegating to the single shared
/// validator in `cuteafd-loader-nemochonk`).
pub fn validate_fitq2_routed_manifest(
    manifest: &serde_json::Value,
    cfg: &NemoChonkConfig,
    tiers: &[usize],
    a8_block: Option<cuteafd_loader_io::formats::fitq2::A8Block>,
    requested: cuteafd_loader_placement::plan::fitq_prefill::Request,
) -> Result<cuteafd_loader_placement::plan::fitq_prefill::Policy> {
    cuteafd_loader_nemochonk::families::nemochonk::fitq2::verify_fitq2_routed_manifest(
        manifest, cfg, tiers, None, None, a8_block, requested,
    )
}

/// Allocate one immutable [`DeviceWeightArena`] sized byte-for-byte to a `#1061`
/// [`RoutedLayerStaging`] descriptor (`other_bytes == 0`) for an ungated NemoChonk trunk or
/// MTP FITQ 2.0 routed layer.
pub fn allocate_fitq2_routed_arena<'a>(
    device: Device<'a>,
    plan: &cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging,
    arena_id: impl Into<String>,
    is_mtp: bool,
) -> Result<DeviceWeightArena<'a>> {
    ensure!(
        !plan.gated,
        "{}: NemoChonk FITQ 2.0 routed arena requires ungated clamped_relu2 experts",
        plan.layer_prefix
    );
    let layout = plan.arena_layout(arena_id)?;
    let tag = if is_mtp {
        cuteafd_core::memory_layout::ArenaTag::drafter_weights("nemochonk/mtp-experts")
    } else {
        cuteafd_core::memory_layout::ArenaTag::weights("nemochonk/experts")
    };
    DeviceWeightArena::new(device, layout, tag)
}

/// Stream one ungated NemoChonk FITQ 2.0 routed layer into any [`Fitq2ArenaSink`]
/// exclusively via shared `#1061` [`stage_routed_layer`] (single-owner `fq6`/`fq4`/N64-major
/// transforms, zero whole-layer host copies, zero `s_row` scanning).
pub fn stage_fitq2_routed_layer_to_sink(
    snapshot: &Path,
    plan: &cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging,
    sink: &mut dyn Fitq2ArenaSink,
) -> Result<StagingStats> {
    ensure!(
        !plan.gated,
        "{}: NemoChonk FITQ 2.0 routed staging requires ungated clamped_relu2 experts",
        plan.layer_prefix
    );
    stage_routed_layer(snapshot, plan, sink)
}

/// Stream one ungated NemoChonk FITQ 2.0 routed layer directly into a preplanned
/// [`DeviceWeightArena`] exclusively via shared `#1061` [`stage_routed_layer_to_device_arena`].
pub fn stage_fitq2_routed_layer_into_arena<'a>(
    device: Device<'a>,
    snapshot: &Path,
    arena: &'a DeviceWeightArena<'a>,
    plan: &cuteafd_loader_placement::formats::fitq2::RoutedLayerStaging,
) -> Result<StagedRoutedLayer<'a>> {
    ensure!(
        !plan.gated,
        "{}: NemoChonk FITQ 2.0 routed staging requires ungated clamped_relu2 experts",
        plan.layer_prefix
    );
    stage_routed_layer_to_device_arena(device, snapshot, arena, plan)
}

/// Preload the exact compiled MXFP4 expert package for `(layer, tp, rank)` inside
/// `InventoryPhase::PreWeight` so its CUDA module footprint is captured in the pre-weight sample.
pub fn preload_modules(
    native_lib: &Path,
    tensors: &Fp8ExpertTensors,
    layer: usize,
    tp: usize,
    rank: usize,
) -> Result<Fp8Modules> {
    let base = package_directory(native_lib, tp);
    let layer_tensors = tensors.for_coordinator().for_layer_metadata(layer)?;
    let (dir, _slicing) = fp8::exact_layout(&base, &layer_tensors, tp, rank);
    let policy = cuteafd_loader_plan::plan::fp8_prefill::Policy::from_env()
        .map_err(anyhow::Error::msg)?;
    Fp8Modules::load(&dir, None, &policy)
        .with_context(|| format!("preloading NemoChonk MXFP4 expert package {}", dir.display()))
}

/// Native 1-layer MTP MXFP4 routed experts (`mtp_layers.0.experts.*`, layer `cfg.n_layers`).
pub struct MtpExperts<'a> {
    device: Device<'a>,
    layer: usize,
    latent_dim: usize,
    max_rows: usize,
    workspace_bytes: usize,
    experts: DeviceOwner<'a, Fp8Experts<'a>>,
    output: Allocation<'a>,
}

impl<'a> MtpExperts<'a> {
    /// Static package metadata query returning exact `(scratch_bytes, output_bytes)`
    /// with zero CUDA allocations, for exact placement admission before weight loading.
    pub fn plan_workspace(
        tensors: &Fp8ExpertTensors,
        native_lib: &Path,
        layer: usize,
        max_rows: usize,
    ) -> Result<cuteafd_loader_nemochonk::families::nemochonk::workspace::RtxExpertWorkspace> {
        ensure!(max_rows > 0, "NemoChonk MTP experts require positive max_rows");
        ensure!(tensors.has_layer(layer), "NemoChonk checkpoint lacks MTP expert layer {layer}");
        let dir = package_directory(native_lib, 1);
        let layer_tensors = tensors.for_coordinator().for_layer_metadata(layer)?;
        let (dir, _slicing) = fp8::exact_layout(&dir, &layer_tensors, 1, 0);
        // SAFETY: only trusted generated native packages are accepted by the service.
        let metadata = unsafe { cuteafd_ffi::fp8_moe::Fp8MoeMetadata::read(&dir) }
            .with_context(|| format!("reading NemoChonk MTP MXFP4 metadata {}", dir.display()))?;
        let (scratch_bytes, output_bytes, _) = cuteafd_loader_placement::serving_capacity::fp8moe_tp2_workspace(
            metadata.scratch_for(max_rows)?,
            tensors.shape().hidden,
            max_rows,
        )?;
        Ok(cuteafd_loader_nemochonk::families::nemochonk::workspace::RtxExpertWorkspace {
            scratch: u64::try_from(scratch_bytes)?,
            output: u64::try_from(output_bytes)?,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        device: Device<'a>,
        tensors: &Fp8ExpertTensors,
        directory: &Path,
        layer: usize,
        max_rows: usize,
        budget: usize,
        preloaded: Option<Fp8Modules>,
    ) -> Result<Self> {
        ensure!(max_rows > 0, "NemoChonk MTP experts require positive max_rows");
        ensure!(tensors.has_layer(layer), "NemoChonk checkpoint lacks MTP expert layer {layer}");
        let latent_dim = tensors.shape().hidden;
        let output_bytes = max_rows
            .checked_mul(latent_dim)
            .and_then(|n| n.checked_mul(2))
            .context("NemoChonk MTP expert output bytes overflow")?;
        let layer_tensors = tensors.for_coordinator().for_layer_metadata(layer)?;
        let (dir, _slicing) = fp8::exact_layout(directory, &layer_tensors, 1, 0);
        let experts = device.own(|| -> Result<Fp8Experts<'a>> {
            let weights = Fp8Weights::load_with_modules(
                device.library,
                &layer_tensors,
                &dir,
                None,
                &[layer],
                1,
                0,
                max_rows,
                budget.saturating_sub(output_bytes),
                preloaded,
            )?;
            ensure!(
                !weights.wire_input(),
                "NemoChonk coordinator MTP MXFP4 package must take BF16 latent inputs"
            );
            Fp8Experts::from_shared(device.library, weights, max_rows)
        })?;
        let scratch_bytes = experts.scratch_bytes();
        let workspace_bytes = scratch_bytes
            .checked_add(output_bytes)
            .context("NemoChonk MTP expert workspace overflow")?;
        let output = Allocation::new(
            device,
            output_bytes,
            Tag::drafter_workspace("nemochonk.mtp.experts.output"),
        )?;
        Ok(Self {
            device,
            layer,
            latent_dim,
            max_rows,
            workspace_bytes,
            experts,
            output,
        })
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn workspace_bytes(&self) -> usize {
        self.workspace_bytes
    }

    /// Prime all MTP MXFP4 capacities `<= max_rows` on `stream` before CUDA graph capture so
    /// lazy CUDA module initialization cannot run inside `cudaStreamBeginCapture`.
    ///
    /// # Safety
    /// `latent_in`, `ids`, `weights`, and `latent_out` are zeroed admitted buffers on `stream`'s
    /// device covering `max_rows`, with no pending peer waits on `stream`.
    pub unsafe fn prime(
        &mut self,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let top = self
            .experts
            .module
            .info()
            .capacity_for(self.max_rows)
            .context("NemoChonk MTP expert priming capacity")?;
        let capacities: Vec<usize> = self
            .experts
            .module
            .info()
            .capacities
            .iter()
            .copied()
            .filter(|&c| c <= top)
            .collect();
        for capacity in capacities {
            let rows = capacity.min(self.max_rows);
            // SAFETY: caller provides zeroed startup buffers on an idle stream.
            unsafe { self.enqueue_routed(rows, latent_in, ids, weights, latent_out, stream)? };
            self.device.run(|| {
                // SAFETY: startup stream is retained and idle.
                unsafe { self.device.library.cuda_stream_synchronize(stream) }
            })?;
        }
        Ok(())
    }

    /// Execute `mtp_layers.0` routed experts for `rows` latent rows into `latent_out` (`BF16 [rows, latent]`).
    ///
    /// # Safety
    /// `latent_in`, `ids`, `weights`, and `latent_out` are valid non-overlapping device buffers
    /// on `stream`'s device retained through stream completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_routed(
        &mut self,
        rows: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            (1..=self.max_rows).contains(&rows),
            "NemoChonk MTP expert rows {rows} outside 1..={}",
            self.max_rows
        );
        let bytes = rows
            .checked_mul(self.latent_dim)
            .and_then(|n| n.checked_mul(2))
            .context("NemoChonk MTP expert output extent overflow")?;
        ensure!(
            latent_in.bytes >= bytes && latent_out.bytes >= bytes,
            "NemoChonk MTP expert latent buffer smaller than {bytes} B"
        );
        self.device.run(|| {
            // SAFETY: caller upholds retained operand buffers and stream serialization.
            unsafe {
                self.experts.run(
                    0,
                    rows,
                    latent_in.ptr,
                    ids.ptr,
                    weights.ptr,
                    self.output.buffer.ptr,
                    stream,
                )?;
                let src = Buffer { bytes, ..self.output.buffer };
                let dst = Buffer { bytes, ..latent_out };
                copy_device_ordered(self.device.library, dst, src, bytes, stream)
            }
        })
    }
}

/// An in-flight latent-space Spark wave covering all `rows` of one step or unit in `layer`.
pub struct SparkWave {
    pub layer: usize,
    pub rows: usize,
    pub slot: Option<usize>,
    ticket: WaveTicket,
    /// Card partial sum for a split prefill wave (#1645 / #1657): BF16 `[rows, latent]` on 1×RTX
    /// (added directly when the wave lands) or GPU 0's FP32 `[rows, latent]` TP2 half on 2×RTX
    /// (reduced with GPU 1's half into `prefill.hot_reduced` before landing).
    hot: Option<Buffer>,
}

impl SparkWave {
    pub fn has_hot(&self) -> bool {
        self.hot.is_some()
    }

    pub fn take_hot(&mut self) -> Option<Buffer> {
        self.hot.take()
    }

    pub fn is_timed(&self) -> bool {
        self.ticket.is_timed()
    }
}

/// Runs `run` as one step of the online expert map of `experts(owner)`. The step ends also when `run` fails, so the map
/// can move again once `stream` has passed it.
///
/// # Safety
/// As [`RoutedExperts::begin_online_expert_step`] and [`RoutedExperts::end_online_expert_step`]; `run` submits on `stream`.
pub unsafe fn in_online_expert_step<'a, T>(
    owner: &mut T,
    experts: impl Fn(&mut T) -> &mut RoutedExperts<'a>,
    device: Device<'a>,
    stream: *mut c_void,
    run: impl FnOnce(&mut T) -> Result<()>,
) -> Result<()> {
    // SAFETY: forwarded caller contract, on one stream.
    in_online_step(owner, |owner| device.run(|| unsafe { experts(owner).begin_online_expert_step(stream) }), run,
        // SAFETY: as above, on the same stream.
        |owner, step| device.run(|| unsafe { experts(owner).end_online_expert_step(step, stream) }))
}

/// Multi-card (`1..=2` RTX) variant of [`in_online_expert_step`]: synchronizes all cards to the
/// exact same [`SwapEpoch`] and records per-card step completion events even on error.
///
/// # Safety
/// As [`RoutedExperts::begin_online_expert_step_multi`] and
/// [`RoutedExperts::end_online_expert_step_multi`]; `run` submits on `streams`.
pub unsafe fn in_online_expert_step_multi<'a, T>(
    owner: &mut T,
    experts: impl Fn(&mut T) -> &mut RoutedExperts<'a>,
    streams: &[*mut c_void],
    run: impl FnOnce(&mut T) -> Result<()>,
) -> Result<()> {
    // SAFETY: forwarded caller contract; `begin_online_expert_step_multi` enters each card's device.
    in_online_step(owner, |owner| unsafe { experts(owner).begin_online_expert_step_multi(streams) }, run,
        // SAFETY: as above, on the exact same streams.
        |owner, step| unsafe { experts(owner).end_online_expert_step_multi(step, streams) })
}

/// Wire transport decision for one Spark send slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WireDispatch {
    /// Write quantized wire rows into retained `request_planes[slot].slice()` and submit via
    /// `LatentSparkSource::InPlace` (`Waves::send_from` reads device memory directly over RDMA
    /// when `link.in_place && wire_bytes >= IN_PLACE_MIN_BYTES`, or falls back to `Staged`).
    InPlaceSlot { slot: usize, expected_zero_copy: bool },
    /// Write quantized wire rows into transient `wire_scratch` and submit via `LatentSparkSource::Staged`.
    StagedScratch,
}

/// Choose between a retained prefill `RequestPlane` (`InPlace`) and transient `wire_scratch`
/// (`Staged`), enforcing the per-slot pre-write reuse fence before any GPU kernel writes the plane.
pub(crate) fn select_wire_dispatch(
    kind: ExpertV2SourceKind,
    slot: Option<usize>,
    wire_bytes: usize,
    slot_in_flight: &[bool],
    plane_len: Option<usize>,
) -> Result<WireDispatch> {
    if kind != ExpertV2SourceKind::Prefill {
        return Ok(WireDispatch::StagedScratch);
    }
    let Some(slot) = slot else {
        return Ok(WireDispatch::StagedScratch);
    };
    let Some(&in_flight) = slot_in_flight.get(slot) else {
        return Ok(WireDispatch::StagedScratch);
    };
    let Some(cap) = plane_len else {
        return Ok(WireDispatch::StagedScratch);
    };
    ensure!(
        !in_flight,
        "NemoChonk Spark prefill request plane slot {slot} already has an unlanded wave in flight; refusing overwrite before land fence"
    );
    ensure!(
        wire_bytes <= cap,
        "NemoChonk Spark prefill wire payload {wire_bytes} B exceeds retained request plane slot {cap} B"
    );
    Ok(WireDispatch::InPlaceSlot {
        slot,
        expected_zero_copy: wire_bytes >= IN_PLACE_MIN_BYTES,
    })
}

/// Construct `waves` disjoint `RequestPlane` slices sharing one host-page-aligned device region
/// (registering one whole RDMA MR per Spark rank across all prefill slots).
///
/// # Safety
/// As [`RequestPlane::new_at`]: `backing` must outlive every transport link registration on
/// `region` (enforced by field drop order in [`SparkExperts`] plus `NemoChonkExecution::shutdown`).
pub(crate) unsafe fn build_request_planes(
    region: Buffer,
    backing: Buffer,
    slot_bytes: usize,
    waves: usize,
) -> Result<Vec<RequestPlane>> {
    ensure!(waves > 0 && slot_bytes > 0, "NemoChonk Spark request planes require positive waves and slot bytes");
    (0..waves)
        .map(|slot| {
            let offset = slot
                .checked_mul(slot_bytes)
                .context("NemoChonk Spark request plane slot offset overflow")?;
            // SAFETY: caller upholds `RequestPlane::new_at` lifetime & stream-ordering invariants.
            unsafe { RequestPlane::new_at(region, offset, slot_bytes, backing) }
        })
        .collect()
}

/// The exchange under [`SparkExperts`]: the live link, or a recorder of its requests in tests.
enum Wire<'a> {
    Link(SparkLink<'a>),
    #[cfg(test)]
    Mock(crate::shared::spark_waves::test_support::MockExchange<'a>),
}

impl<'a> Wire<'a> {
    fn exchange(&mut self) -> Result<&mut Waves<'a>> {
        match self {
            Self::Link(link) => link.exchange(),
            #[cfg(test)]
            Self::Mock(mock) => Ok(&mut mock.waves),
        }
    }
}

/// Spark-hosted home for non-onboarded trunk routed sublayers
/// (`SparkIngress::Fp8K32` for MXFP4, `SparkIngress::Bf16` for EXL3/FITQ).
pub struct SparkExperts<'a> {
    /// Declared FIRST so transport QP registrations drop before `_wire_alloc` frees.
    link: Wire<'a>,
    library: &'a NativeLibrary,
    request_planes: Vec<RequestPlane>,
    slot_in_flight: Vec<bool>,
    _wire_alloc: Option<Allocation<'a>>,
    in_place_logged: bool,
    geometry: LatentMoeGeometry,
    layer_range: Range<usize>,
    placement_version: u64,
    decode_rows: usize,
    unit_rows: usize,
    sequence: u64,
}

/// Validated `shared::latent_moe::LatentMoeGeometry` for a NemoChonk config and ingress mode.
pub fn latent_geometry_for(
    cfg: &NemoChonkConfig,
    ingress: SparkIngress,
) -> Result<LatentMoeGeometry> {
    let geometry = LatentMoeGeometry {
        hidden: cfg.dim,
        latent: cfg.moe.expert_latent_dim,
        experts: cfg.moe.num_experts,
        topk: cfg.moe.num_experts_per_tok,
        norm: if cfg.moe.expert_latent_rms_norm {
            LatentNormMode::Separate
        } else {
            LatentNormMode::None
        },
        ingress,
    };
    geometry.validate()?;
    Ok(geometry)
}

/// Validated `shared::latent_moe::LatentMoeGeometry` for a NemoChonk MXFP4 config (`SparkIngress::Fp8K32`).
pub fn latent_geometry(cfg: &NemoChonkConfig) -> Result<LatentMoeGeometry> {
    latent_geometry_for(cfg, SparkIngress::Fp8K32)
}

/// One wave carries a whole decode step or prefill unit. The decode plan sends a layer's rows
/// before its mixer, which reuses the workspace stage, so nothing of the reply may land in the
/// stage before `SparkLand`: a step split over several waves would lose its earlier parts.
fn require_single_wave(link_rows: usize, decode_rows: usize, unit_rows: usize) -> Result<()> {
    ensure!(
        decode_rows > 0 && unit_rows > 0 && decode_rows.max(unit_rows) <= link_rows,
        "NemoChonk Spark link of {link_rows} rows cannot carry a decode step ({decode_rows} rows) and a prefill unit ({unit_rows} rows) in one wave each"
    );
    Ok(())
}

impl<'a> SparkExperts<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        link: SparkLink<'a>,
        library: &'a NativeLibrary,
        cfg: &NemoChonkConfig,
        placement_version: u64,
        decode_rows: usize,
        unit_rows: usize,
        link_rows: usize,
        request_planes: Vec<RequestPlane>,
        wire_alloc: Option<Allocation<'a>>,
    ) -> Result<Self> {
        Self::new_with_ingress(
            link,
            library,
            cfg,
            SparkIngress::Fp8K32,
            placement_version,
            decode_rows,
            unit_rows,
            link_rows,
            request_planes,
            wire_alloc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_ingress(
        link: SparkLink<'a>,
        library: &'a NativeLibrary,
        cfg: &NemoChonkConfig,
        ingress: SparkIngress,
        placement_version: u64,
        decode_rows: usize,
        unit_rows: usize,
        link_rows: usize,
        request_planes: Vec<RequestPlane>,
        wire_alloc: Option<Allocation<'a>>,
    ) -> Result<Self> {
        Self::over(
            Wire::Link(link), library, cfg, ingress, placement_version, decode_rows, unit_rows, link_rows,
            request_planes, wire_alloc,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn over(
        link: Wire<'a>,
        library: &'a NativeLibrary,
        cfg: &NemoChonkConfig,
        ingress: SparkIngress,
        placement_version: u64,
        decode_rows: usize,
        unit_rows: usize,
        link_rows: usize,
        request_planes: Vec<RequestPlane>,
        wire_alloc: Option<Allocation<'a>>,
    ) -> Result<Self> {
        ensure!(placement_version > 0, "NemoChonk Spark requests need a positive placement version");
        require_single_wave(link_rows, decode_rows, unit_rows)?;
        ensure!(
            request_planes.is_empty() || wire_alloc.is_some(),
            "NemoChonk Spark retained RequestPlanes require an owned backing allocation"
        );
        let geometry = latent_geometry_for(cfg, ingress)?;
        let slot_in_flight = vec![false; request_planes.len()];
        Ok(Self {
            link,
            library,
            request_planes,
            slot_in_flight,
            _wire_alloc: wire_alloc,
            in_place_logged: false,
            geometry,
            layer_range: 0..cfg.n_layers,
            placement_version,
            decode_rows,
            unit_rows,
            sequence: 0,
        })
    }

    pub fn link(&mut self) -> &mut SparkLink<'a> {
        match &mut self.link {
            Wire::Link(link) => link,
            #[cfg(test)]
            Wire::Mock(_) => unreachable!("the recorded exchange has no link"),
        }
    }

    pub fn geometry(&self) -> LatentMoeGeometry {
        self.geometry
    }

    /// Quantize the `rows` rows of BF16 `latent_in` into either a retained
    /// `RequestPlane` (eligible prefill slot -> `LatentSparkSource::InPlace`) or transient
    /// `wire_scratch` (`Decode`/`MtpVerify`/ineligible -> `LatentSparkSource::Staged`) and send
    /// the latent Spark wave over device-driven RDMA/verbs.
    ///
    /// # Safety
    /// All device buffers are live on `stream`'s device and ordered on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn send_slice(
        &mut self,
        quant: &NemoChonkExpertInputQuant<'_>,
        sm_count: usize,
        layer: usize,
        rows: usize,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        latent_in: Buffer,
        (ids, weights): (Buffer, Buffer),
        wire_scratch: Buffer,
        origins: Option<ReplyOrigins>,
        stream: *mut c_void,
    ) -> Result<SparkWave> {
        // SAFETY: forwarded from caller's buffer/stream contract with no cold-route masks.
        unsafe {
            self.send_slice_inner(
                quant,
                sm_count,
                layer,
                rows,
                kind,
                slot,
                latent_in,
                (ids, weights),
                None,
                wire_scratch,
                origins,
                stream,
            )
        }
    }

    /// Masked variant of [`Self::send_slice`] (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`, `#1520` §5.4 / `#1574`):
    /// the Sparks compute only the routes of `cold_masks`.
    ///
    /// # Safety
    /// As [`Self::send_slice`], plus `cold_masks` is a live `rows * 4`-byte device buffer on
    /// `stream`'s device populated by `split_routes_by_bitset` earlier on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn send_slice_masked(
        &mut self,
        quant: &NemoChonkExpertInputQuant<'_>,
        sm_count: usize,
        layer: usize,
        rows: usize,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        latent_in: Buffer,
        routes: (Buffer, Buffer),
        cold_masks: Buffer,
        wire_scratch: Buffer,
        origins: Option<ReplyOrigins>,
        stream: *mut c_void,
    ) -> Result<SparkWave> {
        // SAFETY: forwarded from caller's buffer/stream contract with live `cold_masks`.
        unsafe {
            self.send_slice_inner(
                quant,
                sm_count,
                layer,
                rows,
                kind,
                slot,
                latent_in,
                routes,
                Some(cold_masks),
                wire_scratch,
                origins,
                stream,
            )
        }
    }

    /// Shared staged / in-place / masked Spark latent wave dispatch implementation.
    ///
    /// # Safety
    /// All operand device buffers (`latent_in`, `ids`, `weights`, optional `cold_masks`, and
    /// `wire_scratch`) must be live on `stream`'s device, bounds-checked for `rows`, and ordered
    /// on `stream` through completion of the queued send.
    #[allow(clippy::too_many_arguments)]
    unsafe fn send_slice_inner(
        &mut self,
        quant: &NemoChonkExpertInputQuant<'_>,
        sm_count: usize,
        layer: usize,
        rows: usize,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        latent_in: Buffer,
        (ids, weights): (Buffer, Buffer),
        cold_masks: Option<Buffer>,
        wire_scratch: Buffer,
        origins: Option<ReplyOrigins>,
        stream: *mut c_void,
    ) -> Result<SparkWave> {
        let dtype = self.geometry.wire_dtype(rows, kind)?;
        let bf16_stride = self.geometry.bf16_latent_row_bytes()?;
        let route_stride = self.geometry.topk * 4;
        let wire_stride = self.geometry.wire_row_bytes_for(dtype)?;
        let wire_bytes = rows
            .checked_mul(wire_stride)
            .context("NemoChonk Spark wire payload overflow")?;

        let src = row_view(latent_in, 0, rows, bf16_stride)?;
        let ids_slice = row_view(ids, 0, rows, route_stride)?;
        let weights_slice = row_view(weights, 0, rows, route_stride)?;
        let masks_slice = cold_masks
            .map(|masks| view(masks, 0, rows.checked_mul(4).context("NemoChonk mask bytes overflow")?))
            .transpose()?;

        let plane_len = slot
            .and_then(|idx| self.request_planes.get(idx))
            .map(|plane| plane.slice().bytes);
        let dispatch = select_wire_dispatch(
            kind,
            slot,
            wire_bytes,
            &self.slot_in_flight,
            plane_len,
        )?;
        let staged_source = match self.geometry.ingress {
            SparkIngress::Fp8K32 => {
                let wire_out = match dispatch {
                    WireDispatch::InPlaceSlot { slot, .. } => {
                        row_view(self.request_planes[slot].slice(), 0, rows, wire_stride)?
                    }
                    WireDispatch::StagedScratch => row_view(wire_scratch, 0, rows, wire_stride)?,
                };
                // SAFETY: `src` and `wire_out` are bounds-checked row views on `stream`'s device; for
                // `InPlaceSlot`, `select_wire_dispatch` verified `!slot_in_flight[slot]` before writing.
                unsafe { quant.launch(rows, sm_count, src, wire_out, stream)? };
                wire_out
            }
            SparkIngress::Bf16 => match dispatch {
                WireDispatch::InPlaceSlot { slot, .. } => {
                    let wire_out =
                        row_view(self.request_planes[slot].slice(), 0, rows, wire_stride)?;
                    // SAFETY: `src` and `wire_out` are disjoint bounds-checked row views on `stream`'s
                    // device; `select_wire_dispatch` verified `!slot_in_flight[slot]`.
                    unsafe { copy_device_ordered(self.library, wire_out, src, wire_bytes, stream)? };
                    wire_out
                }
                WireDispatch::StagedScratch => src,
            },
            other => bail!("unsupported NemoChonk Spark ingress {other:?}"),
        };
        let sequence = self
            .sequence
            .checked_add(1)
            .context("NemoChonk Spark request sequence overflow")?;
        let layout = if masks_slice.is_some() {
            self.geometry.route_staging_masked(rows, dtype)?
        } else {
            self.geometry.route_staging(rows, dtype)?
        };
        let geom = self.geometry;
        let version = self.placement_version;
        let range = self.layer_range.clone();
        let max_rows = if kind == ExpertV2SourceKind::Prefill {
            self.unit_rows
        } else {
            self.decode_rows
        };
        let combined_reply = origins.as_ref().map_or_else(
            || single_reply_eligible(rows, kind),
            ReplyOrigins::combined_reply_eligible,
        );
        let build = Box::new(move |routes, wire| {
            let mut request = geom.build_request_with_dtype(
                version,
                layer,
                range.clone(),
                0,
                rows,
                max_rows,
                sequence,
                kind,
                dtype,
                routes,
                wire,
                true,
            )?;
            if let Some(origins) = origins {
                origins.apply(&mut request)?;
            }
            Ok(request)
        });
        let exchange = self.link.exchange()?;
        let link_in_place = exchange.in_place_requests();
        let (ticket, active_slot) = match (dispatch, masks_slice) {
            (WireDispatch::InPlaceSlot { slot, expected_zero_copy }, masks) => {
                let plane = &self.request_planes[slot];
                let plane_offset = plane.offset();
                let region_bytes = plane.region().bytes;
                let (routes, source) = ([ids_slice, weights_slice], LatentSparkSource::InPlace(plane));
                // SAFETY: `plane` is a 64 KiB-aligned retained `RequestPlane` owned by
                // `self._wire_alloc` (quiesced before drop), `!slot_in_flight[slot]` holds, and
                // `quant.launch` populated `plane` earlier on `stream` alongside `ids_slice`/`weights_slice`
                // and the optional `masks`.
                let ticket = unsafe {
                    match masks {
                        Some(masks) => send_latent_wave_masked(
                            exchange, rows, combined_reply, layout, routes, masks, source, stream, build,
                        )?,
                        None => send_latent_wave(
                            exchange, rows, combined_reply, layout, routes, source, stream, build,
                        )?,
                    }
                };
                self.slot_in_flight[slot] = true;
                if !self.in_place_logged && expected_zero_copy {
                    self.in_place_logged = true;
                    tracing::info!(
                        slot,
                        rows,
                        wire_bytes,
                        plane_offset,
                        region_bytes,
                        in_place_device_rdma = link_in_place,
                        "NemoChonk Spark prefill wave dispatched via retained RequestPlane"
                    );
                }
                (ticket, Some(slot))
            }
            (WireDispatch::StagedScratch, Some(masks)) => {
                // SAFETY: `staged_source`, `ids_slice`, `weights_slice`, and `masks` are
                // bounds-checked device views populated earlier on `stream`.
                let ticket = unsafe {
                    send_latent_wave_masked(
                        exchange,
                        rows,
                        combined_reply,
                        layout,
                        [ids_slice, weights_slice],
                        masks,
                        LatentSparkSource::Staged(staged_source),
                        stream,
                        build,
                    )?
                };
                (ticket, None)
            }
            (WireDispatch::StagedScratch, None) => {
                // SAFETY: `staged_source`, `ids_slice`, and `weights_slice` are bounds-checked views on
                // `stream`'s device populated earlier on `stream`; `Staged` copies into the send ring on `stream`.
                let ticket = unsafe {
                    send_latent_wave(
                        exchange,
                        rows,
                        combined_reply,
                        layout,
                        [ids_slice, weights_slice],
                        LatentSparkSource::Staged(staged_source),
                        stream,
                        build,
                    )?
                };
                (ticket, None)
            }
        };
        self.sequence = sequence;
        Ok(SparkWave {
            layer,
            rows,
            slot: active_slot,
            ticket,
            hot: None,
        })
    }

    /// Land `wave` on `stream` (device wait) and FP32-reduce all Spark rank partials, plus an optional BF16
    /// latent-space `residual` (the card's hot-expert sum, `#1574`), into the first `wave.rows` rows of `latent_out`
    /// with a single final BF16 rounding.
    /// Releases the prefill slot's pre-write reuse fence only after `land` queues the device wait.
    ///
    /// # Safety
    /// `latent_out` is a disjoint BF16 latent buffer on `stream`'s device retained through completion.
    /// Any `Some(residual)` buffer is live on `stream`'s device covering at least `wave.rows * latent * 2` bytes and populated earlier on `stream`.
    pub unsafe fn land_slice_with_residual(
        &mut self,
        wave: SparkWave,
        residual: Option<Buffer>,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let bf16_stride = self.geometry.bf16_latent_row_bytes()?;
        let dst = row_view(latent_out, 0, wave.rows, bf16_stride)?;
        let res = residual
            .map(|buf| row_view(buf, 0, wave.rows, bf16_stride))
            .transpose()?;
        let exchange = self.link.exchange()?;
        // SAFETY: `dst` (and optional `res`) are bounds-checked `[wave.rows, bf16_stride]` views on
        // `stream`'s device retained through completion, and `wave.ticket` came from `exchange`.
        unsafe { land_and_reduce_latent_wave_with_residual(exchange, wave.ticket, res, dst, stream)? };
        if let Some(slot) = wave.slot {
            if let Some(in_flight) = self.slot_in_flight.get_mut(slot) {
                *in_flight = false;
            }
        }
        Ok(())
    }

    /// Queue card `card`'s finish-time stamp ([`Waves::card_done`]) on `stream` (switching to
    /// `device` only when `wave` is timed) before [`Self::land_slice_with_residual`] lands `wave`.
    /// No-op without a timed masked wave (`EXPERT_SWAP_BOUNDARY=static` or unmasked layers).
    ///
    /// # Safety
    /// `stream` is a live CUDA stream owned by `device` (`card`), ordered after `card`'s local
    /// work for this layer and before any wait on Spark's landing, and `wave` is an unlanded
    /// wave of this link.
    pub unsafe fn mark_card_done(
        &mut self,
        wave: &SparkWave,
        card: usize,
        device: Device<'_>,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            card < MAX_CARDS,
            "NemoChonk Spark card_done card {card} outside 0..{MAX_CARDS}"
        );
        if !wave.ticket.is_timed() {
            return Ok(());
        }
        let exchange = self.link.exchange()?;
        device.run(|| exchange.card_done(&wave.ticket, card, stream))
    }

    /// Abort an unlanded Spark wave, releasing queued device waits and poisoning the exchange.
    pub fn abort_wave(&mut self, wave: SparkWave) {
        if let Ok(exchange) = self.link.exchange() {
            abort_latent_wave(exchange, wave.ticket);
        }
    }
}

/// Onboarded RTX trunk routed-expert owner: whole MXFP4 layers on 1 GPU, balanced TP2 MXFP4
/// halves on 2 GPUs, or ungated EXL3/FITQ `Exl3Tp2` on 1 or 2 GPUs.
pub enum TrunkExperts<'a> {
    Whole(Whole<'a>),
    Tp2(Box<[Fp8MoeTp2<'a>; 2]>),
    Exl3 {
        exec: Exl3Tp2<'a>,
        narrow: F32Bf16Narrow<'a>,
        latent_dim: usize,
    },
    Exl3Tp2(Box<[Exl3Tp2<'a>; 2]>),
}

impl<'a> TrunkExperts<'a> {
    pub fn layers(&self) -> &[usize] {
        match self {
            Self::Whole(w) => w.layers(),
            Self::Tp2(pair) => pair[0].layers(),
            Self::Exl3 { exec, .. } => exec.layers(),
            Self::Exl3Tp2(pair) => pair[0].layers(),
        }
    }

    pub fn workspace_bytes(&self) -> usize {
        match self {
            Self::Whole(w) => w.workspace_bytes(),
            Self::Tp2(pair) => pair[0].workspace_bytes(),
            Self::Exl3 { exec, .. } => exec.workspace_bytes(),
            Self::Exl3Tp2(pair) => pair[0].workspace_bytes(),
        }
    }

    pub fn exl3_fitq2_swap_target(&self, sublayer: usize) -> Result<Option<Fitq2LayerDeviceTarget>> {
        self.exl3_fitq2_swap_target_on_card(0, sublayer)
    }

    pub fn exl3_fitq2_swap_target_on_card(
        &self,
        card: usize,
        sublayer: usize,
    ) -> Result<Option<Fitq2LayerDeviceTarget>> {
        match self {
            Self::Exl3 { exec, .. } if card == 0 => exec.fitq2_swap_target(sublayer),
            Self::Exl3Tp2(pair) if card < 2 => pair[card].fitq2_swap_target(sublayer),
            _ => Ok(None),
        }
    }

    pub fn exl3_immutable_weights(&self) -> Result<Exl3Tp2Weights<'a>> {
        match self {
            Self::Exl3 { exec, .. } => Ok(exec.immutable_weights()),
            _ => bail!("NemoChonk partial expert cache requires single-GPU TrunkExperts::Exl3"),
        }
    }

    pub fn exl3_immutable_weights_per_card(&self) -> Result<Vec<Exl3Tp2Weights<'a>>> {
        match self {
            Self::Exl3 { exec, .. } => Ok(vec![exec.immutable_weights()]),
            Self::Exl3Tp2(pair) => Ok(vec![pair[0].immutable_weights(), pair[1].immutable_weights()]),
            _ => bail!(
                "NemoChonk partial expert cache requires TrunkExperts::Exl3 (1×RTX) or Exl3Tp2 (2×RTX)"
            ),
        }
    }

    /// Enqueue single-GPU routed experts (`Whole` MXFP4 or `Exl3`) on `stream`.
    ///
    /// # Safety
    /// `latent_in`, `ids`, `weights`, and `latent_out` must be live, appropriately sized device
    /// buffers on `stream`'s device retained through stream completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_routed(
        &mut self,
        phase: UsagePhase,
        sublayer: usize,
        rows: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        match self {
            Self::Whole(whole) => {
                // SAFETY: caller guarantees live, bounds-checked operand buffers on `stream`'s device.
                unsafe {
                    whole.enqueue_routed(
                        sublayer,
                        rows,
                        ExpertInput::Bf16(latent_in.ptr),
                        Routes {
                            ids: ids.ptr,
                            weights: weights.ptr,
                        },
                        latent_out.ptr,
                        stream,
                        &mut || {},
                    )
                }
            }
            Self::Tp2(_) | Self::Exl3Tp2(_) => {
                bail!("NemoChonk TP2 trunk routed sublayer {sublayer} requires run_trunk_tp2_rank")
            }
            Self::Exl3 {
                exec,
                narrow,
                latent_dim,
            } => {
                let count = rows
                    .checked_mul(*latent_dim)
                    .context("NemoChonk EXL3 trunk output element count overflow")?;
                let f32_bytes = count
                    .checked_mul(4)
                    .context("NemoChonk EXL3 trunk FP32 output bytes overflow")?;
                // SAFETY: caller guarantees live, bounds-checked operand buffers on `stream`'s device.
                unsafe {
                    exec.enqueue_phase(
                        phase,
                        sublayer,
                        rows,
                        ExpertInput::Bf16(latent_in.ptr),
                        Routes {
                            ids: ids.ptr,
                            weights: weights.ptr,
                        },
                        stream,
                        &mut || {},
                    )?;
                }
                let src = Buffer {
                    ptr: exec.output(),
                    bytes: f32_bytes,
                    device_id: exec.device(),
                    flags: 0,
                };
                retain_partial(narrow, src, latent_out, count, stream)
            }
        }
    }
}

/// Onboarded RTX MTP layer 0 routed-expert owner (MXFP4 or EXL3/FITQ).
pub enum MtpExpertsBackend<'a> {
    Mxfp4(MtpExperts<'a>),
    Exl3 {
        exec: Exl3Tp2<'a>,
        narrow: F32Bf16Narrow<'a>,
        layer: usize,
        latent_dim: usize,
    },
}

impl<'a> MtpExpertsBackend<'a> {
    pub fn plan_exl3_workspace_bytes(
        package: &Path,
        geometry: ExpertGeometry,
        max_rows: usize,
    ) -> Result<u64> {
        let bytes = Exl3Tp2::whole_workspace_bytes(
            package,
            max_rows,
            geometry,
            RtxSelectionPolicy::CanonicalDecode,
        )?;
        Ok(u64::try_from(bytes)?)
    }

    pub fn plan_fitq2_workspace(
        package: &Path,
        geometry: ExpertGeometry,
        max_rows: usize,
        policy: impl Into<RoutedPrograms>,
        tile_order: ExpertTileOrder,
    ) -> Result<RtxWorkspace> {
        let policy = policy.into();
        // The drafter decodes only: it binds no prefill capacity, in 16 bits or INT8.
        ensure!(
            !policy.c6_decode && max_rows <= fitq_prefill::ROUTED_DECODE_ROWS as usize,
            "NemoChonk native FITQ 2.0 MTP routed experts bind decode programs of at most {} rows (got {max_rows} rows, {})",
            fitq_prefill::ROUTED_DECODE_ROWS,
            policy.label()
        );
        if policy.decode == fitq_prefill::Policy::Int8 {
            ensure!(
                max_rows <= fitq_decode::STRIPED_MAX_ROWS,
                "NemoChonk native FITQ 2.0 MTP INT8 decode requires DECODE_ROWS <= {}, got {max_rows}",
                fitq_decode::STRIPED_MAX_ROWS
            );
        }
        let requests = fitq2_rtx_workspace_requests(geometry, package, 1, max_rows, policy, tile_order)?;
        Ok(RtxWorkspace { rows: max_rows, policy, requests })
    }

    /// Multi-package / ragged-aware variant of [`Self::plan_fitq2_workspace`].
    pub fn plan_fitq2_workspace_for(
        package: &Path,
        geometry: ExpertGeometry,
        max_rows: usize,
        policy: impl Into<RoutedPrograms>,
        tile_order: ExpertTileOrder,
        ragged: bool,
    ) -> Result<RtxWorkspace> {
        let policy = policy.into();
        ensure!(
            !policy.c6_decode && max_rows <= fitq_prefill::ROUTED_DECODE_ROWS as usize,
            "NemoChonk native FITQ 2.0 MTP routed experts bind decode programs of at most {} rows (got {max_rows} rows, {})",
            fitq_prefill::ROUTED_DECODE_ROWS,
            policy.label()
        );
        if policy.decode == fitq_prefill::Policy::Int8 {
            ensure!(
                max_rows <= fitq_decode::STRIPED_MAX_ROWS,
                "NemoChonk native FITQ 2.0 MTP INT8 decode requires DECODE_ROWS <= {}, got {max_rows}",
                fitq_decode::STRIPED_MAX_ROWS
            );
        }
        let entry = ExpertPackage {
            geometry,
            package: package.to_path_buf(),
            layers: vec![geometry.layers as usize],
            ragged,
            decode_only: false,
        };
        let requests = fitq2_rtx_packages_workspace_requests(&[entry], 1, max_rows, policy, tile_order)?;
        Ok(RtxWorkspace { rows: max_rows, policy, requests })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_exl3(
        device: Device<'a>,
        catalog: &OfficialV41Catalog,
        package: &Path,
        layer: usize,
        latent_dim: usize,
        max_rows: usize,
        budget: usize,
        preloaded: Option<Vec<Exl3Modules<'a>>>,
    ) -> Result<Self> {
        let weights = Exl3Tp2Weights::draft(device, catalog, package, 0, max_rows, budget, None)?;
        let exec = weights.execution_with_modules(preloaded)?;
        ensure!(
            exec.layers().contains(&layer),
            "NemoChonk MTP EXL3 weights layers {:?} lack expected layer {layer}",
            exec.layers()
        );
        let narrow = device.library.f32_bf16_narrow()?;
        Ok(Self::Exl3 {
            exec,
            narrow,
            layer,
            latent_dim,
        })
    }

    /// Load native FITQ 2.0 MTP layer 0 (`mtp_layers.0`, `V41Exl3Layer::Dspark(0)`) straight
    /// into one admitted `DeviceWeightArena` through shared `Exl3Tp2Weights::load_fitq2`
    /// (zero legacy `Exl3Catalog`, zero repacking, fail-closed `fitq_abi == 1` and
    /// Option-C `fitq2_routed_layout`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_fitq2(
        device: Device<'a>,
        cfg: &NemoChonkConfig,
        catalog: &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog,
        view: &CheckpointView,
        geometry: ExpertGeometry,
        package: &Path,
        workspace: RtxWorkspace,
        budget: usize,
        tile_order: ExpertTileOrder,
        preloaded: Option<Vec<Exl3Modules<'a>>>,
    ) -> Result<Self> {
        ensure!(
            catalog.has_mtp && catalog.mtp_routed_is_fitq2,
            "NemoChonk MTP FITQ 2.0 routed loader requires native FITQ 2.0 MTP routed experts"
        );
        let policy = workspace.policy;
        ensure!(
            !policy.c6_decode && workspace.rows <= fitq_prefill::ROUTED_DECODE_ROWS as usize,
            "NemoChonk native FITQ 2.0 MTP routed experts bind decode programs of at most {} rows (got {} rows, {})",
            fitq_prefill::ROUTED_DECODE_ROWS,
            workspace.rows,
            policy.label()
        );
        if policy.decode == fitq_prefill::Policy::Int8 {
            ensure!(
                workspace.rows <= fitq_decode::STRIPED_MAX_ROWS,
                "NemoChonk FITQ 2.0 MTP INT8 decode requires DECODE_ROWS <= {}, got {}",
                fitq_decode::STRIPED_MAX_ROWS,
                workspace.rows
            );
        }
        let mtp_plan = cuteafd_loader_nemochonk::families::nemochonk::fitq2::plan_mtp_routed_staging(
            catalog, view, tile_order,
        )?
        .context("NemoChonk native FITQ 2.0 MTP routed staging plan missing")?;
        let mtp_entry = ExpertPackage {
            geometry,
            package: package.to_path_buf(),
            layers: vec![cfg.n_layers],
            ragged: mtp_plan.is_ragged(),
            decode_only: false,
        };
        let weights = Exl3Tp2Weights::load_fitq2_packages(
            device,
            view,
            &[mtp_entry],
            RtxShard::Whole,
            vec![(V41Exl3Layer::Dspark(0), mtp_plan)],
            workspace,
            budget,
        )?;
        let exec = weights.execution_with_modules(preloaded)?;
        ensure!(
            !exec.uses_fp8_input(),
            "NemoChonk coordinator RTX FITQ 2.0 MTP package must accept BF16 latent activations"
        );
        let layer = cfg.n_layers;
        ensure!(
            exec.layers().contains(&layer),
            "NemoChonk MTP FITQ 2.0 weights layers {:?} lack expected layer {layer}",
            exec.layers()
        );
        let narrow = device.library.f32_bf16_narrow()?;
        Ok(Self::Exl3 {
            exec,
            narrow,
            layer,
            latent_dim: cfg.moe.expert_latent_dim,
        })
    }

    pub fn workspace_bytes(&self) -> usize {
        match self {
            Self::Mxfp4(m) => m.workspace_bytes(),
            Self::Exl3 { exec, .. } => exec.workspace_bytes(),
        }
    }

    /// Prime MTP routed-expert modules before CUDA graph capture.
    ///
    /// # Safety
    /// As [`MtpExperts::prime`].
    pub unsafe fn prime(
        &mut self,
        latent: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        match self {
            Self::Mxfp4(mtp) => {
                // SAFETY: caller upholds `MtpExperts::prime` preconditions on `stream`.
                unsafe { mtp.prime(latent, ids, weights, latent_out, stream) }
            }
            Self::Exl3 { .. } => Ok(()),
        }
    }

    /// Enqueue MTP layer 0 routed experts on `stream`.
    ///
    /// # Safety
    /// `latent_in`, `ids`, `weights`, and `latent_out` must be live, appropriately sized device
    /// buffers on `stream`'s device retained through stream completion.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_routed(
        &mut self,
        rows: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        match self {
            Self::Mxfp4(mtp) => {
                // SAFETY: caller guarantees live, bounds-checked operand buffers on `stream`'s device.
                unsafe { mtp.enqueue_routed(rows, latent_in, ids, weights, latent_out, stream) }
            }
            Self::Exl3 {
                exec,
                narrow,
                layer,
                latent_dim,
            } => {
                let count = rows
                    .checked_mul(*latent_dim)
                    .context("NemoChonk EXL3 MTP output element count overflow")?;
                let f32_bytes = count
                    .checked_mul(4)
                    .context("NemoChonk EXL3 MTP FP32 output bytes overflow")?;
                // SAFETY: caller guarantees live, bounds-checked operand buffers on `stream`'s device.
                unsafe {
                    exec.enqueue(
                        *layer,
                        rows,
                        ExpertInput::Bf16(latent_in.ptr),
                        Routes {
                            ids: ids.ptr,
                            weights: weights.ptr,
                        },
                        stream,
                        &mut || {},
                    )?;
                }
                let src = Buffer {
                    ptr: exec.output(),
                    bytes: f32_bytes,
                    device_id: exec.device(),
                    flags: 0,
                };
                retain_partial(narrow, src, latent_out, count, stream)
            }
        }
    }
}

/// `#1574` / `#1657` partial/online expert cache runtime state across `1..=2` coordinator GPUs
/// (ungated `ClampedRelu2` latent-space FITQ 2.0 slots; one logical epoch mirrored identically on
/// every card; decode overlaps with masked Spark waves, and prefill does too for the experts of
/// [`PrefillSplit`]).
pub struct PartialExpertCache<'a> {
    /// Per-card per-partial-layer `u64` bitsets of the experts the card computes in decode (`OWNER_LANE_META`), mirrored
    /// identically across all `1..=2` cards.
    bitsets: Vec<Allocation<'a>>,
    /// Consolidated MoE sublayer ID -> `(bitset_byte_offset, skip_spark)`.
    layers: BTreeMap<usize, (usize, bool)>,
    max_rows: usize,
    num_experts: usize,
    topk: usize,
    latent_dim: usize,
    /// Per-card decode route split planes (`OWNER_SPLIT_WORK`).
    rtx_ids: Vec<Allocation<'a>>,
    cold_masks: Vec<Allocation<'a>>,
    /// Independent GPU-0 BF16 `[decode_rows, expert_latent_dim]` buffer holding RTX hot-expert
    /// latent output (or reduced TP2 hot sum) across mixer/shared execution until `SparkLand`
    /// reduces Spark cold partials.
    hot_latent: Allocation<'a>,
    /// Set when the card(s) may compute experts of partial layers in prefill (`EXPERT_PREFILL_ON_CARD`, #1645).
    prefill: Option<PrefillSplit<'a>>,
    /// Step 3 online step-boundary driver (`None` in `static` mode or all-complete starts).
    online: Option<OnlineStepDriver<'a>>,
    /// Saves the decode use while the map stays as it is (`static`), for the next start.
    fixed_use: Option<FixedMapUse>,
}

impl<'a> PartialExpertCache<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        library_arc: &'a Arc<NativeLibrary>,
        device: Device<'a>,
        cfg: &NemoChonkConfig,
        decode_rows: usize,
        cache: &Fitq2PartialCacheAdmission,
        spark_peers: &[SocketAddr],
        mut get_target: impl FnMut(usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
    ) -> Result<Self> {
        Self::new_multi(
            library_arc,
            &[device],
            cfg,
            decode_rows,
            cache,
            spark_peers,
            |card, sublayer| {
                ensure!(card == 0, "single-card PartialExpertCache::new received card {card}");
                get_target(sublayer)
            },
            vec![dest_owners],
        )
    }

    /// Construct a `1..=2` card partial/online expert cache sharing ONE logical
    /// `(resident, decode_on_card, prefill_on_card)` epoch mirrored identically onto every card.
    #[allow(clippy::too_many_arguments)]
    pub fn new_multi(
        library_arc: &'a Arc<NativeLibrary>,
        devices: &[Device<'a>],
        cfg: &NemoChonkConfig,
        decode_rows: usize,
        cache: &Fitq2PartialCacheAdmission,
        spark_peers: &[SocketAddr],
        get_target: impl FnMut(usize, usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners_by_card: Vec<Vec<Box<dyn RepackDestOwner + 'a>>>,
    ) -> Result<Self> {
        ensure!(
            cache.spark_pool_mode.is_complete(),
            "NemoChonk capped Spark paging awaits writeback qualification"
        );
        let card_count = devices.len();
        ensure!(
            matches!(card_count, 1 | 2),
            "NemoChonk partial expert cache supports 1 or 2 coordinator GPUs, got {card_count}"
        );
        ensure!(
            card_count == cache.rtx_world(),
            "NemoChonk partial expert cache devices ({card_count}) != admitted rtx_world ({})",
            cache.rtx_world()
        );
        ensure!(
            dest_owners_by_card.len() == card_count,
            "NemoChonk partial expert cache dest_owners_by_card ({}) != card_count ({card_count})",
            dest_owners_by_card.len()
        );
        ensure!(
            !cache.partial_layer_ids.is_empty(),
            "NemoChonk partial expert cache requires nonempty partial_layer_ids"
        );
        let bitset_bytes = usize::try_from(cache.split.bitset_bytes)?;
        let expected_words = cuteafd_core::expert_cache::resident_bitset_words(cfg.moe.num_experts);
        ensure!(
            cache.split.bitset_stride_bytes == expected_words * 8,
            "NemoChonk partial expert cache bitset stride {} != expected {}",
            cache.split.bitset_stride_bytes,
            expected_words * 8
        );
        let expected_hot_bytes = decode_rows
            .checked_mul(cfg.moe.expert_latent_dim)
            .and_then(|n| n.checked_mul(2))
            .context("NemoChonk partial hot_latent bytes overflow")?;
        ensure!(
            cache.split.split_hot_shared_bytes == expected_hot_bytes as u64,
            "NemoChonk partial hot_latent split bytes {} != decode_rows * latent * 2 ({expected_hot_bytes})",
            cache.split.split_hot_shared_bytes
        );

        let card1_layers = if card_count == 2 {
            Some(cache.card_rtx_layers(1)?)
        } else {
            None
        };
        if let Some(c1) = card1_layers {
            ensure!(
                c1.len() == cache.rtx_layers.len(),
                "NemoChonk partial expert cache card 1 layer count {} != card 0 count {}",
                c1.len(),
                cache.rtx_layers.len()
            );
            for ((sub0, s0), (sub1, s1)) in cache.rtx_layers.iter().zip(c1) {
                ensure!(
                    sub0 == sub1
                        && !s1.gated
                        && s0.descriptor_map == s1.descriptor_map
                        && s0.resident_bitset() == s1.resident_bitset()
                        && s0.runs_ws_a8_prefill() == s1.runs_ws_a8_prefill(),
                    "NemoChonk partial expert cache card 1 sublayer {sub1} diverges from card 0 ({sub0})"
                );
            }
        }

        let mut host_bitsets = vec![0u8; bitset_bytes];
        let mut layers = BTreeMap::new();
        let mut partial_entries = Vec::with_capacity(cache.partial_layer_ids.len());
        let mut partial_idx = 0usize;
        for &(sublayer, ref staging) in &cache.rtx_layers {
            ensure!(
                !staging.gated,
                "NemoChonk partial expert cache sublayer {sublayer} must be ungated ClampedRelu2"
            );
            if cache.partial_layer_ids.binary_search(&sublayer).is_err() {
                continue;
            }
            ensure!(
                !staging.is_partial_residency() || staging.runs_ws_a8_prefill() == cache.split.prefill.is_some(),
                "NemoChonk partial sublayer {sublayer} and the admitted split disagree about prefill on the card"
            );
            let offset = partial_idx
                .checked_mul(cache.split.bitset_stride_bytes)
                .context("NemoChonk partial bitset offset overflow")?;
            let end = offset
                .checked_add(cache.split.bitset_stride_bytes)
                .context("NemoChonk partial bitset end overflow")?;
            ensure!(
                end <= host_bitsets.len(),
                "NemoChonk partial bitset exceeds admitted table"
            );
            let mask = staging.resident_bitset();
            ensure!(
                mask.len() == expected_words,
                "NemoChonk sublayer {sublayer} bitset word count mismatch"
            );
            for (word_idx, &word) in mask.iter().enumerate() {
                let dst = offset + word_idx * 8;
                host_bitsets[dst..dst + 8].copy_from_slice(&word.to_le_bytes());
            }
            let resident_count: usize = mask.iter().map(|w| w.count_ones() as usize).sum();
            let all_resident = resident_count == cfg.moe.num_experts;
            layers.insert(sublayer, (offset, all_resident));
            partial_entries.push((sublayer, staging, offset));
            partial_idx += 1;
        }
        ensure!(
            layers.len() == cache.partial_layer_ids.len(),
            "NemoChonk partial bitset count {} != partial layer count {}",
            layers.len(),
            cache.partial_layer_ids.len()
        );

        let mut bitsets = Vec::with_capacity(card_count);
        let mut rtx_ids = Vec::with_capacity(card_count);
        let mut cold_masks = Vec::with_capacity(card_count);
        for &dev in devices {
            bitsets.push(Allocation::new(
                dev,
                bitset_bytes,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META),
            )?);
            rtx_ids.push(Allocation::new(
                dev,
                usize::try_from(cache.split.split_rtx_ids_bytes)?,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
            )?);
            cold_masks.push(Allocation::new(
                dev,
                usize::try_from(cache.split.split_cold_masks_bytes)?,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
            )?);
        }
        let hot_latent = Allocation::new(
            devices[0],
            usize::try_from(cache.split.split_hot_shared_bytes)?,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
        )?;

        let device_ids: Vec<i32> = devices.iter().map(|d| d.id).collect();
        let mut online = if let Some(online_cfg) = &cache.online {
            OnlineStepDriver::start_multi(
                "NemoChonk",
                library_arc,
                &device_ids,
                cfg.moe.num_experts,
                &partial_entries,
                cache.spark_pool_mode,
                online_cfg,
                spark_peers,
                get_target,
                dest_owners_by_card,
                &mut host_bitsets,
                &mut layers,
            )?
        } else {
            None
        };
        let fixed_use = if online.is_none() { FixedMapUse::start_for_cache(cache, &layers, cfg.moe.num_experts) } else { None };
        // After the driver has settled the resident map it starts from.
        let prefill = PrefillSplit::admitted(devices, &cache.split, cfg.moe.num_experts, &mut host_bitsets, &layers, online.as_mut())?;
        for (dev, bs) in devices.iter().zip(&bitsets) {
            dev.run(|| dev.library.copy_h2d(bs.buffer, &host_bitsets))?;
        }

        tracing::info!(
            boundary = %cache.plan.boundary,
            rtx_world = card_count,
            partial_layers = layers.len(),
            cached_experts = cache.plan.cached_expert_count,
            arena_bytes = cache.total_arena_bytes(),
            prefill_on_card = if prefill.is_some() { "all" } else { "none" },
            online = online.is_some(),
            online_transport_live = online.as_ref().is_some_and(|o| !o.is_transport_down()),
            saves_use = fixed_use.is_some(),
            ref_off_onboard_layers = cache.reference_off_onboard_layers,
            ref_off_arena_bytes = cache.reference_off_arena_bytes,
            "NemoChonk EXPERT_SWAP_BOUNDARY partial cache installed"
        );
        Ok(Self {
            bitsets,
            layers,
            max_rows: decode_rows,
            num_experts: cfg.moe.num_experts,
            topk: cfg.moe.num_experts_per_tok,
            latent_dim: cfg.moe.expert_latent_dim,
            rtx_ids,
            cold_masks,
            hot_latent,
            prefill,
            online,
            fixed_use,
        })
    }

    pub fn card_count(&self) -> usize {
        self.bitsets.len()
    }

    /// Whether prefill waves may use card slots, so that they need the map's step boundary like decode.
    pub fn splits_prefill(&self) -> bool {
        self.prefill.is_some()
    }

    /// Experts of `sublayer` the card shall compute in prefill while it holds them, from the next step boundary on.
    /// Residents that no Spark holds are always added.
    pub fn set_prefill_on_card(&mut self, sublayer: usize, wanted: &[u64]) -> Result<()> {
        self.prefill
            .as_mut()
            .context("NemoChonk prefill on the card was not admitted (EXPERT_PREFILL_ON_CARD=none)")?
            .share
            .set_wanted(sublayer, wanted)
    }

    /// The driver of the online expert map; `None` without online swaps.
    pub fn online_mut(&mut self) -> Option<&mut OnlineStepDriver<'a>> {
        self.online.as_mut()
    }

    pub fn observer(&self) -> Option<Arc<WaveRouteObserver>> {
        self.online.as_ref().map(OnlineStepDriver::observer).or_else(|| self.fixed_use.as_ref().map(FixedMapUse::observer))
    }

    pub fn has_online(&self) -> bool {
        self.online.is_some()
    }

    pub fn telemetry(&self) -> Option<OnlineCacheTelemetry> {
        self.online.as_ref().map(OnlineStepDriver::telemetry)
    }

    pub fn is_partial_layer(&self, sublayer: usize) -> bool {
        self.layers.contains_key(&sublayer)
    }

    pub fn layer_state(&self, sublayer: usize) -> Option<(usize, bool)> {
        self.layers.get(&sublayer).copied()
    }

    pub fn drain_repack_shutdown(&self) -> Result<()> {
        let Some(online) = &self.online else {
            return Ok(());
        };
        online.drain_repack_shutdown()
    }

    fn bitset_ptr_on_card(&self, card: usize, offset: usize) -> *mut c_void {
        self.bitsets[card].buffer.ptr.wrapping_byte_add(offset)
    }
}

/// Routed expert owners: optional `#1574` GPU-0 partial/online expert cache (declared FIRST so
/// `OnlineStepDriver`/`GpuRepackExecutor` drops before `trunk`'s arena), optional onboarded RTX
/// trunk prefix (`TrunkExperts`), optional Spark-hosted trunk suffix (`SparkExperts`), and
/// optional RTX MTP layer 0 (`MtpExpertsBackend`).
pub struct RoutedExperts<'a> {
    /// Declared FIRST before `trunk` so `OnlineStepDriver` drops before `TrunkExperts` arena!
    pub partial: Option<PartialExpertCache<'a>>,
    pub trunk: Option<TrunkExperts<'a>>,
    pub spark: Option<SparkExperts<'a>>,
    pub mtp: Option<MtpExpertsBackend<'a>>,
}

impl<'a> RoutedExperts<'a> {
    /// Static package metadata query returning exact per-rank `scratch_bytes + output_bytes`
    /// for onboarded MXFP4 trunk routed layers (`Whole::plan` on 1 GPU, `Fp8MoeTp2::plan` on 2 GPUs),
    /// with zero CUDA allocations.
    pub fn plan_trunk_workspace(
        devices: &[i32],
        tensors: &Fp8ExpertTensors,
        native_lib: &Path,
        sublayers: &[usize],
        max_rows: usize,
    ) -> Result<cuteafd_loader_nemochonk::families::nemochonk::workspace::RtxExpertWorkspace> {
        match devices.len() {
            1 => {
                let dir = package_directory(native_lib, 1);
                let plan = Whole::plan(devices[0], tensors, &dir, sublayers, max_rows)?;
                Ok(cuteafd_loader_nemochonk::families::nemochonk::workspace::RtxExpertWorkspace {
                    scratch: u64::try_from(plan.scratch_bytes)?,
                    output: u64::try_from(plan.output_bytes)?,
                })
            }
            2 => {
                let dir = package_directory(native_lib, 2);
                let p0 = Fp8MoeTp2::plan(tensors, &dir, sublayers, 0, max_rows)?;
                let p1 = Fp8MoeTp2::plan(tensors, &dir, sublayers, 1, max_rows)?;
                ensure!(
                    p0.scratch_bytes == p1.scratch_bytes
                        && p0.output_bytes == p1.output_bytes
                        && p0.resident_layer_bytes == p1.resident_layer_bytes,
                    "NemoChonk TP2 RTX MXFP4 halves disagree on workspace ({}+{} vs {}+{}) or resident ({} vs {}) bytes",
                    p0.scratch_bytes,
                    p0.output_bytes,
                    p1.scratch_bytes,
                    p1.output_bytes,
                    p0.resident_layer_bytes,
                    p1.resident_layer_bytes
                );
                Ok(cuteafd_loader_nemochonk::families::nemochonk::workspace::RtxExpertWorkspace {
                    scratch: u64::try_from(p0.scratch_bytes)?,
                    output: u64::try_from(p0.output_bytes)?,
                })
            }
            ranks => bail!("NemoChonk RTX MXFP4 onboarding supports 1 or 2 GPUs, not {ranks}"),
        }
    }

    /// Static package metadata query returning exact `scratch_bytes + output_bytes`
    /// for onboarded EXL3/FITQ trunk routed layers (`Exl3Tp2::whole_workspace_bytes_with_prefill`).
    pub fn plan_trunk_exl3_workspace_bytes(
        package: &Path,
        geometry: ExpertGeometry,
        max_rows: usize,
        prefill: Exl3Prefill,
    ) -> Result<u64> {
        let bytes = Exl3Tp2::whole_workspace_bytes_with_prefill(
            package,
            max_rows,
            geometry,
            RtxSelectionPolicy::CanonicalDecode,
            prefill,
        )?;
        Ok(u64::try_from(bytes)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_trunk(
        devices: &[Device<'a>],
        tensors: &Fp8ExpertTensors,
        native_lib: &Path,
        sublayers: Vec<usize>,
        max_rows: usize,
        budgets: &[usize],
        mut preloaded: Vec<Option<Fp8Modules>>,
    ) -> Result<TrunkExperts<'a>> {
        ensure!(
            devices.len() == budgets.len() && devices.len() == preloaded.len(),
            "NemoChonk trunk expert load device/budget/module count mismatch"
        );
        match devices.len() {
            1 => {
                let dir = package_directory(native_lib, 1);
                let whole = Whole::load_with_modules(
                    devices[0],
                    tensors,
                    &dir,
                    sublayers,
                    max_rows,
                    budgets[0],
                    preloaded.pop().flatten(),
                )?;
                ensure!(
                    !whole.uses_fp8_input(),
                    "NemoChonk coordinator RTX MXFP4 package must accept BF16 latent activations"
                );
                Ok(TrunkExperts::Whole(whole))
            }
            2 => {
                let dir = package_directory(native_lib, 2);
                let mod1 = preloaded.pop().flatten();
                let mod0 = preloaded.pop().flatten();
                let pair = Fp8MoeTp2::load_pair_with_modules(
                    [devices[0], devices[1]],
                    tensors,
                    &dir,
                    sublayers,
                    max_rows,
                    [budgets[0], budgets[1]],
                    [mod0, mod1],
                )?;
                ensure!(
                    !pair[0].uses_fp8_input() && !pair[1].uses_fp8_input(),
                    "NemoChonk coordinator TP2 RTX MXFP4 package must accept BF16 latent activations"
                );
                ensure!(
                    pair[0].workspace_bytes() == pair[1].workspace_bytes(),
                    "NemoChonk TP2 RTX MXFP4 ranks disagree on workspace bytes ({} vs {})",
                    pair[0].workspace_bytes(),
                    pair[1].workspace_bytes()
                );
                Ok(TrunkExperts::Tp2(Box::new(pair)))
            }
            ranks => bail!("NemoChonk RTX MXFP4 onboarding supports 1 or 2 GPUs, not {ranks}"),
        }
    }

    /// Static package metadata query returning separate scratch and FP32 output requests
    /// for onboarded native FITQ 2.0 trunk routed layers on 1 or 2 RTX GPUs
    /// (`fitq2_rtx_workspace_requests`: enforces SM120, FP32 output, `fitq_abi == 1`,
    /// Option-C `fitq2_routed_layout`, `clamped_relu2`, and `Exl3ReductionPlan`).
    pub fn plan_trunk_fitq2_workspace(
        package: &Path,
        geometry: ExpertGeometry,
        tp: usize,
        max_rows: usize,
        policy: impl Into<RoutedPrograms>,
        tile_order: ExpertTileOrder,
    ) -> Result<RtxWorkspace> {
        ensure!(
            matches!(tp, 1 | 2),
            "NemoChonk native FITQ 2.0 RTX trunk onboarding supports 1 or 2 GPUs, not {tp}"
        );
        let policy = policy.into();
        ensure!(
            !policy.c6_decode,
            "NemoChonk native FITQ 2.0 trunk routed experts have no C6 decode program (got {})",
            policy.label()
        );
        let requests = fitq2_rtx_workspace_requests(geometry, package, tp, max_rows, policy, tile_order)?;
        Ok(RtxWorkspace { rows: max_rows, policy, requests })
    }

    /// Multi-package (e.g. hybrid uniform `ZeroFilledFull` + compact `-ragged`) variant of
    /// [`Self::plan_trunk_fitq2_workspace`]: sizes shared scratch once plus each bound entry's
    /// private storage and one FP32 output.
    pub fn plan_trunk_fitq2_packages_workspace(
        entries: &[ExpertPackage],
        tp: usize,
        max_rows: usize,
        policy: impl Into<RoutedPrograms>,
        tile_order: ExpertTileOrder,
    ) -> Result<RtxWorkspace> {
        ensure!(
            matches!(tp, 1 | 2),
            "NemoChonk native FITQ 2.0 RTX trunk onboarding supports 1 or 2 GPUs, not {tp}"
        );
        let policy = policy.into();
        ensure!(
            !policy.c6_decode,
            "NemoChonk native FITQ 2.0 trunk routed experts have no C6 decode program (got {})",
            policy.label()
        );
        let requests = fitq2_rtx_packages_workspace_requests(entries, tp, max_rows, policy, tile_order)?;
        Ok(RtxWorkspace { rows: max_rows, policy, requests })
    }

    /// Load onboarded native FITQ 2.0 trunk routed experts onto 1 (`RtxShard::Whole`) or
    /// 2 (`RtxShard::Tp2`) RTX coordinator GPUs straight from `#1061` [`RoutedLayerStaging`]
    /// plans into ONE rank-wide `DeviceWeightArena` per GPU via shared
    /// [`Exl3Tp2Weights::load_fitq2`] (zero legacy `Exl3Catalog`, zero per-layer allocations,
    /// fail-closed `fitq_abi == 1` and Option-C `fitq2_routed_layout`).
    #[allow(clippy::too_many_arguments)]
    pub fn load_trunk_fitq2(
        devices: &[Device<'a>],
        cfg: &NemoChonkConfig,
        catalog: &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog,
        view: &CheckpointView,
        geometry: ExpertGeometry,
        package: &Path,
        sublayers: Vec<usize>,
        workspace: RtxWorkspace,
        budgets: &[usize],
        tile_order: ExpertTileOrder,
        mut preloaded: Vec<Option<Vec<Exl3Modules<'a>>>>,
    ) -> Result<TrunkExperts<'a>> {
        let world = devices.len();
        ensure!(
            matches!(world, 1 | 2),
            "NemoChonk native FITQ 2.0 RTX trunk onboarding supports 1 or 2 GPUs, not {world}"
        );
        ensure!(
            world == budgets.len() && world == preloaded.len(),
            "NemoChonk FITQ 2.0 trunk expert load device/budget/module count mismatch"
        );
        ensure!(
            !sublayers.is_empty(),
            "NemoChonk FITQ 2.0 trunk expert load requires at least one sublayer"
        );
        let policy = workspace.policy;
        ensure!(
            !policy.c6_decode,
            "NemoChonk native FITQ 2.0 trunk routed experts have no C6 decode program (got {})",
            policy.label()
        );

        let entries = catalog.trunk_expert_packages(cfg, package, &sublayers);
        ensure!(
            !entries.is_empty(),
            "NemoChonk FITQ 2.0 trunk expert load resolved zero package entries"
        );
        use crate::shared::{
            experts::rtx::{
                exl3::fitq2::{CardExperts, RtxRoutedPreflight},
                push::{CoordinatorExperts, CoordinatorPush, NoOperands, PushPolicy, PushedExperts},
            },
            memory::push_fitq2::{RoutedPush, RtxSet},
        };
        let layers = |rank| -> Result<Vec<_>> {
            let mut all_plans =
                cuteafd_loader_nemochonk::families::nemochonk::fitq2::plan_trunk_routed_staging(
                    cfg, catalog, view, world, rank, false, tile_order,
                )?;
            let mut selected = Vec::with_capacity(sublayers.len());
            for &sublayer in &sublayers {
                let plan = all_plans.remove(&sublayer).with_context(|| {
                    format!(
                        "NemoChonk FITQ 2.0 rank {rank}/{world} missing trunk routed sublayer {sublayer}"
                    )
                })?;
                selected.push((sublayer, plan));
            }
            Ok(selected)
        };
        // The rank pair is one transaction. Validate both assignments against
        // their programs and solved budgets before the driver opens the group.
        let mut pushed = PushPolicy::for_snapshot(view.snapshot())?.plan(|| {
            let mut cards = Vec::with_capacity(world);
            let mut sets = Vec::with_capacity(world);
            for rank in 0..world {
                let layers = layers(rank)?;
                let check = RtxRoutedPreflight::check_packages(
                    view, &entries, [rank, world], devices[rank].id, workspace.rows,
                    policy, tile_order, &layers, budgets[rank],
                )?;
                let plans: Vec<_> = layers.iter().map(|(_, p)| p).collect();
                let push = RoutedPush::new(&plans, rank as u32)?;
                sets.push(RtxSet::new(
                    view.snapshot(), plans.iter().map(|p| (*p).clone()).collect(),
                    check.arena_bytes, push.tail_bytes(), push.pinned_bytes(),
                )?);
                let card = CardExperts { layers, check };
                card.check_workspace(rank, workspace.requests)?;
                cards.push(card);
            }
            let experts = CoordinatorExperts::Fitq2(sets.into_boxed_slice());
            let push = CoordinatorPush::prepare_alone_view(view, None, world, Some(experts))?;
            let (received, ()) = push.receive_with::<NoOperands, _>(devices.to_vec(), None, 0, None, || ());
            let ranks = received?.context("NemoChonk FITQ 2.0 RTX push did not commit")?;
            ensure!(ranks.len() == world, "NemoChonk FITQ 2.0 RTX push rank count changed");
            Ok(cards.into_iter().zip(ranks))
        })?;
        let mut loaded = Vec::with_capacity(world);
        for rank in 0..world {
            let weights = if let Some(ranks) = &mut pushed {
                let (card, payload) = ranks.next().context("missing NemoChonk RTX pushed rank")?;
                let PushedExperts::Fitq2(owner) = payload else {
                    bail!("NemoChonk RTX push returned non-FITQ experts");
                };
                Exl3Tp2Weights::adopt_fitq2(
                    devices[rank], geometry, view, &card.check, &card.layers, owner,
                )?
            } else {
                let selected = layers(rank)?.into_iter()
                    .map(|(id, plan)| (V41Exl3Layer::Backbone(id), plan)).collect();
                let shard = if world == 1 {
                    RtxShard::Whole
                } else {
                    RtxShard::Tp2 {
                        rank: u8::try_from(rank)?,
                    }
                };
                if entries.len() == 1 && !entries[0].ragged {
                    Exl3Tp2Weights::load_fitq2(
                        devices[rank],
                        geometry,
                        view,
                        package,
                        shard,
                        selected,
                        workspace,
                        budgets[rank],
                    )?
                } else {
                    Exl3Tp2Weights::load_fitq2_packages(
                        devices[rank],
                        view,
                        &entries,
                        shard,
                        selected,
                        workspace,
                        budgets[rank],
                    )?
                }
            };
            let exec = weights.execution_with_modules(preloaded[rank].take())?;
            ensure!(
                !exec.uses_fp8_input(),
                "NemoChonk coordinator RTX FITQ 2.0 rank {rank}/{world} package must accept BF16 latent activations"
            );
            loaded.push(exec);
        }

        match world {
            1 => {
                let exec = loaded.pop().expect("world == 1");
                let narrow = devices[0].library.f32_bf16_narrow()?;
                Ok(TrunkExperts::Exl3 {
                    exec,
                    narrow,
                    latent_dim: cfg.moe.expert_latent_dim,
                })
            }
            2 => {
                let exec1 = loaded.pop().expect("rank 1");
                let exec0 = loaded.pop().expect("rank 0");
                ensure!(
                    exec0.layers() == exec1.layers(),
                    "NemoChonk TP2 RTX FITQ 2.0 ranks disagree on layers ({:?} vs {:?})",
                    exec0.layers(),
                    exec1.layers()
                );
                ensure!(
                    exec0.workspace_bytes() == exec1.workspace_bytes(),
                    "NemoChonk TP2 RTX FITQ 2.0 ranks disagree on workspace bytes ({} vs {})",
                    exec0.workspace_bytes(),
                    exec1.workspace_bytes()
                );
                Ok(TrunkExperts::Exl3Tp2(Box::new([exec0, exec1])))
            }
            _ => unreachable!("checked world in 1|2"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_trunk_exl3(
        device: Device<'a>,
        catalog: &OfficialV41Catalog,
        package: &Path,
        sublayers: Vec<usize>,
        latent_dim: usize,
        max_rows: usize,
        budget: usize,
        prefill: Exl3Prefill,
        preloaded: Option<Vec<Exl3Modules<'a>>>,
    ) -> Result<TrunkExperts<'a>> {
        let weights = Exl3Tp2::load_whole_weights_with_prefill(
            device,
            catalog,
            package,
            sublayers,
            max_rows,
            budget,
            RtxSelectionPolicy::CanonicalDecode,
            prefill,
        )?;
        let exec = weights.execution_with_modules(preloaded)?;
        ensure!(
            !exec.uses_fp8_input(),
            "NemoChonk coordinator RTX EXL3/FITQ package must accept BF16 latent activations"
        );
        let narrow = device.library.f32_bf16_narrow()?;
        Ok(TrunkExperts::Exl3 {
            exec,
            narrow,
            latent_dim,
        })
    }

    /// Mount preplanned `#1574` unified whole-pinned + partial-cached ungated `ClampedRelu2`
    /// FITQ 2.0 trunk layers onto single coordinator GPU 0 into ONE `DeviceWeightArena`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_trunk_fitq2_partial(
        device: Device<'a>,
        cfg: &NemoChonkConfig,
        catalog: &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog,
        view: &CheckpointView,
        package: &Path,
        cache: &Fitq2PartialCacheAdmission,
        workspace: RtxWorkspace,
        budget: usize,
        preloaded: Option<Vec<Exl3Modules<'a>>>,
    ) -> Result<TrunkExperts<'a>> {
        Self::load_trunk_fitq2_partial_multi(
            &[device],
            cfg,
            catalog,
            view,
            package,
            cache,
            workspace,
            &[budget],
            vec![preloaded],
        )
    }

    /// Mount preplanned `#1574` / `#1657` unified whole-pinned + partial-cached ungated
    /// `ClampedRelu2` FITQ 2.0 trunk layers across `1..=2` coordinator GPUs (one `DeviceWeightArena`
    /// per card, `RtxShard::Whole` on 1×RTX, `RtxShard::Tp2 { rank }` on 2×RTX).
    #[allow(clippy::too_many_arguments)]
    pub fn load_trunk_fitq2_partial_multi(
        devices: &[Device<'a>],
        cfg: &NemoChonkConfig,
        catalog: &cuteafd_loader_nemochonk::families::nemochonk::fitq2::Fitq2Catalog,
        view: &CheckpointView,
        package: &Path,
        cache: &Fitq2PartialCacheAdmission,
        workspace: RtxWorkspace,
        budgets: &[usize],
        mut preloaded: Vec<Option<Vec<Exl3Modules<'a>>>>,
    ) -> Result<TrunkExperts<'a>> {
        let world = devices.len();
        ensure!(
            matches!(world, 1 | 2),
            "NemoChonk FITQ 2.0 partial expert cache supports 1 or 2 RTX GPUs, got {world}"
        );
        ensure!(
            world == 1 || !catalog.is_ragged,
            "NemoChonk FITQ 2.0 partial expert cache on {world} coordinator GPUs does not yet support ragged checkpoints; \
             use 1 coordinator GPU or EXPERT_SWAP_BOUNDARY=off"
        );
        ensure!(
            world == cache.rtx_world(),
            "NemoChonk FITQ 2.0 partial load devices ({world}) != admitted rtx_world ({})",
            cache.rtx_world()
        );
        ensure!(
            budgets.len() == world && preloaded.len() == world,
            "NemoChonk FITQ 2.0 partial load device/budget/module count mismatch"
        );
        ensure!(
            !cache.rtx_layers.is_empty(),
            "NemoChonk FITQ 2.0 partial expert cache requires at least one RTX layer"
        );
        // NemoChonk FITQ 2.0 `catalog.routed` is unconditionally `SlotPrograms` (slot-ABI).
        ensure!(
            workspace.rows == cache.workspace_rows,
            "NemoChonk FITQ 2.0 partial workspace rows {} != admitted {}",
            workspace.rows,
            cache.workspace_rows
        );
        // INT8 and 16-bit slot programs skip a cold expert's rows (`-1` routes), in decode and in prefill.
        let policy = workspace.policy;
        ensure!(
            !policy.c6_decode,
            "NemoChonk FITQ 2.0 partial slot experts have no C6 decode program (got {})",
            policy.label()
        );

        let mut loaded = Vec::with_capacity(world);
        for rank in 0..world {
            let card_layers = cache.card_rtx_layers(rank)?;
            let mut selected = Vec::with_capacity(card_layers.len());
            for &(sublayer, ref staging) in card_layers {
                ensure!(
                    !staging.gated,
                    "NemoChonk FITQ 2.0 partial sublayer {sublayer} rank {rank}/{world} must be ungated ClampedRelu2"
                );
                selected.push((V41Exl3Layer::Backbone(sublayer), staging.clone()));
            }
            let shard = if world == 1 {
                RtxShard::Whole
            } else {
                RtxShard::Tp2 {
                    rank: u8::try_from(rank)?,
                }
            };
            // Whole compact layers of a ragged package run the ragged programs, all others the uniform ones (#1646).
            let sublayers: Vec<usize> = card_layers.iter().map(|&(sublayer, _)| sublayer).collect();
            let entries = catalog.trunk_expert_packages(cfg, package, &sublayers);
            let weights = Exl3Tp2Weights::load_fitq2_packages(
                devices[rank],
                view,
                &entries,
                shard,
                selected,
                workspace,
                budgets[rank],
            )?;
            let exec = weights.execution_with_modules(preloaded[rank].take())?;
            ensure!(
                !exec.uses_fp8_input(),
                "NemoChonk coordinator RTX FITQ 2.0 partial rank {rank}/{world} package must accept BF16 latent activations"
            );
            loaded.push(exec);
        }

        match world {
            1 => {
                let exec = loaded.pop().expect("world == 1");
                let narrow = devices[0].library.f32_bf16_narrow()?;
                Ok(TrunkExperts::Exl3 {
                    exec,
                    narrow,
                    latent_dim: cfg.moe.expert_latent_dim,
                })
            }
            2 => {
                let exec1 = loaded.pop().expect("rank 1");
                let exec0 = loaded.pop().expect("rank 0");
                ensure!(
                    exec0.layers() == exec1.layers(),
                    "NemoChonk TP2 RTX FITQ 2.0 partial ranks disagree on layers ({:?} vs {:?})",
                    exec0.layers(),
                    exec1.layers()
                );
                ensure!(
                    exec0.workspace_bytes() == exec1.workspace_bytes(),
                    "NemoChonk TP2 RTX FITQ 2.0 partial ranks disagree on workspace bytes ({} vs {})",
                    exec0.workspace_bytes(),
                    exec1.workspace_bytes()
                );
                Ok(TrunkExperts::Exl3Tp2(Box::new([exec0, exec1])))
            }
            _ => unreachable!("checked world in 1|2"),
        }
    }

    /// Prime 1×RTX `Whole` MXFP4 modules before CUDA graph capture so lazy CUDA module
    /// initialization cannot run inside `cudaStreamBeginCapture`.
    ///
    /// # Safety
    /// `latent`, `ids`, and `weights` are zeroed admitted startup buffers on GPU 0 covering
    /// `max_rows`, with no pending waits on `stream`.
    pub unsafe fn prime_trunk_whole(
        &mut self,
        latent: Buffer,
        ids: Buffer,
        weights: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(TrunkExperts::Whole(whole)) = self.trunk.as_mut() else {
            return Ok(());
        };
        // SAFETY: caller guarantees zeroed startup buffers on GPU 0 covering `max_rows` on `stream`.
        unsafe {
            whole.prime(
                ExpertInput::Bf16(latent.ptr),
                Routes {
                    ids: ids.ptr,
                    weights: weights.ptr,
                },
                stream,
            )
        }
    }

    /// Prime head-rank `MtpExperts` MXFP4 modules before CUDA graph capture.
    ///
    /// # Safety
    /// As [`MtpExperts::prime`].
    pub unsafe fn prime_mtp(
        &mut self,
        latent: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(mtp) = self.mtp.as_mut() else {
            return Ok(());
        };
        // SAFETY: caller upholds `MtpExperts::prime` preconditions on `stream`.
        unsafe { mtp.prime(latent, ids, weights, latent_out, stream) }
    }

    /// Whether onboarded TP2 trunk routed experts emit FP32 latent partials (`TrunkExperts::Exl3Tp2`)
    /// rather than BF16 latent partials (`TrunkExperts::Tp2`).
    pub fn trunk_tp2_is_f32(&self) -> bool {
        matches!(self.trunk, Some(TrunkExperts::Exl3Tp2(_)))
    }

    /// Return the fixed persistent partial output buffer (`BF16` for `Fp8MoeTp2`, `FP32` for
    /// `Exl3Tp2`) `[rows, latent_dim]` for TP2 `rank`.
    pub fn trunk_tp2_output(&self, rank: usize, rows: usize, latent_dim: usize) -> Result<Buffer> {
        ensure!(rank < 2, "NemoChonk TP2 trunk expert rank {rank} out of bounds");
        match self.trunk.as_ref() {
            Some(TrunkExperts::Tp2(pair)) => {
                let bytes = rows
                    .checked_mul(latent_dim)
                    .and_then(|n| n.checked_mul(2))
                    .context("NemoChonk TP2 latent partial extent overflow")?;
                let owner = &pair[rank];
                Ok(Buffer {
                    ptr: owner.output(),
                    bytes,
                    device_id: owner.device(),
                    flags: 0,
                })
            }
            Some(TrunkExperts::Exl3Tp2(pair)) => {
                let bytes = rows
                    .checked_mul(latent_dim)
                    .and_then(|n| n.checked_mul(4))
                    .context("NemoChonk TP2 FITQ 2.0 FP32 latent partial extent overflow")?;
                let owner = &pair[rank];
                Ok(Buffer {
                    ptr: owner.output(),
                    bytes,
                    device_id: owner.device(),
                    flags: 0,
                })
            }
            _ => bail!("NemoChonk TP2 trunk routed experts not onboarded as Fp8MoeTp2 or Exl3Tp2"),
        }
    }

    /// Prime TP2 `Fp8MoeTp2` modules on both ranks BEFORE any peer wait exists so CUDA lazy
    /// initialization cannot synchronize behind an unmatched peer wait.
    ///
    /// # Safety
    /// Each `(latent, ids, weights, stream)` tuple holds zeroed admitted startup buffers on its
    /// rank's device covering `max_rows`, with no pending peer waits on `stream`.
    pub unsafe fn prime_trunk_tp2(
        &mut self,
        ranks: [(Buffer, Buffer, Buffer, *mut c_void); 2],
    ) -> Result<()> {
        let Some(TrunkExperts::Tp2(pair)) = self.trunk.as_mut() else {
            return Ok(());
        };
        for (rank, (latent, ids, weights, stream)) in ranks.into_iter().enumerate() {
            // SAFETY: caller guarantees zeroed startup buffers on `rank`'s device covering
            // `max_rows` and an active `stream` with no pending peer waits.
            unsafe {
                pair[rank].prime(
                    ExpertInput::Bf16(latent.ptr),
                    Routes {
                        ids: ids.ptr,
                        weights: weights.ptr,
                    },
                    stream,
                )?;
            }
        }
        Ok(())
    }

    pub fn has_trunk(&self, sublayer: usize) -> bool {
        if self
            .partial
            .as_ref()
            .is_some_and(|p| p.is_partial_layer(sublayer))
        {
            return false;
        }
        self.trunk
            .as_ref()
            .is_some_and(|w| w.layers().binary_search(&sublayer).is_ok())
    }

    pub fn partial_layer_state(&self, sublayer: usize) -> Option<(usize, bool)> {
        self.partial.as_ref().and_then(|p| p.layer_state(sublayer))
    }

    pub fn has_online_expert_cache(&self) -> bool {
        self.partial
            .as_ref()
            .is_some_and(PartialExpertCache::has_online)
    }

    /// See [`OnlineStepDriver::enable_decode_share`]; nothing without online swaps.
    pub fn enable_decode_share(&mut self) -> Result<()> {
        let online = self.partial.as_mut().and_then(PartialExpertCache::online_mut);
        online.map_or(Ok(()), OnlineStepDriver::enable_decode_share)
    }

    /// See [`OnlineStepDriver::decoding`].
    pub fn decoding(&mut self, requests: usize) {
        if let Some(online) = self.partial.as_mut().and_then(PartialExpertCache::online_mut) { online.decoding(requests); }
    }

    /// The online expert map for diagnosis; `None` without online swaps. With `card` this waits
    /// for all work on every card and on 2×RTX verifies card 0 and card 1 hold identical digests.
    pub fn expert_map_state(&self, card: bool) -> Result<Option<ExpertMapState>> {
        let Some(partial) = &self.partial else { return Ok(None) };
        let Some(online) = &partial.online else { return Ok(None) };
        let bitsets: Vec<&Allocation<'_>> = partial.bitsets.iter().collect();
        online
            .map_state_multi(&bitsets, partial.prefill.as_ref().map(|p| &p.share), card)
            .map(Some)
    }

    /// Whether a prefill wave of any layer may use card slots of partial layers (#1645).
    pub fn splits_prefill(&self) -> bool {
        self.partial.as_ref().is_some_and(PartialExpertCache::splits_prefill)
    }

    pub fn online_expert_cache_telemetry(&self) -> Option<OnlineCacheTelemetry> {
        self.partial
            .as_ref()
            .and_then(PartialExpertCache::telemetry)
    }

    /// Before layer 0 / CUDA graph replay of a 1-card step: sync any changed `(descriptor_map,
    /// resident_bitset, prefill_share)` tables via ring-framed stream-ordered `sm_copy_regions`.
    ///
    /// # Safety
    /// `stream` is GPU 0's permanent lane stream; callers must pair `Some(token)` with
    /// [`Self::end_online_expert_step`] on the same `stream` and drain `stream` before dropping `self`.
    pub unsafe fn begin_online_expert_step(
        &mut self,
        stream: *mut c_void,
    ) -> Result<Option<(SwapEpoch, usize)>> {
        // SAFETY: forwarded from caller's single-stream contract.
        unsafe { self.begin_online_expert_step_multi(&[stream]) }
    }

    /// Multi-card (`1..=2` RTX) step-boundary sync: stages updated metadata once and commits the
    /// exact same [`SwapEpoch`] atomically onto every card's compute stream.
    ///
    /// # Safety
    /// `streams.len() == card_count`, each `streams[c]` is card `c`'s permanent lane stream, paired
    /// with [`Self::end_online_expert_step_multi`] on the exact same streams and drained before drop.
    pub unsafe fn begin_online_expert_step_multi(
        &mut self,
        streams: &[*mut c_void],
    ) -> Result<Option<(SwapEpoch, usize)>> {
        let Some(partial) = &mut self.partial else {
            return Ok(None);
        };
        let bitsets_bases: Vec<*mut c_void> =
            partial.bitsets.iter().map(|b| b.buffer.ptr).collect();
        let Some(online) = &mut partial.online else {
            return Ok(None);
        };
        let share = partial.prefill.as_mut().map(|prefill| &mut prefill.share);
        // SAFETY: `partial.bitsets[c]` is owned by `partial` on card `c` and covers all swappable
        // layers' `bitset_device_offset..+bitset_bytes` and the prefill table; stream pairing/drain
        // invariants are forwarded from caller.
        unsafe {
            online
                .begin_step_multi_with_prefill(&bitsets_bases, share, streams)
                .map(Some)
        }
    }

    /// After 1-card step submission: record a non-blocking GPU completion event on `stream`.
    ///
    /// # Safety
    /// `stream` must match the paired [`Self::begin_online_expert_step`] call and remain live until
    /// completion/drain before dropping `self`.
    pub unsafe fn end_online_expert_step(
        &mut self,
        token: Option<(SwapEpoch, usize)>,
        stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: forwarded from caller's pairing/stream contract.
        unsafe { self.end_online_expert_step_multi(token, &[stream]) }
    }

    /// After `1..=2` card step submission: record per-card non-blocking completion events so
    /// epochs/frames retire only after ALL cards finish reading the step's metadata.
    ///
    /// # Safety
    /// `streams` must match the paired [`Self::begin_online_expert_step_multi`] call and remain
    /// live until completion/drain before dropping `self`.
    pub unsafe fn end_online_expert_step_multi(
        &mut self,
        token: Option<(SwapEpoch, usize)>,
        streams: &[*mut c_void],
    ) -> Result<()> {
        let Some(token) = token else {
            return Ok(());
        };
        let Some(partial) = &mut self.partial else {
            return Ok(());
        };
        let Some(online) = &mut partial.online else {
            return Ok(());
        };
        // SAFETY: forwarded from caller's pairing/stream contract.
        unsafe { online.end_step_multi(token, streams) }
    }

    /// Set with online expert swaps.
    pub fn online_mut(&mut self) -> Option<&mut OnlineStepDriver<'a>> {
        self.partial.as_mut().and_then(PartialExpertCache::online_mut)
    }

    /// Split decode `route_ids` for partial `sublayer` into `(rtx_ids, cold_masks)` via
    /// `split_routes_by_bitset` on GPU 0's stream.
    ///
    /// # Safety
    /// `ids` is a live `[rows, topk]` `i32`/`u32` device buffer on GPU 0 populated earlier on `stream`.
    pub unsafe fn split_partial_routes(
        &self,
        library: &NativeLibrary,
        sublayer: usize,
        rows: usize,
        ids: Buffer,
        stream: *mut c_void,
    ) -> Result<(Buffer, Buffer)> {
        // SAFETY: forwarded to card 0.
        unsafe { self.split_partial_routes_on_card(0, library, sublayer, rows, ids, stream) }
    }

    /// Split decode `route_ids` for partial `sublayer` into `(rtx_ids, cold_masks)` via
    /// `split_routes_by_bitset` on `card`'s active device and stream (`card in 0..card_count`).
    ///
    /// # Safety
    /// `card`'s device is current; `ids` is a live `[rows, topk]` `i32`/`u32` device buffer on
    /// `card` populated earlier on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn split_partial_routes_on_card(
        &self,
        card: usize,
        library: &NativeLibrary,
        sublayer: usize,
        rows: usize,
        ids: Buffer,
        stream: *mut c_void,
    ) -> Result<(Buffer, Buffer)> {
        let partial = self
            .partial
            .as_ref()
            .with_context(|| format!("NemoChonk sublayer {sublayer} lacks partial expert cache"))?;
        ensure!(
            card < partial.card_count(),
            "NemoChonk partial split card {card} out of range (card_count={})",
            partial.card_count()
        );
        let (bitset_off, skip_spark) = partial.layer_state(sublayer).with_context(|| {
            format!("NemoChonk sublayer {sublayer} is not in partial expert cache")
        })?;
        ensure!(
            !skip_spark,
            "NemoChonk complete cached sublayer {sublayer} must not split cold routes"
        );
        ensure!(
            rows > 0 && rows <= partial.max_rows,
            "NemoChonk partial decode rows {rows} outside 1..={}",
            partial.max_rows
        );
        let route_bytes = rows
            .checked_mul(partial.topk * 4)
            .context("NemoChonk partial route bytes overflow")?;
        let mask_bytes = rows
            .checked_mul(4)
            .context("NemoChonk partial cold-mask bytes overflow")?;
        let rtx_ids = view(partial.rtx_ids[card].buffer, 0, route_bytes)?;
        let cold_masks = view(partial.cold_masks[card].buffer, 0, mask_bytes)?;
        let bitset_ptr = partial.bitset_ptr_on_card(card, bitset_off);
        // SAFETY: `ids`, `bitset_ptr`, `rtx_ids`, and `cold_masks` are live device buffers on `card`
        // covering `rows` decode rows ordered on `stream`.
        unsafe {
            library.split_routes_by_bitset(
                ids.ptr,
                bitset_ptr,
                rtx_ids.ptr,
                cold_masks.ptr,
                rows,
                partial.topk,
                partial.num_experts,
                stream,
            )?;
        }
        Ok((rtx_ids, cold_masks))
    }

    /// Run RTX partial/complete cached experts for `sublayer` into the independent BF16
    /// `partial.hot_latent` buffer (outside `ws.plane("stage")` so it survives mixer/shared
    /// execution until `SparkLand`).
    ///
    /// # Safety
    /// `latent_in`, `rtx_ids`, and `weights` are live device buffers on GPU 0 ordered on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_partial_rtx_into_hot_latent(
        &mut self,
        sublayer: usize,
        rows: usize,
        latent_in: Buffer,
        rtx_ids: Buffer,
        weights: Buffer,
        stream: *mut c_void,
    ) -> Result<Buffer> {
        let hot_slice = self.hot_latent_slice(rows)?;
        let trunk = self
            .trunk
            .as_mut()
            .with_context(|| format!("NemoChonk partial sublayer {sublayer} lacks RTX trunk lane"))?;
        // SAFETY: `hot_slice` is owned by `self.partial` on GPU 0 and disjoint from `latent_in`,
        // `rtx_ids`, and `weights`; caller guarantees operand liveness on `stream`.
        unsafe {
            trunk.enqueue_routed(
                UsagePhase::Decode,
                sublayer,
                rows,
                latent_in,
                rtx_ids,
                weights,
                hot_slice,
                stream,
            )?;
        }
        Ok(hot_slice)
    }

    pub fn hot_latent_slice(&self, rows: usize) -> Result<Buffer> {
        let partial = self
            .partial
            .as_ref()
            .context("NemoChonk hot_latent_slice without partial expert cache")?;
        ensure!(
            rows > 0 && rows <= partial.max_rows,
            "NemoChonk partial hot_latent rows {rows} outside 1..={}",
            partial.max_rows
        );
        let bytes = rows
            .checked_mul(partial.latent_dim)
            .and_then(|n| n.checked_mul(2))
            .context("NemoChonk partial hot_latent extent overflow")?;
        view(partial.hot_latent.buffer, 0, bytes)
    }

    /// Send one masked decode/verify Spark wave carrying `cold_masks` (`#1520` §5.4 / `#1574`).
    ///
    /// # Safety
    /// All operand buffers (including `cold_masks`) are live on GPU 0 and ordered on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dispatch_spark_masked(
        &mut self,
        quant: &NemoChonkExpertInputQuant<'_>,
        sm_count: usize,
        sublayer: usize,
        rows: usize,
        kind: ExpertV2SourceKind,
        latent_in: Buffer,
        routes: (Buffer, Buffer),
        cold_masks: Buffer,
        wire_scratch: Buffer,
        stream: *mut c_void,
    ) -> Result<SparkWave> {
        let spark = self
            .spark
            .as_mut()
            .with_context(|| format!("NemoChonk partial sublayer {sublayer} requires Spark link"))?;
        ensure!(
            kind != ExpertV2SourceKind::Prefill && rows > 0 && rows <= spark.decode_rows,
            "NemoChonk masked Spark {kind:?} rows {rows} outside decode 1..={}",
            spark.decode_rows
        );
        // SAFETY: `rows` and non-prefill `kind` checked above; caller guarantees buffer liveness on `stream`.
        unsafe {
            spark.send_slice_masked(
                quant,
                sm_count,
                sublayer,
                rows,
                kind,
                None,
                latent_in,
                routes,
                cold_masks,
                wire_scratch,
                None,
                stream,
            )
        }
    }

    /// Queue card `card`'s finish-time stamp ([`Waves::card_done`]) on `stream` (owned by
    /// `device`) before landing `wave` on GPU 0. Returns immediately without switching CUDA
    /// devices when `!wave.is_timed()` (`static` mode or unmasked waves).
    ///
    /// # Safety
    /// `stream` is a live CUDA stream owned by `device` (`card`), ordered after `card`'s local
    /// work for this layer and before any wait on Spark's landing, and `wave` is an unlanded
    /// wave of this link.
    pub unsafe fn spark_card_done(
        &mut self,
        wave: &SparkWave,
        card: usize,
        device: Device<'_>,
        stream: *mut c_void,
    ) -> Result<()> {
        let spark = self
            .spark
            .as_mut()
            .context("NemoChonk spark_card_done without Spark link")?;
        // SAFETY: forwarded from caller's live device/stream and unlanded-wave contract.
        unsafe { spark.mark_card_done(wave, card, device, stream) }
    }

    /// Land a masked partial Spark decode wave and reduce Spark cold partials + GPU 0's BF16
    /// `partial.hot_latent` residual in FP32 with a single BF16 round into `latent_out`.
    ///
    /// # Safety
    /// `latent_out` is a disjoint BF16 latent buffer on GPU 0 retained through completion, and
    /// `partial.hot_latent` was populated earlier on `stream` by [`Self::run_partial_rtx_into_hot_latent`].
    pub unsafe fn land_spark_with_hot_latent(
        &mut self,
        wave: SparkWave,
        rows: usize,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let hot = self.hot_latent_slice(rows)?;
        let spark = self
            .spark
            .as_mut()
            .context("NemoChonk land_spark_with_hot_latent without Spark link")?;
        // SAFETY: `hot` and `latent_out` are live disjoint BF16 latent buffers on GPU 0 ordered on `stream`.
        unsafe { spark.land_slice_with_residual(wave, Some(hot), latent_out, stream) }
    }

    pub fn has_spark(&self) -> bool {
        self.spark.is_some()
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn route_sublayer(&self, sublayer: usize) -> Result<LatentExpertRoute> {
        if self.has_trunk(sublayer) {
            Ok(LatentExpertRoute::Onboarded)
        } else if self.spark.is_some() {
            Ok(LatentExpertRoute::Spark)
        } else {
            bail!("NemoChonk routed sublayer {sublayer} has neither an RTX nor a Spark owner")
        }
    }

    pub fn trunk_workspace_bytes(&self) -> usize {
        self.trunk.as_ref().map_or(0, TrunkExperts::workspace_bytes)
    }

    pub fn mtp_workspace_bytes(&self) -> usize {
        self.mtp.as_ref().map_or(0, MtpExpertsBackend::workspace_bytes)
    }

    pub fn validate_trunk(&self, required_sublayers: &[usize]) -> Result<()> {
        for &sublayer in required_sublayers {
            let _ = self.route_sublayer(sublayer)?;
        }
        if let Some(partial) = &self.partial {
            let trunk_layers = self
                .trunk
                .as_ref()
                .context("NemoChonk partial expert cache requires mounted RTX trunk lane")?
                .layers();
            for &sublayer in partial.layers.keys() {
                ensure!(
                    trunk_layers.binary_search(&sublayer).is_ok(),
                    "NemoChonk partial sublayer {sublayer} missing from mounted RTX trunk lane"
                );
            }
        }
        Ok(())
    }

    /// Send all `rows` of a Spark-hosted trunk sublayer in one wave (see [`require_single_wave`]).
    /// Decode and verify copy the operands into the link's staging on `stream`, so stream work
    /// after this call may overwrite them.
    ///
    /// # Safety
    /// All operand buffers are live on `stream`'s device and retained until stream drain.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn dispatch_spark(
        &mut self,
        quant: &NemoChonkExpertInputQuant<'_>,
        sm_count: usize,
        sublayer: usize,
        rows: usize,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        latent_in: Buffer,
        routes: (Buffer, Buffer),
        wire_scratch: Buffer,
        stream: *mut c_void,
    ) -> Result<SparkWave> {
        let spark = self
            .spark
            .as_mut()
            .with_context(|| format!("NemoChonk routed sublayer {sublayer} requires Spark link"))?;
        let limit = match kind {
            ExpertV2SourceKind::Prefill => spark.unit_rows,
            _ => spark.decode_rows,
        };
        ensure!(
            rows > 0 && rows <= limit,
            "NemoChonk Spark {kind:?} rows {rows} outside 1..={limit}"
        );
        // SAFETY: `rows` is checked above; caller guarantees all operand buffers are live on
        // `stream`'s device and retained until drain.
        unsafe {
            spark.send_slice(
                quant,
                sm_count,
                sublayer,
                rows,
                kind,
                slot,
                latent_in,
                routes,
                wire_scratch,
                None,
                stream,
            )
        }
    }

    /// Send one single-wave Spark prefill request (`rows <= unit_rows`) without waiting. On a partial layer whose
    /// prefill share is not empty, the wave carries the other experts only and the card computes its share right
    /// behind it, into the slot's own plane (#1645).
    ///
    /// # Safety
    /// All operand buffers are live on `stream`'s device and retained until wave landing.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn send_spark_prefill(
        &mut self,
        quant: &NemoChonkExpertInputQuant<'_>,
        sm_count: usize,
        sublayer: usize,
        slot: usize,
        rows: usize,
        latent_in: Buffer,
        routes: (Buffer, Buffer),
        wire_scratch: Buffer,
        origins: Option<ReplyOrigins>,
        stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<SparkWave> {
        let spark = self
            .spark
            .as_mut()
            .with_context(|| format!("NemoChonk prefill sublayer {sublayer} requires Spark link"))?;
        ensure!(
            rows > 0 && rows <= spark.unit_rows,
            "NemoChonk Spark prefill rows {rows} outside 1..={}",
            spark.unit_rows
        );
        if let Some(partial) = &self.partial {
            let library = spark.library;
            let split = match &partial.prefill {
                // SAFETY: the bitsets are `partial`'s. Everything that reads or writes the split's ids and masks runs on
                // `stream` before the next dispatch rewrites them, and the caller does not reuse `slot` before `land_spark`.
                Some(prefill) => unsafe { prefill.split(library, 0, sublayer, slot, rows, routes.0, partial.bitsets[0].buffer, stream)? },
                None => None,
            };
            if let Some(SplitWave { rtx_ids, cold_masks, hot }) = split {
                let tp2 = partial.card_count() == 2;
                let trunk = self
                    .trunk
                    .as_mut()
                    .with_context(|| format!("NemoChonk partial sublayer {sublayer} lacks RTX trunk lane"))?;
                // SAFETY: the split planes hold `rows` rows, and the caller retains the other operands.
                let mut wave = unsafe {
                    spark.send_slice_masked(
                        quant,
                        sm_count,
                        sublayer,
                        rows,
                        ExpertV2SourceKind::Prefill,
                        Some(slot),
                        latent_in,
                        routes,
                        cold_masks,
                        wire_scratch,
                        origins,
                        stream,
                    )?
                };
                let computed = if tp2 {
                    match trunk {
                        TrunkExperts::Exl3Tp2(pair) => {
                            // SAFETY: caller guarantees live device pointers on GPU 0's `stream`;
                            // `rtx_ids`, `routes.1`, `latent_in`, `pair[0].output()`, and `hot`
                            // are disjoint device buffers sized for `rows` rows.
                            unsafe {
                                pair[0]
                                    .enqueue_phase(
                                        UsagePhase::Prefill,
                                        sublayer,
                                        rows,
                                        ExpertInput::Bf16(latent_in.ptr),
                                        Routes {
                                            ids: rtx_ids.ptr,
                                            weights: routes.1.ptr,
                                        },
                                        stream,
                                        abort,
                                    )
                                    .and_then(|()| {
                                        let src = Buffer {
                                            ptr: pair[0].output(),
                                            bytes: hot.bytes,
                                            device_id: pair[0].device(),
                                            flags: 0,
                                        };
                                        copy_device_ordered(spark.library, hot, src, hot.bytes, stream)
                                    })
                            }
                        }
                        _ => Err(anyhow::anyhow!(
                            "NemoChonk 2×RTX split prefill sublayer {sublayer} requires TrunkExperts::Exl3Tp2"
                        )),
                    }
                } else {
                    // SAFETY: as above; `hot` is disjoint from every input and sized for `rows`.
                    unsafe {
                        trunk.enqueue_routed(
                            UsagePhase::Prefill,
                            sublayer,
                            rows,
                            latent_in,
                            rtx_ids,
                            routes.1,
                            hot,
                            stream,
                        )
                    }
                };
                if let Err(err) = computed {
                    spark.abort_wave(wave);
                    return Err(err);
                }
                wave.hot = Some(hot);
                return Ok(wave);
            }
        }
        // SAFETY: `rows` is checked in `1..=spark.unit_rows`; caller guarantees all operand
        // buffers are live on `stream`'s device and retained until `land_spark`.
        unsafe {
            spark.send_slice(
                quant,
                sm_count,
                sublayer,
                rows,
                ExpertV2SourceKind::Prefill,
                Some(slot),
                latent_in,
                routes,
                wire_scratch,
                origins,
                stream,
            )
        }
    }

    /// Card-1 half of a 2×RTX split prefill wave (#1645 / #1657): splits `routes.0` against card
    /// 1's mirrored prefill share bitset, runs `Exl3Tp2[1]`, and copies the FP32 partial into
    /// `prefill.hot[1][slot]`.
    ///
    /// # Safety
    /// Card 1's device is current; `latent_in` and `routes` are live device buffers on card 1
    /// ordered on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_partial_prefill_tp2_card1(
        &mut self,
        library: &NativeLibrary,
        sublayer: usize,
        slot: usize,
        rows: usize,
        latent_in: Buffer,
        routes: (Buffer, Buffer),
        stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<Buffer> {
        let partial = self
            .partial
            .as_ref()
            .with_context(|| format!("NemoChonk 2×RTX split prefill sublayer {sublayer} lacks partial cache"))?;
        ensure!(
            partial.card_count() == 2,
            "NemoChonk run_partial_prefill_tp2_card1 requires 2×RTX partial cache"
        );
        let prefill = partial
            .prefill
            .as_ref()
            .context("NemoChonk 2×RTX split prefill not admitted")?;
        // SAFETY: card 1 is current, `partial` owns its bitsets, and all of this runs in order on `stream`.
        let split = unsafe { prefill.split(library, 1, sublayer, slot, rows, routes.0, partial.bitsets[1].buffer, stream)? };
        let SplitWave { rtx_ids, hot, .. } =
            split.with_context(|| format!("NemoChonk 2×RTX split prefill sublayer {sublayer} missing prefill share"))?;
        let Some(TrunkExperts::Exl3Tp2(pair)) = self.trunk.as_mut() else {
            bail!("NemoChonk 2×RTX split prefill sublayer {sublayer} requires TrunkExperts::Exl3Tp2");
        };
        // SAFETY: card 1 is current; `rtx_ids`, `hot`, and `pair[1]` reside on card 1 and execute sequentially on `stream`.
        unsafe {
            pair[1].enqueue_phase(
                UsagePhase::Prefill,
                sublayer,
                rows,
                ExpertInput::Bf16(latent_in.ptr),
                Routes {
                    ids: rtx_ids.ptr,
                    weights: routes.1.ptr,
                },
                stream,
                abort,
            )?;
            let src = Buffer {
                ptr: pair[1].output(),
                bytes: hot.bytes,
                device_id: pair[1].device(),
                flags: 0,
            };
            copy_device_ordered(library, hot, src, hot.bytes, stream)?;
        }
        Ok(hot)
    }

    /// Return card `card`'s retained split-prefill `hot` slot buffer for `rows` (`BF16` on 1×RTX,
    /// `FP32` on 2×RTX).
    pub fn prefill_hot_slot_on_card(&self, card: usize, slot: usize, rows: usize) -> Result<Buffer> {
        let partial = self
            .partial
            .as_ref()
            .context("NemoChonk prefill_hot_slot_on_card without partial cache")?;
        let prefill = partial
            .prefill
            .as_ref()
            .context("NemoChonk prefill_hot_slot_on_card without split prefill")?;
        prefill.hot(card, slot, rows)
    }

    /// Return GPU 0's `BF16 [rows, latent]` staging slice for reducing 2×RTX FP32 split-prefill
    /// hot partials before landing the Spark wave.
    pub fn prefill_hot_reduced_slice(&self, rows: usize) -> Result<Buffer> {
        let partial = self
            .partial
            .as_ref()
            .context("NemoChonk prefill_hot_reduced_slice without partial cache")?;
        let prefill = partial
            .prefill
            .as_ref()
            .context("NemoChonk prefill_hot_reduced_slice without split prefill")?;
        prefill.hot_reduced(rows)
    }

    /// Land `wave` on `stream` and reduce all Spark rank partials, and the card's part of a split prefill wave, into
    /// `latent_out` with one BF16 round.
    ///
    /// # Safety
    /// `latent_out` is a disjoint BF16 latent buffer on `stream`'s device retained through completion.
    pub unsafe fn land_spark(
        &mut self,
        wave: SparkWave,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let hot = wave.hot;
        // SAFETY: forwarded caller contract; on 1×RTX `wave.hot` is BF16 populated on `stream`.
        unsafe { self.land_spark_with_residual(wave, hot, latent_out, stream) }
    }

    /// Land `wave` on `stream` with an explicit BF16 latent `residual` (used by 2×RTX split
    /// prefill after reducing GPU 0 + GPU 1 FP32 hot partials into `prefill.hot_reduced`).
    ///
    /// # Safety
    /// `latent_out` and any `Some(residual)` are disjoint live BF16 `[wave.rows, latent]` buffers
    /// on `stream`'s device ordered on `stream`.
    pub unsafe fn land_spark_with_residual(
        &mut self,
        wave: SparkWave,
        residual: Option<Buffer>,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let spark = self
            .spark
            .as_mut()
            .context("NemoChonk land_spark_with_residual without Spark link")?;
        // SAFETY: caller guarantees `latent_out` and optional `residual` are disjoint live BF16
        // buffers on `stream`'s device retained through completion.
        unsafe { spark.land_slice_with_residual(wave, residual, latent_out, stream) }
    }

    /// Abort an unlanded Spark wave cleanly.
    pub fn abort_spark(&mut self, wave: SparkWave) {
        if let Some(spark) = self.spark.as_mut() {
            spark.abort_wave(wave);
        }
    }

    /// Execute onboarded trunk routed MXFP4 experts for consolidated `sublayer` on 1 GPU (`Whole`).
    ///
    /// # Safety
    /// All operand buffers are live on `stream`'s device and retained until stream drain.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_trunk(
        &mut self,
        phase: UsagePhase,
        sublayer: usize,
        rows: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let trunk = self
            .trunk
            .as_mut()
            .with_context(|| format!("NemoChonk trunk routed sublayer {sublayer} not onboarded"))?;
        // SAFETY: caller guarantees `latent_in`, `ids`, `weights`, and `latent_out` are live,
        // appropriately sized device buffers on `stream`'s device retained until stream drain.
        unsafe { trunk.enqueue_routed(phase, sublayer, rows, latent_in, ids, weights, latent_out, stream) }
    }

    /// Execute one rank's balanced TP2 half of onboarded trunk routed experts (`Fp8MoeTp2`
    /// emitting BF16 partials or `Exl3Tp2` emitting FP32 partials) for consolidated `sublayer`,
    /// returning its partial `[rows, latent]` buffer on `rank`.
    ///
    /// # Safety
    /// All operand buffers are live on `rank`'s device and ordered on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_trunk_tp2_rank(
        &mut self,
        rank: usize,
        phase: UsagePhase,
        sublayer: usize,
        rows: usize,
        latent_dim: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        stream: *mut c_void,
        abort: &mut dyn FnMut(),
    ) -> Result<Buffer> {
        ensure!(rank < 2, "NemoChonk TP2 trunk expert rank {rank} out of bounds");
        match self.trunk.as_mut() {
            Some(TrunkExperts::Tp2(pair)) => {
                let bytes = rows
                    .checked_mul(latent_dim)
                    .and_then(|n| n.checked_mul(2))
                    .context("NemoChonk TP2 latent partial extent overflow")?;
                let owner = &mut pair[rank];
                // SAFETY: `rank < 2` and `bytes` overflow were checked above; caller guarantees all
                // operand buffers are live on `rank`'s device and ordered on `stream`.
                unsafe {
                    owner.enqueue(
                        sublayer,
                        rows,
                        ExpertInput::Bf16(latent_in.ptr),
                        Routes {
                            ids: ids.ptr,
                            weights: weights.ptr,
                        },
                        stream,
                        abort,
                    )?;
                }
                Ok(Buffer {
                    ptr: owner.output(),
                    bytes,
                    device_id: owner.device(),
                    flags: 0,
                })
            }
            Some(TrunkExperts::Exl3Tp2(pair)) => {
                let bytes = rows
                    .checked_mul(latent_dim)
                    .and_then(|n| n.checked_mul(4))
                    .context("NemoChonk TP2 FITQ 2.0 FP32 latent partial extent overflow")?;
                let owner = &mut pair[rank];
                // SAFETY: `rank < 2` and `bytes` overflow were checked above; caller guarantees all
                // operand buffers are live on `rank`'s device and ordered on `stream`.
                unsafe {
                    owner.enqueue_phase(
                        phase,
                        sublayer,
                        rows,
                        ExpertInput::Bf16(latent_in.ptr),
                        Routes {
                            ids: ids.ptr,
                            weights: weights.ptr,
                        },
                        stream,
                        abort,
                    )?;
                }
                Ok(Buffer {
                    ptr: owner.output(),
                    bytes,
                    device_id: owner.device(),
                    flags: 0,
                })
            }
            _ => bail!(
                "NemoChonk TP2 trunk routed sublayer {sublayer} not onboarded as Fp8MoeTp2 or Exl3Tp2"
            ),
        }
    }

    /// Execute onboarded MTP routed MXFP4 experts (`mtp_layers.0`).
    ///
    /// # Safety
    /// All operand buffers are live on `stream`'s device and retained until stream drain.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_mtp(
        &mut self,
        rows: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let mtp = self
            .mtp
            .as_mut()
            .context("NemoChonk MTP routed experts not mounted")?;
        // SAFETY: caller guarantees `latent_in`, `ids`, `weights`, and `latent_out` are live on
        // `stream`'s device and retained until stream drain; `mtp` owns `mtp_layers.0` weights.
        unsafe { mtp.enqueue_routed(rows, latent_in, ids, weights, latent_out, stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::experts::cache::Boundary;
    use crate::families::nemochonk::options::tests::flash_config;
    use cuteafd_loader_nemochonk::families::nemochonk::workspace;

    /// A plane of the shared prefill split, by its name in the plan.
    fn split_plane(split: &PrefillSplit<'_>, card: usize, name: &str) -> Buffer {
        split.planes(card).find(|(plane, _)| *plane == name).unwrap().1.buffer
    }

    #[test]
    fn wire_dispatch_selects_in_place_for_prefill_enforces_reuse_fence_and_falls_back_to_staged() {
        let flash = flash_config();
        let slot_bytes = workspace::spark_wire_request_slot_bytes(&flash, 2752).unwrap() as usize;
        let wire_row = 1536 + 1536 / 32; // 1584 B
        let wide_bytes = 2752 * wire_row;
        let small_bytes = 64 * wire_row;
        assert!(wide_bytes >= IN_PLACE_MIN_BYTES && small_bytes < IN_PLACE_MIN_BYTES);

        let mut in_flight = [false; 3];

        // Eligible wide prefill on slot 0 selects InPlaceSlot with expected zero-copy RDMA.
        assert_eq!(
            select_wire_dispatch(
                ExpertV2SourceKind::Prefill,
                Some(0),
                wide_bytes,
                &in_flight,
                Some(slot_bytes),
            )
            .unwrap(),
            WireDispatch::InPlaceSlot {
                slot: 0,
                expected_zero_copy: true,
            }
        );

        // Small prefill (< IN_PLACE_MIN_BYTES) uses the retained plane cleanly (`Waves::send_from`
        // falls back to Staged below `IN_PLACE_MIN_BYTES`).
        assert_eq!(
            select_wire_dispatch(
                ExpertV2SourceKind::Prefill,
                Some(0),
                small_bytes,
                &in_flight,
                Some(slot_bytes),
            )
            .unwrap(),
            WireDispatch::InPlaceSlot {
                slot: 0,
                expected_zero_copy: false,
            }
        );

        // Reuse fence: marking slot 0 in-flight blocks a second write to slot 0 BEFORE land,
        // while slot 1 remains concurrently usable; clearing slot 0 re-enables slot 0.
        in_flight[0] = true;
        let err = select_wire_dispatch(
            ExpertV2SourceKind::Prefill,
            Some(0),
            wide_bytes,
            &in_flight,
            Some(slot_bytes),
        )
        .unwrap_err();
        assert!(err.to_string().contains("unlanded wave in flight"), "{err:#}");
        assert_eq!(
            select_wire_dispatch(
                ExpertV2SourceKind::Prefill,
                Some(1),
                wide_bytes,
                &in_flight,
                Some(slot_bytes),
            )
            .unwrap(),
            WireDispatch::InPlaceSlot {
                slot: 1,
                expected_zero_copy: true,
            }
        );
        in_flight[0] = false;
        assert!(select_wire_dispatch(
            ExpertV2SourceKind::Prefill,
            Some(0),
            wide_bytes,
            &in_flight,
            Some(slot_bytes),
        )
        .is_ok());

        // Decode, MtpVerify, or absent request planes always fall back to Staged.
        for (kind, slot, planes, cap) in [
            (ExpertV2SourceKind::Decode, Some(0), &in_flight[..], Some(slot_bytes)),
            (ExpertV2SourceKind::MtpVerify, Some(0), &in_flight[..], Some(slot_bytes)),
            (ExpertV2SourceKind::Prefill, None, &in_flight[..], Some(slot_bytes)),
            (ExpertV2SourceKind::Prefill, Some(0), &[][..], None),
        ] {
            assert_eq!(
                select_wire_dispatch(kind, slot, small_bytes, planes, cap).unwrap(),
                WireDispatch::StagedScratch
            );
        }

        // Oversized wire payload past slot capacity fails closed.
        assert!(select_wire_dispatch(
            ExpertV2SourceKind::Prefill,
            Some(0),
            slot_bytes + 1,
            &in_flight,
            Some(slot_bytes),
        )
        .is_err());
    }

    #[test]
    fn one_wave_must_carry_a_whole_decode_step_and_unit() {
        assert!(require_single_wave(2752, 64, 2752).is_ok());
        assert!(require_single_wave(128, 128, 64).is_ok());
        assert!(require_single_wave(64, 128, 64).is_err());
        assert!(require_single_wave(64, 64, 128).is_err());
        assert!(require_single_wave(64, 0, 64).is_err());
    }

    #[test]
    fn build_request_planes_carves_disjoint_slots_over_one_aligned_region() {
        let flash = flash_config();
        let slot_bytes = workspace::spark_wire_request_slot_bytes(&flash, 2752).unwrap() as usize;
        let logical_bytes =
            workspace::spark_wire_request_logical_bytes(&flash, 2752, 3).unwrap() as usize;
        let raw_bytes = workspace::spark_wire_request_bytes(&flash, 2752, 3).unwrap() as usize;
        let raw_base = 0x2000_0000usize;
        let interior = cuteafd_core::aligned_device::aligned_64k_interior(
            raw_base,
            raw_bytes,
            logical_bytes,
        )
        .unwrap();
        let backing = Buffer {
            ptr: raw_base as *mut c_void,
            bytes: raw_bytes,
            device_id: 0,
            flags: 0,
        };
        let region = Buffer {
            ptr: interior.interior_ptr as *mut c_void,
            bytes: interior.logical_bytes,
            device_id: 0,
            flags: 0,
        };
        // SAFETY: CPU unit test passes non-null aligned synthetic addresses solely to verify
        // `RequestPlane` offset/bounds arithmetic without dereferencing device memory.
        let planes = unsafe { build_request_planes(region, backing, slot_bytes, 3) }.unwrap();
        assert_eq!(planes.len(), 3);
        for (slot, plane) in planes.iter().enumerate() {
            assert_eq!(plane.region().ptr, region.ptr);
            assert_eq!(plane.region().bytes, region.bytes);
            assert_eq!(plane.offset(), slot * slot_bytes);
            assert_eq!(plane.slice().bytes, slot_bytes);
        }
        // Adjacent slots never overlap.
        for pair in planes.windows(2) {
            let a_end = pair[0].slice().ptr as usize + pair[0].slice().bytes;
            let b_start = pair[1].slice().ptr as usize;
            assert!(a_end <= b_start, "request plane slices overlapped");
        }
        // Requesting 4 slots past the 3-slot region fails closed.
        // SAFETY: same synthetic non-dereferenced addresses checking out-of-bounds rejection.
        assert!(unsafe { build_request_planes(region, backing, slot_bytes, 4) }.is_err());
    }

    #[test]
    fn exl3_package_directory_fails_closed_when_absent_and_bf16_ingress_geometry() {
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotClass};

        let flash = flash_config();
        let nano = NemoChonkConfig::from_params(
            &cuteafd_loader_nemochonk::plan::families::nemochonk::tests::nano_params_json(),
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let manifest = dir.path().join("PROGRAMS.json");
        std::fs::write(&manifest, b"{}").unwrap();

        let err = exl3_package_directory(
            &manifest,
            &flash,
            Exl3Codebook::FitqF32,
            SlotClass::M.menu(),
            1,
        )
        .unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("exl3-nemochonk_flash-kfq0p5fq0p75fq1fq1p25fq1p5fq1p75fq2q3k2p5fq3q2k3p5-fitq"),
            "missing-package refusal must name exact FITQ package: {msg}"
        );
        assert!(
            msg.contains("package_exl3_aot.py build --codebook fitq")
                && msg.contains("package_exl3_aot.py install"),
            "missing-package refusal must point to build --codebook and install subcommands: {msg}"
        );

        let flash_bf16 = latent_geometry_for(&flash, SparkIngress::Bf16).unwrap();
        let nano_bf16 = latent_geometry_for(&nano, SparkIngress::Bf16).unwrap();
        let flash_dtype = flash_bf16.wire_dtype(64, ExpertV2SourceKind::Prefill).unwrap();
        let nano_dtype = nano_bf16.wire_dtype(1, ExpertV2SourceKind::Decode).unwrap();
        assert_eq!(flash_dtype, cuteafd_transport::ExpertV2Dtype::Bf16);
        assert_eq!(nano_dtype, cuteafd_transport::ExpertV2Dtype::Bf16);
        assert_eq!(flash_bf16.wire_row_bytes_for(flash_dtype).unwrap(), 1536 * 2);
        assert_eq!(nano_bf16.wire_row_bytes_for(nano_dtype).unwrap(), 768 * 2);
        assert_eq!(
            workspace::spark_wire_request_slot_bytes_for(&flash, 64, SparkIngress::Bf16).unwrap(),
            64 * 1536 * 2
        );
    }

    #[test]
    fn validate_fitq2_routed_manifest_accepts_ungated_clamped_relu2_and_refuses_bad_contracts() {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::slot_export_manifest;
        use cuteafd_loader_io::formats::fitq2::{
            slots::{SlotClass, SlotKernel},
            A8Block,
        };
        use cuteafd_loader_nemochonk::placement::families::nemochonk as recipe;
        use cuteafd_loader_placement::plan::fitq_prefill;
        use serde_json::json;

        let flash = flash_config();
        let nano = NemoChonkConfig::from_params(
            &cuteafd_loader_nemochonk::plan::families::nemochonk::tests::nano_params_json(),
        )
        .unwrap();
        let tiers = SlotClass::M.menu();

        for cfg in [&nano, &flash] {
            let export = |tile_order| {
                let mut manifest = slot_export_manifest(
                    recipe::geometry(cfg),
                    1,
                    1,
                    SlotClass::M,
                    SlotKernel::A16Decode,
                    tile_order,
                    [12, 0],
                    "fp32",
                    80,
                );
                manifest["input_format"] = json!("bf16");
                manifest
            };
            let valid = export(ExpertTileOrder::InputMajor);

            // Both Option-C layout spellings are accepted; missing or non-Option-C fails closed.
            let n64 = export(ExpertTileOrder::N64Major);
            assert_eq!(
                validate_fitq2_routed_manifest(
                    &n64,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .unwrap(),
                fitq_prefill::Policy::Exact
            );
            let mut missing_layout = valid.clone();
            missing_layout.as_object_mut().unwrap().remove("fitq2_routed_layout");
            assert!(
                validate_fitq2_routed_manifest(
                    &missing_layout,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err()
            );
            let mut bad_layout = valid.clone();
            bad_layout["fitq2_routed_layout"] = json!("option_a");
            assert!(
                validate_fitq2_routed_manifest(
                    &bad_layout,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err()
            );

            // Auto & Exact accept across all three a8_block_size states and resolve to Policy::Exact (A16).
            for a8 in [
                None,
                Some(A8Block::Default),
                Some(A8Block::Block(128)),
                Some(A8Block::WholeToken),
                Some(A8Block::Block(64)),
            ] {
                for req in [fitq_prefill::Request::Auto, fitq_prefill::Request::Exact] {
                    assert_eq!(
                        validate_fitq2_routed_manifest(&valid, cfg, tiers, a8, req).unwrap(),
                        fitq_prefill::Policy::Exact
                    );
                }
                // A named INT8 needs 128-wide activation blocks. A decode capacity stays a 16-bit program under it.
                let int8 = validate_fitq2_routed_manifest(&valid, cfg, tiers, a8, fitq_prefill::Request::Int8);
                if matches!(a8, Some(A8Block::WholeToken | A8Block::Block(64))) {
                    let msg = int8.unwrap_err().to_string();
                    assert!(msg.contains("A8 requires a8_block_size=128"), "a8={a8:?}: {msg}");
                } else {
                    assert_eq!(int8.unwrap(), fitq_prefill::Policy::Int8, "a8={a8:?}");
                }
            }

            // A prefill capacity is the INT8 program exactly where the request names INT8: on a card with FP32 sums,
            // on a Spark with BF16 sums, and with one SUH row for every expert on both.
            let rtx_int8 = fitq_prefill::Request::of(fitq_prefill::Mode::Exact, fitq_prefill::Mode::Int8);
            for (compute, output) in [([12, 0], "fp32"), ([12, 1], "bf16")] {
                let prefill = |kernel| {
                    let mut manifest = slot_export_manifest(
                        recipe::geometry(cfg), 1, 1, SlotClass::M, kernel, ExpertTileOrder::InputMajor, compute, output, 256,
                    );
                    manifest["input_format"] = json!("bf16");
                    manifest
                };
                let (a16, a8) = (prefill(SlotKernel::A16Prefill), prefill(SlotKernel::A8Prefill));
                let check = |manifest, request| validate_fitq2_routed_manifest(manifest, cfg, tiers, Some(A8Block::Default), request);
                for request in [fitq_prefill::Request::Int8, rtx_int8] {
                    assert_eq!(check(&a8, request).unwrap(), fitq_prefill::Policy::Int8, "{compute:?}");
                    let msg = check(&a16, request).unwrap_err().to_string();
                    assert!(msg.contains("is not an int8 prefill program"), "{compute:?}: {msg}");
                }
                for request in [fitq_prefill::Request::Auto, fitq_prefill::Request::Exact] {
                    assert_eq!(check(&a16, request).unwrap(), fitq_prefill::Policy::Exact, "{compute:?}");
                    let msg = check(&a8, request).unwrap_err().to_string();
                    assert!(msg.contains("is an int8 prefill program"), "{compute:?}: {msg}");
                }
                let mut shared = a8.clone();
                shared["fitq_ws_a8"]["broadcast_suh"] = json!(false);
                shared["fitq_ws_a8"]["shared_fc1_rotation"] = json!(true);
                let msg = check(&shared, rtx_int8).unwrap_err().to_string();
                assert!(msg.contains("no shared FC1 row"), "{compute:?}: {msg}");
            }

            // FP16 fitq_abi=2 fails closed on FITQ 2.0 (FP32 s_row required).
            let mut f16_srow = valid.clone();
            f16_srow["fitq_abi"] = json!(2);
            assert!(
                validate_fitq2_routed_manifest(
                    &f16_srow,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err()
            );

            // Wrong activation (`silu`) fails closed.
            let mut wrong_act = valid.clone();
            wrong_act["activation"] = json!("silu");
            assert!(
                validate_fitq2_routed_manifest(
                    &wrong_act,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err()
            );

            // Wrong clamp limit fails closed.
            let mut wrong_limit = valid.clone();
            wrong_limit["swiglu_limit"] = json!(10.0);
            assert!(
                validate_fitq2_routed_manifest(
                    &wrong_limit,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err()
            );

            // A decode capacity has no INT8 prefill program, and `auto` names none here.
            let mut a8_manifest = valid.clone();
            a8_manifest["activations"] = json!("a8");
            assert!(
                validate_fitq2_routed_manifest(
                    &a8_manifest,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err()
            );

            // Mismatched geometry or tiers fails closed.
            let mut wrong_hidden = valid.clone();
            wrong_hidden["hidden"] = json!(cfg.moe.expert_latent_dim + 128);
            assert!(
                validate_fitq2_routed_manifest(
                    &wrong_hidden,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err()
            );
            assert!(
                validate_fitq2_routed_manifest(
                    &valid,
                    cfg,
                    SlotClass::X.menu(),
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err()
            );

            // #1042 / #3792 IMPORTANT 5: `row_addresses: true` (segments) claiming Option-C,
            // non-BF16 `input_format`, and wrong SM120/SM121 compute/output_dtype fail closed.
            let mut seg_manifest = valid.clone();
            seg_manifest["row_addresses"] = json!(true);
            assert!(
                validate_fitq2_routed_manifest(
                    &seg_manifest,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err(),
                "row_addresses=true claiming option_c_input_major must fail closed"
            );
            let mut wire_manifest = valid.clone();
            wire_manifest["input_format"] = json!("e4m3_k32");
            assert!(
                validate_fitq2_routed_manifest(
                    &wire_manifest,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err(),
                "e4m3_k32 wire input_format must fail closed"
            );
            let mut bad_compute = valid.clone();
            bad_compute["compute"] = json!([9, 0]);
            assert!(
                validate_fitq2_routed_manifest(
                    &bad_compute,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err(),
                "non-SM120/SM121 compute must fail closed"
            );
            let mut mismatched_rtx_out = valid.clone();
            mismatched_rtx_out["output_dtype"] = json!("bf16");
            assert!(
                validate_fitq2_routed_manifest(
                    &mismatched_rtx_out,
                    cfg,
                    tiers,
                    Some(A8Block::Default),
                    fitq_prefill::Request::Auto,
                )
                .is_err(),
                "SM120 compute with bf16 output_dtype must fail closed"
            );
        }
    }

    /// Expert paging mounts and runs partial layers with the resolved programs: INT8 decode by default, 16 bits when
    /// asked, and INT8 prefill. C6 decode has no NemoChonk program. A prefill wave splits exactly by the experts the
    /// card shall compute, which may change at a step boundary (#1645).
    #[test]
    fn partial_fitq2_layers_run_the_resolved_programs_and_split_prefill_on_request() -> Result<()> {
        // The expert geometry belongs to the process, so the test runs in its own.
        const CHILD: &str = "CUTEAFD_NEMOCHONK_PARTIAL_PROGRAMS_CHILD";
        const RAN: &str = "partial layers ran INT8 and 16-bit decode and split prefill";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "families::nemochonk::experts::tests::partial_fitq2_layers_run_the_resolved_programs_and_split_prefill_on_request", "--nocapture"])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN),
                "child failed: {}\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }
        use crate::shared::experts::rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs};
        use crate::shared::memory::device::Stream;
        use crate::shared::spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange};
        use cuteafd_core::expert_cache::{ExpertSwapBoundary, StartupFillPlan};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::{startup_fill_specs, Fitq2Catalog},
            placement::families::nemochonk as recipe,
            plan::families::nemochonk::tests::{
                nano_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::{
            formats::fitq2::{plan_partial_routed_layer_staging, rank_arena_layout},
            placement::expert_cache::{
                extract_online_expert_codes, Fitq2OnlineCacheAdmission, Fitq2SplitWorkSizing, OnlinePullPlanSizing,
            },
            plan::checkpoint::{CheckpointView, CoreView},
        };
        use serde_json::json;
        use sha2::{Digest, Sha256};
        use std::collections::BTreeSet;

        const DECODE_ROWS: usize = 64;
        // Enough rows for an INT8 prefill program and for a request that the NIC reads from the card.
        const ROWS: usize = 1024;
        let fixture = Fixture::build_for_tests()?;
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts::default(),
            &sha,
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Fitq2Catalog::open(&cfg, &view, 1)?;
        let geometry = recipe::geometry(&cfg);
        cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("geometry set"))?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 4 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let (topk, total) = (cfg.moe.num_experts_per_tok, cfg.moe.num_experts);
        let quant_name = cuteafd_ffi::nemochonk::NemoChonkRouterDescriptor::expert_input_quant_name_for_width(
            cfg.moe.expert_latent_dim, false,
        )?;
        let latent_dim = cfg.moe.expert_latent_dim;
        let entries = [
            json!({
                "name": quant_name,
                "pointers": NemoChonkExpertInputQuant::expected_pointers(false).iter().map(|name| json!({"name": name})).collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "capacity_rows": 4096,
                "geometry": {"hidden": latent_dim, "row_bytes": latent_dim + latent_dim / 32, "expected_m": 80, "amax_floor": 0.0},
                "scratch": [],
            }),
            reply_reduce_manifest_entry(ROWS),
        ];
        fixture.register_programs(&library, &entries)?;
        fixture.accept_program_launches(&library)?;
        let bound = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        let quant = NemoChonkExpertInputQuant::bind(&bound, latent_dim, false)?;
        let reduce = bind_reply_reduce(&bound)?;
        let order = ExpertTileOrder::InputMajor;
        let sublayer = cfg.blocks[cfg.moe_blocks()[0]].mixer_sublayer;
        let residents: Vec<usize> = (0..4).collect();
        let staging = plan_partial_routed_layer_staging(
            &view, &format!("layers.{sublayer}"), 1, 0, false, false, order, &residents,
        )?;
        assert!(staging.is_partial_residency() && !staging.gated);
        let cache = Fitq2PartialCacheAdmission {
            plan: StartupFillPlan {
                boundary: ExpertSwapBoundary::Static,
                pinned_layer_count: 0,
                cached_remote_layer_count: 1,
                cached_expert_count: residents.len(),
                fill_order: vec![sublayer],
                layers: Vec::new(),
                planar_pools: Default::default(),
                ledger: Default::default(),
            },
            arena_layout: rank_arena_layout(0, "fitq2", &[&staging])?,
            card1: None,
            spark_pool_mode: cuteafd_core::expert_cache::SparkPoolMode::Complete,
            rtx_layers: vec![(sublayer, staging)],
            partial_layer_ids: vec![sublayer],
            workspace_rows: ROWS,
            card_workspace: [0; 2],
            card_scratch: Vec::new(),
            split: Fitq2SplitWorkSizing::compute(
                DECODE_ROWS, cfg.moe.expert_latent_dim, cfg.moe.num_experts_per_tok, cfg.moe.num_experts, 1,
            )?,
            online: None,
            saved_use: None,
            reference_off_onboard_layers: 0,
            reference_off_arena_bytes: 0,
        };
        let int8 = fitq_prefill::Policy::Int8;
        // INT8 last: its online case ends with a card that runs its work late, for the rest of the process.
        for (programs, export) in [
            (RoutedPrograms::from(fitq_prefill::Policy::Exact), "m80"),
            (RoutedPrograms { prefill: int8, decode: int8, c6_decode: false }, "m64-a8-decode"),
        ] {
            let package = tempfile::tempdir_in(fixture.directory())?;
            let root = package.path().join("rtx-tp1");
            write_slot_programs(&root, geometry, 1, catalog.routed.class, order, programs, false, ROWS)?;
            let directories: Vec<_> = programs
                .capacities(cuteafd_core::Exl3RowPolicy::for_geometry(geometry), ROWS)?
                .into_iter()
                .map(|capacity| root.join(programs.export(capacity)))
                .collect();
            assert!(directories.iter().any(|d| d.ends_with(export)), "{export}: {directories:?}");
            let prefill_export = directories.last().unwrap().file_name().unwrap().to_owned();
            let modules = install_cpu_slot_modules(&directories, geometry, 1, catalog.routed.class, 4)?;
            let mut workspace = RoutedExperts::plan_trunk_fitq2_workspace(
                &root, geometry, 1, ROWS, programs, order,
            )?;
            let mut experts = RoutedExperts::load_trunk_fitq2_partial(
                device, &cfg, &catalog, &view, &root, &cache, workspace, 1 << 30, None,
            )?;
            let latent = Allocation::new(device, ROWS * cfg.moe.expert_latent_dim * 2, Tag::workspace("test"))?;
            let out = Allocation::new(device, ROWS * cfg.moe.expert_latent_dim * 2, Tag::workspace("test"))?;
            let ids = Allocation::new(device, ROWS * cfg.moe.num_experts_per_tok * 4, Tag::workspace("test"))?;
            let weights = Allocation::new(device, ROWS * cfg.moe.num_experts_per_tok * 4, Tag::workspace("test"))?;
            let routes = (0..(ROWS * topk) as u32).map(|n| n % total as u32).collect::<Vec<_>>();
            library.copy_h2d(ids.buffer, &routes.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>())?;
            library.copy_h2d(weights.buffer, &0.125f32.to_le_bytes().repeat(routes.len()))?;
            let stream = Stream::new(device)?;
            // SAFETY: live device buffers for `ROWS` rows on an idle stream.
            device.run(|| unsafe {
                experts.enqueue_routed(UsagePhase::Decode, sublayer, DECODE_ROWS, latent.buffer, ids.buffer,
                    weights.buffer, out.buffer, stream.raw)
            })?;
            stream.drain()?;
            assert_eq!(modules.len(), directories.len());
            let launches = || -> Result<Vec<PathBuf>> {
                let mut launched = Vec::new();
                for (module, directory) in modules.iter().zip(&directories) {
                    if !Fixture::take_exl3_launches(module)?.is_empty() {
                        launched.push(directory.clone());
                    }
                }
                Ok(launched)
            };
            let launched = launches()?;
            assert!(launched.len() == 1 && launched[0].ends_with(export), "{export}: launched {launched:?}");
            if programs.prefill == int8 {
                assert!(prefill_export.to_string_lossy().ends_with("-a8"), "{prefill_export:?}");
                assert!(directories.iter().any(|d| d.ends_with(&prefill_export)), "{directories:?}");
                // This start did not admit split prefill.
                // SAFETY: as above.
                let refused = device.run(|| unsafe {
                    experts.enqueue_routed(UsagePhase::Prefill, sublayer, ROWS, latent.buffer, ids.buffer,
                        weights.buffer, out.buffer, stream.raw)
                });
                stream.drain()?;
                let launched = launches()?;
                assert!(launched.is_empty(), "INT8 prefill of a partial layer launched {launched:?}");
                let refused = refused.expect_err("INT8 prefill of a partial layer").to_string();
                assert!(refused.contains("FITQ WS A8 prefill cannot launch on partial-residency layer"), "{refused}");
            }
            drop(experts);
            if programs.prefill == int8 {
                // No other test of this crate sends masked waves, so the process-wide counters are this test's alone.
                let decode_hits = || crate::shared::experts::cache::route_observer::CACHE_STATS.snapshot();
                let before = decode_hits();
                let mut decode_waves = 0;
                // `direct`: the NIC reads the rows from the card; without it they are copied to the host first.
                for (split, online, direct) in [(false, false, true), (true, false, true), (true, false, false), (true, true, true)] {
                    let label = format!("split={split} online={online} direct={direct}");
                    let mut cache = cache.clone();
                    if split {
                        cache.split = cache.split.with_prefill(ROWS, 2, cfg.moe.expert_latent_dim, topk, 1)?;
                        cache.rtx_layers[0].1.layer_wide.as_mut().unwrap().split_prefill = true;
                    }
                    if online {
                        let specs = startup_fill_specs(&cfg, &view, &Default::default(), 1, 0)?;
                        cache.online = Some(Fitq2OnlineCacheAdmission {
                            sizing: OnlinePullPlanSizing::compute(
                                &view, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim, total, false, 2, 1,
                            )?
                            .with_prefill_bitsets(total, 1)?,
                            expert_codes: extract_online_expert_codes(&specs, &[sublayer]),
                            start: Default::default(),
                        });
                    }
                    let trunk = RoutedExperts::load_trunk_fitq2_partial(
                        device, &cfg, &catalog, &view, &root, &cache, workspace, 1 << 30, None,
                    )?;
                    let usage = tempfile::tempdir()?;
                    let found = || cuteafd_loader_placement::placement::saved_use::SavedUse::for_test(usage.path(), "org/model", &[sublayer], total);
                    cache.saved_use = Some(Arc::new(found()));
                    let partial = PartialExpertCache::new(
                        &library, device, &cfg, DECODE_ROWS, &cache, &[],
                        |sublayer| trunk.exl3_fitq2_swap_target(sublayer),
                        vec![Box::new(trunk.exl3_immutable_weights()?)],
                    )?;
                    assert_eq!(partial.has_online(), online, "{label}");
                    let row_bytes = cfg.moe.expert_latent_dim * 2;
                    let slot_bytes = (ROWS * row_bytes).next_multiple_of(64 << 10);
                    let wire = Allocation::aligned_64k(device, 2 * slot_bytes, Tag::workspace("test"))?;
                    let wire_region = wire.buffer;
                    // SAFETY: `SparkExperts` drops the exchange before `wire`.
                    let planes = unsafe { build_request_planes(wire.buffer, wire.backing_buffer(), slot_bytes, 2)? };
                    let observer = partial.observer().filter(|_| !online);
                    assert_eq!(observer.as_ref().map(|observer| observer.is_timed()), (!online).then_some(false), "{label}");
                    let mock = MockExchange::new_observed(
                        &library, 0, 2, ROWS, row_bytes, topk, row_bytes, true, direct, Some(reduce.clone()), observer,
                    )?;
                    let spark = SparkExperts::over(
                        Wire::Mock(mock), &library, &cfg, SparkIngress::Bf16, 1, DECODE_ROWS, ROWS, ROWS, planes, Some(wire),
                    )?;
                    let mut experts =
                        RoutedExperts { partial: Some(partial), trunk: Some(trunk), spark: Some(spark), mtp: None };
                    assert_eq!(experts.splits_prefill(), split, "{label}");

                    // Sends both unit slots, with different rows, routes and gate weights, before it lands either, and
                    // checks for each who computes what, from where and to where.
                    let wave_of = |experts: &mut RoutedExperts<'_>, routes: [&[u32]; 2], card: &BTreeSet<usize>, label: &str| -> Result<()> {
                        assert_ne!(routes[0], routes[1], "{label}");
                        let gates = |slot: usize| (0..ROWS * topk).map(|n| (1 + slot + 2 * (n % 8)) as f32 / 16.0).collect::<Vec<_>>();
                        let mut waves = Vec::new();
                        for (slot, routes) in routes.into_iter().enumerate() {
                            let label = format!("{label}, slot {slot}");
                            library.copy_h2d(latent.buffer, &vec![slot as u8 + 1; ROWS * row_bytes])?;
                            library.copy_h2d(ids.buffer, &routes.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>())?;
                            library.copy_h2d(weights.buffer, &gates(slot).iter().flat_map(|gate| gate.to_le_bytes()).collect::<Vec<_>>())?;
                            if let Some(split) = &experts.partial.as_ref().unwrap().prefill {
                                let hot = split_plane(split, 0, "prefill_hot");
                                library.copy_h2d(hot, &vec![0xEE; hot.bytes])?;
                            }
                            // SAFETY: live device buffers for `ROWS` rows on a stream without waits.
                            waves.push(device.run(|| unsafe {
                                experts.send_spark_prefill(&quant, 1, sublayer, slot, ROWS, latent.buffer,
                                    (ids.buffer, weights.buffer), out.buffer, None, stream.raw, &mut || {})
                            })?);
                            let launched = modules.iter().zip(&directories)
                                .map(|(module, directory)| (directory, Fixture::take_exl3_launches(module).unwrap()))
                                .filter(|(_, launches)| !launches.is_empty())
                                .collect::<Vec<_>>();
                            if card.is_empty() {
                                assert!(launched.is_empty() && waves[slot].hot.is_none(), "{label}: {launched:?}");
                                continue;
                            }
                            assert!(launched.len() == 1 && launched[0].0.ends_with(&prefill_export), "{label}: {launched:?}");
                            let split = experts.partial.as_ref().unwrap().prefill.as_ref().unwrap();
                            // The programs read the card's routes, never the full ones.
                            let reads = |ptr: *mut c_void| launched[0].1.iter().any(|l| l.ptrs.contains(&(ptr as usize)));
                            assert!(reads(split_plane(split, 0, "prefill_rtx_ids").ptr) && !reads(ids.buffer.ptr), "{label}: {launched:?}");
                            assert!(reads(latent.buffer.ptr) && reads(weights.buffer.ptr), "{label}: {launched:?}");
                            // The card's sum goes to this slot's result, and no other slot's.
                            for other in 0..2 {
                                let mut sum = vec![0u8; ROWS * row_bytes];
                                library.copy_d2h_quiescent(&mut sum, split.hot(0, other, ROWS)?)?;
                                assert!(sum.iter().all(|&byte| (byte != 0xEE) == (other == slot)), "{label}: result {other}");
                            }
                            let mut card_ids = vec![0u8; routes.len() * 4];
                            library.copy_d2h_quiescent(&mut card_ids, row_view(split_plane(split, 0, "prefill_rtx_ids"), 0, routes.len(), 4)?)?;
                            for (id, sent) in card_ids.chunks_exact(4).zip(routes) {
                                let id = i32::from_le_bytes(id.try_into().unwrap());
                                assert_eq!(id, if card.contains(&(*sent as usize)) { *sent as i32 } else { -1 }, "{label}");
                            }
                        }
                        let Wire::Mock(mock) = &experts.spark.as_ref().unwrap().link else { unreachable!() };
                        mock.wait_landed(&waves[1].ticket)?;
                        let sent = mock.take_captured();
                        assert_eq!(sent.len(), 2, "{label}");
                        for (slot, (sent, routes)) in sent.iter().zip(routes).enumerate() {
                            let label = format!("{label}, slot {slot}");
                            assert_eq!((sent.header.layer_id as usize, sent.header.row_count as usize), (sublayer, ROWS), "{label}");
                            assert!(sent.rows.iter().all(|row| row.source_kind == ExpertV2SourceKind::Prefill), "{label}");
                            // The NIC reads the rows from the slot's own part of the card's request planes, or they go out
                            // with the request. Both waves are still out, so each part must hold its own rows.
                            let rows = match sent.device_payload {
                                Some(payload) => {
                                    assert_eq!(
                                        (payload.plane(), payload.plane_bytes(), payload.offset(), payload.bytes()),
                                        (wire_region.ptr as u64, wire_region.bytes, slot * slot_bytes, ROWS * row_bytes),
                                        "{label}"
                                    );
                                    let mut rows = vec![0u8; payload.bytes()];
                                    library.copy_d2h_quiescent(&mut rows, super::view(wire_region, payload.offset(), payload.bytes())?)?;
                                    rows
                                }
                                None => sent.hidden_payload.clone(),
                            };
                            assert_eq!(sent.device_payload.is_some(), direct, "{label}");
                            assert!(rows == vec![slot as u8 + 1; ROWS * row_bytes], "{label}: other rows");
                            assert_eq!(sent.routes.iter().map(|sent| sent.expert_id).collect::<Vec<_>>(), routes, "{label}");
                            assert_eq!(sent.routes.iter().map(|sent| sent.gate_weight).collect::<Vec<_>>(), gates(slot), "{label}");
                            assert!(sent.routes.iter().enumerate().all(|(n, sent)| sent.row_index as usize == n / topk), "{label}");
                            let masks = (!card.is_empty()).then(|| routes.chunks(topk).map(|row| {
                                row.iter().enumerate().filter(|(_, id)| !card.contains(&(**id as usize)))
                                    .fold(0u32, |mask, (k, _)| mask | 1 << k)
                            }).collect::<Vec<_>>());
                            assert_eq!(sent.route_masks, masks, "{label}");
                        }
                        assert_ne!(sent[0].header.request_id, sent[1].header.request_id, "{label}");
                        if routes.iter().any(|routes| routes.iter().any(|&id| card.contains(&(id as usize)))) {
                            assert_ne!(sent[0].route_masks, sent[1].route_masks, "{label}: the routes do not tell the slots apart");
                        }
                        // Where the Sparks' sums land: one range per wave.
                        let landing = sent.iter().map(|sent| sent.landing.as_ref().unwrap()[0]).collect::<Vec<_>>();
                        assert!(landing.iter().all(|l| l.bytes == ROWS * row_bytes), "{label}: {landing:?}");
                        assert!(landing[0].offset.abs_diff(landing[1].offset) >= ROWS * row_bytes, "{label}: {landing:?}");
                        if !card.is_empty() {
                            let hot = waves.iter().map(|w| w.hot.unwrap()).collect::<Vec<_>>();
                            assert!(hot.iter().all(|h| h.bytes == ROWS * row_bytes), "{label}");
                            assert!(hot[1].ptr as usize >= hot[0].ptr as usize + hot[0].bytes, "{label}: slots overlap");
                        }
                        let intake = mock.intake().ptr as usize;
                        for (wave, landing) in waves.into_iter().zip(landing) {
                            let hot = wave.hot.map_or(0, |hot| hot.ptr as usize);
                            fixture.record_program_launches(&library)?;
                            // SAFETY: as above.
                            device.run(|| unsafe { experts.land_spark(wave, out.buffer, stream.raw) })?;
                            // `expert_reply_reduce` adds the slot's own card result to the sum that landed for this wave.
                            let reduced = fixture.program_launches(&library)?;
                            assert_eq!(
                                reduced.iter().map(|l| (l.index, l.ptrs[0], l.ptrs[8], l.ptrs[9])).collect::<Vec<_>>(),
                                [(1, intake + landing.offset, hot, out.buffer.ptr as usize)], "{label}"
                            );
                        }
                        stream.drain()
                    };
                    let reversed = routes.iter().rev().copied().collect::<Vec<_>>();
                    let wave = |experts: &mut RoutedExperts<'_>, card: &BTreeSet<usize>, label: &str| wave_of(experts, [&routes, &reversed], card, label);
                    // SAFETY: the stream drains before anything the step touches is dropped.
                    let step = |experts: &mut RoutedExperts<'_>| device.run(|| unsafe {
                        let step = experts.begin_online_expert_step(stream.raw)?;
                        assert_eq!(step.is_some(), online);
                        experts.end_online_expert_step(step, stream.raw)
                    });
                    let bits = |set: &BTreeSet<usize>| {
                        let mut words = vec![0u64; total.div_ceil(64)];
                        set.iter().for_each(|&e| words[e / 64] |= 1 << (e % 64));
                        words
                    };

                    step(&mut experts)?;
                    if !split {
                        wave(&mut experts, &BTreeSet::new(), &label)?;
                        assert!(experts.partial.as_mut().unwrap().set_prefill_on_card(sublayer, &bits(&BTreeSet::new())).is_err());
                        continue;
                    }
                    // The online driver keeps slots free for swaps, so it starts with fewer residents.
                    let held: BTreeSet<usize> = match &experts.partial.as_ref().unwrap().online {
                        Some(driver) => driver.resident_experts(sublayer).unwrap().into_iter().collect(),
                        None => residents.iter().copied().collect(),
                    };
                    assert!(held.contains(&1) && held.len() > 1, "{label}: {held:?}");
                    wave(&mut experts, &held, &label)?;
                    // The host does not read the routes, so a wave without a hit takes the same path: the Sparks compute
                    // every route, and the card's program gets only routes of -1, whose sum is zero.
                    let cold = (0..total as u32).filter(|id| !held.contains(&(*id as usize))).collect::<Vec<_>>();
                    assert!(cold.len() >= topk, "{label}");
                    let missed = [0, 1].map(|skip| (0..ROWS * topk).map(|n| cold[(n + skip) % cold.len()]).collect::<Vec<_>>());
                    wave_of(&mut experts, [&missed[0], &missed[1]], &held, &format!("{label}, no hit"))?;
                    let set = experts.partial.as_mut().unwrap().set_prefill_on_card(sublayer, &bits(&BTreeSet::from([1, total - 1])));
                    if !online {
                        assert!(set.unwrap_err().to_string().contains("fixed at startup"), "{label}");
                        // All the split prefill waves above leave no use behind, but one decode wave does (#1752).
                        let decoded = routes[..DECODE_ROWS * topk].iter().copied().collect::<BTreeSet<_>>();
                        library.copy_h2d(ids.buffer, &routes.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>())?;
                        // SAFETY: live device buffers of more than `DECODE_ROWS` rows on a stream without waits.
                        let wave = device.run(|| unsafe {
                            let (_, masks) = experts.split_partial_routes(&library, sublayer, DECODE_ROWS, ids.buffer, stream.raw)?;
                            experts.dispatch_spark_masked(&quant, 1, sublayer, DECODE_ROWS, ExpertV2SourceKind::Decode, latent.buffer,
                                (ids.buffer, weights.buffer), masks, out.buffer, stream.raw)
                        })?;
                        assert!(!wave.is_timed(), "{label}: the card writes notes for a fixed map");
                        let Wire::Mock(mock) = &experts.spark.as_ref().unwrap().link else { unreachable!() };
                        mock.wait_landed(&wave.ticket)?;
                        // SAFETY: as above.
                        device.run(|| unsafe { experts.land_spark(wave, out.buffer, stream.raw) })?;
                        stream.drain()?;
                        drop(experts);
                        let saved = found();
                        let (seen, uses) = saved.layer(sublayer).context("the fixed map left no use")?;
                        assert_eq!(seen.round(), 1.0, "{label}");
                        assert!(decoded.iter().any(|&e| held.contains(&(e as usize))) && decoded.iter().any(|&e| !held.contains(&(e as usize))), "{label}");
                        assert_eq!((0..total as u32).filter(|&e| uses[e as usize].round() == 1.0).collect::<BTreeSet<_>>(), decoded, "{label}");
                        decode_waves += 1;
                        continue;
                    }
                    // A new set waits for the step boundary, and names only experts the card holds.
                    set?;
                    let map = experts.expert_map_state(true)?.unwrap();
                    assert_ne!(map.host, map.card, "{label}: the card still has the old set");
                    // A buffer that ends inside the prefill table, or inside the resident one, is refused before any read.
                    {
                        let partial = experts.partial.as_ref().unwrap();
                        let (driver, share) = (partial.online.as_ref().unwrap(), &partial.prefill.as_ref().unwrap().share);
                        let table = total.div_ceil(64) * 8;
                        for (bytes, share, fits) in
                            [(2 * table, Some(share), true), (2 * table - 1, Some(share), false), (table, None, true), (table - 1, None, false)]
                        {
                            let bitsets = Allocation::new(device, bytes, Tag::workspace("test"))?;
                            for card in [false, true] {
                                let state = driver.map_state(&bitsets, share, card);
                                assert_eq!(state.is_ok(), fits, "{label}: {bytes} B, card={card}");
                            }
                        }
                    }
                    wave(&mut experts, &held, &format!("{label}, before the boundary"))?;
                    step(&mut experts)?;
                    wave(&mut experts, &BTreeSet::from([1]), &format!("{label}, one expert"))?;
                    let after = experts.expert_map_state(true)?.unwrap();
                    assert_eq!((&after.host, &after.card, after.steps), (&map.host, &map.host, map.steps + 1), "{label}");
                    experts.partial.as_mut().unwrap().set_prefill_on_card(sublayer, &bits(&BTreeSet::new()))?;
                    step(&mut experts)?;
                    wave(&mut experts, &BTreeSet::new(), &format!("{label}, no expert"))?;

                    // A prefill call that fails with a split wave under way ends its step: more failures than there are
                    // step events, and the map is free again.
                    let in_use = |experts: &mut RoutedExperts<'_>| -> Result<bool> {
                        Boundary::Tick.run(experts.online_mut())?;
                        Ok(experts.partial.as_ref().unwrap().online.as_ref().unwrap().is_map_in_use())
                    };
                    experts.partial.as_mut().unwrap().set_prefill_on_card(sublayer, &bits(&held))?;
                    for round in 0..=cuteafd_core::expert_cache::ONLINE_STEP_EVENT_RING {
                        let mut sent = None;
                        // SAFETY: as above.
                        let failed = unsafe {
                            in_online_expert_step(&mut experts, |experts| experts, device, stream.raw, |experts| {
                                let online = experts.partial.as_ref().unwrap().online.as_ref().unwrap();
                                assert!(online.is_map_in_use(), "round {round}");
                                sent = Some(device.run(|| experts.send_spark_prefill(&quant, 1, sublayer, 0, ROWS, latent.buffer,
                                    (ids.buffer, weights.buffer), out.buffer, None, stream.raw, &mut || {}))?);
                                bail!("halfway")
                            })
                        };
                        assert_eq!(failed.unwrap_err().to_string(), "halfway", "round {round}");
                        let wave = sent.unwrap();
                        assert!(wave.hot.is_some());
                        let Wire::Mock(mock) = &experts.spark.as_ref().unwrap().link else { unreachable!() };
                        mock.wait_landed(&wave.ticket)?;
                        mock.take_captured();
                        // SAFETY: as above.
                        device.run(|| unsafe { experts.land_spark(wave, out.buffer, stream.raw) })?;
                        stream.drain()?;
                        assert!(!in_use(&mut experts)?, "round {round}: the failed step still holds the map");
                    }
                    launches()?;
                    experts.partial.as_mut().unwrap().set_prefill_on_card(sublayer, &bits(&BTreeSet::from([1])))?;
                    step(&mut experts)?;
                    wave(&mut experts, &BTreeSet::from([1]), &format!("{label}, after failures"))?;

                    // The tables of the last step are still on their way to the card: reading the card waits for them.
                    fixture.queued_experts(&library)?;
                    experts.partial.as_mut().unwrap().set_prefill_on_card(sublayer, &bits(&held))?;
                    step(&mut experts)?;
                    let state = experts.expert_map_state(true)?.unwrap();
                    assert_eq!(state.host, state.card, "{label}: read before the copies ended");
                }
                let waves = |stats: serde_json::Value| stats["waves"].as_u64().unwrap_or(0);
                assert_eq!(waves(decode_hits()), waves(before) + decode_waves, "split prefill waves count in decode's hit rate");
            }

            workspace.policy.c6_decode = true;
            let refused = RoutedExperts::load_trunk_fitq2_partial(
                device, &cfg, &catalog, &view, &root, &cache, workspace, 1 << 30, None,
            )
            .err()
            .expect("C6 decode on partial layers");
            assert!(refused.to_string().contains("no C6 decode program"), "{refused:#}");
        }
        println!("{RAN}");
        Ok(())
    }

    /// A ragged package under expert paging (#1646): a whole or paged compact layer runs the ragged INT8 program,
    /// a full-width layer cached expert by expert the uniform one. The ragged programs are needed only with such a layer.
    #[test]
    fn ragged_and_uniform_layers_run_their_own_int8_programs() -> Result<()> {
        // The expert geometry belongs to the process, so the test runs in its own.
        const CHILD: &str = "CUTEAFD_NEMOCHONK_RAGGED_PAGING_CHILD";
        const RAN: &str = "ragged and uniform layers ran their own programs";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "families::nemochonk::experts::tests::ragged_and_uniform_layers_run_their_own_int8_programs", "--nocapture"])
                .env(CHILD, "1")
                .output()?;
            let [out, err] = [&output.stdout, &output.stderr].map(|bytes| String::from_utf8_lossy(bytes));
            ensure!(output.status.success() && out.contains(RAN), "child failed: {}\n{out}\n{err}", output.status);
            return Ok(());
        }
        use crate::shared::experts::rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_ragged_siblings, write_slot_programs};
        use crate::shared::memory::device::Stream;
        use cuteafd_core::expert_cache::{ExpertSwapBoundary, StartupFillPlan};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::Fitq2Catalog, placement::families::nemochonk as recipe,
            plan::families::nemochonk::tests::{nano_params_json, write_real_package_ragged_nemochonk_snapshot},
        };
        use cuteafd_loader_placement::{
            formats::fitq2::{plan_partial_routed_layer_staging, plan_routed_layer_staging, rank_arena_layout, RoutedLayerStaging},
            placement::{expert_cache::Fitq2SplitWorkSizing, OnboardSetting},
            plan::checkpoint::{CheckpointView, CoreView},
        };
        use crate::families::nemochonk::{options, startup};
        use clap::Parser;

        #[derive(Parser)]
        struct Cli {
            #[command(flatten)]
            args: options::Args,
        }
        const DECODE_ROWS: usize = 64;
        const ROWS: usize = 1024;
        let fixture = Fixture::build_for_tests()?;
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let params = nano_params_json();
        let first = std::cell::Cell::new(usize::MAX);
        let cfg = write_real_package_ragged_nemochonk_snapshot(dir.path(), &params, &|sub, e, full| {
            // The first routed layer is written first; it alone is compact.
            let Some(sub) = sub else { return full };
            first.set(first.get().min(sub));
            if sub == first.get() { full / 2 + e % 3 } else { full - usize::from(e % 2 == 1) }
        }, false, false, false, &|_| {});
        // The writer leaves the shards empty, and the loader refuses row scales of zero.
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.path().join("fitq_manifest.json"))?)?;
        for (number, shard) in manifest["meta"]["shards"].as_array().context("shards")?.iter().enumerate() {
            use std::os::unix::fs::FileExt;
            let shard = std::fs::File::options().read(true).write(true).open(dir.path().join(shard["file"].as_str().unwrap()))?;
            let mut length = [0u8; 8];
            shard.read_exact_at(&mut length, 0)?;
            let mut header = vec![0u8; u64::from_le_bytes(length) as usize];
            shard.read_exact_at(&mut header, 8)?;
            let (start, header) = (8 + header.len() as u64, serde_json::from_slice::<serde_json::Value>(&header)?);
            for record in manifest["tensors"].as_object().context("tensors")?.values() {
                let Some(part) = record["parts"]["s_row"].as_str().filter(|_| record["shard"] == number) else { continue };
                let [from, to] = [0, 1].map(|n| header[part]["data_offsets"][n].as_u64().unwrap());
                shard.write_all_at(&0.5f32.to_le_bytes().repeat((to - from) as usize / 4), start + from)?;
            }
        }
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Fitq2Catalog::open(&cfg, &view, 1)?;
        let [compact, full] = [0, 1].map(|n| cfg.blocks[cfg.moe_blocks()[n]].mixer_sublayer);
        assert!(catalog.sublayer_is_ragged(compact) && !catalog.sublayer_is_ragged(full));
        assert_eq!(catalog.trunk_ragged_modes(&cfg, cfg.moe_blocks().len()), [false, true]);
        let geometry = recipe::geometry(&cfg);
        cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("geometry set"))?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 8 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        let order = ExpertTileOrder::InputMajor;
        let residents = [0usize, 1, 5];
        let partial = plan_partial_routed_layer_staging(&view, &format!("layers.{full}"), 1, 0, false, false, order, &residents)?;
        let whole = plan_routed_layer_staging(&view, &format!("layers.{compact}"), 1, 0, false, false, order)?;
        assert!(partial.is_partial_residency() && !partial.is_ragged() && whole.is_ragged());
        let paged = plan_partial_routed_layer_staging(&view, &format!("layers.{compact}"), 1, 0, false, false, order, &residents)?;
        assert!(paged.is_partial_residency() && paged.is_ragged());
        let admitted = |compact_plan: Option<&RoutedLayerStaging>| -> Result<Fitq2PartialCacheAdmission> {
            let mut layers = vec![(full, partial.clone())];
            if let Some(plan) = compact_plan { layers.insert(0, (compact, plan.clone())); }
            let partial_layer_ids: Vec<_> = layers.iter().filter(|(_, plan)| plan.is_partial_residency()).map(|&(id, _)| id).collect();
            Ok(Fitq2PartialCacheAdmission {
                plan: StartupFillPlan {
                    boundary: ExpertSwapBoundary::Static,
                    pinned_layer_count: layers.len() - partial_layer_ids.len(),
                    cached_remote_layer_count: partial_layer_ids.len(),
                    cached_expert_count: residents.len() * partial_layer_ids.len(),
                    fill_order: partial_layer_ids.clone(),
                    layers: Vec::new(),
                    planar_pools: Default::default(),
                    ledger: Default::default(),
                },
                arena_layout: rank_arena_layout(0, "fitq2", &layers.iter().map(|(_, plan)| plan).collect::<Vec<_>>())?,
                card1: None,
                spark_pool_mode: cuteafd_core::expert_cache::SparkPoolMode::Complete,
                rtx_layers: layers,
                partial_layer_ids,
                workspace_rows: ROWS,
                card_workspace: [0; 2],
                card_scratch: Vec::new(),
                split: Fitq2SplitWorkSizing::compute(
                    DECODE_ROWS, cfg.moe.expert_latent_dim, cfg.moe.num_experts_per_tok, cfg.moe.num_experts, 1,
                )?,
                online: None,
                saved_use: None,
                reference_off_onboard_layers: 0,
                reference_off_arena_bytes: 0,
            })
        };
        let int8 = fitq_prefill::Policy::Int8;
        let programs = RoutedPrograms { prefill: int8, decode: int8, c6_decode: false };
        let package = tempfile::tempdir_in(fixture.directory())?;
        let suffix = cuteafd_loader_io::Exl3Codebook::FitqF32.package_suffix();
        let root = package.path().join(format!("nano{suffix}")).join("rtx-tp1");
        write_slot_programs(&root, geometry, 1, catalog.routed.class, order, programs, false, ROWS)?;
        let capacities = programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(geometry), ROWS)?;
        let load = |compact_plan: Option<&RoutedLayerStaging>, prefill_on_card: bool| -> Result<TrunkExperts<'_>> {
            let mut cache = admitted(compact_plan)?;
            for facts in cache.rtx_layers.iter_mut().filter_map(|(_, plan)| plan.layer_wide.as_mut()) {
                facts.split_prefill = prefill_on_card;
            }
            let sublayers: Vec<usize> = cache.rtx_layers.iter().map(|&(sublayer, _)| sublayer).collect();
            let entries = catalog.trunk_expert_packages(&cfg, &root, &sublayers);
            let workspace = RoutedExperts::plan_trunk_fitq2_packages_workspace(&entries, 1, ROWS, programs, order)?;
            RoutedExperts::load_trunk_fitq2_partial(device, &cfg, &catalog, &view, &root, &cache, workspace, 4 << 30, None)
        };

        // Without a compact layer on the card the uniform programs are enough; with one, its own must be there.
        let uniform: Vec<_> = capacities.iter().map(|&capacity| root.join(programs.export_for(capacity, false))).collect();
        let mut modules = install_cpu_slot_modules(&uniform, geometry, 1, catalog.routed.class, 4)?;
        drop(load(None, false)?);
        let error = load(Some(&whole), false).err().expect("a compact layer without ragged programs");
        assert!(format!("{error:#}").contains("-ragged"), "{error:#}");
        // The start checks and loads the programs before it knows which layers the card gets. Returns what it loaded.
        let start = |boundary: &str, sparks: usize, onboard: OnboardSetting| -> Result<Vec<std::path::PathBuf>> {
            let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0", "--exl3-prefill", "rtx:int8", "--exl3-decode", "rtx:int8",
                "--expert-swap-boundary", boundary])?.args;
            let resolved = options::resolve_for_checkpoint_view(&args, &cfg, &view, false, sparks, &catalog.routed_backend())?;
            let entries = startup::trunk_packages_at_start(&cfg, &catalog, &root, &resolved, sparks, onboard);
            let plan = startup::plan_fitq2_routed_startup_packages(&resolved, geometry, 1, Some(&entries), ROWS, None, false)?;
            let order = plan.trunk.context("trunk plan")?.0;
            let loaded = startup::preload_trunk_exl3(device, &root, Some((&entries, order)), 1, ROWS, geometry, &resolved)?;
            Ok(loaded.context("one card")?.iter().map(|module| module.directory().to_path_buf()).collect())
        };
        use OnboardSetting::{All, Auto, Layers};
        for boundary in ["static", "on"] {
            assert_eq!(start(boundary, 2, Layers(0))?, uniform, "{boundary}");
        }
        // Everywhere else the card may get a compact layer, so the start asks for its programs at once.
        let may_hold = [("static", 2, Auto), ("on", 2, Layers(1)), ("static", 2, All), ("off", 2, Auto), ("off", 0, Layers(0))];
        for (boundary, sparks, onboard) in may_hold {
            let error = start(boundary, sparks, onboard).expect_err("a start without ragged programs");
            assert!(format!("{error:#}").contains("-ragged"), "{boundary} {sparks} {onboard:?}: {error:#}");
        }
        let compact_only = catalog.trunk_expert_packages(&cfg, &root, &[compact]);
        assert_eq!(startup::packages_on_card(&compact_only, false).len(), 1, "nothing to page: the entry stays");

        write_ragged_siblings(&root, geometry, programs, ROWS)?;
        let ragged: Vec<_> = capacities.iter().map(|&capacity| root.join(programs.export_for(capacity, true))).collect();
        modules.extend(install_cpu_slot_modules(&ragged, geometry, 1, catalog.routed.class, 4)?);
        assert_eq!(start("static", 2, Layers(0))?, uniform);
        for (boundary, sparks, onboard) in may_hold {
            assert_eq!(start(boundary, sparks, onboard)?, [&uniform[..], &ragged[..]].concat(), "{boundary} {sparks} {onboard:?}");
        }
        let directories = [uniform, ragged].concat();
        let topk = cfg.moe.num_experts_per_tok;
        let plane = |bytes: usize| Allocation::new(device, bytes, Tag::workspace("test"));
        let (latent, out) = (plane(ROWS * cfg.moe.expert_latent_dim * 2)?, plane(ROWS * cfg.moe.expert_latent_dim * 2)?);
        let (ids, weights) = (plane(ROWS * topk * 4)?, plane(ROWS * topk * 4)?);
        library.copy_h2d(ids.buffer, &(0..(ROWS * topk) as u32).flat_map(|n| (n % 4).to_le_bytes()).collect::<Vec<_>>())?;
        library.copy_h2d(weights.buffer, &0.125f32.to_le_bytes().repeat(ROWS * topk))?;
        let stream = Stream::new(device)?;
        for (plan, prefill_on_card) in [(&whole, false), (&whole, true), (&paged, false), (&paged, true)] {
            let mut experts = load(Some(plan), prefill_on_card)?;
            for (sublayer, ragged) in [(compact, true), (full, false), (compact, true)] {
                for (phase, rows, int8) in [(UsagePhase::Decode, DECODE_ROWS, "m64-a8-decode"), (UsagePhase::Prefill, ROWS, "m1024-a8")] {
                    let label = format!("layer {sublayer}, {rows} rows, prefill_on_card={prefill_on_card}");
                    // SAFETY: live device buffers for `ROWS` rows on an idle stream.
                    let ran = device.run(|| unsafe {
                        experts.enqueue_routed(phase, sublayer, rows, latent.buffer, ids.buffer, weights.buffer, out.buffer, stream.raw)
                    });
                    stream.drain()?;
                    let mut launched = Vec::new();
                    for (module, directory) in modules.iter().zip(&directories) {
                        if !Fixture::take_exl3_launches(module)?.is_empty() {
                            launched.push(directory.file_name().unwrap().to_string_lossy().into_owned());
                        }
                    }
                    // A whole layer always prefills on the card, a paged one only when the start admitted it.
                    if matches!(phase, UsagePhase::Prefill) && (!ragged || plan.is_partial_residency()) && !prefill_on_card {
                        let refused = ran.expect_err(&label).to_string();
                        assert!(launched.is_empty() && refused.contains("cannot launch on partial-residency layer"), "{label}: {launched:?}, {refused}");
                        continue;
                    }
                    ran.with_context(|| label.clone())?;
                    assert_eq!(launched, [format!("{int8}{}", if ragged { "-ragged" } else { "" })], "{label}");
                }
            }
        }
        println!("{RAN}");
        Ok(())
    }

    #[test]
    fn fitq2_native_ungated_routed_streaming_host_and_device_arena_parity_and_double_staging_guard()
    -> Result<()> {
        use crate::shared::fitq2_staging::{Fitq2SourceReader, HostArenaSink};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::formats::{
            exl3_storage::{fitq_fixed_factor, FITQ_Q4K6, FITQ_Q_SROW_HEADER_BYTES},
            fitq2::{stage_fq6_tiles_into, unstage_fq6_tiles_into, FITQ2_FQ6_TILE_BYTES},
        };
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::{
                plan_mtp_routed_staging, plan_trunk_routed_staging, Fitq2Catalog,
            },
            plan::families::nemochonk::tests::{
                tiny_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::{
            formats::fitq2::ExpertTileOrder,
            plan::checkpoint::{CheckpointView, CoreView},
        };
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        // 1. Default NemoChonk ungated `fq2p5+fq3p5` (trunk + MTP, RTX world=1 & Spark world=2,
        //    both InputMajor and N64Major) + flat `fq6` + mixed `fq4+fq6` (double-staging guard!).
        for (label, routed_codes, worlds_and_orders) in [
            (
                "fq2p5+fq3p5",
                vec!["fq2p5", "fq3p5"],
                vec![
                    (1usize, 0usize, false, ExpertTileOrder::InputMajor),
                    (2, 0, true, ExpertTileOrder::InputMajor),
                    (2, 1, true, ExpertTileOrder::N64Major),
                ],
            ),
            (
                "flat-fq6",
                vec!["fq6"],
                vec![(1usize, 0usize, false, ExpertTileOrder::InputMajor)],
            ),
            (
                "mixed-fq4+fq6",
                vec!["fq4", "fq6"],
                vec![(2usize, 1usize, true, ExpertTileOrder::InputMajor)],
            ),
        ] {
            let dir = tempfile::tempdir_in(fixture.directory())?;
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(
                dir.path(),
                &tiny_params_json(),
                &Fitq2FixtureOpts {
                    routed_codes,
                    include_mtp: true,
                    mtp_routed_fitq2: true,
                    populate_payloads: true,
                    ..Default::default()
                },
                &sha,
            );
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = Fitq2Catalog::open(&cfg, &view, 1)?;

            for &(world, rank, spark, tile_order) in &worlds_and_orders {
                let trunk_plans = plan_trunk_routed_staging(
                    &cfg, &catalog, &view, world, rank, spark, tile_order,
                )?;
                assert_eq!(trunk_plans.len(), cfg.moe_blocks().len());
                let (&sublayer, layer_plan) = trunk_plans.iter().next().unwrap();
                assert!(!layer_plan.gated, "{label}: NemoChonk must be ungated");
                assert!(
                    !layer_plan
                        .arena_regions
                        .iter()
                        .any(|(n, _)| n == "gate_suh"),
                    "{label}: ungated NemoChonk must not allocate gate_suh"
                );

                // Stream into HostArenaSink + verify 100% coverage & bounded transient peak.
                let host_layout = layer_plan.arena_layout(format!("host/r{sublayer}"))?;
                let mut host_sink = HostArenaSink::new(host_layout);
                let host_stats = stage_fitq2_routed_layer_to_sink(
                    dir.path(),
                    layer_plan,
                    &mut host_sink,
                )?;
                host_sink.verify_complete()?;
                assert!(
                    host_stats.peak_transient_bytes as u64
                        <= layer_plan.transient_expert_staging_bytes,
                    "{label} w={world} r={rank}: transient {} > planned {}",
                    host_stats.peak_transient_bytes,
                    layer_plan.transient_expert_staging_bytes
                );

                // Stream straight into DeviceWeightArena via `#1061` `stage_routed_layer_to_device_arena`!
                let dev_arena = allocate_fitq2_routed_arena(
                    device,
                    layer_plan,
                    format!("dev/r{sublayer}"),
                    false,
                )?;
                let staged = stage_fitq2_routed_layer_into_arena(
                    device,
                    dir.path(),
                    &dev_arena,
                    layer_plan,
                )?;
                assert_eq!(staged.buffers.len(), layer_plan.arena_regions.len());
                assert!(
                    staged.stats.peak_transient_bytes as u64
                        <= layer_plan.transient_expert_staging_bytes
                );
                for (name, _) in &layer_plan.arena_regions {
                    let buf = staged.buffer(name)?;
                    let mut got = vec![0u8; buf.bytes];
                    library.copy_d2h_quiescent(&mut got, buf)?;
                    assert_eq!(
                        got.as_slice(),
                        host_sink.view_bytes(name)?,
                        "{label} w={world} r={rank}: device vs host mismatch on {name}"
                    );
                }

                // Verify Q-code 16-byte `s_row` headers and negative finite FP32 `s_row` preservation.
                for tier in &layer_plan.tiers {
                    let srow_name = format!("tier{}_w13_srow", tier.tier_index);
                    let bytes = host_sink.view_bytes(&srow_name)?;
                    if tier.srow_header_bytes > 0 {
                        assert_eq!(tier.srow_header_bytes, FITQ_Q_SROW_HEADER_BYTES);
                        let expected_factor = fitq_fixed_factor(tier.marker as usize).unwrap();
                        let got_factor = u32::from_le_bytes(
                            bytes[tier.srow_header_bytes - 4..tier.srow_header_bytes]
                                .try_into()
                                .unwrap(),
                        );
                        assert_eq!(got_factor, expected_factor, "{label}: wrong Q-tier fixed factor");
                    }
                    if tier.up_count > 0 {
                        let rows = &bytes[tier.srow_header_bytes..];
                        assert!(
                            rows.chunks_exact(4)
                                .any(|c| f32::from_le_bytes(c.try_into().unwrap()) < 0.0),
                            "{label}: expected negative finite FP32 s_row preserved in {srow_name}"
                        );
                    }
                }

                // Single-owner `fq6` double-staging guard on routed `fq6` tiers!
                if tile_order == ExpertTileOrder::InputMajor {
                    if let Some(fq6_proj) = layer_plan
                        .projections
                        .iter()
                        .find(|p| p.marker == FITQ_Q4K6 as u32)
                    {
                        let mut raw_reader = Fitq2SourceReader::new(dir.path());
                        let n_tiles_global = fq6_proj.global_shape[0] / 16;
                        let src_off = ((fq6_proj.k_tile_range.start * n_tiles_global
                            + fq6_proj.n_tile_range.start)
                            * FITQ2_FQ6_TILE_BYTES) as u64;
                        let mut raw_tile = [0u8; FITQ2_FQ6_TILE_BYTES];
                        raw_reader.read_exact_at(&fq6_proj.weights_part, src_off, &mut raw_tile)?;

                        let staged_buf = host_sink.view_bytes(&fq6_proj.tiles_buffer)?;
                        let got_tile = &staged_buf
                            [fq6_proj.tiles_offset..fq6_proj.tiles_offset + FITQ2_FQ6_TILE_BYTES];
                        let mut expected_tile = [0u8; FITQ2_FQ6_TILE_BYTES];
                        stage_fq6_tiles_into(&raw_tile, &mut expected_tile)?;
                        assert_eq!(got_tile, &expected_tile[..], "{label}: routed fq6 tile mismatch");
                        assert_ne!(got_tile, &raw_tile[..], "{label}: routed fq6 left planar");
                        let mut unstaged = [0u8; FITQ2_FQ6_TILE_BYTES];
                        unstage_fq6_tiles_into(got_tile, &mut unstaged)?;
                        assert_eq!(&unstaged[..], &raw_tile[..], "{label}: routed fq6 double-staged!");
                    }
                }
            }

            // MTP ungated FITQ 2.0 routed layer (`mtp_layers.0`) into Host & DeviceWeightArena!
            let mtp_plan = plan_mtp_routed_staging(&catalog, &view, ExpertTileOrder::InputMajor)?
                .expect("MTP FITQ 2.0 routed layer");
            let mut mtp_host = HostArenaSink::new(mtp_plan.arena_layout("host/mtp")?);
            let mtp_host_stats =
                stage_fitq2_routed_layer_to_sink(dir.path(), &mtp_plan, &mut mtp_host)?;
            mtp_host.verify_complete()?;
            assert!(
                mtp_host_stats.peak_transient_bytes as u64 <= mtp_plan.transient_expert_staging_bytes
            );
            let mtp_arena = allocate_fitq2_routed_arena(device, &mtp_plan, "dev/mtp", true)?;
            let mtp_staged =
                stage_fitq2_routed_layer_into_arena(device, dir.path(), &mtp_arena, &mtp_plan)?;
            for (name, _) in &mtp_plan.arena_regions {
                let buf = mtp_staged.buffer(name)?;
                let mut got = vec![0u8; buf.bytes];
                library.copy_d2h_quiescent(&mut got, buf)?;
                assert_eq!(
                    got.as_slice(),
                    mtp_host.view_bytes(name)?,
                    "{label}: MTP routed device vs host mismatch on {name}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_routed_residency_manifest_validation_and_single_rank_arena_mount_for_trunk_and_mtp()
    -> Result<()> {
        use crate::shared::experts::exl3::{
            execution::Exl3Execution,
            fitq2::{
                mount_fitq2_layers, rank_arena_layout, residency_for_fitq2_layer,
                spark_slice_for_fitq2, verify_fitq2_layer_identity,
            },
        };
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{
                fitq2::{
                    fitq2_layout_directory, plan_mtp_routed_staging, plan_trunk_routed_staging,
                    Fitq2Catalog,
                },
                weights::{routed_layers_fitq2, Packed},
            },
            placement::families::nemochonk as recipe,
            plan::families::nemochonk::tests::{
                flash_params_json, materialize_real_writer_fitq2_tiny, nano_params_json,
                write_fitq2_nemochonk_snapshot_with_sha,
                write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts,
                Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));

        // 1. Real Nano and Flash geometries: verify `residency_for_fitq2_layer`,
        //    `Exl3Execution::validate_fitq2_manifest`, `Exl3Execution::validate_planned_residencies`,
        //    `plan_trunk_fitq2_workspace` (TP1 & TP2), and `MtpExpertsBackend::plan_fitq2_workspace`
        //    across BOTH Option-C layouts (`InputMajor` & `N64Major`), plus fail-closed checks.
        for (label, params) in [("Nano", nano_params_json()), ("Flash", flash_params_json())] {
            let ckpt = tempfile::tempdir()?;
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(
                ckpt.path(),
                &params,
                &Fitq2FixtureOpts::default(),
                &sha,
            );
            let view = CheckpointView::select(ckpt.path(), CoreView::Original)?;
            let cat = Fitq2Catalog::open(&cfg, &view, 1)?;
            let geom = recipe::geometry(&cfg);
            let sublayers: Vec<usize> = cfg
                .moe_blocks()
                .iter()
                .map(|&b| cfg.blocks[b].mixer_sublayer)
                .collect();

            for (layout_tag, tile_order) in [
                ("option_c_input_major", ExpertTileOrder::InputMajor),
                ("option_c_n64_major", ExpertTileOrder::N64Major),
            ] {
                let bank = tempfile::tempdir()?;
                let manifest = write_synthetic_nemochonk_fitq2_program_bank(
                    bank.path(),
                    &cfg,
                    &cat,
                    &Fitq2BankFixtureOpts {
                        rtx_worlds: vec![1, 2],
                        spark_worlds: vec![2],
                        include_mtp: true,
                        routed_layout: Some(layout_tag),
                        ..Default::default()
                    },
                );
                let tiers = cat.routed_manifest.decoder_tiers();
                let other_order = match tile_order {
                    ExpertTileOrder::InputMajor => ExpertTileOrder::N64Major,
                    ExpertTileOrder::N64Major => ExpertTileOrder::InputMajor,
                };

                for tp in [1usize, 2usize] {
                    let pkg = fitq2_layout_directory(
                        &manifest,
                        None,
                        &cfg,
                        tiers,
                        &format!("rtx-tp{tp}"),
                    )?;
                    let ws = RoutedExperts::plan_trunk_fitq2_workspace(
                        &pkg,
                        geom,
                        tp,
                        1024,
                        fitq_prefill::Policy::Exact,
                        tile_order,
                    )?;
                    assert!(ws.requests.iter().all(|&bytes| bytes > 0), "{label} TP{tp} {layout_tag}");

                    // Wrong tile_order, wrong TP, or forced Int8 must fail closed.
                    assert!(
                        RoutedExperts::plan_trunk_fitq2_workspace(
                            &pkg,
                            geom,
                            tp,
                            1024,
                            fitq_prefill::Policy::Exact,
                            other_order,
                        )
                        .is_err(),
                        "{label} TP{tp}: mismatched Option-C order must fail closed"
                    );
                    assert!(
                        RoutedExperts::plan_trunk_fitq2_workspace(
                            &pkg,
                            geom,
                            3 - tp,
                            1024,
                            fitq_prefill::Policy::Exact,
                            tile_order,
                        )
                        .is_err(),
                        "{label} TP{tp}: mismatched TP must fail closed"
                    );
                    assert!(
                        RoutedExperts::plan_trunk_fitq2_workspace(
                            &pkg,
                            geom,
                            tp,
                            1024,
                            fitq_prefill::Policy::Int8,
                            tile_order,
                        )
                        .is_err(),
                        "{label} TP{tp}: forced Int8 on ungated NemoChonk must fail closed"
                    );

                    // Validate ungated trunk residencies (`V41Exl3Layer::Backbone`) against `m80` export.
                    let trunk_plans =
                        plan_trunk_routed_staging(&cfg, &cat, &view, tp, 0, false, tile_order)?;
                    assert!(
                        trunk_plans.values().all(|p| !p.spark),
                        "{label} TP{tp}: RTX trunk plans must propagate spark=false"
                    );
                    let sample_sub = sublayers[0];
                    let sample_res = residency_for_fitq2_layer(
                        V41Exl3Layer::Backbone(sample_sub),
                        &trunk_plans[&sample_sub],
                    )?;
                    assert!(
                        sample_res.projection_counts.iter().all(|c| c[0] == 0),
                        "{label} TP{tp}: ungated trunk must have gate_count == 0"
                    );
                    assert!(
                        sample_res.buffers.iter().all(|b| b.name != "gate_suh"),
                        "{label} TP{tp}: ungated trunk must omit gate_suh"
                    );
                    let m80_meta: serde_json::Value =
                        serde_json::from_slice(&std::fs::read(pkg.join("m80/v41_exl3.json"))?)?;
                    Exl3Execution::validate_fitq2_manifest(
                        &m80_meta, geom, 80, tp, 1, tile_order, [12, 0],
                    )?;
                    assert!(
                        Exl3Execution::validate_fitq2_manifest(
                            &m80_meta, geom, 80, tp, 1, tile_order, [12, 1],
                        )
                        .is_err(),
                        "{label} TP{tp}: RTX SM120 manifest must fail SM121 compute check"
                    );
                    let mut seg_m80 = m80_meta.clone();
                    seg_m80["row_addresses"] = serde_json::json!(true);
                    assert!(
                        Exl3Execution::validate_fitq2_manifest(
                            &seg_m80, geom, 80, tp, 1, tile_order, [12, 0],
                        )
                        .is_err(),
                        "{label} TP{tp}: row_addresses=true claiming Option-C must fail validate_fitq2_manifest"
                    );
                    Exl3Execution::validate_planned_residencies(
                        &pkg.join("m80"),
                        &[&sample_res],
                        geom,
                    )?;
                    // Spark slice succeeds for Backbone(sub).
                    let slice = spark_slice_for_fitq2(&sample_res)?;
                    assert_eq!(slice.layer, sample_sub as u32);
                    assert!(slice.projection_counts.iter().all(|c| c[0] == 0));

                    // Single rank-wide arena byte parity against `routed_layers_fitq2` AND
                    // non-circular hand-computed literal byte assertions for Nano TP1 / TP2
                    // (Review #3812 IMPORTANT: derived directly from codes, bits per expert,
                    // FP32 row scales + 16 B Q-tier headers, F16 signs, descriptors, and 256 B
                    // region-start alignment — NEVER circularly from `arena_regions`).
                    let inv_routed = routed_layers_fitq2(&cfg, &cat, &view, tp, 2)?;
                    let plan_refs: Vec<&_> = sublayers.iter().map(|s| &trunk_plans[s]).collect();
                    let arena = rank_arena_layout(0, "fitq2", &plan_refs)?;
                    let mut packed = Packed::default();
                    for l in &inv_routed {
                        packed.extend(if tp == 1 { l.whole } else { l.rtx[0] });
                    }
                    assert_eq!(
                        packed.bytes(),
                        arena.bytes() as u64,
                        "{label} TP{tp}: routed_layers_fitq2 must match rank_arena_layout byte-for-byte"
                    );
                    if label == "Nano" {
                        // Nano geometry: E=512 (256 experts fq2p5 @ 80 B/tile + 256 experts fq3p5 @ 112 B/tile,
                        // one row set per expert -> stride=512), hidden=768 (48 tiles), global_inter=4096 (256 tiles),
                        // ungated (2 projections: w1/up + w2/down; no gate_suh), 28 MoE layers.
                        // Descriptors: descriptor_map (3*512*4=6_144) + global_to_combined (512*4=2_048)
                        //            + dummy_scales (4 -> +252 B pad) + unit_scales (512*4=2_048) = 10_244 B.
                        // Row-scale headers: 4 tables (tier{0,1}_{w13,w2}_srow) * 16 B = 64 B.
                        // 256-byte region-start alignment padding inside 1 layer:
                        //   +252 B after dummy_scales (4 B) + 3 * 240 B after the first three srow tables
                        //   (each is 16 mod 256) = 972 B; inter-layer pad after final srow = 240 B.
                        const NANO_MOE_LAYERS: u64 = 28;
                        const NANO_DESCRIPTORS: u64 = 10_244;
                        const NANO_SROW_HEADERS: u64 = 64;
                        const NANO_LAYER_ALIGN_PAD: u64 = 972;
                        const NANO_INTER_LAYER_PAD: u64 = 240;

                        // TP1 (local_inter=4096 -> 48*256=12_288 tiles/proj):
                        //   tiles: 256*12_288*80*2 (fq2p5 w13+w2 = 503_316_480)
                        //        + 256*12_288*112*2 (fq3p5 w13+w2 = 704_643_072) = 1_207_959_552 B
                        //   srow:  2 * (256*4096*4 + 256*768*4) = 9_961_472 B
                        //   signs: up_suh (512*768*2=786_432) + down_svh (786_432)
                        //        + inter_rot (512*4096*2*2=8_388_608) = 9_961_472 B
                        //   payload = 1_227_892_804 B; unrounded 1-layer arena = 1_227_893_776 B
                        //   unrounded 28-layer arena = 28 * 1_227_893_776 + 27 * 240 = 34_381_032_208 B
                        const NANO_TP1_TILES: u64 = 1_207_959_552;
                        const NANO_TP1_SROW: u64 = 9_961_472;
                        const NANO_TP1_SIGNS: u64 = 9_961_472;
                        const NANO_TP1_LAYER_UNROUNDED: u64 = 1_227_893_776;
                        const NANO_TP1_RANK_UNROUNDED: u64 = 34_381_032_208;

                        // TP2 half (local_inter=2048 -> 48*128=6_144 tiles/proj):
                        //   tiles: 256*6_144*80*2 (251_658_240)
                        //        + 256*6_144*112*2 (352_321_536) = 603_979_776 B
                        //   srow:  2 * (256*2048*4 + 256*768*4) = 5_767_168 B
                        //   signs: up_suh (786_432) + down_svh (786_432)
                        //        + inter_rot (512*2048*2*2=4_194_304) = 5_767_168 B
                        //   payload = 615_524_420 B; unrounded 1-layer arena = 615_525_392 B
                        //   unrounded 28-layer arena = 28 * 615_525_392 + 27 * 240 = 17_234_717_456 B
                        const NANO_TP2_TILES: u64 = 603_979_776;
                        const NANO_TP2_SROW: u64 = 5_767_168;
                        const NANO_TP2_SIGNS: u64 = 5_767_168;
                        const NANO_TP2_LAYER_UNROUNDED: u64 = 615_525_392;
                        const NANO_TP2_RANK_UNROUNDED: u64 = 17_234_717_456;

                        assert_eq!(sublayers.len() as u64, NANO_MOE_LAYERS);
                        let sample_plan = &trunk_plans[&sample_sub];
                        let signs_total = sample_plan.matrix_bytes.input_signs
                            + sample_plan.matrix_bytes.output_signs
                            + sample_plan.replicated_rotation_bytes;
                        let (exp_tiles, exp_srow, exp_signs, exp_layer, exp_rank) = if tp == 1 {
                            (
                                NANO_TP1_TILES,
                                NANO_TP1_SROW,
                                NANO_TP1_SIGNS,
                                NANO_TP1_LAYER_UNROUNDED,
                                NANO_TP1_RANK_UNROUNDED,
                            )
                        } else {
                            (
                                NANO_TP2_TILES,
                                NANO_TP2_SROW,
                                NANO_TP2_SIGNS,
                                NANO_TP2_LAYER_UNROUNDED,
                                NANO_TP2_RANK_UNROUNDED,
                            )
                        };
                        assert_eq!(
                            exp_layer,
                            exp_tiles
                                + exp_srow
                                + NANO_SROW_HEADERS
                                + exp_signs
                                + NANO_DESCRIPTORS
                                + NANO_LAYER_ALIGN_PAD
                        );
                        assert_eq!(
                            exp_rank,
                            NANO_MOE_LAYERS * exp_layer
                                + (NANO_MOE_LAYERS - 1) * NANO_INTER_LAYER_PAD
                        );
                        assert_eq!(sample_plan.matrix_bytes.tiles, exp_tiles);
                        assert_eq!(sample_plan.matrix_bytes.row_scales, exp_srow);
                        assert_eq!(sample_plan.srow_header_bytes, NANO_SROW_HEADERS);
                        assert_eq!(signs_total, exp_signs);
                        assert_eq!(sample_plan.descriptor_bytes, NANO_DESCRIPTORS);
                        assert_eq!(sample_plan.arena_alignment_bytes, NANO_LAYER_ALIGN_PAD);
                        assert_eq!(sample_plan.arena_bytes, exp_layer);
                        assert_eq!(
                            if tp == 1 { inv_routed[0].whole.bytes() } else { inv_routed[0].rtx[0].bytes() },
                            exp_layer
                        );
                        assert_eq!(packed.bytes(), exp_rank);
                        assert_eq!(arena.bytes() as u64, exp_rank);
                    }
                }

                // Validate ungated MTP layer 0 (`V41Exl3Layer::Dspark(0)`) against `rtx-tp1`.
                let mtp_pkg = fitq2_layout_directory(
                    &manifest,
                    None,
                    &cfg,
                    cat.routed_manifest.draft_decoder_tiers(),
                    "rtx-tp1",
                )?;
                let mtp_ws = MtpExpertsBackend::plan_fitq2_workspace(
                    &mtp_pkg,
                    geom,
                    64,
                    fitq_prefill::Policy::Exact,
                    tile_order,
                )?;
                assert!(mtp_ws.requests.iter().all(|&bytes| bytes > 0), "{label} MTP {layout_tag}");
                let mtp_plan = plan_mtp_routed_staging(&cat, &view, tile_order)?
                    .expect("FITQ 2.0 MTP staging plan");
                assert!(!mtp_plan.spark, "{label}: MTP plan must propagate spark=false");
                let mtp_res = residency_for_fitq2_layer(V41Exl3Layer::Dspark(0), &mtp_plan)?;
                assert!(mtp_res.projection_counts.iter().all(|c| c[0] == 0));
                assert!(mtp_res.buffers.iter().all(|b| b.name != "gate_suh"));
                assert!(
                    spark_slice_for_fitq2(&mtp_res).is_err(),
                    "{label}: Dspark(0) MTP layer must not produce a Spark backbone slice"
                );
                Exl3Execution::validate_planned_residencies(&mtp_pkg.join("m80"), &[&mtp_res], geom)?;

                // SM121 Spark package validates strictly with [12, 1], rejects [12, 0] and segments,
                // and fails closed if passed to the RTX planner.
                let spark_pkg = fitq2_layout_directory(&manifest, None, &cfg, tiers, "tp2-rank0")?;
                let spark_m80: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(spark_pkg.join("m80/v41_exl3.json"))?)?;
                Exl3Execution::validate_fitq2_manifest(
                    &spark_m80, geom, 80, 2, 1, tile_order, [12, 1],
                )?;
                assert!(
                    Exl3Execution::validate_fitq2_manifest(
                        &spark_m80, geom, 80, 2, 1, tile_order, [12, 0],
                    )
                    .is_err(),
                    "{label}: SM121 Spark manifest must fail SM120 compute check"
                );
                let mut spark_seg = spark_m80.clone();
                spark_seg["row_addresses"] = serde_json::json!(true);
                assert!(
                    Exl3Execution::validate_fitq2_manifest(
                        &spark_seg, geom, 80, 2, 1, tile_order, [12, 1],
                    )
                    .is_err(),
                    "{label}: SM121 Spark row_addresses=true claiming Option-C must fail closed"
                );
                assert!(
                    RoutedExperts::plan_trunk_fitq2_workspace(
                        &spark_pkg,
                        geom,
                        2,
                        1024,
                        fitq_prefill::Policy::Exact,
                        tile_order,
                    )
                    .is_err(),
                    "{label}: SM121 BF16 Spark package must fail RTX planner"
                );
            }
        }

        // 2. Multi-layer single rank-wide `DeviceWeightArena` mount via `mount_fitq2_layers`
        //    directly on the REAL `quantization/mcq/fitq2.py` + `NemoChonkAdapter` writer fixture
        //    (`fitq2_writer_tiny`, `n_layers=9`, MoE sublayers 3 & 5, MTP layer 9 — zero hand-edited
        //    layer numbers), proving `verify_fitq2_layer_identity` + EXACTLY ONE CUDA allocation for
        //    ALL trunk layers and ONE allocation for MTP `V41Exl3Layer::Dspark(0)`.
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;
        let device = Device {
            library: &library,
            id: 0,
        };
        let tiny_dir = tempfile::tempdir_in(fixture.directory())?;
        let tiny_cfg = materialize_real_writer_fitq2_tiny(tiny_dir.path(), true);
        let tiny_view = CheckpointView::select(tiny_dir.path(), CoreView::Original)?;
        let tiny_cat = Fitq2Catalog::open(&tiny_cfg, &tiny_view, 1)?;
        let trunk_map = plan_trunk_routed_staging(
            &tiny_cfg,
            &tiny_cat,
            &tiny_view,
            1,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert_eq!(
            trunk_map.keys().copied().collect::<Vec<_>>(),
            vec![3, 5],
            "real-writer tiny fixture must stage consolidated MoE sublayers 3 and 5"
        );
        assert!(trunk_map.values().all(|p| !p.spark));
        for (&sub, plan) in &trunk_map {
            verify_fitq2_layer_identity(V41Exl3Layer::Backbone(sub), plan, Some(&tiny_view))?;
        }

        // #3792 BLOCKER 1 & IMPORTANT 3: `mount_fitq2_layers` rejects spark=true plans AND
        // swapped layer identity before performing any CUDA allocation.
        let tiny_spark_map = plan_trunk_routed_staging(
            &tiny_cfg,
            &tiny_cat,
            &tiny_view,
            1,
            0,
            true,
            ExpertTileOrder::InputMajor,
        )?;
        assert!(tiny_spark_map.values().all(|p| p.spark));
        let (&first_sub, first_spark_plan) = tiny_spark_map.iter().next().unwrap();
        let first_spark_res =
            residency_for_fitq2_layer(V41Exl3Layer::Backbone(first_sub), first_spark_plan)?;
        let guard_allocs = fixture.events()?.matches('D').count();
        assert!(
            mount_fitq2_layers(
                device,
                &tiny_view,
                vec![(first_spark_plan.clone(), first_spark_res)],
                4096,
                256 << 20,
            )
            .is_err(),
            "mount_fitq2_layers must reject spark=true staging plans"
        );
        let mut sub_iter = trunk_map.keys().copied();
        let sub0 = sub_iter.next().unwrap();
        let sub1 = sub_iter.next().unwrap();
        assert!(
            residency_for_fitq2_layer(V41Exl3Layer::Backbone(sub1), &trunk_map[&sub0]).is_err(),
            "residency_for_fitq2_layer must reject mismatched Backbone layer prefix"
        );
        assert!(
            residency_for_fitq2_layer(V41Exl3Layer::Dspark(0), &trunk_map[&sub0]).is_err(),
            "residency_for_fitq2_layer must reject Backbone plan passed as Dspark(0)"
        );
        assert_eq!(
            fixture.events()?.matches('D').count(),
            guard_allocs,
            "rejected mounts must allocate zero device memory"
        );

        let trunk_staged: Vec<_> = trunk_map
            .into_iter()
            .map(|(sub, p)| {
                let r = residency_for_fitq2_layer(V41Exl3Layer::Backbone(sub), &p)?;
                Ok((p, r))
            })
            .collect::<Result<Vec<_>>>()?;
        let allocs_before = fixture.events()?.matches('D').count();
        let mounted_trunk =
            mount_fitq2_layers(device, &tiny_view, trunk_staged, 4096, 256 << 20)?;
        assert_eq!(
            fixture.events()?.matches('D').count() - allocs_before,
            1,
            "all onboarded FITQ 2.0 trunk layers must share ONE rank-wide DeviceWeightArena"
        );
        assert_eq!(mounted_trunk.len(), tiny_cfg.moe_blocks().len());
        drop(mounted_trunk);

        let mtp_plan = plan_mtp_routed_staging(&tiny_cat, &tiny_view, ExpertTileOrder::N64Major)?
            .expect("tiny FITQ 2.0 MTP plan");
        assert!(!mtp_plan.spark);
        verify_fitq2_layer_identity(V41Exl3Layer::Dspark(0), &mtp_plan, Some(&tiny_view))?;
        let mtp_res = residency_for_fitq2_layer(V41Exl3Layer::Dspark(0), &mtp_plan)?;
        let mtp_allocs_before = fixture.events()?.matches('D').count();
        let mounted_mtp = mount_fitq2_layers(
            device,
            &tiny_view,
            vec![(mtp_plan, mtp_res)],
            4096,
            256 << 20,
        )?;
        assert_eq!(fixture.events()?.matches('D').count() - mtp_allocs_before, 1);
        assert_eq!(mounted_mtp.len(), 1);
        assert_eq!(
            mounted_mtp[0].fitq2_tile_order(),
            Some(ExpertTileOrder::N64Major)
        );
        drop(mounted_mtp);
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        Ok(())
    }

    #[test]
    fn fitq2_exl3_tp2_weights_load_enforces_stage_inventory_layer_identity_and_spark_provenance()
    -> Result<()> {
        const CHILD: &str = "CUTEAFD_NEMOCHONK_FITQ2_LOAD_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "families::nemochonk::experts::tests::fitq2_exl3_tp2_weights_load_enforces_stage_inventory_layer_identity_and_spark_provenance",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success(),
                "nemochonk FITQ 2.0 load_fitq2 child failed: status={}\nstdout:\n{}\nstderr:\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::{
                fitq2_layout_directory, plan_mtp_routed_staging, plan_trunk_routed_staging,
                Fitq2Catalog,
            },
            placement::families::nemochonk as recipe,
            plan::families::nemochonk::tests::{
                nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                write_synthetic_nemochonk_fitq2_program_bank, Fitq2BankFixtureOpts,
                Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 2 << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;
        let device = Device {
            library: &library,
            id: 0,
        };

        let ckpt_dir = tempfile::tempdir_in(fixture.directory())?;
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            ckpt_dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts {
                include_mtp: true,
                mtp_routed_fitq2: true,
                populate_payloads: false,
                ..Default::default()
            },
            &sha,
        );
        let geom = recipe::geometry(&cfg);
        assert_eq!(geom, ExpertGeometry::NEMOCHONK_NANO);
        cuteafd_core::set_expert_geometry(geom).map_err(|_| anyhow::anyhow!("geometry set"))?;

        let view = CheckpointView::select(ckpt_dir.path(), CoreView::Original)?;
        let cat = Fitq2Catalog::open(&cfg, &view, 2)?;
        let bank_dir = tempfile::tempdir_in(fixture.directory())?;
        let manifest = write_synthetic_nemochonk_fitq2_program_bank(
            bank_dir.path(),
            &cfg,
            &cat,
            &Fitq2BankFixtureOpts {
                rtx_worlds: vec![1, 2],
                spark_worlds: vec![],
                include_mtp: true,
                ..Default::default()
            },
        );
        let tiers = cat.routed_manifest.decoder_tiers();
        let tp1_pkg = fitq2_layout_directory(&manifest, None, &cfg, tiers, "rtx-tp1")?;
        let tp2_pkg = fitq2_layout_directory(&manifest, None, &cfg, tiers, "rtx-tp2")?;
        let sublayers: Vec<usize> = cfg
            .moe_blocks()
            .iter()
            .map(|&b| cfg.blocks[b].mixer_sublayer)
            .collect();
        let (sub0, sub1) = (sublayers[0], sublayers[1]);

        let mtp_plan = plan_mtp_routed_staging(&cat, &view, ExpertTileOrder::InputMajor)?
            .expect("FITQ 2.0 MTP plan");
        assert!(!mtp_plan.spark);
        let trunk_tp2 = plan_trunk_routed_staging(
            &cfg,
            &cat,
            &view,
            2,
            0,
            false,
            ExpertTileOrder::InputMajor,
        )?;
        assert!(trunk_tp2.values().all(|p| !p.spark));
        let spark_tp2 = plan_trunk_routed_staging(
            &cfg,
            &cat,
            &view,
            2,
            0,
            true,
            ExpertTileOrder::InputMajor,
        )?;
        assert!(spark_tp2.values().all(|p| p.spark));

        let mtp_workspace = MtpExpertsBackend::plan_fitq2_workspace(
            &tp1_pkg, geom, 64, fitq_prefill::Policy::Exact, ExpertTileOrder::InputMajor,
        )?;
        let trunk_workspace = RoutedExperts::plan_trunk_fitq2_workspace(
            &tp2_pkg, geom, 2, 128, fitq_prefill::Policy::Exact, ExpertTileOrder::InputMajor,
        )?;

        // 1. Before registering stage inventory, `Dspark(0) -> cfg.n_layers` MUST fail closed
        //    with zero allocations (`#3792 IMPORTANT 4`).
        let allocs_before = fixture.events()?.matches('D').count();
        assert!(
            Exl3Tp2Weights::load_fitq2(
                device,
                geom,
                &view,
                &tp1_pkg,
                RtxShard::Whole,
                vec![(V41Exl3Layer::Dspark(0), mtp_plan.clone())],
                mtp_workspace,
                2 << 30,
            )
            .is_err(),
            "unregistered Dspark(0) must fail closed against rtx/native stage inventory"
        );
        // 2. `spark: true` plan MUST fail closed (`#3792 BLOCKER 1`).
        assert!(
            Exl3Tp2Weights::load_fitq2(
                device,
                geom,
                &view,
                &tp2_pkg,
                RtxShard::Tp2 { rank: 0 },
                vec![(V41Exl3Layer::Backbone(sub0), spark_tp2[&sub0].clone())],
                trunk_workspace,
                2 << 30,
            )
            .is_err(),
            "spark=true plan must fail closed in Exl3Tp2Weights::load_fitq2"
        );
        // 3. Mismatched layer identity (`Backbone(sub1)` paired with `layers.{sub0}` plan)
        //    MUST fail closed (`#3792 IMPORTANT 3`).
        assert!(
            Exl3Tp2Weights::load_fitq2(
                device,
                geom,
                &view,
                &tp2_pkg,
                RtxShard::Tp2 { rank: 0 },
                vec![(V41Exl3Layer::Backbone(sub1), trunk_tp2[&sub0].clone())],
                trunk_workspace,
                2 << 30,
            )
            .is_err(),
            "mismatched Backbone layer identity must fail closed in Exl3Tp2Weights::load_fitq2"
        );
        assert_eq!(
            fixture.events()?.matches('D').count(),
            allocs_before,
            "all rejected load_fitq2 calls must allocate zero device memory"
        );

        // 4. Backbone(sub0) succeeds before stage inventory registration, mounting ONE arena.
        let trunk_weights = Exl3Tp2Weights::load_fitq2(
            device,
            geom,
            &view,
            &tp2_pkg,
            RtxShard::Tp2 { rank: 0 },
            vec![(V41Exl3Layer::Backbone(sub0), trunk_tp2[&sub0].clone())],
            trunk_workspace,
            2 << 30,
        )?;
        assert_eq!(trunk_weights.layers(), &[sub0]);
        assert_eq!(fixture.events()?.matches('D').count() - allocs_before, 1);
        drop(trunk_weights);

        // 5. Register 1 MTP stage cleanly via `register_stage_inventory` (matching `startup.rs`)
        //    -> `Dspark(0)` (`mtp_layers.0`) passes prefix verification AND `validate_layers`,
        //    mapping cleanly to `cfg.n_layers` in ONE rank-wide arena!
        crate::shared::experts::rtx::native::register_stage_inventory(
            &["nemochonk_nano", "nemochonk_flash"],
            1,
        )?;
        let mtp_allocs_before = fixture.events()?.matches('D').count();
        let mtp_weights = Exl3Tp2Weights::load_fitq2(
            device,
            geom,
            &view,
            &tp1_pkg,
            RtxShard::Whole,
            vec![(V41Exl3Layer::Dspark(0), mtp_plan)],
            mtp_workspace,
            2 << 30,
        )?;
        assert_eq!(mtp_weights.layers(), &[cfg.n_layers]);
        assert_eq!(
            fixture.events()?.matches('D').count() - mtp_allocs_before,
            1
        );
        drop(mtp_weights);

        // 6. Passing a Backbone plan as `Dspark(0)` still fails non-positional prefix verification
        //    even after stage inventory registration (with zero allocations).
        let final_allocs = fixture.events()?.matches('D').count();
        assert!(
            Exl3Tp2Weights::load_fitq2(
                device,
                geom,
                &view,
                &tp1_pkg,
                RtxShard::Whole,
                vec![(V41Exl3Layer::Dspark(0), trunk_tp2[&sub0].clone())],
                mtp_workspace,
                2 << 30,
            )
            .is_err(),
            "Backbone plan passed as Dspark(0) must fail layer-prefix verification"
        );
        assert_eq!(fixture.events()?.matches('D').count(), final_allocs);
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        Ok(())
    }

    /// Verify the real local SparkNest ragged NemoChonk-Flash `3.4bpw-no-zeros` package end-to-end
    /// through `residency_for_fitq2_layer` (which invokes `routed_initial_words` AND PR 2's
    /// `validate_ragged_map`) across all 36 trunk MoE layers on BOTH TP2 ranks + `mtp.0`.
    #[test]
    fn real_sparknest_ragged_nemochonk_3p4bpw_residency_and_validate_ragged_map() -> Result<()> {
        use crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer;
        use cuteafd_loader_placement::V41Exl3Layer;
        use cuteafd_loader_nemochonk::families::nemochonk::{
            NemoChonkConfig,
            fitq2::{Fitq2Catalog, plan_mtp_routed_staging, plan_trunk_routed_staging},
        };
        use cuteafd_loader_placement::{
            formats::fitq2::ExpertTileOrder,
            plan::checkpoint::{CheckpointView, CoreView},
        };

        let packages = [(
            "3.4bpw-no-zeros",
            "/mnt/sparknest/hf-home/hub/models--wrldsuksgo2mars--NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.4bpw-no-zeros/snapshots/a659b4786b26c18dcf028e117ac506f8d60a574d",
        )];

        for (label, raw_path) in packages {
            let path = Path::new(raw_path);
            if !path.join("fitq_manifest.json").is_file() {
                eprintln!("skipping {label}: SparkNest snapshot not mounted at {raw_path}");
                continue;
            }
            let cfg = NemoChonkConfig::read(path)?;
            let view = CheckpointView::select(path, CoreView::Original)?;
            let cat = Fitq2Catalog::open(&cfg, &view, 2)?;

            for rank in [0usize, 1] {
                let plans = plan_trunk_routed_staging(&cfg, &cat, &view, 2, rank, false, ExpertTileOrder::InputMajor)?;
                assert_eq!(plans.len(), 36);
                let mut ragged_with_map = 0usize;
                let mut filled_without_map = 0usize;
                for (&sub, plan) in &plans {
                    let residency = residency_for_fitq2_layer(V41Exl3Layer::Backbone(sub), plan)?;
                    let rmap_buf = residency.buffers.iter().find(|b| b.name == "ragged_map");
                    if plan.is_ragged() {
                        let buf = rmap_buf.expect("ragged layer residency must upload ragged_map");
                        assert_eq!(buf.initial_words, *plan.ragged_map.as_ref().unwrap());
                        assert_eq!(buf.bytes, buf.initial_words.len() * 4);
                        ragged_with_map += 1;
                    } else {
                        assert!(rmap_buf.is_none(), "filled layer {sub} must not upload ragged_map");
                        filled_without_map += 1;
                    }
                }
                assert_eq!((filled_without_map, ragged_with_map), (21, 15), "{label} rank={rank}");
            }

            let mtp_plan = plan_mtp_routed_staging(&cat, &view, ExpertTileOrder::InputMajor)?
                .context("missing MTP routed staging plan")?;
            assert!(!mtp_plan.is_ragged(), "{label}: mtp.0 must stay ZeroFilledFull");
            let mtp_res = residency_for_fitq2_layer(V41Exl3Layer::Dspark(0), &mtp_plan)?;
            assert!(mtp_res.buffers.iter().all(|b| b.name != "ragged_map"));
        }
        Ok(())
    }

    /// Dual-card (`CARDS = 2`) NemoChonk `PartialExpertCache::new_multi` +
    /// `RoutedExperts::load_trunk_fitq2_partial_multi` + `OnlineStepDriver::start_multi` +
    /// `EXPERT_PREFILL_ON_CARD=all` CPU-fixture end-to-end test (#1657 PR 2):
    /// proves identical mirrored `(descriptor_map, resident_bitset, prefill_share)` tables across
    /// GPU 0 and GPU 1 (verified via `expert_map_state(true)`), synchronized dual-card step
    /// boundaries + failure cleanup across `ONLINE_STEP_EVENT_RING + 1` rounds, dual-card split
    /// prefill (`send_spark_prefill` on GPU 0 + `run_partial_prefill_tp2_card1` on GPU 1 producing
    /// FP32 partials on each card + BF16 `prefill_hot_reduced_slice` on GPU 0 + `land_spark_with_residual`),
    /// and zero device-free mismatches across BOTH GPUs!
    #[test]
    fn dual_card_partial_fitq2_layers_sync_both_cards_and_split_prefill_tp2() -> Result<()> {
        const CHILD: &str = "CUTEAFD_NEMOCHONK_DUAL_CARD_PARTIAL_CHILD";
        const RAN: &str = "dual-card partial layers synced both GPUs and ran TP2 split prefill";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "families::nemochonk::experts::tests::dual_card_partial_fitq2_layers_sync_both_cards_and_split_prefill_tp2",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN),
                "dual-card partial child failed: {}\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }
        use crate::shared::experts::rtx::exl3::fitq2::fixture::{
            install_cpu_slot_modules, write_slot_programs,
        };
        use crate::shared::memory::{cpu_stream_fixture, device::Stream};
        use crate::shared::spark_waves::test_support::{
            bind_reply_reduce, reply_reduce_manifest_entry, MockExchange,
        };
        use cuteafd_core::expert_cache::{
            ExpertSwapBoundary, SparkPoolMode, StartupFillPlan, ONLINE_STEP_EVENT_RING,
        };
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_nemochonk::{
            families::nemochonk::fitq2::{startup_fill_specs, Fitq2Catalog},
            placement::families::nemochonk as recipe,
            plan::families::nemochonk::tests::{
                nano_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::{
            formats::fitq2::{plan_partial_routed_layer_staging, rank_arena_layout},
            placement::expert_cache::{
                extract_online_expert_codes, Fitq2OnlineCacheAdmission, Fitq2PartialCacheCard,
                Fitq2SplitWorkSizing, OnlinePullPlanSizing, OnlinePullTopology,
            },
            plan::checkpoint::{CheckpointView, CoreView},
        };
        use serde_json::json;
        use sha2::{Digest, Sha256};
        use std::collections::BTreeSet;

        const DECODE_ROWS: usize = 64;
        const ROWS: usize = 1024;
        let (_fixture_dir, fixture) = cpu_stream_fixture()?;
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts::default(),
            &sha,
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Fitq2Catalog::open(&cfg, &view, 2)?;
        let geometry = recipe::geometry(&cfg);
        cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("geometry set"))?;

        let library = Arc::new(fixture.load()?);
        for dev_id in [0, 1] {
            fixture.configure_memory(&library, dev_id, 4 << 30)?;
        }
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;

        let dev0 = Device { library: &library, id: 0 };
        let dev1 = Device { library: &library, id: 1 };
        let devices = [dev0, dev1];
        let (topk, total) = (cfg.moe.num_experts_per_tok, cfg.moe.num_experts);
        let latent_dim = cfg.moe.expert_latent_dim;
        let quant_name =
            cuteafd_ffi::nemochonk::NemoChonkRouterDescriptor::expert_input_quant_name_for_width(
                latent_dim, false,
            )?;
        let entries = [
            json!({
                "name": quant_name,
                "pointers": NemoChonkExpertInputQuant::expected_pointers(false)
                    .iter()
                    .map(|name| json!({"name": name}))
                    .collect::<Vec<_>>(),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "capacity_rows": 4096,
                "geometry": {
                    "hidden": latent_dim,
                    "row_bytes": latent_dim + latent_dim / 32,
                    "expected_m": 80,
                    "amax_floor": 0.0,
                },
                "scratch": [],
            }),
            reply_reduce_manifest_entry(ROWS),
        ];
        fixture.register_programs(&library, &entries)?;
        fixture.accept_program_launches(&library)?;
        let bound = library.programs()?.with_manifest_value(json!({"programs": entries}))?;
        let quant = NemoChonkExpertInputQuant::bind(&bound, latent_dim, false)?;
        let reduce = bind_reply_reduce(&bound)?;

        let order = ExpertTileOrder::InputMajor;
        let sublayer = cfg.blocks[cfg.moe_blocks()[0]].mixer_sublayer;
        let residents: Vec<usize> = (0..6).collect();
        let mut staging0 = plan_partial_routed_layer_staging(
            &view,
            &format!("layers.{sublayer}"),
            2,
            0,
            false,
            false,
            order,
            &residents,
        )?;
        let mut staging1 = plan_partial_routed_layer_staging(
            &view,
            &format!("layers.{sublayer}"),
            2,
            1,
            false,
            false,
            order,
            &residents,
        )?;
        staging0.layer_wide.as_mut().unwrap().split_prefill = true;
        staging1.layer_wide.as_mut().unwrap().split_prefill = true;
        assert_eq!(staging0.descriptor_map, staging1.descriptor_map);
        assert_eq!(staging0.resident_bitset(), staging1.resident_bitset());

        let specs = startup_fill_specs(&cfg, &view, &Default::default(), 2, 0)?;
        let split_sizing = Fitq2SplitWorkSizing::compute(
            DECODE_ROWS, latent_dim, topk, total, 1,
        )?
        .with_prefill_for_cards(2, ROWS, 2, latent_dim, topk, 1)?;
        assert_eq!(split_sizing.prefill.unwrap().hot_slot_bytes, (ROWS * latent_dim * 4) as u64);
        assert_eq!(split_sizing.prefill.unwrap().hot_reduced_bytes, (ROWS * latent_dim * 2) as u64);
        let online_sizing = OnlinePullPlanSizing::compute_with_tp_for_cards(
            &view,
            latent_dim,
            cfg.moe.expert_hidden_dim,
            total,
            false,
            OnlinePullTopology {
                rtx_world: 2,
                spark_world: 2,
                routed_tp: 2,
            },
            1,
        )?
        .with_prefill_bitsets(total, 1)?;
        let cache = Fitq2PartialCacheAdmission {
            plan: StartupFillPlan {
                boundary: ExpertSwapBoundary::On,
                pinned_layer_count: 0,
                cached_remote_layer_count: 1,
                cached_expert_count: residents.len(),
                fill_order: vec![sublayer],
                layers: Vec::new(),
                planar_pools: Default::default(),
                ledger: Default::default(),
            },
            arena_layout: rank_arena_layout(0, "fitq2", &[&staging0])?,
            card1: Some(Fitq2PartialCacheCard {
                arena_layout: rank_arena_layout(1, "fitq2", &[&staging1])?,
                rtx_layers: vec![(sublayer, staging1)],
            }),
            spark_pool_mode: SparkPoolMode::Complete,
            rtx_layers: vec![(sublayer, staging0)],
            partial_layer_ids: vec![sublayer],
            workspace_rows: ROWS,
            card_workspace: [0; 2],
            card_scratch: Vec::new(),
            split: split_sizing,
            online: Some(Fitq2OnlineCacheAdmission {
                sizing: online_sizing,
                expert_codes: extract_online_expert_codes(&specs, &[sublayer]),
                start: Default::default(),
            }),
            saved_use: None,
            reference_off_onboard_layers: 0,
            reference_off_arena_bytes: 0,
        };

        let int8 = fitq_prefill::Policy::Int8;
        let programs = RoutedPrograms {
            prefill: int8,
            decode: int8,
            c6_decode: false,
        };
        let package = tempfile::tempdir_in(fixture.directory())?;
        let root = package.path().join("rtx-tp2");
        write_slot_programs(&root, geometry, 2, catalog.routed.class, order, programs, false, ROWS)?;
        let directories: Vec<_> = programs
            .capacities(cuteafd_core::Exl3RowPolicy::for_geometry(geometry), ROWS)?
            .into_iter()
            .map(|capacity| root.join(programs.export(capacity)))
            .collect();
        let prefill_export = directories.last().unwrap().file_name().unwrap().to_owned();
        let modules = install_cpu_slot_modules(&directories, geometry, 2, catalog.routed.class, 4)?;
        let workspace = RoutedExperts::plan_trunk_fitq2_workspace(
            &root, geometry, 2, ROWS, programs, order,
        )?;

        let trunk = RoutedExperts::load_trunk_fitq2_partial_multi(
            &devices,
            &cfg,
            &catalog,
            &view,
            &root,
            &cache,
            workspace,
            &[1 << 30, 1 << 30],
            vec![None, None],
        )?;
        assert!(matches!(trunk, TrunkExperts::Exl3Tp2(_)));
        assert_eq!(trunk.layers(), &[sublayer]);
        let dest_owners_by_card: Vec<Vec<Box<dyn RepackDestOwner>>> = trunk
            .exl3_immutable_weights_per_card()?
            .into_iter()
            .map(|w| vec![Box::new(w) as Box<dyn RepackDestOwner>])
            .collect();
        assert_eq!(dest_owners_by_card.len(), 2);

        let partial = PartialExpertCache::new_multi(
            &library,
            &devices,
            &cfg,
            DECODE_ROWS,
            &cache,
            &[],
            |card, sub| trunk.exl3_fitq2_swap_target_on_card(card, sub),
            dest_owners_by_card,
        )?;
        assert_eq!(partial.card_count(), 2);
        assert!(partial.splits_prefill());
        assert!(partial.has_online());
        let observer = partial.observer().expect("2xRTX online observer");
        assert_eq!(observer.cards(), 2);
        assert_eq!(observer.prefill().expect("prefill observer").cards(), 2);
        let finishes = observer.finish_times(8)?;

        let row_bytes_bf16 = latent_dim * 2;
        let row_bytes_f32 = latent_dim * 4;
        let slot_bytes = (ROWS * row_bytes_bf16).next_multiple_of(64 << 10);
        let wire = Allocation::aligned_64k(dev0, 2 * slot_bytes, Tag::workspace("test"))?;
        // SAFETY: `SparkExperts` drops the exchange before `wire`.
        let planes = unsafe { build_request_planes(wire.buffer, wire.backing_buffer(), slot_bytes, 2)? };
        let mock = MockExchange::new_observed(
            &library,
            0,
            2,
            ROWS,
            row_bytes_bf16,
            topk,
            row_bytes_bf16,
            true,
            true,
            Some(reduce),
            Some(Arc::clone(&observer)),
        )?;
        mock.advance_finish_clock(0)?;
        let spark = SparkExperts::over(
            Wire::Mock(mock),
            &library,
            &cfg,
            SparkIngress::Bf16,
            1,
            DECODE_ROWS,
            ROWS,
            ROWS,
            planes,
            Some(wire),
        )?;
        let mut experts = RoutedExperts {
            partial: Some(partial),
            trunk: Some(trunk),
            spark: Some(spark),
            mtp: None,
        };

        let stream0 = Stream::new(dev0)?;
        let stream1 = Stream::new(dev1)?;
        let streams = [stream0.raw, stream1.raw];

        let latent0 = Allocation::new(dev0, ROWS * row_bytes_bf16, Tag::workspace("test.r0"))?;
        let latent1 = Allocation::new(dev1, ROWS * row_bytes_bf16, Tag::workspace("test.r1"))?;
        let out0 = Allocation::new(dev0, ROWS * row_bytes_bf16, Tag::workspace("test.r0.out"))?;
        let ids0 = Allocation::new(dev0, ROWS * topk * 4, Tag::workspace("test.r0.ids"))?;
        let ids1 = Allocation::new(dev1, ROWS * topk * 4, Tag::workspace("test.r1.ids"))?;
        let weights0 = Allocation::new(dev0, ROWS * topk * 4, Tag::workspace("test.r0.w"))?;
        let weights1 = Allocation::new(dev1, ROWS * topk * 4, Tag::workspace("test.r1.w"))?;
        let routes: Vec<u32> = (0..(ROWS * topk) as u32).map(|n| n % total as u32).collect();
        let route_bytes: Vec<u8> = routes.iter().flat_map(|id| id.to_le_bytes()).collect();
        let weight_bytes = 0.125f32.to_le_bytes().repeat(routes.len());
        dev0.run(|| {
            library.copy_h2d(ids0.buffer, &route_bytes)?;
            library.copy_h2d(weights0.buffer, &weight_bytes)
        })?;
        dev1.run(|| {
            library.copy_h2d(ids1.buffer, &route_bytes)?;
            library.copy_h2d(weights1.buffer, &weight_bytes)
        })?;

        let bits = |set: &BTreeSet<usize>| {
            let mut words = vec![0u64; total.div_ceil(64)];
            set.iter().for_each(|&e| words[e / 64] |= 1 << (e % 64));
            words
        };
        let drain_both = || -> Result<()> {
            stream0.drain()?;
            stream1.drain()
        };

        // 1. Step 0 syncs both cards and `expert_map_state(true)` verifies GPU 0 == GPU 1 digests.
        // SAFETY: both streams are live and drained before drop.
        unsafe {
            let tok = experts.begin_online_expert_step_multi(&streams)?;
            assert!(tok.is_some());
            experts.end_online_expert_step_multi(tok, &streams)?;
        }
        drain_both()?;
        let initial_map = experts.expert_map_state(true)?.unwrap();
        assert_eq!(initial_map.host, initial_map.card);

        // 2. Dual-card split prefill across 2 slots: card 0 dispatches masked Spark wave +
        //    computes FP32 hot slot on GPU 0; card 1 computes FP32 hot slot on GPU 1;
        //    GPU 0's `hot_reduced` is BF16 and passed to `land_spark_with_residual`.
        let held: BTreeSet<usize> = experts
            .partial
            .as_ref()
            .unwrap()
            .online
            .as_ref()
            .unwrap()
            .resident_experts(sublayer)
            .unwrap()
            .into_iter()
            .collect();
        assert!(held.contains(&1) && held.len() > 1);
        let mut waves = Vec::new();
        for slot in 0..2 {
            // SAFETY: live device buffers on GPU 0 and GPU 1 on idle streams.
            let wave = dev0.run(|| unsafe {
                experts.send_spark_prefill(
                    &quant,
                    1,
                    sublayer,
                    slot,
                    ROWS,
                    latent0.buffer,
                    (ids0.buffer, weights0.buffer),
                    out0.buffer,
                    None,
                    stream0.raw,
                    &mut || {},
                )
            })?;
            assert!(wave.has_hot());
            let hot0 = experts.prefill_hot_slot_on_card(0, slot, ROWS)?;
            assert_eq!(hot0.device_id, 0);
            assert_eq!(hot0.bytes, ROWS * row_bytes_f32);
            // SAFETY: live device buffers on GPU 1 on idle `stream1`, drained before drop.
            let hot1 = dev1.run(|| unsafe {
                experts.run_partial_prefill_tp2_card1(
                    &library,
                    sublayer,
                    slot,
                    ROWS,
                    latent1.buffer,
                    (ids1.buffer, weights1.buffer),
                    stream1.raw,
                    &mut || {},
                )
            })?;
            assert_eq!(hot1.device_id, 1);
            assert_eq!(hot1.bytes, ROWS * row_bytes_f32);
            waves.push(wave);
        }
        let Wire::Mock(mock) = &experts.spark.as_ref().unwrap().link else {
            unreachable!()
        };
        mock.wait_landed(&waves[1].ticket)?;
        let sent = mock.take_captured();
        assert_eq!(sent.len(), 2);
        let landing: Vec<_> = sent.iter().map(|s| s.landing.as_ref().unwrap()[0]).collect();
        let intake = mock.intake().ptr as usize;

        // Both cards' Exl3Tp2[0] and Exl3Tp2[1] launched prefill_export reading their filtered `rtx_ids[c]`.
        let launched: Vec<_> = modules
            .iter()
            .zip(&directories)
            .map(|(m, d)| (d, Fixture::take_exl3_launches(m).unwrap()))
            .filter(|(_, l)| !l.is_empty())
            .collect();
        assert_eq!(launched.len(), 1);
        assert!(launched[0].0.ends_with(&prefill_export));
        assert!(
            launched[0].1.len() >= 4,
            "expected >= 4 TP2 split-prefill kernel launches across 2 slots × 2 cards, got {}",
            launched[0].1.len()
        );
        let split_state = experts.partial.as_ref().unwrap().prefill.as_ref().unwrap();
        let raw_ids_ptrs = [ids0.buffer.ptr as usize, ids1.buffer.ptr as usize];
        for card in 0..2 {
            let ptr = split_plane(split_state, card, "prefill_rtx_ids").ptr as usize;
            let reads_filtered = launched[0]
                .1
                .iter()
                .filter(|l| l.ptrs.contains(&ptr))
                .count();
            assert!(
                reads_filtered >= 2,
                "card {card} TP2 prefill must read its filtered rtx_ids[{card}] in both slots (saw {reads_filtered})"
            );
            assert!(
                !launched[0]
                    .1
                    .iter()
                    .any(|l| l.ptrs.contains(&raw_ids_ptrs[card])),
                "card {card} TP2 prefill must never read unfiltered route_ids"
            );
            let mut card_ids = vec![0u8; routes.len() * 4];
            devices[card].run(|| {
                library.copy_d2h_quiescent(
                    &mut card_ids,
                    row_view(split_plane(split_state, card, "prefill_rtx_ids"), 0, routes.len(), 4)?,
                )
            })?;
            for (raw, &sent) in card_ids.chunks_exact(4).zip(&routes) {
                let id = i32::from_le_bytes(raw.try_into().unwrap());
                assert_eq!(id, if held.contains(&(sent as usize)) { sent as i32 } else { -1 });
            }
        }

        let hot_reduced = experts.prefill_hot_reduced_slice(ROWS)?;
        assert_eq!(hot_reduced.device_id, 0);
        assert_eq!(hot_reduced.bytes, ROWS * row_bytes_bf16);
        let words = match &experts.spark.as_ref().unwrap().link {
            Wire::Mock(mock) => mock.waves.words(),
            Wire::Link(_) => unreachable!(),
        };
        for (idx, (mut wave, landing)) in waves.into_iter().zip(landing).enumerate() {
            let seq = (idx + 1) as u32;
            let wave_slot = wave.ticket.slot();
            assert!(wave.is_timed());
            let hot0 = wave.take_hot().expect("GPU 0 FP32 hot partial");
            assert_eq!(hot0.bytes, ROWS * row_bytes_f32);
            // SAFETY: `stream1` is GPU 1's live stream, ordered after card 1's split prefill work
            // and before `land_spark_with_residual` on GPU 0.
            unsafe {
                experts.spark_card_done(&wave, 1, dev1, stream1.raw)?;
            }
            assert_eq!(
                words.load(crate::shared::spark_waves::Counter::CardDone { slot: wave_slot, card: 1 }),
                seq,
            );
            fixture.record_program_launches(&library)?;
            // SAFETY: `hot_reduced` and `out0` are disjoint BF16 buffers on GPU 0 ordered on `stream0`.
            dev0.run(|| unsafe {
                experts.land_spark_with_residual(wave, Some(hot_reduced), out0.buffer, stream0.raw)
            })?;
            assert_eq!(
                words.load(crate::shared::spark_waves::Counter::CardDone { slot: wave_slot, card: 0 }),
                seq,
            );
            let reduced = fixture.program_launches(&library)?;
            assert_eq!(
                reduced
                    .iter()
                    .map(|l| (l.index, l.ptrs[0], l.ptrs[8], l.ptrs[9]))
                    .collect::<Vec<_>>(),
                [(1, intake + landing.offset, hot_reduced.ptr as usize, out0.buffer.ptr as usize)]
            );
        }
        assert!(finishes.try_recv().is_err(), "split prefill waves must not emit decode finish observations");
        drain_both()?;

        // 2b. Dual-card masked DECODE wave: `spark_card_done(&wave, 1, dev1, stream1.raw)` BEFORE
        //     `land_spark_with_hot_latent` writes card 1's finish word on GPU 1; card 1 alone does
        //     not close the 2-card observation until GPU 0 lands, then `Finish::Both` arrives.
        let decode_wave = dev0.run(|| {
            // SAFETY: GPU 0 is active; `ids0`, `weights0`, `latent0`, and `out0` are live device
            // buffers covering `DECODE_ROWS` ordered on `stream0`.
            unsafe {
                let (_rtx_ids, cold_masks) = experts.split_partial_routes_on_card(
                    0,
                    &library,
                    sublayer,
                    DECODE_ROWS,
                    ids0.buffer,
                    stream0.raw,
                )?;
                experts.dispatch_spark_masked(
                    &quant,
                    1,
                    sublayer,
                    DECODE_ROWS,
                    ExpertV2SourceKind::Decode,
                    latent0.buffer,
                    (ids0.buffer, weights0.buffer),
                    cold_masks,
                    out0.buffer,
                    stream0.raw,
                )
            }
        })?;
        assert!(decode_wave.is_timed());
        // SAFETY: tests invalid card index fail-closed check without writing device state.
        assert!(unsafe { experts.spark_card_done(&decode_wave, MAX_CARDS, dev1, stream1.raw) }.is_err());
        let decode_slot = decode_wave.ticket.slot();
        if let Wire::Mock(mock) = &experts.spark.as_ref().unwrap().link {
            mock.wait_landed(&decode_wave.ticket)?;
        }
        // SAFETY: `stream1` is GPU 1's live stream; queued before `land_spark_with_hot_latent`.
        unsafe {
            experts.spark_card_done(&decode_wave, 1, dev1, stream1.raw)?;
        }
        assert_eq!(
            words.load(crate::shared::spark_waves::Counter::CardDone { slot: decode_slot, card: 1 }),
            3,
        );
        assert_ne!(
            words.load(crate::shared::spark_waves::Counter::CardDone { slot: decode_slot, card: 0 }),
            3,
        );
        // Check after a real worker pass with card 1 done, independent of host scheduling.
        let Wire::Mock(mock) = &experts.spark.as_ref().unwrap().link else { unreachable!() };
        const CARD_GAP_NS: u64 = 2_000_000;
        mock.advance_finish_clock(CARD_GAP_NS)?;
        assert!(finishes.try_recv().is_err(), "card 1 alone must not close 2xRTX decode observation");
        dev0.run(|| {
            // SAFETY: GPU 0 is active; `out0` is disjoint from `partial.hot_latent` on `stream0`.
            unsafe {
                experts.land_spark_with_hot_latent(decode_wave, DECODE_ROWS, out0.buffer, stream0.raw)
            }
        })?;
        assert_eq!(
            words.load(crate::shared::spark_waves::Counter::CardDone { slot: decode_slot, card: 0 }),
            3,
        );
        let (_, decode_obs) = finishes.recv_timeout(std::time::Duration::from_secs(5))?;
        let mut seen_hot = BTreeSet::new();
        let mut seen_cold = BTreeSet::new();
        for &eid in &routes[..DECODE_ROWS * topk] {
            let e = eid as usize;
            if held.contains(&e) {
                seen_hot.insert(e);
            } else {
                seen_cold.insert(e);
            }
        }
        assert_eq!(
            (decode_obs.layer, decode_obs.rows, decode_obs.card_experts, decode_obs.spark_experts),
            (0, DECODE_ROWS, seen_hot.len(), seen_cold.len()),
        );
        assert_eq!(
            decode_obs.finish,
            cuteafd_core::expert_balance::Finish::Both { card_ns: CARD_GAP_NS, spark_ns: 0 },
        );

        // Unmasked waves are untimed: `spark_card_done` is a no-op and leaves `CardDone` words unchanged.
        let unmasked = dev0.run(|| {
            // SAFETY: GPU 0 is active; operands cover `DECODE_ROWS` ordered on `stream0`.
            unsafe {
                experts.dispatch_spark(
                    &quant,
                    1,
                    sublayer,
                    DECODE_ROWS,
                    ExpertV2SourceKind::Decode,
                    None,
                    latent0.buffer,
                    (ids0.buffer, weights0.buffer),
                    out0.buffer,
                    stream0.raw,
                )
            }
        })?;
        assert!(!unmasked.is_timed());
        let unmasked_slot = unmasked.ticket.slot();
        let prev_c0 = words.load(crate::shared::spark_waves::Counter::CardDone { slot: unmasked_slot, card: 0 });
        let prev_c1 = words.load(crate::shared::spark_waves::Counter::CardDone { slot: unmasked_slot, card: 1 });
        if let Wire::Mock(mock) = &experts.spark.as_ref().unwrap().link {
            mock.wait_landed(&unmasked.ticket)?;
        }
        // SAFETY: live stream on GPU 1; untimed wave returns immediately without touching device state.
        unsafe {
            experts.spark_card_done(&unmasked, 1, dev1, stream1.raw)?;
        }
        dev0.run(|| {
            // SAFETY: GPU 0 is active; `out0` is a live BF16 buffer ordered on `stream0`.
            unsafe { experts.land_spark(unmasked, out0.buffer, stream0.raw) }
        })?;
        assert_eq!(
            (
                words.load(crate::shared::spark_waves::Counter::CardDone { slot: unmasked_slot, card: 0 }),
                words.load(crate::shared::spark_waves::Counter::CardDone { slot: unmasked_slot, card: 1 }),
            ),
            (prev_c0, prev_c1),
        );
        drain_both()?;

        // 3. Updating `prefill_on_card` publishes identically to BOTH GPU 0 and GPU 1 at the next
        //    dual-card step boundary (`expert_map_state(true)` verifies card 0 == card 1 == host).
        experts
            .partial
            .as_mut()
            .unwrap()
            .set_prefill_on_card(sublayer, &bits(&BTreeSet::from([1])))?;
        let pre_sync = experts.expert_map_state(true)?.unwrap();
        assert_ne!(pre_sync.host, pre_sync.card);
        // SAFETY: both streams are live and drained below.
        unsafe {
            let tok = experts.begin_online_expert_step_multi(&streams)?;
            experts.end_online_expert_step_multi(tok, &streams)?;
        }
        drain_both()?;
        let post_sync = experts.expert_map_state(true)?.unwrap();
        assert_eq!(post_sync.host, post_sync.card);
        assert_eq!(post_sync.host, pre_sync.host);
        assert_eq!(post_sync.steps, pre_sync.steps + 1);

        // 3b. A decode set (#1718) reaches both cards with the step behind the next boundary. Both split a decode wave by it,
        //     the Sparks get the rest, and the wave's observation counts by who computes an expert. The prefill set stays.
        experts.partial.as_mut().unwrap().online_mut().unwrap().set_decode_on_card(sublayer, &bits(&BTreeSet::from([1])))?;
        for (tick, on_card) in [(false, &held), (true, &BTreeSet::from([1]))] {
            if tick { Boundary::Tick.run(experts.online_mut())?; }
            // SAFETY: both streams are live and drained below.
            unsafe {
                let tok = experts.begin_online_expert_step_multi(&streams)?;
                experts.end_online_expert_step_multi(tok, &streams)?;
            }
            let map = experts.expert_map_state(true)?.unwrap();
            assert_eq!(map.host, map.card);
            let sent = &routes[..DECODE_ROWS * topk];
            let mut waves = Vec::new();
            for (device, ids, stream) in [(dev0, &ids0, &stream0), (dev1, &ids1, &stream1)] {
                let card = device.id as usize;
                let mut read = vec![0u8; sent.len() * 4];
                // SAFETY: as in 2b; on GPU 1 the wave is only split.
                let masks = device.run(|| unsafe {
                    let (card_ids, masks) =
                        experts.split_partial_routes_on_card(card, &library, sublayer, DECODE_ROWS, ids.buffer, stream.raw)?;
                    library.copy_d2h_quiescent(&mut read, card_ids)?;
                    Ok(masks)
                })?;
                for (id, &expert) in read.chunks_exact(4).zip(sent) {
                    let expected = if on_card.contains(&(expert as usize)) { expert as i32 } else { -1 };
                    assert_eq!(i32::from_le_bytes(id.try_into().unwrap()), expected, "card {card}, tick {tick}");
                }
                if card == 0 {
                    // SAFETY: as in 2b.
                    waves.push(device.run(|| unsafe {
                        experts.dispatch_spark_masked(&quant, 1, sublayer, DECODE_ROWS, ExpertV2SourceKind::Decode, latent0.buffer,
                            (ids0.buffer, weights0.buffer), masks, out0.buffer, stream0.raw)
                    })?);
                }
            }
            let wave = waves.pop().unwrap();
            let Wire::Mock(mock) = &experts.spark.as_ref().unwrap().link else { unreachable!() };
            mock.wait_landed(&wave.ticket)?;
            let request = mock.take_captured().pop().unwrap();
            let left = sent.chunks(topk).map(|row| {
                row.iter().enumerate().filter(|(_, id)| !on_card.contains(&(**id as usize))).fold(0u32, |mask, (k, _)| mask | 1 << k)
            });
            assert_eq!(request.route_masks.unwrap(), left.collect::<Vec<_>>(), "tick {tick}");
            // SAFETY: as in 2b.
            unsafe { experts.spark_card_done(&wave, 1, dev1, stream1.raw)? };
            // SAFETY: as in 2b.
            dev0.run(|| unsafe { experts.land_spark_with_hot_latent(wave, DECODE_ROWS, out0.buffer, stream0.raw) })?;
            let (_, seen) = finishes.recv_timeout(std::time::Duration::from_secs(5))?;
            let distinct = sent.iter().map(|&id| id as usize).collect::<BTreeSet<_>>();
            let card = distinct.intersection(on_card).count();
            assert_eq!((seen.card_experts, seen.spark_experts), (card, distinct.len() - card), "tick {tick}");
            drain_both()?;
        }
        let after = experts.expert_map_state(true)?.unwrap();
        assert_ne!(after.host, post_sync.host);
        assert_eq!((after.epoch, after.committed), (post_sync.epoch + 1, 0), "a new map without a swap");

        // 4. `in_online_expert_step_multi` cleanly releases both cards' epoch & ring events on
        //    repeated failures exceeding `ONLINE_STEP_EVENT_RING`.
        for round in 0..=ONLINE_STEP_EVENT_RING {
            // SAFETY: live streams drained right after each round.
            let err = unsafe {
                in_online_expert_step_multi(&mut experts, |e| e, &streams, |e| {
                    assert!(e.partial.as_ref().unwrap().online.as_ref().unwrap().is_map_in_use());
                    bail!("dual-card failure round {round}")
                })
            }
            .unwrap_err();
            assert!(err.to_string().contains("dual-card failure"));
            drain_both()?;
            Boundary::Tick.run(experts.online_mut())?;
            assert!(
                !experts
                    .partial
                    .as_ref()
                    .unwrap()
                    .online
                    .as_ref()
                    .unwrap()
                    .is_map_in_use(),
                "round {round}: failed dual-card step must release reader epochs on both cards"
            );
        }

        // 5. Explicit clean shutdown & drop across BOTH GPUs -> zero device-free mismatches!
        experts.partial.as_ref().unwrap().drain_repack_shutdown()?;
        drop(experts);
        drop((latent0, latent1, out0, ids0, ids1, weights0, weights1, stream0, stream1));
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        println!("{RAN}");
        Ok(())
    }

    /// `#1747` / `#1743` / `#1649`: With `EXPERT_SWAP_BOUNDARY=on`, NemoChonk prefill-only traffic
    /// (`prefill_device` and `prefill_packed`, never entering decode/accept) must land completed
    /// `#1518` pulls into async repacks, free staging slots, and commit (or defer into
    /// `ready_commits` when pinned under Ask `#455`) at `Boundary::Land`, without draining decode route deltas, starting/maturing
    /// decode swap watches, or ordering new swaps. `EXPERT_SWAP_BOUNDARY=off` and `static` remain
    /// no-ops for paging.
    #[test]
    fn prefill_only_lands_in_flight_transfers_without_ordering_new_swaps() -> Result<()> {
        const CHILD: &str = "CUTEAFD_NEMOCHONK_PREFILL_LAND_1747_CHILD";
        const RAN: &str = "nemochonk prefill-only landed transfers without ordering new swaps";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args([
                    "--exact",
                    "families::nemochonk::experts::tests::prefill_only_lands_in_flight_transfers_without_ordering_new_swaps",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .output()?;
            ensure!(
                output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN),
                "nemochonk prefill-land child failed: {}\n{}\n{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return Ok(());
        }

        use super::super::{
            mtp,
            scheduler::{self, Adapter, NemoChonkDraft, Shape},
        };
        use crate::shared::{
            decode_graph::census::LaunchCoverage,
            experts::{
                cache::{build_fitq2_spark_export_spec, PullTransportClient},
                exl3::fitq2::residency_for_fitq2_layer,
                pull::{Link, Op, Stamps},
                pull_ring::{self, Catalog, Copier, Producer},
                pull_transport::{AreaMemory, PullTransport},
                rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_programs},
            },
            fitq2_staging::HostArenaSink,
            memory::cpu_stream_fixture,
            prefill_packing::PackingMode,
            prefill_pipeline::{FfnRoute, Unit},
            qwen::scheduler::{Backend, PrefillSeq},
            speculation::nextn::{Execution as NextnExecution, Kept, Step},
            token_io::{DeviceLogits, TokenSelector},
        };
        use cuteafd_core::expert_cache::{ExpertSwapBoundary, SparkPoolMode, StartupFillPlan};
        use cuteafd_engine::{
            media::{MediaChunk, RequestMedia},
            prefix::RefPagePool,
        };
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{
                cache::PAGE_ROWS,
                config::CoreNumericsMode,
                fitq2::{plan_trunk_routed_staging, startup_fill_specs, Fitq2Catalog},
            },
            placement::families::nemochonk as recipe,
            plan::families::nemochonk::tests::{
                nano_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::{
            family_options::NemoChonkKvFormats,
            formats::fitq2::{plan_partial_routed_layer_staging, rank_arena_layout},
            placement::expert_cache::{
                extract_online_expert_codes, Fitq2OnlineCacheAdmission, Fitq2SplitWorkSizing,
                OnlinePullPlanSizing, OnlinePullTopology,
            },
            plan::checkpoint::{CheckpointView, CoreView},
            V41Exl3Layer,
        };
        use cuteafd_transport::ExpertProtocolV2RouteEntry;
        use sha2::{Digest, Sha256};
        use std::ops::Range;
        use std::ptr::null_mut;
        use std::rc::Rc;
        use std::sync::atomic::{
            AtomicBool, AtomicU64,
            Ordering::{Acquire, Release},
        };
        use std::time::{Duration, Instant};

        struct TestArena(Vec<AtomicU64>);
        impl TestArena {
            fn new() -> Self {
                Self((0..pull_ring::ARENA / 8).map(|_| AtomicU64::new(0)).collect())
            }
            fn base(&self) -> *mut u8 {
                self.0.as_ptr() as *mut u8
            }
            fn word(&self, page: usize, index: usize) -> &AtomicU64 {
                &self.0[page / 8 + index]
            }
            fn bytes(&self, offset: usize, bytes: usize) -> Vec<u8> {
                (0..bytes)
                    .map(|i| {
                        // SAFETY: CPU fixture arena bounds checked by caller and kept live for `PullTransport`.
                        unsafe { self.base().add(offset + i).read_volatile() }
                    })
                    .collect()
            }
        }

        struct HostCopier {
            base: *mut u8,
            payloads: BTreeMap<(u32, u32), Vec<u8>>,
            queued: Vec<(u32, u32, usize, usize, usize)>,
            marked: usize,
        }
        // SAFETY: `base` points into the paired `Arc<TestArena>` retained in `SingleSparkLink`.
        unsafe impl Send for HostCopier {}
        impl Copier for HostCopier {
            fn copy(
                &mut self,
                layer: u32,
                expert: u32,
                from: usize,
                to: usize,
                bytes: usize,
            ) -> Result<()> {
                ensure!(to + bytes <= pull_ring::RING, "copy past ring");
                self.queued.push((layer, expert, from, to, bytes));
                Ok(())
            }
            fn mark(&mut self) -> Result<()> {
                self.marked = self.queued.len();
                Ok(())
            }
            fn done(&mut self) -> Result<bool> {
                for (layer, expert, from, to, bytes) in self.queued.drain(..self.marked) {
                    let src = &self.payloads[&(layer, expert)][from..from + bytes];
                    // SAFETY: `to + bytes <= pull_ring::RING` and `TestArena` stays live.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), self.base.add(to), bytes);
                    }
                }
                self.marked = 0;
                Ok(true)
            }
        }

        struct SingleSparkLink {
            arena: Arc<TestArena>,
            producer: Producer<HostCopier>,
            heads: [u64; pull_ring::HEAD_WORDS],
            card_ptr: (*mut u8, usize),
            hold_data: Arc<AtomicBool>,
            data_seen: Arc<AtomicBool>,
        }
        // SAFETY: `arena` stays owned in `self`, and `card_ptr` outlives `PullTransport` drop.
        unsafe impl Send for SingleSparkLink {}
        impl Link for SingleSparkLink {
            fn ranks(&self) -> usize {
                1
            }
            fn start(&mut self, _rank: usize, op: Op, _card: u8) -> Result<bool> {
                match op {
                    Op::Write { index, words, count } => {
                        for i in 0..count {
                            self.arena
                                .word(pull_ring::ORDERS, index + i)
                                .store(words[i], Release);
                        }
                        self.producer.step(pull_ring::BATCH)?;
                        self.producer.step(0)?;
                    }
                    Op::Head => {
                        self.producer.step(pull_ring::BATCH)?;
                        self.producer.step(0)?;
                        for i in 0..pull_ring::HEAD_WORDS {
                            self.heads[i] = self.arena.word(pull_ring::STATUS, i).load(Acquire);
                        }
                    }
                    Op::Data { slot, bytes, offset, .. } => {
                        self.data_seen.store(true, Release);
                        if self.hold_data.load(Acquire) {
                            return Ok(false);
                        }
                        let src = self.arena.bytes(slot * pull_ring::PIECE, bytes);
                        let off = usize::try_from(offset)?;
                        ensure!(off + bytes <= self.card_ptr.1, "pull data exceeds card area");
                        // SAFETY: `off + bytes <= card_ptr.1` and host-backed CPU allocation stays live.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src.as_ptr(),
                                self.card_ptr.0.add(off),
                                bytes,
                            );
                        }
                    }
                }
                Ok(true)
            }
            fn done(&mut self, _rank: usize) -> Result<bool> {
                Ok(true)
            }
            fn head(&self, _rank: usize, index: usize) -> u64 {
                self.heads[index]
            }
            fn fail(&mut self, _reason: &str) -> bool {
                true
            }
        }

        struct DeviceAreaMemory<'a>(Allocation<'a>);
        impl AreaMemory for DeviceAreaMemory<'_> {
            fn buffer(&self) -> Buffer {
                self.0.buffer
            }
        }

        struct ExpertsExec<'a> {
            library: &'a NativeLibrary,
            experts: RoutedExperts<'a>,
            failed: Option<String>,
            /// Happens while the card and the Sparks compute the next step.
            meanwhile: Option<Box<dyn FnOnce(&mut RoutedExperts<'a>) + 'a>>,
        }

        fn dummy_logits(rows: usize) -> DeviceLogits {
            DeviceLogits {
                ptr: null_mut(),
                rows,
                vocab: 128,
                stride: 128,
                stream: null_mut(),
                greedy: None,
            }
        }

        impl<'a> NextnExecution<'a, scheduler::Placement> for ExpertsExec<'a> {
            type Ticket = ();
            fn library(&self) -> &'a NativeLibrary {
                self.library
            }
            fn require_live(&self) -> Result<()> {
                if let Some(msg) = &self.failed {
                    bail!("stopped: {msg}");
                }
                Ok(())
            }
            fn shutdown(&mut self) -> Result<()> {
                self.failed = Some("shutdown".into());
                Ok(())
            }
            fn selector_ready(&mut self, _: &mut TokenSelector<'a>) -> Result<()> {
                Ok(())
            }
            fn route(&self, _: usize) -> FfnRoute {
                FfnRoute::Local
            }
            fn verify_bucket_rows(&self, rows: usize) -> usize {
                rows
            }
            fn verify_explore_bucket(&self, _: usize) -> Option<usize> {
                None
            }
            fn coverage(&self) -> Option<Rc<LaunchCoverage>> {
                None
            }
            fn attention(&mut self, _: usize, _: &Unit) -> Result<()> {
                Ok(())
            }
            fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> {
                Ok(())
            }
            fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> {
                Ok(())
            }
            fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> {
                Ok(())
            }
            fn end_unit(&mut self, _: &Unit) -> Result<()> {
                Ok(())
            }
            fn head(&mut self, _: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
                Ok(dummy_logits(rows.len()))
            }
            fn commit_unit(&mut self, _: &Unit) -> Result<()> {
                Ok(())
            }
            fn accept(&mut self, _: &[Kept]) -> Result<()> {
                Ok(())
            }
            fn cancel(&mut self, _: &scheduler::Placement) -> Result<()> {
                Ok(())
            }
            fn complete(&mut self) -> Result<()> {
                Ok(())
            }
            fn drafter(&self) -> usize {
                0
            }
            fn mtp_draft(
                &mut self,
                _: &[mtp::Propose],
                _: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>,
            ) -> Result<Vec<Vec<u32>>> {
                bail!("no drafter")
            }
            fn mtp_discard(&mut self, _: usize) -> Result<()> {
                Ok(())
            }
        }

        impl<'a> scheduler::Execution<'a> for ExpertsExec<'a> {
            fn prepare_packed_tables(
                &mut self,
                placements: &[(&scheduler::Placement, usize)],
            ) -> Result<Vec<usize>> {
                Ok(vec![0; placements.len()])
            }
            fn begin_prefill_unit(
                &mut self,
                _: &Unit,
                _: &scheduler::Placement,
                _: usize,
                _: &[u32],
                _: &MediaChunk,
            ) -> Result<()> {
                Ok(())
            }
            fn begin_packed_unit(
                &mut self,
                _: &Unit,
                _: &[scheduler::PackedSegmentRef<'_>],
                _: &[u32],
            ) -> Result<()> {
                Ok(())
            }
            fn head_retained(&mut self, _: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
                Ok(dummy_logits(rows.len()))
            }
            fn verify(
                &mut self,
                _: &[(&mut scheduler::Placement, &[u32])],
                step: Step,
                _: &MediaChunk,
            ) -> Result<DeviceLogits> {
                if let Some(meanwhile) = self.meanwhile.take() { meanwhile(&mut self.experts); }
                Ok(dummy_logits(step.rows))
            }
            fn mtp_update(
                &mut self,
                _: mtp::Source,
                _: &[mtp::Catchup],
                _: &[Option<RequestMedia>],
            ) -> Result<()> {
                bail!("no drafter")
            }
            fn mtp_draft_device(&mut self, _: &[mtp::Propose]) -> Result<Vec<Vec<u32>>> {
                bail!("no drafter")
            }
            fn expert_map(&mut self) -> Option<&mut OnlineStepDriver<'a>> {
                self.experts.online_mut()
            }
            fn online_expert_telemetry(&self) -> Option<OnlineCacheTelemetry> {
                self.experts.online_expert_cache_telemetry()
            }
        }

        const DECODE_ROWS: usize = 64;
        const ROWS: usize = 1024;
        let (_fixture_dir, fixture) = cpu_stream_fixture()?;
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts::default(),
            &sha,
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let catalog = Fitq2Catalog::open(&cfg, &view, 1)?;
        let geometry = recipe::geometry(&cfg);
        cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("geometry set"))?;

        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 4 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        fixture.strict_device_free(&library, true)?;
        let device = Device { library: &library, id: 0 };

        let (topk, total) = (cfg.moe.num_experts_per_tok, cfg.moe.num_experts);
        let latent_dim = cfg.moe.expert_latent_dim;
        let order = ExpertTileOrder::InputMajor;
        let sublayer = cfg.blocks[cfg.moe_blocks()[0]].mixer_sublayer;
        let residents: Vec<usize> = (0..6).collect();
        let cold: Vec<usize> = (0..total).filter(|e| !residents.contains(e)).collect();
        ensure!(cold.len() >= 2, "expected at least 2 cold experts");
        let (cold_first, cold_second) = (cold[0], cold[1]);

        let staging = plan_partial_routed_layer_staging(
            &view,
            &format!("layers.{sublayer}"),
            1,
            0,
            false,
            false,
            order,
            &residents,
        )?;
        let specs = startup_fill_specs(&cfg, &view, &Default::default(), 1, 0)?;
        let split_sizing = Fitq2SplitWorkSizing::compute(DECODE_ROWS, latent_dim, topk, total, 1)?;
        let online_sizing = OnlinePullPlanSizing::compute_with_tp_for_cards(
            &view,
            latent_dim,
            cfg.moe.expert_hidden_dim,
            total,
            false,
            OnlinePullTopology {
                rtx_world: 1,
                spark_world: 1,
                routed_tp: 1,
            },
            1,
        )?;
        let online_cfg = Fitq2OnlineCacheAdmission {
            sizing: online_sizing.clone(),
            expert_codes: extract_online_expert_codes(&specs, &[sublayer]),
            start: Default::default(),
        };
        let cache = Fitq2PartialCacheAdmission {
            plan: StartupFillPlan {
                boundary: ExpertSwapBoundary::On,
                pinned_layer_count: 0,
                cached_remote_layer_count: 1,
                cached_expert_count: residents.len(),
                fill_order: vec![sublayer],
                layers: Vec::new(),
                planar_pools: Default::default(),
                ledger: Default::default(),
            },
            arena_layout: rank_arena_layout(0, "fitq2", &[&staging])?,
            card1: None,
            spark_pool_mode: SparkPoolMode::Complete,
            rtx_layers: vec![(sublayer, staging.clone())],
            partial_layer_ids: vec![sublayer],
            workspace_rows: ROWS,
            card_workspace: [0; 2],
            card_scratch: Vec::new(),
            split: split_sizing,
            online: Some(online_cfg.clone()),
            saved_use: None,
            reference_off_onboard_layers: 0,
            reference_off_arena_bytes: 0,
        };

        let sp_plans = plan_trunk_routed_staging(&cfg, &catalog, &view, 1, 0, true, order)?;
        let sp_plan = &sp_plans[&sublayer];
        let mut sink = HostArenaSink::new(sp_plan.arena_layout(format!("spark-{sublayer}"))?);
        stage_fitq2_routed_layer_to_sink(dir.path(), sp_plan, &mut sink)?;
        sink.verify_complete()?;
        let sp_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(sublayer), sp_plan)?;
        let sp_spec = build_fitq2_spark_export_spec(&sp_res, order)?;
        let mut sizes = Vec::with_capacity(sp_spec.experts.len());
        let mut payloads = BTreeMap::new();
        for (eid, exp) in sp_spec.experts.iter().enumerate() {
            let mut bytes = Vec::with_capacity(exp.total_bytes);
            for ext in &exp.extents {
                let src = sink.view_bytes(&ext.buffer_name)?;
                bytes.extend_from_slice(&src[ext.offset..ext.offset + ext.bytes]);
            }
            sizes.push(exp.total_bytes as u32);
            payloads.insert((sublayer as u32, eid as u32), bytes);
        }

        let int8 = fitq_prefill::Policy::Int8;
        let programs = RoutedPrograms {
            prefill: int8,
            decode: int8,
            c6_decode: false,
        };
        let package = tempfile::tempdir_in(fixture.directory())?;
        let root = package.path().join("rtx-tp1");
        write_slot_programs(&root, geometry, 1, catalog.routed.class, order, programs, false, ROWS)?;
        let directories: Vec<_> = programs
            .capacities(cuteafd_core::Exl3RowPolicy::for_geometry(geometry), ROWS)?
            .into_iter()
            .map(|capacity| root.join(programs.export(capacity)))
            .collect();
        let modules = install_cpu_slot_modules(&directories, geometry, 1, catalog.routed.class, 4)?;
        let workspace = RoutedExperts::plan_trunk_fitq2_workspace(
            &root, geometry, 1, ROWS, programs, order,
        )?;
        let shape = Shape {
            unit_rows: 256,
            waves: 2,
            context: 8192,
            slots: 16,
            decode_rows: DECODE_ROWS,
            host_prefix_bytes: 0,
            mtp: 0,
            kv: NemoChonkKvFormats::default(),
            core_mode: CoreNumericsMode::Bf16,
            packing: PackingMode::Unrestricted,
        };

        fn run_prefill<'r, 'a>(
            adapter: &Adapter<'r, 'a, ExpertsExec<'a>>,
            mode: &str,
            req: &mut scheduler::Placement,
            pool: &RefPagePool,
            count: usize,
        ) -> Result<()> {
            let tokens = vec![10u32; count];
            if mode == "packed" {
                let start = req.len;
                let mut draft = NemoChonkDraft::default();
                let mut seqs = [PrefillSeq {
                    placement: req,
                    tokens: &tokens,
                    start,
                    next: None,
                    draft: &mut draft,
                    neural: false,
                }];
                let outcomes = adapter.prefill_packed(&mut seqs, pool, &mut |_, _| Ok(Ok(())))?;
                assert_eq!(outcomes.len(), 1);
                outcomes.into_iter().next().unwrap()?;
            } else {
                adapter.prefill_device(req, &tokens, 1, pool)?;
            }
            // Behind every prefill, as the scheduler does.
            adapter.at_expert_boundary(Boundary::Land).map(drop)
        }

        // 1. EXPERT_SWAP_BOUNDARY=off (`partial = None`) and `static` (`partial.online = None`)
        //    are no-ops on both `prefill_device` and `prefill_packed`.
        for mode in ["device", "packed"] {
            let off_exec = ExpertsExec {
                library: &library,
                experts: RoutedExperts {
                    partial: None,
                    trunk: None,
                    spark: None,
                    mtp: None,
                },
                failed: None,
                meanwhile: None,
            };
            let adapter = Adapter::new_for_test(&cfg, off_exec, shape);
            assert!(adapter.execution().borrow().experts.online_expert_cache_telemetry().is_none());
            let mut pool = RefPagePool::new(64, PAGE_ROWS as usize);
            let mut req = adapter.placement(pool.alloc(4)?, 0);
            run_prefill(&adapter, mode, &mut req, &pool, 8)?;
            assert!(adapter.at_expert_boundary(Boundary::Idle)?.is_empty());
            adapter.require_live()?;
        }
        {
            let mut static_cache = cache.clone();
            static_cache.plan.boundary = ExpertSwapBoundary::Static;
            static_cache.online = None;
            let trunk = RoutedExperts::load_trunk_fitq2_partial(
                device, &cfg, &catalog, &view, &root, &static_cache, workspace, 1 << 30, None,
            )?;
            let partial = PartialExpertCache::new(
                &library,
                device,
                &cfg,
                DECODE_ROWS,
                &static_cache,
                &[],
                |sub| trunk.exl3_fitq2_swap_target(sub),
                vec![Box::new(trunk.exl3_immutable_weights()?)],
            )?;
            assert!(!partial.has_online());
            let static_exec = ExpertsExec {
                library: &library,
                experts: RoutedExperts {
                    partial: Some(partial),
                    trunk: Some(trunk),
                    spark: None,
                    mtp: None,
                },
                failed: None,
                meanwhile: None,
            };
            let adapter = Adapter::new_for_test(&cfg, static_exec, shape);
            let mut pool = RefPagePool::new(64, PAGE_ROWS as usize);
            let mut req = adapter.placement(pool.alloc(4)?, 0);
            run_prefill(&adapter, "device", &mut req, &pool, 8)?;
            run_prefill(&adapter, "packed", &mut req, &pool, 4)?;
            assert!(adapter.at_expert_boundary(Boundary::Idle)?.is_empty());
            adapter.require_live()?;
        }

        // 2. EXPERT_SWAP_BOUNDARY=on across `device`, `packed`, and `device_pinned`.
        for mode in ["device", "packed", "device_pinned", "decode"] {
            let trunk = RoutedExperts::load_trunk_fitq2_partial(
                device, &cfg, &catalog, &view, &root, &cache, workspace, 1 << 30, None,
            )?;
            let area_bytes = usize::try_from(online_sizing.card_pull(0)?.pull_area_logical_bytes)?;
            let area = Allocation::new(device, area_bytes, Tag::workspace("test.pull"))?;
            let card_ptr = (area.buffer.ptr.cast::<u8>(), area.buffer.bytes);
            let pull_catalog = Catalog::new(vec![(sublayer as u32, sizes.clone())]);
            let arena = Arc::new(TestArena::new());
            arena.word(pull_ring::ORDERS, pull_ring::EPOCH).store(1, Release);
            let copier = HostCopier {
                base: arena.base(),
                payloads: payloads.clone(),
                queued: Vec::new(),
                marked: 0,
            };
            // SAFETY: `arena` lives alongside `producer` inside `SingleSparkLink`.
            let mut producer = unsafe { Producer::new(arena.base(), copier, pull_catalog.clone()) }?;
            producer.step(0)?;
            let hold_data = Arc::new(AtomicBool::new(true));
            let data_seen = Arc::new(AtomicBool::new(false));
            let link = SingleSparkLink {
                arena,
                producer,
                heads: [0; pull_ring::HEAD_WORDS],
                card_ptr,
                hold_data: Arc::clone(&hold_data),
                data_seen: Arc::clone(&data_seen),
            };
            let stamps: &'static Stamps = Box::leak(Box::default());
            stamps.restart(0);
            let transport = PullTransport::start(
                link,
                vec![Box::new(DeviceAreaMemory(area))],
                &[pull_catalog],
                stamps,
                |_, _| {},
            )?;
            let pull_client = PullTransportClient::new(transport, 0, 1)?;

            let bitset_bytes = usize::try_from(cache.split.bitset_bytes)?;
            let mut host_bitsets = vec![0u8; bitset_bytes];
            for (word_idx, &word) in staging.resident_bitset().iter().enumerate() {
                host_bitsets[word_idx * 8..(word_idx + 1) * 8].copy_from_slice(&word.to_le_bytes());
            }
            let mut layers = BTreeMap::from([(sublayer, (0usize, false))]);
            let partial_entries = [(sublayer, &staging, 0usize)];
            let dest_owners: Vec<Vec<Box<dyn RepackDestOwner>>> =
                vec![vec![Box::new(trunk.exl3_immutable_weights()?)]];
            let online = OnlineStepDriver::start_multi_with_pull_for_test(
                "NemoChonk",
                &library,
                &[0],
                total,
                &partial_entries,
                SparkPoolMode::Complete,
                &online_cfg,
                Some(pull_client),
                |card, sub| {
                    ensure!(card == 0, "expected card 0, got {card}");
                    trunk.exl3_fitq2_swap_target(sub)
                },
                dest_owners,
                &mut host_bitsets,
                &mut layers,
            )?
            .context("expected online driver")?;
            let obs = online.observer();
            let bitset = Allocation::new(
                device,
                bitset_bytes,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META),
            )?;
            library.copy_h2d(bitset.buffer, &host_bitsets)?;
            let rtx_ids = Allocation::new(
                device,
                usize::try_from(cache.split.split_rtx_ids_bytes)?,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
            )?;
            let cold_masks = Allocation::new(
                device,
                usize::try_from(cache.split.split_cold_masks_bytes)?,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
            )?;
            let hot_latent = Allocation::new(
                device,
                usize::try_from(cache.split.split_hot_shared_bytes)?,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
            )?;
            let partial = PartialExpertCache {
                bitsets: vec![bitset],
                layers,
                max_rows: DECODE_ROWS,
                num_experts: total,
                topk,
                latent_dim,
                rtx_ids: vec![rtx_ids],
                cold_masks: vec![cold_masks],
                hot_latent,
                prefill: None,
                online: Some(online),
                fixed_use: None,
            };
            let exec = ExpertsExec {
                library: &library,
                experts: RoutedExperts {
                    partial: Some(partial),
                    trunk: Some(trunk),
                    spark: None,
                    mtp: None,
                },
                failed: None,
                meanwhile: None,
            };
            let adapter = Adapter::new_for_test(&cfg, exec, shape);

            // Seed hot decode demand for `cold_first` and order one pull via `tick_experts()`.
            let routes1 = [ExpertProtocolV2RouteEntry {
                row_index: 0,
                expert_id: cold_first as u32,
                gate_weight: 1.0,
            }];
            for _ in 0..8 {
                obs.record_masked_wave(sublayer, 1, &routes1, &[1]);
            }
            let t0 = adapter.tick_experts()?.context("online telemetry missing")?;
            assert_eq!(t0.swaps_requested, 1, "{mode}: expected initial pull");
            assert_eq!(t0.active_staging_slots, 1, "{mode}: staging slot occupied");
            assert_eq!(t0.swaps_committed, 0, "{mode}: pull still in flight");

            let deadline = Instant::now() + Duration::from_secs(5);
            while !data_seen.load(Acquire) {
                assert!(Instant::now() < deadline, "{mode}: pull thread never reached Op::Data");
                std::thread::yield_now();
            }
            if mode == "decode" {
                // A plain decode round: the expert lands while the step runs. The pump behind the step starts its repack, so the
                // tick at the end of the same round commits it.
                let mut pool = RefPagePool::new(64, PAGE_ROWS as usize);
                let mut req = adapter.placement(pool.alloc(4)?, 0);
                let swaps = || adapter.execution().borrow().experts.online_expert_cache_telemetry()
                    .map(|t| (t.repacks_started, t.swaps_committed));
                adapter.at_expert_boundary(Boundary::Hold)?;
                adapter.at_expert_boundary(Boundary::Pump)?;
                assert_eq!(swaps(), Some((0, 0)), "nothing has landed");
                let hold = Arc::clone(&hold_data);
                adapter.execution().borrow_mut().meanwhile = Some(Box::new(move |experts| {
                    hold.store(false, Release);
                    while experts.online_mut().unwrap().pulls_ended() == 0 {
                        assert!(Instant::now() < deadline, "the pull never ended");
                        std::thread::yield_now();
                    }
                }));
                adapter.verify_device(&mut [(&mut req, &[1])], false, &pool)?;
                assert_eq!(swaps(), Some((1, 0)), "a round holds the map");
                adapter.release_expert_map();
                adapter.at_expert_boundary(Boundary::Tick)?;
                assert_eq!(swaps(), Some((1, 1)), "the swap waits for another round");
                adapter.execution().borrow().experts.partial.as_ref().unwrap().drain_repack_shutdown()?;
                continue;
            }
            hold_data.store(false, Release);
            while adapter.execution().borrow_mut().experts.online_mut().unwrap().pulls_ended() == 0 {
                assert!(Instant::now() < deadline, "{mode}: the pull never ended");
                std::thread::yield_now();
            }

            // Queue decode demand for `cold_second`; prefill-only landings must leave it untouched.
            let routes2 = [ExpertProtocolV2RouteEntry {
                row_index: 0,
                expert_id: cold_second as u32,
                gate_weight: 1.0,
            }];
            for _ in 0..8 {
                obs.record_masked_wave(sublayer, 1, &routes2, &[1]);
            }

            let mut pool = RefPagePool::new(64, PAGE_ROWS as usize);
            let mut req = adapter.placement(pool.alloc(4)?, 0);
            if mode == "device_pinned" {
                adapter.at_expert_boundary(Boundary::Hold)?;
            }
            run_prefill(&adapter, mode, &mut req, &pool, 8)?;
            let t1 = adapter
                .execution()
                .borrow()
                .experts
                .online_expert_cache_telemetry()
                .context("telemetry missing after prefill 1")?;
            assert_eq!(t1.repacks_started, 1, "{mode}: prefill 1 must start async repack ({t1:?})");
            assert_eq!(t1.swaps_requested, 1, "{mode}: prefill 1 must not order new swaps");
            assert_eq!(t1.swaps_matured, 0, "{mode}: prefill 1 must not mature watches");
            assert_eq!(obs.buffered(sublayer, cold_second), 8, "{mode}: decode deltas untouched");

            run_prefill(&adapter, mode, &mut req, &pool, 4)?;
            let t2 = adapter
                .execution()
                .borrow()
                .experts
                .online_expert_cache_telemetry()
                .context("telemetry missing after prefill 2")?;
            assert_eq!(t2.active_staging_slots, 0, "{mode}: prefill 2 must free staging slot ({t2:?})");
            assert_eq!(t2.swaps_requested, 1, "{mode}: prefill 2 must not order new swaps");
            assert_eq!(t2.swaps_matured, 0, "{mode}: prefill 2 must not mature watches");
            assert_eq!(obs.buffered(sublayer, cold_second), 8, "{mode}: decode deltas untouched");
            if mode == "device_pinned" {
                assert_eq!(t2.ready_commits_pending, 1, "{mode}: pinned commit deferred");
                assert_eq!(t2.swaps_committed, 0, "{mode}: pinned round keeps map intact");
                assert_eq!(t2.current_epoch, 0, "{mode}: pinned round keeps epoch 0");
                assert_eq!(t2.swaps_deferred_by_pin, 1, "{mode}: pin deferral recorded");

                adapter.release_expert_map();
                run_prefill(&adapter, mode, &mut req, &pool, 4)?;
                let t3 = adapter
                    .execution()
                    .borrow()
                    .experts
                    .online_expert_cache_telemetry()
                    .context("telemetry missing after unpinned prefill")?;
                assert_eq!(t3.ready_commits_pending, 0, "{mode}: deferred commit drained");
                assert_eq!(t3.swaps_committed, 1, "{mode}: deferred swap committed");
                assert_eq!(t3.current_epoch, 1, "{mode}: epoch advanced on commit");
                assert_eq!(t3.swaps_requested, 1, "{mode}: no new swap ordered");
                assert_eq!(t3.swaps_matured, 0, "{mode}: no watch matured");
                assert_eq!(obs.buffered(sublayer, cold_second), 8, "{mode}: decode deltas untouched");
            } else {
                assert_eq!(t2.swaps_committed, 1, "{mode}: unpinned prefill committed swap ({t2:?})");
                assert_eq!(t2.current_epoch, 1, "{mode}: epoch advanced on commit");
                assert_eq!(t2.ready_commits_pending, 0, "{mode}: ready_commits drained");
            }

            // First ordering tick drains `cold_second`, orders swap 2, and leaves `swaps_matured == 0`
            // (watch starts on the ordering tick, not at the earlier `land_transfers` commit).
            let t_tick = adapter.tick_experts()?.context("telemetry missing after tick")?;
            assert_eq!(t_tick.swaps_matured, 0, "{mode}: watch starts on ordering tick");
            assert_eq!(obs.buffered(sublayer, cold_second), 0, "{mode}: ordering tick drains deltas");
            assert_eq!(t_tick.swaps_requested, 2, "{mode}: ordering tick orders second swap");

            // An error at any boundary stops the adapter.
            let failing = match mode { "device" => Boundary::Land, "packed" => Boundary::Pump, "device_pinned" => Boundary::Idle, _ => Boundary::Tick };
            assert!(adapter.at_expert_boundary(Boundary::Idle)?.wake.is_some(), "{mode}: an idle server waits for its transfers");
            adapter.execution().borrow_mut().experts.online_mut().unwrap().fail_next = Some("injected failure".into());
            let err = adapter.at_expert_boundary(failing).unwrap_err();
            assert!(format!("{err:#}").contains("injected failure"), "{failing:?}: {err:#}");
            assert!(adapter.require_live().is_err(), "{failing:?}: the adapter goes on after an error");
            for at in [Boundary::Idle, Boundary::Order] { assert!(adapter.at_expert_boundary(at).is_err(), "{at:?} of a stopped adapter"); }

            adapter
                .execution()
                .borrow()
                .experts
                .partial
                .as_ref()
                .unwrap()
                .drain_repack_shutdown()?;
            drop(adapter);
        }

        drop(modules);
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
        println!("{RAN}");
        Ok(())
    }
}
