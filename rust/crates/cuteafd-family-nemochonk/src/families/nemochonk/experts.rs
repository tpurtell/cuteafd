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
    experts::{
        fp8::{self, Fp8Experts, Fp8Modules, Fp8Weights},
        rtx::{fp8moe::Fp8MoeTp2, whole::Whole, ExpertInput, Routes, RtxExpertLayer},
    },
    latent_moe::{
        abort_latent_wave, handoff_chunks, land_and_reduce_latent_wave, row_view, send_latent_wave,
        LatentExpertRoute, LatentMoeGeometry, LatentNormMode, LatentSparkSource,
    },
    memory::{
        device::{copy_device_ordered, Allocation, Device, DeviceOwner},
        Tag,
    },
    spark_intake::SparkLink,
    spark_waves::{RequestPlane, WaveTicket, IN_PLACE_MIN_BYTES},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::SparkIngress;
use cuteafd_ffi::{nemochonk::NemoChonkExpertInputQuant, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader_nemochonk::families::nemochonk::config::NemoChonkConfig;
use cuteafd_loader_placement::formats::fp8_experts::{ExpertFormat, Fp8ExpertTensors};
use cuteafd_transport::ExpertV2SourceKind;
use std::{
    ffi::c_void,
    ops::Range,
    path::{Path, PathBuf},
};

/// Resolve `<libdir>/fp8/fp8-nemochonk_{nano,flash}/tp<tp>` for the process expert geometry.
pub fn package_directory(native_lib: &Path, tp: usize) -> PathBuf {
    fp8::package_directory(native_lib, tp, ExpertFormat::Mxfp4)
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

/// An in-flight latent-space Spark wave covering `[first_row..first_row + rows)` of `layer`.
pub struct SparkWave {
    pub layer: usize,
    pub first_row: usize,
    pub rows: usize,
    pub slot: Option<usize>,
    ticket: WaveTicket,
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
    first_row: usize,
    slot: Option<usize>,
    wire_bytes: usize,
    slot_in_flight: &[bool],
    plane_len: Option<usize>,
) -> Result<WireDispatch> {
    if kind != ExpertV2SourceKind::Prefill || first_row != 0 {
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

/// Spark-hosted home for non-onboarded trunk routed MXFP4 sublayers (`SparkIngress::Fp8K32`).
pub struct SparkExperts<'a> {
    /// Declared FIRST so transport QP registrations drop before `_wire_alloc` frees.
    link: SparkLink<'a>,
    request_planes: Vec<RequestPlane>,
    slot_in_flight: Vec<bool>,
    _wire_alloc: Option<Allocation<'a>>,
    in_place_logged: bool,
    geometry: LatentMoeGeometry,
    layer_range: Range<usize>,
    placement_version: u64,
    decode_rows: usize,
    decode_handoff: usize,
    unit_rows: usize,
    sequence: u64,
}

/// Validated `shared::latent_moe::LatentMoeGeometry` for a NemoChonk config (`SparkIngress::Fp8K32`).
pub fn latent_geometry(cfg: &NemoChonkConfig) -> Result<LatentMoeGeometry> {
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
        ingress: SparkIngress::Fp8K32,
    };
    geometry.validate()?;
    Ok(geometry)
}

impl<'a> SparkExperts<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        link: SparkLink<'a>,
        cfg: &NemoChonkConfig,
        placement_version: u64,
        decode_rows: usize,
        decode_handoff: usize,
        unit_rows: usize,
        request_planes: Vec<RequestPlane>,
        wire_alloc: Option<Allocation<'a>>,
    ) -> Result<Self> {
        ensure!(placement_version > 0, "NemoChonk Spark requests need a positive placement version");
        ensure!(
            decode_rows > 0 && decode_handoff > 0 && decode_handoff <= decode_rows && unit_rows > 0,
            "NemoChonk Spark row bounds invalid (decode={decode_rows}, handoff={decode_handoff}, unit={unit_rows})"
        );
        ensure!(
            request_planes.is_empty() || wire_alloc.is_some(),
            "NemoChonk Spark retained RequestPlanes require an owned backing allocation"
        );
        let geometry = latent_geometry(cfg)?;
        let slot_in_flight = vec![false; request_planes.len()];
        Ok(Self {
            link,
            request_planes,
            slot_in_flight,
            _wire_alloc: wire_alloc,
            in_place_logged: false,
            geometry,
            layer_range: 0..cfg.n_layers,
            placement_version,
            decode_rows,
            decode_handoff,
            unit_rows,
            sequence: 0,
        })
    }

    pub fn link(&mut self) -> &mut SparkLink<'a> {
        &mut self.link
    }

    pub fn geometry(&self) -> LatentMoeGeometry {
        self.geometry
    }

    /// Quantize `[first_row..first_row + rows)` of BF16 `latent_in` into either a retained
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
        first_row: usize,
        rows: usize,
        kind: ExpertV2SourceKind,
        slot: Option<usize>,
        latent_in: Buffer,
        (ids, weights): (Buffer, Buffer),
        wire_scratch: Buffer,
        stream: *mut c_void,
    ) -> Result<SparkWave> {
        let dtype = self.geometry.wire_dtype(rows, kind)?;
        let bf16_stride = self.geometry.bf16_latent_row_bytes()?;
        let route_stride = self.geometry.topk * 4;
        let wire_stride = self.geometry.wire_row_bytes_for(dtype)?;
        let wire_bytes = rows
            .checked_mul(wire_stride)
            .context("NemoChonk Spark wire payload overflow")?;

        let src = row_view(latent_in, first_row, rows, bf16_stride)?;
        let ids_slice = row_view(ids, first_row, rows, route_stride)?;
        let weights_slice = row_view(weights, first_row, rows, route_stride)?;

        let plane_len = slot
            .and_then(|idx| self.request_planes.get(idx))
            .map(|plane| plane.slice().bytes);
        let dispatch = select_wire_dispatch(
            kind,
            first_row,
            slot,
            wire_bytes,
            &self.slot_in_flight,
            plane_len,
        )?;
        let wire_out = match dispatch {
            WireDispatch::InPlaceSlot { slot, .. } => {
                row_view(self.request_planes[slot].slice(), 0, rows, wire_stride)?
            }
            WireDispatch::StagedScratch => row_view(wire_scratch, 0, rows, wire_stride)?,
        };

        unsafe { quant.launch(rows, sm_count, src, wire_out, stream)? };

        let sequence = self
            .sequence
            .checked_add(1)
            .context("NemoChonk Spark request sequence overflow")?;
        let layout = self.geometry.route_staging(rows, dtype)?;
        let geom = self.geometry;
        let version = self.placement_version;
        let range = self.layer_range.clone();
        let max_rows = if kind == ExpertV2SourceKind::Prefill {
            self.unit_rows
        } else {
            self.decode_rows
        };
        let build = Box::new(move |routes, wire| {
            geom.build_request_with_dtype(
                version,
                layer,
                range.clone(),
                first_row,
                rows,
                max_rows,
                sequence,
                kind,
                dtype,
                routes,
                wire,
                true,
            )
        });
        let exchange = self.link.exchange()?;
        let link_in_place = exchange.in_place_requests();
        let (ticket, active_slot) = match dispatch {
            WireDispatch::InPlaceSlot { slot, expected_zero_copy } => {
                let plane = &self.request_planes[slot];
                let plane_offset = plane.offset();
                let region_bytes = plane.region().bytes;
                let ticket = unsafe {
                    send_latent_wave(
                        exchange,
                        rows,
                        kind,
                        layout,
                        [ids_slice, weights_slice],
                        LatentSparkSource::InPlace(plane),
                        stream,
                        build,
                    )?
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
            WireDispatch::StagedScratch => {
                let ticket = unsafe {
                    send_latent_wave(
                        exchange,
                        rows,
                        kind,
                        layout,
                        [ids_slice, weights_slice],
                        LatentSparkSource::Staged(wire_out),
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
            first_row,
            rows,
            slot: active_slot,
            ticket,
        })
    }

    /// Land `wave` on `stream` (device wait) and FP32-reduce all Spark rank partials
    /// into `[wave.first_row..wave.first_row + wave.rows)` of `latent_out` (single BF16 round).
    /// Releases the prefill slot's pre-write reuse fence only after `land` queues the device wait.
    ///
    /// # Safety
    /// `latent_out` is a disjoint BF16 latent buffer on `stream`'s device retained through completion.
    pub unsafe fn land_slice(
        &mut self,
        wave: SparkWave,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let bf16_stride = self.geometry.bf16_latent_row_bytes()?;
        let dst = row_view(latent_out, wave.first_row, wave.rows, bf16_stride)?;
        let exchange = self.link.exchange()?;
        unsafe { land_and_reduce_latent_wave(exchange, wave.ticket, dst, stream)? };
        if let Some(slot) = wave.slot {
            if let Some(in_flight) = self.slot_in_flight.get_mut(slot) {
                *in_flight = false;
            }
        }
        Ok(())
    }

    /// Abort an unlanded Spark wave, releasing queued device waits and poisoning the exchange.
    pub fn abort_wave(&mut self, wave: SparkWave) {
        if let Ok(exchange) = self.link.exchange() {
            abort_latent_wave(exchange, wave.ticket);
        }
    }
}

/// Onboarded RTX trunk MXFP4 expert owner: whole layers on 1 GPU or balanced TP2 halves on 2 GPUs.
pub enum TrunkExperts<'a> {
    Whole(Whole<'a>),
    Tp2(Box<[Fp8MoeTp2<'a>; 2]>),
}

impl<'a> TrunkExperts<'a> {
    pub fn layers(&self) -> &[usize] {
        match self {
            Self::Whole(w) => w.layers(),
            Self::Tp2(pair) => pair[0].layers(),
        }
    }

    pub fn workspace_bytes(&self) -> usize {
        match self {
            Self::Whole(w) => w.workspace_bytes(),
            Self::Tp2(pair) => pair[0].workspace_bytes(),
        }
    }
}

/// Routed MXFP4 expert owners: optional onboarded RTX trunk prefix (`Whole` on 1 GPU or
/// balanced `Fp8MoeTp2` pair on 2 GPUs), optional Spark-hosted trunk suffix (`SparkExperts`),
/// and optional RTX MTP layer 0 (`MtpExperts`) on `head_rank`.
pub struct RoutedExperts<'a> {
    pub trunk: Option<TrunkExperts<'a>>,
    pub spark: Option<SparkExperts<'a>>,
    pub mtp: Option<MtpExperts<'a>>,
}

impl<'a> RoutedExperts<'a> {
    /// Static package metadata query returning exact per-rank `scratch_bytes + output_bytes`
    /// for onboarded trunk routed layers (`Whole::plan` on 1 GPU, `Fp8MoeTp2::plan` on 2 GPUs),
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
        unsafe { mtp.prime(latent, ids, weights, latent_out, stream) }
    }

    /// Return the fixed persistent BF16 partial output buffer `[rows, latent_dim]` for TP2 `rank`.
    pub fn trunk_tp2_output(&self, rank: usize, rows: usize, latent_dim: usize) -> Result<Buffer> {
        ensure!(rank < 2, "NemoChonk TP2 trunk expert rank {rank} out of bounds");
        let Some(TrunkExperts::Tp2(pair)) = self.trunk.as_ref() else {
            bail!("NemoChonk TP2 trunk routed experts not onboarded as Fp8MoeTp2");
        };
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
        self.trunk
            .as_ref()
            .is_some_and(|w| w.layers().binary_search(&sublayer).is_ok())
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
            bail!("NemoChonk routed MXFP4 sublayer {sublayer} has neither an RTX nor a Spark owner")
        }
    }

    pub fn trunk_workspace_bytes(&self) -> usize {
        self.trunk.as_ref().map_or(0, |w| w.workspace_bytes())
    }

    pub fn mtp_workspace_bytes(&self) -> usize {
        self.mtp.as_ref().map_or(0, MtpExperts::workspace_bytes)
    }

    pub fn validate_trunk(&self, required_sublayers: &[usize]) -> Result<()> {
        for &sublayer in required_sublayers {
            let _ = self.route_sublayer(sublayer)?;
        }
        Ok(())
    }

    /// Dispatch a Spark-hosted trunk sublayer for `rows` (chunking automatically via
    /// `shared::latent_moe::handoff_chunks` if `rows` ever exceeds `decode_handoff`, returning
    /// the final in-flight `SparkWave` to overlap with `shared_experts`).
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
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<SparkWave> {
        let spark = self
            .spark
            .as_mut()
            .with_context(|| format!("NemoChonk routed sublayer {sublayer} requires Spark link"))?;
        let mut iter = handoff_chunks(
            kind,
            rows,
            spark.decode_rows,
            spark.decode_handoff,
            spark.unit_rows,
        )?
        .peekable();
        while let Some(range) = iter.next() {
            let wave = unsafe {
                spark.send_slice(
                    quant,
                    sm_count,
                    sublayer,
                    range.start,
                    range.len(),
                    kind,
                    slot,
                    latent_in,
                    routes,
                    wire_scratch,
                    stream,
                )?
            };
            if iter.peek().is_none() {
                return Ok(wave);
            }
            // Intermediate chunk in a multi-chunk decode handoff: land before reusing wire_scratch.
            unsafe { spark.land_slice(wave, latent_out, stream)? };
        }
        bail!("NemoChonk Spark dispatch produced zero handoff chunks for rows={rows}")
    }

    /// Send one single-wave Spark prefill request (`rows <= unit_rows`) without waiting.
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
        stream: *mut c_void,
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
        unsafe {
            spark.send_slice(
                quant,
                sm_count,
                sublayer,
                0,
                rows,
                ExpertV2SourceKind::Prefill,
                Some(slot),
                latent_in,
                routes,
                wire_scratch,
                stream,
            )
        }
    }

    /// Land `wave` on `stream` and reduce all Spark rank partials into `latent_out`.
    ///
    /// # Safety
    /// `latent_out` is a disjoint BF16 latent buffer on `stream`'s device retained through completion.
    pub unsafe fn land_spark(
        &mut self,
        wave: SparkWave,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let spark = self
            .spark
            .as_mut()
            .context("NemoChonk land_spark without Spark link")?;
        unsafe { spark.land_slice(wave, latent_out, stream) }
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
        sublayer: usize,
        rows: usize,
        latent_in: Buffer,
        ids: Buffer,
        weights: Buffer,
        latent_out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(TrunkExperts::Whole(whole)) = self.trunk.as_mut() else {
            bail!("NemoChonk TP1 trunk routed sublayer {sublayer} not onboarded as Whole");
        };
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

    /// Execute one rank's balanced TP2 half of onboarded trunk routed MXFP4 experts for
    /// consolidated `sublayer`, returning its BF16 partial `[rows, latent]` buffer on `rank`.
    ///
    /// # Safety
    /// All operand buffers are live on `rank`'s device and ordered on `stream`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run_trunk_tp2_rank(
        &mut self,
        rank: usize,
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
        let Some(TrunkExperts::Tp2(pair)) = self.trunk.as_mut() else {
            bail!("NemoChonk TP2 trunk routed sublayer {sublayer} not onboarded as Fp8MoeTp2");
        };
        let bytes = rows
            .checked_mul(latent_dim)
            .and_then(|n| n.checked_mul(2))
            .context("NemoChonk TP2 latent partial extent overflow")?;
        let owner = &mut pair[rank];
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
        unsafe { mtp.enqueue_routed(rows, latent_in, ids, weights, latent_out, stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::nemochonk::options::tests::flash_config;
    use cuteafd_loader_nemochonk::families::nemochonk::workspace;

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
                0,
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
                0,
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
            0,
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
                0,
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
            0,
            Some(0),
            wide_bytes,
            &in_flight,
            Some(slot_bytes),
        )
        .is_ok());

        // Decode, MtpVerify, non-zero first_row, or absent request planes always fall back to Staged.
        for (kind, first_row, slot, planes, cap) in [
            (ExpertV2SourceKind::Decode, 0, Some(0), &in_flight[..], Some(slot_bytes)),
            (ExpertV2SourceKind::MtpVerify, 0, Some(0), &in_flight[..], Some(slot_bytes)),
            (ExpertV2SourceKind::Prefill, 64, Some(0), &in_flight[..], Some(slot_bytes)),
            (ExpertV2SourceKind::Prefill, 0, None, &in_flight[..], Some(slot_bytes)),
            (ExpertV2SourceKind::Prefill, 0, Some(0), &[][..], None),
        ] {
            assert_eq!(
                select_wire_dispatch(kind, first_row, slot, small_bytes, planes, cap).unwrap(),
                WireDispatch::StagedScratch
            );
        }

        // Oversized wire payload past slot capacity fails closed.
        assert!(select_wire_dispatch(
            ExpertV2SourceKind::Prefill,
            0,
            Some(0),
            slot_bytes + 1,
            &in_flight,
            Some(slot_bytes),
        )
        .is_err());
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
        assert!(unsafe { build_request_planes(region, backing, slot_bytes, 4) }.is_err());
    }
}
