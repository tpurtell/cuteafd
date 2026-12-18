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
        rtx::{whole::Whole, ExpertInput, Routes, RtxExpertLayer},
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
    spark_waves::WaveTicket,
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

/// Preload the compiled MXFP4 expert package inside `InventoryPhase::PreWeight` so
/// its CUDA module footprint is captured in the pre-weight sample.
pub fn preload_modules(native_lib: &Path, tp: usize) -> Result<Fp8Modules> {
    let dir = package_directory(native_lib, tp);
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
    /// Static package metadata query returning exact `scratch_bytes + output_bytes`
    /// with zero CUDA allocations, for exact placement admission before weight loading.
    pub fn plan_workspace_bytes(
        tensors: &Fp8ExpertTensors,
        native_lib: &Path,
        layer: usize,
        max_rows: usize,
    ) -> Result<u64> {
        ensure!(max_rows > 0, "NemoChonk MTP experts require positive max_rows");
        ensure!(tensors.has_layer(layer), "NemoChonk checkpoint lacks MTP expert layer {layer}");
        let dir = package_directory(native_lib, 1);
        let layer_tensors = tensors.for_coordinator().for_layer_metadata(layer)?;
        let (dir, _slicing) = fp8::exact_layout(&dir, &layer_tensors, 1, 0);
        // SAFETY: only trusted generated native packages are accepted by the service.
        let metadata = unsafe { cuteafd_ffi::fp8_moe::Fp8MoeMetadata::read(&dir) }
            .with_context(|| format!("reading NemoChonk MTP MXFP4 metadata {}", dir.display()))?;
        let (_, _, workspace_bytes) = cuteafd_loader_placement::serving_capacity::fp8moe_tp2_workspace(
            metadata.scratch_for(max_rows)?,
            tensors.shape().hidden,
            max_rows,
        )?;
        Ok(u64::try_from(workspace_bytes)?)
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
    ticket: WaveTicket,
}

/// Spark-hosted home for non-onboarded trunk routed MXFP4 sublayers (`SparkIngress::Fp8K32`).
pub struct SparkExperts<'a> {
    link: SparkLink<'a>,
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
    pub fn new(
        link: SparkLink<'a>,
        cfg: &NemoChonkConfig,
        placement_version: u64,
        decode_rows: usize,
        decode_handoff: usize,
        unit_rows: usize,
    ) -> Result<Self> {
        ensure!(placement_version > 0, "NemoChonk Spark requests need a positive placement version");
        ensure!(
            decode_rows > 0 && decode_handoff > 0 && decode_handoff <= decode_rows && unit_rows > 0,
            "NemoChonk Spark row bounds invalid (decode={decode_rows}, handoff={decode_handoff}, unit={unit_rows})"
        );
        let geometry = latent_geometry(cfg)?;
        Ok(Self {
            link,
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

    /// Quantize `[first_row..first_row + rows)` of BF16 `latent_in` into `wire_scratch`
    /// (`Fp8E4m3Ue8m0K32`) and send the latent Spark wave over device-driven RDMA/verbs.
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
        latent_in: Buffer,
        (ids, weights): (Buffer, Buffer),
        wire_scratch: Buffer,
        stream: *mut c_void,
    ) -> Result<SparkWave> {
        let dtype = self.geometry.wire_dtype(rows, kind)?;
        let bf16_stride = self.geometry.bf16_latent_row_bytes()?;
        let route_stride = self.geometry.topk * 4;
        let wire_stride = self.geometry.wire_row_bytes_for(dtype)?;

        let src = row_view(latent_in, first_row, rows, bf16_stride)?;
        let ids_slice = row_view(ids, first_row, rows, route_stride)?;
        let weights_slice = row_view(weights, first_row, rows, route_stride)?;
        let wire_out = row_view(wire_scratch, 0, rows, wire_stride)?;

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
        self.sequence = sequence;
        Ok(SparkWave {
            layer,
            first_row,
            rows,
            ticket,
        })
    }

    /// Land `wave` on `stream` (device wait) and FP32-reduce all Spark rank partials
    /// into `[wave.first_row..wave.first_row + wave.rows)` of `latent_out` (single BF16 round).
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
        unsafe { land_and_reduce_latent_wave(exchange, wave.ticket, dst, stream) }
    }

    /// Abort an unlanded Spark wave, releasing queued device waits and poisoning the exchange.
    pub fn abort_wave(&mut self, wave: SparkWave) {
        if let Ok(exchange) = self.link.exchange() {
            abort_latent_wave(exchange, wave.ticket);
        }
    }
}

/// Routed MXFP4 expert owners: optional onboarded RTX trunk prefix (`Whole`),
/// optional Spark-hosted trunk suffix (`SparkExperts`), and optional RTX MTP layer 0 (`MtpExperts`).
pub struct RoutedExperts<'a> {
    pub trunk: Option<Whole<'a>>,
    pub spark: Option<SparkExperts<'a>>,
    pub mtp: Option<MtpExperts<'a>>,
}

impl<'a> RoutedExperts<'a> {
    /// Static package metadata query returning exact `scratch_bytes + output_bytes`
    /// for onboarded trunk routed layers (`Whole::plan`), with zero CUDA allocations.
    pub fn plan_trunk_workspace_bytes(
        device: i32,
        tensors: &Fp8ExpertTensors,
        native_lib: &Path,
        sublayers: &[usize],
        max_rows: usize,
    ) -> Result<u64> {
        let dir = package_directory(native_lib, 1);
        let plan = Whole::plan(device, tensors, &dir, sublayers, max_rows)?;
        Ok(u64::try_from(plan.workspace_bytes)?)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_trunk(
        device: Device<'a>,
        tensors: &Fp8ExpertTensors,
        native_lib: &Path,
        sublayers: Vec<usize>,
        max_rows: usize,
        budget: usize,
        preloaded: Option<Fp8Modules>,
    ) -> Result<Whole<'a>> {
        let dir = package_directory(native_lib, 1);
        let whole = Whole::load_with_modules(device, tensors, &dir, sublayers, max_rows, budget, preloaded)?;
        ensure!(
            !whole.uses_fp8_input(),
            "NemoChonk coordinator RTX MXFP4 package must accept BF16 latent activations"
        );
        Ok(whole)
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

    /// Execute onboarded trunk routed MXFP4 experts for consolidated `sublayer`.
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
        let whole = self
            .trunk
            .as_mut()
            .with_context(|| format!("NemoChonk trunk routed sublayer {sublayer} not onboarded"))?;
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
