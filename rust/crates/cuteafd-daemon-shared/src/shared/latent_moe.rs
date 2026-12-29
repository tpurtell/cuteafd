//! Shared latent-dim MoE coordinator execution path.
//!
//! Families whose routed experts operate in a compressed latent dimension
//! (`expert_latent_dim < hidden`, e.g. Kimi K3 `7168 -> 3584`, HY4 Flash
//! `3072 -> 1536`, NemoChonk Nano `3072 -> 768` and Flash `5632 -> 1536`)
//! share the same coordinator sequence:
//!
//! ```text
//! route -> latent_down -> experts (onboarded RTX or Spark RequestPlane/SparkWaves)
//!       -> [complete reduction] -> optional routed_expert_norm -> latent_up
//!       -> combine with shared_ffn
//! ```
//!
//! Two composable layers live here:
//! 1. **Algebraic / reference chain** ([`LatentMoeOps`], [`forward_latent_moe`],
//!    [`forward_latent_moe_split`]): synchronous execution for layer chains and
//!    CPU reference oracles, supporting both shared-input (`routed_in == shared_in`)
//!    and split-input (`shortcut_moe_pos1`, where `routed_in` is pre-attention
//!    and `shared_in` is post-attention) blocks.
//! 2. **Two-phase GPU coordinator driver** ([`LatentCoordinator`],
//!    [`begin_latent_routed`], [`finish_latent_routed`], [`abort_latent_routed`],
//!    [`LatentWaveGuard`], [`run_latent_moe_layer`]):
//!    splits dispatch (`route -> latent_down -> onboarded or Spark wave`) from
//!    completion (`land_spark -> optional routed_expert_norm -> latent_up ->
//!    combine`) so the coordinator overlaps `shared_ffn` (Kimi K3) or block
//!    `L`'s mixer + `shared_ffn` (NemoChonk `shortcut_moe_pos1`) with in-flight
//!    Spark RDMA waves, while enforcing that `routed_expert_norm` NEVER executes
//!    on a partial before complete reduction and that any error/unwind before
//!    `land_spark` completes explicitly aborts/cancels the in-flight Spark wave.
//!
//! Wire sizing and Spark request/wave helpers ([`LatentMoeGeometry`],
//! [`LatentSparkSource`], [`send_latent_wave`], [`land_and_reduce_latent_wave`],
//! [`abort_latent_wave`], [`handoff_chunks`], [`row_view`]) parameterize the
//! latent transport contract over `ExpertGeometry.hidden = latent` without
//! family-specific copies.

use crate::shared::{
    experts::staging::RouteStaging,
    prefix::view,
    spark_waves::{BuildRequest, RequestPlane, WaveTicket, Waves},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::SparkIngress;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_transport::{
    protocol_v2::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
    ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
    ExpertV2Dtype, ExpertV2SourceKind, SparkSessionShape,
};
use std::ffi::c_void;

/// Where `routed_expert_norm` runs on the complete reduced latent sum.
///
/// Invariant: latent normalization NEVER executes on a per-rank partial; it
/// runs only after all onboarded or Spark partials have been reduced into the
/// complete latent sum, immediately before `latent_up`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatentNormMode {
    /// No latent RMSNorm before `routed_expert_up_proj` (e.g. HY4 Flash).
    None,
    /// `routed_expert_norm` is fused inside the family's `latent_up` stage
    /// after complete reduction (e.g. Kimi K3's `KimiLatent::up`).
    FusedInUp,
    /// `routed_expert_norm` runs as a standalone stage over the complete
    /// reduced latent sum before `latent_up` (e.g. NemoChonk, ERNIE 5.5 Flash).
    Separate,
}

/// Validated geometry and wire contract of a latent-dim MoE family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LatentMoeGeometry {
    /// Full model residual dimension (`D`).
    pub hidden: usize,
    /// Compressed routed-expert dimension (`expert_latent_dim <= hidden`).
    pub latent: usize,
    /// Total routed experts per MoE layer (`E`).
    pub experts: usize,
    /// Selected experts per token (`top_k <= E`).
    pub topk: usize,
    /// Whether and where `routed_expert_norm` runs over the complete latent sum.
    pub norm: LatentNormMode,
    /// Spark ingress activation format carried over the latent wire.
    pub ingress: SparkIngress,
}

impl LatentMoeGeometry {
    /// Validate invariants before computing row strides or building Spark requests.
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.hidden > 0 && self.latent > 0 && self.latent <= self.hidden,
            "invalid latent MoE dimensions: hidden={}, latent={}",
            self.hidden,
            self.latent
        );
        ensure!(
            self.experts > 0 && self.topk > 0 && self.topk <= self.experts,
            "invalid latent MoE routing: experts={}, topk={}",
            self.experts,
            self.topk
        );
        match self.ingress {
            SparkIngress::Fp8K32 | SparkIngress::Bf16Decode { .. } => {
                ensure!(
                    self.latent % 32 == 0,
                    "latent MoE FP8 K32 ingress requires latent ({}) to be a multiple of 32",
                    self.latent
                );
            }
            SparkIngress::Nvfp4 => {
                ensure!(
                    self.latent % 16 == 0,
                    "latent MoE NVFP4 ingress requires latent ({}) to be a multiple of 16",
                    self.latent
                );
            }
            SparkIngress::Bf16 | SparkIngress::Native => {}
        }
        Ok(())
    }

    /// One BF16 hidden-space row (`hidden * 2` bytes).
    pub fn bf16_hidden_row_bytes(self) -> Result<usize> {
        self.validate()?;
        self.hidden.checked_mul(2).context("latent MoE BF16 hidden row bytes overflow")
    }

    /// One BF16 latent-space row (`latent * 2` bytes, also the Spark BF16 reply row stride).
    pub fn bf16_latent_row_bytes(self) -> Result<usize> {
        self.validate()?;
        self.latent.checked_mul(2).context("latent MoE BF16 latent row bytes overflow")
    }

    /// One FP32 latent-space row (`latent * 4` bytes, e.g. local RTX expert partial stride).
    pub fn f32_latent_row_bytes(self) -> Result<usize> {
        self.validate()?;
        self.latent.checked_mul(4).context("latent MoE FP32 latent row bytes overflow")
    }

    /// One row of `u32` route expert IDs (`topk * 4` bytes).
    pub fn route_ids_row_bytes(self) -> Result<usize> {
        self.validate()?;
        self.topk.checked_mul(4).context("latent MoE route id row bytes overflow")
    }

    /// One row of `f32` route gate weights (`topk * 4` bytes).
    pub fn route_weights_row_bytes(self) -> Result<usize> {
        self.validate()?;
        self.topk.checked_mul(4).context("latent MoE route weight row bytes overflow")
    }

    /// Active wire activation dtype for a Spark wave of `rows` rows.
    ///
    /// Note: [`SparkIngress::Native`] has per-layer dtypes and must specify an
    /// explicit [`ExpertV2Dtype`] via [`Self::build_request_with_dtype`].
    pub fn wire_dtype(self, rows: usize, kind: ExpertV2SourceKind) -> Result<ExpertV2Dtype> {
        self.validate()?;
        match self.ingress {
            SparkIngress::Fp8K32 => Ok(ExpertV2Dtype::Fp8E4m3Ue8m0K32),
            SparkIngress::Bf16 => Ok(ExpertV2Dtype::Bf16),
            SparkIngress::Bf16Decode { rows: decode_cap } => {
                let is_decode = matches!(kind, ExpertV2SourceKind::Decode | ExpertV2SourceKind::MtpVerify);
                if is_decode && rows <= decode_cap as usize {
                    Ok(ExpertV2Dtype::Bf16)
                } else {
                    Ok(ExpertV2Dtype::Fp8E4m3Ue8m0K32)
                }
            }
            SparkIngress::Nvfp4 => Ok(ExpertV2Dtype::Nvfp4E2m1E4m3K16Amax),
            SparkIngress::Native => bail!(
                "SparkIngress::Native requires an explicit per-layer ExpertV2Dtype"
            ),
        }
    }

    /// Wire payload bytes for one latent activation row under `dtype`.
    pub fn wire_row_bytes_for(self, dtype: ExpertV2Dtype) -> Result<usize> {
        self.validate()?;
        dtype.row_bytes(self.latent)
    }

    /// Wire payload bytes for one latent activation row under this geometry's ingress.
    pub fn request_row_bytes(self, rows: usize, kind: ExpertV2SourceKind) -> Result<usize> {
        let dtype = self.wire_dtype(rows, kind)?;
        self.wire_row_bytes_for(dtype)
    }

    /// Full per-row Spark round-trip payload bytes:
    /// `request_row_bytes + topk * 8 (ids + f32 weights) + latent * 2 (BF16 reply)`.
    pub fn round_trip_row_bytes(self, dtype: ExpertV2Dtype) -> Result<usize> {
        let req = self.wire_row_bytes_for(dtype)?;
        let routes = self.topk.checked_mul(8).context("latent MoE route pair bytes overflow")?;
        let reply = self.bf16_latent_row_bytes()?;
        req.checked_add(routes)
            .and_then(|v| v.checked_add(reply))
            .context("latent MoE round-trip bytes overflow")
    }

    /// Build a [`RouteStaging`] descriptor for `rows` latent rows under `dtype`.
    pub fn route_staging(self, rows: usize, dtype: ExpertV2Dtype) -> Result<RouteStaging> {
        let row_bytes = self.wire_row_bytes_for(dtype)?;
        RouteStaging::new(rows, self.topk, row_bytes)
    }

    /// Build a masked [`RouteStaging`] descriptor reserving per-row `u32` cold-route mask bytes
    /// (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`, `#1520` §5.4) for `rows` latent rows under `dtype`.
    pub fn route_staging_masked(self, rows: usize, dtype: ExpertV2Dtype) -> Result<RouteStaging> {
        let row_bytes = self.wire_row_bytes_for(dtype)?;
        RouteStaging::with_masks(rows, self.topk, row_bytes)
    }

    /// Control bootstrap shape sized for the widest `rows`-row latent wave.
    pub fn bootstrap_shape(
        self,
        rows: usize,
        max_rows: usize,
        dtype: ExpertV2Dtype,
        compact_bf16: bool,
    ) -> Result<SparkSessionShape> {
        self.validate()?;
        ensure!(
            rows > 0 && rows <= max_rows,
            "latent MoE bootstrap rows {rows} outside 1..={max_rows}"
        );
        // Verify row byte stride against latent dim before constructing shape.
        let _ = self.wire_row_bytes_for(dtype)?;
        let mut shape = SparkSessionShape::new(
            u32::try_from(rows).context("latent MoE bootstrap rows overflow")?,
            u32::try_from(self.latent).context("latent MoE latent dim overflow")?,
            u32::try_from(self.topk).context("latent MoE topk overflow")?,
            dtype,
        )?;
        if compact_bf16 {
            shape.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        }
        Ok(shape)
    }

    /// Validate and assemble a latent-space [`ExpertProtocolV2Request`] for a
    /// contiguous `[first..first + rows)` slice of a wave.
    #[allow(clippy::too_many_arguments)]
    pub fn build_request_with_dtype(
        self,
        placement_version: u64,
        layer: usize,
        layer_range: std::ops::Range<usize>,
        first: usize,
        rows: usize,
        max_rows: usize,
        sequence: u64,
        kind: ExpertV2SourceKind,
        dtype: ExpertV2Dtype,
        routes: Vec<ExpertProtocolV2RouteEntry>,
        wire: bytes::Bytes,
        compact_bf16: bool,
    ) -> Result<ExpertProtocolV2Request> {
        self.validate()?;
        ensure!(
            layer_range.contains(&layer)
                && (1..=max_rows).contains(&rows)
                && first.checked_add(rows).is_some_and(|end| end <= max_rows)
                && sequence > 0,
            "latent MoE Spark request geometry or sequence invalid (layer={layer}, first={first}, rows={rows}, max_rows={max_rows}, seq={sequence})"
        );
        let expected_routes = rows.checked_mul(self.topk).context("latent MoE route count overflow")?;
        let _ = u32::try_from(expected_routes).context("latent MoE route table offset overflow")?;
        let route_count = u32::try_from(self.topk).context("latent MoE route count overflow")?;
        let max_expert = u32::try_from(self.experts).context("latent MoE expert count overflow")?;
        ensure!(
            routes.len() == expected_routes
                && routes
                    .iter()
                    .all(|r| r.expert_id < max_expert && r.gate_weight.is_finite() && r.gate_weight >= 0.0),
            "latent MoE Spark route outside E{}/K{} or invalid gate weight",
            self.experts,
            self.topk
        );
        let row_bytes = self.wire_row_bytes_for(dtype)?;
        let expected_wire = rows.checked_mul(row_bytes).context("latent MoE wire bytes overflow")?;
        ensure!(
            wire.len() == expected_wire,
            "latent MoE Spark wire payload length {} differs from expected {expected_wire}",
            wire.len()
        );
        let mut request = ExpertProtocolV2Request::new_bytes(
            sequence,
            placement_version,
            u32::try_from(layer).context("latent MoE layer id overflow")?,
            u32::try_from(self.latent).context("latent MoE latent dim overflow")?,
            dtype,
            (0..rows)
                .map(|row| ExpertProtocolV2RowDescriptor {
                    row_id: row as u64,
                    source_kind: kind,
                    source_request_id: sequence,
                    token_position: (first + row) as u64,
                    route_offset: (row * self.topk) as u32,
                    route_count,
                })
                .collect(),
            routes,
            wire,
        )?;
        if compact_bf16 {
            request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
        }
        Ok(request)
    }
}

/// Partition `rows` into disjoint Spark handoff slices honoring `decode_handoff`
/// for decode/verify requests and `unit` for prefill requests.
pub fn handoff_chunks(
    kind: ExpertV2SourceKind,
    rows: usize,
    decode_rows: usize,
    decode_handoff: usize,
    unit: usize,
) -> Result<impl Iterator<Item = std::ops::Range<usize>>> {
    let limit = if matches!(kind, ExpertV2SourceKind::Decode | ExpertV2SourceKind::MtpVerify) {
        ensure!(
            rows <= decode_rows,
            "latent Spark decode rows ({rows}) exceed coordinator admission ({decode_rows})"
        );
        decode_handoff
    } else {
        ensure!(
            rows <= unit,
            "latent Spark prefill rows ({rows}) exceed admitted unit ({unit})"
        );
        unit
    };
    ensure!(rows > 0 && limit > 0, "latent Spark handoff requires live rows and an admitted owner");
    Ok((0..rows).step_by(limit).map(move |first| first..first + limit.min(rows - first)))
}

/// Byte-sliced view of rows `[first..first + rows)` inside a contiguous row-major buffer.
pub fn row_view(
    buffer: CuteafdDeviceBuffer,
    first: usize,
    rows: usize,
    stride: usize,
) -> Result<CuteafdDeviceBuffer> {
    let offset = first.checked_mul(stride).context("latent MoE row offset overflow")?;
    let bytes = rows.checked_mul(stride).context("latent MoE row length overflow")?;
    view(buffer, offset, bytes)
}

/// Source of latent-dim expert activation rows sent over [`Waves`].
///
/// - Decode and speculative verify steps stay [`Self::Staged`] so they preserve
///   strict `spec == decode` bitwise invariance and release the source plane immediately.
/// - Wide prefill waves use [`Self::InPlace`] with a registered [`RequestPlane`]
///   so the NIC reads latent rows directly from GPU memory (`Waves::send_from`).
pub enum LatentSparkSource<'a> {
    Staged(CuteafdDeviceBuffer),
    InPlace(&'a RequestPlane),
}

/// Queue a latent-dim Spark expert wave on `exchange` using either host staging
/// ([`Waves::send`]) or GPUDirect in-place reads ([`Waves::send_from`]).
/// `combined_reply` must reflect the row origins applied by `build`.
///
/// # Safety
/// Same lifetime and stream-ordering preconditions as [`Waves::send`] and
/// [`Waves::send_from`]: `routes` (`[ids, weights]`) and the latent activation
/// buffer/plane must remain valid on `stream` until the wave completes or
/// terminal teardown drains the link.
#[allow(clippy::too_many_arguments)]
pub unsafe fn send_latent_wave(
    exchange: &mut Waves<'_>,
    rows: usize,
    combined_reply: bool,
    layout: RouteStaging,
    routes: [CuteafdDeviceBuffer; 2],
    source: LatentSparkSource<'_>,
    stream: *mut c_void,
    build: BuildRequest,
) -> Result<WaveTicket> {
    let payload_bytes = exchange.compact_payload(rows);
    match source {
        LatentSparkSource::Staged(wire) => {
            // SAFETY: caller upholds `Waves::send` buffer lifetime & stream ordering.
            unsafe {
                exchange.send(
                    rows,
                    payload_bytes,
                    layout,
                    [routes[0], routes[1], wire],
                    stream,
                    combined_reply,
                    build,
                )
            }
        }
        LatentSparkSource::InPlace(plane) => {
            // SAFETY: caller upholds `Waves::send_from` plane contract & stream ordering.
            unsafe {
                exchange.send_from(
                    rows,
                    payload_bytes,
                    layout,
                    routes,
                    plane,
                    stream,
                    combined_reply,
                    build,
                )
            }
        }
    }
}

/// Queue a masked latent-dim Spark expert wave on `exchange` carrying per-row `u32[rows]`
/// cold-route masks (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`, `#1520` §5.4).
/// `layout` must be constructed with [`LatentMoeGeometry::route_staging_masked`].
///
/// # Safety
/// As [`send_latent_wave`], plus `masks` is a live `rows * 4`-byte device buffer on `stream`'s
/// device written in `stream` order before this call.
#[allow(clippy::too_many_arguments)]
pub unsafe fn send_latent_wave_masked(
    exchange: &mut Waves<'_>,
    rows: usize,
    combined_reply: bool,
    layout: RouteStaging,
    routes: [CuteafdDeviceBuffer; 2],
    masks: CuteafdDeviceBuffer,
    source: LatentSparkSource<'_>,
    stream: *mut c_void,
    build: BuildRequest,
) -> Result<WaveTicket> {
    let payload_bytes = exchange.compact_payload(rows);
    match source {
        LatentSparkSource::Staged(wire) => {
            // SAFETY: caller upholds `Waves::send_masked` buffer lifetime & stream ordering.
            unsafe {
                exchange.send_masked(
                    rows,
                    payload_bytes,
                    layout,
                    [routes[0], routes[1], wire],
                    masks,
                    stream,
                    combined_reply,
                    build,
                )
            }
        }
        LatentSparkSource::InPlace(plane) => {
            // SAFETY: caller upholds `Waves::send_from_masked` plane contract & stream ordering.
            unsafe {
                exchange.send_from_masked(
                    rows,
                    payload_bytes,
                    layout,
                    routes,
                    masks,
                    plane,
                    stream,
                    combined_reply,
                    build,
                )
            }
        }
    }
}

/// Land an in-flight latent Spark wave on `stream` and reduce all rank partials
/// into `output` in latent space with FP32 accumulation and a single BF16
/// rounding.
///
/// Passes a null residual to [`Waves::reduce`] so hidden-space shared FFN
/// outputs never participate in latent-space reduction; optional
/// `routed_expert_norm` and `latent_up` must run ONLY after this returns.
///
/// # Safety
/// `output` must be a disjoint, admitted latent BF16 allocation of at least
/// `wave.rows() * latent * 2` bytes on the stream's device, retained through
/// stream completion.
pub unsafe fn land_and_reduce_latent_wave(
    exchange: &mut Waves<'_>,
    wave: WaveTicket,
    output: CuteafdDeviceBuffer,
    stream: *mut c_void,
) -> Result<()> {
    // SAFETY: forwarded from caller's `output`/stream contract with null residual.
    unsafe { land_and_reduce_latent_wave_with_residual(exchange, wave, None, output, stream) }
}

/// Like [`land_and_reduce_latent_wave`], optionally folding a BF16 latent-space `residual`
/// (e.g. partial-cached RTX hot-expert latent sum, `#1520` §5.4) into the FP32 Spark rank
/// reduction with a single final BF16 rounding into `output`.
///
/// # Safety
/// As [`land_and_reduce_latent_wave`], plus if `residual` is `Some(buf)`, `buf` must be a live
/// latent BF16 buffer of at least `wave.rows() * latent * 2` bytes on `stream`'s device populated
/// earlier on `stream` and retained through stream completion.
pub unsafe fn land_and_reduce_latent_wave_with_residual(
    exchange: &mut Waves<'_>,
    wave: WaveTicket,
    residual: Option<CuteafdDeviceBuffer>,
    output: CuteafdDeviceBuffer,
    stream: *mut c_void,
) -> Result<()> {
    struct ReleaseWaitsOnDrop<'a, 'b> {
        exchange: &'a mut Waves<'b>,
        armed: bool,
    }
    impl Drop for ReleaseWaitsOnDrop<'_, '_> {
        fn drop(&mut self) {
            if self.armed {
                self.exchange.release_waits();
            }
        }
    }
    let (slot, rows) = (wave.slot(), wave.rows());
    let mut guard = ReleaseWaitsOnDrop { exchange, armed: true };
    guard.exchange.land(wave, stream)?;
    let shared_ptr = residual.map_or(std::ptr::null(), |buf| buf.ptr.cast());
    // SAFETY: `land` ordered every rank plane before `stream`; `output` is a disjoint admitted
    // latent allocation and `shared_ptr` is either null or a live latent BF16 residual on `stream`.
    unsafe { guard.exchange.reduce(slot, shared_ptr, output.ptr.cast(), rows, stream) }?;
    guard.armed = false;
    Ok(())
}

/// Abort an unlanded latent Spark wave by releasing queued device waits and
/// poisoning `exchange` (`Waves::release_waits`) so no later wave can be
/// dispatched until link reset or terminal teardown.
pub fn abort_latent_wave(exchange: &mut Waves<'_>, wave: WaveTicket) {
    let _ = wave;
    exchange.release_waits();
}

// ---------------------------------------------------------------------------
// 1. Synchronous / algebraic latent MoE chain (layer chains & CPU oracles)
// ---------------------------------------------------------------------------

/// One routed selection per row: expert IDs and their renormalized weights.
#[derive(Debug, Clone, PartialEq)]
pub struct LatentRoutes {
    pub experts: Vec<u32>,
    pub weights: Vec<f32>,
}

/// Synchronous latent-MoE arithmetic implemented by a family's layer chain or
/// CPU reference oracle.
pub trait LatentMoeOps {
    type Rows;
    type Routes;

    /// Compute top-k expert IDs and renormalized gate weights from hidden-space `x`.
    fn route(&mut self, layer: usize, x: &Self::Rows) -> Result<Self::Routes>;
    /// `routed_expert_down_proj`: `hidden -> latent`.
    fn latent_down(&mut self, layer: usize, x: &Self::Rows) -> Result<Self::Rows>;
    /// Routed experts in latent space (onboarded or Spark dispatch + complete
    /// weighted sum reduction), returning the complete sum in latent space.
    fn experts(&mut self, layer: usize, latent: &Self::Rows, routes: &Self::Routes) -> Result<Self::Rows>;
    /// Standalone `routed_expert_norm` over the complete reduced latent sum.
    /// Called only when [`LatentNormMode::Separate`] is active.
    fn routed_expert_norm(&mut self, layer: usize, combined: &Self::Rows) -> Result<Self::Rows> {
        let _ = (layer, combined);
        bail!("LatentMoeOps::routed_expert_norm is required for LatentNormMode::Separate")
    }
    /// `routed_expert_up_proj`: `latent -> hidden` (also applies fused latent
    /// norm when [`LatentNormMode::FusedInUp`] is active).
    fn latent_up(&mut self, layer: usize, latent: &Self::Rows) -> Result<Self::Rows>;
    /// Shared dense FFN on `shared_in`.
    fn shared_ffn(&mut self, layer: usize, x: &Self::Rows) -> Result<Self::Rows>;
    /// Add routed output and shared output in hidden space.
    fn add(&mut self, routed: &Self::Rows, shared: &Self::Rows) -> Result<Self::Rows>;
}

/// Execute one latent MoE block when routed and shared branches read the same
/// normalized hidden input `x` (e.g. Kimi K3, HY4 Flash, NemoChonk Flash MTP):
/// `route -> latent_down -> experts -> [optional routed_expert_norm] -> latent_up -> shared_ffn -> add`.
pub fn forward_latent_moe<O: LatentMoeOps>(
    ops: &mut O,
    layer: usize,
    x: &O::Rows,
    norm: LatentNormMode,
) -> Result<O::Rows> {
    forward_latent_moe_split(ops, layer, x, x, norm)
}

/// Execute one latent MoE block with distinct routed (`routed_in`) and shared
/// (`shared_in`) hidden inputs (e.g. NemoChonk `shortcut_moe_pos1`, where
/// `routed_in` comes from the pre-attention shortcut norm and `shared_in` comes
/// from the post-attention FFN norm).
pub fn forward_latent_moe_split<O: LatentMoeOps>(
    ops: &mut O,
    layer: usize,
    routed_in: &O::Rows,
    shared_in: &O::Rows,
    norm: LatentNormMode,
) -> Result<O::Rows> {
    let routes = ops.route(layer, routed_in)?;
    let latent = ops.latent_down(layer, routed_in)?;
    let combined = ops.experts(layer, &latent, &routes)?;
    let post_combine = match norm {
        LatentNormMode::Separate => ops.routed_expert_norm(layer, &combined)?,
        LatentNormMode::None | LatentNormMode::FusedInUp => combined,
    };
    let routed = ops.latent_up(layer, &post_combine)?;
    let shared = ops.shared_ffn(layer, shared_in)?;
    ops.add(&routed, &shared)
}

// ---------------------------------------------------------------------------
// 2. Two-phase GPU coordinator driver (Kimi K3, NemoChonk, overlap & prefill)
// ---------------------------------------------------------------------------

/// Expert execution home for one layer of a latent-MoE coordinator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatentExpertRoute {
    /// Dense FFN layer (no router, no latent projections).
    Dense,
    /// Routed layer with routed experts bypassed (diagnostic/ablation mode).
    SkipRouted,
    /// Coordinator-onboarded RTX experts producing a complete latent sum locally.
    Onboarded,
    /// Remote Spark experts dispatched over `SparkWaves` / `RequestPlane`.
    Spark,
}

/// In-flight state held between [`begin_latent_routed`] and [`finish_latent_routed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LatentWaveKind<T> {
    /// Dense or skipped-routed layer: finish uses the shared/dense output directly.
    SharedOnly,
    /// Onboarded RTX experts have enqueued the complete latent sum.
    Onboarded,
    /// Spark wave in flight; must be landed and reduced before norm/up-proj.
    Spark(T),
}

/// Ticket binding one [`begin_latent_routed`] dispatch to its matching
/// [`finish_latent_routed`] (or [`abort_latent_routed`]) completion for `layer`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[must_use = "every dispatched latent wave must be finished or aborted"]
pub struct LatentWaveTicket<T> {
    pub layer: usize,
    pub kind: LatentWaveKind<T>,
}

impl<T> LatentWaveTicket<T> {
    /// Whether this layer executed routed experts (onboarded or Spark).
    pub fn has_routed(&self) -> bool {
        !matches!(self.kind, LatentWaveKind::SharedOnly)
    }

    /// Reference to the in-flight Spark wave ticket, if routed to Sparks.
    pub fn spark(&self) -> Option<&T> {
        match &self.kind {
            LatentWaveKind::Spark(ticket) => Some(ticket),
            LatentWaveKind::SharedOnly | LatentWaveKind::Onboarded => None,
        }
    }
}

/// Two-phase coordinator hooks for latent-dim MoE execution on GPU(s).
///
/// The shared driver ([`begin_latent_routed`] / [`finish_latent_routed`]) owns
/// the ordering contract:
/// 1. `route` runs before `latent_down`.
/// 2. `latent_down` feeds either `dispatch_onboarded` or `dispatch_spark`.
/// 3. Between `begin` and `finish`, the caller may overlap `shared_ffn`
///    (Kimi K3), block `L`'s mixer + `shared_ffn` (NemoChonk `shortcut_moe_pos1`),
///    or other prefill units (`PrefillHooks::send_experts` / `land_experts`).
/// 4. On `finish`, `land_spark` completes full latent reduction BEFORE optional
///    `routed_expert_norm` and `latent_up`, which run BEFORE
///    `combine_routed_and_shared`.
pub trait LatentCoordinator {
    /// Route outputs (e.g. device route IDs and weights buffers).
    type Routes;
    /// Latent activation output (e.g. BF16 latent plane or quantized FP8 K32 wire buffer).
    type LatentInput;
    /// Ticket returned by [`Self::dispatch_spark`], borrowed by
    /// [`Self::land_spark`], and consumed by [`Self::abort_spark`].
    type SparkTicket;

    /// Whether `routed_expert_norm` runs separately, fused in `latent_up`, or not at all.
    fn norm_mode(&self) -> LatentNormMode;

    /// Classify how `layer` executes its experts.
    fn expert_route(&self, layer: usize) -> Result<LatentExpertRoute>;

    /// Optional hook for [`LatentExpertRoute::SkipRouted`] (default no-op).
    fn on_skip_routed(&mut self, _layer: usize) -> Result<()> {
        Ok(())
    }

    /// Run router selection on the routed branch input for `layer`.
    fn route(&mut self, layer: usize, route: LatentExpertRoute) -> Result<Self::Routes>;

    /// Run `routed_expert_down_proj` (+ optional activation wire quantization)
    /// into latent space for `layer`.
    fn latent_down(&mut self, layer: usize, route: LatentExpertRoute) -> Result<Self::LatentInput>;

    /// Launch onboarded coordinator RTX experts and reduce partials into the
    /// complete latent sum buffer.
    fn dispatch_onboarded(
        &mut self,
        layer: usize,
        routes: Self::Routes,
        latent: Self::LatentInput,
    ) -> Result<()>;

    /// Dispatch latent rows + routes to Spark workers via `SparkWaves` /
    /// `RequestPlane` and return the wave ticket.
    fn dispatch_spark(
        &mut self,
        layer: usize,
        routes: Self::Routes,
        latent: Self::LatentInput,
    ) -> Result<Self::SparkTicket>;

    /// Prepare/collect the shared-FFN (or dense-FFN) branch output before
    /// combining (`has_routed == true` when routed experts ran).
    fn prepare_shared(&mut self, layer: usize, has_routed: bool) -> Result<()>;

    /// Land the Spark wave and reduce all rank partials into the complete
    /// latent sum buffer.
    ///
    /// Borrows `&Self::SparkTicket` so callers (including [`finish_latent_routed`])
    /// keep an unwind-safe [`LatentWaveGuard`] armed across landing and disarm
    /// it only once landing completes.
    fn land_spark(&mut self, layer: usize, ticket: &Self::SparkTicket) -> Result<()>;

    /// Abort/cancel an in-flight Spark wave (or poison the coordinator until
    /// link reset / terminal teardown) when an error or unwind prevents
    /// [`Self::land_spark`] from completing (e.g. a failure or panic in the
    /// [`run_latent_moe_layer`] overlap callback, [`Self::prepare_shared`],
    /// [`Self::land_spark`], or a mismatched finish layer).
    ///
    /// Implementations must release any queued Spark device waits (e.g.
    /// [`abort_latent_wave`] / [`Waves::release_waits`]) or drain the wave,
    /// refuse subsequent dispatches while the exchange is aborted, and be
    /// idempotent (safe to call even if `land_spark` already aborted/poisoned
    /// the lane before returning `Err` or unwinding).
    fn abort_spark(&mut self, layer: usize, ticket: Self::SparkTicket) -> Result<()>;

    /// Standalone `routed_expert_norm` over the complete reduced latent sum.
    /// Invoked strictly AFTER `dispatch_onboarded` or `land_spark`, and ONLY
    /// when `self.norm_mode() == LatentNormMode::Separate`.
    fn routed_expert_norm(&mut self, layer: usize) -> Result<()> {
        let _ = layer;
        bail!("LatentCoordinator::routed_expert_norm is required for LatentNormMode::Separate")
    }

    /// Project the (optionally normalized) complete latent sum back to hidden
    /// space (`routed_expert_up_proj`, plus any TP broadcast).
    fn latent_up(&mut self, layer: usize) -> Result<()>;

    /// Combine routed output and shared output into the block FFN output.
    fn combine_routed_and_shared(&mut self, layer: usize) -> Result<()>;

    /// Publish the shared/dense output directly when no routed experts ran.
    fn finalize_shared_only(&mut self, layer: usize) -> Result<()>;
}

/// Phase 1 of a latent-MoE coordinator layer:
/// `route -> latent_down -> onboarded or Spark expert dispatch`.
pub fn begin_latent_routed<C: LatentCoordinator>(
    coord: &mut C,
    layer: usize,
) -> Result<LatentWaveTicket<C::SparkTicket>> {
    let route = coord.expert_route(layer)?;
    let kind = match route {
        LatentExpertRoute::Dense => LatentWaveKind::SharedOnly,
        LatentExpertRoute::SkipRouted => {
            coord.on_skip_routed(layer)?;
            LatentWaveKind::SharedOnly
        }
        LatentExpertRoute::Onboarded => {
            let routes = coord.route(layer, route)?;
            let latent = coord.latent_down(layer, route)?;
            coord.dispatch_onboarded(layer, routes, latent)?;
            LatentWaveKind::Onboarded
        }
        LatentExpertRoute::Spark => {
            let routes = coord.route(layer, route)?;
            let latent = coord.latent_down(layer, route)?;
            let spark = coord.dispatch_spark(layer, routes, latent)?;
            LatentWaveKind::Spark(spark)
        }
    };
    Ok(LatentWaveTicket { layer, kind })
}

/// Abort any in-flight Spark wave held by `ticket` when an error prevents
/// [`finish_latent_routed`] from landing it.
///
/// No-op for [`LatentWaveKind::SharedOnly`] and [`LatentWaveKind::Onboarded`].
pub fn abort_latent_routed<C: LatentCoordinator>(
    coord: &mut C,
    ticket: LatentWaveTicket<C::SparkTicket>,
) -> Result<()> {
    if let LatentWaveKind::Spark(spark) = ticket.kind {
        coord.abort_spark(ticket.layer, spark)?;
    }
    Ok(())
}

fn abort_with_cause_err<C: LatentCoordinator>(
    coord: &mut C,
    ticket: LatentWaveTicket<C::SparkTicket>,
    cause: anyhow::Error,
) -> anyhow::Error {
    if let Err(abort_err) = abort_latent_routed(coord, ticket) {
        tracing::error!(
            cause = %format!("{cause:#}"),
            abort_error = %format!("{abort_err:#}"),
            "latent MoE Spark abort failed after layer error"
        );
        return cause.context(format!(
            "latent MoE Spark abort failed while unwinding error: {abort_err:#}"
        ));
    }
    cause
}

/// Unwind-safe RAII abort guard for a dispatched [`LatentWaveTicket`].
///
/// While armed, dropping this guard (including during panic unwinding) aborts
/// any in-flight Spark wave via [`abort_latent_routed`]. Disarm it with
/// [`Self::disarm`] only after overlap work completes or [`LatentCoordinator::land_spark`]
/// succeeds; use [`Self::abort_with_cause`] on error paths so any abort failure
/// is attached to the primary error.
#[must_use = "disarm LatentWaveGuard after overlap/landing completes or abort with cause"]
pub struct LatentWaveGuard<'a, C: LatentCoordinator> {
    coord: &'a mut C,
    ticket: Option<LatentWaveTicket<C::SparkTicket>>,
}

impl<'a, C: LatentCoordinator> LatentWaveGuard<'a, C> {
    /// Arm an unwind-safe abort guard over `ticket` bound to `coord`.
    pub fn new(coord: &'a mut C, ticket: LatentWaveTicket<C::SparkTicket>) -> Self {
        Self { coord, ticket: Some(ticket) }
    }

    /// Borrow the guarded coordinator while the abort guard remains armed.
    pub fn coord(&self) -> &C {
        self.coord
    }

    /// Mutably borrow the guarded coordinator while the abort guard remains armed.
    pub fn coord_mut(&mut self) -> &mut C {
        self.coord
    }

    /// Inspect the guarded ticket without disarming the guard.
    pub fn ticket(&self) -> &LatentWaveTicket<C::SparkTicket> {
        self.ticket.as_ref().expect("latent MoE wave guard already disarmed")
    }

    /// Disarm the guard and return the owned [`LatentWaveTicket`] without aborting.
    pub fn disarm(mut self) -> LatentWaveTicket<C::SparkTicket> {
        self.ticket.take().expect("latent MoE wave guard already disarmed")
    }

    /// Disarm the guard, explicitly abort any in-flight Spark wave, and return
    /// `cause` (with any abort failure attached as context).
    pub fn abort_with_cause(mut self, cause: anyhow::Error) -> anyhow::Error {
        let ticket = self.ticket.take().expect("latent MoE wave guard already disarmed");
        abort_with_cause_err(self.coord, ticket, cause)
    }
}

impl<C: LatentCoordinator> Drop for LatentWaveGuard<'_, C> {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take() {
            if let Err(abort_err) = abort_latent_routed(self.coord, ticket) {
                tracing::error!(
                    error = %format!("{abort_err:#}"),
                    "latent MoE Spark abort failed during panic unwinding"
                );
            }
        }
    }
}

/// Phase 2 of a latent-MoE coordinator layer:
/// `prepare_shared -> [land_spark] -> [optional routed_expert_norm over complete sum] -> latent_up -> combine`.
///
/// If `ticket.layer != layer`, [`LatentCoordinator::prepare_shared`], or
/// [`LatentCoordinator::land_spark`] fails (or unwinds) while a Spark wave is in
/// flight, [`LatentCoordinator::abort_spark`] runs before returning so no
/// unlanded Spark wave is dropped silently or leaves the coordinator reusable in
/// an inconsistent state.
pub fn finish_latent_routed<C: LatentCoordinator>(
    coord: &mut C,
    layer: usize,
    ticket: LatentWaveTicket<C::SparkTicket>,
) -> Result<()> {
    if ticket.layer != layer {
        let ticket_layer = ticket.layer;
        return Err(abort_with_cause_err(
            coord,
            ticket,
            anyhow::anyhow!(
                "latent MoE finish layer {layer} differs from dispatched ticket layer {ticket_layer}"
            ),
        ));
    }
    let has_routed = ticket.has_routed();
    let guard = LatentWaveGuard::new(coord, ticket);
    if let Err(err) = guard.coord.prepare_shared(layer, has_routed) {
        return Err(guard.abort_with_cause(err));
    }
    let land_result = if let Some(spark) = guard.ticket.as_ref().and_then(LatentWaveTicket::spark) {
        guard.coord.land_spark(layer, spark)
    } else {
        Ok(())
    };
    if let Err(err) = land_result {
        return Err(guard.abort_with_cause(err));
    }
    let ticket = guard.disarm();
    match ticket.kind {
        LatentWaveKind::SharedOnly => coord.finalize_shared_only(layer),
        LatentWaveKind::Onboarded | LatentWaveKind::Spark(_) => {
            if coord.norm_mode() == LatentNormMode::Separate {
                coord.routed_expert_norm(layer)?;
            }
            coord.latent_up(layer)?;
            coord.combine_routed_and_shared(layer)
        }
    }
}

/// Run a complete latent-MoE coordinator layer with `between` executing in the
/// overlap window between routed dispatch and completion (e.g. `shared_ffn` or
/// `shortcut_moe_pos1` mixer + `shared_ffn`).
///
/// If `between` fails (or unwinds) after Spark dispatch, [`LatentCoordinator::abort_spark`]
/// runs before returning so the in-flight Spark wave is explicitly cancelled/aborted
/// (or the coordinator poisoned until reset/terminal teardown).
pub fn run_latent_moe_layer<C: LatentCoordinator>(
    coord: &mut C,
    layer: usize,
    between: impl FnOnce(&mut C) -> Result<()>,
) -> Result<()> {
    let ticket = begin_latent_routed(coord, layer)?;
    let guard = LatentWaveGuard::new(coord, ticket);
    if let Err(err) = between(guard.coord) {
        return Err(guard.abort_with_cause(err));
    }
    let ticket = guard.disarm();
    finish_latent_routed(coord, layer, ticket)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kimi_k3_geometry() -> LatentMoeGeometry {
        LatentMoeGeometry {
            hidden: 7168,
            latent: 3584,
            experts: 896,
            topk: 16,
            norm: LatentNormMode::FusedInUp,
            ingress: SparkIngress::Fp8K32,
        }
    }

    fn nemochonk_nano_geometry(ingress: SparkIngress) -> LatentMoeGeometry {
        LatentMoeGeometry {
            hidden: 3072,
            latent: 768,
            experts: 512,
            topk: 10,
            norm: LatentNormMode::Separate,
            ingress,
        }
    }

    fn nemochonk_flash_geometry(ingress: SparkIngress) -> LatentMoeGeometry {
        LatentMoeGeometry {
            hidden: 5632,
            latent: 1536,
            experts: 512,
            topk: 10,
            norm: LatentNormMode::Separate,
            ingress,
        }
    }

    #[test]
    fn latent_wire_and_round_trip_bytes_match_rfc_and_kimi_contracts() -> Result<()> {
        // Kimi K3 (7168 -> 3584, E=896, K=16, FP8 K32)
        let kimi = kimi_k3_geometry();
        assert_eq!(kimi.bf16_hidden_row_bytes()?, 14_336);
        assert_eq!(kimi.bf16_latent_row_bytes()?, 7_168);
        assert_eq!(kimi.f32_latent_row_bytes()?, 14_336);
        assert_eq!(kimi.request_row_bytes(64, ExpertV2SourceKind::Decode)?, 3_696);
        assert_eq!(kimi.route_ids_row_bytes()?, 64);
        assert_eq!(kimi.route_weights_row_bytes()?, 64);
        assert_eq!(kimi.round_trip_row_bytes(ExpertV2Dtype::Fp8E4m3Ue8m0K32)?, 3_696 + 128 + 7_168);

        // NemoChonk Nano (3072 -> 768, E=512, K=10): RFC §1.2 exact byte figures.
        let nano_fp8 = nemochonk_nano_geometry(SparkIngress::Fp8K32);
        let nano_bf16 = nemochonk_nano_geometry(SparkIngress::Bf16);
        assert_eq!(nano_bf16.bf16_hidden_row_bytes()?, 6_144);
        assert_eq!(nano_bf16.request_row_bytes(64, ExpertV2SourceKind::Decode)?, 1_536);
        assert_eq!(nano_fp8.request_row_bytes(64, ExpertV2SourceKind::Decode)?, 792);
        assert_eq!(nano_bf16.round_trip_row_bytes(ExpertV2Dtype::Bf16)?, 3_152);
        assert_eq!(nano_fp8.round_trip_row_bytes(ExpertV2Dtype::Fp8E4m3Ue8m0K32)?, 2_408);

        // NemoChonk Flash (5632 -> 1536, E=512, K=10): RFC §1.2 exact byte figures.
        let flash_fp8 = nemochonk_flash_geometry(SparkIngress::Fp8K32);
        let flash_bf16 = nemochonk_flash_geometry(SparkIngress::Bf16);
        assert_eq!(flash_bf16.bf16_hidden_row_bytes()?, 11_264);
        assert_eq!(flash_bf16.request_row_bytes(64, ExpertV2SourceKind::Decode)?, 3_072);
        assert_eq!(flash_fp8.request_row_bytes(64, ExpertV2SourceKind::Decode)?, 1_584);
        assert_eq!(flash_bf16.round_trip_row_bytes(ExpertV2Dtype::Bf16)?, 6_224);
        assert_eq!(flash_fp8.round_trip_row_bytes(ExpertV2Dtype::Fp8E4m3Ue8m0K32)?, 4_736);

        // Invalid geometries fail closed.
        for bad in [
            LatentMoeGeometry { hidden: 0, ..nano_fp8 },
            LatentMoeGeometry { latent: 0, ..nano_fp8 },
            LatentMoeGeometry { latent: 4096, ..nano_fp8 }, // latent > hidden
            LatentMoeGeometry { latent: 770, ..nano_fp8 },  // not multiple of 32 for Fp8K32
            LatentMoeGeometry { experts: 0, ..nano_fp8 },
            LatentMoeGeometry { topk: 0, ..nano_fp8 },
            LatentMoeGeometry { topk: 513, ..nano_fp8 },
        ] {
            assert!(bad.validate().is_err(), "expected invalid geometry rejection for {bad:?}");
        }
        Ok(())
    }

    #[test]
    fn forward_latent_moe_respects_norm_modes_and_split_shortcut_inputs() -> Result<()> {
        #[derive(Default)]
        struct TraceOps {
            calls: Vec<String>,
            implement_norm: bool,
        }
        impl LatentMoeOps for TraceOps {
            type Rows = String;
            type Routes = String;
            fn route(&mut self, layer: usize, x: &String) -> Result<String> {
                self.calls.push(format!("route({layer},{x})"));
                Ok(format!("r{layer}"))
            }
            fn latent_down(&mut self, layer: usize, x: &String) -> Result<String> {
                self.calls.push(format!("down({layer},{x})"));
                Ok(format!("d{layer}"))
            }
            fn experts(&mut self, layer: usize, latent: &String, routes: &String) -> Result<String> {
                self.calls.push(format!("experts({layer},{latent},{routes})"));
                Ok(format!("e{layer}"))
            }
            fn routed_expert_norm(&mut self, layer: usize, combined: &String) -> Result<String> {
                ensure!(self.implement_norm, "norm not enabled");
                self.calls.push(format!("norm({layer},{combined})"));
                Ok(format!("n({combined})"))
            }
            fn latent_up(&mut self, layer: usize, latent: &String) -> Result<String> {
                self.calls.push(format!("up({layer},{latent})"));
                Ok(format!("u({latent})"))
            }
            fn shared_ffn(&mut self, layer: usize, x: &String) -> Result<String> {
                self.calls.push(format!("shared({layer},{x})"));
                Ok(format!("s({x})"))
            }
            fn add(&mut self, routed: &String, shared: &String) -> Result<String> {
                self.calls.push(format!("add({routed},{shared})"));
                Ok(format!("{routed}+{shared}"))
            }
        }

        // Kimi K3 style: single input, norm fused in latent_up.
        let mut kimi = TraceOps::default();
        let out = forward_latent_moe(&mut kimi, 1, &"x".into(), LatentNormMode::FusedInUp)?;
        assert_eq!(out, "u(e1)+s(x)");
        assert_eq!(
            kimi.calls,
            ["route(1,x)", "down(1,x)", "experts(1,d1,r1)", "up(1,e1)", "shared(1,x)", "add(u(e1),s(x))"]
        );

        // HY4 Flash style: single input, no latent norm.
        let mut hy4 = TraceOps::default();
        let out = forward_latent_moe(&mut hy4, 2, &"x".into(), LatentNormMode::None)?;
        assert_eq!(out, "u(e2)+s(x)");
        assert_eq!(
            hy4.calls,
            ["route(2,x)", "down(2,x)", "experts(2,d2,r2)", "up(2,e2)", "shared(2,x)", "add(u(e2),s(x))"]
        );

        // NemoChonk shortcut_moe_pos1 style: distinct routed_in (pre-attn) & shared_in (post-attn), separate norm.
        let mut nemo = TraceOps { calls: vec![], implement_norm: true };
        let out = forward_latent_moe_split(
            &mut nemo,
            3,
            &"shortcut_in".into(),
            &"ffn_in".into(),
            LatentNormMode::Separate,
        )?;
        assert_eq!(out, "u(n(e3))+s(ffn_in)");
        assert_eq!(
            nemo.calls,
            [
                "route(3,shortcut_in)",
                "down(3,shortcut_in)",
                "experts(3,d3,r3)",
                "norm(3,e3)",
                "up(3,n(e3))",
                "shared(3,ffn_in)",
                "add(u(n(e3)),s(ffn_in))"
            ]
        );

        // Separate norm mode fails closed if norm is not implemented.
        let mut missing_norm = TraceOps { calls: vec![], implement_norm: false };
        assert!(forward_latent_moe(&mut missing_norm, 3, &"x".into(), LatentNormMode::Separate).is_err());
        Ok(())
    }

    struct MockCoordinator {
        mode: LatentNormMode,
        route: LatentExpertRoute,
        calls: Vec<String>,
        in_flight: Vec<usize>,
        aborted: Vec<(usize, usize)>,
        poisoned: bool,
        fail_prepare_shared: bool,
        panic_prepare_shared: bool,
        fail_land_spark: bool,
        panic_land_spark: bool,
        land_aborts_internally: bool,
        fail_abort: bool,
    }

    impl MockCoordinator {
        fn new(mode: LatentNormMode, route: LatentExpertRoute) -> Self {
            Self {
                mode,
                route,
                calls: vec![],
                in_flight: vec![],
                aborted: vec![],
                poisoned: false,
                fail_prepare_shared: false,
                panic_prepare_shared: false,
                fail_land_spark: false,
                panic_land_spark: false,
                land_aborts_internally: false,
                fail_abort: false,
            }
        }
    }

    impl LatentCoordinator for MockCoordinator {
        type Routes = &'static str;
        type LatentInput = &'static str;
        type SparkTicket = usize;

        fn norm_mode(&self) -> LatentNormMode { self.mode }
        fn expert_route(&self, _layer: usize) -> Result<LatentExpertRoute> {
            ensure!(!self.poisoned, "mock coordinator poisoned after aborted Spark wave");
            Ok(self.route)
        }
        fn on_skip_routed(&mut self, layer: usize) -> Result<()> {
            self.calls.push(format!("skip_route({layer})"));
            Ok(())
        }
        fn route(&mut self, layer: usize, _route: LatentExpertRoute) -> Result<&'static str> {
            self.calls.push(format!("route({layer})"));
            Ok("routes")
        }
        fn latent_down(&mut self, layer: usize, _route: LatentExpertRoute) -> Result<&'static str> {
            self.calls.push(format!("latent_down({layer})"));
            Ok("latent")
        }
        fn dispatch_onboarded(&mut self, layer: usize, _routes: &'static str, _latent: &'static str) -> Result<()> {
            self.calls.push(format!("onboarded({layer})"));
            Ok(())
        }
        fn dispatch_spark(&mut self, layer: usize, _routes: &'static str, _latent: &'static str) -> Result<usize> {
            ensure!(!self.poisoned, "mock coordinator poisoned after aborted Spark wave");
            let ticket = layer * 10 + 1;
            self.in_flight.push(ticket);
            self.calls.push(format!("send_spark({layer})"));
            Ok(ticket)
        }
        fn prepare_shared(&mut self, layer: usize, has_routed: bool) -> Result<()> {
            self.calls.push(format!("prepare_shared({layer},{has_routed})"));
            if self.panic_prepare_shared {
                panic!("injected prepare_shared panic");
            }
            ensure!(!self.fail_prepare_shared, "injected prepare_shared failure");
            Ok(())
        }
        fn land_spark(&mut self, layer: usize, ticket: &usize) -> Result<()> {
            ensure!(!self.poisoned, "mock coordinator poisoned after aborted Spark wave");
            ensure!(self.in_flight.first() == Some(ticket), "unexpected Spark ticket order");
            self.calls.push(format!("land_spark({layer},{ticket})"));
            if self.panic_land_spark {
                if self.land_aborts_internally {
                    self.poisoned = true;
                    self.in_flight.retain(|t| t != ticket);
                    self.aborted.push((layer, *ticket));
                    self.calls.push(format!("internal_abort({layer},{ticket})"));
                }
                panic!("injected land_spark panic");
            }
            if self.fail_land_spark {
                if self.land_aborts_internally {
                    self.poisoned = true;
                    self.in_flight.retain(|t| t != ticket);
                    self.aborted.push((layer, *ticket));
                    self.calls.push(format!("internal_abort({layer},{ticket})"));
                }
                bail!("injected land_spark failure");
            }
            self.in_flight.remove(0);
            Ok(())
        }
        fn abort_spark(&mut self, layer: usize, ticket: usize) -> Result<()> {
            if self.poisoned && self.in_flight.is_empty() {
                // Idempotent no-op when already aborted/poisoned (e.g. lane-level landing guard).
                self.calls.push(format!("abort_spark_noop({layer},{ticket})"));
                return Ok(());
            }
            self.poisoned = true;
            self.in_flight.retain(|&t| t != ticket);
            self.aborted.push((layer, ticket));
            self.calls.push(format!("abort_spark({layer},{ticket})"));
            ensure!(!self.fail_abort, "injected abort_spark failure");
            Ok(())
        }
        fn routed_expert_norm(&mut self, layer: usize) -> Result<()> {
            self.calls.push(format!("routed_norm({layer})"));
            Ok(())
        }
        fn latent_up(&mut self, layer: usize) -> Result<()> {
            self.calls.push(format!("latent_up({layer})"));
            Ok(())
        }
        fn combine_routed_and_shared(&mut self, layer: usize) -> Result<()> {
            self.calls.push(format!("combine({layer})"));
            Ok(())
        }
        fn finalize_shared_only(&mut self, layer: usize) -> Result<()> {
            self.calls.push(format!("shared_only({layer})"));
            Ok(())
        }
    }

    #[test]
    fn coordinator_enforces_complete_reduction_before_norm_and_supports_shortcut_overlap() -> Result<()> {
        // 1. NemoChonk Flash Spark with intra-block shortcut_moe_pos1 overlap and Separate norm.
        let mut flash_spark = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        run_latent_moe_layer(&mut flash_spark, 5, |c| {
            c.calls.push("mixer(5)".into());
            c.calls.push("shared_ffn(5)".into());
            Ok(())
        })?;
        assert!(flash_spark.in_flight.is_empty() && !flash_spark.poisoned);
        assert_eq!(
            flash_spark.calls,
            [
                "route(5)",
                "latent_down(5)",
                "send_spark(5)",
                "mixer(5)",
                "shared_ffn(5)",
                "prepare_shared(5,true)",
                "land_spark(5,51)",
                "routed_norm(5)",
                "latent_up(5)",
                "combine(5)",
            ]
        );
        // Critical invariant: routed_norm strictly follows land_spark!
        let land_idx = flash_spark.calls.iter().position(|c| c == "land_spark(5,51)").unwrap();
        let norm_idx = flash_spark.calls.iter().position(|c| c == "routed_norm(5)").unwrap();
        let up_idx = flash_spark.calls.iter().position(|c| c == "latent_up(5)").unwrap();
        assert!(land_idx < norm_idx && norm_idx < up_idx);

        // 2. NemoChonk Nano Onboarded with Separate norm.
        let mut nano_onboard = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Onboarded);
        run_latent_moe_layer(&mut nano_onboard, 2, |c| {
            c.calls.push("shared_ffn(2)".into());
            Ok(())
        })?;
        assert_eq!(
            nano_onboard.calls,
            [
                "route(2)",
                "latent_down(2)",
                "onboarded(2)",
                "shared_ffn(2)",
                "prepare_shared(2,true)",
                "routed_norm(2)",
                "latent_up(2)",
                "combine(2)",
            ]
        );

        // 3. Kimi K3 Spark with FusedInUp norm (no separate routed_norm call).
        let mut kimi_spark = MockCoordinator::new(LatentNormMode::FusedInUp, LatentExpertRoute::Spark);
        run_latent_moe_layer(&mut kimi_spark, 7, |c| {
            c.calls.push("shared_ffn(7)".into());
            Ok(())
        })?;
        assert!(kimi_spark.in_flight.is_empty() && !kimi_spark.poisoned);
        assert_eq!(
            kimi_spark.calls,
            [
                "route(7)",
                "latent_down(7)",
                "send_spark(7)",
                "shared_ffn(7)",
                "prepare_shared(7,true)",
                "land_spark(7,71)",
                "latent_up(7)",
                "combine(7)",
            ]
        );

        // 4. HY4 Flash Onboarded with None norm (no routed_norm call).
        let mut hy4_onboard = MockCoordinator::new(LatentNormMode::None, LatentExpertRoute::Onboarded);
        run_latent_moe_layer(&mut hy4_onboard, 4, |_| Ok(()))?;
        assert!(!hy4_onboard.calls.iter().any(|c| c.starts_with("routed_norm")));

        // 5. Dense and SkipRouted finish via shared-only path.
        let mut dense = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Dense);
        run_latent_moe_layer(&mut dense, 0, |c| { c.calls.push("dense_ffn(0)".into()); Ok(()) })?;
        assert_eq!(dense.calls, ["dense_ffn(0)", "prepare_shared(0,false)", "shared_only(0)"]);

        let mut skipped = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::SkipRouted);
        run_latent_moe_layer(&mut skipped, 1, |c| { c.calls.push("shared_ffn(1)".into()); Ok(()) })?;
        assert_eq!(skipped.calls, ["skip_route(1)", "shared_ffn(1)", "prepare_shared(1,false)", "shared_only(1)"]);

        // 6. Layer mismatch on finish aborts the dispatched Spark wave and poisons the coordinator.
        let mut mismatch = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        let ticket = begin_latent_routed(&mut mismatch, 3)?;
        assert!(finish_latent_routed(&mut mismatch, 4, ticket).is_err());
        assert_eq!(mismatch.aborted, [(3, 31)]);
        assert!(mismatch.in_flight.is_empty() && mismatch.poisoned);
        assert!(begin_latent_routed(&mut mismatch, 3).is_err());
        Ok(())
    }

    #[test]
    fn spark_wave_aborts_and_poisons_coordinator_on_overlap_and_prepare_shared_errors() -> Result<()> {
        // 1. Overlap callback failure after Spark dispatch aborts the in-flight wave and poisons reuse.
        let mut overlap_err = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        let err = run_latent_moe_layer(&mut overlap_err, 5, |c| {
            c.calls.push("mixer(5)".into());
            bail!("overlap mixer failed");
        })
        .unwrap_err();
        assert!(err.to_string().contains("overlap mixer failed"));
        assert_eq!(overlap_err.aborted, [(5, 51)]);
        assert!(overlap_err.in_flight.is_empty() && overlap_err.poisoned);
        assert_eq!(
            overlap_err.calls,
            ["route(5)", "latent_down(5)", "send_spark(5)", "mixer(5)", "abort_spark(5,51)"]
        );
        // Subsequent reuse of the aborted coordinator fails closed.
        assert!(run_latent_moe_layer(&mut overlap_err, 6, |_| Ok(())).is_err());

        // 2. Overlap callback panic after Spark dispatch still runs abort_spark during unwinding.
        let mut overlap_panic = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = run_latent_moe_layer(&mut overlap_panic, 8, |_| panic!("overlap panic"));
        }));
        assert!(panic_res.is_err());
        assert_eq!(overlap_panic.aborted, [(8, 81)]);
        assert!(overlap_panic.in_flight.is_empty() && overlap_panic.poisoned);
        assert!(begin_latent_routed(&mut overlap_panic, 8).is_err());

        // 3. prepare_shared failure via run_latent_moe_layer aborts the in-flight Spark wave and poisons reuse.
        let mut shared_err = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        shared_err.fail_prepare_shared = true;
        let err = run_latent_moe_layer(&mut shared_err, 4, |c| {
            c.calls.push("shared_ffn(4)".into());
            Ok(())
        })
        .unwrap_err();
        assert!(err.to_string().contains("injected prepare_shared failure"));
        assert_eq!(shared_err.aborted, [(4, 41)]);
        assert!(shared_err.in_flight.is_empty() && shared_err.poisoned);
        assert_eq!(
            shared_err.calls,
            [
                "route(4)",
                "latent_down(4)",
                "send_spark(4)",
                "shared_ffn(4)",
                "prepare_shared(4,true)",
                "abort_spark(4,41)",
            ]
        );
        assert!(begin_latent_routed(&mut shared_err, 5).is_err());

        // 4. prepare_shared failure via direct begin_latent_routed + finish_latent_routed also aborts & poisons.
        let mut direct_shared_err = MockCoordinator::new(LatentNormMode::FusedInUp, LatentExpertRoute::Spark);
        direct_shared_err.fail_prepare_shared = true;
        let ticket = begin_latent_routed(&mut direct_shared_err, 9)?;
        let err = finish_latent_routed(&mut direct_shared_err, 9, ticket).unwrap_err();
        assert!(err.to_string().contains("injected prepare_shared failure"));
        assert_eq!(direct_shared_err.aborted, [(9, 91)]);
        assert!(direct_shared_err.in_flight.is_empty() && direct_shared_err.poisoned);
        assert!(begin_latent_routed(&mut direct_shared_err, 9).is_err());

        // 5. prepare_shared panic still aborts the in-flight Spark wave during unwinding.
        let mut shared_panic = MockCoordinator::new(LatentNormMode::FusedInUp, LatentExpertRoute::Spark);
        shared_panic.panic_prepare_shared = true;
        let ticket = begin_latent_routed(&mut shared_panic, 2)?;
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = finish_latent_routed(&mut shared_panic, 2, ticket);
        }));
        assert!(panic_res.is_err());
        assert_eq!(shared_panic.aborted, [(2, 21)]);
        assert!(shared_panic.in_flight.is_empty() && shared_panic.poisoned);

        // 6. If abort_spark itself fails, both the original cause and the abort error are preserved.
        let mut double_fail = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        double_fail.fail_abort = true;
        let err = run_latent_moe_layer(&mut double_fail, 3, |_| bail!("primary overlap error")).unwrap_err();
        let chain = format!("{err:#}");
        assert!(chain.contains("primary overlap error"), "missing primary error: {chain}");
        assert!(chain.contains("injected abort_spark failure"), "missing abort error: {chain}");
        assert_eq!(double_fail.aborted, [(3, 31)]);
        assert!(double_fail.poisoned);

        // 7. Non-Spark routes (Onboarded, Dense, SkipRouted) do not trigger abort_spark on errors.
        for route in [LatentExpertRoute::Onboarded, LatentExpertRoute::Dense, LatentExpertRoute::SkipRouted] {
            let mut coord = MockCoordinator::new(LatentNormMode::Separate, route);
            assert!(run_latent_moe_layer(&mut coord, 1, |_| bail!("non-spark overlap error")).is_err());
            assert!(coord.aborted.is_empty() && !coord.poisoned);
            coord.fail_prepare_shared = true;
            assert!(run_latent_moe_layer(&mut coord, 1, |_| Ok(())).is_err());
            assert!(coord.aborted.is_empty() && !coord.poisoned);
        }

        // 8. Direct abort_latent_routed helper aborts Spark tickets and is a no-op for Onboarded/SharedOnly.
        let mut direct_abort = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        let ticket = begin_latent_routed(&mut direct_abort, 6)?;
        abort_latent_routed(&mut direct_abort, ticket)?;
        assert_eq!(direct_abort.aborted, [(6, 61)]);
        assert!(direct_abort.in_flight.is_empty() && direct_abort.poisoned);
        let mut onboard_abort = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Onboarded);
        let ticket = begin_latent_routed(&mut onboard_abort, 6)?;
        abort_latent_routed(&mut onboard_abort, ticket)?;
        assert!(onboard_abort.aborted.is_empty() && !onboard_abort.poisoned);
        Ok(())
    }

    #[test]
    fn land_spark_errors_and_panics_abort_wave_and_poison_coordinator() -> Result<()> {
        // 1. Panic unwind inside land_spark runs abort_spark via the armed LatentWaveGuard and poisons reuse.
        let mut land_panic = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        land_panic.panic_land_spark = true;
        let ticket = begin_latent_routed(&mut land_panic, 7)?;
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = finish_latent_routed(&mut land_panic, 7, ticket);
        }));
        assert!(panic_res.is_err());
        assert_eq!(land_panic.aborted, [(7, 71)]);
        assert!(land_panic.in_flight.is_empty() && land_panic.poisoned);
        assert_eq!(
            land_panic.calls,
            [
                "route(7)",
                "latent_down(7)",
                "send_spark(7)",
                "prepare_shared(7,true)",
                "land_spark(7,71)",
                "abort_spark(7,71)",
            ]
        );
        assert!(begin_latent_routed(&mut land_panic, 7).is_err());

        // 2. Panic unwind inside land_spark through run_latent_moe_layer also aborts and poisons.
        let mut layer_land_panic = MockCoordinator::new(LatentNormMode::FusedInUp, LatentExpertRoute::Spark);
        layer_land_panic.panic_land_spark = true;
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = run_latent_moe_layer(&mut layer_land_panic, 3, |c| {
                c.calls.push("shared_ffn(3)".into());
                Ok(())
            });
        }));
        assert!(panic_res.is_err());
        assert_eq!(layer_land_panic.aborted, [(3, 31)]);
        assert!(layer_land_panic.in_flight.is_empty() && layer_land_panic.poisoned);
        assert!(begin_latent_routed(&mut layer_land_panic, 4).is_err());

        // 3. Returned Err from land_spark aborts the wave, poisons reuse, and never invokes norm/up/combine.
        let mut land_err = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        land_err.fail_land_spark = true;
        let ticket = begin_latent_routed(&mut land_err, 5)?;
        let err = finish_latent_routed(&mut land_err, 5, ticket).unwrap_err();
        let chain = format!("{err:#}");
        assert!(chain.contains("injected land_spark failure"), "missing primary land error: {chain}");
        assert!(!chain.contains("abort failed"), "unexpected secondary abort error: {chain}");
        assert_eq!(land_err.aborted, [(5, 51)]);
        assert!(land_err.in_flight.is_empty() && land_err.poisoned);
        assert_eq!(
            land_err.calls,
            [
                "route(5)",
                "latent_down(5)",
                "send_spark(5)",
                "prepare_shared(5,true)",
                "land_spark(5,51)",
                "abort_spark(5,51)",
            ]
        );
        assert!(begin_latent_routed(&mut land_err, 5).is_err());

        // 4. When land_spark already aborts/poisons internally (like RoutedLane::finish),
        //    idempotent abort_spark succeeds cleanly with no double-abort or double-failure corruption.
        let mut internal_err = MockCoordinator::new(LatentNormMode::FusedInUp, LatentExpertRoute::Spark);
        internal_err.fail_land_spark = true;
        internal_err.land_aborts_internally = true;
        let ticket = begin_latent_routed(&mut internal_err, 6)?;
        let err = finish_latent_routed(&mut internal_err, 6, ticket).unwrap_err();
        let chain = format!("{err:#}");
        assert!(chain.contains("injected land_spark failure"), "missing primary land error: {chain}");
        assert!(!chain.contains("abort failed"), "idempotent abort must not cause double-failure: {chain}");
        assert_eq!(internal_err.aborted, [(6, 61)]);
        assert!(internal_err.in_flight.is_empty() && internal_err.poisoned);
        assert_eq!(
            internal_err.calls,
            [
                "route(6)",
                "latent_down(6)",
                "send_spark(6)",
                "prepare_shared(6,true)",
                "land_spark(6,61)",
                "internal_abort(6,61)",
                "abort_spark_noop(6,61)",
            ]
        );

        // 5. Same idempotence when land_spark aborts internally via its own Drop guard while panicking.
        let mut internal_panic = MockCoordinator::new(LatentNormMode::FusedInUp, LatentExpertRoute::Spark);
        internal_panic.panic_land_spark = true;
        internal_panic.land_aborts_internally = true;
        let ticket = begin_latent_routed(&mut internal_panic, 8)?;
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = finish_latent_routed(&mut internal_panic, 8, ticket);
        }));
        assert!(panic_res.is_err());
        assert_eq!(internal_panic.aborted, [(8, 81)]);
        assert!(internal_panic.in_flight.is_empty() && internal_panic.poisoned);
        assert_eq!(
            internal_panic.calls,
            [
                "route(8)",
                "latent_down(8)",
                "send_spark(8)",
                "prepare_shared(8,true)",
                "land_spark(8,81)",
                "internal_abort(8,81)",
                "abort_spark_noop(8,81)",
            ]
        );

        // 6. If both land_spark and abort_spark fail, both causes are preserved.
        let mut land_double_fail = MockCoordinator::new(LatentNormMode::Separate, LatentExpertRoute::Spark);
        land_double_fail.fail_land_spark = true;
        land_double_fail.fail_abort = true;
        let ticket = begin_latent_routed(&mut land_double_fail, 4)?;
        let err = finish_latent_routed(&mut land_double_fail, 4, ticket).unwrap_err();
        let chain = format!("{err:#}");
        assert!(chain.contains("injected land_spark failure"), "missing primary land error: {chain}");
        assert!(chain.contains("injected abort_spark failure"), "missing abort error: {chain}");
        assert_eq!(land_double_fail.aborted, [(4, 41)]);
        assert!(land_double_fail.poisoned);

        // 7. LatentWaveGuard protects split-phase overlap (like Kimi begin_ffn/begin_local_ffn) on both Err and panic.
        let mut split_panic = MockCoordinator::new(LatentNormMode::FusedInUp, LatentExpertRoute::Spark);
        let panic_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let ticket = begin_latent_routed(&mut split_panic, 2).unwrap();
            let mut guard = LatentWaveGuard::new(&mut split_panic, ticket);
            guard.coord_mut().calls.push("split_ffn(2)".into());
            panic!("split overlap panic");
        }));
        assert!(panic_res.is_err());
        assert_eq!(split_panic.aborted, [(2, 21)]);
        assert!(split_panic.in_flight.is_empty() && split_panic.poisoned);

        let mut split_err = MockCoordinator::new(LatentNormMode::FusedInUp, LatentExpertRoute::Spark);
        let err = (|| -> Result<()> {
            let ticket = begin_latent_routed(&mut split_err, 9)?;
            let mut guard = LatentWaveGuard::new(&mut split_err, ticket);
            guard.coord_mut().calls.push("split_ffn(9)".into());
            Err(guard.abort_with_cause(anyhow::anyhow!("split overlap err")))
        })()
        .unwrap_err();
        assert!(err.to_string().contains("split overlap err"));
        assert_eq!(split_err.aborted, [(9, 91)]);
        assert!(split_err.in_flight.is_empty() && split_err.poisoned);
        Ok(())
    }

    #[test]
    fn shared_handoff_chunks_bootstrap_and_requests_validate_strictly() -> Result<()> {
        let flash = nemochonk_flash_geometry(SparkIngress::Fp8K32);
        let shape = flash.bootstrap_shape(2752, 4096, ExpertV2Dtype::Fp8E4m3Ue8m0K32, true)?;
        assert_eq!(shape.row_count, 2752);
        assert_eq!(shape.route_count, 2752 * 10);
        assert_eq!(shape.hidden_payload_bytes, 2752 * 1584);

        let routes = (0..16 * 10)
            .map(|i| ExpertProtocolV2RouteEntry {
                row_index: (i / 10) as u32,
                expert_id: (i % 512) as u32,
                gate_weight: 0.316,
            })
            .collect::<Vec<_>>();
        let wire = bytes::Bytes::from(vec![0x5Au8; 16 * 1584]);
        let req = flash.build_request_with_dtype(
            1, 4, 0..37, 0, 16, 4096, 9, ExpertV2SourceKind::Decode,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32, routes.clone(), wire.clone(), true,
        )?;
        assert_eq!(req.header.hidden_dim, 1536);
        assert_eq!(req.header.hidden_row_stride_bytes, 1584);
        assert_eq!(req.header.flags & EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16);

        // Out-of-range expert id, wrong wire length, invalid layer all fail closed.
        let mut bad_routes = routes.clone();
        bad_routes[0].expert_id = 512;
        assert!(flash.build_request_with_dtype(
            1, 4, 0..37, 0, 16, 4096, 9, ExpertV2SourceKind::Decode,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32, bad_routes, wire.clone(), true,
        ).is_err());
        assert!(flash.build_request_with_dtype(
            1, 4, 0..37, 0, 16, 4096, 9, ExpertV2SourceKind::Decode,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32, routes.clone(), bytes::Bytes::from(vec![0u8; 15]), true,
        ).is_err());
        assert!(flash.build_request_with_dtype(
            1, 37, 0..37, 0, 16, 4096, 9, ExpertV2SourceKind::Decode,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32, routes, wire, true,
        ).is_err());

        // Decode handoff chunks cover 1..=128 without gaps.
        let chunks = handoff_chunks(ExpertV2SourceKind::MtpVerify, 128, 128, 64, 4096)?.collect::<Vec<_>>();
        assert_eq!(chunks, [0..64, 64..128]);
        assert!(handoff_chunks(ExpertV2SourceKind::Decode, 129, 128, 64, 4096).is_err());
        assert!(handoff_chunks(ExpertV2SourceKind::Prefill, 4097, 128, 64, 4096).is_err());
        Ok(())
    }
}
