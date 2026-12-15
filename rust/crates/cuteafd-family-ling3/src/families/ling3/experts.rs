//! The routed-expert seam: one layer-indexed call per routed layer, to the
//! shared RTX expert owner (`RtxExpertLayer::enqueue`) for onboarded layers or
//! the shared Spark exchange (`SparkLink` waves) for the rest. The call carries
//! only the layer, rows, the BF16 normed input and the routes; each owner
//! resolves the layer's routed activation class itself at load (the loader's
//! `Ling3Config::activation`), so the engine never selects one. The shared
//! expert is added in the reduce (`delta = shared + sum of partials`), never
//! scaled by `routed_scaling_factor` (applied inside the router weights).
//!
//! RTX owners read BF16 rows (FP8 MoE and EXL3 K4 MUL1, both TP1 whole and TP2
//! halves). Spark links carry BF16 rows for EXL3 K4 (`SparkIngress::Bf16`, m80
//! decode / m2752 prefill) or FP8-K32 wire rows quantized on-stream by
//! `{ling3,ling32}_expert_input_quant` for official FP8 (`SparkIngress::Fp8K32`,
//! m64 brick).
use crate::shared::{
    experts::{rtx::{ExpertInput, PartialDtype, Routes, RtxExpertLayer}, staging::RouteStaging},
    launch_grid::Fp8QuantizeGrid,
    memory::device::copy_device_ordered,
    spark_intake::SparkLink,
    spark_waves::WaveTicket,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::SparkIngress;
use cuteafd_ffi::{
    programs::{Program, Scalar},
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_ling3::families::ling3::kit::SPARK_PREFILL_CAPACITY;
use cuteafd_transport::{protocol_v2::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
    ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind};
use std::ffi::c_void;

#[derive(Debug, thiserror::Error)]
pub enum ExpertsError {
    #[error("Ling Spark ingress {0:?} is unsupported (expected bf16, native or fp8_k32)")]
    Ingress(SparkIngress),
    #[error("Ling FP8-K32 Spark ingress requires the bound expert_input_quant program and SM grid")]
    MissingQuantizer,
    #[error("Ling RTX expert owner reads FP8-K32 wire rows; Ling onboards BF16-input FP8/EXL3 owners only")]
    Wire,
    #[error("Ling routed layer {0} has neither an RTX-onboarded owner nor a Spark link")]
    Unowned(usize),
    #[error("Ling Spark class banks take at most {limit} {kind:?} rows; a {rows}-row send is refused before staging")]
    SparkRows { rows: usize, limit: usize, kind: ExpertV2SourceKind },
}

/// Rows of one EXL3 Spark decode send: the fixed m80 EXL3 decode brick.
pub const SPARK_ROWS: usize = cuteafd_core::expert_geometry::LingFixed64::EXL3_CAPACITY;
/// Rows of one official FP8 Spark send: the fixed m64 FP8 brick.
pub const SPARK_FP8_ROWS: usize = cuteafd_core::expert_geometry::LingFixed64::FP8_CAPACITY;

/// Refuse a send no Spark program of its owner covers.
fn check_rows(rows: usize, kind: ExpertV2SourceKind, decode_max: usize, prefill_max: usize) -> Result<(), ExpertsError> {
    let limit = if kind == ExpertV2SourceKind::Prefill { prefill_max } else { decode_max };
    if (1..=limit).contains(&rows) { Ok(()) } else { Err(ExpertsError::SparkRows { rows, limit, kind }) }
}

/// `[first, first + n)` launches of at most `chunk` rows, in order, covering `rows`.
fn chunks(rows: usize, chunk: usize) -> impl Iterator<Item = (usize, usize)> {
    let chunk = chunk.min(rows).max(1);
    (0..rows).step_by(chunk).map(move |first| (first, chunk.min(rows - first)))
}

/// A sent Spark wave and the rows it lands into.
pub struct Wave {
    pub layer: usize,
    pub rows: usize,
    ticket: WaveTicket,
}

/// Bound `{ling3,ling32}_expert_input_quant` program and SM grid for FP8-K32 wire ingress.
pub struct WireQuantizer<'a> {
    pub program: Program<'a>,
    pub grid: Fp8QuantizeGrid,
}

impl<'a> WireQuantizer<'a> {
    pub const POINTERS: [&'static str; 4] = ["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"];

    /// Quantize `rows` BF16 rows of `input` into `wire` (`[rows, hidden + hidden/32]` u8) on `stream`.
    ///
    /// # Safety
    /// `input` and `wire` are disjoint live buffers on this stream's device with at least
    /// `rows * hidden * 2` and `rows * (hidden + hidden / 32)` bytes respectively.
    pub unsafe fn launch(&self, input: Buffer, wire: Buffer, rows: usize, hidden: usize, stream: *mut c_void)
        -> Result<()> {
        let row_bytes = hidden + hidden / 32;
        ensure!(
            input.device_id == wire.device_id
                && input.bytes >= rows * hidden * 2
                && wire.bytes >= rows * row_bytes,
            "Ling expert_input_quant buffer mismatch"
        );
        let grid_x = self.grid.blocks(rows, hidden);
        // SAFETY: scale rows sit at byte offset `hidden` within each packed wire row;
        // `scale_mma_ptr` is unused (`export_b12x_ling3_aot.py::compile_expert_input_quant_aot`).
        let scales = unsafe { wire.ptr.cast::<u8>().add(hidden).cast() };
        let scalars = [Scalar::I32(i32::try_from(rows)?), Scalar::I32(i32::try_from(grid_x)?)];
        unsafe { self.program.launch(&[input.ptr, wire.ptr, scales, wire.ptr], &scalars, stream) }
    }
}

/// The Spark home of the non-onboarded routed layers.
pub struct SparkExperts<'a> {
    link: SparkLink<'a>,
    ingress: SparkIngress,
    decode_max_rows: usize,
    prefill_max_rows: usize,
    quant: Option<WireQuantizer<'a>>,
    /// The admitted package's placement version, carried on every request.
    placement_version: u64,
    hidden: usize,
    topk: usize,
    experts: usize,
    sequence: u64,
}

impl<'a> SparkExperts<'a> {
    pub fn new(
        link: SparkLink<'a>,
        ingress: SparkIngress,
        quant: Option<WireQuantizer<'a>>,
        placement_version: u64,
        hidden: usize,
        topk: usize,
        experts: usize,
    ) -> Result<Self> {
        let (decode_max_rows, prefill_max_rows) = match ingress {
            SparkIngress::Bf16 | SparkIngress::Native => (SPARK_ROWS, SPARK_PREFILL_CAPACITY as usize),
            SparkIngress::Fp8K32 => {
                ensure!(quant.is_some(), ExpertsError::MissingQuantizer);
                (SPARK_FP8_ROWS, SPARK_FP8_ROWS)
            }
            other => return Err(ExpertsError::Ingress(other).into()),
        };
        ensure!(placement_version > 0, "Ling Spark requests need the admitted placement version");
        Ok(Self { link, ingress, decode_max_rows, prefill_max_rows, quant, placement_version, hidden, topk, experts, sequence: 0 })
    }

    pub fn link(&mut self) -> &mut SparkLink<'a> { &mut self.link }
}

/// One RTX expert owner and the routed layers it holds (one rank of TP1 or TP2).
pub struct RtxExperts<'a> {
    owner: Box<dyn RtxExpertLayer + 'a>,
}

impl<'a> RtxExperts<'a> {
    pub fn new(owner: Box<dyn RtxExpertLayer + 'a>) -> Result<Self> {
        ensure!(!owner.uses_fp8_input(), ExpertsError::Wire);
        Ok(Self { owner })
    }
}

/// Where every routed layer's experts run: per-rank target RTX owners (empty when no
/// target layers onboard, or one per coordinator rank), an optional NextN MTP FP8
/// owner on rank 0, and an optional Spark link.
pub struct RoutedExperts<'a> {
    pub rtx: Vec<RtxExperts<'a>>,
    pub nextn: Option<RtxExperts<'a>>,
    pub spark: Option<SparkExperts<'a>>,
}

impl<'a> RoutedExperts<'a> {
    /// Whether `layer`'s experts run on this coordinator.
    pub fn onboarded(&self, layer: usize) -> bool {
        self.nextn.as_ref().is_some_and(|rtx| rtx.owner.layers().binary_search(&layer).is_ok())
            || self.rtx.first().is_some_and(|rtx| rtx.owner.layers().binary_search(&layer).is_ok())
    }

    /// Every routed layer has exactly one home, and every TP rank owns the identical target prefix.
    pub fn validate(&self, routed: impl IntoIterator<Item = usize>) -> Result<()> {
        if let Some(first) = self.rtx.first() {
            for (rank, rtx) in self.rtx.iter().enumerate().skip(1) {
                ensure!(
                    rtx.owner.layers() == first.owner.layers(),
                    "Ling RTX expert owner on rank {rank} differs from rank 0"
                );
            }
        }
        for layer in routed {
            ensure!(self.onboarded(layer) || self.spark.is_some(), ExpertsError::Unowned(layer));
        }
        Ok(())
    }

    /// Onboarded `layer` on coordinator `rank`: runs this rank's routed owner over `rows`.
    /// When `shared` is `Some` (1-RTX whole or NextN MTP), writes `delta = routed + shared`;
    /// when `shared` is `None` (2-RTX TP2), writes this rank's BF16 routed partial into `delta`
    /// (reduced with the peer's partial and shared expert by `Local::ReduceLocalFfn`).
    ///
    /// # Safety
    /// `input`, `ids`, `weights` and `shared` (if present) hold `rows` rows written on `stream`,
    /// unchanged until it drains; `delta` and `narrow` are disjoint planes of the same device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn local(
        &mut self,
        rank: usize,
        library: &cuteafd_ffi::NativeLibrary,
        add: &cuteafd_ffi::Bf16Add<'_>,
        layer: usize,
        rows: usize,
        input: Buffer,
        (ids, weights): (Buffer, Buffer),
        shared: Option<Buffer>,
        delta: Buffer,
        narrow: Buffer,
        hidden: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let rtx = if let Some(nextn) = self.nextn.as_mut().filter(|rtx| rtx.owner.layers().binary_search(&layer).is_ok()) {
            ensure!(rank == 0 && shared.is_some(), "Ling NextN routed experts run whole on rank 0");
            nextn
        } else {
            self.rtx.get_mut(rank).with_context(|| format!("Ling rank {rank} has no RTX expert owner"))?
        };
        let owner = &mut rtx.owner;
        ensure!(owner.device() == delta.device_id, "Ling RTX experts are not on the routed GPU");
        let view = |buffer: Buffer, first: usize, n: usize, stride: usize|
            crate::shared::prefix::view(buffer, first * stride, n * stride);
        for (first, n) in chunks(rows, owner.decode_chunk_rows()) {
            let routes = Routes { ids: view(ids, first, n, ids.bytes / rows)?.ptr,
                weights: view(weights, first, n, weights.bytes / rows)?.ptr };
            // SAFETY: the caller's contract; the owner's previous output use completed in stream order.
            unsafe {
                owner.enqueue(layer, n, ExpertInput::Bf16(view(input, first, n, hidden * 2)?.ptr), routes, stream,
                    &mut || ())?;
            }
            let out = view(delta, first, n, hidden * 2)?;
            match shared {
                Some(shared) => {
                    let (shared, partial) = (view(shared, first, n, hidden * 2)?, view(narrow, first, n, hidden * 2)?);
                    let routed = match owner.partial() {
                        PartialDtype::Bf16 => Buffer { ptr: owner.output(), bytes: n * hidden * 2, device_id: delta.device_id,
                            flags: 0 },
                        PartialDtype::F32 => {
                            let wide = Buffer { ptr: owner.output(), bytes: n * hidden * 4, device_id: delta.device_id, flags: 0 };
                            // SAFETY: the owner's F32 output and the free narrow plane outlive the stream.
                            unsafe { library.cuda_f32_to_bf16_async(wide, partial, n * hidden, stream)? };
                            partial
                        }
                    };
                    // SAFETY: three disjoint `[n, hidden]` BF16 views on this stream.
                    unsafe { add.launch(routed, shared, out, n * hidden, stream)? };
                }
                None => match owner.partial() {
                    PartialDtype::Bf16 => {
                        let routed = Buffer { ptr: owner.output(), bytes: n * hidden * 2, device_id: delta.device_id,
                            flags: 0 };
                        // SAFETY: disjoint owner output and rank delta plane ordered on this stream.
                        unsafe { copy_device_ordered(library, out, routed, n * hidden * 2, stream)? };
                    }
                    PartialDtype::F32 => {
                        let wide = Buffer { ptr: owner.output(), bytes: n * hidden * 4, device_id: delta.device_id, flags: 0 };
                        // SAFETY: disjoint owner F32 output and rank BF16 delta plane ordered on this stream.
                        unsafe { library.cuda_f32_to_bf16_async(wide, out, n * hidden, stream)? };
                    }
                },
            }
        }
        Ok(())
    }

    /// Spark `layer`: quantize BF16 `input` into `wire_scratch` when using FP8-K32 ingress,
    /// stage the routes and wire rows on `stream`, and post the wave from the link's worker.
    /// The engine thread never waits.
    ///
    /// # Safety
    /// `input`, `ids`, `weights` and `wire_scratch` live on `stream`'s device; `input`, `ids`
    /// and `weights` were written on `stream` and `wire_scratch` is free until staging copies
    /// complete in stream order.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn send(
        &mut self,
        layer: usize,
        rows: usize,
        kind: ExpertV2SourceKind,
        input: Buffer,
        (ids, weights): (Buffer, Buffer),
        wire_scratch: Buffer,
        stream: *mut c_void,
    ) -> Result<Wave> {
        let spark = self.spark.as_mut().context("Ling has no Spark link")?;
        check_rows(rows, kind, spark.decode_max_rows, spark.prefill_max_rows)?;
        let sequence = spark.sequence.checked_add(1).context("Ling Spark request sequence overflow")?;
        let (hidden, topk, experts, version) = (spark.hidden, spark.topk, spark.experts, spark.placement_version);
        let (row_bytes, dtype, payload_src) = match spark.ingress {
            SparkIngress::Fp8K32 => {
                let quant = spark.quant.as_ref().ok_or(ExpertsError::MissingQuantizer)?;
                let row_bytes = hidden + hidden / 32;
                let wire = crate::shared::prefix::view(wire_scratch, 0, rows * row_bytes)?;
                // SAFETY: caller guarantees `input` and `wire_scratch` are disjoint live buffers on `stream`.
                unsafe { quant.launch(input, wire, rows, hidden, stream)? };
                (row_bytes, ExpertV2Dtype::Fp8E4m3Ue8m0K32, wire)
            }
            SparkIngress::Bf16 | SparkIngress::Native => (hidden * 2, ExpertV2Dtype::Bf16, input),
            other => return Err(ExpertsError::Ingress(other).into()),
        };
        let layout = RouteStaging::new(rows, topk, row_bytes)?;
        let exchange = spark.link.exchange()?;
        let payload = exchange.compact_payload(rows);
        let build = Box::new(move |routes, wire| {
            request(layer, rows, sequence, kind, version, hidden, topk, experts, dtype, routes, wire)
        });
        // SAFETY: the caller's contract; the staging copies read the sources in stream order.
        let ticket = unsafe {
            exchange.send(rows, payload, layout, [ids, weights, payload_src], stream,
                crate::shared::spark_waves::single_reply_eligible(rows, kind), build)?
        };
        spark.sequence = sequence;
        Ok(Wave { layer, rows, ticket })
    }

    /// Land `wave` on `stream` (a device wait) and reduce `delta = shared + sum of partials`.
    ///
    /// # Safety
    /// `shared` and `delta` are live `[rows, hidden]` BF16 planes ordered on `stream`.
    pub unsafe fn land(&mut self, wave: Wave, shared: Buffer, delta: Buffer, stream: *mut c_void) -> Result<()> {
        let exchange = self.spark.as_mut().context("Ling has no Spark link")?.link.exchange()?;
        let (slot, rows) = (wave.ticket.slot(), wave.rows);
        exchange.land(wave.ticket, stream)?;
        // SAFETY: `land` ordered the slot's planes on this stream; `delta` is a disjoint plane.
        unsafe { exchange.reduce(slot, shared.ptr.cast(), delta.ptr.cast(), rows, stream) }
    }
}

/// One Ling Spark request (BF16 or FP8-K32 wire rows, top-k routes of `experts`).
#[allow(clippy::too_many_arguments)]
fn request(
    layer: usize,
    rows: usize,
    sequence: u64,
    kind: ExpertV2SourceKind,
    placement_version: u64,
    hidden: usize,
    topk: usize,
    experts: usize,
    dtype: ExpertV2Dtype,
    routes: Vec<ExpertProtocolV2RouteEntry>,
    wire: bytes::Bytes,
) -> Result<ExpertProtocolV2Request> {
    ensure!((1..=4096).contains(&rows) && sequence > 0, "Ling Spark request geometry or sequence");
    ensure!(routes.len() == rows * topk && routes.iter().all(|route| (route.expert_id as usize) < experts
        && route.gate_weight.is_finite() && route.gate_weight >= 0.0),
        "Ling Spark route outside E{experts}/K{topk} or an invalid gate weight");
    let descriptors = (0..rows).map(|row| ExpertProtocolV2RowDescriptor { row_id: row as u64, source_kind: kind,
        source_request_id: sequence, token_position: row as u64, route_offset: (row * topk) as u32,
        route_count: topk as u32 }).collect();
    let mut request = ExpertProtocolV2Request::new_bytes(sequence, placement_version, u32::try_from(layer)?,
        u32::try_from(hidden)?, dtype, descriptors, routes, wire)?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn routes(rows: usize, topk: usize, expert: u32) -> Vec<ExpertProtocolV2RouteEntry> {
        (0..rows * topk).map(|i| ExpertProtocolV2RouteEntry { row_index: (i / topk) as u32, expert_id: expert,
            gate_weight: 0.25 }).collect()
    }

    #[test]
    fn local_rows_split_at_the_owner_brick_without_empty_or_reordered_launches() {
        let split = |rows, chunk| chunks(rows, chunk).collect::<Vec<_>>();
        assert_eq!(split(1, 64), [(0, 1)]);
        assert_eq!(split(64, 64), [(0, 64)]);
        assert_eq!(split(65, 64), [(0, 64), (64, 1)]);
        assert_eq!(split(128, 64), [(0, 64), (64, 64)]);
        assert_eq!(split(129, 64), [(0, 64), (64, 64), (128, 1)]);
        // Owners without a decode brick take the whole batch in one launch.
        assert_eq!(split(4096, usize::MAX), [(0, 4096)]);
        assert_eq!(split(80, 80), [(0, 80)]);
        assert_eq!(split(81, 80), [(0, 80), (80, 1)]);
        use ExpertV2SourceKind::{Decode, Prefill};
        assert_eq!((SPARK_ROWS, SPARK_FP8_ROWS), (80, 64));
        for (rows, kind) in [(1, Decode), (80, Decode), (1, Prefill), (81, Prefill), (2752, Prefill)] {
            check_rows(rows, kind, SPARK_ROWS, SPARK_PREFILL_CAPACITY as usize).unwrap();
        }
        for (rows, kind) in [(0, Decode), (81, Decode), (0, Prefill), (2753, Prefill)] {
            assert!(check_rows(rows, kind, SPARK_ROWS, SPARK_PREFILL_CAPACITY as usize).is_err(), "{rows} {kind:?}");
        }
        for (rows, kind) in [(1, Decode), (64, Decode), (1, Prefill), (64, Prefill)] {
            check_rows(rows, kind, SPARK_FP8_ROWS, SPARK_FP8_ROWS).unwrap();
        }
        for (rows, kind) in [(0, Decode), (65, Decode), (0, Prefill), (65, Prefill)] {
            assert!(check_rows(rows, kind, SPARK_FP8_ROWS, SPARK_FP8_ROWS).is_err(), "{rows} {kind:?}");
        }
    }

    #[test]
    fn requests_carry_bf16_or_fp8_k32_rows_and_refuse_routes_outside_the_experts() -> Result<()> {
        let bf16 = bytes::Bytes::from(vec![0u8; 3 * 4096 * 2]);
        let r = request(9, 3, 5, ExpertV2SourceKind::Prefill, 7, 4096, 8, 512,
            ExpertV2Dtype::Bf16, routes(3, 8, 511), bf16.clone())?;
        assert_eq!(r.header.row_count, 3);
        assert_ne!(r.header.flags & EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, 0);
        let fp8 = bytes::Bytes::from(vec![0u8; 3 * (4096 + 4096 / 32)]);
        let r_fp8 = request(9, 3, 6, ExpertV2SourceKind::Decode, 7, 4096, 8, 512,
            ExpertV2Dtype::Fp8E4m3Ue8m0K32, routes(3, 8, 511), fp8)?;
        assert_eq!(r_fp8.header.row_count, 3);
        assert_eq!(r_fp8.header.hidden_dtype, ExpertV2Dtype::Fp8E4m3Ue8m0K32);
        assert_ne!(r_fp8.header.flags & EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, 0);
        assert!(request(9, 3, 5, ExpertV2SourceKind::Prefill, 7, 4096, 8, 512,
            ExpertV2Dtype::Bf16, routes(3, 8, 512), bf16.clone()).is_err());
        assert!(request(9, 3, 5, ExpertV2SourceKind::Prefill, 7, 4096, 8, 512,
            ExpertV2Dtype::Bf16, routes(2, 8, 1), bf16).is_err());
        Ok(())
    }
}
