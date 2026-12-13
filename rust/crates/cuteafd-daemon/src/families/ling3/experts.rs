//! The routed-expert seam: one layer-indexed call per routed layer, to the
//! shared RTX expert owner (`RtxExpertLayer::enqueue`) for onboarded layers or
//! the shared Spark exchange (`SparkLink` waves) for the rest. The call carries
//! only the layer, rows, the BF16 normed input and the routes; each owner
//! resolves the layer's routed activation class itself at load (the loader's
//! `Ling3Config::activation`), so the engine never selects one. The shared
//! expert is added in the reduce (`delta = shared + sum of partials`), never
//! scaled by `routed_scaling_factor` (applied inside the router weights).
//!
//! Both homes take BF16 rows: Spark ingress `Bf16` or `Native`, and RTX owners
//! that read BF16 (FP8 MoE). The FP8-K32 wire (`{ling3,ling32}_expert_input_quant`)
//! needs a wire plane and a quantize step before the send; until that lands an
//! FP8-K32 owner or ingress is refused naming it.
use crate::shared::{
    experts::{rtx::{ExpertInput, PartialDtype, Routes, RtxExpertLayer}, staging::RouteStaging},
    spark_intake::SparkLink,
    spark_waves::WaveTicket,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::SparkIngress;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::ling3::kit::SPARK_PREFILL_CAPACITY;
use cuteafd_transport::{protocol_v2::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request,
    ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor, ExpertV2Dtype, ExpertV2SourceKind};
use std::ffi::c_void;

#[derive(Debug, thiserror::Error)]
pub(crate) enum ExpertsError {
    #[error("Ling Spark ingress {0:?} needs the FP8-K32 wire plane and the expert_input_quant step, which \
        the engine does not wire yet; Ling sends BF16 rows (ingress bf16 or native)")]
    Ingress(SparkIngress),
    #[error("Ling RTX expert owner reads FP8-K32 wire rows, which need the engine's expert_input_quant step \
        (not wired yet); Ling onboards BF16-input (FP8 MoE) owners")]
    Wire,
    #[error("Ling routed layer {0} has neither an RTX-onboarded owner nor a Spark link")]
    Unowned(usize),
    #[error("Ling Spark class banks take at most {limit} {kind:?} rows; a {rows}-row send is refused before staging")]
    SparkRows { rows: usize, limit: usize, kind: ExpertV2SourceKind },
}

/// Rows of one Spark decode send: the fixed m80 EXL3 decode brick.
pub(crate) const SPARK_ROWS: usize = cuteafd_core::expert_geometry::LingFixed64::EXL3_CAPACITY;

/// Refuse a send no Spark program of its owner covers: only prefill units run the wide one.
fn check_rows(rows: usize, kind: ExpertV2SourceKind) -> Result<(), ExpertsError> {
    let limit = if kind == ExpertV2SourceKind::Prefill { SPARK_PREFILL_CAPACITY as usize } else { SPARK_ROWS };
    if (1..=limit).contains(&rows) { Ok(()) } else { Err(ExpertsError::SparkRows { rows, limit, kind }) }
}

/// `[first, first + n)` launches of at most `chunk` rows, in order, covering `rows`.
fn chunks(rows: usize, chunk: usize) -> impl Iterator<Item = (usize, usize)> {
    let chunk = chunk.min(rows).max(1);
    (0..rows).step_by(chunk).map(move |first| (first, chunk.min(rows - first)))
}

/// A sent Spark wave and the rows it lands into.
pub(crate) struct Wave {
    pub layer: usize,
    pub rows: usize,
    ticket: WaveTicket,
}

/// The Spark home of the non-onboarded routed layers.
pub(crate) struct SparkExperts<'a> {
    link: SparkLink<'a>,
    /// The admitted package's placement version, carried on every request.
    placement_version: u64,
    hidden: usize,
    topk: usize,
    experts: usize,
    sequence: u64,
}

impl<'a> SparkExperts<'a> {
    pub(crate) fn new(link: SparkLink<'a>, ingress: SparkIngress, placement_version: u64, hidden: usize, topk: usize,
        experts: usize) -> Result<Self> {
        ensure!(matches!(ingress, SparkIngress::Bf16 | SparkIngress::Native), ExpertsError::Ingress(ingress));
        ensure!(placement_version > 0, "Ling Spark requests need the admitted placement version");
        Ok(Self { link, placement_version, hidden, topk, experts, sequence: 0 })
    }

    pub(crate) fn link(&mut self) -> &mut SparkLink<'a> { &mut self.link }
}

/// One RTX expert owner and the routed layers it holds.
pub(crate) struct RtxExperts<'a> {
    owner: Box<dyn RtxExpertLayer + 'a>,
}

impl<'a> RtxExperts<'a> {
    pub(crate) fn new(owner: Box<dyn RtxExpertLayer + 'a>) -> Result<Self> {
        ensure!(!owner.uses_fp8_input(), ExpertsError::Wire);
        Ok(Self { owner })
    }
}

/// Where every routed layer's experts run.
pub(crate) struct RoutedExperts<'a> {
    pub rtx: Option<RtxExperts<'a>>,
    pub spark: Option<SparkExperts<'a>>,
}

impl<'a> RoutedExperts<'a> {
    /// Whether `layer`'s experts run on this coordinator.
    pub(crate) fn onboarded(&self, layer: usize) -> bool {
        self.rtx.as_ref().is_some_and(|rtx| rtx.owner.layers().binary_search(&layer).is_ok())
    }

    /// Every routed layer has exactly one home.
    pub(crate) fn validate(&self, routed: impl IntoIterator<Item = usize>) -> Result<()> {
        for layer in routed {
            ensure!(self.onboarded(layer) || self.spark.is_some(), ExpertsError::Unowned(layer));
        }
        Ok(())
    }

    /// Onboarded `layer`: the owner's routed sum of `rows`, then `delta = routed + shared`
    /// (an F32 partial rounds once to BF16 through `narrow`, a free `[rows, hidden]` plane).
    ///
    /// # Safety
    /// `input`, `ids`, `weights` and `shared` hold `rows` rows written on `stream`, unchanged
    /// until it drains; `delta` and `narrow` are disjoint planes of the same device.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn local(&mut self, library: &cuteafd_ffi::NativeLibrary, add: &cuteafd_ffi::Bf16Add<'_>,
        layer: usize, rows: usize, input: Buffer, (ids, weights): (Buffer, Buffer), shared: Buffer, delta: Buffer,
        narrow: Buffer, hidden: usize, stream: *mut c_void) -> Result<()> {
        let rtx = self.rtx.as_mut().context("Ling has no RTX expert owner")?;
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
            let (out, shared, partial) = (view(delta, first, n, hidden * 2)?, view(shared, first, n, hidden * 2)?,
                view(narrow, first, n, hidden * 2)?);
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
        Ok(())
    }

    /// Spark `layer`: stage the routes and BF16 rows on `stream` and post the wave from the
    /// link's worker. The engine thread never waits.
    ///
    /// # Safety
    /// `input`, `ids` and `weights` hold `rows` rows written on `stream` (read there in order).
    pub(crate) unsafe fn send(&mut self, layer: usize, rows: usize, kind: ExpertV2SourceKind, input: Buffer,
        (ids, weights): (Buffer, Buffer), stream: *mut c_void) -> Result<Wave> {
        check_rows(rows, kind)?;
        let spark = self.spark.as_mut().context("Ling has no Spark link")?;
        let sequence = spark.sequence.checked_add(1).context("Ling Spark request sequence overflow")?;
        let (hidden, topk, experts, version) = (spark.hidden, spark.topk, spark.experts, spark.placement_version);
        let layout = RouteStaging::new(rows, topk, hidden * 2)?;
        let exchange = spark.link.exchange()?;
        let payload = exchange.compact_payload(rows);
        let build = Box::new(move |routes, wire| request(layer, rows, sequence, kind, version, hidden, topk, experts,
            routes, wire));
        // SAFETY: the caller's contract; the staging copies read the sources in stream order.
        let ticket = unsafe { exchange.send(rows, payload, layout, [ids, weights, input], stream,
            crate::shared::spark_waves::single_reply_eligible(rows, kind), build)? };
        spark.sequence = sequence;
        Ok(Wave { layer, rows, ticket })
    }

    /// Land `wave` on `stream` (a device wait) and reduce `delta = shared + sum of partials`.
    ///
    /// # Safety
    /// `shared` and `delta` are live `[rows, hidden]` BF16 planes ordered on `stream`.
    pub(crate) unsafe fn land(&mut self, wave: Wave, shared: Buffer, delta: Buffer, stream: *mut c_void) -> Result<()> {
        let exchange = self.spark.as_mut().context("Ling has no Spark link")?.link.exchange()?;
        let (slot, rows) = (wave.ticket.slot(), wave.rows);
        exchange.land(wave.ticket, stream)?;
        // SAFETY: `land` ordered the slot's planes on this stream; `delta` is a disjoint plane.
        unsafe { exchange.reduce(slot, shared.ptr.cast(), delta.ptr.cast(), rows, stream) }
    }
}

/// One Ling Spark request (BF16 rows, top-k routes of `experts`).
#[allow(clippy::too_many_arguments)]
fn request(layer: usize, rows: usize, sequence: u64, kind: ExpertV2SourceKind, placement_version: u64, hidden: usize,
    topk: usize, experts: usize, routes: Vec<ExpertProtocolV2RouteEntry>, wire: bytes::Bytes)
    -> Result<ExpertProtocolV2Request> {
    ensure!((1..=4096).contains(&rows) && sequence > 0, "Ling Spark request geometry or sequence");
    ensure!(routes.len() == rows * topk && routes.iter().all(|route| (route.expert_id as usize) < experts
        && route.gate_weight.is_finite() && route.gate_weight >= 0.0),
        "Ling Spark route outside E{experts}/K{topk} or an invalid gate weight");
    let descriptors = (0..rows).map(|row| ExpertProtocolV2RowDescriptor { row_id: row as u64, source_kind: kind,
        source_request_id: sequence, token_position: row as u64, route_offset: (row * topk) as u32,
        route_count: topk as u32 }).collect();
    let mut request = ExpertProtocolV2Request::new_bytes(sequence, placement_version, u32::try_from(layer)?,
        u32::try_from(hidden)?, ExpertV2Dtype::Bf16, descriptors, routes, wire)?;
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
        for (rows, kind) in [(1, Decode), (80, Decode), (1, Prefill), (81, Prefill), (2752, Prefill)] {
            check_rows(rows, kind).unwrap();
        }
        for (rows, kind) in [(0, Decode), (81, Decode), (0, Prefill), (2753, Prefill)] {
            assert!(check_rows(rows, kind).is_err(), "{rows} {kind:?}");
        }
    }

    #[test]
    fn requests_carry_bf16_rows_and_refuse_routes_outside_the_experts() -> Result<()> {
        let wire = bytes::Bytes::from(vec![0u8; 3 * 4096 * 2]);
        let r = request(9, 3, 5, ExpertV2SourceKind::Prefill, 7, 4096, 8, 512, routes(3, 8, 511), wire.clone())?;
        assert_eq!(r.header.row_count, 3);
        assert_ne!(r.header.flags & EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, 0);
        assert!(request(9, 3, 5, ExpertV2SourceKind::Prefill, 7, 4096, 8, 512, routes(3, 8, 512), wire.clone()).is_err());
        assert!(request(9, 3, 5, ExpertV2SourceKind::Prefill, 7, 4096, 8, 512, routes(2, 8, 1), wire).is_err());
        Ok(())
    }
}
