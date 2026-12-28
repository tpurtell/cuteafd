//! Host operations for FP8 K32 routed calls with a BF16 shared expert and compact BF16 Spark replies.
use super::rtx::{
    exl3::{Exl3Lane, Exl3Tp2},
    pair::Pair,
    ExchangeDtype, ExpertInput, FusedCombine, Routes, RtxExpertLayer, SharedHalf,
};
use crate::shared::{
    memory::{device::Stream, receipts::Inventory},
    prefill_pipeline::ReplyOrigins,
    spark_waves::{BuildRequest, WaveSend, WaveTicket, Waves},
};
use anyhow::Result;
use cuteafd_ffi::{expert_usage::UsagePhase, CuteafdDeviceBuffer as Buffer};
use cuteafd_transport::{
    expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor,
    ExpertV2Dtype, ExpertV2SourceKind,
};
use std::{ffi::c_void, rc::Rc, sync::Arc};

/// One rank's view of a call. Both ranks have the same rows and routes. The family resolves
/// `layer` to the physical expert weights before dispatch, including on repeated visits.
#[derive(Debug, Clone, Copy)]
pub struct Fp8Call {
    pub gpu: usize,
    /// Zero for decode, one plus the prefill flight slot otherwise.
    pub wave: usize,
    pub layer: usize,
    pub rows: usize,
    /// Post-attention normalized rows in FP8 K32.
    pub input: Buffer,
    pub route_ids: Buffer,
    pub route_weights: Buffer,
    /// The router's rows, which nobody needs any more.
    pub scratch: Buffer,
    /// The shared expert's output, there when the call lands. On two GPUs this GPU's part.
    pub shared: Buffer,
    /// Routed experts plus `shared`. Unused on GPU 1 when the Sparks answer GPU 0.
    pub out: Buffer,
}

impl Fp8Call {
    /// After the family checks the job's phase against `wave`. Only scalars go to the transport
    /// worker. The plane registry handles packed origins for both staged and in-place sends.
    pub fn spark_wave(&self, id: u64, hidden: usize, topk: usize, origins: Option<Arc<ReplyOrigins>>) -> (WaveSend, BuildRequest) {
        let (rows, layer) = (self.rows, self.layer);
        let decode = self.wave == 0;
        let kind = if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
        let send = WaveSend {
            decode,
            slot: if decode { 0 } else { self.wave - 1 },
            rows,
            topk,
            wire_row_bytes: hidden + hidden / 32,
            sources: [self.route_ids, self.route_weights, self.input],
            cold_masks: None,
            origins,
        };
        let build: BuildRequest = Box::new(move |routes, wire| {
            let topk = u32::try_from(topk)?;
            let descriptors = (0..u32::try_from(rows)?).map(|row| ExpertProtocolV2RowDescriptor {
                row_id: row.into(), source_kind: kind, source_request_id: 1, token_position: row.into(), route_offset: row * topk, route_count: topk,
            }).collect();
            let mut request = ExpertProtocolV2Request::new_bytes(id, 1, u32::try_from(layer)?, u32::try_from(hidden)?,
                ExpertV2Dtype::Fp8E4m3Ue8m0K32, descriptors, routes, wire)?;
            request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            Ok(request)
        });
        (send, build)
    }

    /// Like [`Self::spark_wave`], attaching per-row `u32[rows]` cold-route masks
    /// (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`, `#1520` §5.4) for decode waves.
    pub fn spark_wave_masked(
        &self,
        id: u64,
        hidden: usize,
        topk: usize,
        cold_masks: Buffer,
        origins: Option<Arc<ReplyOrigins>>,
    ) -> (WaveSend, BuildRequest) {
        let (mut send, build) = self.spark_wave(id, hidden, topk, origins);
        send.cold_masks = Some(cold_masks);
        (send, build)
    }

    /// # Safety
    /// The ticket belongs to this call on GPU 0. Its BF16 shared and output rows stay live on
    /// `stream` through the reduction.
    pub unsafe fn land(&self, waves: &mut Waves<'_>, ticket: WaveTicket, stream: *mut c_void) -> Result<()> {
        // SAFETY: forwarded from caller.
        unsafe { self.land_with_shared(waves, ticket, self.shared, stream) }
    }

    /// Like [`Self::land`], reducing Spark replies with `shared_or_hot` (e.g. `bf16(rtx_hot + shared)`
    /// for `#1520` partial-layer decode overlap) into `self.out`.
    ///
    /// # Safety
    /// The ticket belongs to this call on GPU 0. `shared_or_hot` and `self.out` hold at least
    /// `self.rows` BF16 hidden rows and stay live on `stream` through the reduction.
    pub unsafe fn land_with_shared(
        &self,
        waves: &mut Waves<'_>,
        ticket: WaveTicket,
        shared_or_hot: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let slot = ticket.slot();
        waves.land(ticket, stream)?;
        // SAFETY: the reply has landed on this stream and the caller owns both buffers.
        unsafe { waves.reduce(slot, shared_or_hot.ptr.cast(), self.out.ptr.cast(), self.rows, stream) }
    }
}

/// Complete experts on one GPU or two tensor-parallel halves.
pub enum Cards<'a> {
    One { experts: Exl3Lane<'a>, combine: FusedCombine<'a> },
    Two(Pair<'a>),
    /// CPU fixture without a loaded expert package.
    #[cfg(any(test, feature = "test-support"))]
    Nothing,
}

impl<'a> Cards<'a> {
    pub fn one(whole: Exl3Tp2<'a>, stream: &Rc<Stream<'a>>) -> Result<Self> {
        Ok(Self::One {
            experts: Exl3Lane::new(whole, stream),
            combine: stream.device.run(|| FusedCombine::new(stream.device.library, ExchangeDtype::Bf16))?,
        })
    }

    pub fn allocation_receipts(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        match self {
            Self::One { experts, .. } => experts.allocation_receipts(inventory, "rank.0"),
            Self::Two(pair) => pair.allocation_receipts(inventory, "pair"),
            #[cfg(any(test, feature = "test-support"))]
            Self::Nothing => Ok(()),
        }
    }

    /// # Safety
    /// The call's buffers are live on the rank's stream, with initialized inputs and routes,
    /// free router scratch and disjoint output. The backend stops and drains both ranks on failure.
    pub unsafe fn enqueue(&mut self, call: &Fp8Call, phase: UsagePhase, hidden: usize, stream: *mut c_void) -> Result<()> {
        let (rows, input) = (call.rows, ExpertInput::Fp8K32(call.input.ptr));
        let routes = Routes { ids: call.route_ids.ptr, weights: call.route_weights.ptr };
        // SAFETY: caller guarantees the rank's stream, buffers and failure handling as above.
        unsafe {
            match self {
                Self::One { experts, combine } => {
                    experts.enqueue_phase(phase, call.layer, rows, input, routes, stream, &mut || ())?;
                    combine.partial(experts.output().cast(), call.shared.ptr.cast(), call.out.ptr, rows, hidden, stream)
                }
                Self::Two(pair) => {
                    let shared = SharedHalf::Bf16(call.shared.ptr.cast());
                    if phase == UsagePhase::Decode {
                        pair.enqueue(call.gpu, call.layer, 0, rows, input, routes, call.scratch, shared, call.out.ptr, &mut || ())
                    } else {
                        pair.enqueue_prefill(call.gpu, call.layer, call.wave - 1, rows, input, routes, call.scratch, shared, call.out.ptr, &mut || ())
                    }
                }
                #[cfg(any(test, feature = "test-support"))]
                Self::Nothing => Ok(()),
            }
        }
    }

    /// Execute hot experts on one GPU using pre-split `rtx_ids` (`-1` for cold routes) and combine
    /// the FP32 RTX sum with `call.shared` into `hot_plus_shared` (BF16).
    ///
    /// # Safety
    /// The call's buffers, `rtx_ids`, and `hot_plus_shared` are live on the rank's stream with
    /// initialized inputs and routes, and the caller stops and drains on failure.
    pub unsafe fn enqueue_masked(
        &mut self,
        call: &Fp8Call,
        rtx_ids: Buffer,
        hot_plus_shared: Buffer,
        phase: UsagePhase,
        hidden: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let (rows, input) = (call.rows, ExpertInput::Fp8K32(call.input.ptr));
        let routes = Routes { ids: rtx_ids.ptr, weights: call.route_weights.ptr };
        // SAFETY: caller guarantees live rank stream, buffers, and failure handling.
        unsafe {
            match self {
                Self::One { experts, combine } => {
                    experts.enqueue_phase(phase, call.layer, rows, input, routes, stream, &mut || ())?;
                    combine.partial(experts.output().cast(), call.shared.ptr.cast(), hot_plus_shared.ptr, rows, hidden, stream)
                }
                Self::Two(_) => anyhow::bail!("masked partial expert execution requires a single coordinator GPU"),
                #[cfg(any(test, feature = "test-support"))]
                Self::Nothing => Ok(()),
            }
        }
    }
}

/// Run both halves once on zeroed rows before either GPU waits for the other.
/// # Safety
/// Streams are the pair's startup streams in rank order. Each buffer belongs to the corresponding
/// rank and arena, holds that arena's full row capacity and remains live through startup.
pub unsafe fn prime<'s, 'a: 's, B: Copy>(pair: &Pair<'_>, streams: impl Iterator<Item = &'s Stream<'a>>,
    prefill_rows: usize, decode_rows: usize, [wire, ids, weights, shared, out]: [B; 5],
    buffer: impl Fn(usize, usize, B) -> Result<Buffer>) -> Result<()> {
    let rows = prefill_rows.max(decode_rows);
    let wave = usize::from(prefill_rows >= rows);
    for (rank, stream) in streams.enumerate() {
        let buffer = |buf| buffer(rank, wave, buf);
        stream.device.run(|| {
            for buf in [wire, ids, weights, shared] {
                let buffer = buffer(buf)?;
                // SAFETY: a live buffer, ordered on the stream that uses it.
                unsafe { stream.device.library.cuda_zero_bytes_async(buffer, buffer.bytes, stream.raw)?; }
            }
            // SAFETY: the rows are initialized on this rank's startup stream before any peer wait.
            unsafe {
                pair.prime(rank, ExpertInput::Fp8K32(buffer(wire)?.ptr), Routes { ids: buffer(ids)?.ptr, weights: buffer(weights)?.ptr },
                    rows, SharedHalf::Bf16(buffer(shared)?.ptr.cast()), buffer(out)?.ptr)
            }
        })?;
    }
    Ok(())
}
