//! Host operations for FP8 K32 routed calls with a BF16 shared expert and compact BF16 Spark replies. Experts on the cards may read the
//! BF16 rows instead.
use super::cache::{PartialExpertCache, SplitWave};
use super::rtx::{
    exl3::{Exl3Lane, Exl3Tp2},
    pair::{Pair, Whole},
    ExchangeDtype, ExpertInput, FusedCombine, Routes, RtxExpertLayer, SharedHalf,
};
use crate::shared::{
    memory::{device::Stream, receipts::Inventory},
    prefill_pipeline::ReplyOrigins,
    spark_waves::{BuildRequest, WaveSend, WaveTicket, Waves},
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{expert_usage::UsagePhase, CuteafdDeviceBuffer as Buffer, NativeLibrary};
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
    /// The same rows in BF16, if the family has them there for experts on the cards that read those.
    pub bf16: Option<Buffer>,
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
    /// The rows for experts on the cards.
    fn on_cards(&self, fp8: bool) -> Result<ExpertInput> {
        if fp8 { return Ok(ExpertInput::Fp8K32(self.input.ptr)); }
        Ok(ExpertInput::Bf16(self.bf16.context("the experts read BF16 rows, and the call has none")?.ptr))
    }

    /// After the family checks the job's phase against `wave`. Only scalars go to the transport
    /// worker. The plane registry handles packed origins for both staged and in-place sends.
    pub fn spark_wave(&self, id: u64, hidden: usize, topk: usize, origins: Option<Arc<ReplyOrigins>>) -> (WaveSend, BuildRequest) {
        self.spark_wave_with_verify(id, hidden, topk, origins, false)
    }

    /// A native verifier uses the decode wave and names its rows in the protocol.
    pub fn spark_wave_with_verify(&self, id: u64, hidden: usize, topk: usize, origins: Option<Arc<ReplyOrigins>>,
        native_verify: bool) -> (WaveSend, BuildRequest) {
        let (rows, layer) = (self.rows, self.layer);
        let decode = self.wave == 0;
        let kind = if decode && native_verify { ExpertV2SourceKind::MtpVerify } else if decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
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

    /// Splits the routes of this prefill call between the card and the Sparks. `None` if the card computes none of its
    /// experts. Otherwise the masked wave goes out with `cold_masks`, [`Cards::enqueue_masked`] fills `hot` from `rtx_ids`
    /// once `shared` is there, and `hot` lands in the place of `shared`.
    ///
    /// # Safety
    /// The routes are live on `stream` of the call's card, whose device is current. The card's part is queued on `stream`
    /// before the next split there.
    pub unsafe fn split_prefill(&self, cache: &PartialExpertCache<'_>, library: &NativeLibrary, stream: *mut c_void)
        -> Result<Option<SplitWave>> {
        let (Some(split), Some(slot)) = (cache.prefill_split(), self.wave.checked_sub(1)) else { return Ok(None) };
        // SAFETY: forwarded; the cache owns the card's bitsets.
        unsafe { split.split(library, self.gpu, self.layer, slot, self.rows, self.route_ids, cache.card_bitsets(self.gpu).buffer, stream) }
    }

    /// Like [`Self::spark_wave`], attaching per-row `u32[rows]` cold-route masks
    /// (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`, `#1520` §5.4).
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

/// The card's half of the prefill call that was split last. Calls share the card's route ids and masks, so it is queued before
/// another call is split. A layer that runs several times per step is another call each time.
#[derive(Default)]
pub struct CardHalf(Option<(Fp8Call, SplitWave)>);

impl CardHalf {
    /// Splits the routes of `call` between the card and the Sparks and returns the masks for its wave. `None` if the wave
    /// goes out whole: a decode call, a start without a prefill split, or a layer of which the card computes nothing.
    ///
    /// # Safety
    /// As for [`Fp8Call::split_prefill`]; [`Self::enqueue`] queues the card's part.
    pub unsafe fn split(&mut self, call: &Fp8Call, cache: Option<&PartialExpertCache<'_>>, library: &NativeLibrary, stream: *mut c_void)
        -> Result<Option<Buffer>> {
        ensure!(self.0.is_none(), "layer {} is sent before the card's experts of the call before are queued", call.layer);
        let Some(cache) = cache else { return Ok(None) };
        // SAFETY: forwarded.
        self.0 = unsafe { call.split_prefill(cache, library, stream)? }.map(|split| (*call, split));
        Ok(self.0.as_ref().map(|(_, split)| split.cold_masks))
    }

    /// Queues the card's experts of the call on top of its shared expert, and returns where that sum is: it lands in the
    /// place of the shared expert. Without a split call there is no CUDA call either.
    ///
    /// # Safety
    /// `stream` is the one the call was sent on, with its shared expert queued.
    pub unsafe fn enqueue(&mut self, cards: Option<&mut Cards<'_>>, hidden: usize, stream: &Stream<'_>) -> Result<Option<Buffer>> {
        let Some((call, split)) = self.0.take() else { return Ok(None) };
        let cards = cards.context("a prefill call is split without experts on the card")?;
        // SAFETY: forwarded; `hot` belongs to this call's unit slot until it lands.
        stream.device.run(|| unsafe { cards.enqueue_masked(&call, split.rtx_ids, split.hot, UsagePhase::Prefill, hidden, stream.raw) })?;
        Ok(Some(split.hot))
    }

    /// Before `layer` lands: nothing is left to queue.
    pub fn check_queued(&self, layer: usize) -> Result<()> {
        ensure!(self.0.is_none(), "layer {layer} lands without the card's experts");
        Ok(())
    }
}

/// Complete experts on one GPU or two tensor-parallel halves.
pub enum Cards<'a> {
    One { experts: Exl3Lane<'a>, combine: FusedCombine<'a> },
    /// From an FP8 checkpoint. The experts drain the stream when they go, so they go first.
    Whole { experts: Whole<'a>, _stream: Rc<Stream<'a>> },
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

    /// The experts of an FP8 checkpoint on one GPU, run once on zeroed rows for every program they need.
    /// # Safety
    /// The buffers are live on `stream` with `rows` rows each and free: the input in the experts' format, route ids and weights,
    /// the shared expert's output, and the output.
    pub unsafe fn whole(experts: Box<dyn RtxExpertLayer + 'a>, stream: &Rc<Stream<'a>>, hidden: usize, rows: usize,
        [input, ids, weights, shared, out]: [Buffer; 5]) -> Result<Self> {
        let library = stream.device.library;
        stream.device.run(|| {
            let experts = Whole::new(library, stream.device.id, experts, hidden, rows)?;
            // SAFETY: live buffers, ordered on the stream that uses them.
            for buffer in [input, ids, weights, shared] { unsafe { library.cuda_zero_bytes_async(buffer, buffer.bytes, stream.raw)?; } }
            let rows_in = if experts.uses_fp8_input() { ExpertInput::Fp8K32(input.ptr) } else { ExpertInput::Bf16(input.ptr) };
            // SAFETY: the rows are there, and nothing else is on the startup stream.
            unsafe { experts.prime_whole(rows_in, Routes { ids: ids.ptr, weights: weights.ptr }, rows, shared, out, stream.raw, library)?; }
            Ok(Self::Whole { experts, _stream: stream.clone() })
        })
    }

    pub fn allocation_receipts(&self, inventory: &mut Inventory<'_>) -> Result<()> {
        match self {
            Self::One { experts, .. } => experts.allocation_receipts(inventory, "rank.0"),
            Self::Whole { experts, .. } => experts.allocation_receipts(inventory, "rank.0"),
            Self::Two(pair) => pair.allocation_receipts(inventory, "pair"),
            #[cfg(any(test, feature = "test-support"))]
            Self::Nothing => Ok(()),
        }
    }

    /// # Safety
    /// The call's buffers are live on the rank's stream, with initialized inputs and routes,
    /// free router scratch and disjoint output. The backend stops and drains both ranks on failure.
    pub unsafe fn enqueue(&mut self, call: &Fp8Call, phase: UsagePhase, hidden: usize, stream: *mut c_void) -> Result<()> {
        let rows = call.rows;
        let routes = Routes { ids: call.route_ids.ptr, weights: call.route_weights.ptr };
        // SAFETY: caller guarantees the rank's stream, buffers and failure handling as above.
        unsafe {
            match self {
                Self::One { experts, combine } => {
                    experts.enqueue_phase(phase, call.layer, rows, call.on_cards(true)?, routes, stream, &mut || ())?;
                    combine.partial(experts.output().cast(), call.shared.ptr.cast(), call.out.ptr, rows, hidden, stream)
                }
                Self::Whole { experts, .. } => experts.enqueue_phase(phase, call.layer, rows, call.on_cards(experts.uses_fp8_input())?, routes,
                    call.shared, call.out, stream, &mut || ()),
                Self::Two(pair) => {
                    let input = call.on_cards(pair.uses_fp8_input())?;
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
                Self::Whole { .. } => anyhow::bail!("masked partial expert execution requires FITQ 2.0 slot experts (FP8 whole-card experts are not supported)"),
                Self::Two(_) => anyhow::bail!("masked partial expert execution requires a single coordinator GPU"),
                #[cfg(any(test, feature = "test-support"))]
                Self::Nothing => Ok(()),
            }
        }
    }
}

/// Run both halves once on zeroed rows before either GPU waits for the other. `input` is the buffer of the rows in the halves' format.
/// # Safety
/// Streams are the pair's startup streams in rank order. Each buffer belongs to the corresponding
/// rank and arena, holds that arena's full row capacity and remains live through startup.
pub unsafe fn prime<'s, 'a: 's, B: Copy>(pair: &Pair<'_>, streams: impl Iterator<Item = &'s Stream<'a>>,
    prefill_rows: usize, decode_rows: usize, [input, ids, weights, shared, out]: [B; 5],
    buffer: impl Fn(usize, usize, B) -> Result<Buffer>) -> Result<()> {
    let rows = prefill_rows.max(decode_rows);
    let wave = usize::from(prefill_rows >= rows);
    for (rank, stream) in streams.enumerate() {
        let buffer = |buf| buffer(rank, wave, buf);
        stream.device.run(|| {
            for buf in [input, ids, weights, shared] {
                let buffer = buffer(buf)?;
                // SAFETY: a live buffer, ordered on the stream that uses it.
                unsafe { stream.device.library.cuda_zero_bytes_async(buffer, buffer.bytes, stream.raw)?; }
            }
            let input = buffer(input)?.ptr;
            let input = if pair.uses_fp8_input() { ExpertInput::Fp8K32(input) } else { ExpertInput::Bf16(input) };
            // SAFETY: the rows are initialized on this rank's startup stream before any peer wait.
            unsafe {
                pair.prime(rank, input, Routes { ids: buffer(ids)?.ptr, weights: buffer(weights)?.ptr },
                    rows, SharedHalf::Bf16(buffer(shared)?.ptr.cast()), buffer(out)?.ptr)
            }
        })?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn experts_on_the_cards_get_the_rows_in_their_own_format() -> Result<()> {
        let at = |address: usize| Buffer { ptr: address as *mut c_void, bytes: 64, device_id: 0, flags: 0 };
        let mut call = Fp8Call { gpu: 0, wave: 0, layer: 3, rows: 1, input: at(0x100), bf16: Some(at(0x200)), route_ids: at(0x300),
            route_weights: at(0x400), scratch: at(0x500), shared: at(0x600), out: at(0x700) };
        assert!(matches!(call.on_cards(true)?, ExpertInput::Fp8K32(rows) if rows as usize == 0x100));
        assert!(matches!(call.on_cards(false)?, ExpertInput::Bf16(rows) if rows as usize == 0x200));
        // A family that never offers them, such as GLM-5.4, is refused instead of handing over FP8 rows as BF16.
        call.bf16 = None;
        assert!(matches!(call.on_cards(true)?, ExpertInput::Fp8K32(_)));
        assert!(call.on_cards(false).is_err());
        Ok(())
    }
}
