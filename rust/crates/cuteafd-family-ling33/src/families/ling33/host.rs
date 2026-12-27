//! What a step needs besides its launches: token and image rows, the experts on the cards or on the Sparks, the
//! drafter's copies and the LM head.
use super::{
    engine::{Engine, ExpertCall, StepHost},
    experts::OnCards,
    layers::Buf,
    owners::Owner,
    weights::Loaded,
};
use crate::shared::{
    dense_trellis::CoreHead,
    experts::rtx::{combine::{ExchangeDtype, FusedCombine}, exl3::Exl3Lane, pair::{Pair, Whole}, ExpertInput, Routes, RtxExpertLayer, SharedHalf},
    memory::{device::{copy_device_ordered, Stream}, Tag},
    peer_split::RankDevice,
    prefill_pipeline::ReplyOrigins,
    prefix::view,
    spark_intake::SparkLink,
    spark_waves::{PrefillRequestPlanes, WaveSend, WaveTicket},
    vision::still,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::media::MediaChunk;
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsagePhase, UsageStorage}, programs::Programs, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader_ling33::families::ling33::{dense::DenseCard, Ling33Config};
use cuteafd_transport::{expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16, ExpertProtocolV2Request, ExpertProtocolV2RowDescriptor,
    ExpertV2Dtype, ExpertV2SourceKind};
use std::{collections::BTreeSet, ffi::c_void, rc::Rc, sync::Arc};

/// Some rows of a step, and the row they go to in the buffer of their destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rows {
    pub first: usize,
    pub rows: usize,
    pub to: usize,
}

/// The host's side of one decode step or prefill unit.
#[derive(Default)]
pub struct Job {
    pub decode: bool,
    /// Not a request's, so its routes are not counted.
    pub warm_up: bool,
    pub tokens: Vec<u32>,
    /// Image and video rows, which replace the rows of their placeholder tokens.
    pub media: MediaChunk,
    /// Rows the drafter gets.
    pub taps: Vec<Rows>,
    /// Rows whose logits are wanted.
    pub heads: Vec<Rows>,
    /// The requests a packed unit's rows belong to.
    pub origins: Option<Arc<ReplyOrigins>>,
    /// The expert call the Sparks work on.
    pub sent: Option<Sent>,
}

/// A call on its way to the Sparks and back.
pub enum Sent {
    Wave(WaveTicket),
    /// To [`Recorded`], with its rows.
    #[cfg(test)]
    Noted(usize),
}

impl Sent {
    fn rows(&self) -> usize {
        match self {
            Self::Wave(ticket) => ticket.rows(),
            #[cfg(test)]
            Self::Noted(rows) => *rows,
        }
    }
}

/// One side of a call to Sparks that are not there: the engine on the CPU fixture has no link.
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Exchange {
    /// The reply, not the request.
    pub landed: bool,
    pub layer: usize,
    pub rows: usize,
    pub decode: bool,
    /// The rows of several requests in one unit.
    pub packed: bool,
    /// Registered `RequestPlane` wire pointer selected for a prefill send (`None` for decode or land).
    pub request_plane: Option<usize>,
}

/// Stands in for the link: it sends and computes nothing, and keeps what the host asked of it.
#[cfg(test)]
pub type Recorded = Rc<std::cell::RefCell<Vec<Exchange>>>;

impl Job {
    fn phase(&self) -> UsagePhase { if self.decode { UsagePhase::Decode } else { UsagePhase::Prefill } }
}

/// Who takes the hidden states a drafter reads (#1396).
pub trait Taps {
    /// Rows `rows.first..` of `hidden`, the stream before layer `boundary`, go to the drafter's row `rows.to`. After the last
    /// layer `normed` has the same rows after the final norm.
    fn tap(&self, boundary: usize, hidden: Buffer, normed: Option<Buffer>, rows: Rows) -> Result<()>;
}

/// The experts on one GPU, or a half of each on two. Those of a FITQ package may have layers of both activations, and pick
/// the programs by layer.
enum Cards<'a> {
    One { experts: Exl3Lane<'a>, combine: FusedCombine<'a> },
    /// From the FP8 checkpoint. The experts drain the stream when they go, so they go first.
    OneFp8 { experts: Whole<'a>, _stream: Rc<Stream<'a>> },
    Two(Pair<'a>),
    /// Experts that compute nothing: the engine on the CPU fixture runs without a package of them.
    #[cfg(test)]
    Nothing,
}

/// The experts of two GPUs. `lanes` prefill units may be in flight.
pub fn pair<'a>(library: &'a NativeLibrary, gpus: [RankDevice; 2], halves: [Box<dyn RtxExpertLayer + 'a>; 2], cfg: &Ling33Config,
    rows: usize, decode_rows: usize, lanes: usize) -> Result<Pair<'a>> {
    Pair::new(library, gpus, halves, cfg.hidden, cfg.topk, rows, decode_rows, lanes, ExchangeDtype::Bf16)
}

pub struct Host<'a> {
    experts: Option<Cards<'a>>,
    /// Layers whose experts are on the cards.
    pub onboard: BTreeSet<usize>,
    pub spark: Option<SparkLink<'a>>,
    /// Registered per-prefill-slot GPU wire planes (`Buf::Wire` on GPU 0) for `Waves::send_from`.
    prefill_planes: PrefillRequestPlanes,
    /// The programs of an encoded LM head, and the rows of one launch. One in BF16 needs none.
    head: Option<(CoreHead<'a>, usize)>,
    pub taps: Option<Box<dyn Taps + 'a>>,
    /// Counts by layer which experts the rows are routed to, wherever those are.
    pub usage: Option<ExpertUsage<'a>>,
    requests: u64,
    #[cfg(test)]
    pub(super) recorded: Option<Recorded>,
    #[cfg(test)]
    pub(super) test_exchange: Option<crate::shared::spark_waves::test_support::MockExchange<'a>>,
}

impl<'a> Host<'a> {
    /// `experts`: by GPU what [`super::experts::mount`] gives; none if the Sparks hold every layer.
    pub fn new(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize, experts: OnCards<'a>,
        spark: Option<SparkLink<'a>>) -> Result<Self> {
        let (cards, onboard) = Cards::of(engine, experts)?;
        let missing = engine.list.layers.iter().find(|layer| layer.routed && !onboard.contains(&layer.layer));
        if let Some(layer) = missing.filter(|_| spark.is_none()) { bail!("nobody has the experts of Ling-3.3's layer {}", layer.layer); }
        // SAFETY: GPU 0 writes each prefill slot's `wire` buffer on `lead.stream` before
        // `SendExperts` and never rewrites it until `LandExperts` queues `Waves::land`;
        // `Backend` declares `host` ahead of `engine` and `Backend::terminate` quiesces QPs,
        // drains streams, drains copies, and releases `spark` under `fatal_drain` before
        // `engine` can free `gpu.waves`.
        let prefill_planes = unsafe { PrefillRequestPlanes::from_arenas(engine.lead().prefill_waves(), "wire")? };
        let head = Self::head(programs, engine, card, logit_rows)?;
        Ok(Self { experts: cards, onboard, spark, prefill_planes, head, taps: None, usage: None, requests: 0,
            #[cfg(test)] recorded: None, #[cfg(test)] test_exchange: None })
    }

    fn head(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize) -> Result<Option<(CoreHead<'a>, usize)>> {
        let lead = engine.lead();
        Ok(match lead.weights.head()? {
            Loaded::Bf16(_) => None,
            Loaded::Fp8(_) => bail!("Ling-3.3 has no FP8 LM head"),
            Loaded::Encoded(weights) => Some((CoreHead::new(programs, weights, logit_rows, lead.stream.device, lead.stream.raw,
                card.head_scratch.as_ref().context("Ling-3.3's plan has no scratch for its LM head")?, Tag::workspace("ling33/head"))?, logit_rows)),
        })
    }

    /// The experts of the layers `on_sparks` with Sparks that are not there, every other layer's on the GPUs; none of them
    /// computes anything. `card` is the plan of the first GPU.
    #[cfg(test)]
    pub(super) fn on_fixture(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize, on_sparks: &[usize]) -> Result<Self> {
        let onboard = engine.list.layers.iter().filter(|layer| layer.routed && !on_sparks.contains(&layer.layer)).map(|layer| layer.layer).collect();
        // SAFETY: as `Self::new`.
        let prefill_planes = unsafe { PrefillRequestPlanes::from_arenas(engine.lead().prefill_waves(), "wire")? };
        Ok(Self { experts: Some(Cards::Nothing), onboard, spark: None, prefill_planes, head: Self::head(programs, engine, card, logit_rows)?, taps: None, usage: None, requests: 0,
            recorded: (!on_sparks.is_empty()).then(Recorded::default), test_exchange: None })
    }

    /// The same host with `experts` on the GPUs.
    #[cfg(test)]
    pub(super) fn put_experts(&mut self, engine: &Engine<'a>, experts: OnCards<'a>) -> Result<()> {
        (self.experts, self.onboard) = Cards::of(engine, experts)?;
        Ok(())
    }

    fn spark_send(&mut self) -> Result<(&PrefillRequestPlanes, &mut crate::shared::spark_waves::Waves<'a>)> {
        #[cfg(test)]
        if let Some(mock) = &mut self.test_exchange {
            return Ok((&self.prefill_planes, &mut mock.waves));
        }
        let waves = self.spark.as_mut().context("Ling-3.3 has no Sparks")?.exchange()?;
        Ok((&self.prefill_planes, waves))
    }

    #[cfg(test)]
    pub(super) fn prefill_planes(&self) -> &PrefillRequestPlanes { &self.prefill_planes }

    /// Everything allocated for the LM head and the counters of the routes. The experts on the cards report through
    /// [`Self::card_receipts`], and the Sparks' link checks its own owners when it is made.
    pub fn owners(&self) -> Vec<Owner> {
        let head = self.head.as_ref().and_then(|(head, _)| head.allocation_scratch()).into_iter().flat_map(|scratch| &scratch._owners)
            .map(|(name, owner)| Owner::device(format!("ling33.head.0.scratch.{}", name.replace(' ', "_")), owner.raw_buffer()));
        head.chain(self.usage.iter().flat_map(ExpertUsage::allocation_receipts).map(|counters| match counters.storage {
            UsageStorage::Device(buffer) => Owner::device(counters.owner, buffer),
            UsageStorage::Pinned(buffer) => Owner { id: counters.owner, card: None, address: buffer.ptr as u64, bytes: buffer.bytes as u64 },
        })).collect()
    }

    /// What the experts on the cards have allocated, into `inventory`.
    pub fn card_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        match &self.experts {
            None => Ok(()),
            Some(Cards::One { experts, .. }) => experts.allocation_receipts(inventory, "rank.0"),
            Some(Cards::OneFp8 { experts, .. }) => experts.allocation_receipts(inventory, "rank.0"),
            Some(Cards::Two(pair)) => pair.allocation_receipts(inventory, "pair"),
            #[cfg(test)]
            Some(Cards::Nothing) => Ok(()),
        }
    }

    /// The experts of two GPUs, for their exchange and their route checks.
    pub fn pairs(&self) -> impl Iterator<Item = &Pair<'a>> {
        self.experts.iter().filter_map(|cards| if let Cards::Two(pair) = cards { Some(pair) } else { None })
    }

    pub fn on_card(&self, layer: usize) -> bool { self.onboard.contains(&layer) }


    /// Logits of `rows` rows after the final norm, on the engine's stream.
    pub fn project(&self, engine: &Engine<'a>, input: Buffer, logits: Buffer, rows: usize, stream: *mut c_void) -> Result<()> {
        match (engine.lead().weights.head()?, &self.head) {
            // More rows may be wanted than the head's scratch holds.
            (Loaded::Encoded(weights), Some((head, most))) => (0..rows).step_by(*most).try_for_each(|first| {
                let (count, hidden, vocab) = ((rows - first).min(*most), engine.cfg.hidden * 2, engine.cfg.vocab * 4);
                head.launch(weights, view(input, first * hidden, count * hidden)?, view(logits, first * vocab, count * vocab)?, count, stream)
            }),
            // In FP32 and row by row, so a row's logits do not depend on how many others there are.
            // SAFETY: live buffers of this device with `rows` rows, checked by the callers' views.
            (Loaded::Bf16(weight), None) => unsafe {
                engine.lead().stream.device.library.vocab_head_rows(input.ptr, weight.ptr, logits.ptr.cast(), rows, engine.cfg.hidden,
                    engine.cfg.vocab, stream)
            },
            _ => bail!("Ling-3.3's LM head and its programs differ"),
        }
    }
}

impl<'a> Cards<'a> {
    /// What the GPUs run of `experts`, and its layers.
    fn of(engine: &Engine<'a>, experts: OnCards<'a>) -> Result<(Option<Self>, BTreeSet<usize>)> {
        let lead = engine.lead();
        let stream: &Rc<Stream<'a>> = &lead.stream;
        let (count, onboard) = match &experts {
            OnCards::Fitq(gpus) => (gpus.len(), gpus.iter().flat_map(|experts| experts.layers().iter().copied()).collect::<BTreeSet<_>>()),
            OnCards::Fp8(gpus) => (gpus.len(), gpus.iter().flat_map(|experts| experts.layers().iter().copied()).collect()),
        };
        ensure!(count == 0 || count == engine.gpus.len(), "Ling-3.3's experts are on {count} of {} GPUs", engine.gpus.len());
        let rows = engine.prefill_rows.max(engine.layout.decode_rows);
        let two = |halves: [Box<dyn RtxExpertLayer + 'a>; 2]| -> Result<_> {
            let cards = Self::Two(stream.device.run(|| pair(stream.device.library, [lead.rank_device(), engine.gpus[1].rank_device()],
                halves, &engine.cfg, rows, engine.layout.decode_rows, engine.waves()))?);
            // Once for the programs of each activation the halves hold.
            prime(engine, &cards)?;
            Ok(cards)
        };
        let cards = match experts {
            OnCards::Fitq(gpus) => match <[_; 2]>::try_from(gpus) {
                Ok(halves) => Some(two(halves.map(|half| Box::new(half) as _))?),
                Err(mut whole) => whole.pop().map(|whole| Ok::<_, anyhow::Error>(Self::One { experts: Exl3Lane::new(whole, stream),
                    combine: stream.device.run(|| FusedCombine::new(stream.device.library, ExchangeDtype::Bf16))? })).transpose()?,
            },
            OnCards::Fp8(gpus) => match <[_; 2]>::try_from(gpus) {
                Ok(halves) => Some(two(halves)?),
                Err(mut whole) => whole.pop().map(|whole| {
                    let experts = stream.device.run(|| Whole::new(stream.device.library, stream.device.id, whole, engine.cfg.hidden, rows))?;
                    let cards = Self::OneFp8 { experts, _stream: stream.clone() };
                    prime(engine, &cards)?;
                    Ok::<_, anyhow::Error>(cards)
                }).transpose()?,
            },
        };
        Ok((cards, onboard))
    }
}

impl Cards<'_> {
    /// The rows that the experts read: those for the Sparks in FP8, or those of the norm in BF16.
    fn rows(&self) -> Buf {
        let fp8 = match self {
            Self::One { .. } => true,
            Self::OneFp8 { experts, .. } => experts.uses_fp8_input(),
            Self::Two(pair) => pair.uses_fp8_input(),
            #[cfg(test)]
            Self::Nothing => true,
        };
        if fp8 { Buf::Wire } else { Buf::Input }
    }

    fn input(&self, wire: Buffer, bf16: Buffer) -> ExpertInput {
        if self.rows() == Buf::Wire { ExpertInput::Fp8K32(wire.ptr) } else { ExpertInput::Bf16(bf16.ptr) }
    }
}

/// Runs the experts once on rows of zeros, so that no program is loaded while one GPU waits for the other.
fn prime(engine: &Engine<'_>, cards: &Cards<'_>) -> Result<()> {
    let rows = engine.prefill_rows.max(engine.layout.decode_rows);
    // The arena with room for them.
    let wave = usize::from(engine.prefill_rows >= rows);
    for (n, gpu) in engine.gpus.iter().enumerate() {
        let buffer = |buf| engine.buffer(n, wave, buf);
        let (library, stream) = (gpu.stream.device.library, gpu.stream.raw);
        gpu.stream.device.run(|| {
            for buf in [cards.rows(), Buf::RouteIds, Buf::RouteWeights, Buf::Shared] {
                let buffer = buffer(buf)?;
                // SAFETY: a live buffer, ordered on the stream that uses it.
                unsafe { library.cuda_zero_bytes_async(buffer, buffer.bytes, stream)?; }
            }
            let (input, shared) = (cards.input(buffer(Buf::Wire)?, buffer(Buf::Input)?), buffer(Buf::Shared)?);
            let routes = Routes { ids: buffer(Buf::RouteIds)?.ptr, weights: buffer(Buf::RouteWeights)?.ptr };
            // SAFETY: the rows are there, and no GPU waits for another one yet.
            unsafe {
                match cards {
                    Cards::OneFp8 { experts, .. } => experts.prime_whole(input, routes, rows, shared, buffer(Buf::Delta)?, stream, library),
                    Cards::Two(pair) => pair.prime(n, input, routes, rows, SharedHalf::Bf16(shared.ptr.cast()), buffer(Buf::Half)?.ptr),
                    _ => Ok(()),
                }
            }
        })?;
    }
    Ok(())
}

/// Counts the routes of a call of GPU 0. No graph holds it, so `rows` has no padding.
fn count_routes(usage: &ExpertUsage<'_>, call: &ExpertCall, phase: UsagePhase, stream: *mut c_void) -> Result<()> {
    let routes = usage.routes(call.route_ids.device_id, call.layer, phase)?;
    // SAFETY: the routes of the call's rows were written on this stream, and it is drained before the counters go.
    unsafe { routes.record(call.route_ids.ptr, call.rows, None, u32::MAX, true, stream) }
}

/// The request to the Sparks for `rows` rows, whose routes and FP8 rows the transport has copied.
fn request(cfg: &Ling33Config, id: u64, layer: usize, rows: usize, kind: ExpertV2SourceKind,
    routes: Vec<cuteafd_transport::ExpertProtocolV2RouteEntry>, wire: impl Into<bytes::Bytes>) -> Result<ExpertProtocolV2Request> {
    let topk = u32::try_from(cfg.topk)?;
    let descriptors = (0..u32::try_from(rows)?).map(|row| ExpertProtocolV2RowDescriptor {
        row_id: row.into(), source_kind: kind, source_request_id: 1, token_position: row.into(), route_offset: row * topk, route_count: topk,
    }).collect();
    let mut request = ExpertProtocolV2Request::new_bytes(id, 1, u32::try_from(layer)?, u32::try_from(cfg.hidden)?,
        ExpertV2Dtype::Fp8E4m3Ue8m0K32, descriptors, routes, wire.into())?;
    request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
    Ok(request)
}

/// One step or unit on the engine, with the host's side of it.
pub struct Call<'c, 'a> {
    pub engine: &'c Engine<'a>,
    pub host: &'c mut Host<'a>,
    pub job: &'c mut Job,
}

impl Call<'_, '_> {
    /// Counts the routes of a request's call, which GPU 0 makes.
    fn count(&self, call: &ExpertCall, stream: *mut c_void) -> Result<()> {
        let Some(usage) = self.host.usage.as_ref().filter(|_| !self.job.warm_up) else { return Ok(()) };
        count_routes(usage, call, self.job.phase(), stream)
    }
}

impl StepHost for Call<'_, '_> {
    fn embed(&mut self, hidden: Buffer, rows: usize, wave: usize, stream: *mut c_void) -> Result<()> {
        let (engine, job) = (self.engine, &*self.job);
        let lead = engine.lead();
        ensure!(job.tokens.len() == rows, "{} tokens for {rows} rows", job.tokens.len());
        lead.weights.embedding()?.embed(&job.tokens, lead.wave_buffer(wave, "ids")?, 1, hidden, stream)?;
        // The tower's rows come as host memory. Nothing of the first layer has run yet, so the place of its FFN output
        // takes them on the card, from where they are scattered over the rows of their placeholders.
        still::inject(&lead.stream, &job.media, lead.wave_buffer(wave, "delta")?, lead.wave_buffer(wave, "select")?, hidden,
            rows, engine.cfg.hidden)
    }

    fn send(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        // The Sparks work for GPU 0; GPU 1 has the same rows and routes.
        // Experts on the cards are not sent anywhere: a graph runs past this point, and the landing counts their routes.
        if call.gpu > 0 || self.host.on_card(call.layer) { return Ok(()); }
        self.count(&call, stream)?;
        let (cfg, job) = (self.engine.cfg.clone(), &mut *self.job);
        ensure!(job.sent.is_none(), "Ling-3.3's step already waits for experts");
        ensure!(job.decode == (call.wave == 0), "Ling-3.3 expert call decode={} disagrees with wave {}", job.decode, call.wave);
        let slot = if job.decode { 0 } else { call.wave - 1 };
        let kind = if job.decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
        self.host.requests += 1;
        let (id, rows, layer) = (self.host.requests, call.rows, call.layer);
        #[cfg(test)]
        if let Some(recorded) = &self.host.recorded {
            let plane = self.host.prefill_planes.select(job.decode, slot, call.input)?;
            recorded.borrow_mut().push(Exchange {
                landed: false,
                layer,
                rows,
                decode: job.decode,
                packed: job.origins.is_some(),
                request_plane: plane.map(|p| p.slice().ptr as usize),
            });
            job.sent = Some(Sent::Noted(rows));
            return Ok(());
        }
        let send = WaveSend {
            decode: job.decode,
            slot,
            rows,
            topk: cfg.topk,
            wire_row_bytes: cfg.hidden + cfg.hidden / 32,
            sources: [call.route_ids, call.route_weights, call.input],
            origins: job.origins.clone(),
        };
        let (planes, waves) = self.host.spark_send()?;
        // SAFETY: the three buffers hold this call's rows in `stream` order; prefill slots stay
        // unmodified on GPU 0's stream until `land` queues `Waves::land`, and `Backend::terminate`
        // releases all Spark MR registrations before `Engine` drops `gpu.waves`.
        job.sent = Some(Sent::Wave(unsafe {
            planes.send(waves, send, stream, Box::new(move |routes, wire| {
                request(&cfg, id, layer, rows, kind, routes, wire)
            }))?
        }));
        Ok(())
    }

    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        let (rows, hidden) = (call.rows, self.engine.cfg.hidden);
        if self.host.on_card(call.layer) {
            if call.gpu == 0 { self.count(&call, stream)?; }
            let routes = Routes { ids: call.route_ids.ptr, weights: call.route_weights.ptr };
            let (phase, decode) = (self.job.phase(), self.job.decode);
            // SAFETY: the rows and routes were written on this stream, and nothing else uses the experts' output. The
            // sum is rounded to BF16 once, as the Sparks' replies are. On an error the backend stops both GPUs.
            return unsafe {
                let cards = self.host.experts.as_mut().context("Ling-3.3 has no experts on the cards")?;
                let input = cards.input(call.input, call.bf16);
                match cards {
                    Cards::One { experts, combine } => {
                        experts.enqueue_phase(phase, call.layer, rows, input, routes, stream, &mut || ())?;
                        combine.partial(experts.output().cast(), call.shared.ptr.cast(), call.out.ptr, rows, hidden, stream)
                    }
                    Cards::OneFp8 { experts, .. } => experts.enqueue_phase(phase, call.layer, rows, input, routes, call.shared, call.out, stream, &mut || ()),
                    Cards::Two(pair) => {
                        let shared = SharedHalf::Bf16(call.shared.ptr.cast());
                        if decode {
                            pair.enqueue(call.gpu, call.layer, 0, rows, input, routes, call.scratch, shared, call.out.ptr, &mut || ())
                        } else {
                            pair.enqueue_prefill(call.gpu, call.layer, call.wave - 1, rows, input, routes, call.scratch, shared, call.out.ptr, &mut || ())
                        }
                    }
                    #[cfg(test)]
                    Cards::Nothing => Ok(()),
                }
            };
        }
        if call.gpu > 0 {
            // GPU 0 adds the Sparks' reply to its part of the shared expert.
            // SAFETY: two buffers of this GPU with `rows` rows, ordered on its stream.
            return unsafe { copy_device_ordered(self.engine.gpus[call.gpu].stream.device.library, call.out, call.shared, rows * hidden * 2, stream) };
        }
        let sent = self.job.sent.take().context("no Ling-3.3 experts were sent")?;
        ensure!(sent.rows() == rows, "experts of {} rows land in a step of {rows}", sent.rows());
        let ticket = match sent {
            Sent::Wave(ticket) => ticket,
            #[cfg(test)]
            Sent::Noted(_) => {
                let recorded = self.host.recorded.as_ref().context("a noted call without its record")?;
                recorded.borrow_mut().push(Exchange {
                    landed: true,
                    layer: call.layer,
                    rows,
                    decode: self.job.decode,
                    packed: self.job.origins.is_some(),
                    request_plane: None,
                });
                return Ok(());
            }
        };
        let slot = ticket.slot();
        #[cfg(test)]
        if let Some(mock) = &mut self.host.test_exchange {
            mock.wait_landed(&ticket)?;
            mock.waves.land(ticket, stream)?;
            // SAFETY: the reply has landed on this stream, and both buffers hold `rows` rows.
            return unsafe { mock.waves.reduce(slot, call.shared.ptr.cast(), call.out.ptr.cast(), rows, stream) };
        }
        let waves = self.host.spark.as_mut().context("Ling-3.3 has no Sparks")?.exchange()?;
        waves.land(ticket, stream)?;
        // SAFETY: the reply has landed on this stream, and both buffers hold `rows` rows.
        unsafe { waves.reduce(slot, call.shared.ptr.cast(), call.out.ptr.cast(), rows, stream) }
    }

    fn tap(&mut self, boundary: usize, hidden: Buffer, normed: Option<Buffer>, _: usize, _: *mut c_void) -> Result<()> {
        let taps = self.host.taps.as_ref().context("a tap without a drafter")?;
        self.job.taps.iter().try_for_each(|&rows| taps.tap(boundary, hidden, normed, rows))
    }

    fn head(&mut self, input: Buffer, _: usize, stream: *mut c_void) -> Result<()> {
        let (hidden, vocab) = (self.engine.cfg.hidden * 2, self.engine.cfg.vocab * 4);
        let logits = self.engine.logits()?;
        for head in &self.job.heads {
            self.host.project(self.engine, view(input, head.first * hidden, head.rows * hidden)?,
                view(logits, head.to * vocab, head.rows * vocab)?, head.rows, stream)?;
        }
        Ok(())
    }
}
