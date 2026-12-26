//! What a step needs besides its launches: token and image rows, the experts on the cards or on the Sparks, the
//! drafter's copies and the LM head.
use super::{
    engine::{Engine, ExpertCall, StepHost},
    layers::Buf,
    owners::Owner,
    weights::Loaded,
};
use crate::shared::{
    dense_trellis::CoreHead,
    experts::{rtx::{combine::{ExchangeDtype, FusedCombine}, exl3::{Exl3Lane, Exl3Tp2}, pair::Pair, ExpertInput, Routes, RtxExpertLayer, SharedHalf},
        staging::RouteStaging},
    memory::{device::{copy_device_ordered, Stream}, Tag},
    peer_split::RankDevice,
    prefill_pipeline::ReplyOrigins,
    prefix::view,
    spark_intake::SparkLink,
    spark_waves::{single_reply_eligible, WaveTicket},
    vision::still,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::media::MediaChunk;
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsagePhase, UsageStorage}, programs::Programs, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader_ling33::families::ling33::{dense::DenseCard, routed::ActivationClass, Ling33Config};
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
    pub sent: Option<WaveTicket>,
}

impl Job {
    fn phase(&self) -> UsagePhase { if self.decode { UsagePhase::Decode } else { UsagePhase::Prefill } }
}

/// Who takes the hidden states a drafter reads (#1396).
pub trait Taps {
    /// Rows `rows.first..` of `hidden`, the stream before layer `boundary`, go to the drafter's row `rows.to`. After the last
    /// layer `normed` has the same rows after the final norm.
    fn tap(&self, boundary: usize, hidden: Buffer, normed: Option<Buffer>, rows: Rows) -> Result<()>;
}

/// The experts of one kind of activation on one GPU, or a half of each on two.
enum Cards<'a> {
    One { experts: Exl3Lane<'a>, combine: FusedCombine<'a> },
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

/// The experts a card holds, by the activation of their layers: the two kinds are two packages.
pub type CardExperts<'a> = Vec<(ActivationClass, Exl3Tp2<'a>)>;

pub struct Host<'a> {
    experts: Vec<(ActivationClass, Cards<'a>)>,
    /// Layers whose experts are on the cards.
    pub onboard: BTreeSet<usize>,
    pub spark: Option<SparkLink<'a>>,
    /// The programs of an encoded LM head, and the rows of one launch. One in BF16 needs none.
    head: Option<(CoreHead<'a>, usize)>,
    pub taps: Option<Box<dyn Taps + 'a>>,
    /// Counts by layer which experts the rows are routed to, wherever those are.
    pub usage: Option<ExpertUsage<'a>>,
    requests: u64,
}

impl<'a> Host<'a> {
    /// `experts`: by GPU what [`super::experts::mount_cards`] gives, the same kinds on each; empty if the Sparks hold every layer.
    pub fn new(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize, experts: Vec<CardExperts<'a>>,
        spark: Option<SparkLink<'a>>) -> Result<Self> {
        let lead = engine.lead();
        let stream: &Rc<Stream<'a>> = &lead.stream;
        ensure!(experts.is_empty() || experts.len() == engine.gpus.len(), "Ling-3.3's experts are on {} of {} GPUs", experts.len(), engine.gpus.len());
        let onboard = experts.iter().flatten().flat_map(|(_, experts)| experts.layers().iter().copied()).collect::<BTreeSet<_>>();
        let missing = engine.list.layers.iter().find(|layer| layer.routed && !onboard.contains(&layer.layer));
        if let Some(layer) = missing.filter(|_| spark.is_none()) { bail!("nobody has the experts of Ling-3.3's layer {}", layer.layer); }
        let mut gpus = experts.into_iter();
        let cards = match (gpus.next(), gpus.next()) {
            (None, _) => Vec::new(),
            (Some(whole), None) => whole.into_iter().map(|(class, experts)| Ok((class, Cards::One { experts: Exl3Lane::new(experts, stream),
                combine: stream.device.run(|| FusedCombine::new(stream.device.library, ExchangeDtype::Bf16))? }))).collect::<Result<_>>()?,
            (Some(first), Some(second)) => {
                let rows = engine.prefill_rows.max(engine.layout.decode_rows);
                ensure!(first.iter().map(|(class, _)| class).eq(second.iter().map(|(class, _)| class)), "Ling-3.3's GPUs hold different experts");
                first.into_iter().zip(second).map(|((class, first), (_, second))| {
                    let pair = stream.device.run(|| pair(stream.device.library, [lead.rank_device(), engine.gpus[1].rank_device()],
                        [Box::new(first), Box::new(second)], &engine.cfg, rows, engine.layout.decode_rows, engine.waves()))?;
                    prime(engine, &pair)?;
                    Ok((class, Cards::Two(pair)))
                }).collect::<Result<_>>()?
            }
        };
        let head = Self::head(programs, engine, card, logit_rows)?;
        Ok(Self { experts: cards, onboard, spark, head, taps: None, usage: None, requests: 0 })
    }

    fn head(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize) -> Result<Option<(CoreHead<'a>, usize)>> {
        let lead = engine.lead();
        Ok(match lead.weights.head()? {
            Loaded::Bf16(_) => None,
            Loaded::Encoded(weights) => Some((CoreHead::new(programs, weights, logit_rows, lead.stream.device, lead.stream.raw,
                card.head_scratch.as_ref().context("Ling-3.3's plan has no scratch for its LM head")?, Tag::workspace("ling33/head"))?, logit_rows)),
        })
    }

    /// One GPU with every layer's experts on it, none of which computes anything.
    #[cfg(test)]
    pub(super) fn on_fixture(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize) -> Result<Self> {
        ensure!(engine.gpus.len() == 1, "the stand-in for Ling-3.3's experts is for one GPU");
        let onboard = engine.list.layers.iter().filter(|layer| layer.routed).map(|layer| layer.layer).collect();
        let experts = ActivationClass::ALL.map(|class| (class, Cards::Nothing)).into();
        Ok(Self { experts, onboard, spark: None, head: Self::head(programs, engine, card, logit_rows)?, taps: None, usage: None, requests: 0 })
    }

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

    /// What the experts on the cards have allocated, into `inventory`, each kind under its own name.
    pub fn card_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        self.experts.iter().try_for_each(|(class, cards)| match cards {
            Cards::One { experts, .. } => experts.allocation_receipts(inventory, &format!("{}.rank.0", class.package_family())),
            Cards::Two(pair) => pair.allocation_receipts(inventory, &format!("{}.pair", class.package_family())),
            #[cfg(test)]
            Cards::Nothing => Ok(()),
        })
    }

    /// The experts of two GPUs, for their exchange and their route checks.
    pub fn pairs(&self) -> impl Iterator<Item = &Pair<'a>> {
        self.experts.iter().filter_map(|(_, cards)| if let Cards::Two(pair) = cards { Some(pair) } else { None })
    }

    pub fn on_card(&self, layer: usize) -> bool { self.onboard.contains(&layer) }

    fn cards(&mut self, cfg: &Ling33Config, layer: usize) -> Result<&mut Cards<'a>> {
        let class = ActivationClass::for_layer(cfg, layer).with_context(|| format!("Ling-3.3's layer {layer} has no routed experts"))?;
        self.experts.iter_mut().find(|(held, _)| *held == class).map(|(_, cards)| cards)
            .with_context(|| format!("Ling-3.3 has no experts of layer {layer} on the cards"))
    }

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

/// Runs both halves once on rows of zeros, so that no program is loaded while one GPU waits for the other.
fn prime(engine: &Engine<'_>, pair: &Pair<'_>) -> Result<()> {
    let rows = engine.prefill_rows.max(engine.layout.decode_rows);
    // The arena with room for them.
    let wave = usize::from(engine.prefill_rows >= rows);
    for (n, gpu) in engine.gpus.iter().enumerate() {
        let buffer = |buf| engine.buffer(n, wave, buf);
        let (library, stream) = (gpu.stream.device.library, gpu.stream.raw);
        gpu.stream.device.run(|| {
            for buf in [Buf::Wire, Buf::RouteIds, Buf::RouteWeights, Buf::Shared] {
                let buffer = buffer(buf)?;
                // SAFETY: a live buffer, ordered on the stream that uses it.
                unsafe { library.cuda_zero_bytes_async(buffer, buffer.bytes, stream)?; }
            }
            // SAFETY: the rows are there, and no GPU waits for another one yet.
            unsafe {
                pair.prime(n, ExpertInput::Fp8K32(buffer(Buf::Wire)?.ptr), Routes { ids: buffer(Buf::RouteIds)?.ptr, weights: buffer(Buf::RouteWeights)?.ptr },
                    rows, SharedHalf::Bf16(buffer(Buf::Shared)?.ptr.cast()), buffer(Buf::Half)?.ptr)
            }
        })?;
    }
    Ok(())
}

/// Counts the routes of a call that GPU 0 sends. No graph holds a send, so `rows` has no padding.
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
        if call.gpu > 0 { return Ok(()); }
        if let Some(usage) = self.host.usage.as_ref().filter(|_| !self.job.warm_up) { count_routes(usage, &call, self.job.phase(), stream)?; }
        if self.host.on_card(call.layer) { return Ok(()); }
        let (cfg, job) = (self.engine.cfg.clone(), &mut *self.job);
        ensure!(job.sent.is_none(), "Ling-3.3's step already waits for experts");
        let kind = if job.decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
        self.host.requests += 1;
        let (id, rows, layer) = (self.host.requests, call.rows, call.layer);
        let combined = job.origins.as_ref().map_or_else(|| single_reply_eligible(rows, kind), |origins| origins.combined_reply_eligible());
        let origins = job.origins.clone();
        let waves = self.host.spark.as_mut().context("Ling-3.3 has no Sparks")?.exchange()?;
        let layout = RouteStaging::new(rows, cfg.topk, cfg.hidden + cfg.hidden / 32)?;
        // SAFETY: the three buffers hold this call's rows in stream order, and are copied before later work on the
        // stream writes them again.
        job.sent = Some(unsafe {
            waves.send(rows, waves.compact_payload(rows), layout, [call.route_ids, call.route_weights, call.input], stream, combined,
                Box::new(move |routes, wire| {
                    let mut request = request(&cfg, id, layer, rows, kind, routes, wire)?;
                    if let Some(origins) = origins { origins.apply(&mut request)?; }
                    Ok(request)
                }))?
        });
        Ok(())
    }

    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        let (rows, hidden) = (call.rows, self.engine.cfg.hidden);
        if self.host.on_card(call.layer) {
            let (input, routes) = (ExpertInput::Fp8K32(call.input.ptr), Routes { ids: call.route_ids.ptr, weights: call.route_weights.ptr });
            let (phase, decode) = (self.job.phase(), self.job.decode);
            // SAFETY: the rows and routes were written on this stream, and nothing else uses the experts' output. The
            // sum is rounded to BF16 once, as the Sparks' replies are. On an error the backend stops both GPUs.
            return unsafe {
                match self.host.cards(&self.engine.cfg, call.layer)? {
                    Cards::One { experts, combine } => {
                        experts.enqueue_phase(phase, call.layer, rows, input, routes, stream, &mut || ())?;
                        combine.partial(experts.output().cast(), call.shared.ptr.cast(), call.out.ptr, rows, hidden, stream)
                    }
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
        let ticket = self.job.sent.take().context("no Ling-3.3 experts were sent")?;
        ensure!(ticket.rows() == rows, "experts of {} rows land in a step of {rows}", ticket.rows());
        let slot = ticket.slot();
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
