//! What a step needs besides its launches: token and image rows, the experts on the card or on the Sparks, the
//! drafter's copies and the LM head.
use super::{
    draft::Drafter,
    engine::{Engine, ExpertCall, StepHost},
    owners::{experts as expert_owners, Owner},
    experts::calls_per_layer,
    schedule::Buf,
    weights::Loaded,
};
use crate::shared::{
    dense_trellis::CoreHead,
    experts::{
        host::{self as expert_host, Cards, Fp8Call},
        rtx::{exl3::Exl3Tp2, pair::Pair, ExchangeDtype, RtxExpertLayer},
    },
    memory::{device::{copy_device_ordered, Stream}, Tag},
    peer_split::RankDevice,
    prefill_pipeline::ReplyOrigins,
    prefix::view,
    spark_intake::SparkLink,
    spark_waves::{PrefillRequestPlanes, WaveTicket},
    speculation::dflash::TargetHead,
    vision::still,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::media::MediaChunk;
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsagePhase, UsageStorage}, programs::Programs, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader_glm54::families::glm54::{DenseCard, GlmLoopConfig, LayerPlan};
use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Receipt};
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
    /// Image rows, which replace the rows of their placeholder tokens.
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

impl ExpertCall {
    /// Both visits of a looped layer use the same physical experts.
    fn routed(self) -> Fp8Call {
        Fp8Call { gpu: self.gpu, wave: self.wave, layer: self.physical, rows: self.rows, input: self.input, bf16: None,
            route_ids: self.route_ids, route_weights: self.route_weights, scratch: self.scratch, shared: self.shared, out: self.out }
    }
}

/// The experts of two GPUs. `lanes` prefill units may be in flight.
pub fn pair<'a>(library: &'a NativeLibrary, gpus: [RankDevice; 2], halves: [Box<dyn RtxExpertLayer + 'a>; 2], cfg: &GlmLoopConfig,
    rows: usize, decode_rows: usize, lanes: usize) -> Result<Pair<'a>> {
    let mut pair = Pair::new(library, gpus, halves, cfg.hidden, cfg.topk, rows, decode_rows, lanes, ExchangeDtype::Bf16)?;
    // The route check counts the calls of a step; both cycles call the looped layers.
    pair.set_calls(calls_per_layer(&LayerPlan::new(cfg)))?;
    Ok(pair)
}

pub struct Host<'a> {
    experts: Option<Cards<'a>>,
    /// Physical layers whose experts are on the cards.
    pub onboard: BTreeSet<usize>,
    pub spark: Option<SparkLink<'a>>,
    /// Registered per-prefill-slot GPU wire planes (`Buf::Wire` on GPU 0) for `Waves::send_from`.
    prefill_planes: PrefillRequestPlanes,
    /// The programs of an encoded LM head, and the rows of one launch. One in BF16 needs none.
    head: Option<(CoreHead<'a>, usize)>,
    pub drafter: Option<Drafter<'a>>,
    /// Counts by physical layer which experts the rows are routed to, wherever those are.
    pub usage: Option<ExpertUsage<'a>>,
    requests: u64,
    #[cfg(test)]
    pub(super) test_exchange: Option<crate::shared::spark_waves::test_support::MockExchange<'a>>,
}

impl<'a> Host<'a> {
    pub fn new(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize, experts: Vec<Option<Exl3Tp2<'a>>>,
        spark: Option<SparkLink<'a>>) -> Result<Self> {
        let lead = engine.lead();
        let stream: &Rc<Stream<'a>> = &lead.stream;
        let experts = experts.into_iter().flatten().collect::<Vec<_>>();
        ensure!(experts.is_empty() || experts.len() == engine.gpus.len(), "GLM-5.4's experts are on {} of {} GPUs", experts.len(), engine.gpus.len());
        let onboard = experts.iter().flat_map(|experts| experts.layers().iter().copied()).collect::<BTreeSet<_>>();
        let missing = engine.lists.decode.layers.iter().find(|layer| layer.routed && !onboard.contains(&layer.physical));
        if let Some(layer) = missing.filter(|_| spark.is_none()) { bail!("nobody has the experts of GLM-5.4's layer {}", layer.physical); }
        let mut experts = experts.into_iter();
        let mut cards = match (experts.next(), experts.next()) {
            (None, _) => None,
            (Some(whole), None) => Some(Cards::one(whole, stream)?),
            (Some(first), Some(second)) => {
                let rows = engine.prefill_rows.max(engine.layout.decode_rows);
                Some(Cards::Two(stream.device.run(|| pair(stream.device.library, [lead.rank_device(), engine.gpus[1].rank_device()],
                    [Box::new(first), Box::new(second)], &engine.cfg, rows, engine.layout.decode_rows, engine.waves()))?))
            }
        };
        if let Some(Cards::Two(pair)) = &mut cards { prime(engine, pair)?; }
        Self::with(programs, engine, card, logit_rows, cards, onboard, spark)
    }

    fn with(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize, experts: Option<Cards<'a>>,
        onboard: BTreeSet<usize>, spark: Option<SparkLink<'a>>) -> Result<Self> {
        let lead = engine.lead();
        let stream = &lead.stream;
        // SAFETY: GPU 0 writes each prefill slot's `wire` buffer on `lead.stream` before
        // `SendExperts` and never rewrites it until `LandExperts` queues `Waves::land`;
        // `Backend` declares `host` ahead of `engine` and `Backend::terminate` quiesces QPs,
        // drains streams, drains copies, and releases `spark` under `fatal_drain` before
        // `engine` can free `gpu.waves`.
        let prefill_planes = unsafe { PrefillRequestPlanes::from_arenas(lead.prefill_waves(), "wire")? };
        let head = match lead.weights.head()? {
            Loaded::Bf16(_) => None,
            Loaded::Fp8(_) => bail!("GLM-5.4 has no FP8 LM head"),
            Loaded::Encoded(weights) => Some((CoreHead::new(programs, weights, logit_rows, stream.device, stream.raw,
                card.head_scratch.as_ref().context("GLM-5.4's plan has no scratch for its LM head")?, Tag::workspace("glm54/head"))?, logit_rows)),
        };
        Ok(Self { experts, onboard, spark, prefill_planes, head, drafter: None, usage: None, requests: 0,
            #[cfg(test)] test_exchange: None })
    }

    fn spark_exchange(&mut self) -> Result<(&PrefillRequestPlanes, &mut crate::shared::spark_waves::Waves<'a>)> {
        #[cfg(test)]
        if let Some(mock) = &mut self.test_exchange {
            return Ok((&self.prefill_planes, &mut mock.waves));
        }
        let waves = self.spark.as_mut().context("GLM-5.4 has no Sparks")?.exchange()?;
        Ok((&self.prefill_planes, waves))
    }

    #[cfg(test)]
    pub(super) fn prefill_planes(&self) -> &PrefillRequestPlanes { &self.prefill_planes }

    /// With stand-ins for the halves of two GPUs, which add up on the host, or with experts of one GPU that do nothing. `calls` is off for a
    /// pair that nobody told of the looped layers.
    #[cfg(test)]
    pub(super) fn on_fixture(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, onboard: BTreeSet<usize>,
        halves: Option<[Box<dyn RtxExpertLayer + 'a>; 2]>, calls: bool) -> Result<Self> {
        let cards = halves.map(|halves| {
            let (cfg, rows) = (&engine.cfg, engine.prefill_rows.max(engine.layout.decode_rows));
            let (library, gpus) = (engine.lead().stream.device.library, [0, 1].map(|n| engine.gpus[n].rank_device()));
            let mut pair = engine.lead().stream.device.run(|| if calls {
                pair(library, gpus, halves, cfg, rows, engine.layout.decode_rows, engine.waves())
            } else {
                Pair::new(library, gpus, halves, cfg.hidden, cfg.topk, rows, engine.layout.decode_rows, engine.waves(), ExchangeDtype::Bf16)
            })?;
            pair.sum_on_host();
            pair.check_routes_every(1);
            prime(engine, &pair)?;
            Ok::<_, anyhow::Error>(Cards::Two(pair))
        }).transpose()?.unwrap_or(Cards::Nothing);
        Self::with(programs, engine, card, engine.layout.decode_rows, Some(cards), onboard, None)
    }

    /// Everything allocated for the LM head, the experts on the cards and the counters of the routes. The drafter reports
    /// via [`Self::draft_receipts`], and the Sparks' link verifies its own construction owners.
    pub fn owners(&self, devices: &[i32]) -> Result<Vec<Owner>> {
        let head = self.head.as_ref().and_then(|(head, _)| head.allocation_scratch()).into_iter().flat_map(|scratch| &scratch._owners)
            .map(|(name, owner)| Owner::device(format!("glm54.head.0.scratch.{}", name.replace(' ', "_")), owner.raw_buffer()));
        let mut out = head.collect::<Vec<_>>();
        if let Some(cards) = &self.experts {
            out.extend(expert_owners(devices, self.onboard.len(), |inventory| cards.allocation_receipts(inventory))?);
        }
        out.extend(self.usage.iter().flat_map(ExpertUsage::allocation_receipts).map(|counters| match counters.storage {
            UsageStorage::Device(buffer) => Owner::device(counters.owner, buffer),
            UsageStorage::Pinned(buffer) => Owner { id: counters.owner, card: None, address: buffer.ptr as u64, bytes: buffer.bytes as u64 },
        }));
        Ok(out)
    }

    /// Physical receipts of the loaded drafter and, when remote, its bridge.
    pub fn draft_receipts(&self, devices: &[i32]) -> Result<Vec<Receipt>> {
        let Some(drafter) = &self.drafter else { return Ok(Vec::new()); };
        drafter.allocation_receipts(CoordinatorDevices::new(devices)?)
    }

    /// The experts of two GPUs, for their exchange and their route checks.
    pub fn pair(&self) -> Option<&Pair<'a>> { if let Some(Cards::Two(pair)) = &self.experts { Some(pair) } else { None } }

    pub fn on_card(&self, physical: usize) -> bool { self.onboard.contains(&physical) }

    /// Logits of `rows` rows after the final norm, on the engine's stream.
    fn project(&self, engine: &Engine<'a>, input: Buffer, logits: Buffer, rows: usize, stream: *mut c_void) -> Result<()> {
        match (engine.lead().weights.head()?, &self.head) {
            // The drafts of many requests are more rows than the head's scratch holds.
            (Loaded::Encoded(weights), Some((head, most))) => (0..rows).step_by(*most).try_for_each(|first| {
                let (count, hidden, vocab) = ((rows - first).min(*most), engine.cfg.hidden * 2, engine.cfg.vocab_size * 4);
                head.launch(weights, view(input, first * hidden, count * hidden)?, view(logits, first * vocab, count * vocab)?, count, stream)
            }),
            // In FP32 and row by row, so a row's logits do not depend on how many others there are.
            // SAFETY: live buffers of this device with `rows` rows, checked by the callers' views.
            (Loaded::Bf16(weight), None) => unsafe {
                engine.lead().stream.device.library.vocab_head_rows(input.ptr, weight.ptr, logits.ptr.cast(), rows, engine.cfg.hidden,
                    engine.cfg.vocab_size, stream)
            },
            _ => bail!("GLM-5.4's LM head and its programs differ"),
        }
    }

    /// The head for the drafter's rows.
    pub fn target_head<'h>(&'h self, engine: &'h Engine<'a>) -> TargetHead<'h> {
        let device_id = engine.lead().stream.device.id;
        TargetHead::Launch(Box::new(move |input, logits, rows, stream| {
            let buffer = |ptr, bytes| Buffer { ptr, bytes, device_id, flags: 0 };
            self.project(engine, buffer(input.cast_mut(), rows * engine.cfg.hidden * 2),
                buffer(logits.cast(), rows * engine.cfg.vocab_size * 4), rows, stream)
        }))
    }
}

/// Runs both halves once on rows of zeros, so that no program is loaded while one GPU waits for the other.
fn prime(engine: &Engine<'_>, pair: &Pair<'_>) -> Result<()> {
    // SAFETY: both ranks own their full startup arenas and these are the pair's streams in rank order.
    unsafe {
        expert_host::prime(pair, engine.gpus.iter().map(|gpu| gpu.stream.as_ref()), engine.prefill_rows, engine.layout.decode_rows,
            [Buf::Wire, Buf::RouteIds, Buf::RouteWeights, Buf::Shared, Buf::Half], |n, wave, buf| engine.buffer(n, wave, buf))
    }
}

/// Counts the routes of a call that GPU 0 sends, at its physical layer. No graph holds a send, so `rows` has no padding.
pub(super) fn count_routes(usage: &ExpertUsage<'_>, call: &ExpertCall, phase: UsagePhase, stream: *mut c_void) -> Result<()> {
    let routes = usage.routes(call.route_ids.device_id, call.physical, phase)?;
    // SAFETY: the routes of the call's rows were written on this stream, and it is drained before the counters go.
    unsafe { routes.record(call.route_ids.ptr, call.rows, None, u32::MAX, true, stream) }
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
        // Nothing of the first layer has run yet, so the place of its FFN output is free.
        still::inject(&lead.stream, &job.media, lead.wave_buffer(wave, "delta")?, lead.wave_buffer(wave, "select")?, hidden,
            rows, engine.cfg.hidden)
    }

    fn send(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        // The Sparks work for GPU 0; GPU 1 has the same rows and routes.
        if call.gpu > 0 { return Ok(()); }
        if let Some(usage) = self.host.usage.as_ref().filter(|_| !self.job.warm_up) { count_routes(usage, &call, self.job.phase(), stream)?; }
        if self.host.on_card(call.physical) { return Ok(()); }
        let (cfg, job) = (&self.engine.cfg, &mut *self.job);
        ensure!(job.sent.is_none(), "GLM-5.4's step already waits for experts");
        ensure!(job.decode == (call.wave == 0), "GLM-5.4 expert call decode={} disagrees with wave {}", job.decode, call.wave);
        self.host.requests += 1;
        let (send, build) = call.routed().spark_wave(self.host.requests, cfg.hidden, cfg.topk, job.origins.clone());
        let (planes, waves) = self.host.spark_exchange()?;
        // SAFETY: the three buffers hold this call's rows in `stream` order; prefill slots stay
        // unmodified on GPU 0's stream until `land` queues `Waves::land`, and `Backend::terminate`
        // releases all Spark MR registrations before `Engine` drops `gpu.waves`.
        job.sent = Some(unsafe { planes.send(waves, send, stream, build)? });
        Ok(())
    }

    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        let call = call.routed();
        let (rows, hidden) = (call.rows, self.engine.cfg.hidden);
        if self.host.on_card(call.layer) {
            let cards = self.host.experts.as_mut().context("GLM-5.4 has no experts on the cards")?;
            // SAFETY: inputs and routes are ready on the rank stream, scratch and output are free,
            // and the backend stops and drains both GPUs on error.
            return unsafe { cards.enqueue(&call, self.job.phase(), hidden, stream) };
        }
        if call.gpu > 0 {
            // GPU 0 adds the Sparks' reply to its part of the shared expert.
            // SAFETY: two buffers of this GPU with `rows` rows, ordered on its stream.
            return unsafe { copy_device_ordered(self.engine.gpus[call.gpu].stream.device.library, call.out, call.shared, rows * hidden * 2, stream) };
        }
        let ticket = self.job.sent.take().context("no GLM-5.4 experts were sent")?;
        ensure!(ticket.rows() == rows, "experts of {} rows land in a step of {rows}", ticket.rows());
        #[cfg(test)]
        if let Some(mock) = &mut self.host.test_exchange { mock.wait_landed(&ticket)?; }
        let (_, waves) = self.host.spark_exchange()?;
        // SAFETY: the matching GPU 0 ticket and both BF16 row buffers belong to this step on `stream`.
        unsafe { call.land(waves, ticket, stream) }
    }

    fn tap(&mut self, boundary: usize, hidden: Buffer, _: usize, _: *mut c_void) -> Result<()> {
        let drafter = self.host.drafter.as_ref().context("a tap without a drafter")?;
        self.job.taps.iter().try_for_each(|tap| drafter.tap(boundary, hidden.ptr, tap.first, tap.rows, tap.to))
    }

    fn head(&mut self, input: Buffer, _: usize, stream: *mut c_void) -> Result<()> {
        let (hidden, vocab) = (self.engine.cfg.hidden * 2, self.engine.cfg.vocab_size * 4);
        let logits = self.engine.logits()?;
        for head in &self.job.heads {
            self.host.project(self.engine, view(input, head.first * hidden, head.rows * hidden)?,
                view(logits, head.to * vocab, head.rows * vocab)?, head.rows, stream)?;
        }
        Ok(())
    }
}
