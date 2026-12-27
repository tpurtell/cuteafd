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
    experts::rtx::{combine::{ExchangeDtype, FusedCombine}, exl3::{Exl3Lane, Exl3Tp2}, pair::Pair, ExpertInput, Routes, RtxExpertLayer, SharedHalf},
    memory::{device::{copy_device_ordered, Stream}, Tag},
    peer_split::RankDevice,
    prefill_pipeline::ReplyOrigins,
    prefix::view,
    spark_intake::SparkLink,
    spark_waves::{PrefillRequestPlanes, WaveSend, WaveTicket},
    speculation::dflash::TargetHead,
    vision::still,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::media::MediaChunk;
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsagePhase, UsageStorage}, programs::Programs, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader_glm54::families::glm54::{DenseCard, GlmLoopConfig, LayerPlan};
use cuteafd_loader_placement::placement::planner::{CoordinatorDevices, Receipt};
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

/// The experts on the cards.
enum Cards<'a> {
    One { experts: Exl3Lane<'a>, combine: FusedCombine<'a> },
    /// A half of every expert on each GPU.
    Two(Pair<'a>),
    /// Of one GPU, whose real ones need the programs of a build. They add nothing.
    #[cfg(test)]
    Nothing,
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
            (Some(whole), None) => Some(Cards::One { experts: Exl3Lane::new(whole, stream),
                combine: stream.device.run(|| FusedCombine::new(stream.device.library, ExchangeDtype::Bf16))? }),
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

    fn spark_send(&mut self) -> Result<(&PrefillRequestPlanes, &mut crate::shared::spark_waves::Waves<'a>)> {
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
            out.extend(expert_owners(devices, self.onboard.len(), |inventory| match cards {
                Cards::One { experts, .. } => experts.allocation_receipts(inventory, "rank.0"),
                Cards::Two(pair) => pair.allocation_receipts(inventory, "pair"),
                #[cfg(test)]
                Cards::Nothing => Ok(()),
            })?);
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

/// Counts the routes of a call that GPU 0 sends, at its physical layer. No graph holds a send, so `rows` has no padding.
pub(super) fn count_routes(usage: &ExpertUsage<'_>, call: &ExpertCall, phase: UsagePhase, stream: *mut c_void) -> Result<()> {
    let routes = usage.routes(call.route_ids.device_id, call.physical, phase)?;
    // SAFETY: the routes of the call's rows were written on this stream, and it is drained before the counters go.
    unsafe { routes.record(call.route_ids.ptr, call.rows, None, u32::MAX, true, stream) }
}

/// The request to the Sparks for `rows` rows, whose routes and FP8 rows the transport has copied.
fn request(cfg: &GlmLoopConfig, id: u64, layer: usize, rows: usize, kind: ExpertV2SourceKind,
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
        // Nothing of the first layer has run yet, so the place of its FFN output is free.
        still::inject(&lead.stream, &job.media, lead.wave_buffer(wave, "delta")?, lead.wave_buffer(wave, "select")?, hidden,
            rows, engine.cfg.hidden)
    }

    fn send(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        // The Sparks work for GPU 0; GPU 1 has the same rows and routes.
        if call.gpu > 0 { return Ok(()); }
        if let Some(usage) = self.host.usage.as_ref().filter(|_| !self.job.warm_up) { count_routes(usage, &call, self.job.phase(), stream)?; }
        if self.host.on_card(call.physical) { return Ok(()); }
        let (cfg, job) = (self.engine.cfg.clone(), &mut *self.job);
        ensure!(job.sent.is_none(), "GLM-5.4's step already waits for experts");
        ensure!(job.decode == (call.wave == 0), "GLM-5.4 expert call decode={} disagrees with wave {}", job.decode, call.wave);
        let slot = if job.decode { 0 } else { call.wave - 1 };
        let kind = if job.decode { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill };
        self.host.requests += 1;
        let (id, rows, layer) = (self.host.requests, call.rows, call.physical);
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
        job.sent = Some(unsafe {
            planes.send(waves, send, stream, Box::new(move |routes, wire| {
                request(&cfg, id, layer, rows, kind, routes, wire)
            }))?
        });
        Ok(())
    }

    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        let (rows, hidden) = (call.rows, self.engine.cfg.hidden);
        if self.host.on_card(call.physical) {
            let (input, routes) = (ExpertInput::Fp8K32(call.input.ptr), Routes { ids: call.route_ids.ptr, weights: call.route_weights.ptr });
            // SAFETY: the rows and routes were written on this stream, and nothing else uses the experts' output. The
            // sum is rounded to BF16 once, as the Sparks' replies are. On an error the backend stops both GPUs.
            return unsafe {
                match self.host.experts.as_mut().context("GLM-5.4 has no experts on the cards")? {
                    Cards::One { experts, combine } => {
                        experts.enqueue_phase(self.job.phase(), call.physical, rows, input, routes, stream, &mut || ())?;
                        combine.partial(experts.output().cast(), call.shared.ptr.cast(), call.out.ptr, rows, hidden, stream)
                    }
                    #[cfg(test)]
                    Cards::Nothing => Ok(()),
                    Cards::Two(pair) => {
                        let shared = SharedHalf::Bf16(call.shared.ptr.cast());
                        if self.job.decode {
                            pair.enqueue(call.gpu, call.physical, 0, rows, input, routes, call.scratch, shared, call.out.ptr, &mut || ())
                        } else {
                            pair.enqueue_prefill(call.gpu, call.physical, call.wave - 1, rows, input, routes, call.scratch, shared, call.out.ptr, &mut || ())
                        }
                    }
                }
            };
        }
        if call.gpu > 0 {
            // GPU 0 adds the Sparks' reply to its part of the shared expert.
            // SAFETY: two buffers of this GPU with `rows` rows, ordered on its stream.
            return unsafe { copy_device_ordered(self.engine.gpus[call.gpu].stream.device.library, call.out, call.shared, rows * hidden * 2, stream) };
        }
        let ticket = self.job.sent.take().context("no GLM-5.4 experts were sent")?;
        ensure!(ticket.rows() == rows, "experts of {} rows land in a step of {rows}", ticket.rows());
        let slot = ticket.slot();
        #[cfg(test)]
        if let Some(mock) = &mut self.host.test_exchange {
            mock.wait_landed(&ticket)?;
            mock.waves.land(ticket, stream)?;
            // SAFETY: the reply has landed on this stream, and both buffers hold `rows` rows.
            return unsafe { mock.waves.reduce(slot, call.shared.ptr.cast(), call.out.ptr.cast(), rows, stream) };
        }
        let waves = self.host.spark.as_mut().context("GLM-5.4 has no Sparks")?.exchange()?;
        waves.land(ticket, stream)?;
        // SAFETY: the reply has landed on this stream, and both buffers hold `rows` rows.
        unsafe { waves.reduce(slot, call.shared.ptr.cast(), call.out.ptr.cast(), rows, stream) }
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
