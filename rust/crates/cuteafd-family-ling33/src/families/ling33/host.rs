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
    experts::{
        cache::{ExpertMapState, OnlineCacheTelemetry, PartialExpertCache, SplitWave, SwapEpoch},
        host::{self as expert_host, Cards},
        rtx::{pair::Pair, ExchangeDtype, RtxExpertLayer},
    },
    memory::{device::Stream, Tag},
    peer_split::RankDevice,
    prefill_pipeline::ReplyOrigins,
    prefix::view,
    spark_intake::SparkLink,
    spark_waves::{PrefillRequestPlanes, WaveTicket},
    vision::still,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::media::MediaChunk;
use cuteafd_ffi::{expert_usage::{ExpertUsage, UsagePhase, UsageStorage}, programs::Programs, CuteafdDeviceBuffer as Buffer, NativeLibrary};
use cuteafd_loader_ling33::families::ling33::{dense::DenseCard, Ling33Config};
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
    /// The card's experts and the shared expert of a split prefill call, until it lands.
    pub hot: Option<Buffer>,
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

/// The experts of two GPUs. `lanes` prefill units may be in flight.
pub fn pair<'a>(library: &'a NativeLibrary, gpus: [RankDevice; 2], halves: [Box<dyn RtxExpertLayer + 'a>; 2], cfg: &Ling33Config,
    rows: usize, decode_rows: usize, lanes: usize) -> Result<Pair<'a>> {
    Pair::new(library, gpus, halves, cfg.hidden, cfg.topk, rows, decode_rows, lanes, ExchangeDtype::Bf16)
}

pub struct Host<'a> {
    /// First before `experts`: `OnlineStepDriver`'s `GpuRepackExecutor` drops before `Cards`!
    partial: Option<PartialExpertCache<'a>>,
    experts: Option<Cards<'a>>,
    /// Physical layers whose experts are whole-pinned on the cards (never includes partial remote layers).
    pub onboard: BTreeSet<usize>,
    pub spark: Option<SparkLink<'a>>,
    /// Registered per-prefill-slot GPU wire planes (`Buf::Wire` on GPU 0) for `Waves::send_from`.
    prefill_planes: PrefillRequestPlanes,
    /// The programs of an encoded LM head, and the rows of one launch. One in BF16 needs none.
    head: Option<(CoreHead<'a>, usize)>,
    /// The card's part of the prefill call sent last, until [`Host::enqueue_split`]: all units share its route ids.
    split: Option<(ExpertCall, SplitWave)>,
    pub taps: Option<Box<dyn Taps + 'a>>,
    /// Counts by layer which experts the rows are routed to, wherever those are.
    pub usage: Option<ExpertUsage<'a>>,
    requests: u64,
    #[cfg(test)]
    pub(super) recorded: Option<Recorded>,
    #[cfg(test)]
    pub(super) test_exchange: Option<crate::shared::spark_waves::test_support::MockExchange<'a>>,
    #[cfg(test)]
    pub(super) fail_next_online_begin: Option<String>,
    #[cfg(test)]
    pub(super) fail_next_online_tick: Option<String>,
}

impl<'a> Host<'a> {
    /// `experts`: by GPU what [`super::experts::mount`] gives; none if the Sparks hold every layer.
    pub fn new(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize, experts: OnCards<'a>,
        spark: Option<SparkLink<'a>>) -> Result<Self> {
        Self::new_with_partial(programs, engine, card, logit_rows, experts, None, None, spark)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_partial(
        programs: &'a Programs<'a>,
        engine: &Engine<'a>,
        card: &DenseCard,
        logit_rows: usize,
        experts: OnCards<'a>,
        explicit_onboard: Option<BTreeSet<usize>>,
        partial: Option<PartialExpertCache<'a>>,
        spark: Option<SparkLink<'a>>,
    ) -> Result<Self> {
        if partial.is_some() {
            ensure!(matches!(experts, OnCards::Fitq(_)), "Ling-3.3 partial expert cache requires FITQ 2.0 experts");
        }
        let (cards, installed) = cards(engine, experts)?;
        let onboard = match (explicit_onboard, &partial) {
            (Some(pinned), Some(partial)) => {
                ensure!(engine.gpus.len() == 1, "Ling-3.3 partial expert cache requires 1 coordinator GPU");
                for &layer in &pinned {
                    ensure!(installed.contains(&layer), "pinned Ling-3.3 layer {layer} missing from installed RTX lane");
                    ensure!(!partial.layers().contains_key(&layer), "Ling-3.3 layer {layer} cannot be both whole-pinned and partial");
                }
                for &layer in partial.layers().keys() {
                    ensure!(installed.contains(&layer), "partial Ling-3.3 layer {layer} missing from installed RTX lane");
                }
                pinned
            }
            (Some(pinned), None) => pinned,
            (None, Some(partial)) => {
                ensure!(engine.gpus.len() == 1, "Ling-3.3 partial expert cache requires 1 coordinator GPU");
                installed
                    .iter()
                    .copied()
                    .filter(|layer| !partial.layers().contains_key(layer))
                    .collect()
            }
            (None, None) => installed,
        };
        let missing = engine.list.layers.iter().find(|layer| layer.routed && !onboard.contains(&layer.layer));
        if let Some(layer) = missing.filter(|_| spark.is_none()) { bail!("nobody has the experts of Ling-3.3's layer {}", layer.layer); }
        // SAFETY: GPU 0 writes each prefill slot's `wire` buffer on `lead.stream` before
        // `SendExperts` and never rewrites it until `LandExperts` queues `Waves::land`;
        // `Backend` declares `host` ahead of `engine` and `Backend::terminate` quiesces QPs,
        // drains streams, drains copies, and releases `spark` under `fatal_drain` before
        // `engine` can free `gpu.waves`.
        let prefill_planes = unsafe { PrefillRequestPlanes::from_arenas(engine.lead().prefill_waves(), "wire")? };
        let head = Self::head(programs, engine, card, logit_rows)?;
        Ok(Self { partial, experts: cards, onboard, spark, prefill_planes, head, split: None, taps: None, usage: None, requests: 0,
            #[cfg(test)] recorded: None, #[cfg(test)] test_exchange: None, #[cfg(test)] fail_next_online_begin: None, #[cfg(test)] fail_next_online_tick: None })
    }

    pub fn has_online_expert_cache(&self) -> bool {
        self.partial.as_ref().is_some_and(PartialExpertCache::has_online)
    }

    pub fn online_expert_cache_telemetry(&self) -> Option<OnlineCacheTelemetry> {
        self.partial.as_ref().and_then(PartialExpertCache::telemetry)
    }

    /// Before layer 0 / CUDA graph replay of a decode step: sync any changed `(descriptor_map,
    /// resident_bitset)` tables via ring-framed stream-ordered `sm_copy_regions` (zero `stream.drain()`).
    ///
    /// # Safety
    /// - `stream` must be a valid, live CUDA stream handle on GPU 0 that stays alive until all
    ///   async copies queued on it complete (including on mid-batch error).
    /// - The caller must pair a `Some(token)` result with [`Self::end_online_expert_step`] on the
    ///   same `stream`, and must drain `stream` before dropping `self` (which owns `partial`).
    pub unsafe fn begin_online_expert_step(&mut self, stream: *mut c_void) -> Result<Option<(SwapEpoch, usize)>> {
        #[cfg(test)]
        if let Some(reason) = self.fail_next_online_begin.take() {
            bail!("{reason}");
        }
        let Some(partial) = &mut self.partial else { return Ok(None); };
        // SAFETY: forwarded from this method's `# Safety` contract.
        unsafe { partial.begin_step(stream) }
    }

    /// After a decode step completes submission: record a non-blocking GPU completion event on `stream`.
    ///
    /// # Safety
    /// - `stream` must be the same valid, live CUDA stream handle on GPU 0 passed to the matching
    ///   [`Self::begin_online_expert_step`] call, and must remain live until completion or drain
    ///   before dropping `self`.
    /// - `token` must be the exact unreleased token returned by the immediately preceding
    ///   [`Self::begin_online_expert_step`] call.
    pub unsafe fn end_online_expert_step(&mut self, token: Option<(SwapEpoch, usize)>, stream: *mut c_void) -> Result<()> {
        let Some(token) = token else { return Ok(()); };
        let Some(partial) = &mut self.partial else { return Ok(()); };
        // SAFETY: forwarded from this method's `# Safety` contract.
        unsafe { partial.end_step(token, stream) }
    }

    /// Whether prefill computes on the expert map, so that a call is a step of it.
    pub fn splits_prefill(&self) -> bool {
        self.partial.as_ref().is_some_and(|partial| partial.prefill_split().is_some())
    }

    /// The online expert map for diagnosis; `None` without online swaps.
    pub fn expert_map_state(&self, card: bool) -> Result<Option<ExpertMapState>> {
        self.partial.as_ref().map_or(Ok(None), |partial| partial.map_state(card))
    }

    /// The card's experts of the prefill call that `job` has just sent split, on top of its shared expert. Without such a
    /// call there is no CUDA call either.
    ///
    /// # Safety
    /// `stream` is the one the call was sent on, with the shared expert queued and nothing else split since.
    pub unsafe fn enqueue_split(&mut self, job: &mut Job, hidden: usize, stream: &Stream<'_>) -> Result<()> {
        let Some((call, split)) = self.split.take() else { return Ok(()) };
        let cards = self.experts.as_mut().context("Ling-3.3 has no experts on the cards")?;
        // SAFETY: forwarded; `hot` belongs to this call's unit slot until it lands.
        stream.device.run(|| unsafe { cards.enqueue_masked(&call, split.rtx_ids, split.hot, UsagePhase::Prefill, hidden, stream.raw) })?;
        job.hot = Some(split.hot);
        Ok(())
    }

    /// Pin the active resident-expert map snapshot across one draft + verify + commit round
    /// (`#1520` Step 4 Option C3).
    pub fn begin_online_expert_round(&mut self) {
        let Some(partial) = &mut self.partial else { return; };
        partial.begin_round();
    }

    /// Non-blocking mid-round `#1518` pull/repack transfer pump invoked between draft and verify
    /// while keeping the pinned resident-expert map immutable.
    pub fn pump_online_expert_transfers(&mut self) -> Result<()> {
        let Some(partial) = &mut self.partial else { return Ok(()); };
        partial.pump_transfers()
    }

    /// Release the active round-level map pin before `accept` (or on error/cancel drop).
    pub fn end_online_expert_round(&mut self) {
        let Some(partial) = &mut self.partial else { return; };
        partial.end_round();
    }

    /// Legal step-boundary hook (invoked after step commit): drains route deltas, polls fences,
    /// commits ready swaps, and schedules new `#1518` pulls without stalling.
    pub fn tick_online_expert_cache(&mut self) -> Result<()> {
        #[cfg(test)]
        if let Some(reason) = self.fail_next_online_tick.take() {
            bail!("{reason}");
        }
        let Some(partial) = &mut self.partial else { return Ok(()); };
        partial.tick()
    }

    /// Synchronize the async repack stream during orderly shutdown before dropping arenas.
    pub fn drain_online_repack_shutdown(&self) -> Result<()> {
        let Some(partial) = &self.partial else { return Ok(()); };
        partial.drain_repack_shutdown()
    }

    #[cfg(test)]
    pub(super) fn install_test_partial_cache(&mut self, partial: PartialExpertCache<'a>) {
        self.partial = Some(partial);
    }

    #[cfg(test)]
    pub(super) fn partial_mut(&mut self) -> &mut PartialExpertCache<'a> { self.partial.as_mut().expect("no partial expert cache") }

    #[cfg(test)]
    pub(super) fn clear_test_partial_cache(&mut self) {
        self.partial = None;
    }

    fn head(programs: &'a Programs<'a>, engine: &Engine<'a>, card: &DenseCard, logit_rows: usize) -> Result<Option<(CoreHead<'a>, usize)>> {
        let lead = engine.lead();
        Ok(match lead.weights.head()? {
            Loaded::Bf16(_) => None,
            Loaded::Fp8(_) => bail!("Ling-3.3 has no FP8 LM head"),
            Loaded::Plain8Rot64(_) => bail!("Ling-3.3 has no plain8_rot64 LM head"),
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
        Ok(Self { partial: None, experts: Some(Cards::Nothing), onboard, spark: None, prefill_planes, head: Self::head(programs, engine, card, logit_rows)?, split: None, taps: None, usage: None, requests: 0,
            recorded: (!on_sparks.is_empty()).then(Recorded::default), test_exchange: None, fail_next_online_begin: None, fail_next_online_tick: None })
    }

    /// The same host with `experts` on the GPUs.
    #[cfg(test)]
    pub(super) fn put_experts(&mut self, engine: &Engine<'a>, experts: OnCards<'a>) -> Result<()> {
        (self.experts, self.onboard) = cards(engine, experts)?;
        Ok(())
    }

    fn spark_exchange(&mut self) -> Result<(&PrefillRequestPlanes, &mut crate::shared::spark_waves::Waves<'a>)> {
        #[cfg(test)]
        if let Some(mock) = &mut self.test_exchange {
            return Ok((&self.prefill_planes, &mut mock.waves));
        }
        let waves = self.spark.as_mut().context("Ling-3.3 has no Sparks")?.exchange()?;
        Ok((&self.prefill_planes, waves))
    }

    #[cfg(test)]
    pub(super) fn prefill_planes(&self) -> &PrefillRequestPlanes { &self.prefill_planes }

    /// Everything allocated for the LM head, partial expert cache split/bitset/staging buffers, and
    /// the counters of the routes. The experts on the cards report through [`Self::card_receipts`],
    /// and the Sparks' link checks its own owners when it is made.
    pub fn owners(&self) -> Vec<Owner> {
        let mut out: Vec<Owner> = self.head.as_ref().and_then(|(head, _)| head.allocation_scratch()).into_iter().flat_map(|scratch| &scratch._owners)
            .map(|(name, owner)| Owner::device(format!("ling33.head.0.scratch.{}", name.replace(' ', "_")), owner.raw_buffer()))
            .collect();
        if let Some(partial) = &self.partial {
            out.push(Owner::device("ling33.expert_cache.0.bitsets", partial.bitsets().raw_buffer()));
            out.push(Owner::device("ling33.expert_cache.0.split_rtx_ids", partial.rtx_ids().raw_buffer()));
            out.push(Owner::device("ling33.expert_cache.0.split_cold_masks", partial.cold_masks().raw_buffer()));
            out.push(Owner::device("ling33.expert_cache.0.split_hot_shared", partial.hot_plus_shared().raw_buffer()));
            for (name, plane) in partial.prefill_split().into_iter().flat_map(|split| split.planes(0)) {
                out.push(Owner::device(format!("ling33.expert_cache.0.{name}"), plane.raw_buffer()));
            }
            if let Some(stage) = partial.lane_meta_stage_buffer() {
                out.push(Owner {
                    id: "ling33.expert_cache.0.lane_meta_stage".into(),
                    card: None,
                    address: stage.ptr as u64,
                    bytes: stage.bytes as u64,
                });
            }
        }
        out.extend(self.usage.iter().flat_map(ExpertUsage::allocation_receipts).map(|counters| match counters.storage {
            UsageStorage::Device(buffer) => Owner::device(counters.owner, buffer),
            UsageStorage::Pinned(buffer) => Owner { id: counters.owner, card: None, address: buffer.ptr as u64, bytes: buffer.bytes as u64 },
        }));
        out
    }

    /// What the experts on the cards have allocated, into `inventory`.
    pub fn card_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        if let Some(cards) = &self.experts { cards.allocation_receipts(inventory)?; }
        Ok(())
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

/// What the GPUs run of `experts`, and its layers.
fn cards<'a>(engine: &Engine<'a>, experts: OnCards<'a>) -> Result<(Option<Cards<'a>>, BTreeSet<usize>)> {
    let lead = engine.lead();
    let stream: &Rc<Stream<'a>> = &lead.stream;
    let (count, onboard) = match &experts {
        OnCards::Fitq(gpus) => (gpus.len(), gpus.iter().flat_map(|experts| experts.layers().iter().copied()).collect::<BTreeSet<_>>()),
        OnCards::Fp8(gpus) => (gpus.len(), gpus.iter().flat_map(|experts| experts.layers().iter().copied()).collect()),
    };
    ensure!(count == 0 || count == engine.gpus.len(), "Ling-3.3's experts are on {count} of {} GPUs", engine.gpus.len());
    let rows = engine.prefill_rows.max(engine.layout.decode_rows);
    let two = |halves: [Box<dyn RtxExpertLayer + 'a>; 2]| -> Result<_> {
        let pair = stream.device.run(|| pair(stream.device.library, [lead.rank_device(), engine.gpus[1].rank_device()],
            halves, &engine.cfg, rows, engine.layout.decode_rows, engine.waves()))?;
        // Once for the programs of each activation the halves hold.
        prime(engine, &pair)?;
        Ok(Cards::Two(pair))
    };
    let cards = match experts {
        OnCards::Fitq(gpus) => match <[_; 2]>::try_from(gpus) {
            Ok(halves) => Some(two(halves.map(|half| Box::new(half) as _))?),
            Err(mut whole) => whole.pop().map(|whole| Cards::one(whole, stream)).transpose()?,
        },
        OnCards::Fp8(gpus) => match <[_; 2]>::try_from(gpus) {
            Ok(halves) => Some(two(halves)?),
            Err(mut whole) => whole.pop().map(|whole| {
                let wave = usize::from(engine.prefill_rows >= rows);
                let buffer = |buf| engine.buffer(0, wave, buf);
                let input = if whole.uses_fp8_input() { Buf::Wire } else { Buf::Input };
                // SAFETY: the arena with room for `rows` rows, on its stream, and no step has run yet.
                unsafe { Cards::whole(whole, stream, engine.cfg.hidden, rows, [buffer(input)?, buffer(Buf::RouteIds)?, buffer(Buf::RouteWeights)?,
                    buffer(Buf::Shared)?, buffer(Buf::Delta)?]) }
            }).transpose()?,
        },
    };
    Ok((cards, onboard))
}

/// Runs both halves once on rows of zeros, so that no program is loaded while one GPU waits for the other.
fn prime(engine: &Engine<'_>, pair: &Pair<'_>) -> Result<()> {
    let input = if pair.uses_fp8_input() { Buf::Wire } else { Buf::Input };
    // SAFETY: both ranks own their full startup arenas and these are the pair's streams in rank order.
    unsafe {
        expert_host::prime(pair, engine.gpus.iter().map(|gpu| gpu.stream.as_ref()), engine.prefill_rows, engine.layout.decode_rows,
            [input, Buf::RouteIds, Buf::RouteWeights, Buf::Shared, Buf::Half], |n, wave, buf| engine.buffer(n, wave, buf))
    }
}

/// Counts the routes of a call of GPU 0. No graph holds it, so `rows` has no padding.
fn count_routes(usage: &ExpertUsage<'_>, call: &ExpertCall, phase: UsagePhase, stream: *mut c_void) -> Result<()> {
    let routes = usage.routes(call.route_ids.device_id, call.layer, phase)?;
    // SAFETY: the routes of the call's rows were written on this stream, and it is drained before the counters go.
    unsafe { routes.record(call.route_ids.ptr, call.rows, None, u32::MAX, true, stream) }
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
    fn on_card(&self, layer: usize) -> bool { self.host.on_card(layer) }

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
        if call.gpu > 0 || self.on_card(call.layer) { return Ok(()); }
        self.count(&call, stream)?;
        let (cfg, job) = (&self.engine.cfg, &mut *self.job);
        if job.decode {
            if let Some(&(bitset_off, skip_spark)) = self.host.partial.as_ref().and_then(|p| p.layers().get(&call.layer)) {
                if skip_spark {
                    return Ok(());
                }
                ensure!(job.sent.is_none(), "Ling-3.3's step already waits for experts");
                ensure!(call.wave == 0, "Ling-3.3 partial decode expert call disagrees with wave {}", call.wave);
                let partial = self.host.partial.as_ref().expect("partial cache present");
                ensure!(call.rows <= partial.max_rows(), "Ling-3.3 partial decode rows {} exceed max_rows {}", call.rows, partial.max_rows());
                let route_bytes = call.rows.checked_mul(cfg.topk * 4).context("Ling-3.3 partial route bytes overflow")?;
                let rtx_ids_slice = view(partial.rtx_ids().buffer, 0, route_bytes)?;
                let cold_masks_slice = view(partial.cold_masks().buffer, 0, call.rows * 4)?;
                let bitset_ptr = partial.bitset_ptr(bitset_off);
                let library = self.engine.lead().stream.device.library;
                // SAFETY: route_ids, bitset, rtx_ids, and cold_masks are live device buffers of `call.rows` rows on `stream`.
                unsafe {
                    library.split_routes_by_bitset(
                        call.route_ids.ptr,
                        bitset_ptr,
                        rtx_ids_slice.ptr,
                        cold_masks_slice.ptr,
                        call.rows,
                        cfg.topk,
                        cfg.experts,
                        stream,
                    )?;
                }
                self.host.requests += 1;
                let (send, build) = call.spark_wave_masked(
                    self.host.requests,
                    cfg.hidden,
                    cfg.topk,
                    cold_masks_slice,
                    job.origins.clone(),
                );
                let (planes, waves) = self.host.spark_exchange()?;
                // SAFETY: route_ids, route_weights, wire, and cold_masks hold this call's rows in `stream` order.
                job.sent = Some(Sent::Wave(unsafe { planes.send(waves, send, stream, build)? }));
                return Ok(());
            }
        }
        ensure!(job.sent.is_none(), "Ling-3.3's step already waits for experts");
        ensure!(job.decode == (call.wave == 0), "Ling-3.3 expert call decode={} disagrees with wave {}", job.decode, call.wave);
        self.host.requests += 1;
        #[cfg(test)]
        if let Some(recorded) = &self.host.recorded {
            let (rows, layer) = (call.rows, call.layer);
            let slot = if job.decode { 0 } else { call.wave - 1 };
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
        ensure!(self.host.split.is_none(), "Ling-3.3 sends layer {} before the card's experts of the call before are queued", call.layer);
        let split = match &self.host.partial {
            // SAFETY: GPU 0's routes are ready on `stream`, and `Units::run` queues the card's part before another unit.
            Some(partial) => unsafe { call.split_prefill(partial, self.engine.lead().stream.device.library, stream)? },
            None => None,
        };
        let (send, build) = match &split {
            Some(split) => call.spark_wave_masked(self.host.requests, cfg.hidden, cfg.topk, split.cold_masks, job.origins.clone()),
            None => call.spark_wave(self.host.requests, cfg.hidden, cfg.topk, job.origins.clone()),
        };
        self.host.split = split.map(|split| (call, split));
        let (planes, waves) = self.host.spark_exchange()?;
        // SAFETY: the three buffers hold this call's rows in `stream` order; prefill slots stay
        // unmodified on GPU 0's stream until `land` queues `Waves::land`, and `Backend::terminate`
        // releases all Spark MR registrations before `Engine` drops `gpu.waves`.
        job.sent = Some(Sent::Wave(unsafe { planes.send(waves, send, stream, build)? }));
        Ok(())
    }

    fn land(&mut self, call: ExpertCall, stream: *mut c_void) -> Result<()> {
        let (rows, hidden) = (call.rows, self.engine.cfg.hidden);
        if self.on_card(call.layer) {
            if call.gpu == 0 { self.count(&call, stream)?; }
            let cards = self.host.experts.as_mut().context("Ling-3.3 has no experts on the cards")?;
            // SAFETY: inputs and routes are ready on the rank stream, scratch and output are free,
            // and the backend stops and drains both GPUs on error.
            return unsafe { cards.enqueue(&call, self.job.phase(), hidden, stream) };
        }
        if self.job.decode && call.gpu == 0 {
            if let Some(&(_, skip_spark)) = self.host.partial.as_ref().and_then(|p| p.layers().get(&call.layer)) {
                if skip_spark {
                    let cards = self.host.experts.as_mut().context("Ling-3.3 has no experts on the cards")?;
                    // SAFETY: complete layer filled in static cache; full RTX execution skips Spark wave.
                    return unsafe { cards.enqueue(&call, UsagePhase::Decode, hidden, stream) };
                }
                let (rtx_ids_slice, hot_shared_slice) = {
                    let partial = self.host.partial.as_ref().expect("partial cache present");
                    let route_bytes = rows.checked_mul(self.engine.cfg.topk * 4).context("Ling-3.3 partial route bytes overflow")?;
                    let out_bytes = rows.checked_mul(hidden * 2).context("Ling-3.3 partial output bytes overflow")?;
                    (view(partial.rtx_ids().buffer, 0, route_bytes)?, view(partial.hot_plus_shared().buffer, 0, out_bytes)?)
                };
                let cards = self.host.experts.as_mut().context("Ling-3.3 has no experts on the cards")?;
                // Run hot RTX slots overlapped with the in-flight masked Spark wave before `waves.land`.
                // SAFETY: `rtx_ids_slice` was written by `split_routes_by_bitset` in `send`, `call.shared`
                // was computed between `send` and `land`, and `hot_shared_slice` is disjoint from `call.out`.
                unsafe {
                    cards.enqueue_masked(&call, rtx_ids_slice, hot_shared_slice, UsagePhase::Decode, hidden, stream)?;
                }
                let sent = self.job.sent.take().context("no Ling-3.3 masked experts were sent")?;
                ensure!(sent.rows() == rows, "experts of {} rows land in a step of {rows}", sent.rows());
                let ticket = match sent {
                    Sent::Wave(ticket) => ticket,
                    #[cfg(test)]
                    Sent::Noted(_) => bail!("masked partial expert call must use a Spark wave ticket"),
                };
                #[cfg(test)]
                if let Some(mock) = &mut self.host.test_exchange { mock.wait_landed(&ticket)?; }
                let (_, waves) = self.host.spark_exchange()?;
                // SAFETY: `hot_shared_slice` holds `bf16(rtx_hot + shared)` on `stream`; Spark cold replies
                // reduce into `call.out` ordered after `waves.land`.
                return unsafe { call.land_with_shared(waves, ticket, hot_shared_slice, stream) };
            }
        }
        // GPU 1 contributes its shared rows directly at the join.
        if call.gpu > 0 { return Ok(()); }
        let sent = self.job.sent.take().context("no Ling-3.3 experts were sent")?;
        ensure!(self.host.split.is_none(), "Ling-3.3's layer {} lands without the card's experts", call.layer);
        let hot = self.job.hot.take();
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
        #[cfg(test)]
        if let Some(mock) = &mut self.host.test_exchange { mock.wait_landed(&ticket)?; }
        let (_, waves) = self.host.spark_exchange()?;
        // SAFETY: the matching GPU 0 ticket and both BF16 row buffers belong to this step on `stream`. `hot` has the shared
        // expert in it.
        unsafe { call.land_with_shared(waves, ticket, hot.unwrap_or(call.shared), stream) }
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
