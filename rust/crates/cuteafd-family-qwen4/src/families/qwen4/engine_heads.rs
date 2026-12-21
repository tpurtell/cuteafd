//! Flash Next's head split over two GPUs (`ATTENTION_PLACEMENT=heads`, #863).
//!
//! Both GPUs run every layer. Attention (GDN and full) and the shared expert run as halves
//! (`qwen42_*`) whose FP32 outputs are partials; everything else is whole and computes the same
//! bits on both GPUs from the same streams:
//!
//! - Attention: each GPU sends its FP32 partial, and both add the two in rank order, rounded once
//!   to BF16 `delta`. In prefill each GPU also picks the index blocks of half the rows for both.
//! - MoE: each GPU adds its FP32 routed and shared halves and sends that, as BF16 by default
//!   (`CUTEAFD_TP2_EXCHANGE=f32` keeps FP32); both add the two payloads in rank order.
//! - The embedding, PLE, the final mixer and the head are GPU 0's. At the entry, before a PLE
//!   layer and where a layer hook reads the streams, GPU 0 finishes the streams alone and sends
//!   them, instead of its own MoE payload. GPU 1 always sends its payload, so each GPU's last
//!   read of a receive buffer precedes the peer's next write to it.
//!
//! The MTP layer isn't split. It runs whole on GPU 0 from the streams that GPU 0 finished, with its own KV, the whole
//! programs and whole experts, and sends GPU 1 nothing. Overlapping prefill units are not supported yet.
use super::*;
use crate::shared::experts::rtx::{combine::{Combine, FusedCombine, SharedHalf}, pair::Pair, ExchangeDtype, ExpertInput, Routes,
    RtxExpertLayer};
use crate::shared::peer_split::{PeerExchange, RankDevice, DIRECT};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_qwen4::families::qwen4::head_split;

pub(super) const PREFIX: &str = "qwen42_";
pub(super) const SHARED: &str = "qwen42_shared";
pub(super) const GDN_COMMIT: &str = "qwen42_gdn_commit";

/// What a partial is of; with the layer's parity it names the receive slot.
#[derive(Clone, Copy)]
enum Phase { Attention, Moe }

/// Rows per launch of the prefill `index_topk` program.
const SCORE_ROWS: usize = 256;

/// Where GPU 1's rows start when both GPUs pick blocks. It is a whole number of launches, so each launch
/// is one that a single GPU would make too, with the same bits.
fn score_split(rows: usize) -> Option<usize> { (rows > SCORE_ROWS).then(|| (rows / 2).next_multiple_of(SCORE_ROWS)) }

/// One prefill unit or decode step is in flight at a time, so every call uses the first lane's four slots.
///
/// A wait only shows that a push has arrived, so the next push into the same plane must itself follow the peer's
/// last use of it. All of a GPU's pushes, waits and sums run in order on its one stream, and a GPU waits for a push
/// that the peer queued after that use:
/// - Attention and MoE slots: layer `i + 2` reuses those of layer `i`. By then the sender has waited for the peer's
///   attention partial of layer `i + 1`, which every layer has and which follows the peer's sums of layer `i`.
/// - Streams of GPU 1 (DIRECT): GPU 0 has waited for GPU 1's MoE payload, which follows all of its work on the old
///   streams. GPU 1 therefore sends its payload in every layer, also where GPU 0 finishes the streams alone.
/// - Index blocks (DIRECT): the peer read them before its attention partial of that layer, which the sender waited for.
/// - From one call to the next: GPU 0 has waited for the last MoE payload, and GPU 1 first waits for GPU 0's streams.
///
/// The test below checks this for every plane (`order::check_reuse`).
fn slot(layer: usize, phase: Phase) -> usize { 2 * (layer % 2) + phase as usize }

/// One GPU's partials in a step workspace.
pub(super) struct Partials<'a> {
    /// FP32 rows: the attention partial, then the MoE partial before its rounding, or with an FP32 link the
    /// MoE payload itself.
    pub sum: Dev<'a>,
    /// The BF16 MoE payload.
    pub payload: Dev<'a>,
}

impl<'a> Workspace<'a> {
    pub(super) fn partials(&self) -> Result<&Partials<'a>> { self.half.as_ref().context("Qwen workspace without head-split partials") }
}

/// The routed halves and the links the two GPUs sum their partials over.
pub struct HeadSplit<'a> {
    pub pair: Pair<'a>,
    pub exchange: PeerExchange<'a>,
    attention: FusedCombine<'a>,
}

impl<'a> HeadSplit<'a> {
    /// Both routed halves ready to run, and their links.
    #[allow(clippy::too_many_arguments)]
    pub fn new(library: &'a NativeLibrary, devices: [RankDevice; 2], experts: [Box<dyn RtxExpertLayer + 'a>; 2],
        hidden: usize, topk: usize, rows: usize, decode_rows: usize, lanes: usize) -> Result<Self> {
        let split = Self::unprimed(library, devices, experts, hidden, topk, rows, decode_rows, lanes)?;
        split.prime(library, devices, hidden, topk, rows)?;
        Ok(split)
    }

    /// Links for `lanes` units of `rows` rows, as [`head_split::exchange_requests`] prices them.
    #[allow(clippy::too_many_arguments)]
    fn unprimed(library: &'a NativeLibrary, devices: [RankDevice; 2], experts: [Box<dyn RtxExpertLayer + 'a>; 2],
        hidden: usize, topk: usize, rows: usize, decode_rows: usize, lanes: usize) -> Result<Self> {
        let Combine::FusedAllReduce { exchange } = Combine::fused_from_env(ExchangeDtype::Bf16)? else {
            anyhow::bail!("the Qwen head split sums its MoE partials on both GPUs") };
        let attention = ExchangeDtype::F32;
        tracing::info!(moe = ?exchange, ?attention, "Qwen head split link formats");
        Ok(Self {
            pair: Pair::new(library, devices, experts, hidden, topk, rows, decode_rows, 1, exchange)?,
            exchange: PeerExchange::new_abortable(library, devices, 4 * lanes, (rows * hidden * 4).max(256),
                decode_rows * hidden * 4)?,
            attention: FusedCombine::new(library, attention)?,
        })
    }

    /// Runs both routed halves once at every capacity over zeroed rows, freed before the caches are allocated.
    fn prime(&self, library: &'a NativeLibrary, devices: [RankDevice; 2], hidden: usize, topk: usize, rows: usize) -> Result<()> {
        for (rank, at) in devices.into_iter().enumerate() {
            Device { library, id: at.device }.run(|| {
                let plane = |bytes: usize| -> Result<Allocation<'a>> {
                    let plane = Allocation::new(Device { library, id: at.device }, bytes, Tag::workspace("qwen4/head-split-prime"))?;
                    library.cuda_zero_bytes(plane.buffer, plane.buffer.bytes)?;
                    Ok(plane)
                };
                let planes = [rows * hidden * 2, rows * topk * 4, rows * topk * 4, rows * hidden * 4, rows * hidden * 4, rows * hidden * 4]
                    .into_iter().map(plane).collect::<Result<Vec<_>>>()?;
                let [input, ids, weights, half, sum, out] = &planes[..] else { unreachable!() };
                let input = if self.pair.uses_fp8_input() { ExpertInput::Fp8K32(input.buffer.ptr) } else { ExpertInput::Bf16(input.buffer.ptr) };
                // SAFETY: zeroed, disjoint maximum-row planes on this GPU; `prime` drains the stream before they drop.
                unsafe { self.pair.prime(rank, input, Routes { ids: ids.buffer.ptr, weights: weights.buffer.ptr }, rows,
                    SharedHalf::F32 { half: half.buffer, sum: sum.buffer }, out.buffer.ptr) }
            })?;
        }
        Ok(())
    }
}

/// One GPU's geometry, after checking that the engine can run these halves.
pub(super) fn geometry(cfg: &Qwen4Config, weights: &Qwen4Weights<'_>, owners: &[usize],
    ranks: &[(Device<'_>, &Programs<'_>, Rc<crate::shared::memory::device::Stream<'_>>)], decode_rows: usize,
    kv_format: cuteafd_core::GqaRowServingLayout) -> Result<Qwen4Config> {
    ensure!(owners.is_empty() && ranks.len() == head_split::RANKS && weights.peer_layers.len() == weights.layers.len(),
        "the Qwen head split needs every layer on both GPUs");
    ensure!(decode_rows <= DECODE_ROWS, "the Qwen head split runs up to {DECODE_ROWS} decode rows");
    ensure!(weights.layers.iter().zip(&weights.peer_layers).all(|(a, b)| a.half && b.half && a.attention == b.attention),
        "the two GPUs hold different Qwen layers");
    for (_, programs, _) in ranks { head_split::check_programs(kv_format, |name| programs.contains(name))?; }
    cfg.tp2_half()
}

/// One call's rows on both GPUs, and the buffer (0 or 1) its current streams are in.
struct Call<'w, 'a> {
    work: [&'w Workspace<'a>; 2],
    rows: usize,
    cur: usize,
}

impl<'a> Qwen4Engine<'a> {
    fn head_split(&self) -> Result<&HeadSplit<'a>> {
        match &self.experts {
            Some(Experts::Hybrid(HybridExperts { local: Some(LocalRouted::Heads(split)), .. })) => Ok(split),
            _ => anyhow::bail!("ATTENTION_PLACEMENT=heads needs its routed halves on both GPUs"),
        }
    }

    /// GPU `rank`'s half of layer `index`.
    fn half_layer(&self, rank: usize, index: usize) -> &Qwen4Layer<'a> {
        if rank == 0 { &self.weights.layers[index] } else { &self.weights.peer_layers[index] }
    }

    /// Every layer over `t` rows on both GPUs. The embedded rows are in GPU 0's streams `cur` and each GPU's
    /// step tables are staged; returns the buffer that holds GPU 0's final streams.
    ///
    /// With `graphs`, what a GPU runs between two exchanges replays as one graph of its own: the attention half, the
    /// step into the FFN, and where GPU 0 finishes the streams alone, that. Pushes and waits stay outside, and no wait
    /// is queued before its push, so a graph never holds up the GPU that it waits for. Router, shared half and routed
    /// experts launch directly. With `head` the last graph ends in the logits and their greedy tokens.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn heads_layers(&self, work: [&Workspace<'a>; 2], tables: &StepTables, t: usize, cur: usize, graphs: bool, head: bool,
        mut on_layer: LayerHook<'_>, forced: CheckedForced<'_>) -> Result<usize> {
        let split = self.head_split()?;
        // One stream per GPU orders each plane's last use before its next write, see [`slot`].
        ensure!((0..2).all(|rank| split.exchange.stream(rank) == self.gdn_banks[rank].stream), "the Qwen head split's exchange left the engine's streams");
        split.pair.begin_checks(&[t], false)?;
        let mut call = Call { work, rows: t, cur };
        let (rows, cap) = (Scalar::I32(i32::try_from(t)?), if tables.decode { self.decode_cap() } else { "m4096" });
        let (h, layers) = (self.cfg.hidden, self.weights.layers.len());
        let sent = split.pair.combine.payload_bytes(t, h);
        let run = |part: Part, index: usize, body: &dyn Fn() -> Result<()>| if graphs {
            self.replay(GraphKey::heads(part, index, t, self.weights.layers.get(index).map(|layer| layer.attention), tables), body)
        } else { body() };
        if self.cfg.ple_layers.contains(&0) {
            self.on_owner(0, || {
                self.finish_ple(work[0])?;
                self.ple(work[0], &work[0].streams[call.cur], self.half_layer(0, 0), rows, tables.spec)
            })?;
        }
        self.heads_send(split, &call)?;
        // Whether a layer starts from GPU 0's finished streams, not from the previous layer's MoE payloads.
        let mut sent_streams = true;
        for index in 0..layers {
            let full = self.weights.layers[index].attention == Qwen4Attention::Full;
            let score = if tables.decode || !tables.long || !full { None } else { score_split(t) };
            let (entered, streams) = (sent_streams, call.cur);
            for rank in 0..2 {
                self.on_owner(rank, || {
                    let (w, layer) = (work[rank], self.half_layer(rank, index));
                    if !entered { split.exchange.wait(rank, slot(index - 1, Phase::Moe))?; }
                    run(Part::Attention, index, &|| {
                        if entered { self.hc_pre(w, streams, layer, rows)?; } else {
                            self.heads_add(&split.pair.combine, split, &call, rank, slot(index - 1, Phase::Moe), self.moe_payload(split, w)?.0)?;
                            self.post_pre(w, streams, layer, "attn", rows)?;
                        }
                        if !full { return self.gdn(w, index, layer, rows, cap, tables.spec); }
                        let (cache, tails, blocks) = self.cache(index, tables.spec)?;
                        self.attend_records(w, Some(index), layer, cache, tails, blocks, rows, cap, tables, None)?;
                        if score.is_some() { return Ok(()); }
                        let pages = w.attention_tables([0; 2], tables.page_width);
                        if tables.long { self.index_topk(w, blocks, 0..t, cap, tables, pages.pools)?; }
                        self.attend_blocks(w, Some(index), layer, cache, rows, cap, tables, pages, None)
                    })?;
                    match score {
                        Some(at) => self.heads_blocks(split, &call, rank, index, tables, at),
                        None => split.exchange.push(rank, slot(index, Phase::Attention), self.attention_out(w, layer)?, t * h * 4),
                    }
                })?;
            }
            if score.is_some() {
                for rank in 0..2 {
                    self.on_owner(rank, || {
                        let (w, layer) = (work[rank], self.half_layer(rank, index));
                        split.exchange.wait(rank, DIRECT)?;
                        self.attend_blocks(w, Some(index), layer, self.cache(index, tables.spec)?.0, rows, cap, tables, w.attention_tables([0; 2], tables.page_width), None)?;
                        split.exchange.push(rank, slot(index, Phase::Attention), self.attention_out(w, layer)?, t * h * 4)
                    })?;
                }
            }
            if !entered { call.cur ^= 1; }
            let forced_rows = forced.map(|f| f(index)).transpose()?.flatten();
            let next = index + 1;
            let finish = next == layers || self.cfg.ple_layers.contains(&next) || on_layer.is_some() || forced_rows.is_some();
            let streams = call.cur;
            for rank in 0..2 {
                self.on_owner(rank, || {
                    let (w, layer) = (work[rank], self.half_layer(rank, index));
                    split.exchange.wait(rank, slot(index, Phase::Attention))?;
                    run(Part::Ffn, index, &|| {
                        self.heads_add(&split.attention, split, &call, rank, slot(index, Phase::Attention), self.attention_out(w, layer)?)?;
                        self.post_pre(w, streams, layer, "mlp", rows)
                    })?;
                    self.moe_front(w, index, layer, t, rows)?;
                    self.heads_experts(split, w, rank, index, t)?;
                    // GPU 1 always sends. GPU 0 does unless it finishes the streams alone.
                    if rank == 0 && finish { return Ok(()); }
                    split.exchange.push(rank, slot(index, Phase::Moe), self.moe_payload(split, w)?.0, sent)
                })?;
            }
            call.cur ^= 1;
            sent_streams = finish;
            if finish {
                let ple = next < layers && self.cfg.ple_layers.contains(&next);
                self.on_owner(0, || {
                    let (w, streams) = (work[0], call.cur);
                    split.exchange.wait(0, slot(index, Phase::Moe))?;
                    if ple { self.finish_ple(w)?; }
                    let post = || {
                        self.heads_add(&split.pair.combine, split, &call, 0, slot(index, Phase::Moe), self.moe_payload(split, w)?.0)?;
                        self.post(w, &mut { streams }, rows)
                    };
                    let done = &w.streams[streams ^ 1];
                    let enter_ple = || if ple { self.ple(w, done, self.half_layer(0, next), rows, tables.spec) } else { Ok(()) };
                    if graphs && (ple || head) {
                        return run(Part::Finish, next, &|| {
                            post()?;
                            enter_ple()?;
                            if next < layers { return Ok(()); }
                            self.head(w, done, t, rows, t)?;
                            self.select_greedy(w, t)
                        });
                    }
                    post()?;
                    let bytes = t * HC * h * 2;
                    if let Some(hook) = on_layer.as_mut() { hook(index, &self.download(done, bytes)?)?; }
                    if let Some(forced) = forced_rows {
                        ensure!(forced.len() == bytes, "teacher-forced streams of the wrong size");
                        self.library.copy_h2d(CuteafdDeviceBuffer { bytes, ..done.buffer }, &forced)?;
                    }
                    enter_ple()
                })?;
                call.cur ^= 1;
                if next < layers { self.heads_send(split, &call)?; }
            }
            crate::shared::console::layer_mark(index);
        }
        split.pair.finish_checks()?;
        Ok(call.cur)
    }

    /// Picks this GPU's side of full layer `index`'s blocks and sends them; the peer's land in the other rows, which
    /// this GPU last read before the attention partial that the peer has waited for since.
    fn heads_blocks(&self, split: &HeadSplit<'a>, call: &Call<'_, 'a>, rank: usize, index: usize, tables: &StepTables, at: usize) -> Result<()> {
        let (w, mine) = (call.work[rank], if rank == 0 { 0..at } else { at..call.rows });
        self.index_topk(w, self.cache(index, tables.spec)?.2, mine.clone(), "m4096", tables, w.attention_tables([0; 2], tables.page_width).pools)?;
        let row = self.block_row_bytes();
        let plane = |gpu: usize| call.work[gpu].blocks.buffer.ptr.wrapping_byte_add(mine.start * row);
        split.exchange.push_to(rank, DIRECT, plane(rank), plane(1 - rank), mine.len() * row)
    }

    /// GPU 0's finished streams to GPU 1, which finishes none of its own.
    fn heads_send(&self, split: &HeadSplit<'a>, call: &Call<'_, 'a>) -> Result<()> {
        let stride = HC * self.cfg.hidden * 2;
        let streams = |rank: usize| call.work[rank].live(&call.work[rank].streams[call.cur], stride);
        split.exchange.push_to(0, DIRECT, streams(0), streams(1), call.rows * stride)?;
        split.exchange.wait(1, DIRECT)
    }

    /// Adds the peer's partial in `slot`, which this GPU has waited for, to `own` in rank order, into `delta`.
    fn heads_add(&self, combine: &FusedCombine<'_>, split: &HeadSplit<'a>, call: &Call<'_, 'a>, rank: usize, slot: usize, own: *mut c_void)
        -> Result<()> {
        let received = split.exchange.recv(rank, slot)?;
        let (first, second) = if rank == 0 { (own, received) } else { (received, own) };
        // SAFETY: this GPU's partial and `delta` are live `[rows, H]` planes; the caller's wait orders the peer's before this.
        unsafe { combine.sum(first, second, call.work[rank].live(&call.work[rank].delta, self.cfg.hidden * 2).cast(), call.rows,
            self.cfg.hidden, self.execution_stream()) }
    }

    /// This GPU's MoE payload on the link, and the scratch of its sum before a BF16 link rounds it.
    fn moe_payload(&self, split: &HeadSplit<'a>, w: &Workspace<'a>) -> Result<(*mut c_void, CuteafdDeviceBuffer)> {
        let (partials, h) = (w.partials()?, self.cfg.hidden);
        Ok(match split.pair.combine.exchange {
            // The attention partial left `sum` before this layer's MoE.
            ExchangeDtype::Bf16 => (w.live(&partials.payload, h * 2), w.live_buffer(&partials.sum, h * 4)),
            ExchangeDtype::F32 => (w.live(&partials.sum, h * 4), CuteafdDeviceBuffer::default()),
        })
    }

    /// This GPU's routed half of layer `index` plus its shared half, as the MoE payload.
    fn heads_experts(&self, split: &HeadSplit<'a>, w: &Workspace<'a>, rank: usize, index: usize, t: usize) -> Result<()> {
        let h = self.cfg.hidden;
        let input = if split.pair.uses_fp8_input() { ExpertInput::Fp8K32(w.wire.buffer.ptr) } else { ExpertInput::Bf16(w.live(&w.x, h * 2)) };
        let (payload, sum) = self.moe_payload(split, w)?;
        // SAFETY: this GPU's planes hold `t` rows and are live until its stream drains; the routes are out of the
        // router's logits, which then carry the packed routes; the payload leaves before the next layer reuses it.
        unsafe {
            split.pair.enqueue(rank, index, 0, t, input, Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr },
                w.router_logits.buffer, SharedHalf::F32 { half: w.live_buffer(&w.shared, h * 4), sum }, payload,
                &mut || crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), "Qwen head split abort"))
        }
    }
}

impl UnitHooks<'_, '_, '_, '_, '_, '_, '_, '_, '_> {
    /// The call's units one after the other, each through every layer on both GPUs.
    pub(super) fn run_heads(&mut self, units: &[crate::shared::prefill_pipeline::Unit]) -> Result<()> {
        use crate::shared::prefill_pipeline::PrefillHooks;
        for unit in units {
            self.begin_unit(unit)?;
            self.engine.on_owner(1, || self.select(1, unit))?;
            if self.engine.ple.is_some() { *self.engine.ple_pending.borrow_mut() = self.pending[unit.index].take(); }
            let cur = self.engine.heads_layers([self.workspace(0)?, self.workspace(1)?], &self.tables[unit.index], unit.rows.len(), 0,
                false, false, None, None)?;
            self.current[unit.index][0] = cur;
            self.end_unit(unit)?;
            self.commit_unit(unit)?;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::shared::experts::rtx::{combine::host_kernels, PartialDtype, RtxShard};
    use crate::shared::memory::device::Stream;
    use crate::shared::peer_split::order::{self, Step};
    use cuteafd_ffi::native_library_lifetime_fixture::{Fixture, RecordedProgramLaunch};
    use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::{qwen_heads_resolve_reserve, qwen_heads_step_requests, QwenAdmissionInputs};
    use serde_json::Value;
    use std::collections::BTreeMap;

    /// The exporter's entries of every program an eager Flash Next head-split step launches.
    const PROGRAMS: &str = include_str!("fixtures/head_split_programs.json");
    const LAYERS: usize = 4;
    const SLOTS: usize = 3;
    const PREFILL: usize = 700;

    /// A routed half of every layer, or without a rank the MTP layer's whole experts, that computes nothing.
    struct Routed<'a> { rank: Option<u8>, output: Allocation<'a> }
    impl RtxExpertLayer for Routed<'_> {
        fn shard(&self) -> RtxShard { self.rank.map_or(RtxShard::Whole, |rank| RtxShard::Tp2 { rank }) }
        fn partial(&self) -> PartialDtype { PartialDtype::F32 }
        fn uses_fp8_input(&self) -> bool { true }
        fn layers(&self) -> &[usize] { if self.rank.is_some() { &[0, 1, 2, 3] } else { &[LAYERS] } }
        fn device(&self) -> i32 { self.output.device.id }
        fn workspace_bytes(&self) -> usize { self.output.buffer.bytes }
        fn output(&self) -> *mut c_void { self.output.buffer.ptr }
        unsafe fn enqueue(&mut self, _: usize, _: usize, input: ExpertInput, _: Routes, _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
            ensure!(matches!(input, ExpertInput::Fp8K32(_)), "the experts read the FP8 rows");
            Ok(())
        }
    }

    /// Every pointer of `launch` lies on the GPU it ran on, and holds the extent the manifest gives it.
    fn check_pointers(fixture: &Fixture, library: &NativeLibrary, entry: &Value, launch: &RecordedProgramLaunch) -> Result<()> {
        for (pointer, &at) in entry["pointers"].as_array().context("pointers")?.iter().zip(&launch.ptrs) {
            if unused(entry, pointer, launch, at) { continue; }
            let what = format!("{} {} on GPU {}", entry["name"], pointer["name"], launch.device);
            let (device, available) = fixture.device_extent(library, at)?.with_context(|| format!("{what} points nowhere"))?;
            ensure!(device == launch.device, "{what} points at GPU {device}");
            if let Some(bytes) = extent(pointer, launch)? { ensure!(bytes <= available, "{what} needs {bytes} bytes, has {available}"); }
        }
        Ok(())
    }

    /// What both GPUs queued, as steps of [`order::check_reuse`], over all calls on one engine.
    struct Recorded<'f> { fixture: &'f Fixture, library: &'f NativeLibrary, entries: &'f [Value], streams: [usize; 2], events: usize, operations: usize,
        steps: Vec<Step>,
        /// What each captured graph holds, and how many graph launches were read.
        graphs: BTreeMap<i32, Vec<Step>>, replayed: usize }

    impl Recorded<'_> {
        fn gpu(&self, stream: usize) -> usize { self.streams.iter().position(|&at| at == stream).expect("work on an engine stream") }

        /// Adds everything queued since the last call, a replayed graph as what it recorded, and returns that.
        /// `launches` are the program launches among it.
        fn add(&mut self, launches: &[RecordedProgramLaunch]) -> Result<&[Step]> {
            let added = self.steps.len();
            let graphs = self.fixture.graph_launches(self.library)?;
            let events = self.fixture.events()?;
            let queued = self.fixture.peer_operations(self.library)?;
            let (mut operations, mut launches) = (queued[self.operations..].iter(), launches.iter());
            let sums = host_kernels::take_sums();
            let mut sums = sums.iter();
            // A new graph is launched directly after its capture, so what it recorded stands here already.
            let (mut start, mut captured) = (0, None);
            for event in events[self.events..].chars() {
                match event {
                    '[' => start = self.steps.len(),
                    ']' => {
                        let steps = self.steps[start..].to_vec();
                        ensure!(steps.iter().all(|step| matches!(step, Step::Use { .. })), "an exchange inside a graph");
                        captured = Some(steps);
                    }
                    '!' => {
                        let graph = graphs.get(self.replayed).context("a graph launch")?;
                        self.replayed += 1;
                        match captured.take() {
                            Some(steps) => { self.graphs.insert(*graph, steps); }
                            None => self.steps.extend(self.graphs.get(graph).context("a captured graph")?.iter().cloned()),
                        }
                    }
                    'p' | 'w' | 'c' => {
                        let op = operations.next().context("a peer operation")?;
                        let gpu = self.gpu(op.stream);
                        if event == 'w' { self.steps.push(Step::Wait { gpu, flag: op.flag }); }
                        else if op.bytes > 0 {
                            self.steps.push(Step::Use { gpu, plane: op.src..op.src + op.bytes, what: "a push".into() });
                            self.steps.push(Step::Write { gpu, plane: op.dst..op.dst + op.bytes });
                        }
                        if event == 'p' { self.steps.push(Step::Signal { gpu, flag: op.flag }); }
                    }
                    '+' => {
                        let sum = sums.next().context("a sum")?;
                        let gpu = self.gpu(sum.stream);
                        self.steps.extend(sum.inputs.iter().chain([&sum.output]).map(|&(at, bytes)| Step::Use { gpu, plane: at..at + bytes, what: "a sum".into() }));
                    }
                    'k' => {
                        let launch = launches.next().context("a launch")?;
                        let entry = &self.entries[launch.index as usize];
                        for (pointer, &at) in entry["pointers"].as_array().context("pointers")?.iter().zip(&launch.ptrs) {
                            if unused(entry, pointer, launch, at) { continue; }
                            // A plane without a fixed size counts up to its allocation's end.
                            let bytes = match extent(pointer, launch)? {
                                Some(bytes) => bytes,
                                None => self.fixture.device_extent(self.library, at)?.context("a live plane")?.1,
                            };
                            self.steps.push(Step::Use { gpu: launch.device as usize, plane: at..at + bytes,
                                what: format!("{} {} with {:?}", entry["name"], pointer["name"], launch.scalars) });
                        }
                    }
                    _ => {}
                }
            }
            ensure!(operations.next().is_none() && launches.next().is_none() && sums.next().is_none(), "work without its event");
            (self.events, self.operations) = (events.len(), queued.len());
            Ok(&self.steps[added..])
        }
    }

    /// The null speculative record of a compact-index writer outside speculative steps (the MTP layer's), which it never touches.
    fn unused(entry: &Value, pointer: &Value, launch: &RecordedProgramLaunch, at: usize) -> bool {
        at == 0 && pointer["name"] == "replay" && entry["op"] == "attn_post_c" && launch.scalars.get(1) == Some(&0)
    }

    /// The bytes of `pointer` that `launch` may touch, where the manifest gives a size.
    fn extent(pointer: &Value, launch: &RecordedProgramLaunch) -> Result<Option<usize>> {
        let rows = launch.scalars[0] as u32 as usize;
        let count = pointer["shape"].as_str().context("shape")?.trim_matches(['[', ']']).split(',').map(|n| match n {
            "rows" => Some(rows), "slots" => Some(SLOTS), n => n.parse().ok(),
        }).product::<Option<usize>>();
        let width = match pointer["dtype"].as_str() { Some("uint8" | "int8") => 1, Some("bfloat16") => 2, Some("int64") => 8, _ => 4 };
        Ok(count.map(|count| count * width))
    }

    /// GPU 1 starts on a launch boundary and both GPUs have rows.
    #[test]
    fn block_picking_splits_between_whole_launches() {
        assert_eq!([1, 64, 256].map(score_split), [None; 3]);
        for rows in 257..=4096 {
            let at = score_split(rows).unwrap();
            assert!(at % SCORE_ROWS == 0 && (1..rows).contains(&at) && at.abs_diff(rows - at) <= 2 * SCORE_ROWS, "{rows}: {at}");
        }
        assert_eq!(score_split(4096), Some(2048));
    }

    /// An engine of `pages` record pages and `slots` state slots over four layers on the CPU fixture: real workspaces,
    /// caches, exchange and program launches, none of which compute. With a `link` both GPUs split every layer by heads;
    /// without one, GPU 0 runs whole layers with their shared expert only. Native `mtp` runs on GPU 0 in either case.
    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn on_fixture(kv_format: cuteafd_core::GqaRowServingLayout, link: Option<ExchangeDtype>, mtp: bool, has_ple: bool, pages: usize, slots: usize,
        run: impl for<'a> FnOnce(&Fixture, &'a NativeLibrary, Qwen4Engine<'a>, [RankDevice; 2], &Value) -> Result<()>) -> Result<()> {
        // A process has one graph cache per device.
        static GRAPHS: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _graphs = GRAPHS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut cfg = Qwen4Config::from_hf(&cuteafd_loader_placement::plan::testing::qwen4_config(LAYERS))?;
        cfg.ple_dim = 2560;
        cfg.ple_layers = if has_ple { vec![1] } else { Vec::new() };
        cfg.mtp_layers = usize::from(mtp);
        // The head over the test model's vocabulary.
        let manifest: Value = serde_json::from_str(&PROGRAMS.replace("248320", &cfg.vocab_size.to_string()))?;
        let entries = manifest["programs"].as_array().context("programs")?;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for id in 0..2 { fixture.configure_memory(&library, id, 96 << 30)?; }
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.register_programs(&library, entries)?;
        fixture.accept_program_launches(&library)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let programs = [0, 1].map(|rank| devices[rank].run(|| library.programs()?.with_manifest_value(manifest.clone())).unwrap());
        let streams = [Rc::new(Stream::new(devices[0])?), Rc::new(Stream::new(devices[1])?)];
        let peers = [0, 1].map(|rank| RankDevice { device: devices[rank].id, stream: streams[rank].raw });
        let halves = |rank: usize| (0..LAYERS).map(|layer| Qwen4Layer::stand_in(devices[rank], cfg.attention[layer], link.is_some())).collect::<Result<Vec<_>>>();
        let one = |rank: usize| Allocation::new(devices[rank], 64 << 20, crate::shared::memory::TEST);
        let weights = Qwen4Weights { layers: halves(0)?, peer_layers: if link.is_some() { halves(1)? } else { Vec::new() }, mixer: [one(0)?, one(0)?, one(0)?],
            head: Qwen4Head::Fp8 { values: one(0)?, scales: one(0)? }, mtp: mtp.then(|| Ok::<_, anyhow::Error>(crate::families::qwen4::weights::MtpWeights {
                layer: Qwen4Layer::stand_in(devices[0], Qwen4Attention::Full, false)?, norm_hidden: one(0)?, norm_embed: one(0)?, feedback: crate::families::qwen4::weights::MtpFeedback::Fused([one(0)?, one(0)?]),
                mixer: [one(0)?, one(0)?, one(0)?] })).transpose()? };
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let path = dir.path().join("embedding.bin");
        std::fs::File::create(&path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;
        let source = crate::shared::token_io::EmbedSource { path, offset: 0, vocab: cfg.vocab_size, hidden: cfg.hidden,
            snapshot: None, tensor_name: "embedding".into() };
        let (embedding, ()) = devices[0].run(|| TokenEmbedding::load(&library, source, crate::shared::token_io::EmbedPlacement::Gpu, || Ok(())))?;
        let ranks = [(devices[0], &programs[0], Rc::clone(&streams[0])), (devices[1], &programs[1], Rc::clone(&streams[1]))];
        let ple = has_ple.then(|| devices[0].run(|| crate::families::qwen4::ple::PleTable::stand_in(&library, dir.path().join("ple.bin"), &cfg, PREFILL, 1, DECODE_ROWS)))
            .transpose()?;
        // MTP keeps twelve upload events per prefill row and GPU, of which the fixture has few.
        let prefill = if mtp { 128 } else { PREFILL };
        let mut engine = Qwen4Engine::new_placed_with_decode_rows(&library, cfg.clone(), weights, ple, if link.is_some() { &[] } else { &[0; LAYERS] },
            if link.is_some() { &ranks } else { &ranks[..1] }, 8192, prefill, None, pages, slots, DECODE_ROWS, kv_format, embedding)?;
        let Some(link) = link else {
            engine.set_experts(Experts::SharedOnly);
            return run(&fixture, &library, engine, peers, &manifest);
        };
        // GPU 0's and GPU 1's half of the one full layer, then the whole MTP layer.
        let width = |cfg: &Qwen4Config| cfg.kv_record_bytes(kv_format);
        let mut caches = vec![(0, width(&cfg.tp2_half()?)), (1, width(&cfg.tp2_half()?))];
        if mtp { caches.push((0, width(&cfg))); }
        assert_eq!(engine.paged_buffers().iter().map(|cache| (cache.planes[0].device_id, cache.width.record)).collect::<Vec<_>>(), caches);
        // Three GDN halves' convolution and recurrent state, and the full layer's index tail.
        assert_eq!(engine.slot_regions(1).iter().filter(|region| region.device_id == 1).count(), 3 * 2 + 1, "GPU 1's per-slot state");

        let experts = |gpu: usize, rank: Option<u8>| -> Result<Box<dyn RtxExpertLayer + '_>> { Ok(Box::new(Routed { rank,
            output: Allocation::new(devices[gpu], PREFILL * cfg.hidden * 4, crate::shared::memory::TEST)? })) };
        // GPU 1 holds the wider half; one half on both GPUs isn't a pair.
        let halves = [0, 1].map(|gpu| cuteafd_loader_qwen4::placement::families::qwen4::expert_half(cuteafd_loader_placement::placement::AttentionPlacement::Heads, gpu) as u8);
        assert_eq!(halves, [1, 0]);
        assert!(devices[0].run(|| HeadSplit::unprimed(&library, peers, [experts(0, Some(0))?, experts(1, Some(0))?], cfg.hidden, cfg.topk, PREFILL, DECODE_ROWS, 1)).is_err());
        let mut split = devices[0].run(|| HeadSplit::unprimed(&library, peers, [experts(0, Some(halves[0]))?, experts(1, Some(halves[1]))?], cfg.hidden, cfg.topk, PREFILL, DECODE_ROWS, 1))?;
        split.pair.combine.exchange = link;
        split.pair.sum_on_host();
        split.attention = host_kernels::load(&library, ExchangeDtype::F32).0;
        split.prime(&library, peers, cfg.hidden, cfg.topk, PREFILL)?;
        // Both links take the requests the planner charges, one by one.
        let allocated = |link: &PeerExchange<'_>| [0, 1].map(|rank| link.allocation_buffers().into_iter()
            .filter(|(owner, name, _)| *owner == rank && name != "peer.progress").map(|(.., buffer)| buffer.bytes as u64).collect::<Vec<_>>());
        assert_eq!(allocated(&split.pair.routes), [0; 2].map(|_: i32| head_split::route_requests(cfg.topk, PREFILL)));
        assert_eq!(allocated(&split.exchange), [0; 2].map(|_: i32| head_split::exchange_requests(cfg.hidden as u64, PREFILL as u64, 1).unwrap()));
        engine.set_experts(Experts::Hybrid(HybridExperts { local: Some(LocalRouted::Heads(split)), local_layers: (0..LAYERS).collect(),
            transport: Vec::new(), mtp: mtp.then(|| Ok::<_, anyhow::Error>(MtpExperts::Whole(crate::shared::experts::rtx::pair::Whole::on_host(
                &library, 0, experts(0, None)?, cfg.hidden, PREFILL)?))).transpose()?, terminal: None }));

        run(&fixture, &library, engine, peers, &manifest)
    }

    /// The engine's own step. Each call ends with both streams drained, which fails on a wait without its push,
    /// and with as many waits as pushes.
    #[test]
    fn every_step_drains_both_gpus_and_launches_each_half_on_its_own_planes() -> Result<()> {
        for (kv_format, link, has_ple) in [(cuteafd_core::GqaRowServingLayout::Fp8, ExchangeDtype::Bf16, true),
            (cuteafd_core::GqaRowServingLayout::Bf16, ExchangeDtype::F32, false)] {
            on_fixture(kv_format, Some(link), false, has_ple, 64, SLOTS, |fixture, library, engine, peers, manifest|
                check_steps(fixture, library, engine, peers, manifest, kv_format, has_ple))?;
        }
        Ok(())
    }

    /// The drafter's workspaces are the planner's, its steps launch whole programs on GPU 0 only and send nothing, and a
    /// speculative cycle stays within its planes, in order on both GPUs. A cached tail keeps each cache's own width.
    #[test]
    fn the_drafter_runs_whole_on_gpu_0_beside_the_halves() -> Result<()> {
        use crate::families::qwen4::{prefix::Qwen4Prefix, speculate::{self, DraftSeq, DraftTiming, MtpSeq, Verified}};
        use cuteafd_engine::prefix::{PrefixFamily, TailCopy};
        const DRAFTS: usize = 3;
        for (kv_format, link) in [(cuteafd_core::GqaRowServingLayout::Fp8, ExchangeDtype::Bf16), (cuteafd_core::GqaRowServingLayout::Bf16, ExchangeDtype::F32)] {
            on_fixture(kv_format, Some(link), true, true, 64, SLOTS, |fixture, library, mut engine, peers, manifest| {
                let (cfg, rows) = (engine.cfg.clone(), engine.prefill_rows);
                let units = cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows: 64, waves: 2 }.validate()?;
                for shape in [None, Some(units)] {
                    engine.prefill_shape = shape;
                    for gpu in 0..2 {
                        let steps = qwen_heads_step_requests(&QwenAdmissionInputs { cfg: &cfg, layers: LAYERS, mtp: gpu == 0, kv_format,
                            manifest: Some(manifest), prefill_rows: rows as u64, prefill_shape: shape, slots: SLOTS as u64, mark_bytes: 0,
                            ple: (gpu == 0).then_some((160, true)), future_expert_bytes: 0, headroom: 0, decode_rows: DECODE_ROWS })?;
                        assert_eq!(steps.len(), if gpu == 0 && shape.is_some() { 3 } else { 2 });
                        for (group, step) in steps {
                            engine.on_owner(gpu, || {
                                let before = library.cuda_physical_memory_info()?.0;
                                let w = match (group, shape) {
                                    ("decode step", _) => engine.workspace(DECODE_ROWS, true, DECODE_ROWS)?,
                                    ("prefill MTP step", Some(shape)) => engine.workspace_mtp_prefill(shape.unit_rows as usize)?,
                                    (_, Some(shape)) => engine.workspace_rows(shape.unit_rows as usize, false, 1, shape.slot_rows() as usize,
                                        if gpu == 0 { rows } else { 0 }, shape.waves as usize, false)?,
                                    (_, None) => engine.workspace(rows, false, 1)?,
                                };
                                let used = before - library.cuda_physical_memory_info()?.0 - w.page_table.buffer.bytes - w.pool_table.buffer.bytes;
                                assert_eq!(used as u64, step.non_table_bytes(), "{group} on GPU {gpu}, units {shape:?}");
                                Ok(())
                            })?;
                        }
                    }
                }
                engine.prefill_shape = None;

                let entries = manifest["programs"].as_array().context("programs")?;
                fixture.trace_program_launches(library)?;
                host_kernels::trace_sums(Some(Fixture::event_emitter(library)?));
                let mut recorded = Recorded { fixture, library, entries, streams: peers.map(|peer| peer.stream as usize),
                    events: fixture.events()?.len(), operations: fixture.peer_operations(library)?.len(), steps: Vec::new(), graphs: BTreeMap::new(), replayed: 0 };
                let mut step = |run: &mut dyn FnMut() -> Result<()>| -> Result<(Vec<(i32, String)>, String)> {
                    let events = fixture.events()?.len();
                    fixture.record_program_launches(library)?;
                    run()?;
                    engine.drain_state()?;
                    let launches = fixture.program_launches(library)?;
                    recorded.add(&launches)?;
                    for launch in &launches { check_pointers(fixture, library, &entries[launch.index as usize], launch)?; }
                    Ok((launches.iter().map(|launch| (launch.device, entries[launch.index as usize]["name"].as_str().unwrap().to_owned())).collect(),
                        fixture.events()?[events..].to_owned()))
                };
                let (kv, tokens) = (kv_format.program_suffix(), vec![1u32; 2 * rows + DRAFTS + 2]);
                // The layer's launches after its feedback, and the head where the step drafts.
                let drafter = |cap: &str, long: bool, heads: bool| {
                    let mut names = ["qwen4_mtp_feedback".into(), "qwen4_hc_post_pre".into(), format!("qwen4_attn_projection_{cap}"), format!("qwen4_attn_post_c{kv}")].to_vec();
                    if long { names.push(format!("qwen4_index_topk_{cap}")); }
                    names.extend(["qwen4_index_expand".into(), format!("qwen4_sparse_gqa{kv}_{cap}"), format!("qwen4_attn_o_{cap}"), "qwen4_hc_post_pre".into(),
                        "qwen4_router_scores".into(), "qwen4_shared".into(), "qwen4_expert_input_quant".into(), "qwen4_hc_post".into()]);
                    if heads { names.extend(["qwen4_head".into(), "qwen4_head_fp8".into()]); }
                    names.into_iter().map(|name| (0, name)).collect::<Vec<_>>()
                };
                let sends = |events: &str| events.contains(['p', 'w']);

                // Both sequences: the prompt in two chunks, three drafts, their verification, two and all rows kept, and again.
                let mut placements = [0u32, 1].map(|slot| Qwen4Placement::new((slot * 3..slot * 3 + 3).collect(), slot as i32, NgramHistory(vec![1; 2])));
                let mut seqs = [MtpSeq::default(), MtpSeq::default()];
                for (placement, seq) in placements.iter_mut().zip(&mut seqs) {
                    for start in [0, rows] {
                        let chunk = &tokens[start..start + rows];
                        let (launches, events) = step(&mut || engine.prefill_device(placement, chunk, None, None, 1).map(drop))?;
                        assert!(sends(&events) && launches.iter().any(|(gpu, name)| *gpu == 1 && name.starts_with("qwen42_")));
                        let (launches, events) = step(&mut || speculate::prefill_chunk(&engine, placement, start, chunk, (start == 0).then_some(1), seq))?;
                        assert_eq!(launches, drafter("m4096", false, false));
                        assert!(!sends(&events), "the drafter sent GPU 1 something");
                    }
                    seq.close(1);
                }
                for _ in 0..2 {
                    let (launches, events) = step(&mut || {
                        let mut drafting = placements.iter().zip(&mut seqs).map(|(placement, seq)| DraftSeq { placement, seq, depth: DRAFTS }).collect::<Vec<_>>();
                        speculate::draft(&engine, &mut drafting, &mut DraftTiming::default()).map(drop)
                    })?;
                    assert_eq!(launches, (0..DRAFTS).flat_map(|_| drafter("m64", false, true)).collect::<Vec<_>>());
                    assert!(!sends(&events), "the drafter sent GPU 1 something");
                    let before = placements.each_ref().map(|placement| (placement.len, placement.history.clone()));
                    let inputs = &tokens[..DRAFTS + 1];
                    let (_, events) = step(&mut || {
                        let mut members = placements.iter_mut().map(|placement| (placement, inputs)).collect::<Vec<_>>();
                        engine.verify_device(&mut members, true).map(drop)
                    })?;
                    assert!(sends(&events));
                    let (commits, _) = step(&mut || {
                        let mut verified = placements.iter_mut().zip(&mut seqs).zip(before.clone()).enumerate().map(|(i, ((placement, seq), (start, history)))|
                            Verified { placement, seq, start, history, rows: inputs, first_row: i * inputs.len(), kept: Some(([2, DRAFTS + 1][i], 1)),
                                finished: false, neural: true }).collect::<Vec<_>>();
                        speculate::accept(&engine, &mut verified, true)
                    })?;
                    // Each GPU commits its own GDN halves and its own copy of the index tails.
                    assert_eq!(commits, [(0, GDN_COMMIT.into()), (0, "qwen4_index_commit".into()), (1, GDN_COMMIT.into()),
                        (1, "qwen4_index_commit".into()), (0, "qwen4_ple_commit".into())]);
                    assert_eq!(seqs.each_ref().map(|seq| seq.pending.len()), [2, DRAFTS + 1]);
                }
                host_kernels::trace_sums(None);
                order::check_reuse(&recorded.steps).map_err(anyhow::Error::msg)?;

                // The tail of unit 10 becomes unit 11 in every cache: its rows in the cache's own width, and nothing else.
                let family = Qwen4Prefix::new(&engine, |_| 1)?;
                // Admission prices the host tier and the mark arenas from headers at exactly these strides (#3387):
                // both GPUs' halves, each with its own index keys and tails.
                let runtime = Qwen4Prefix::geometry(&engine)?.host_geometry();
                let admitted = cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_geometry_heads(
                    &cfg, LAYERS, true, kv_format, DECODE_ROWS).map_err(|refusal| anyhow::anyhow!("{refusal}"))?;
                assert_eq!((runtime.unit_rows, runtime.page_bytes, runtime.mark_bytes, runtime.draft_bytes),
                    (admitted.unit_rows, admitted.page_bytes, admitted.mark_bytes, 0));
                assert_eq!(cuteafd_loader_qwen4::serving_capacity::qwen_prefix_strides(&cfg, LAYERS, true, kv_format, DECODE_ROWS, true)?,
                    [admitted.page_bytes, admitted.mark_bytes]);
                assert_eq!(PrefixFamily::layout(&family).mark_bytes as u64, admitted.mark_bytes);
                let whole = cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_geometry(&cfg, LAYERS, true, kv_format)
                    .map_err(|refusal| anyhow::anyhow!("{refusal}"))?;
                assert!(whole.page_bytes < admitted.page_bytes && whole.mark_bytes < admitted.mark_bytes, "{whole:?} {admitted:?}");
                let caches = engine.paged_buffers();
                assert_eq!(PrefixFamily::layout(&family).page_bytes, caches.iter().map(|cache| UNIT_PAGES * cache.width.page + PAGE_ROWS * 256).sum::<usize>());
                let unit = |at: usize| caches.iter().flat_map(|cache| cache.planes.iter().zip([UNIT_ROWS * cache.width.record, PAGE_ROWS * 256])
                    .map(move |(&plane, bytes)| CuteafdDeviceBuffer { ptr: plane.ptr.wrapping_byte_add(at * bytes), bytes, ..plane })).collect::<Vec<_>>();
                let pattern = unit(10).iter().enumerate().map(|(i, plane)| (0..plane.bytes).map(|byte| (byte * 7 + i + 1) as u8 | 1).collect::<Vec<_>>()).collect::<Vec<_>>();
                engine.restore_device_buffers(&unit(10), &pattern)?;
                for at in [9, 11] { engine.restore_device_buffers(&unit(at), &pattern.iter().map(|plane| vec![0; plane.len()]).collect::<Vec<_>>())?; }
                let copied = 200;
                family.copy_rows(TailCopy { from: 10, to: 11, rows: copied, owner: None }).map_err(|error| anyhow::anyhow!("{error}"))?;
                PrefixFamily::drain(&family).map_err(|error| anyhow::anyhow!("{error}"))?;
                let widths = caches.iter().flat_map(|cache| [copied * cache.width.record, copied / BLOCK * 256]);
                for ((plane, expected), bytes) in engine.snapshot_device_buffers(&unit(11))?.iter().zip(&pattern).zip(widths) {
                    assert!(plane[..bytes] == expected[..bytes] && plane[bytes..].iter().all(|&byte| byte == 0));
                }
                assert!(engine.snapshot_device_buffers(&unit(9))?.concat().iter().all(|&byte| byte == 0));
                Ok(())
            })?;
        }
        Ok(())
    }

    /// The graph check that a launch runs reaches a full plain step, short and past the dense context.
    #[test]
    fn the_graph_check_replays_a_full_plain_step() -> Result<()> {
        on_fixture(cuteafd_core::GqaRowServingLayout::Fp8, Some(ExchangeDtype::Bf16), false, true, 64 * 9 * UNIT_PAGES, DECODE_ROWS, |fixture, _, engine, _, _| {
            engine.configure_graph_cache()?;
            fixture.configure_capture_nodes(engine.library, 8)?;
            engine.warm_decode_graphs(DECODE_ROWS, false)?;
            let (cases, missing) = engine.graph_checks(2140);
            assert!(missing.is_empty() && cases.contains(&(32, 64, 1, false)) && cases.contains(&(2100, 64, 1, false)));
            assert_eq!(engine.graph_checks(40).1.len(), 4, "too few tokens for the long steps");
            // The host sums of 64 long prompts would take over a minute.
            let cases = cases.into_iter().filter(|case| case.0 * case.1 <= 4096).collect::<Vec<_>>();
            engine.check_graph_cases(&vec![1u32; 2140], &cases)
        })
    }

    fn check_steps<'a>(fixture: &Fixture, library: &'a NativeLibrary, mut engine: Qwen4Engine<'a>, peers: [RankDevice; 2], manifest: &Value,
        kv_format: cuteafd_core::GqaRowServingLayout, has_ple: bool) -> Result<()> {
        let cfg = engine.cfg.clone();
        let entries = manifest["programs"].as_array().context("programs")?;
        assert!(entries.iter().any(|entry| entry["name"] == "qwen4_index_topk_m4096" && entry["geometry"]["chunk_rows"] == SCORE_ROWS));
        // Each step workspace takes the bytes the planner charges for it; its page maps are the pool's.
        let planned = [0, 1].map(|gpu| qwen_heads_step_requests(&QwenAdmissionInputs { cfg: &cfg, layers: LAYERS, mtp: false, kv_format,
            manifest: Some(manifest), prefill_rows: PREFILL as u64, prefill_shape: None, slots: SLOTS as u64, mark_bytes: 0,
            ple: (has_ple && gpu == 0).then_some((160, true)), future_expert_bytes: 0, headroom: 0, decode_rows: DECODE_ROWS }).unwrap());
        for (gpu, (group, step)) in (0..2).flat_map(|gpu| planned[gpu].iter().map(move |step| (gpu, step))) {
            let decode = *group == "decode step";
            engine.on_owner(gpu, || {
                let before = library.cuda_physical_memory_info()?.0;
                let w = engine.workspace(if decode { DECODE_ROWS } else { PREFILL }, decode, if decode { DECODE_ROWS } else { 1 })?;
                let used = before - library.cuda_physical_memory_info()?.0 - w.page_table.buffer.bytes - w.pool_table.buffer.bytes;
                assert_eq!(used as u64, step.non_table_bytes(), "{group} on GPU {gpu}");
                Ok(())
            })?;
        }

        // Every partial and each first row of picked blocks is ones.
        for (index, entry) in entries.iter().enumerate() {
            let name = entry["name"].as_str().context("name")?;
            let floats = if name.contains("index_topk") { 512 }
                else if ["qwen42_gdn_m", "qwen42_attn_o", "qwen42_shared"].iter().any(|half| name.starts_with(half)) { cfg.hidden } else { continue };
            let out = entry["pointers"].as_array().context("pointers")?.iter().position(|pointer| pointer["role"] == "out").context("output")?;
            fixture.fill_on_launch(library, index, out, floats)?;
        }

        fixture.trace_program_launches(library)?;
        host_kernels::trace_sums(Some(Fixture::event_emitter(library)?));
        let recorded = RefCell::new(Recorded { fixture, library, entries, streams: peers.map(|peer| peer.stream as usize),
            events: fixture.events()?.len(), operations: fixture.peer_operations(library)?.len(), steps: Vec::new(), graphs: BTreeMap::new(), replayed: 0 });
        // The fixture delivers copies at the drain and sums on the host at once, so a sum adds what the previous
        // pass over the same rows received: each case runs twice.
        for ((t, decode, spec, long, hooked), again) in [(1, true, false, false, false), (DECODE_ROWS, true, true, true, false), (5, true, false, true, true),
            (PREFILL, false, false, true, false), (SCORE_ROWS, false, false, true, false), (7, false, false, false, true),
            (PREFILL, false, false, false, false)].into_iter()
            .flat_map(|case| [(case, false), (case, true)]) {
            let work = [0, 1].map(|rank| engine.on_owner(rank, || engine.workspace(if decode { DECODE_ROWS } else { PREFILL }, decode, 1)).unwrap());
            let tables = StepTables { decode, spec, long, page_width: 16, page_stride: usize::from(decode) * 16, pool_stride: usize::from(decode) * 4, ..Default::default() };
            if let Some(ple) = &engine.ple {
                let rows = StepTables { ple_ids: vec![0; t * cfg.ple_rows()], ..Default::default() };
                *engine.ple_pending.borrow_mut() = Some(ple.mapped().begin(Arc::new(rows), decode)?);
            }
            let (events, mut seen) = (fixture.events()?.len(), Vec::new());
            fixture.record_program_launches(library)?;
            let mut hook = |layer: usize, bytes: &[u8]| { seen.push((layer, bytes.len())); Ok(()) };
            let replace = |layer: usize| Ok((layer == 1).then(|| vec![0u8; t * HC * cfg.hidden * 2]));
            let step = engine.heads_layers([&work[0], &work[1]], &tables, t, 0, false, false, if hooked { Some(&mut hook) } else { None },
                if hooked { Some(&replace) } else { None }).and_then(|_| engine.drain_state());
            if let Err(error) = step {
                // Undelivered copies still point into these planes.
                std::mem::forget((work, engine));
                return Err(error.context(format!("{t} rows")));
            }
            if hooked { assert_eq!(seen, (0..LAYERS).map(|layer| (layer, t * HC * cfg.hidden * 2)).collect::<Vec<_>>()); }
            let trace = &fixture.events()?[events..];
            assert_eq!(trace.matches('p').count(), trace.matches('w').count(), "a push without a wait");
            if again {
                // GPU 0 ends with the last MoE sum, GPU 1 with the last attention sum.
                for (gpu, w) in work.iter().enumerate() {
                    let delta = engine.on_owner(gpu, || engine.download(&w.delta, cfg.hidden * 2))?;
                    assert!(delta.chunks_exact(2).all(|value| host_kernels::f32_of(u16::from_le_bytes([value[0], value[1]])) == 2.0), "GPU {gpu}, {t} rows");
                }
            }

            let launches = fixture.program_launches(library)?;
            recorded.borrow_mut().add(&launches)?;
            // Each GPU picks its rows' blocks; a split leaves both sides' on both GPUs.
            let scored = launches.iter().filter(|launch| entries[launch.index as usize]["name"].as_str().unwrap().contains("index_topk"))
                .map(|launch| launch.scalars[0] as usize).collect::<Vec<_>>();
            let shared = !decode && long && t > SCORE_ROWS;
            assert_eq!(scored, if shared { vec![512, t - 512] } else if long { vec![t; 2] } else { vec![] });
            for (gpu, w) in work.iter().enumerate().filter(|_| shared) {
                let blocks = engine.on_owner(gpu, || engine.download(&w.blocks, t * 2048))?;
                for row in [0, 512] { assert_eq!(blocks[row * 2048..][..4], 1f32.to_le_bytes(), "row {row} on GPU {gpu}"); }
            }
            for launch in &launches { check_pointers(fixture, library, &entries[launch.index as usize], launch)?; }
            let names = |gpu: i32| launches.iter().filter(|launch| launch.device == gpu)
                .map(|launch| entries[launch.index as usize]["name"].as_str().unwrap()).collect::<Vec<_>>();
            let (cap, kv) = (if decode { "m64" } else { "m4096" }, kv_format.program_suffix());
            let ffn = ["qwen4_router_scores", "qwen42_shared", "qwen4_expert_input_quant"].map(str::to_owned);
            let full = [format!("qwen42_attn_projection_{cap}"), format!("qwen42_attn_post_c{kv}"), format!("qwen4_index_topk_{cap}"),
                "qwen4_index_expand".into(), format!("qwen42_sparse_gqa{kv}_{cap}"), format!("qwen42_attn_o_{cap}")];
            for gpu in 0..2 {
                let mut expected = Vec::new();
                for layer in 0..LAYERS {
                    // Entered from finished streams, or fused with the previous layer's end.
                    let ple = has_ple && layer == 0;
                    expected.push(if layer == 0 || hooked || has_ple && layer == 1 { "qwen4_hc_pre" } else { "qwen4_hc_post_pre" }.to_owned());
                    if layer == 3 { expected.extend(full.iter().filter(|name| long || !name.contains("topk")).cloned()); }
                    else { expected.push(format!("qwen42_gdn_{cap}")); }
                    expected.push("qwen4_hc_post_pre".into());
                    expected.extend(ffn.clone());
                    // GPU 0 alone finishes the streams: added and posted once, then the next layer's PLE.
                    if gpu == 0 && (hooked || ple || layer + 1 == LAYERS) { expected.push("qwen4_hc_post".into()); }
                    if gpu == 0 && ple { expected.push(if decode { "qwen4_ple_fp8_decode" } else { "qwen4_ple_fp8" }.into()); }
                }
                assert_eq!(names(gpu), expected, "GPU {gpu}, {t} rows");
            }
        }

        // A hooked prefill, as golden runs make it.
        let call = |engine: &Qwen4Engine<'_>, what: &str, scored: &[u64], run: &mut dyn FnMut() -> Result<Option<DeviceLogits>>| -> Result<()> {
            let events = fixture.events()?.len();
            fixture.record_program_launches(library)?;
            let logits = run().with_context(|| what.to_owned())?.context("no logits")?;
            assert_eq!(logits.to_host(library)?.len(), logits.rows * cfg.vocab_size, "{what}");
            engine.drain_state()?;
            let trace = &fixture.events()?[events..];
            assert_eq!(trace.matches('p').count(), trace.matches('w').count(), "{what}");
            let launches = fixture.program_launches(library)?;
            recorded.borrow_mut().add(&launches)?;
            for launch in &launches { check_pointers(fixture, library, &entries[launch.index as usize], launch)?; }
            let picked = launches.iter().filter(|launch| entries[launch.index as usize]["name"].as_str().unwrap().contains("index_topk"))
                .map(|launch| launch.scalars[0]).collect::<Vec<_>>();
            assert_eq!(picked, scored, "{what}");
            Ok(())
        };
        let tokens = vec![1u32; 1000];
        let mut short = Qwen4Placement::new(vec![13, 14, 15], 1, NgramHistory(vec![1; 2]));
        let mut layers = Vec::new();
        let mut hook = |layer: usize, _: &[u8]| { layers.push(layer); Ok(()) };
        call(&engine, "hooked prefill", &[], &mut || engine.prefill_device(&mut short, &tokens[..500], Some(&mut hook), None, 1))?;
        assert_eq!(layers, [0, 1, 2, 3]);
        for rank in 0..2 { *engine.workspace_slot(rank, false)?.borrow_mut() = None; }

        // The calls a server makes: its workspaces, prefill in units past the dense limit, decode, commit.
        let unit_rows = 512;
        engine.prefill_shape = Some(cuteafd_loader_placement::serving_capacity::PrefillShape { unit_rows, waves: 2 }.validate()?);
        engine.prefill_rows = 2 * unit_rows as usize;
        engine.prepare_serving_workspaces()?;
        assert_eq!(engine.configure_graph_cache()?, [0, 1].map(|gpu| qwen_heads_resolve_reserve(gpu).unwrap().bytes));
        let mut long = Qwen4Placement::new((0..13).collect(), 0, NgramHistory(vec![1; 2]));
        for scored in [&[][..], &[], &[256, 256, 256, 232]] {
            let start = long.len;
            call(&engine, &format!("prefill at {start}"), scored, &mut || engine.prefill_device(&mut long, &tokens, None, None, 1))?;
        }
        assert_eq!(long.len, 3000);
        call(&engine, "decode", &[2, 2], &mut || engine.verify_device(&mut [(&mut long, &[1]), (&mut short, &[1])], false))?;
        call(&engine, "verify", &[4, 4], &mut || engine.verify_device(&mut [(&mut long, &[1, 1, 1, 1])], true))?;
        fixture.record_program_launches(library)?;
        engine.commit(&[(0, 0, 2)])?;
        engine.drain_state()?;
        let committed = fixture.program_launches(library)?;
        recorded.borrow_mut().add(&committed)?;
        let mut commits = vec![(0, "qwen42_gdn_commit"), (0, "qwen4_index_commit"), (1, "qwen42_gdn_commit"), (1, "qwen4_index_commit")];
        if has_ple { commits.push((0, "qwen4_ple_commit")); }
        assert_eq!(committed.iter().map(|launch| (launch.device, entries[launch.index as usize]["name"].as_str().unwrap())).collect::<Vec<_>>(), commits);

        // Every graphed step queues what the eager one does: each graph that it launches recorded the same launches and
        // sums, on the same planes and with the same scalars, whatever other steps ran before.
        fixture.configure_capture_nodes(library, 8)?;
        engine.warm_decode_graphs(SLOTS, false)?;
        let step = |graphs: bool, (spec, rows, with_long): (bool, usize, bool)| -> Result<(Vec<Step>, Vec<&str>, String)> {
            let (mut long, mut short, events) = (long.clone(), short.clone(), fixture.events()?.len());
            fixture.record_program_launches(library)?;
            let mut members = vec![(if with_long { &mut long } else { &mut short }, &tokens[..rows])];
            let mut other = Qwen4Placement::new(vec![16, 17, 18], 2, NgramHistory(vec![1; 2]));
            members.push((&mut other, &tokens[..1]));
            let logits = if graphs { engine.verify_device(&mut members, spec)? } else { engine.verify_device_ungraphed(&mut members, spec)? }.context("no logits")?;
            assert_eq!(logits.greedy.is_some(), graphs);
            engine.drain_state()?;
            let launches = fixture.program_launches(library)?;
            let steps = recorded.borrow_mut().add(&launches)?.to_vec();
            Ok((steps, launches.iter().map(|launch| entries[launch.index as usize]["name"].as_str().unwrap()).collect(), fixture.events()?[events..].to_owned()))
        };
        let graphs = 4 * LAYERS + 1 + usize::from(has_ple);
        let cases = [(false, 1, true), (true, 1, true), (false, 1, false), (true, 1, false), (true, 3, true), (false, 63, true)];
        for pass in 0..2 {
            for case in cases {
                let (eager, _, events) = step(false, case)?;
                assert!(!events.contains('!'));
                // Copies and stream events, among them the landing of the PLE rows, happen at every step. A capture
                // also marks the rows consumed (`R`) while it records their reader.
                let outside_graphs = |events: &str| events.chars().filter(|&event| !"k+[]!GuL".contains(event) && (pass == 1 || event != 'R')).collect::<String>();
                let copies = outside_graphs(&events);
                let (steps, outside, events) = step(true, case)?;
                assert!(steps == eager, "{case:?}, pass {pass}");
                assert_eq!(outside_graphs(&events), copies, "{case:?}, pass {pass}");
                assert_eq!(events.matches('!').count(), graphs);
                if pass == 0 { continue; }
                // All captured: only the router, the shared half and the experts launch outside.
                assert!(!events.contains('['));
                assert_eq!(outside, ["qwen4_router_scores", "qwen42_shared", "qwen4_expert_input_quant"].repeat(2 * LAYERS), "{case:?}");
            }
        }
        fixture.configure_capture(library, 13)?;
        let (eager, ..) = step(false, (false, 5, true))?;
        let (steps, _, events) = step(true, (false, 5, true))?;
        assert!(steps == eager && !events.contains('!'), "refused captures run the step eagerly");
        host_kernels::trace_sums(None);

        // No plane that one GPU writes for the other is reused too early, within a call or from one to the next;
        // the drains between the calls don't count.
        let steps = recorded.into_inner().steps;
        order::check_reuse(&steps).map_err(anyhow::Error::msg)?;
        // With both phases in one slot, a push would meet the peer's sum of the other phase.
        let Some(Experts::Hybrid(HybridExperts { local: Some(LocalRouted::Heads(split)), .. })) = &engine.experts else { unreachable!() };
        let mut shared = steps.clone();
        for rank in 0..2 { for layer in 0..2 {
            let [attention, moe] = [Phase::Attention, Phase::Moe].map(|phase| split.exchange.recv_buffer(rank, slot(layer, phase)).unwrap());
            let (from, to) = (moe.ptr as usize, attention.ptr as usize);
            for step in &mut shared { if let Step::Use { plane, .. } | Step::Write { plane, .. } = step {
                if (from..from + moe.bytes).contains(&plane.start) { *plane = plane.start - from + to..plane.end - from + to; }
            } }
        } }
        assert!(order::check_reuse(&shared).unwrap_err().contains("a sum"));
        Ok(())
    }
}
