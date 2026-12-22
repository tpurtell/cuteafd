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

/// Maximum row blocks per overlapped prefill partial-sum copy (#955).
pub(super) const OVERLAP_BLOCKS: usize = 4;
/// Minimum rows per overlapped block:
/// - strictly above `160`, keeping `qwen4_hc_post_pre` (`w_di [324, 10240]`),
///   `qwen4_router_scores` (`<= 64`), `qwen42_shared` (`<= 64`), and `qwen42_attn_o_m4096`
///   (`<= 64`) on their exact prefill TMA MMA routes (bit-for-bit invariant);
/// - at `256` rows, even a BF16 MoE slice (`256 * 2560 * 2 = 1.31 MB`) exceeds
///   `decode_lane_bytes` (`64 * 2560 * 4 = 655 KB`), so every block uses the copy engine.
const OVERLAP_MIN_BLOCK: usize = 256;
/// Interior block split alignment (matches TMA `Bf16PrefillKernel` `tile_m = 64` and keeps
/// every workspace plane pointer >= 256-byte aligned).
const OVERLAP_ALIGN: usize = 64;

/// Where GPU 1's rows start when both GPUs pick blocks. It is a whole number of launches, so each launch
/// is one that a single GPU would make too, with the same bits.
fn score_split(rows: usize) -> Option<usize> { (rows > SCORE_ROWS).then(|| (rows / 2).next_multiple_of(SCORE_ROWS)) }

/// Splits `rows` into `2..=OVERLAP_BLOCKS` contiguous row ranges for prefill copy/compute overlap,
/// or `None` when `rows` is too small to split safely (`< 2 * OVERLAP_MIN_BLOCK`).
///
/// Every returned block has `len >= OVERLAP_MIN_BLOCK` (256), every block start is a multiple of
/// `OVERLAP_ALIGN` (64), and block lengths differ by at most `OVERLAP_ALIGN`.
pub(super) fn overlap_blocks(rows: usize) -> Option<Vec<std::ops::Range<usize>>> {
    let count = (rows / OVERLAP_MIN_BLOCK).min(OVERLAP_BLOCKS);
    if count < 2 { return None; }
    let total_tiles = rows / OVERLAP_ALIGN;
    let (q, r) = (total_tiles / count, total_tiles % count);
    let mut blocks = Vec::with_capacity(count);
    let mut start = 0;
    for b in 0..count {
        let end = if b + 1 == count {
            rows
        } else {
            start + (q + usize::from(b < r)) * OVERLAP_ALIGN
        };
        blocks.push(start..end);
        start = end;
    }
    Some(blocks)
}

/// One prefill unit or decode step is in flight at a time, so every call uses the first lane's four slots.
///
/// A wait only shows that a push has arrived, so the next push into the same plane must itself follow the peer's
/// last use of it.
/// - Decode and small prefill (`< 512` rows) run all pushes, waits and sums in order on each GPU's main stream.
/// - Larger prefill steps (`>= 512` rows) overlap P2P partial-sum copies on each GPU's dedicated copy stream with
///   row-blocked compute on the main stream (`overlap_blocks`):
///   * Each block `b` records a producer-ready event on the main stream; the copy stream waits on that event, copies
///     the block's slice into the same receive slot at its row offset, and publishes the slot's next monotonic sequence.
///   * After the last block of a phase, the copy stream records a copy-done event; the main stream waits on it after
///     the consumer loop and before overwriting the local send buffer or switching back to main-stream pushes.
///   * Attention and MoE slots: layer `i + 2` reuses those of layer `i`. By then the sender's main stream has waited
///     for the peer's attention partial of layer `i + 1` (which followed the peer's sums of layer `i`), and layer
///     `i + 2`'s copy stream waits on the producer-ready event recorded after that wait.
///   * Streams of GPU 1 (DIRECT): GPU 0 has waited for all blocks of GPU 1's MoE payload, which followed all of GPU 1's
///     work on the old streams. GPU 1 therefore sends its payload in every layer, also where GPU 0 finishes alone.
///   * Index blocks (DIRECT): the peer read them before its attention partial of that layer, which the sender waited for.
///   * From one call to the next: `heads_layers` joins any pending copy-done event onto each rank's main stream before
///     returning, GPU 0 has waited for the last MoE payload, and GPU 1 first waits for GPU 0's streams.
///
/// The test below checks this across all four streams (`order::check_reuse`).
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
                decode_rows * hidden * 4)?.with_copy_streams(OVERLAP_BLOCKS)?,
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
        // Prefill-only overlapped copy/compute path: decode and CUDA graph capture stay untouched.
        let blocks = if tables.decode || graphs || self.bms.is_some() || split.exchange.copy_stream(0).is_none() {
            None
        } else {
            overlap_blocks(t)
        };
        let mut copy_pending = [false; 2];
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
                    if let Some(blocks) = blocks.as_deref() {
                        if entered {
                            if copy_pending[rank] {
                                split.exchange.wait_copy_done(rank)?;
                                copy_pending[rank] = false;
                            }
                            self.hc_pre(w, streams, layer, rows)?;
                        } else {
                            let moe_own = self.moe_payload(split, w)?.0;
                            for range in blocks {
                                split.exchange.wait(rank, slot(index - 1, Phase::Moe))?;
                                self.heads_add_range(&split.pair.combine, split, &call, rank,
                                    slot(index - 1, Phase::Moe), moe_own, range.clone())?;
                                self.post_pre_range(w, streams, layer, "attn", range.clone())?;
                            }
                            if copy_pending[rank] {
                                split.exchange.wait_copy_done(rank)?;
                                copy_pending[rank] = false;
                            }
                        }
                        if !full {
                            self.gdn(w, index, layer, rows, cap, tables.spec)?;
                            let attn_out = self.attention_out(w, layer)?;
                            let row_bytes = h * 4;
                            split.exchange.record_copy_ready(rank, 0)?;
                            for (b, range) in blocks.iter().enumerate() {
                                let off = range.start * row_bytes;
                                split.exchange.push_slice_on_copy_stream(rank, slot(index, Phase::Attention),
                                    attn_out.wrapping_byte_add(off), off, range.len() * row_bytes,
                                    (b == 0).then_some(0))?;
                            }
                            split.exchange.record_copy_done(rank)?;
                            copy_pending[rank] = true;
                            return Ok(());
                        }
                        let (cache, tails, block_keys) = self.cache(index, tables.spec)?;
                        self.attend_records(w, Some(index), layer, cache, tails, block_keys, rows, cap, tables, None)?;
                        if let Some(at) = score {
                            return self.heads_blocks(split, &call, rank, index, tables, at);
                        }
                        let pages = w.attention_tables([0; 2], tables.page_width);
                        if tables.long { self.index_topk(w, block_keys, 0..t, cap, tables, pages.pools)?; }
                        self.attend_blocks_overlapped(split, w, rank, index, layer, cache, blocks, cap, tables, pages)?;
                        copy_pending[rank] = true;
                        return Ok(());
                    }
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
                        let cache = self.cache(index, tables.spec)?.0;
                        let pages = w.attention_tables([0; 2], tables.page_width);
                        if let Some(blocks) = blocks.as_deref() {
                            self.attend_blocks_overlapped(split, w, rank, index, layer, cache, blocks, cap, tables, pages)?;
                            copy_pending[rank] = true;
                            return Ok(());
                        }
                        self.attend_blocks(w, Some(index), layer, cache, rows, cap, tables, pages, None)?;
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
                    if let Some(blocks) = blocks.as_deref() {
                        let attn_out = self.attention_out(w, layer)?;
                        for range in blocks {
                            split.exchange.wait(rank, slot(index, Phase::Attention))?;
                            self.heads_add_range(&split.attention, split, &call, rank,
                                slot(index, Phase::Attention), attn_out, range.clone())?;
                            self.post_pre_range(w, streams, layer, "mlp", range.clone())?;
                            self.moe_front_range(w, index, layer, range.clone())?;
                        }
                        if copy_pending[rank] {
                            split.exchange.wait_copy_done(rank)?;
                            copy_pending[rank] = false;
                        }
                        // GPU 1 always sends. GPU 0 does unless it finishes the streams alone.
                        if rank == 0 && finish {
                            return self.heads_experts(split, w, rank, index, t);
                        }
                        self.heads_experts_blocked(split, w, rank, index, t, blocks)?;
                        copy_pending[rank] = true;
                        return Ok(());
                    }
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
                    if let Some(blocks) = blocks.as_deref() {
                        if ple { self.finish_ple(w)?; }
                        let moe_own = self.moe_payload(split, w)?.0;
                        for range in blocks {
                            split.exchange.wait(0, slot(index, Phase::Moe))?;
                            self.heads_add_range(&split.pair.combine, split, &call, 0,
                                slot(index, Phase::Moe), moe_own, range.clone())?;
                            self.post_range(w, streams, range.clone())?;
                        }
                        let done = &w.streams[streams ^ 1];
                        let bytes = t * HC * h * 2;
                        if let Some(hook) = on_layer.as_mut() { hook(index, &self.download(done, bytes)?)?; }
                        if let Some(forced) = forced_rows {
                            ensure!(forced.len() == bytes, "teacher-forced streams of the wrong size");
                            self.library.copy_h2d(CuteafdDeviceBuffer { bytes, ..done.buffer }, &forced)?;
                        }
                        return if ple { self.ple(w, done, self.half_layer(0, next), rows, tables.spec) } else { Ok(()) };
                    }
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
        for rank in 0..2 {
            if copy_pending[rank] {
                self.on_owner(rank, || split.exchange.wait_copy_done(rank))?;
            }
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
        self.heads_add_range(combine, split, call, rank, slot, own, 0..call.rows)
    }

    /// Adds row slice `range` of the peer's partial in `slot` to `own` in rank order into `delta`.
    #[allow(clippy::too_many_arguments)]
    fn heads_add_range(&self, combine: &FusedCombine<'_>, split: &HeadSplit<'a>, call: &Call<'_, 'a>, rank: usize, slot: usize,
        own: *mut c_void, range: std::ops::Range<usize>) -> Result<()> {
        let h = self.cfg.hidden;
        let row_bytes = h * combine.exchange.element_bytes();
        let off = range.start * row_bytes;
        let own_slice = own.wrapping_byte_add(off);
        let received = split.exchange.recv(rank, slot)?.wrapping_byte_add(off);
        let (first, second) = if rank == 0 { (own_slice, received) } else { (received, own_slice) };
        let out = call.work[rank].live(&call.work[rank].delta, h * 2).wrapping_byte_add(range.start * h * 2);
        // SAFETY: this GPU's partial slice and `delta` slice are live `[range.len(), H]` planes;
        // the caller's wait orders the peer's slice before this.
        unsafe { combine.sum(first, second, out.cast(), range.len(), h, self.execution_stream()) }
    }

    /// `post_pre` over row slice `range` (`>= OVERLAP_MIN_BLOCK` rows, preserving exact TMA route).
    fn post_pre_range(&self, w: &Workspace<'_>, cur: usize, layer: &Qwen4Layer<'_>, site: &str, range: std::ops::Range<usize>)
        -> Result<()> {
        let [norm, di, up] = Self::site(layer, site)?;
        let h = self.cfg.hidden;
        let off = |ptr: *mut c_void, stride: usize| ptr.wrapping_byte_add(range.start * stride);
        let rows = Scalar::I32(i32::try_from(range.len())?);
        self.run(FixedProgram::HcPostPre.name(self.cfg.architecture), &[
            ("x", off(w.live(&w.delta, h * 2), h * 2)),
            ("residual", off(w.live(&w.streams[cur], HC * h * 2), HC * h * 2)),
            ("inject", off(w.live(&w.inject, HC * 2), HC * 2)),
            ("norm", norm), ("w_di", di), ("w_up", up),
            ("residual_out", off(w.live(&w.streams[cur ^ 1], HC * h * 2), HC * h * 2)),
            ("y", off(w.live(&w.x, h * 2), h * 2)),
            ("scratch", w.scratch.buffer.ptr),
        ], &[rows])
    }

    /// `post` (`qwen4_hc_post`) over row slice `range` into `w.streams[cur ^ 1]`.
    fn post_range(&self, w: &Workspace<'_>, cur: usize, range: std::ops::Range<usize>) -> Result<()> {
        let h = self.cfg.hidden;
        let off = |ptr: *mut c_void, stride: usize| ptr.wrapping_byte_add(range.start * stride);
        let rows = Scalar::I32(i32::try_from(range.len())?);
        self.run(FixedProgram::HcPost.name(self.cfg.architecture), &[
            ("x", off(w.live(&w.delta, h * 2), h * 2)),
            ("residual", off(w.live(&w.streams[cur], HC * h * 2), HC * h * 2)),
            ("inject", off(w.live(&w.inject, HC * 2), HC * 2)),
            ("out", off(w.live(&w.streams[cur ^ 1], HC * h * 2), HC * h * 2)),
        ], &[rows])
    }

    /// Runs full-attention `index_expand` + `sparse_gqa` + `attn_o` in row blocks, pushing each
    /// completed block's FP32 attention partial on `rank`'s copy stream while the main stream
    /// computes the next block.
    #[allow(clippy::too_many_arguments)]
    fn attend_blocks_overlapped(&self, split: &HeadSplit<'a>, w: &Workspace<'_>, rank: usize, index: usize,
        layer: &Qwen4Layer<'_>, cache: *mut c_void, blocks: &[std::ops::Range<usize>], cap: &str,
        tables: &StepTables, pages: AttentionTables) -> Result<()> {
        ensure!(self.bms.is_none() && !layer.compact(), "overlapped head-split attention requires standard BF16 half layers");
        let half = self.half.as_ref().context("Qwen head split missing half geometry")?;
        let attn_stride = half.heads * self.cfg.head_dim * 2;
        let h = self.cfg.hidden;
        let attn_out = self.attention_out(w, layer)?;
        let row_bytes = h * 4;
        for (b, range) in blocks.iter().enumerate() {
            let off = |ptr: *mut c_void, stride: usize| ptr.wrapping_byte_add(range.start * stride);
            let rows = Scalar::I32(i32::try_from(range.len())?);
            let positions = off(w.row_table(&w.positions, 8), 8);
            let indices = off(w.indices.buffer.ptr, SPARSE_TOPK * 4);
            let attn = off(w.attn.buffer.ptr, attn_stride);
            self.run(FixedProgram::IndexExpand.name(self.cfg.architecture), &[
                ("positions", positions),
                ("blocks", off(w.blocks.buffer.ptr, self.block_row_bytes())),
                ("indices", indices),
                ("lengths", off(w.lengths.buffer.ptr, 4)),
            ], &[rows])?;
            self.run(&format!("{}_{cap}", self.layer_kv_program(layer, "sparse_gqa")), &[
                ("query", off(w.query.buffer.ptr, attn_stride)),
                ("kv_cache", cache),
                ("positions", positions),
                ("page_table", off(pages.pages, tables.page_stride * size_of::<i32>())),
                ("indices", indices),
                ("out", attn),
                ("scratch", w.scratch.buffer.ptr),
            ], &[rows, Scalar::I32(pages.width as i32), Scalar::I32(tables.page_stride as i32),
                Scalar::I32(self.attention_plan.rows() as i32)])?;
            let out_slice = off(attn_out, row_bytes);
            let mut pointers = vec![("attn", attn), ("gate", off(w.gate.buffer.ptr, attn_stride))];
            pointers.extend(Self::projection(layer, "w_o")?);
            pointers.extend([("out", out_slice), ("scratch", w.scratch.buffer.ptr)]);
            self.run(&self.program(layer, "attn_o", cap), &pointers, &self.w8_scalars(layer, rows, cap))?;
            split.exchange.record_copy_ready(rank, b)?;
            split.exchange.push_slice_on_copy_stream(rank, slot(index, Phase::Attention),
                out_slice, range.start * row_bytes, range.len() * row_bytes, Some(b))?;
        }
        split.exchange.record_copy_done(rank)
    }

    /// `moe_front` (`qwen4_router_scores`, `router_select_softmax`, `qwen42_shared`, and
    /// `qwen4_expert_input_quant`) over row slice `range` (`>= OVERLAP_MIN_BLOCK` rows,
    /// preserving exact TMA routes and wire-row layout).
    fn moe_front_range(&self, w: &Workspace<'_>, index: usize, layer: &Qwen4Layer<'_>, range: std::ops::Range<usize>)
        -> Result<()> {
        ensure!(layer.half && !layer.compact() && self.cfg.architecture == Qwen4Architecture::FlashNext,
            "overlapped head-split MoE front requires Flash Next half layers");
        let h = self.cfg.hidden;
        let n = range.len();
        let rows = Scalar::I32(i32::try_from(n)?);
        let off = |ptr: *mut c_void, stride: usize| ptr.wrapping_byte_add(range.start * stride);
        let x = off(w.live(&w.x, h * 2), h * 2);
        let logits = off(w.router_logits.buffer.ptr, self.cfg.experts * 4);
        let ids = off(w.route_ids.buffer.ptr, self.cfg.topk * 4);
        let weights = off(w.route_weights.buffer.ptr, self.cfg.topk * 4);
        self.run(FixedProgram::Scores.name(self.cfg.architecture),
            &[("x", x), ("w", layer.ptr("gate")?), ("logits", logits)], &[rows])?;
        // SAFETY: sliced logits and route outputs are live `[n, ...]` planes on this stream.
        unsafe {
            self.library.router_select_softmax(logits, ids, weights, n,
                self.cfg.experts, self.cfg.topk, 1.0, true, self.execution_stream())?;
        }
        if !self.spark_layer(index) {
            self.run(SHARED, &[
                ("x", x),
                ("w_gate_up", layer.ptr("shared.w_gate_up")?),
                ("w_down", layer.ptr("shared.w_down")?),
                ("out", off(w.live(&w.shared, h * 4), h * 4)),
                ("scratch", w.scratch.buffer.ptr),
            ], &[rows])?;
        }
        if self.head_split()?.pair.uses_fp8_input() {
            let wire_stride = h + h / 32;
            let values_ptr = off(w.wire.buffer.ptr, wire_stride);
            let grid = self.quantize_grids[self.active_owner.get()].blocks(n, h);
            self.run("qwen4_expert_input_quant", &[
                ("source_ptr", x),
                ("values_ptr", values_ptr),
                // SAFETY: each wire row's scale bytes follow its `h` payload bytes at `+h`.
                ("scale_rows_ptr", values_ptr.wrapping_byte_add(h)),
                ("scale_mma_ptr", off(w.live(&w.delta, h * 2), h * 2)),
            ], &[rows, Scalar::I32(grid as i32)])?;
        }
        Ok(())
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

    /// Runs the routed half once over all `t` rows, then runs the elementwise combine in row blocks,
    /// pushing each completed block's MoE payload on `rank`'s copy stream while later blocks combine.
    #[allow(clippy::too_many_arguments)]
    fn heads_experts_blocked(&self, split: &HeadSplit<'a>, w: &Workspace<'a>, rank: usize, index: usize, t: usize,
        blocks: &[std::ops::Range<usize>]) -> Result<()> {
        let h = self.cfg.hidden;
        let input = if split.pair.uses_fp8_input() { ExpertInput::Fp8K32(w.wire.buffer.ptr) } else { ExpertInput::Bf16(w.live(&w.x, h * 2)) };
        let (payload, sum) = self.moe_payload(split, w)?;
        let row_bytes = h * split.pair.combine.exchange.element_bytes();
        // SAFETY: this GPU's planes hold `t` rows and are live until its streams drain; each block's
        // copy waits on its producer-ready event and `wait_copy_done` joins before local reuse.
        unsafe {
            split.pair.enqueue_blocked(
                rank, index, 0, t, input,
                Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr },
                w.router_logits.buffer,
                SharedHalf::F32 { half: w.live_buffer(&w.shared, h * 4), sum },
                payload,
                blocks,
                &mut |b, range| {
                    split.exchange.record_copy_ready(rank, b)?;
                    let off = range.start * row_bytes;
                    split.exchange.push_slice_on_copy_stream(
                        rank,
                        slot(index, Phase::Moe),
                        payload.wrapping_byte_add(off),
                        off,
                        range.len() * row_bytes,
                        Some(b),
                    )
                },
                &mut || crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), "Qwen head split abort"),
            )?;
        }
        split.exchange.record_copy_done(rank)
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

    /// What both GPUs queued across both main and copy streams, as steps of [`order::check_reuse`],
    /// over all calls on one engine.
    struct Recorded<'f> {
        fixture: &'f Fixture,
        library: &'f NativeLibrary,
        entries: &'f [Value],
        /// `[gpu][0 = main, 1 = copy]` raw stream handles (0 if copy stream not attached).
        streams: [[usize; 2]; 2],
        /// Raw handles of the exchange's copy-stream ordering events (`ready` and `done`).
        copy_events: Vec<usize>,
        events: usize,
        operations: usize,
        stream_events: usize,
        steps: Vec<Step>,
        /// What each captured graph holds, and how many graph launches were read.
        graphs: BTreeMap<i32, Vec<Step>>,
        replayed: usize,
    }

    impl Recorded<'_> {
        fn new<'f>(fixture: &'f Fixture, library: &'f NativeLibrary, entries: &'f [Value],
            peers: [RankDevice; 2], engine: &Qwen4Engine<'_>) -> Result<Recorded<'f>> {
            let (copy, copy_events) = match engine.head_split() {
                Ok(split) => (
                    [0, 1].map(|r| split.exchange.copy_stream(r).map_or(0, |s| s as usize)),
                    split.exchange.copy_events(),
                ),
                Err(_) => ([0, 0], Vec::new()),
            };
            Ok(Recorded {
                fixture,
                library,
                entries,
                streams: [0, 1].map(|r| [peers[r].stream as usize, copy[r]]),
                copy_events,
                events: fixture.events()?.len(),
                operations: fixture.peer_operations(library)?.len(),
                stream_events: fixture.stream_events(library)?.len(),
                steps: Vec::new(),
                graphs: BTreeMap::new(),
                replayed: 0,
            })
        }

        fn lane(&self, stream: usize) -> Option<(usize, usize)> {
            for gpu in 0..2 {
                for s in 0..2 {
                    if self.streams[gpu][s] != 0 && self.streams[gpu][s] == stream {
                        return Some((gpu, s));
                    }
                }
            }
            None
        }

        /// Adds everything queued since the last call, a replayed graph as what it recorded, and returns that.
        /// `launches` are the program launches among it.
        fn add(&mut self, launches: &[RecordedProgramLaunch]) -> Result<&[Step]> {
            let added = self.steps.len();
            let graphs = self.fixture.graph_launches(self.library)?;
            let events = self.fixture.events()?;
            let queued = self.fixture.peer_operations(self.library)?;
            let sevs = self.fixture.stream_events(self.library)?;
            let (mut operations, mut launches, mut stream_events) = (
                queued[self.operations..].iter(),
                launches.iter(),
                sevs[self.stream_events..].iter(),
            );
            let sums = host_kernels::take_sums();
            let mut sums = sums.iter();
            // A new graph is launched directly after its capture, so what it recorded stands here already.
            let (mut start, mut captured) = (0, None);
            for event in events[self.events..].chars() {
                match event {
                    '[' => start = self.steps.len(),
                    ']' => {
                        let steps = self.steps[start..].to_vec();
                        ensure!(steps.iter().all(|step| matches!(step, Step::Read { .. } | Step::Write { .. })),
                            "an exchange or copy-stream sync inside a graph");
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
                    'R' | 'W' => {
                        let ev = stream_events.next().context("a stream event operation")?;
                        if !self.copy_events.contains(&ev.event) { continue; }
                        let (gpu, stream) = self.lane(ev.stream).context("copy event on an engine stream")?;
                        if ev.is_wait {
                            self.steps.push(Step::WaitEvent { gpu, stream, event: ev.event });
                        } else {
                            self.steps.push(Step::Record { gpu, stream, event: ev.event });
                        }
                    }
                    'p' | 'w' | 'c' => {
                        let op = operations.next().context("a peer operation")?;
                        let (gpu, stream) = self.lane(op.stream).expect("work on an engine stream");
                        if event == 'w' { self.steps.push(Step::Wait { gpu, stream, flag: op.flag }); }
                        else if op.bytes > 0 {
                            self.steps.push(Step::Read { gpu, stream, plane: op.src..op.src + op.bytes, what: "a push".into() });
                            self.steps.push(Step::Write { gpu, stream, plane: op.dst..op.dst + op.bytes, what: "a push".into() });
                        }
                        if event == 'p' { self.steps.push(Step::Signal { gpu, stream, flag: op.flag }); }
                    }
                    '+' => {
                        let sum = sums.next().context("a sum")?;
                        let (gpu, stream) = self.lane(sum.stream).expect("sum on an engine stream");
                        for &(at, bytes) in &sum.inputs {
                            if bytes > 0 {
                                self.steps.push(Step::Read { gpu, stream, plane: at..at + bytes, what: "a sum".into() });
                            }
                        }
                        if sum.output.1 > 0 {
                            self.steps.push(Step::Write { gpu, stream, plane: sum.output.0..sum.output.0 + sum.output.1, what: "a sum".into() });
                        }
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
                            let what = format!("{} {} with {:?}", entry["name"], pointer["name"], launch.scalars);
                            let gpu = launch.device as usize;
                            let plane = at..at + bytes;
                            match pointer["role"].as_str() {
                                Some("in") => self.steps.push(Step::Read { gpu, stream: order::MAIN_STREAM, plane, what }),
                                Some("inout") => {
                                    self.steps.push(Step::Read { gpu, stream: order::MAIN_STREAM, plane: plane.clone(), what: what.clone() });
                                    self.steps.push(Step::Write { gpu, stream: order::MAIN_STREAM, plane, what });
                                }
                                _ => self.steps.push(Step::Write { gpu, stream: order::MAIN_STREAM, plane, what }),
                            }
                        }
                    }
                    _ => {}
                }
            }
            ensure!(operations.next().is_none() && launches.next().is_none() && sums.next().is_none()
                && stream_events.next().is_none(), "work without its event");
            (self.events, self.operations, self.stream_events) = (events.len(), queued.len(), sevs.len());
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

    /// Prefill overlap block geometry: falls back below 2*256, aligns every boundary to 64 rows,
    /// keeps every block >= 256 rows (strictly above HC's 160-row SIMT/TMA boundary and above
    /// `decode_lane_bytes`), and balances block widths within one 64-row tile across 1..=8192.
    #[test]
    fn overlap_block_partition_geometry_and_alignment() {
        for small in [0, 1, 64, 65, 160, 161, 256, 511] {
            assert_eq!(overlap_blocks(small), None, "rows={small} must fall back to unsplit");
        }
        assert_eq!(overlap_blocks(512).unwrap(), vec![0..256, 256..512]);
        assert_eq!(overlap_blocks(700).unwrap(), vec![0..320, 320..700]);
        assert_eq!(overlap_blocks(1023).unwrap(), vec![0..320, 320..640, 640..1023]);
        assert_eq!(overlap_blocks(1024).unwrap(), vec![0..256, 256..512, 512..768, 768..1024]);
        assert_eq!(overlap_blocks(1025).unwrap(), vec![0..256, 256..512, 512..768, 768..1025]);
        assert_eq!(overlap_blocks(2048).unwrap(), vec![0..512, 512..1024, 1024..1536, 1536..2048]);
        assert_eq!(overlap_blocks(4095).unwrap(), vec![0..1024, 1024..2048, 2048..3072, 3072..4095]);
        assert_eq!(overlap_blocks(4096).unwrap(), vec![0..1024, 1024..2048, 2048..3072, 3072..4096]);
        assert_eq!(overlap_blocks(4097).unwrap(), vec![0..1024, 1024..2048, 2048..3072, 3072..4097]);
        assert_eq!(overlap_blocks(8192).unwrap(), vec![0..2048, 2048..4096, 4096..6144, 6144..8192]);
        let decode_lane_bytes = DECODE_ROWS * 2560 * 4;
        for rows in 512..=8192 {
            let blocks = overlap_blocks(rows).unwrap();
            assert!((2..=OVERLAP_BLOCKS).contains(&blocks.len()), "rows={rows}");
            if rows >= 1024 { assert_eq!(blocks.len(), OVERLAP_BLOCKS, "rows={rows}"); }
            assert_eq!(blocks.first().unwrap().start, 0);
            assert_eq!(blocks.last().unwrap().end, rows);
            assert!(blocks.windows(2).all(|w| w[0].end == w[1].start), "non-contiguous for {rows}: {blocks:?}");
            let min = blocks.iter().map(|r| r.len()).min().unwrap();
            let max = blocks.iter().map(|r| r.len()).max().unwrap();
            assert!(min >= OVERLAP_MIN_BLOCK && min > 160, "rows={rows}: {blocks:?}");
            assert!(max - min <= OVERLAP_ALIGN, "unbalanced for {rows}: {blocks:?}");
            for r in &blocks {
                assert_eq!(r.start % OVERLAP_ALIGN, 0, "unaligned start for {rows}: {r:?}");
                // Every BF16 MoE slice exceeds `decode_lane_bytes` -> uses copy engine (not SM copy).
                assert!(!crate::shared::memory::device::sm_peer_copy_for(true, r.len() * 2560 * 2, decode_lane_bytes),
                    "rows={rows} slice {r:?} would fall back to SM copy");
            }
        }
    }

    /// An engine of `pages` record pages and `slots` state slots over four layers on the CPU fixture: real workspaces,
    /// caches, exchange and program launches, none of which compute. With a `link` both GPUs split every layer by heads;
    /// without one, GPU 0 runs whole layers with their shared expert only. Native `mtp` runs on GPU 0 in either case.
    /// Parameterized fixture helper supporting custom prefill capacities (e.g., 2048-row 4-block tests).
    #[allow(clippy::too_many_arguments)]
    fn on_fixture_with_prefill(kv_format: cuteafd_core::GqaRowServingLayout, link: Option<ExchangeDtype>, mtp: bool, has_ple: bool,
        prefill_cap: usize, pages: usize, slots: usize,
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
        let ple = has_ple.then(|| devices[0].run(|| crate::families::qwen4::ple::PleTable::stand_in(&library, dir.path().join("ple.bin"), &cfg, prefill_cap, 1, DECODE_ROWS)))
            .transpose()?;
        // MTP keeps twelve upload events per prefill row and GPU, of which the fixture has few.
        let prefill = if mtp { 128 } else { prefill_cap };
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
            output: Allocation::new(devices[gpu], prefill_cap * cfg.hidden * 4, crate::shared::memory::TEST)? })) };
        // GPU 1 holds the wider half; one half on both GPUs isn't a pair.
        let halves = [0, 1].map(|gpu| cuteafd_loader_qwen4::placement::families::qwen4::expert_half(cuteafd_loader_placement::placement::AttentionPlacement::Heads, gpu) as u8);
        assert_eq!(halves, [1, 0]);
        assert!(devices[0].run(|| HeadSplit::unprimed(&library, peers, [experts(0, Some(0))?, experts(1, Some(0))?], cfg.hidden, cfg.topk, prefill_cap, DECODE_ROWS, 1)).is_err());
        let mut split = devices[0].run(|| HeadSplit::unprimed(&library, peers, [experts(0, Some(halves[0]))?, experts(1, Some(halves[1]))?], cfg.hidden, cfg.topk, prefill_cap, DECODE_ROWS, 1))?;
        split.pair.combine.exchange = link;
        split.pair.sum_on_host();
        split.attention = host_kernels::load(&library, ExchangeDtype::F32).0;
        split.prime(&library, peers, cfg.hidden, cfg.topk, prefill_cap)?;
        // Both links take the requests the planner charges, one by one (copy streams add zero device buffers).
        let allocated = |link: &PeerExchange<'_>| [0, 1].map(|rank| link.allocation_buffers().into_iter()
            .filter(|(owner, name, _)| *owner == rank && name != "peer.progress").map(|(.., buffer)| buffer.bytes as u64).collect::<Vec<_>>());
        assert_eq!(allocated(&split.pair.routes), [0; 2].map(|_: i32| head_split::route_requests(cfg.topk, prefill_cap)));
        assert_eq!(allocated(&split.exchange), [0; 2].map(|_: i32| head_split::exchange_requests(cfg.hidden as u64, prefill_cap as u64, 1).unwrap()));
        assert!(split.exchange.copy_stream(0).is_some() && split.exchange.copy_stream(1).is_some());
        engine.set_experts(Experts::Hybrid(HybridExperts { local: Some(LocalRouted::Heads(split)), local_layers: (0..LAYERS).collect(),
            transport: Vec::new(), mtp: mtp.then(|| Ok::<_, anyhow::Error>(MtpExperts::Whole(crate::shared::experts::rtx::pair::Whole::on_host(
                &library, 0, experts(0, None)?, cfg.hidden, prefill_cap)?))).transpose()?, terminal: None }));

        run(&fixture, &library, engine, peers, &manifest)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn on_fixture(kv_format: cuteafd_core::GqaRowServingLayout, link: Option<ExchangeDtype>, mtp: bool, has_ple: bool, pages: usize, slots: usize,
        run: impl for<'a> FnOnce(&Fixture, &'a NativeLibrary, Qwen4Engine<'a>, [RankDevice; 2], &Value) -> Result<()>) -> Result<()> {
        on_fixture_with_prefill(kv_format, link, mtp, has_ple, PREFILL, pages, slots, run)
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
                let mut recorded = Recorded::new(fixture, library, entries, peers, &engine)?;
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
        let recorded = RefCell::new(Recorded::new(fixture, library, entries, peers, &engine)?);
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
            let step_blocks = if decode { None } else { overlap_blocks(t) };
            if again {
                // GPU 0 ends with the last MoE sum, GPU 1 with the last attention sum.
                // Verify row 0 and every overlapped block's start row (each receives filled 1.0 + 1.0 = 2.0).
                let check_rows: Vec<usize> = match &step_blocks {
                    Some(b) => b.iter().map(|r| r.start).collect(),
                    None => vec![0],
                };
                for (gpu, w) in work.iter().enumerate() {
                    let delta = engine.on_owner(gpu, || engine.download(&w.delta, t * cfg.hidden * 2))?;
                    for row in &check_rows {
                        let slice = &delta[row * cfg.hidden * 2..(row + 1) * cfg.hidden * 2];
                        assert!(slice.chunks_exact(2).all(|value| host_kernels::f32_of(u16::from_le_bytes([value[0], value[1]])) == 2.0),
                            "GPU {gpu}, {t} rows, row {row}");
                    }
                }
            }

            let launches = fixture.program_launches(library)?;
            let added = recorded.borrow_mut().add(&launches)?.to_vec();
            let used_copy_stream = added.iter().any(|s| matches!(s,
                Step::Signal { stream: order::COPY_STREAM, .. } | Step::Record { .. } | Step::WaitEvent { .. }));
            assert_eq!(used_copy_stream, step_blocks.is_some(),
                "copy stream must run iff overlapped prefill (decode={decode}, t={t})");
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
            let full_front = [format!("qwen42_attn_projection_{cap}"), format!("qwen42_attn_post_c{kv}"), format!("qwen4_index_topk_{cap}")];
            let full_blocks = ["qwen4_index_expand".to_owned(), format!("qwen42_sparse_gqa{kv}_{cap}"), format!("qwen42_attn_o_{cap}")];
            let block_count = step_blocks.as_ref().map_or(1, Vec::len);
            for gpu in 0..2 {
                let mut expected = Vec::new();
                for layer in 0..LAYERS {
                    // Entered from finished streams, or fused with the previous layer's end.
                    let ple = has_ple && layer == 0;
                    if layer == 0 || hooked || has_ple && layer == 1 {
                        expected.push("qwen4_hc_pre".to_owned());
                    } else {
                        for _ in 0..block_count { expected.push("qwen4_hc_post_pre".to_owned()); }
                    }
                    if layer == 3 {
                        expected.extend(full_front.iter().filter(|name| long || !name.contains("topk")).cloned());
                        for _ in 0..block_count { expected.extend(full_blocks.clone()); }
                    } else {
                        expected.push(format!("qwen42_gdn_{cap}"));
                    }
                    for _ in 0..block_count {
                        expected.push("qwen4_hc_post_pre".into());
                        expected.extend(ffn.clone());
                    }
                    // GPU 0 alone finishes the streams: added and posted per block (or once), then the next layer's PLE.
                    if gpu == 0 && (hooked || ple || layer + 1 == LAYERS) {
                        for _ in 0..block_count { expected.push("qwen4_hc_post".into()); }
                    }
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

        // No plane that either GPU's main or copy stream touches is reused too early, within a call or
        // from one to the next; the drains between the calls don't count.
        let steps = recorded.into_inner().steps;
        order::check_reuse(&steps).map_err(anyhow::Error::msg)?;
        // Negative 1: with both phases in one slot, a push meets the peer's sum of the other phase.
        let Some(Experts::Hybrid(HybridExperts { local: Some(LocalRouted::Heads(split)), .. })) = &engine.experts else { unreachable!() };
        let mut shared = steps.clone();
        for rank in 0..2 { for layer in 0..2 {
            let [attention, moe] = [Phase::Attention, Phase::Moe].map(|phase| split.exchange.recv_buffer(rank, slot(layer, phase)).unwrap());
            let (from, to) = (moe.ptr as usize, attention.ptr as usize);
            for step in &mut shared { if let Step::Read { plane, .. } | Step::Write { plane, .. } = step {
                if (from..from + moe.bytes).contains(&plane.start) { *plane = plane.start - from + to..plane.end - from + to; }
            } }
        } }
        assert!(order::check_reuse(&shared).unwrap_err().contains("a sum"));
        // Negative 2: dropping copy-stream producer-ready waits exposes a RAW hazard on the local send buffer.
        let mut no_ready = steps.clone();
        let removed_ready = no_ready.len();
        no_ready.retain(|step| !matches!(step, Step::WaitEvent { stream: order::COPY_STREAM, .. }));
        assert!(no_ready.len() < removed_ready, "expected copy-stream producer-ready waits");
        assert!(order::check_reuse(&no_ready).unwrap_err().contains("has landed"));
        // Negative 3: dropping main-stream copy-done waits exposes a WAR hazard or send_state race.
        let mut no_done = steps.clone();
        let removed_done = no_done.len();
        no_done.retain(|step| !matches!(step, Step::WaitEvent { stream: order::MAIN_STREAM, .. }));
        assert!(no_done.len() < removed_done, "expected main-stream copy-done waits");
        let err = order::check_reuse(&no_done).unwrap_err();
        assert!(err.contains("still uses in a push") || err.contains("signals flag"), "{err}");
        Ok(())
    }

    /// Multi-block overlapped prefill across 2, 3, and 4 blocks (divisible and non-divisible widths,
    /// short and long contexts, BF16 and FP32 links): verifies every sliced launch pointer, every
    /// block's received partial sum, planner/ledger invariance, and 4-stream reuse safety.
    #[test]
    fn overlapped_prefill_runs_multi_block_widths_with_clean_four_stream_reuse() -> Result<()> {
        const CAP: usize = 2048;
        for (kv_format, link, has_ple) in [
            (cuteafd_core::GqaRowServingLayout::Fp8, ExchangeDtype::Bf16, true),
            (cuteafd_core::GqaRowServingLayout::Bf16, ExchangeDtype::F32, false),
        ] {
            on_fixture_with_prefill(kv_format, Some(link), false, has_ple, CAP, 64, SLOTS, |fixture, library, engine, peers, manifest| {
                let cfg = engine.cfg.clone();
                let entries = manifest["programs"].as_array().context("programs")?;
                for (index, entry) in entries.iter().enumerate() {
                    let name = entry["name"].as_str().context("name")?;
                    let floats = if name.contains("index_topk") { 512 }
                        else if ["qwen42_gdn_m", "qwen42_attn_o", "qwen42_shared"].iter().any(|half| name.starts_with(half)) { cfg.hidden } else { continue };
                    let out = entry["pointers"].as_array().context("pointers")?.iter().position(|pointer| pointer["role"] == "out").context("output")?;
                    fixture.fill_on_launch(library, index, out, floats)?;
                }
                fixture.trace_program_launches(library)?;
                host_kernels::trace_sums(Some(Fixture::event_emitter(library)?));
                let mut recorded = Recorded::new(fixture, library, entries, peers, &engine)?;
                let work = [0, 1].map(|rank| engine.on_owner(rank, || engine.workspace(CAP, false, 1)).unwrap());
                for (t, long) in [(512, false), (700, true), (1023, true), (1024, false), (1025, true), (2048, true)] {
                    let blocks = overlap_blocks(t).context("expected overlapped prefill blocks")?;
                    for again in [false, true] {
                        let tables = StepTables { decode: false, spec: false, long, page_width: 16, ..Default::default() };
                        if let Some(ple) = &engine.ple {
                            let rows = StepTables { ple_ids: vec![0; t * cfg.ple_rows()], ..Default::default() };
                            *engine.ple_pending.borrow_mut() = Some(ple.mapped().begin(Arc::new(rows), false)?);
                        }
                        let events = fixture.events()?.len();
                        fixture.record_program_launches(library)?;
                        engine.heads_layers([&work[0], &work[1]], &tables, t, 0, false, false, None, None)?;
                        engine.drain_state()?;
                        let trace = &fixture.events()?[events..];
                        assert_eq!(trace.matches('p').count(), trace.matches('w').count(), "t={t}");
                        let launches = fixture.program_launches(library)?;
                        let added = recorded.add(&launches)?;
                        assert!(added.iter().any(|s| matches!(s, Step::Signal { stream: order::COPY_STREAM, .. })), "t={t}");
                        for launch in &launches { check_pointers(fixture, library, &entries[launch.index as usize], launch)?; }
                        if again {
                            for (gpu, w) in work.iter().enumerate() {
                                let delta = engine.on_owner(gpu, || engine.download(&w.delta, t * cfg.hidden * 2))?;
                                for r in &blocks {
                                    let row = &delta[r.start * cfg.hidden * 2..(r.start + 1) * cfg.hidden * 2];
                                    assert!(row.chunks_exact(2).all(|v| host_kernels::f32_of(u16::from_le_bytes([v[0], v[1]])) == 2.0),
                                        "GPU {gpu} t={t} block {r:?}");
                                }
                            }
                        }
                    }
                }
                host_kernels::trace_sums(None);
                order::check_reuse(&recorded.steps).map_err(anyhow::Error::msg)?;
                Ok(())
            })?;
        }
        Ok(())
    }
}
