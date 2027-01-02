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

pub(super) fn prefix(arch: Qwen4Architecture) -> &'static str {
    head_split::prefix(arch)
}
pub(super) fn shared(arch: Qwen4Architecture) -> &'static str {
    match arch {
        Qwen4Architecture::FlashNext => "qwen42_shared",
        Qwen4Architecture::Moe => "qwen4moe2_shared",
    }
}
pub(super) fn gdn_commit(arch: Qwen4Architecture) -> &'static str {
    match arch {
        Qwen4Architecture::FlashNext => "qwen42_gdn_commit",
        Qwen4Architecture::Moe => "qwen4moe2_gdn_commit",
    }
}
#[cfg(test)]
const GDN_COMMIT: &str = "qwen42_gdn_commit";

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

/// Whether a head-split local expert pair enables dedicated prefill overlap copy streams.
///
/// Flash Next always enables copy streams (`!moe`); Qwen4 MoE enables them only when all
/// routed layers stay local on the two RTX GPUs (`remote_empty`), keeping Spark-hybrid
/// allocations aligned with `moe_plan` slab accounting.
pub(crate) const fn head_split_needs_copy_streams(moe: bool, remote_empty: bool) -> bool {
    !moe || remote_empty
}

/// The routed halves (if any layers are RTX-resident) and the links the two GPUs sum their partials over.
pub struct HeadSplit<'a> {
    pub pair: Option<Pair<'a>>,
    pub exchange: PeerExchange<'a>,
    attention: FusedCombine<'a>,
    fallback_combine: FusedCombine<'a>,
}

impl<'a> HeadSplit<'a> {
    /// Both routed halves ready to run, and their links (with prefill overlap copy streams).
    #[allow(clippy::too_many_arguments)]
    pub fn new(library: &'a NativeLibrary, devices: [RankDevice; 2], experts: [Box<dyn RtxExpertLayer + 'a>; 2],
        hidden: usize, topk: usize, rows: usize, decode_rows: usize, lanes: usize) -> Result<Self> {
        Self::new_with_copy_streams(library, devices, experts, hidden, topk, rows, decode_rows, lanes, true)
    }

    /// Both routed halves ready to run, with explicit copy-stream overlap control (`copy_streams`
    /// is disabled when Spark ranks handle routed layers).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_copy_streams(library: &'a NativeLibrary, devices: [RankDevice; 2], experts: [Box<dyn RtxExpertLayer + 'a>; 2],
        hidden: usize, topk: usize, rows: usize, decode_rows: usize, lanes: usize, copy_streams: bool) -> Result<Self> {
        let split = Self::unprimed_with_copy_streams(library, devices, experts, hidden, topk, rows, decode_rows, lanes, copy_streams)?;
        split.prime(library, devices, hidden, topk, rows)?;
        Ok(split)
    }

    /// Head-split partial link alone, for `onboard == 0` where every routed layer runs on Sparks
    /// (zero local routed-expert pair or route-exchange allocations).
    pub fn sparks_only(library: &'a NativeLibrary, devices: [RankDevice; 2], hidden: usize, rows: usize,
        decode_rows: usize, lanes: usize) -> Result<Self> {
        Ok(Self {
            pair: None,
            exchange: PeerExchange::new_abortable(library, devices, 4 * lanes, (rows * hidden * 4).max(256),
                decode_rows * hidden * 4)?,
            attention: FusedCombine::new(library, ExchangeDtype::F32)?,
            fallback_combine: FusedCombine::new(library, ExchangeDtype::Bf16)?,
        })
    }

    /// Links for `lanes` units of `rows` rows, as [`head_split::exchange_requests`] prices them.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    fn unprimed(library: &'a NativeLibrary, devices: [RankDevice; 2], experts: [Box<dyn RtxExpertLayer + 'a>; 2],
        hidden: usize, topk: usize, rows: usize, decode_rows: usize, lanes: usize) -> Result<Self> {
        Self::unprimed_with_copy_streams(library, devices, experts, hidden, topk, rows, decode_rows, lanes, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn unprimed_with_copy_streams(library: &'a NativeLibrary, devices: [RankDevice; 2], experts: [Box<dyn RtxExpertLayer + 'a>; 2],
        hidden: usize, topk: usize, rows: usize, decode_rows: usize, lanes: usize, copy_streams: bool) -> Result<Self> {
        let Combine::FusedAllReduce { exchange } = Combine::fused_from_env(ExchangeDtype::Bf16)? else {
            anyhow::bail!("the Qwen head split sums its MoE partials on both GPUs") };
        let attention = ExchangeDtype::F32;
        tracing::info!(moe = ?exchange, ?attention, copy_streams, "Qwen head split link formats");
        let base_exchange = PeerExchange::new_abortable(library, devices, 4 * lanes, (rows * hidden * 4).max(256),
            decode_rows * hidden * 4)?;
        let peer_exchange = if copy_streams { base_exchange.with_copy_streams(OVERLAP_BLOCKS)? } else { base_exchange };
        Ok(Self {
            pair: Some(Pair::new(library, devices, experts, hidden, topk, rows, decode_rows, 1, exchange)?),
            exchange: peer_exchange,
            attention: FusedCombine::new(library, attention)?,
            fallback_combine: FusedCombine::new(library, exchange)?,
        })
    }

    pub fn layers(&self) -> Vec<usize> {
        self.pair.as_ref().map_or_else(Vec::new, |pair| pair.layers.clone())
    }

    pub fn uses_fp8_input(&self) -> bool {
        self.pair.as_ref().is_some_and(Pair::uses_fp8_input)
    }

    pub fn group_rows(&self, rows: usize) -> Result<usize> {
        self.pair.as_ref().map_or(Ok(rows), |pair| pair.group_rows(rows))
    }

    pub fn weight_read_bytes(&self) -> Result<usize> {
        self.pair.as_ref().map_or(Ok(0), Pair::weight_read_bytes)
    }

    fn moe_combine(&self) -> &FusedCombine<'a> {
        self.pair.as_ref().map_or(&self.fallback_combine, |pair| &pair.combine)
    }

    fn pair_ref(&self) -> Result<&Pair<'a>> {
        self.pair.as_ref().context("Qwen head-split local routed pair is absent (all routed layers on Sparks)")
    }

    /// Runs both routed halves once at every capacity over zeroed rows, freed before the caches are allocated.
    fn prime(&self, library: &'a NativeLibrary, devices: [RankDevice; 2], hidden: usize, topk: usize, rows: usize) -> Result<()> {
        let Some(pair) = &self.pair else { return Ok(()); };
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
                let input = if pair.uses_fp8_input() { ExpertInput::Fp8K32(input.buffer.ptr) } else { ExpertInput::Bf16(input.buffer.ptr) };
                // SAFETY: zeroed, disjoint maximum-row planes on this GPU; `prime` drains the stream before they drop.
                unsafe { pair.prime(rank, input, Routes { ids: ids.buffer.ptr, weights: weights.buffer.ptr }, rows,
                    SharedHalf::F32 { half: half.buffer, sum: sum.buffer }, out.buffer.ptr) }
            })?;
        }
        Ok(())
    }
}

/// One GPU's geometry, after checking that the engine can run these halves.
pub(super) fn geometry(cfg: &Qwen4Config, weights: &Qwen4Weights<'_>, owners: &[usize],
    ranks: &[(Device<'_>, &Programs<'_>, Rc<crate::shared::memory::device::Stream<'_>>)], max_context: usize,
    decode_rows: usize, kv_format: cuteafd_core::GqaRowServingLayout) -> Result<Qwen4Config> {
    ensure!(owners.is_empty() && ranks.len() == head_split::RANKS && weights.peer_layers.len() == weights.layers.len(),
        "the Qwen head split needs every layer on both GPUs");
    ensure!(decode_rows <= DECODE_ROWS, "the Qwen head split runs up to {DECODE_ROWS} decode rows");
    ensure!(weights.layers.iter().zip(&weights.peer_layers).all(|(a, b)| a.half && b.half && a.attention == b.attention),
        "the two GPUs hold different Qwen layers");
    for (_, programs, _) in ranks {
        if cfg.architecture == Qwen4Architecture::Moe {
            super::super::programs::validate_head_split(cfg, programs, max_context, kv_format, false)?;
        } else {
            head_split::check_programs_for(cfg.architecture, kv_format, false, |name| programs.contains(name))?;
        }
    }
    cfg.tp2_half()
}

/// One call's rows on both GPUs, and the buffer (0 or 1) its current streams are in.
struct Call<'w, 'a> {
    work: [&'w Workspace<'a>; 2],
    rows: usize,
    cur: usize,
}

/// One step per admitted bucket, verify mode and full-attention geometry.
/// GDN, PLE and FFN keys automatically reuse their smaller projections.
fn heads_warmup_shapes(inputs: cuteafd_loader_qwen4::serving_capacity::qwen_graphs::Qwen4MoeHeadsGraphInputs,
    pages: usize) -> Result<Vec<(usize, bool, bool, usize)>> {
    use cuteafd_loader_qwen4::{families::qwen4::decode_graph_bucket,
        serving_capacity::qwen_graphs::{qwen4_moe_heads_short_stride_rungs, qwen4_moe_heads_long_stride_rungs}};
    let mut shapes = Vec::new();
    let short = qwen4_moe_heads_short_stride_rungs(inputs.max_context_tokens, inputs.decode_reserve_chunk, inputs.decode_rows);
    let long = qwen4_moe_heads_long_stride_rungs(inputs.max_context_tokens);
    for (spec, rows) in [(false, 1..=inputs.sequences.min(inputs.decode_rows)), (true, 2..=inputs.decode_rows)] {
        if spec && (!inputs.drafts || inputs.max_context_tokens < 2) { continue; }
        let mut previous = None;
        for row in rows {
            let bucket = decode_graph_bucket(row, inputs.decode_rows)?;
            if previous == Some(bucket) { continue; }
            previous = Some(bucket);
            for (is_long, rungs) in [(false, short), (true, long)] {
                for rung in 0..rungs {
                    let stride = (QWEN_MIN_PAGE_STRIDE << rung).min(pages);
                    shapes.push((bucket, spec, is_long, stride));
                    if stride == pages { break; }
                }
            }
        }
    }
    Ok(shapes)
}

impl<'a> Qwen4Engine<'a> {
    /// Seed the bounded heads bank before the scheduler owns any slots. A cold
    /// row can also occur in a mixed long step. Select that same kernel with
    /// padded tables, without fabricating a long KV history or reading stale KV.
    pub(in crate::families::qwen4) fn prewarm_heads(&self, sequences: usize, drafts: bool, chunk: u64) -> Result<()> {
        if !self.use_graphs || !self.bucketed || self.half.is_none() || self.cfg.architecture != Qwen4Architecture::Moe
            || self.has_sparks() { return Ok(()); }
        let Some(_startup) = crate::shared::decode_graph::sites::startup(false) else { return Ok(()); };
        let shapes = heads_warmup_shapes(cuteafd_loader_qwen4::serving_capacity::qwen_graphs::Qwen4MoeHeadsGraphInputs {
            sequences, drafts, decode_rows: self.decode_rows, max_context_tokens: self.max_context as u64,
            decode_reserve_chunk: chunk,
        }, self.pages)?;
        let mut allocator = Allocator::new(self.pages, self.slots, &self.cfg);
        let cold = allocator.admit(UNIT_ROWS)?;
        for &(bucket, spec, long, page_stride) in &shapes {
            let mut placement = cold.clone();
            self.start(&placement)?;
            let tokens = &[0u32; 2][..1 + usize::from(spec)];
            let pool_stride = page_stride / UNIT_PAGES;
            let mut tables = StepTables { decode: true, spec, long, page_width: page_stride, page_stride,
                pool_stride, ..Default::default() };
            self.rows(&mut placement, tokens, 0, &mut tables)?;
            for _ in tokens {
                extend_padded(&mut tables.page_table, &placement.pages, page_stride);
                extend_padded(&mut tables.pool_table, &placement.pool_pages, pool_stride);
            }
            tables.pad_decode(bucket)?;
            self.step(&Arc::new(tables), tokens, tokens.len(), None, None, &Default::default(), true)?;
            // The next slot reset may run outside the owner streams.
            self.drain_state()?;
            self.poll_graph_cycles()?;
        }
        self.reset_slot(cold.slot)?;
        self.drain_state()?;
        tracing::info!(steps = shapes.len(), retained = ?self.captured_graphs_per_rank(),
            "Qwen4 MoE heads graph prewarm complete");
        Ok(())
    }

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
    pub(super) fn heads_layers(
        &self,
        work: [&Workspace<'a>; 2],
        tables: &StepTables,
        t: usize,
        cur: usize,
        graphs: bool,
        head: bool,
        mut on_layer: LayerHook<'_>,
        forced: CheckedForced<'_>,
        mut spark_exchange: Option<&mut crate::shared::spark_waves::Waves<'_>>,
        reply_origins: Option<crate::shared::prefill_pipeline::ReplyOrigins>,
    ) -> Result<usize> {
        let split = self.head_split()?;
        // One stream per GPU orders each plane's last use before its next write, see [`slot`].
        ensure!((0..2).all(|rank| split.exchange.stream(rank) == self.gdn_banks[rank].stream), "the Qwen head split's exchange left the engine's streams");
        if let Some(pair) = &split.pair {
            pair.begin_checks(&[t], false)?;
        }
        let mut call = Call { work, rows: t, cur };
        let live_bucket = graphs.then_some(tables.header).flatten().map(|h| h.bucket_rows as usize);
        let seg_count = live_bucket.unwrap_or(t);
        let rows = Scalar::I32(i32::try_from(t)?);
        let seg_rows = Scalar::I32(i32::try_from(seg_count)?);
        let cap = if tables.decode { self.decode_cap() } else { "m4096" };
        let (h, layers) = (self.cfg.hidden, self.weights.layers.len());
        let moe_combine = split.moe_combine();
        let sent = moe_combine.payload_bytes(t, h);
        // Prefill-only overlapped copy/compute path: decode, CUDA graphs, and Spark-hybrid stay on main streams.
        let blocks = if tables.decode || graphs || self.bms.is_some() || self.has_sparks() || split.exchange.copy_stream(0).is_none() {
            None
        } else {
            overlap_blocks(t)
        };
        let mut copy_pending = [false; 2];
        let run = |w: &Workspace<'a>, part: Part, index: usize, body: &dyn Fn() -> Result<()>| if graphs {
            self.replay_layer(w, GraphKey::heads(part, index, t, self.weights.layers.get(index).map(|layer| layer.attention), tables), body)
        } else { body() };
        if self.cfg.ple_layers.contains(&0) {
            self.on_owner(0, || {
                self.finish_ple(work[0])?;
                self.ple(work[0], &work[0].streams[call.cur], self.half_layer(0, 0), rows, tables.spec)
            })?;
        }
        self.heads_send(split, &call)?;
        // Whether a layer starts from GPU 0's finished streams, not from the previous layer's MoE output.
        let mut sent_streams = true;
        // Whether the previous layer's MoE ran on Sparks (leaving final `delta` directly on both GPUs).
        let mut prev_spark = false;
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
                                self.heads_add_range(moe_combine, split, &call, rank,
                                    slot(index - 1, Phase::Moe), moe_own, range.clone())?;
                                self.post_pre_range(w, streams, layer, "attn", range.clone())?;
                            }
                            if copy_pending[rank] {
                                split.exchange.wait_copy_done(rank)?;
                                copy_pending[rank] = false;
                            }
                        }
                        if rank == 0 { self.tap_entry(w, index, t)?; }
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
                    if !entered && (!prev_spark || rank == 1) {
                        split.exchange.wait(rank, slot(index - 1, Phase::Moe))?;
                    }
                    run(w, Part::Attention, index, &|| {
                        if entered { self.hc_pre(w, streams, layer, seg_rows)?; } else {
                            if !prev_spark {
                                self.heads_add(moe_combine, split, &call, rank, slot(index - 1, Phase::Moe), self.moe_payload(split, w)?.0, seg_count)?;
                            }
                            self.post_pre(w, streams, layer, "attn", seg_rows)?;
                        }
                        if rank == 0 { self.tap_entry(w, index, seg_count)?; }
                        if !full { return self.gdn(w, index, layer, seg_rows, cap, tables.spec); }
                        let (cache, tails, blocks) = self.cache(index, tables.spec)?;
                        self.attend_records(w, Some(index), layer, cache, tails, blocks, seg_rows, cap, tables, None)?;
                        if score.is_some() { return Ok(()); }
                        let pages = w.attention_tables([0; 2], tables.page_width);
                        if tables.long { self.index_topk(w, blocks, 0..seg_count, cap, tables, pages.pools)?; }
                        self.attend_blocks(w, Some(index), layer, cache, seg_rows, cap, tables, pages, None)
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
            let spark = self.spark_layer(index);
            if spark {
                // Spark-routed layer under `heads`:
                // 1. Both GPUs finish attention combine + `post_pre("mlp")` into identical `w.x`.
                for rank in 0..2 {
                    self.on_owner(rank, || {
                        let (w, layer) = (work[rank], self.half_layer(rank, index));
                        split.exchange.wait(rank, slot(index, Phase::Attention))?;
                        run(w, Part::Ffn, index, &|| {
                            self.heads_add(&split.attention, split, &call, rank, slot(index, Phase::Attention), self.attention_out(w, layer)?, seg_count)?;
                            self.post_pre(w, streams, layer, "mlp", seg_rows)
                        })
                    })?;
                }
                // 2. GPU 0 routes & launches the non-blocking Spark RDMA wave before shared halves run.
                let exchange = spark_exchange.as_deref_mut().context("Qwen head split Spark layer missing exchange")?;
                let wave = self.on_owner(0, || {
                    let (w, layer) = (work[0], self.half_layer(0, index));
                    self.moe_router(w, layer, t, rows)?;
                    self.wave_send_only(w, index, t, tables.decode, exchange, reply_origins.clone())
                })?;
                // 3. Both GPUs run their FP32 shared-expert halves in parallel with the Spark wave;
                //    GPU 1 pushes its FP32 shared half to GPU 0's MoE slot.
                for rank in 0..2 {
                    self.on_owner(rank, || {
                        let (w, layer) = (work[rank], self.half_layer(rank, index));
                        self.shared(w, layer, rows)?;
                        if rank == 1 {
                            split.exchange.push(1, slot(index, Phase::Moe), w.live(&w.shared, h * 4), t * h * 4)?;
                        }
                        Ok(())
                    })?;
                }
                // 4. GPU 0 sums shared_0 + shared_1 in rank order into `w[0].routed` (BF16), lands
                //    the Spark wave, reduces `spark_routed + shared_bf16` into `w[0].delta`, and
                //    (unless GPU 0 finishes the streams alone) pushes `w[0].delta` to `w[1].delta`.
                self.on_owner(0, || {
                    let w0 = work[0];
                    split.exchange.wait(0, slot(index, Phase::Moe))?;
                    let recv = split.exchange.recv(0, slot(index, Phase::Moe))?;
                    // SAFETY: `w0.shared` (rank 0) and `recv` (rank 1) hold `t` FP32 rows;
                    // `w0.routed` holds `[t, h]` BF16 and is unused elsewhere in `heads_layers`.
                    unsafe {
                        split.attention.sum(
                            w0.live(&w0.shared, h * 4),
                            recv,
                            w0.routed.buffer.ptr.cast(),
                            t,
                            h,
                            self.execution_stream(),
                        )?;
                    }
                    self.exchange_window(index, tables.decode, false)?;
                    let wave_slot = wave.slot();
                    exchange.land(wave, self.execution_stream())?;
                    // SAFETY: `w0.routed` holds `BF16(shared_0 + shared_1)` and `w0.delta` is live `[t, h]` BF16.
                    unsafe {
                        exchange.reduce(
                            wave_slot,
                            w0.routed.buffer.ptr.cast(),
                            w0.live(&w0.delta, h * 2).cast(),
                            t,
                            self.execution_stream(),
                        )?;
                    }
                    if !finish {
                        split.exchange.push_to(
                            0,
                            slot(index, Phase::Moe),
                            w0.live(&w0.delta, h * 2),
                            work[1].live(&work[1].delta, h * 2),
                            t * h * 2,
                        )?;
                    }
                    Ok(())
                })?;
            } else {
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
                        run(w, Part::Ffn, index, &|| {
                            self.heads_add(&split.attention, split, &call, rank, slot(index, Phase::Attention), self.attention_out(w, layer)?, seg_count)?;
                            self.post_pre(w, streams, layer, "mlp", seg_rows)
                        })?;
                        self.moe_front(w, index, layer, t, rows)?;
                        self.heads_experts(split, w, rank, index, t)?;
                        // GPU 1 always sends. GPU 0 does unless it finishes the streams alone.
                        if rank == 0 && finish { return Ok(()); }
                        split.exchange.push(rank, slot(index, Phase::Moe), self.moe_payload(split, w)?.0, sent)
                    })?;
                }
            }
            call.cur ^= 1;
            sent_streams = finish;
            prev_spark = !finish && spark;
            if finish {
                let ple = next < layers && self.cfg.ple_layers.contains(&next);
                self.on_owner(0, || {
                    let (w, streams) = (work[0], call.cur);
                    if let Some(blocks) = blocks.as_deref() {
                        if ple { self.finish_ple(w)?; }
                        let moe_own = self.moe_payload(split, w)?.0;
                        for range in blocks {
                            split.exchange.wait(0, slot(index, Phase::Moe))?;
                            self.heads_add_range(moe_combine, split, &call, 0,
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
                    if !spark { split.exchange.wait(0, slot(index, Phase::Moe))?; }
                    if ple { self.finish_ple(w)?; }
                    let post = |post_rows: Scalar, post_count: usize| -> Result<()> {
                        if !spark {
                            self.heads_add(moe_combine, split, &call, 0, slot(index, Phase::Moe), self.moe_payload(split, w)?.0, post_count)?;
                        }
                        self.post(w, &mut { streams }, post_rows)
                    };
                    let done = &w.streams[streams ^ 1];
                    let enter_ple = |ple_rows: Scalar| if ple { self.ple(w, done, self.half_layer(0, next), ple_rows, tables.spec) } else { Ok(()) };
                    // Under bucketed decode (`live_bucket.is_some()`), the final post (`next == layers`,
                    // `ple == false`) omits `head`/`select_greedy` (which run eagerly right after
                    // `heads_layers`), leaving only 1-2 launches (`heads_add` + `hc_post`) that CUDA's
                    // minimum-node guard rejects as `permanently_eager`. Bypass `replay_layer` for that
                    // final post (matching `decode_graphed`'s `index == layers.len() && key.live` bypass)
                    // and launch exact-row `post(rows, t)` eagerly; both `combine.sum` and `hc_post` are
                    // row-independent and bitwise identical across live counts.
                    if graphs && (ple || (head && live_bucket.is_none())) {
                        return run(w, Part::Finish, next, &|| {
                            post(seg_rows, seg_count)?;
                            enter_ple(seg_rows)?;
                            if next < layers { return Ok(()); }
                            debug_assert!(live_bucket.is_none());
                            self.head(w, done, t, rows, t)?;
                            self.select_greedy(w, t)
                        });
                    }
                    post(rows, t)?;
                    let bytes = t * HC * h * 2;
                    if let Some(hook) = on_layer.as_mut() { hook(index, &self.download(done, bytes)?)?; }
                    if let Some(forced) = forced_rows {
                        ensure!(forced.len() == bytes, "teacher-forced streams of the wrong size");
                        self.library.copy_h2d(CuteafdDeviceBuffer { bytes, ..done.buffer }, &forced)?;
                    }
                    enter_ple(rows)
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
        if let Some(pair) = &split.pair {
            pair.finish_checks()?;
        }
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
    /// When `self.live_rows_ptr` is active (bucketed decode), bounds reads/writes via `combine.sum_live`.
    #[allow(clippy::too_many_arguments)]
    fn heads_add(&self, combine: &FusedCombine<'_>, split: &HeadSplit<'a>, call: &Call<'_, 'a>, rank: usize, slot: usize, own: *mut c_void, rows: usize)
        -> Result<()> {
        let live = self.live_rows_ptr.get().cast::<u32>();
        if !live.is_null() {
            let h = self.cfg.hidden;
            let received = split.exchange.recv(rank, slot)?;
            let (first, second) = if rank == 0 { (own, received) } else { (received, own) };
            let out = call.work[rank].live(&call.work[rank].delta, h * 2);
            // SAFETY: `own`, `received`, and `delta` hold at least `rows` rows; `*live` bounds
            // the live rows pushed into `received`, so inactive suffix rows are never read.
            return unsafe { combine.sum_live(first, second, out.cast(), rows, h, live, self.execution_stream()) };
        }
        self.heads_add_range(combine, split, call, rank, slot, own, 0..rows)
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

    /// `moe_front` (`router_scores`, `router_select_softmax`, half `shared`, and
    /// `qwen4_expert_input_quant`) over row slice `range` (`>= OVERLAP_MIN_BLOCK` rows,
    /// preserving exact TMA routes and wire-row layout).
    fn moe_front_range(&self, w: &Workspace<'_>, index: usize, layer: &Qwen4Layer<'_>, range: std::ops::Range<usize>)
        -> Result<()> {
        ensure!(layer.half && !layer.compact(),
            "overlapped head-split MoE front requires standard BF16 half layers");
        let h = self.cfg.hidden;
        let n = range.len();
        let rows = Scalar::I32(i32::try_from(n)?);
        let off = |ptr: *mut c_void, stride: usize| ptr.wrapping_byte_add(range.start * stride);
        let x = off(w.live(&w.x, h * 2), h * 2);
        let logits = off(w.router_logits.buffer.ptr, self.cfg.experts * 4);
        let ids = off(w.route_ids.buffer.ptr, self.cfg.topk * 4);
        let weights = off(w.route_weights.buffer.ptr, self.cfg.topk * 4);
        let scores = [("x", x), ("w", layer.ptr("gate")?), ("logits", logits), ("scratch", w.scratch.buffer.ptr)];
        let score_ptrs = if self.cfg.architecture == Qwen4Architecture::Moe { &scores[..] } else { &scores[..3] };
        self.run(FixedProgram::Scores.name(self.cfg.architecture), score_ptrs, &[rows])?;
        // SAFETY: sliced logits and route outputs are live `[n, ...]` planes on this stream.
        unsafe {
            self.library.router_select_softmax(logits, ids, weights, n,
                self.cfg.experts, self.cfg.topk, 1.0, true, self.execution_stream())?;
        }
        if !self.spark_layer(index) {
            self.run(shared(self.cfg.architecture), &[
                ("x", x),
                ("w_gate_up", layer.ptr("shared.w_gate_up")?),
                ("w_down", layer.ptr("shared.w_down")?),
                ("out", off(w.live(&w.shared, h * 4), h * 4)),
                ("scratch", w.scratch.buffer.ptr),
            ], &[rows])?;
        }
        if self.head_split()?.uses_fp8_input() {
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
        Ok(match split.moe_combine().exchange {
            // The attention partial left `sum` before this layer's MoE.
            ExchangeDtype::Bf16 => (w.live(&partials.payload, h * 2), w.live_buffer(&partials.sum, h * 4)),
            ExchangeDtype::F32 => (w.live(&partials.sum, h * 4), CuteafdDeviceBuffer::default()),
        })
    }

    /// This GPU's routed half of layer `index` plus its shared half, as the MoE payload.
    fn heads_experts(&self, split: &HeadSplit<'a>, w: &Workspace<'a>, rank: usize, index: usize, t: usize) -> Result<()> {
        let pair = split.pair_ref()?;
        let h = self.cfg.hidden;
        let input = if pair.uses_fp8_input() { ExpertInput::Fp8K32(w.wire.buffer.ptr) } else { ExpertInput::Bf16(w.live(&w.x, h * 2)) };
        let (payload, sum) = self.moe_payload(split, w)?;
        // SAFETY: this GPU's planes hold `t` rows and are live until its stream drains; the routes are out of the
        // router's logits, which then carry the packed routes; the payload leaves before the next layer reuses it.
        unsafe {
            let routes = Routes { ids: w.route_ids.buffer.ptr, weights: w.route_weights.buffer.ptr };
            let shared = SharedHalf::F32 { half: w.live_buffer(&w.shared, h * 4), sum };
            let mut abort = || crate::shared::decode_graph::fatal_drain(self.shutdown_submission(), "Qwen head split abort");
            if w.decode { pair.enqueue(rank, index, 0, t, input, routes, w.router_logits.buffer, shared, payload, &mut abort) }
            else { pair.enqueue_prefill(rank, index, 0, t, input, routes, w.router_logits.buffer, shared, payload, &mut abort) }
        }
    }

    /// Runs the routed half once over all `t` rows, then runs the elementwise combine in row blocks,
    /// pushing each completed block's MoE payload on `rank`'s copy stream while later blocks combine.
    #[allow(clippy::too_many_arguments)]
    fn heads_experts_blocked(&self, split: &HeadSplit<'a>, w: &Workspace<'a>, rank: usize, index: usize, t: usize,
        blocks: &[std::ops::Range<usize>]) -> Result<()> {
        let pair = split.pair_ref()?;
        let h = self.cfg.hidden;
        let input = if pair.uses_fp8_input() { ExpertInput::Fp8K32(w.wire.buffer.ptr) } else { ExpertInput::Bf16(w.live(&w.x, h * 2)) };
        let (payload, sum) = self.moe_payload(split, w)?;
        let row_bytes = h * pair.combine.exchange.element_bytes();
        // SAFETY: this GPU's planes hold `t` rows and are live until its streams drain; each block's
        // copy waits on its producer-ready event and `wait_copy_done` joins before local reuse.
        unsafe {
            pair.enqueue_blocked(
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
            let _taps = self.engine.dflash.get().is_some().then(|| {
                *self.engine.tap_spans.borrow_mut() = Some(unit_tap_span(self.tokens.len(), &unit.rows).into_iter().collect());
                ClearTapSpans(&self.engine.tap_spans)
            });
            let cur = self.engine.heads_layers(
                [self.workspace(0)?, self.workspace(1)?],
                &self.tables[unit.index],
                unit.rows.len(),
                0,
                false,
                false,
                None,
                None,
                self.transports.get_mut(0).map(|exchange| &mut **exchange),
                unit.reply_origins()?,
            )?;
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
    use cuteafd_ffi::native_library_lifetime_fixture::{Fixture, PeerOperation, RecordedProgramLaunch, RouterSelectOp};
    use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::{qwen_heads_resolve_reserve, qwen_heads_step_requests, QwenAdmissionInputs};
    use serde_json::Value;
    use std::collections::BTreeMap;

    /// The exporter's entries of every program an eager Flash Next head-split step launches.
    pub(in crate::families::qwen4) const PROGRAMS: &str = include_str!("fixtures/head_split_programs.json");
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
        last_peer_ops: Vec<PeerOperation>,
        last_sums: Vec<host_kernels::Sum>,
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
                last_peer_ops: Vec::new(),
                last_sums: Vec::new(),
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
            let new_ops = queued[self.operations..].to_vec();
            let sums = host_kernels::take_sums();
            let (mut operations, mut launches, mut stream_events) = (
                new_ops.iter(),
                launches.iter(),
                sevs[self.stream_events..].iter(),
            );
            let mut sums_iter = sums.iter();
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
                        let sum = sums_iter.next().context("a sum")?;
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
            ensure!(operations.next().is_none() && launches.next().is_none() && sums_iter.next().is_none()
                && stream_events.next().is_none(), "work without its event");
            self.last_peer_ops = new_ops;
            self.last_sums = sums;
            (self.events, self.operations, self.stream_events) = (events.len(), queued.len(), sevs.len());
            Ok(&self.steps[added..])
        }
    }

    /// Unused null pointers: non-speculative compact-index `replay`, and inactive Spark rank/mode
    /// pointers of `expert_reply_reduce`.
    fn unused(entry: &Value, pointer: &Value, launch: &RecordedProgramLaunch, at: usize) -> bool {
        let name = pointer["name"].as_str().unwrap_or("");
        if at == 0 && name == "replay"
            && entry["op"].as_str().is_some_and(|op| op.starts_with("attn_post_c"))
            && launch.scalars.get(1) == Some(&0)
        {
            return true;
        }
        if entry["name"] == "expert_reply_reduce" {
            // `mode` points into the intake's host-pinned control line rather than a GPU allocation.
            if name == "mode" { return at != 0; }
            if at == 0 {
                if let Some(rank) = name.strip_prefix('p').and_then(|s| s.parse::<u64>().ok()) {
                    return launch.scalars.get(2).is_some_and(|&ranks| rank >= ranks);
                }
            }
        }
        false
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
        split.pair.as_mut().unwrap().combine.exchange = link;
        split.pair.as_mut().unwrap().sum_on_host();
        split.attention = host_kernels::load(&library, ExchangeDtype::F32).0;
        split.prime(&library, peers, cfg.hidden, cfg.topk, prefill_cap)?;
        // Both links take the requests the planner charges, one by one (copy streams add zero device buffers).
        let allocated = |link: &PeerExchange<'_>| [0, 1].map(|rank| link.allocation_buffers().into_iter()
            .filter(|(owner, ..)| *owner == rank).map(|(.., buffer)| buffer.bytes as u64).collect::<Vec<_>>());
        let mut routes = head_split::route_requests(cfg.topk, prefill_cap);
        // The route link's progress is charged separately by dual_peer_diagnostics.
        if cuteafd_loader_placement::serving_capacity::peer_wait_diagnostics() {
            routes.insert(routes.len() - 1, 256);
        }
        assert_eq!(allocated(&split.pair.as_ref().unwrap().routes), [routes.clone(), routes]);
        assert_eq!(allocated(&split.exchange), [0; 2].map(|_: i32| head_split::exchange_requests(cfg.hidden as u64, prefill_cap as u64, 1).unwrap()));
        assert!(split.exchange.copy_stream(0).is_some() && split.exchange.copy_stream(1).is_some());
        engine.set_experts(Experts::Hybrid(HybridExperts { partial: None, local: Some(LocalRouted::Heads(split)), local_layers: (0..LAYERS).collect(),
            transport: Vec::new(), mtp: mtp.then(|| Ok::<_, anyhow::Error>(MtpExperts::Whole(crate::shared::experts::rtx::pair::Whole::on_host(
                &library, 0, experts(0, None)?, cfg.hidden, prefill_cap)?))).transpose()?, terminal: None }));

        run(&fixture, &library, engine, peers, &manifest)
    }

    #[allow(clippy::too_many_arguments)]
    pub(in super::super) fn on_fixture(kv_format: cuteafd_core::GqaRowServingLayout, link: Option<ExchangeDtype>, mtp: bool, has_ple: bool, pages: usize, slots: usize,
        run: impl for<'a> FnOnce(&Fixture, &'a NativeLibrary, Qwen4Engine<'a>, [RankDevice; 2], &Value) -> Result<()>) -> Result<()> {
        on_fixture_with_prefill(kv_format, link, mtp, has_ple, PREFILL, pages, slots, run)
    }

    /// Deterministic non-constant finite FP32 partial distinct across `(gpu, row, col)`.
    /// Always strictly positive in `[0.5, 64.0)` so an unwritten zero/sentinel or shifted row/col
    /// never matches, with both high 7 mantissa bits (surviving BF16) and low bits varying.
    fn test_partial(gpu: usize, row: usize, col: usize) -> f32 {
        let mut x = (row as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (col as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ ((gpu as u64 + 1).wrapping_mul(0x94d0_49bb_1331_11eb));
        x ^= x >> 30;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x ^= x >> 27;
        let exp = 126u32 + ((x >> 10) as u32 % 6);
        let mant = ((x & 0x3ff) as u32) << 13;
        f32::from_bits((exp << 23) | mant)
    }

    fn seed_partials(engine: &Qwen4Engine<'_>, library: &NativeLibrary, work: &[Workspace<'_>; 2], t: usize, h: usize) -> Result<()> {
        for (gpu, w) in work.iter().enumerate() {
            let mut f32_bytes = Vec::with_capacity(t * h * 4);
            for row in 0..t {
                for col in 0..h {
                    f32_bytes.extend_from_slice(&test_partial(gpu, row, col).to_le_bytes());
                }
            }
            let sum_buf = CuteafdDeviceBuffer { bytes: f32_bytes.len(), ..w.partials()?.sum.buffer };
            let shared_buf = CuteafdDeviceBuffer { bytes: f32_bytes.len(), ..w.shared.buffer };
            engine.on_owner(gpu, || {
                library.copy_h2d(sum_buf, &f32_bytes)?;
                library.copy_h2d(shared_buf, &f32_bytes)
            })?;
        }
        Ok(())
    }

    fn poison_recv_slots(engine: &Qwen4Engine<'_>, library: &NativeLibrary) -> Result<()> {
        let split = engine.head_split()?;
        for rank in 0..2 {
            for s in 0..4 {
                let buf = split.exchange.recv_buffer(rank, s)?;
                let sentinel = vec![0xA5u8; buf.bytes];
                engine.on_owner(rank, || library.copy_h2d(buf, &sentinel))?;
            }
        }
        Ok(())
    }

    fn poison_delta(engine: &Qwen4Engine<'_>, library: &NativeLibrary, work: &[Workspace<'_>; 2], t: usize, h: usize) -> Result<()> {
        let sentinel = vec![0x55u8; t * h * 2];
        for (gpu, w) in work.iter().enumerate() {
            let buf = CuteafdDeviceBuffer { bytes: sentinel.len(), ..w.delta.buffer };
            engine.on_owner(gpu, || library.copy_h2d(buf, &sentinel))?;
        }
        Ok(())
    }

    /// After Pass 1's drain, verifies EVERY row `0..t` and EVERY column `0..h` in the four
    /// receive slots (layer-2 GDN, layer-3 Full Attention, layer-2 MoE, layer-3 MoE) against the
    /// exact non-constant per-row/per-col values sent by each rank.
    fn verify_recv_slots(engine: &Qwen4Engine<'_>, library: &NativeLibrary, link: ExchangeDtype,
        t: usize, h: usize, hooked: bool) -> Result<()> {
        let split = engine.head_split()?;
        let expected_f32 = |sender: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(t * h * 4);
            for row in 0..t {
                for col in 0..h {
                    out.extend_from_slice(&test_partial(sender, row, col).to_le_bytes());
                }
            }
            out
        };
        let expected_moe = |sender: usize| -> Vec<u8> {
            match link {
                ExchangeDtype::F32 => expected_f32(sender),
                ExchangeDtype::Bf16 => {
                    let mut out = Vec::with_capacity(t * h * 2);
                    for row in 0..t {
                        for col in 0..h {
                            out.extend_from_slice(&host_kernels::bf16_of(test_partial(sender, row, col)).to_le_bytes());
                        }
                    }
                    out
                }
            }
        };
        let check_slot = |receiver: usize, slot_idx: usize, expected: &[u8], label: &str| -> Result<()> {
            let buf = split.exchange.recv_buffer(receiver, slot_idx)?;
            let mut got = vec![0u8; expected.len()];
            engine.on_owner(receiver, || library.copy_d2h_quiescent(&mut got, CuteafdDeviceBuffer { bytes: expected.len(), ..buf }))?;
            ensure!(got == expected, "{label} (t={t}, receiver=GPU {receiver}, slot={slot_idx}) byte mismatch");
            Ok(())
        };
        for sender in 0..2 {
            let receiver = 1 - sender;
            let f32_want = expected_f32(sender);
            // Layer 2 is GDN (slot parity 0), Layer 3 is Full Attention (slot parity 2).
            check_slot(receiver, slot(2, Phase::Attention), &f32_want, "GDN attention push")?;
            check_slot(receiver, slot(3, Phase::Attention), &f32_want, "full attention push")?;
            let moe_want = expected_moe(sender);
            // Layer 2 MoE: GPU 1 always sends; GPU 0 sends when `!hooked`.
            if sender == 1 || !hooked {
                check_slot(receiver, slot(2, Phase::Moe), &moe_want, "layer-2 MoE push")?;
            }
            // Layer 3 MoE: GPU 1 sends to GPU 0 (`finish == true`).
            if sender == 1 {
                check_slot(0, slot(3, Phase::Moe), &moe_want, "layer-3 MoE push")?;
            }
        }
        Ok(())
    }

    /// After Pass 2's drain (with `delta` poisoned beforehand), verifies EVERY row `0..t` and
    /// EVERY column `0..h` of GPU 0's `delta` (layer-3 MoE rank-order sum) and GPU 1's `delta`
    /// (layer-3 Full Attention rank-order sum).
    fn verify_delta_sums(engine: &Qwen4Engine<'_>, work: &[Workspace<'_>; 2], link: ExchangeDtype, t: usize, h: usize) -> Result<()> {
        let mut want_moe = Vec::with_capacity(t * h * 2);
        let mut want_attn = Vec::with_capacity(t * h * 2);
        for row in 0..t {
            for col in 0..h {
                let a = test_partial(0, row, col);
                let b = test_partial(1, row, col);
                let attn_sum = host_kernels::bf16_of(a + b);
                want_attn.extend_from_slice(&attn_sum.to_le_bytes());
                let moe_sum = match link {
                    ExchangeDtype::F32 => attn_sum,
                    ExchangeDtype::Bf16 => host_kernels::bf16_of(
                        host_kernels::f32_of(host_kernels::bf16_of(a))
                            + host_kernels::f32_of(host_kernels::bf16_of(b)),
                    ),
                };
                want_moe.extend_from_slice(&moe_sum.to_le_bytes());
            }
        }
        let got0 = engine.on_owner(0, || engine.download(&work[0].delta, t * h * 2))?;
        ensure!(got0 == want_moe, "GPU 0 MoE delta sum mismatch across {t}x{h} ({link:?})");
        let got1 = engine.on_owner(1, || engine.download(&work[1].delta, t * h * 2))?;
        ensure!(got1 == want_attn, "GPU 1 attention delta sum mismatch across {t}x{h} ({link:?})");
        Ok(())
    }

    fn assert_exact_partition(what: &str, base: usize, stride: usize, t: usize, blocks: &[std::ops::Range<usize>],
        actual: &[(usize, usize)]) -> Result<()> {
        ensure!(actual.len() == blocks.len(), "{what}: expected {} slices, got {}", blocks.len(), actual.len());
        let mut cursor = base;
        for ((b, r), &(ptr, bytes)) in blocks.iter().enumerate().zip(actual) {
            let expected_ptr = base + r.start * stride;
            let expected_bytes = r.len() * stride;
            ensure!(ptr == expected_ptr && bytes == expected_bytes,
                "{what} block {b} ({r:?}): expected [{expected_ptr:#x}..+{expected_bytes}), got [{ptr:#x}..+{bytes})");
            ensure!(ptr == cursor, "{what} block {b}: gap/overlap at {ptr:#x} vs cursor {cursor:#x}");
            cursor += bytes;
        }
        ensure!(cursor == base + t * stride,
            "{what}: union ended at {cursor:#x}, expected exact unsplit end {:#x}", base + t * stride);
        Ok(())
    }

    fn ptr_named(entry: &Value, launch: &RecordedProgramLaunch, name: &str) -> Result<usize> {
        let idx = entry["pointers"].as_array().context("pointers")?.iter()
            .position(|p| p["name"].as_str() == Some(name))
            .with_context(|| format!("{} missing pointer {name}", entry["name"]))?;
        Ok(launch.ptrs[idx])
    }

    /// Explicitly verifies that across all overlapped blocks, every sliced copy-stream push,
    /// every sliced host sum / MoE combine, every sliced program launch (every sliced pointer,
    /// including `page_table` with nonzero `page_stride`, and `rows` scalar), and every sliced
    /// `router_select_softmax` call contiguously partition the exact unsplit `0..t` ranges with
    /// zero gaps, zero overlaps, and zero off-by-one truncations.
    #[allow(clippy::too_many_arguments)]
    fn check_overlapped_step_coverage<'a>(
        engine: &Qwen4Engine<'a>,
        work: &[Workspace<'a>; 2],
        peers: [RankDevice; 2],
        entries: &[Value],
        launches: &[RecordedProgramLaunch],
        peer_ops: &[PeerOperation],
        sums: &[host_kernels::Sum],
        router_ops: &[RouterSelectOp],
        t: usize,
        blocks: &[std::ops::Range<usize>],
        kv_format: cuteafd_core::GqaRowServingLayout,
        long: bool,
        hooked: bool,
        has_ple: bool,
        page_stride: usize,
    ) -> Result<()> {
        let split = engine.head_split()?;
        let h = engine.cfg.hidden;
        let half = engine.half.as_ref().context("half geometry")?;
        let attn_stride = half.heads * engine.cfg.head_dim * 2;
        let block_row_bytes = engine.block_row_bytes();
        let wire_stride = h + h / 32;
        let moe_row_bytes = h * split.moe_combine().exchange.element_bytes();
        let copy = [0, 1].map(|r| split.exchange.copy_stream(r).expect("copy stream") as usize);

        // 1. Copy-stream slice pushes: exact src/dst pointer and byte-length partitions for GDN,
        //    Full Attention, and MoE across every layer and rank.
        let mut copy_pushes = peer_ops.iter().filter(|op| (op.stream == copy[0] || op.stream == copy[1]) && op.bytes > 0);
        for layer in 0..LAYERS {
            let finish = layer + 1 == LAYERS || (has_ple && layer + 1 == 1) || hooked;
            for rank in 0..2 {
                let src_base = engine.attention_out(&work[rank], engine.half_layer(rank, layer))? as usize;
                let dst_base = split.exchange.recv(1 - rank, slot(layer, Phase::Attention))? as usize;
                let mut src_slices = Vec::with_capacity(blocks.len());
                let mut dst_slices = Vec::with_capacity(blocks.len());
                for _ in blocks {
                    let op = copy_pushes.next().with_context(|| format!("missing L{layer} rank {rank} attention copy push"))?;
                    ensure!(op.stream == copy[rank], "L{layer} rank {rank} attention push on wrong stream");
                    src_slices.push((op.src, op.bytes));
                    dst_slices.push((op.dst, op.bytes));
                }
                assert_exact_partition(&format!("L{layer} rank {rank} attn push src"), src_base, h * 4, t, blocks, &src_slices)?;
                assert_exact_partition(&format!("L{layer} rank {rank} attn push dst"), dst_base, h * 4, t, blocks, &dst_slices)?;
            }
            for rank in 0..2 {
                if rank == 0 && finish { continue; }
                let src_base = engine.moe_payload(split, &work[rank])?.0 as usize;
                let dst_base = split.exchange.recv(1 - rank, slot(layer, Phase::Moe))? as usize;
                let mut src_slices = Vec::with_capacity(blocks.len());
                let mut dst_slices = Vec::with_capacity(blocks.len());
                for _ in blocks {
                    let op = copy_pushes.next().with_context(|| format!("missing L{layer} rank {rank} MoE copy push"))?;
                    ensure!(op.stream == copy[rank], "L{layer} rank {rank} MoE push on wrong stream");
                    src_slices.push((op.src, op.bytes));
                    dst_slices.push((op.dst, op.bytes));
                }
                assert_exact_partition(&format!("L{layer} rank {rank} MoE push src"), src_base, moe_row_bytes, t, blocks, &src_slices)?;
                assert_exact_partition(&format!("L{layer} rank {rank} MoE push dst"), dst_base, moe_row_bytes, t, blocks, &dst_slices)?;
            }
        }
        ensure!(copy_pushes.next().is_none(), "unexpected extra copy-stream push");

        // 2. Host sums (`heads_add_range`) and MoE local combines (`add` + BF16 `partial`).
        let mut sum_iter = sums.iter();
        let check_heads_add = |sum_iter: &mut std::slice::Iter<'_, host_kernels::Sum>,
                               rank: usize, own_base: usize, recv_base: usize,
                               in_row_bytes: usize, label: &str| -> Result<()> {
            let (first_base, second_base) = if rank == 0 { (own_base, recv_base) } else { (recv_base, own_base) };
            let out_base = work[rank].live(&work[rank].delta, h * 2) as usize;
            let (mut in0, mut in1, mut out) = (Vec::with_capacity(blocks.len()), Vec::with_capacity(blocks.len()), Vec::with_capacity(blocks.len()));
            for _ in blocks {
                let s = sum_iter.next().with_context(|| format!("missing sum for {label}"))?;
                ensure!(s.stream == peers[rank].stream as usize, "{label}: sum on wrong stream");
                in0.push(s.inputs[0]);
                in1.push(s.inputs[1]);
                out.push(s.output);
            }
            assert_exact_partition(&format!("{label} first"), first_base, in_row_bytes, t, blocks, &in0)?;
            assert_exact_partition(&format!("{label} second"), second_base, in_row_bytes, t, blocks, &in1)?;
            assert_exact_partition(&format!("{label} delta"), out_base, h * 2, t, blocks, &out)?;
            Ok(())
        };
        let mut sent_streams = true;
        for layer in 0..LAYERS {
            let entered = sent_streams;
            if !entered {
                for rank in 0..2 {
                    let own = engine.moe_payload(split, &work[rank])?.0 as usize;
                    let recv = split.exchange.recv(rank, slot(layer - 1, Phase::Moe))? as usize;
                    check_heads_add(&mut sum_iter, rank, own, recv, moe_row_bytes,
                        &format!("L{layer} rank {rank} fused-entry MoE sum"))?;
                }
            }
            let finish = layer + 1 == LAYERS || (has_ple && layer + 1 == 1) || hooked;
            for rank in 0..2 {
                let attn_own = engine.attention_out(&work[rank], engine.half_layer(rank, layer))? as usize;
                let attn_recv = split.exchange.recv(rank, slot(layer, Phase::Attention))? as usize;
                check_heads_add(&mut sum_iter, rank, attn_own, attn_recv, h * 4,
                    &format!("L{layer} rank {rank} attention sum"))?;

                let shared_base = work[rank].live(&work[rank].shared, h * 4) as usize;
                let sum_base = work[rank].live(&work[rank].partials()?.sum, h * 4) as usize;
                let payload_base = engine.moe_payload(split, &work[rank])?.0 as usize;
                let is_bf16 = split.moe_combine().exchange == ExchangeDtype::Bf16;
                if rank == 0 && finish {
                    let add = sum_iter.next().with_context(|| format!("L{layer} rank 0 unsplit MoE add"))?;
                    ensure!(add.stream == peers[0].stream as usize);
                    ensure!(add.inputs[0].1 == t * h * 4 && add.inputs[1] == (shared_base, t * h * 4)
                        && add.output == (sum_base, t * h * 4), "L{layer} rank 0 unsplit MoE add mismatch");
                    if is_bf16 {
                        let narrow = sum_iter.next().with_context(|| format!("L{layer} rank 0 unsplit MoE narrow"))?;
                        ensure!(narrow.stream == peers[0].stream as usize);
                        ensure!(narrow.inputs[0] == (sum_base, t * h * 4) && narrow.output == (payload_base, t * h * 2),
                            "L{layer} rank 0 unsplit MoE narrow mismatch");
                    }
                } else {
                    let (mut routed_s, mut shared_s, mut sum_s) = (Vec::new(), Vec::new(), Vec::new());
                    let (mut narrow_in, mut narrow_out) = (Vec::new(), Vec::new());
                    for _ in blocks {
                        let add = sum_iter.next().with_context(|| format!("L{layer} rank {rank} blocked MoE add"))?;
                        ensure!(add.stream == peers[rank].stream as usize);
                        routed_s.push(add.inputs[0]);
                        shared_s.push(add.inputs[1]);
                        sum_s.push(add.output);
                        if is_bf16 {
                            let narrow = sum_iter.next().with_context(|| format!("L{layer} rank {rank} blocked MoE narrow"))?;
                            ensure!(narrow.stream == peers[rank].stream as usize);
                            narrow_in.push(narrow.inputs[0]);
                            narrow_out.push(narrow.output);
                        }
                    }
                    let routed_base = routed_s[0].0;
                    assert_exact_partition(&format!("L{layer} rank {rank} MoE routed"), routed_base, h * 4, t, blocks, &routed_s)?;
                    assert_exact_partition(&format!("L{layer} rank {rank} MoE shared"), shared_base, h * 4, t, blocks, &shared_s)?;
                    assert_exact_partition(&format!("L{layer} rank {rank} MoE sum"), sum_base, h * 4, t, blocks, &sum_s)?;
                    if is_bf16 {
                        assert_exact_partition(&format!("L{layer} rank {rank} MoE narrow in"), sum_base, h * 4, t, blocks, &narrow_in)?;
                        assert_exact_partition(&format!("L{layer} rank {rank} MoE narrow out"), payload_base, h * 2, t, blocks, &narrow_out)?;
                    }
                }
            }
            if finish {
                let moe_own = engine.moe_payload(split, &work[0])?.0 as usize;
                let moe_recv = split.exchange.recv(0, slot(layer, Phase::Moe))? as usize;
                check_heads_add(&mut sum_iter, 0, moe_own, moe_recv, moe_row_bytes,
                    &format!("L{layer} rank 0 finish MoE sum"))?;
            }
            sent_streams = finish;
        }
        ensure!(sum_iter.next().is_none(), "unexpected extra host sum");

        // 3. Sliced `router_select_softmax` calls (`logits`, `ids`, `routing`, `rows`).
        let mut router_iter = router_ops.iter();
        for layer in 0..LAYERS {
            for rank in 0..2 {
                let w = &work[rank];
                let (mut logits_s, mut ids_s, mut weights_s) = (Vec::new(), Vec::new(), Vec::new());
                for _ in blocks {
                    let op = router_iter.next().with_context(|| format!("missing L{layer} rank {rank} router_select_softmax"))?;
                    ensure!(op.device == rank as i32 && op.stream == peers[rank].stream as usize
                        && op.experts == engine.cfg.experts as i32 && op.topk == engine.cfg.topk as i32,
                        "L{layer} rank {rank} router_select_softmax metadata mismatch: {op:?}");
                    let rows = usize::try_from(op.rows)?;
                    logits_s.push((op.logits, rows * engine.cfg.experts * 4));
                    ids_s.push((op.ids, rows * engine.cfg.topk * 4));
                    weights_s.push((op.routing, rows * engine.cfg.topk * 4));
                }
                assert_exact_partition(&format!("L{layer} rank {rank} router logits"), w.router_logits.buffer.ptr as usize, engine.cfg.experts * 4, t, blocks, &logits_s)?;
                assert_exact_partition(&format!("L{layer} rank {rank} router ids"), w.route_ids.buffer.ptr as usize, engine.cfg.topk * 4, t, blocks, &ids_s)?;
                assert_exact_partition(&format!("L{layer} rank {rank} router weights"), w.route_weights.buffer.ptr as usize, engine.cfg.topk * 4, t, blocks, &weights_s)?;
            }
        }
        ensure!(router_iter.next().is_none(), "unexpected extra router_select_softmax op");

        // 4. Sliced program launches: every sliced pointer (including `page_table` with nonzero
        //    `page_stride`) and `rows` scalar across every GPU, layer, and block.
        fn next_named<'e, 'l>(
            gpu: usize,
            entries: &'e [Value],
            it: &mut dyn Iterator<Item = &'l RecordedProgramLaunch>,
            expected: &str,
        ) -> Result<(&'e Value, &'l RecordedProgramLaunch)> {
            let launch = it.next().with_context(|| format!("GPU {gpu}: missing launch {expected}"))?;
            let entry = &entries[launch.index as usize];
            let name = entry["name"].as_str().context("name")?;
            ensure!(name == expected, "GPU {gpu}: expected {expected}, got {name}");
            Ok((entry, launch))
        }
        let kv = kv_format.program_suffix();
        let gqa_name = format!("qwen42_sparse_gqa{kv}_m4096");
        for gpu in 0..2 {
            let w = &work[gpu];
            let mut gpu_launches = launches.iter().filter(|l| l.device == gpu as i32);
            let check_post_pre_blocks = |it: &mut dyn Iterator<Item = &RecordedProgramLaunch>, cur: usize, label: &str| -> Result<()> {
                let (mut x_s, mut res_s, mut inj_s, mut out_s, mut y_s) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for _ in blocks {
                    let (entry, launch) = next_named(gpu, entries, it, "qwen4_hc_post_pre")?;
                    let rows = launch.scalars[0] as usize;
                    x_s.push((ptr_named(entry, launch, "x")?, rows * h * 2));
                    res_s.push((ptr_named(entry, launch, "residual")?, rows * HC * h * 2));
                    inj_s.push((ptr_named(entry, launch, "inject")?, rows * HC * 2));
                    out_s.push((ptr_named(entry, launch, "residual_out")?, rows * HC * h * 2));
                    y_s.push((ptr_named(entry, launch, "y")?, rows * h * 2));
                    ensure!(ptr_named(entry, launch, "scratch")? == w.scratch.buffer.ptr as usize);
                }
                assert_exact_partition(&format!("{label} x"), w.live(&w.delta, h * 2) as usize, h * 2, t, blocks, &x_s)?;
                assert_exact_partition(&format!("{label} residual"), w.live(&w.streams[cur], HC * h * 2) as usize, HC * h * 2, t, blocks, &res_s)?;
                assert_exact_partition(&format!("{label} inject"), w.live(&w.inject, HC * 2) as usize, HC * 2, t, blocks, &inj_s)?;
                assert_exact_partition(&format!("{label} residual_out"), w.live(&w.streams[cur ^ 1], HC * h * 2) as usize, HC * h * 2, t, blocks, &out_s)?;
                assert_exact_partition(&format!("{label} y"), w.live(&w.x, h * 2) as usize, h * 2, t, blocks, &y_s)?;
                Ok(())
            };
            let (mut cur, mut sent_streams) = (0usize, true);
            for layer in 0..LAYERS {
                let entered = sent_streams;
                if entered {
                    let (_, launch) = next_named(gpu, entries, &mut gpu_launches, "qwen4_hc_pre")?;
                    ensure!(launch.scalars[0] as usize == t);
                } else {
                    check_post_pre_blocks(&mut gpu_launches, cur, &format!("GPU {gpu} L{layer} attn post_pre"))?;
                }
                if layer == 3 {
                    let (_, l) = next_named(gpu, entries, &mut gpu_launches, "qwen42_attn_projection_m4096")?;
                    ensure!(l.scalars[0] as usize == t);
                    let (_, l) = next_named(gpu, entries, &mut gpu_launches, &format!("qwen42_attn_post_c{kv}"))?;
                    ensure!(l.scalars[0] as usize == t);
                    if long {
                        let _ = next_named(gpu, entries, &mut gpu_launches, "qwen4_index_topk_m4096")?;
                    }
                    let (mut exp_pos, mut exp_blk, mut exp_idx, mut exp_len) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                    let (mut gqa_q, mut gqa_pos, mut gqa_pt, mut gqa_idx, mut gqa_out) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                    let (mut o_attn, mut o_gate, mut o_out) = (Vec::new(), Vec::new(), Vec::new());
                    let attn_out_base = engine.attention_out(w, engine.half_layer(gpu, layer))? as usize;
                    for _ in blocks {
                        let (e, l) = next_named(gpu, entries, &mut gpu_launches, "qwen4_index_expand")?;
                        let rows = l.scalars[0] as usize;
                        exp_pos.push((ptr_named(e, l, "positions")?, rows * 8));
                        exp_blk.push((ptr_named(e, l, "blocks")?, rows * block_row_bytes));
                        exp_idx.push((ptr_named(e, l, "indices")?, rows * SPARSE_TOPK * 4));
                        exp_len.push((ptr_named(e, l, "lengths")?, rows * 4));

                        let (e, l) = next_named(gpu, entries, &mut gpu_launches, &gqa_name)?;
                        let rows = l.scalars[0] as usize;
                        ensure!(l.scalars[2] as usize == page_stride, "GPU {gpu} sparse_gqa table_stride mismatch");
                        gqa_q.push((ptr_named(e, l, "query")?, rows * attn_stride));
                        gqa_pos.push((ptr_named(e, l, "positions")?, rows * 8));
                        gqa_pt.push((ptr_named(e, l, "page_table")?, rows * page_stride * size_of::<i32>()));
                        gqa_idx.push((ptr_named(e, l, "indices")?, rows * SPARSE_TOPK * 4));
                        gqa_out.push((ptr_named(e, l, "out")?, rows * attn_stride));
                        ensure!(ptr_named(e, l, "scratch")? == w.scratch.buffer.ptr as usize);

                        let (e, l) = next_named(gpu, entries, &mut gpu_launches, "qwen42_attn_o_m4096")?;
                        let rows = l.scalars[0] as usize;
                        o_attn.push((ptr_named(e, l, "attn")?, rows * attn_stride));
                        o_gate.push((ptr_named(e, l, "gate")?, rows * attn_stride));
                        o_out.push((ptr_named(e, l, "out")?, rows * h * 4));
                        ensure!(ptr_named(e, l, "scratch")? == w.scratch.buffer.ptr as usize);
                    }
                    let pos_base = w.row_table(&w.positions, 8) as usize;
                    assert_exact_partition(&format!("GPU {gpu} index_expand positions"), pos_base, 8, t, blocks, &exp_pos)?;
                    assert_exact_partition(&format!("GPU {gpu} index_expand blocks"), w.blocks.buffer.ptr as usize, block_row_bytes, t, blocks, &exp_blk)?;
                    assert_exact_partition(&format!("GPU {gpu} index_expand indices"), w.indices.buffer.ptr as usize, SPARSE_TOPK * 4, t, blocks, &exp_idx)?;
                    assert_exact_partition(&format!("GPU {gpu} index_expand lengths"), w.lengths.buffer.ptr as usize, 4, t, blocks, &exp_len)?;
                    assert_exact_partition(&format!("GPU {gpu} sparse_gqa query"), w.query.buffer.ptr as usize, attn_stride, t, blocks, &gqa_q)?;
                    assert_exact_partition(&format!("GPU {gpu} sparse_gqa positions"), pos_base, 8, t, blocks, &gqa_pos)?;
                    assert_exact_partition(&format!("GPU {gpu} sparse_gqa page_table"), w.page_table.buffer.ptr as usize, page_stride * size_of::<i32>(), t, blocks, &gqa_pt)?;
                    assert_exact_partition(&format!("GPU {gpu} sparse_gqa indices"), w.indices.buffer.ptr as usize, SPARSE_TOPK * 4, t, blocks, &gqa_idx)?;
                    assert_exact_partition(&format!("GPU {gpu} sparse_gqa out"), w.attn.buffer.ptr as usize, attn_stride, t, blocks, &gqa_out)?;
                    assert_exact_partition(&format!("GPU {gpu} attn_o attn"), w.attn.buffer.ptr as usize, attn_stride, t, blocks, &o_attn)?;
                    assert_exact_partition(&format!("GPU {gpu} attn_o gate"), w.gate.buffer.ptr as usize, attn_stride, t, blocks, &o_gate)?;
                    assert_exact_partition(&format!("GPU {gpu} attn_o out"), attn_out_base, h * 4, t, blocks, &o_out)?;
                } else {
                    let (_, l) = next_named(gpu, entries, &mut gpu_launches, "qwen42_gdn_m4096")?;
                    ensure!(l.scalars[0] as usize == t);
                }
                if !entered { cur ^= 1; }
                let finish = layer + 1 == LAYERS || (has_ple && layer + 1 == 1) || hooked;

                // FFN per block: post_pre + router_scores + shared + expert_input_quant.
                let (mut pp_x, mut pp_res, mut pp_inj, mut pp_out, mut pp_y) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                let (mut r_x, mut r_log) = (Vec::new(), Vec::new());
                let (mut sh_x, mut sh_out) = (Vec::new(), Vec::new());
                let (mut q_src, mut q_val, mut q_sc, mut q_mma) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for _ in blocks {
                    let (e, l) = next_named(gpu, entries, &mut gpu_launches, "qwen4_hc_post_pre")?;
                    let rows = l.scalars[0] as usize;
                    pp_x.push((ptr_named(e, l, "x")?, rows * h * 2));
                    pp_res.push((ptr_named(e, l, "residual")?, rows * HC * h * 2));
                    pp_inj.push((ptr_named(e, l, "inject")?, rows * HC * 2));
                    pp_out.push((ptr_named(e, l, "residual_out")?, rows * HC * h * 2));
                    pp_y.push((ptr_named(e, l, "y")?, rows * h * 2));
                    ensure!(ptr_named(e, l, "scratch")? == w.scratch.buffer.ptr as usize);

                    let (e, l) = next_named(gpu, entries, &mut gpu_launches, "qwen4_router_scores")?;
                    let rows = l.scalars[0] as usize;
                    r_x.push((ptr_named(e, l, "x")?, rows * h * 2));
                    r_log.push((ptr_named(e, l, "logits")?, rows * engine.cfg.experts * 4));

                    let (e, l) = next_named(gpu, entries, &mut gpu_launches, "qwen42_shared")?;
                    let rows = l.scalars[0] as usize;
                    sh_x.push((ptr_named(e, l, "x")?, rows * h * 2));
                    sh_out.push((ptr_named(e, l, "out")?, rows * h * 4));
                    ensure!(ptr_named(e, l, "scratch")? == w.scratch.buffer.ptr as usize);

                    let (e, l) = next_named(gpu, entries, &mut gpu_launches, "qwen4_expert_input_quant")?;
                    let rows = l.scalars[0] as usize;
                    let val_ptr = ptr_named(e, l, "values_ptr")?;
                    let sc_ptr = ptr_named(e, l, "scale_rows_ptr")?;
                    ensure!(sc_ptr == val_ptr + h, "GPU {gpu} L{layer} quant scale_rows_ptr mismatch");
                    q_src.push((ptr_named(e, l, "source_ptr")?, rows * h * 2));
                    q_val.push((val_ptr, rows * wire_stride));
                    q_sc.push((sc_ptr - h, rows * wire_stride));
                    q_mma.push((ptr_named(e, l, "scale_mma_ptr")?, rows * h * 2));
                }
                let x_base = w.live(&w.x, h * 2) as usize;
                let delta_base = w.live(&w.delta, h * 2) as usize;
                assert_exact_partition(&format!("GPU {gpu} L{layer} ffn post_pre x"), delta_base, h * 2, t, blocks, &pp_x)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} ffn post_pre residual"), w.live(&w.streams[cur], HC * h * 2) as usize, HC * h * 2, t, blocks, &pp_res)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} ffn post_pre inject"), w.live(&w.inject, HC * 2) as usize, HC * 2, t, blocks, &pp_inj)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} ffn post_pre residual_out"), w.live(&w.streams[cur ^ 1], HC * h * 2) as usize, HC * h * 2, t, blocks, &pp_out)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} ffn post_pre y"), x_base, h * 2, t, blocks, &pp_y)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} router_scores x"), x_base, h * 2, t, blocks, &r_x)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} router_scores logits"), w.router_logits.buffer.ptr as usize, engine.cfg.experts * 4, t, blocks, &r_log)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} shared x"), x_base, h * 2, t, blocks, &sh_x)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} shared out"), w.live(&w.shared, h * 4) as usize, h * 4, t, blocks, &sh_out)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} quant source_ptr"), x_base, h * 2, t, blocks, &q_src)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} quant values_ptr"), w.wire.buffer.ptr as usize, wire_stride, t, blocks, &q_val)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} quant scale_rows_ptr"), w.wire.buffer.ptr as usize, wire_stride, t, blocks, &q_sc)?;
                assert_exact_partition(&format!("GPU {gpu} L{layer} quant scale_mma_ptr"), delta_base, h * 2, t, blocks, &q_mma)?;

                cur ^= 1;
                sent_streams = finish;
                if finish {
                    if gpu == 0 {
                        let (mut p_x, mut p_res, mut p_inj, mut p_out) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                        for _ in blocks {
                            let (e, l) = next_named(gpu, entries, &mut gpu_launches, "qwen4_hc_post")?;
                            let rows = l.scalars[0] as usize;
                            p_x.push((ptr_named(e, l, "x")?, rows * h * 2));
                            p_res.push((ptr_named(e, l, "residual")?, rows * HC * h * 2));
                            p_inj.push((ptr_named(e, l, "inject")?, rows * HC * 2));
                            p_out.push((ptr_named(e, l, "out")?, rows * HC * h * 2));
                        }
                        assert_exact_partition(&format!("GPU 0 L{layer} hc_post x"), delta_base, h * 2, t, blocks, &p_x)?;
                        assert_exact_partition(&format!("GPU 0 L{layer} hc_post residual"), w.live(&w.streams[cur], HC * h * 2) as usize, HC * h * 2, t, blocks, &p_res)?;
                        assert_exact_partition(&format!("GPU 0 L{layer} hc_post inject"), w.live(&w.inject, HC * 2) as usize, HC * 2, t, blocks, &p_inj)?;
                        assert_exact_partition(&format!("GPU 0 L{layer} hc_post out"), w.live(&w.streams[cur ^ 1], HC * h * 2) as usize, HC * h * 2, t, blocks, &p_out)?;
                        if has_ple && layer == 0 {
                            let (_, l) = next_named(gpu, entries, &mut gpu_launches, "qwen4_ple_fp8")?;
                            ensure!(l.scalars[0] as usize == t);
                        }
                    }
                    cur ^= 1;
                }
            }
            ensure!(gpu_launches.next().is_none(), "GPU {gpu}: unexpected extra program launch");
        }
        Ok(())
    }

    /// The engine's own step. Each call ends with both streams drained, which fails on a wait without its push,
    /// and with as many waits as pushes.
    #[test]
    fn every_step_drains_both_gpus_and_launches_each_half_on_its_own_planes() -> Result<()> {
        const PAGES: usize = PREFILL * 4 + 16;
        for (kv_format, link, has_ple) in [(cuteafd_core::GqaRowServingLayout::Fp8, ExchangeDtype::Bf16, true),
            (cuteafd_core::GqaRowServingLayout::Bf16, ExchangeDtype::F32, false)] {
            on_fixture(kv_format, Some(link), false, has_ple, PAGES, SLOTS, |fixture, library, engine, peers, manifest|
                check_steps(fixture, library, engine, peers, manifest, kv_format, link, has_ple))?;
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
        kv_format: cuteafd_core::GqaRowServingLayout, link: ExchangeDtype, has_ple: bool) -> Result<()> {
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

        // Fill `index_topk` output to test split block picking; partials are seeded with non-constant
        // per-row/per-column values directly in each step's workspace buffers.
        for (index, entry) in entries.iter().enumerate() {
            let name = entry["name"].as_str().context("name")?;
            if !name.contains("index_topk") { continue; }
            let out = entry["pointers"].as_array().context("pointers")?.iter().position(|pointer| pointer["role"] == "out").context("output")?;
            fixture.fill_on_launch(library, index, out, 512)?;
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
            let page_stride = if decode { 16 } else { 4 };
            let tables = StepTables { decode, spec, long, page_width: 16, page_stride, pool_stride: usize::from(decode) * 4, ..Default::default() };
            seed_partials(&engine, library, &work, t, cfg.hidden)?;
            if !again {
                poison_recv_slots(&engine, library)?;
            } else {
                poison_delta(&engine, library, &work, t, cfg.hidden)?;
            }
            if let Some(ple) = &engine.ple {
                let rows = StepTables { ple_ids: vec![0; t * cfg.ple_rows()], ..Default::default() };
                *engine.ple_pending.borrow_mut() = Some(ple.mapped().begin(Arc::new(rows), decode)?);
            }
            let (events, router_before, mut seen) = (fixture.events()?.len(), fixture.router_select_ops(library)?.len(), Vec::new());
            fixture.record_program_launches(library)?;
            let mut hook = |layer: usize, bytes: &[u8]| { seen.push((layer, bytes.len())); Ok(()) };
            let replace = |layer: usize| Ok((layer == 1).then(|| vec![0u8; t * HC * cfg.hidden * 2]));
            let step = engine.heads_layers([&work[0], &work[1]], &tables, t, 0, false, false, if hooked { Some(&mut hook) } else { None },
                if hooked { Some(&replace) } else { None }, None, None).and_then(|_| engine.drain_state());
            if let Err(error) = step {
                // Undelivered copies still point into these planes.
                std::mem::forget((work, engine));
                return Err(error.context(format!("{t} rows")));
            }
            if hooked { assert_eq!(seen, (0..LAYERS).map(|layer| (layer, t * HC * cfg.hidden * 2)).collect::<Vec<_>>()); }
            let trace = &fixture.events()?[events..];
            assert_eq!(trace.matches('p').count(), trace.matches('w').count(), "a push without a wait");
            let step_blocks = if decode { None } else { overlap_blocks(t) };
            if !again {
                verify_recv_slots(&engine, library, link, t, cfg.hidden, hooked)?;
            } else {
                verify_delta_sums(&engine, &work, link, t, cfg.hidden)?;
            }

            let launches = fixture.program_launches(library)?;
            let router_ops = &fixture.router_select_ops(library)?[router_before..];
            let added = recorded.borrow_mut().add(&launches)?.to_vec();
            let used_copy_stream = added.iter().any(|s| matches!(s,
                Step::Signal { stream: order::COPY_STREAM, .. } | Step::Record { .. } | Step::WaitEvent { .. }));
            assert_eq!(used_copy_stream, step_blocks.is_some(),
                "copy stream must run iff overlapped prefill (decode={decode}, t={t})");
            if let Some(blocks) = &step_blocks {
                let rec = recorded.borrow();
                check_overlapped_step_coverage(&engine, &work, peers, entries, &launches,
                    &rec.last_peer_ops, &rec.last_sums, router_ops, t, blocks, kv_format,
                    long, hooked, has_ple, page_stride)?;
            }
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
    /// short and long contexts, nonzero prefill page stride, BF16 and FP32 links): verifies exact
    /// unsplit-range partition coverage of every sliced push, sum, router select, and kernel launch
    /// pointer, every row/column of received partials and summed deltas against non-constant data,
    /// planner/ledger invariance, and 4-stream reuse safety.
    #[test]
    fn overlapped_prefill_runs_multi_block_widths_with_clean_four_stream_reuse() -> Result<()> {
        const CAP: usize = 2048;
        const PAGE_STRIDE: usize = 4;
        const PAGES: usize = CAP * PAGE_STRIDE + 16;
        for (kv_format, link, has_ple) in [
            (cuteafd_core::GqaRowServingLayout::Fp8, ExchangeDtype::Bf16, true),
            (cuteafd_core::GqaRowServingLayout::Bf16, ExchangeDtype::F32, false),
        ] {
            on_fixture_with_prefill(kv_format, Some(link), false, has_ple, CAP, PAGES, SLOTS, |fixture, library, engine, peers, manifest| {
                let cfg = engine.cfg.clone();
                let entries = manifest["programs"].as_array().context("programs")?;
                fixture.trace_program_launches(library)?;
                host_kernels::trace_sums(Some(Fixture::event_emitter(library)?));
                let mut recorded = Recorded::new(fixture, library, entries, peers, &engine)?;
                let work = [0, 1].map(|rank| engine.on_owner(rank, || engine.workspace(CAP, false, 1)).unwrap());
                for (t, long) in [(512, false), (700, true), (1023, true), (1024, false), (1025, true), (2048, true)] {
                    let blocks = overlap_blocks(t).context("expected overlapped prefill blocks")?;
                    for again in [false, true] {
                        let tables = StepTables { decode: false, spec: false, long, page_width: 16, page_stride: PAGE_STRIDE, ..Default::default() };
                        seed_partials(&engine, library, &work, t, cfg.hidden)?;
                        if !again {
                            poison_recv_slots(&engine, library)?;
                        } else {
                            poison_delta(&engine, library, &work, t, cfg.hidden)?;
                        }
                        if let Some(ple) = &engine.ple {
                            let rows = StepTables { ple_ids: vec![0; t * cfg.ple_rows()], ..Default::default() };
                            *engine.ple_pending.borrow_mut() = Some(ple.mapped().begin(Arc::new(rows), false)?);
                        }
                        let (events, router_before) = (fixture.events()?.len(), fixture.router_select_ops(library)?.len());
                        fixture.record_program_launches(library)?;
                        engine.heads_layers([&work[0], &work[1]], &tables, t, 0, false, false, None, None, None, None)?;
                        engine.drain_state()?;
                        let trace = &fixture.events()?[events..];
                        assert_eq!(trace.matches('p').count(), trace.matches('w').count(), "t={t}");
                        let launches = fixture.program_launches(library)?;
                        let router_ops = &fixture.router_select_ops(library)?[router_before..];
                        let added = recorded.add(&launches)?;
                        assert!(added.iter().any(|s| matches!(s, Step::Signal { stream: order::COPY_STREAM, .. })), "t={t}");
                        for launch in &launches { check_pointers(fixture, library, &entries[launch.index as usize], launch)?; }
                        check_overlapped_step_coverage(&engine, &work, peers, entries, &launches,
                            &recorded.last_peer_ops, &recorded.last_sums, router_ops, t, &blocks,
                            kv_format, long, false, has_ple, PAGE_STRIDE)?;
                        if !again {
                            verify_recv_slots(&engine, library, link, t, cfg.hidden, false)?;
                        } else {
                            verify_delta_sums(&engine, &work, link, t, cfg.hidden)?;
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

    /// Simulates a mid-step error immediately after both ranks enqueue copy-stream partial-sum
    /// pushes in `heads_layers` and verifies the teardown ordering invariant:
    /// `shutdown_submission` -> `drain_state` explicitly drains BOTH rank 0 and rank 1 copy streams
    /// (and main streams) BEFORE any peer or workspace device memory is freed.
    #[test]
    fn failure_after_copy_stream_push_drains_both_copy_streams_before_freeing_memory() -> Result<()> {
        use std::collections::HashSet;
        on_fixture(cuteafd_core::GqaRowServingLayout::Fp8, Some(ExchangeDtype::Bf16), false, true, 64, SLOTS,
            |fixture, library, engine, peers, _| {
                let split = engine.head_split()?;
                let copy0 = split.exchange.copy_stream(0).context("rank 0 copy stream")? as usize;
                let copy1 = split.exchange.copy_stream(1).context("rank 1 copy stream")? as usize;
                let main0 = peers[0].stream as usize;
                let main1 = peers[1].stream as usize;
                let mut watched: HashSet<usize> = split.exchange.allocation_buffers().into_iter().map(|(_, _, b)| b.ptr as usize).collect();

                let tokens = vec![1u32; PREFILL];
                let mut placement = Qwen4Placement::new((0..4).collect(), 0, NgramHistory(vec![1; 2]));
                let watermark: Cell<Option<(usize, usize, usize)>> = Cell::new(None);
                let fail_after_push = |layer: usize| -> Result<Option<Vec<u8>>> {
                    ensure!(layer == 0, "expected injected error right after layer 0 GDN copy-stream pushes");
                    let ops = fixture.peer_operations(library)?;
                    ensure!(ops.iter().any(|op| op.stream == copy0 && op.bytes > 0), "rank 0 copy stream must have a queued push");
                    ensure!(ops.iter().any(|op| op.stream == copy1 && op.bytes > 0), "rank 1 copy stream must have a queued push");
                    watermark.set(Some((
                        fixture.events()?.len(),
                        fixture.peer_syncs(library)?.len(),
                        fixture.device_frees(library)?.len(),
                    )));
                    anyhow::bail!("injected error immediately after copy-stream push")
                };
                let mut no_hook: LayerHook<'_> = None;
                let err = engine.prefill_device_chunk(&mut placement, &tokens, PREFILL, &mut no_hook,
                    Some(&fail_after_push), 1, None).unwrap_err();
                assert!(err.to_string().contains("injected error immediately after copy-stream push"), "{err:#}");
                let (events_at_err, syncs_at_err, frees_at_err) = watermark.get().context("failure hook did not fire")?;

                // Also watch the active workspace partial buffers that were the sources of the copy-stream pushes.
                for rank in 0..2 {
                    if let Some(w) = engine.workspace_slot(rank, false)?.borrow().as_ref() {
                        watched.insert(w.partials()?.sum.buffer.ptr as usize);
                        watched.insert(w.partials()?.payload.buffer.ptr as usize);
                    }
                }

                // Immediately after the error triggered `shutdown_submission` -> `drain_state` (while
                // `engine` and all workspaces are still live): BOTH copy streams and BOTH main
                // streams must already have been explicitly synchronized, with zero watched frees.
                let syncs_during_shutdown = &fixture.peer_syncs(library)?[syncs_at_err..];
                let frees_during_shutdown = &fixture.device_frees(library)?[frees_at_err..];
                assert!(frees_during_shutdown.iter().all(|ptr| !watched.contains(ptr)),
                    "peer/workspace memory was freed during shutdown before drop: {frees_during_shutdown:?}");
                for (name, stream) in [
                    ("rank 0 main", main0),
                    ("rank 1 main", main1),
                    ("rank 0 copy", copy0),
                    ("rank 1 copy", copy1),
                ] {
                    assert!(syncs_during_shutdown.contains(&stream),
                        "shutdown_submission/drain_state did not drain {name} stream ({stream:#x}); synced={syncs_during_shutdown:?}");
                }
                assert!(engine.require_live().is_err(), "engine must be retired after terminal failure");

                // Drop the retired engine and verify every watched peer/workspace allocation is freed
                // strictly AFTER both copy streams were drained.
                drop(engine);
                let events = fixture.events()?;
                let syncs = fixture.peer_syncs(library)?;
                let frees = fixture.device_frees(library)?;
                let (mut sync_iter, mut free_iter) = (syncs[syncs_at_err..].iter().copied(), frees[frees_at_err..].iter().copied());
                let (mut copy0_pos, mut copy1_pos, mut first_free_pos) = (None, None, None);
                for (pos, ch) in events[events_at_err..].chars().enumerate() {
                    match ch {
                        's' => {
                            let stream = sync_iter.next().context("peer sync record for 's' event")?;
                            if stream == copy0 { copy0_pos.get_or_insert(pos); }
                            if stream == copy1 { copy1_pos.get_or_insert(pos); }
                        }
                        'd' => {
                            let ptr = free_iter.next().context("device free record for 'd' event")?;
                            if watched.contains(&ptr) { first_free_pos.get_or_insert(pos); }
                        }
                        _ => {}
                    }
                }
                ensure!(sync_iter.next().is_none() && free_iter.next().is_none(), "event/record count mismatch");
                let c0 = copy0_pos.context("rank 0 copy stream was never drained after error")?;
                let c1 = copy1_pos.context("rank 1 copy stream was never drained after error")?;
                let free = first_free_pos.context("expected peer/workspace memory to be freed on drop")?;
                ensure!(c0 < free, "rank 0 copy stream drained at event {c0} after memory free at {free}");
                ensure!(c1 < free, "rank 1 copy stream drained at event {c1} after memory free at {free}");
                Ok(())
            })
    }

    /// Build a complete Qwen4 MoE head-split manifest (shared `qwen4moe_*` + `_live` twins +
    /// all 22 verified SM120 `qwen4moe2_*` exact & `_live` stems matching SparkInfer `559b3f24194c`,
    /// plus optional `expert_reply_reduce` stub for Spark-hybrid tests).
    pub(in crate::families::qwen4) fn qwen4_moe_head_split_manifest(cfg: &Qwen4Config, include_live: bool, include_reply_reduce: bool) -> Result<Value> {
        use serde_json::json;
        let ptr_meta = |name: &str, op: &str, half: bool| -> Value {
            let h = cfg.hidden;
            let attn = if half { cfg.heads * cfg.head_dim / 2 } else { cfg.heads * cfg.head_dim };
            let (dtype, shape, role) = match name {
                "live_rows_ptr" => ("int32", "[1]".to_owned(), "in"),
                "scratch" => ("uint8", "[scratch]".to_owned(), "scratch"),
                "out" if half && matches!(op, "gdn" | "attn_o" | "shared") => ("float32", format!("[rows,{h}]"), "out"),
                "out" if op == "sparse_gqa" => ("bfloat16", format!("[rows,{attn}]"), "out"),
                "out" if op == "hc_post" => ("bfloat16", format!("[rows,{HC},{h}]"), "out"),
                "out" | "y" => ("bfloat16", format!("[rows,{h}]"), "out"),
                "x" | "a" | "b" => ("bfloat16", format!("[rows,{h}]"), "in"),
                "residual" | "streams" => ("bfloat16", format!("[rows,{HC},{h}]"), if op == "ple_fp8" { "inout" } else { "in" }),
                "residual_out" => ("bfloat16", format!("[rows,{HC},{h}]"), "out"),
                "inject" => ("bfloat16", format!("[rows,{HC}]"), if op == "hc_post_pre" { "inout" } else if op == "hc_pre" { "out" } else { "in" }),
                "normed" => ("bfloat16", format!("[rows,{HC},{h}]"), if op == "add_post_norm" { "out" } else { "in" }),
                "logits" => ("float32", format!("[rows,{}]", cfg.experts), "out"),
                "positions" | "kv_slots" | "pool_slots" => ("int64", "[rows]".to_owned(), "in"),
                "rope_positions" | "block_rope_positions" => ("int32", "[rows,3]".to_owned(), "in"),
                "slots" | "state_slots" | "seq_first" | "hidden_rows" => ("int32", "[rows]".to_owned(), "in"),
                "lengths" => ("int32", "[rows]".to_owned(), "out"),
                "blocks" => ("int32", "[rows,512]".to_owned(), "in"),
                "indices" => ("int32", "[rows,2112]".to_owned(), if op == "index_expand" { "out" } else { "in" }),
                "output_indices" => ("int32", "[rows,512]".to_owned(), "out"),
                "query" => ("bfloat16", format!("[rows,{attn}]"), if op == "attn_post_c" { "out" } else { "in" }),
                "gate" | "attn" => ("bfloat16", format!("[rows,{attn}]"), if op == "attn_post_c" { "out" } else { "in" }),
                "index_q" => ("bfloat16", "[rows,512]".to_owned(), if op == "attn_post_c" { "out" } else { "in" }),
                "kv_cache" | "tails" | "index_cache" | "conv_state" | "state" => ("uint8", "[state]".to_owned(), if op == "sparse_gqa" || op == "index_topk" { "in" } else { "inout" }),
                "replay" => ("uint8", "[replay]".to_owned(), if op.ends_with("commit") { "in" } else { "out" }),
                _ => ("bfloat16", "[param]".to_owned(), "in"),
            };
            json!({"name": name, "dtype": dtype, "shape": shape, "role": role})
        };

        let mut programs = Vec::<Value>::new();
        let mut push_prog = |family: &str, name: &str, op: &str, ptrs: &[&str], scalars: &str, cap: u64, scratch: u64, geom: Value, has_live: bool| {
            let half = family == "qwen4moe2";
            let pointers: Vec<Value> = ptrs.iter().map(|p| ptr_meta(p, op, half)).collect();
            let scalar_arr: Vec<Value> = scalars.chars().enumerate().map(|(i, c)| {
                json!({"name": format!("s{i}"), "type": if c == 'l' { "int64" } else { "int32" }})
            }).collect();
            let scratch_obj = if scratch > 0 { json!({"scratch": scratch}) } else { json!({}) };
            programs.push(json!({
                "name": name, "family": family, "op": op, "geometry": geom,
                "pointers": pointers, "scalars": scalar_arr,
                "scratch_bytes_at_capacity": scratch_obj, "capacity_rows": cap,
            }));
            if include_live && has_live {
                let mut live_ptrs = pointers;
                live_ptrs.push(json!({"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}));
                let mut live_geom = geom;
                live_geom["live_rows"] = json!(true);
                programs.push(json!({
                    "name": format!("{name}_live"), "family": family, "op": format!("{op}_live"),
                    "geometry": live_geom, "pointers": live_ptrs, "scalars": scalar_arr,
                    "scratch_bytes_at_capacity": scratch_obj, "capacity_rows": cap,
                }));
            }
        };

        // 1. Whole shared `qwen4moe_*` entries from the checked-in core fixture (+ live twins for decode ops).
        let core_rows: Vec<Value> = serde_json::from_str(include_str!(
            "../../../../cuteafd-daemon/tests/fixtures/qwen4_moe_core_programs.json"
        ))?;
        let live_whole_ops = [
            "hc_pre", "hc_post_pre", "hc_post", "hc_normed", "ple_fp8", "index_expand",
            "attn_post_c", "attn_post_c_kv_fp8",
            "sparse_gqa_m64", "sparse_gqa_kv_fp8_m64",
            "gdn_m64", "attn_projection_m64", "index_topk_m64", "attn_o_m64",
        ];
        for row in &core_rows {
            let name = row["name"].as_str().unwrap();
            let op = name.strip_prefix("qwen4moe_").unwrap();
            let base_op = op.rsplit_once("_m").map_or(op, |(s, _)| s);
            let base_op = base_op.strip_suffix("_kv_fp8").or_else(|| base_op.strip_suffix("_kv_i8_i4"))
                .or_else(|| base_op.strip_suffix("_kv_i8")).or_else(|| base_op.strip_suffix("_kv_i4"))
                .unwrap_or(base_op);
            let ptrs: Vec<&str> = row["pointers"].as_array().unwrap().iter().map(|v| v.as_str().unwrap()).collect();
            let scalars = row["scalar_kinds"].as_str().unwrap();
            let cap = row["capacity_rows"].as_u64().unwrap();
            let scratch = row["scratch"].get("scratch").and_then(Value::as_u64).unwrap_or(0);
            push_prog("qwen4moe", name, base_op, &ptrs, scalars, cap, scratch, row["geometry"].clone(), live_whole_ops.contains(&op));
        }

        // 2. All 22 verified SM120 `qwen4moe2_*` half-head entries matching SparkInfer `b0d804d24364`.
        push_prog(
            "qwen4moe2", "qwen4moe2_gdn_commit", "gdn_commit",
            &["state", "conv_state", "replay", "tables"], "iii", 64, 0,
            json!({"value_heads": 16, "key_heads": 8, "channels": 4096, "replay_rows": 64, "replay_bytes": 1_318_912}),
            false,
        );
        for (cap, scratch, has_live, ptrs, scalars) in [
            (64u64, 1_839_104u64, true, &["x", "w_in", "conv_w", "a_log", "dt_bias", "norm_w", "w_out", "conv_state", "state", "slots", "seq_first", "out", "replay", "scratch"][..], "ii"),
            (4096, 192_977_920, false, &["x", "w_in", "conv_w", "a_log", "dt_bias", "norm_w", "w_out", "conv_state", "state", "slots", "seq_first", "out", "scratch"][..], "i"),
        ] {
            let decode = cap == 64;
            push_prog(
                "qwen4moe2", &format!("qwen4moe2_gdn_m{cap}"), "gdn", ptrs, scalars, cap, scratch,
                json!({
                    "hidden": 2048, "key_heads": 8, "value_heads": 16, "head_dim": 128,
                    "in_width": 6176, "eps": cfg.rms_norm_eps, "fp8_weights": false, "max_rows": cap,
                    "replay_rows": if decode { json!(64) } else { Value::Null },
                    "replay_bytes": if decode { json!(1_318_912) } else { Value::Null },
                    "chunked_min_rows": if decode { Value::Null } else { json!(64) },
                    "output_dtype": "float32",
                }),
                has_live,
            );
        }
        for (cap, scratch, has_live) in [(64u64, 671_744u64, true), (4096, 42_991_616, false)] {
            push_prog(
                "qwen4moe2", &format!("qwen4moe2_attn_projection_m{cap}"), "attn_projection",
                &["x", "w_in", "scratch"], "i", cap, scratch,
                json!({"hidden": 2048, "in_width": 5248, "fp8_weights": false, "max_rows": cap}),
                has_live,
            );
        }
        for (tag, kv, rec) in [("", "bf16", 1024u64), ("_kv_fp8", "fp8", 528)] {
            push_prog(
                "qwen4moe2", &format!("qwen4moe2_attn_post_c{tag}"), "attn_post_c",
                &["proj", "q_norm", "k_norm", "iq_norm", "ik_norm", "rope_positions", "block_rope_positions", "positions",
                  "kv_slots", "pool_slots", "state_slots", "seq_first", "kv_cache", "tails", "replay", "index_cache",
                  "query", "gate", "index_q"],
                "ii", 4096, 0,
                json!({
                    "hidden": 2048, "heads": 8, "kv_heads": 1, "head_dim": 256, "index_heads": 4,
                    "rope_dim": cfg.rope_dim, "rope_theta": cfg.rope_theta, "mrope_section": [11, 11, 10],
                    "page_rows": 64, "eps": cfg.rms_norm_eps, "max_rows": 4096, "tail_bytes": 784,
                    "kv_format": kv, "record_bytes": rec,
                }),
                true,
            );
            for (cap, scratch, has_live, route) in [(64u64, 2_048u64, true, "decode"), (4096, 32_768, false, "prefill")] {
                push_prog(
                    "qwen4moe2", &format!("qwen4moe2_sparse_gqa{tag}_m{cap}"), "sparse_gqa",
                    &["query", "kv_cache", "positions", "page_table", "indices", "out", "scratch"],
                    "iiii", cap, scratch,
                    json!({
                        "heads": 8, "kv_heads": 1, "head_dim": 256, "width": 2112,
                        "softmax_scale": (256.0f64).sqrt().recip(),
                        "max_rows": cap, "route": route, "kv_format": kv, "record_bytes": rec,
                        "reduction": "direct",
                    }),
                    has_live,
                );
            }
        }
        for (cap, scratch, has_live) in [(64u64, 262_144u64, true), (4096, 16_777_216, false)] {
            push_prog(
                "qwen4moe2", &format!("qwen4moe2_attn_o_m{cap}"), "attn_o",
                &["attn", "gate", "w_o", "out", "scratch"], "i", cap, scratch,
                json!({"hidden": 2048, "width": 2048, "fp8_weights": false, "max_rows": cap, "output_dtype": "float32"}),
                has_live,
            );
        }
        push_prog(
            "qwen4moe2", "qwen4moe2_shared", "shared",
            &["x", "w_gate_up", "w_down", "out", "scratch"], "i", 4096, 6_299_648,
            json!({"hidden": 2048, "inter": 256, "rows": 513, "output_dtype": "float32"}),
            true,
        );
        if include_reply_reduce {
            let mut entry = crate::shared::spark_waves::test_support::reply_reduce_manifest_entry(PREFILL);
            let row_shape = format!("[rows,{}]", cfg.hidden);
            for ptr in entry["pointers"].as_array_mut().unwrap() {
                let name = ptr["name"].as_str().unwrap().to_owned();
                let (dtype, shape, role) = match name.as_str() {
                    "out" => ("bfloat16", row_shape.clone(), "out"),
                    "mode" => ("int32", "[1]".to_owned(), "in"),
                    _ => ("bfloat16", row_shape.clone(), "in"),
                };
                ptr["dtype"] = json!(dtype);
                ptr["shape"] = json!(shape);
                ptr["role"] = json!(role);
            }
            programs.push(entry);
        }
        Ok(json!({
            "schema": 1,
            "capability": [12, 0],
            "capacities": {"decode_rows": 64, "prefill_rows": 4096, "max_context": 1_048_576},
            "programs": programs,
        }))
    }

    pub(in crate::families::qwen4) fn qwen4_moe_test_config() -> Result<Qwen4Config> {
        let mut hf: Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"
        ))?;
        hf["text_config"]["num_hidden_layers"] = serde_json::json!(LAYERS);
        hf["text_config"]["layer_types"] = serde_json::json!(["linear_attention", "linear_attention", "linear_attention", "full_attention"]);
        hf["text_config"]["vocab_size"] = serde_json::json!(2048);
        Qwen4Config::from_moe_hf(&hf)
    }

    /// Routed BF16 half-expert stand-in for Qwen4 MoE tests (`PartialDtype::Bf16`, `uses_fp8_input == false`).
    struct MoeBf16Routed<'a> { rank: u8, layers: Vec<usize>, output: Allocation<'a> }
    impl RtxExpertLayer for MoeBf16Routed<'_> {
        fn shard(&self) -> RtxShard { RtxShard::Tp2 { rank: self.rank } }
        fn partial(&self) -> PartialDtype { PartialDtype::Bf16 }
        fn uses_fp8_input(&self) -> bool { false }
        fn layers(&self) -> &[usize] { &self.layers }
        fn device(&self) -> i32 { self.output.device.id }
        fn workspace_bytes(&self) -> usize { self.output.buffer.bytes }
        fn output(&self) -> *mut c_void { self.output.buffer.ptr }
        unsafe fn enqueue(&mut self, _: usize, _: usize, input: ExpertInput, _: Routes, _: *mut c_void, _: &mut dyn FnMut()) -> Result<()> {
            ensure!(matches!(input, ExpertInput::Bf16(_)), "Qwen4 MoE FP8 routed experts read BF16 rows");
            Ok(())
        }
    }

    // Serialize MoE fixtures with one another. Flash Next fixtures also use
    // devices 0/1 with a different reserve, so give MoE banks a separate namespace.
    static MOE_HEADS_GRAPHS: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// End-to-end Qwen4 MoE (`Qwen4Architecture::Moe`) `ATTENTION_PLACEMENT=heads` CPU fixture:
    /// - validates `HeadSplit::sparks_only` (zero route-exchange allocations);
    /// - validates `PartialDtype::Bf16` routed + `SharedHalf::F32` shared combine across both
    ///   prefill (including overlapped blocks) and decode steps with `order::check_reuse`;
    /// - validates `DECODE_GRAPH_BUCKETS=on` (`configure_buckets`);
    /// - validates `Qwen4Prefix` head-split snapshot/restore identity.
    #[test]
    fn qwen4_moe_head_split_runs_bf16_routed_f32_shared_live_and_sparks_only() -> Result<()> {
        use crate::families::qwen4::prefix::Qwen4Prefix;
        let _graphs = MOE_HEADS_GRAPHS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

        let cfg = qwen4_moe_test_config()?;
        assert_eq!(cfg.architecture, Qwen4Architecture::Moe);
        assert_eq!(cfg.ple_layers, [1]);

        let manifest = qwen4_moe_head_split_manifest(&cfg, true, false)?;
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

        // 1. Sparks-only (`onboard == 0`) allocates ONLY the partial exchange, zero route buffers, zero copy streams.
        let sparks_only = devices[0].run(|| HeadSplit::sparks_only(&library, peers, cfg.hidden, PREFILL, DECODE_ROWS, 1))?;
        assert!(sparks_only.pair.is_none());
        assert!(sparks_only.exchange.copy_stream(0).is_none() && sparks_only.exchange.copy_stream(1).is_none());
        let expected_exchange = head_split::exchange_requests(cfg.hidden as u64, PREFILL as u64, 1)
            .context("exchange_requests")?;
        for rank in 0..2 {
            let got: Vec<u64> = sparks_only.exchange.allocation_buffers().into_iter()
                .filter(|(owner, ..)| *owner == rank).map(|(.., b)| b.bytes as u64).collect();
            assert_eq!(got, expected_exchange, "sparks_only exchange bytes rank {rank}");
        }
        drop(sparks_only);

        // 2. 2x RTX FP8 local routed (`PartialDtype::Bf16`, `uses_fp8_input == false`) + `SharedHalf::F32`.
        let kv_format = cuteafd_core::GqaRowServingLayout::Fp8;
        let halves = |rank: usize| (0..LAYERS).map(|layer| Qwen4Layer::stand_in(devices[rank], cfg.attention[layer], true)).collect::<Result<Vec<_>>>();
        let one = |rank: usize| Allocation::new(devices[rank], 64 << 20, crate::shared::memory::TEST);
        let weights = Qwen4Weights {
            layers: halves(0)?,
            peer_layers: halves(1)?,
            mixer: [one(0)?, one(0)?, one(0)?],
            head: Qwen4Head::Bf16(one(0)?),
            mtp: None,
        };
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let path = dir.path().join("embedding.bin");
        std::fs::File::create(&path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;
        let source = crate::shared::token_io::EmbedSource {
            path, offset: 0, vocab: cfg.vocab_size, hidden: cfg.hidden, snapshot: None, tensor_name: "embedding".into(),
        };
        let (embedding, ()) = devices[0].run(|| TokenEmbedding::load(&library, source, crate::shared::token_io::EmbedPlacement::Gpu, || Ok(())))?;
        let ranks = [(devices[0], &programs[0], Rc::clone(&streams[0])), (devices[1], &programs[1], Rc::clone(&streams[1]))];
        let ple = Some(devices[0].run(|| crate::families::qwen4::ple::PleTable::stand_in(&library, dir.path().join("ple.bin"), &cfg, PREFILL, 1, DECODE_ROWS))?);

        const PAGES: usize = PREFILL * 4 + 16;
        let mut engine = Qwen4Engine::new_placed_with_decode_rows(
            &library, cfg.clone(), weights, ple, &[], &ranks, 8192, PREFILL, None, PAGES, SLOTS, DECODE_ROWS, kv_format, embedding,
        )?;
        engine.target_head_override = Some(crate::shared::target_head::TargetHead::Exact);
        assert_eq!(
            engine.paged_buffers().iter().map(|c| (c.planes[0].device_id, c.width.record)).collect::<Vec<_>>(),
            vec![(0, 528), (1, 528)],
            "Qwen4 MoE heads KV cache must have 528 B padded FP8 half-records on both GPUs"
        );

        let routed = |gpu: usize| -> Result<Box<dyn RtxExpertLayer + '_>> {
            Ok(Box::new(MoeBf16Routed {
                rank: gpu as u8,
                layers: (0..LAYERS).collect(),
                output: Allocation::new(devices[gpu], PREFILL * cfg.hidden * 2, crate::shared::memory::TEST)?,
            }))
        };
        let copy_streams = head_split_needs_copy_streams(true, true);
        assert!(copy_streams, "all-local 2x RTX Qwen4 MoE heads (remote.is_empty()==true) must enable copy streams");
        let mut split = devices[0].run(|| {
            HeadSplit::unprimed_with_copy_streams(&library, peers, [routed(0)?, routed(1)?], cfg.hidden, cfg.topk, PREFILL, DECODE_ROWS, 1, copy_streams)
        })?;
        assert!(split.exchange.copy_stream(0).is_some() && split.exchange.copy_stream(1).is_some(),
            "all-local 2x RTX Qwen4 MoE heads must create copy streams on both ranks");
        split.pair.as_mut().unwrap().combine.exchange = ExchangeDtype::Bf16;
        split.pair.as_mut().unwrap().sum_on_host();
        split.attention = host_kernels::load(&library, ExchangeDtype::F32).0;
        split.prime(&library, peers, cfg.hidden, cfg.topk, PREFILL)?;
        engine.set_experts(Experts::Hybrid(HybridExperts {
            partial: None,
            local: Some(LocalRouted::Heads(split)),
            local_layers: (0..LAYERS).collect(),
            transport: Vec::new(),
            mtp: None,
            terminal: None,
        }));

        // Enable decode graph buckets (`qwen4moe_*_live` + `qwen4moe2_*_live`).
        engine.use_graphs = true;
        engine.configure_buckets(crate::shared::decode_graph::DecodeGraphBuckets::On, true, None)?;
        assert!(engine.bucketed, "live decode buckets must activate when all qwen4moe*_live & qwen4moe2*_live exist");

        // Run prefill (overlapped 512 rows) and decode (8 rows) through `heads_layers` and check launches + reuse ordering.
        fixture.trace_program_launches(&library)?;
        host_kernels::trace_sums(Some(Fixture::event_emitter(&library)?));
        let mut recorded = Recorded::new(&fixture, &library, entries, peers, &engine)?;
        for (t, decode) in [(512usize, false), (8, true)] {
            let work = [
                engine.on_owner(0, || engine.workspace(if decode { DECODE_ROWS } else { PREFILL }, decode, 1))?,
                engine.on_owner(1, || engine.workspace(if decode { DECODE_ROWS } else { PREFILL }, decode, 1))?,
            ];
            let page_stride = if decode { 16 } else { 4 };
            let tables = StepTables { decode, spec: false, long: false, page_width: 4, page_stride, pool_stride: usize::from(decode) * 4, ..Default::default() };
            if let Some(ple) = &engine.ple {
                let rows = StepTables { ple_ids: vec![0; t * cfg.ple_rows()], ..Default::default() };
                *engine.ple_pending.borrow_mut() = Some(ple.mapped().begin(Arc::new(rows), decode)?);
            }
            let events = fixture.events()?.len();
            fixture.record_program_launches(&library)?;
            let step = engine
                .heads_layers([&work[0], &work[1]], &tables, t, 0, false, false, None, None, None, None)
                .and_then(|_| engine.drain_state());
            if let Err(error) = step {
                std::mem::forget((work, engine));
                return Err(error.context(format!("qwen4_moe heads t={t} decode={decode}")));
            }
            let trace = &fixture.events()?[events..];
            assert_eq!(trace.matches('p').count(), trace.matches('w').count(), "push/wait mismatch t={t}");
            let launches = fixture.program_launches(&library)?;
            for launch in &launches { check_pointers(&fixture, &library, &entries[launch.index as usize], launch)?; }
            recorded.add(&launches)?;
            let launched_names: Vec<&str> = launches.iter().map(|l| entries[l.index as usize]["name"].as_str().unwrap()).collect();
            let cap_tag = if decode { "m64" } else { "m4096" };
            assert!(launched_names.contains(&format!("qwen4moe2_gdn_{cap_tag}").as_str()), "t={t}: {launched_names:?}");
            assert!(launched_names.contains(&format!("qwen4moe2_attn_projection_{cap_tag}").as_str()));
            assert!(launched_names.contains(&"qwen4moe2_attn_post_c_kv_fp8"));
            assert!(launched_names.contains(&format!("qwen4moe2_sparse_gqa_kv_fp8_{cap_tag}").as_str()));
            assert!(launched_names.contains(&format!("qwen4moe2_attn_o_{cap_tag}").as_str()));
            assert!(launched_names.contains(&"qwen4moe2_shared"));
            assert!(!launched_names.iter().any(|n| n.starts_with("qwen42_")), "must never launch FlashNext stems");
        }
        order::check_reuse(&recorded.steps).map_err(anyhow::Error::msg)?;
        host_kernels::trace_sums(None);

        // 3. Prefix-cache head-split geometry matches the planner's `prefix_geometry_heads` byte-for-byte.
        let _prefix = Qwen4Prefix::new(&engine, |_| 1)?;
        let runtime = Qwen4Prefix::geometry(&engine)?.host_geometry();
        let admitted = cuteafd_loader_qwen4::placement::families::qwen4::host::prefix_geometry_heads(
            &cfg, LAYERS, false, kv_format, DECODE_ROWS,
        )?;
        assert_eq!(runtime, admitted, "head-split Qwen4 MoE prefix geometry must match planner byte-for-byte");
        Ok(())
    }

    /// Regression for #52642 [IMPORTANT 1], #1630 & #1679: `configure_graph_cache` for Qwen4 MoE
    /// `heads` must resolve through admitted `moe_graph_reserves` (156 MiB/rank baseline bucketed,
    /// scaling cleanly at 32K/1M, 372/362 MiB measured exact-row, or admitted trial cap), never
    /// FlashNext's `qwen_heads_resolve_reserve` (164 MiB), and must enforce identical trial-ticket
    /// / census-owner checks to whole-layer MoE.
    #[test]
    fn qwen4_moe_head_split_graph_cache_uses_admitted_moe_reserves_and_trial_caps() -> Result<()> {
        use crate::families::qwen4::graph_census::{CensusOwner, LiveTrialTicket};
        use crate::shared::decode_graph::DecodeGraphBuckets;
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::RoleIdentity;
        use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::{
            qwen4_moe_heads_resolve_reserve, qwen4_moe_resolve_trial_reserve,
            Qwen4MoeHeadsGraphInputs, QwenGraphShapeKey,
        };
        let _graphs = MOE_HEADS_GRAPHS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _namespace = crate::shared::decode_graph::device::scope_device_namespace("test/qwen4-moe-heads");

        let cfg = qwen4_moe_test_config()?;
        let manifest = qwen4_moe_head_split_manifest(&cfg, true, false)?;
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
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let path = dir.path().join("embedding.bin");
        std::fs::File::create(&path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;
        let fresh_engine = || -> Result<Qwen4Engine<'_>> {
            let halves = |rank: usize| (0..LAYERS).map(|layer| Qwen4Layer::stand_in(devices[rank], cfg.attention[layer], true)).collect::<Result<Vec<_>>>();
            let one = |rank: usize| Allocation::new(devices[rank], 64 << 20, crate::shared::memory::TEST);
            let weights = Qwen4Weights {
                layers: halves(0)?,
                peer_layers: halves(1)?,
                mixer: [one(0)?, one(0)?, one(0)?],
                head: Qwen4Head::Bf16(one(0)?),
                mtp: None,
            };
            let source = crate::shared::token_io::EmbedSource {
                path: path.clone(), offset: 0, vocab: cfg.vocab_size, hidden: cfg.hidden, snapshot: None, tensor_name: "embedding".into(),
            };
            let (embedding, ()) = devices[0].run(|| TokenEmbedding::load(&library, source, crate::shared::token_io::EmbedPlacement::Gpu, || Ok(())))?;
            let ranks = [(devices[0], &programs[0], Rc::clone(&streams[0])), (devices[1], &programs[1], Rc::clone(&streams[1]))];
            let engine = Qwen4Engine::new_placed_with_decode_rows(
                &library, cfg.clone(), weights, None, &[], &ranks, 8192, PREFILL, None, 128, SLOTS, DECODE_ROWS,
                cuteafd_core::GqaRowServingLayout::Fp8, embedding,
            )?;
            assert!(engine.half.is_some());
            Ok(engine)
        };

        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| -> Result<()> {
            // 1. Missing admitted moe_graph_reserves must fail closed (never fall back to FlashNext's 164 MiB).
            let mut engine = fresh_engine()?;
            engine.use_graphs = true;
            engine.moe_graph_reserves = None;
            let err = engine.configure_graph_cache().unwrap_err();
            assert!(err.to_string().contains("admitted graph working-set reserves"), "{err:#}");

            // 2. Bucketed (On): exact admitted live reserve (156 MiB/rank at baseline with 24 MiB
            //    headroom, scaling to 212/216 MiB at 32K and 280/284 MiB at 1M, NOT FlashNext 164 MiB).
            let baseline = Qwen4MoeHeadsGraphInputs::MEASURED_BASELINE;
            let live_reserves = [0, 1]
                .map(|r| qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, r, true, baseline).unwrap())
                .to_vec();
            assert_eq!(live_reserves[0].bytes, 156 << 20);
            assert_eq!(live_reserves[0].growth_headroom, Some(24 << 20));
            engine.moe_graph_reserves = Some(live_reserves);
            engine.configure_buckets(DecodeGraphBuckets::On, true, None)?;
            assert!(engine.bucketed);
            assert_eq!(engine.configure_graph_cache()?, vec![156 << 20, 156 << 20]);
            drop(engine);

            let mut engine = fresh_engine()?;
            let live_32k_inputs = Qwen4MoeHeadsGraphInputs {
                sequences: 16,
                max_context_tokens: 32_768,
                ..baseline
            };
            let live_32k = [0, 1]
                .map(|r| qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, r, true, live_32k_inputs).unwrap())
                .to_vec();
            engine.moe_graph_reserves = Some(live_32k);
            engine.configure_buckets(DecodeGraphBuckets::On, true, None)?;
            assert!(engine.bucketed);
            assert_eq!(engine.configure_graph_cache()?, vec![212 << 20, 216 << 20]);
            drop(engine);

            // 3. Exact (Off): exact admitted exact-row reserve (372/362 MiB at measured baseline,
            //    and scaled reserves at higher concurrency/context, NOT FlashNext 164 MiB).
            let mut engine = fresh_engine()?;
            let exact_reserves = [0, 1]
                .map(|r| qwen4_moe_heads_resolve_reserve(QwenGraphShapeKey::Dual0Spark, r, false, baseline).unwrap())
                .to_vec();
            assert_eq!(exact_reserves[0].bytes, 372 << 20);
            assert_eq!(exact_reserves[1].bytes, 362 << 20);
            engine.moe_graph_reserves = Some(exact_reserves);
            engine.configure_buckets(DecodeGraphBuckets::Off, false, None)?;
            assert!(!engine.bucketed);
            assert_eq!(engine.configure_graph_cache()?, vec![372 << 20, 362 << 20]);
            drop(engine);

            // 4. Exact (Off) with trial cap rejects a live trial ticket, and honors exact trial reserve.
            let mut engine = fresh_engine()?;
            let cap = 512u64 << 20;
            let trial_reserves = [0, 1]
                .map(|r| qwen4_moe_resolve_trial_reserve(QwenGraphShapeKey::Dual0Spark, r, cap).unwrap())
                .to_vec();
            let ticket = || LiveTrialTicket {
                cap_bytes: cap,
                bytes: std::num::NonZeroU64::new(1 << 20).unwrap(),
            };
            engine.moe_graph_reserves = Some(trial_reserves.clone());
            engine.configure_buckets(DecodeGraphBuckets::Off, false, None)?;
            assert!(engine.configure_graph_cache_with_trial(Some(ticket())).is_err());
            assert_eq!(engine.configure_graph_cache()?, vec![cap, cap]);
            drop(engine);

            // 5. Bucketed (On) with trial cap refuses missing ticket, wrong cap, and missing census owner,
            //    then succeeds when admitted live census owner + matching ticket are supplied.
            let mut engine = fresh_engine()?;
            engine.moe_graph_reserves = Some(trial_reserves);
            engine.configure_buckets(DecodeGraphBuckets::On, true, None)?;
            assert!(engine.bucketed);
            assert!(engine.configure_graph_cache().is_err(), "bucketed trial cap without ticket must refuse");
            assert!(engine.configure_graph_cache_with_trial(Some(ticket())).is_err(), "missing census_owners must refuse");
            let owner_stub = |live_core: bool| CensusOwner {
                live_core,
                source_commit: "test",
                coordinator: RoleIdentity {
                    role: "coordinator".into(), host: "x86_64".into(), sm: 120,
                    manifest_sha256: "a".repeat(64), library_sha256: "b".repeat(64),
                    receipt_sha256: "c".repeat(64), sparkinfer_revision: None,
                    sparkinfer_source_tree_sha256: None,
                },
                core_receipt_sha256: "d".repeat(64),
                checkpoint_config_sha256: "e".repeat(64),
                selected_programs: Vec::new(),
                pending_code_bytes: 0,
                graph_owner_source: "qwen4moe.graphs.live.rtx0".into(),
                bucket_ladder: &[1, 4, 8],
            };
            engine.census_owners = vec![owner_stub(true), owner_stub(true)];
            let wrong_ticket = LiveTrialTicket {
                cap_bytes: cap + (2 << 20),
                bytes: std::num::NonZeroU64::new(1 << 20).unwrap(),
            };
            assert!(engine.configure_graph_cache_with_trial(Some(wrong_ticket)).is_err(), "mismatched cap must refuse");
            assert_eq!(engine.configure_graph_cache_with_trial(Some(ticket()))?, vec![cap, cap]);
            drop(engine);

            // 6. Graphs disabled returns [0, 0].
            let mut engine = fresh_engine()?;
            engine.use_graphs = false;
            engine.configure_buckets(DecodeGraphBuckets::Off, false, None)?;
            assert_eq!(engine.configure_graph_cache()?, vec![0, 0]);
            Ok(())
        })
    }

    /// Regression for OCR #5516 [IMPORTANT 1a] & #1679 Step 3: real graphed bucketed decode step on
    /// Qwen4 MoE `heads` (`configure_buckets(On)`, `graphs = true`, padded `tables.header`)
    /// launching `qwen4moe2_*_live` with `live_rows_ptr`, exercising `heads_add -> sum_live`
    /// bounded to `*live_rows_ptr`, capturing & replaying `Part::Finish` at PLE layer 1, cleanly
    /// bypassing `replay_layer` for the 2-node final `Part::Finish` (`segment == layers`) to run
    /// exact-row `heads_add` + `qwen4moe_hc_post` eagerly with zero `permanently_eager` misses,
    /// and running eager `qwen4moe_head` + `select_greedy` outside the graph.
    #[test]
    fn qwen4_moe_head_split_graphed_live_decode_launches_live_twins_sum_live_and_eager_head() -> Result<()> {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::{
            qwen4_moe_heads_resolve_reserve, Qwen4MoeHeadsGraphInputs, QwenGraphShapeKey,
        };
        let _graphs = MOE_HEADS_GRAPHS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _namespace = crate::shared::decode_graph::device::scope_device_namespace("test/qwen4-moe-heads");

        let cfg = qwen4_moe_test_config()?;
        let manifest = qwen4_moe_head_split_manifest(&cfg, true, false)?;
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

        let kv_format = cuteafd_core::GqaRowServingLayout::Fp8;
        let halves = |rank: usize| (0..LAYERS).map(|layer| Qwen4Layer::stand_in(devices[rank], cfg.attention[layer], true)).collect::<Result<Vec<_>>>();
        let one = |rank: usize| Allocation::new(devices[rank], 64 << 20, crate::shared::memory::TEST);
        let weights = Qwen4Weights {
            layers: halves(0)?,
            peer_layers: halves(1)?,
            mixer: [one(0)?, one(0)?, one(0)?],
            head: Qwen4Head::Bf16(one(0)?),
            mtp: None,
        };
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let path = dir.path().join("embedding.bin");
        std::fs::File::create(&path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;
        let source = crate::shared::token_io::EmbedSource {
            path, offset: 0, vocab: cfg.vocab_size, hidden: cfg.hidden, snapshot: None, tensor_name: "embedding".into(),
        };
        let (embedding, ()) = devices[0].run(|| TokenEmbedding::load(&library, source, crate::shared::token_io::EmbedPlacement::Gpu, || Ok(())))?;
        let ranks = [(devices[0], &programs[0], Rc::clone(&streams[0])), (devices[1], &programs[1], Rc::clone(&streams[1]))];
        let ple = Some(devices[0].run(|| crate::families::qwen4::ple::PleTable::stand_in(&library, dir.path().join("ple.bin"), &cfg, PREFILL, 1, DECODE_ROWS))?);

        const PAGES: usize = 256;
        let mut engine = Qwen4Engine::new_placed_with_decode_rows(
            &library, cfg.clone(), weights, ple, &[], &ranks, 8192, PREFILL, None, PAGES, SLOTS, DECODE_ROWS, kv_format, embedding,
        )?;
        engine.target_head_override = Some(crate::shared::target_head::TargetHead::Exact);
        let routed = |gpu: usize| -> Result<Box<dyn RtxExpertLayer + '_>> {
            Ok(Box::new(MoeBf16Routed {
                rank: gpu as u8,
                layers: (0..LAYERS).collect(),
                output: Allocation::new(devices[gpu], PREFILL * cfg.hidden * 2, crate::shared::memory::TEST)?,
            }))
        };
        let copy_streams = head_split_needs_copy_streams(true, true);
        assert!(copy_streams, "all-local 2x RTX Qwen4 MoE heads (remote.is_empty()==true) must enable copy streams");
        let mut split = devices[0].run(|| {
            HeadSplit::unprimed_with_copy_streams(&library, peers, [routed(0)?, routed(1)?], cfg.hidden, cfg.topk, PREFILL, DECODE_ROWS, 1, copy_streams)
        })?;
        assert!(split.exchange.copy_stream(0).is_some() && split.exchange.copy_stream(1).is_some(),
            "all-local 2x RTX Qwen4 MoE heads must create copy streams on both ranks");
        split.pair.as_mut().unwrap().combine.exchange = ExchangeDtype::Bf16;
        split.pair.as_mut().unwrap().sum_on_host();
        split.attention = host_kernels::load(&library, ExchangeDtype::F32).0;
        split.prime(&library, peers, cfg.hidden, cfg.topk, PREFILL)?;
        engine.set_experts(Experts::Hybrid(HybridExperts {
            partial: None,
            local: Some(LocalRouted::Heads(split)),
            local_layers: (0..LAYERS).collect(),
            transport: Vec::new(),
            mtp: None,
            terminal: None,
        }));

        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| -> Result<()> {
            engine.prepare_serving_workspaces()?;
            engine.use_graphs = true;
            engine.moe_graph_reserves = Some(
                [0, 1]
                    .map(|r| {
                        qwen4_moe_heads_resolve_reserve(
                            QwenGraphShapeKey::Dual0Spark,
                            r,
                            true,
                            Qwen4MoeHeadsGraphInputs::MEASURED_BASELINE,
                        )
                        .unwrap()
                    })
                    .to_vec(),
            );
            engine.configure_buckets(DecodeGraphBuckets::On, true, None)?;
            assert!(engine.bucketed);
            assert_eq!(engine.configure_graph_cache()?, vec![156 << 20, 156 << 20]);
            fixture.configure_capture_nodes(&library, 8)?;
            engine.warm_decode_graphs(DECODE_ROWS, false)?;
            Ok(())
        })?;

        fixture.trace_program_launches(&library)?;
        host_kernels::trace_sums(Some(Fixture::event_emitter(&library)?));
        let mut recorded = Recorded::new(&fixture, &library, entries, peers, &engine)?;

        let mut placements = [0u32, 1].map(|slot| {
            Qwen4Placement::new((slot * 3..slot * 3 + 3).collect(), slot as i32, NgramHistory(vec![1; 2]))
        });

        // Step 1: live = 5 rows -> padded to bucket = 8. Captures all segments with `_live` twins
        // + `sum_live` bounded to 5 rows + graphed `Part::Finish` + eager `qwen4moe_head` + `select_greedy`.
        let events1 = fixture.events()?.len();
        fixture.record_program_launches(&library)?;
        let logits1 = {
            let [p0, p1] = &mut placements;
            let mut members: Vec<(&mut Qwen4Placement, &[u32])> = vec![(p0, &[10, 11, 12]), (p1, &[13, 14])];
            engine.verify_device(&mut members, false)?
        }
        .context("bucketed graphed heads step 1 must return DeviceLogits")?;
        engine.drain_state()?;
        assert_eq!(logits1.rows, 5);
        assert!(logits1.greedy.is_some(), "graphed bucketed heads decode must run eager select_greedy");

        let trace1 = &fixture.events()?[events1..];
        assert!(trace1.contains('[') && trace1.contains(']') && trace1.contains('!'),
            "step 1 must capture and launch decode graphs: {trace1}");
        assert_eq!(trace1.matches('p').count(), trace1.matches('w').count(), "push/wait mismatch step 1");
        let launches1 = fixture.program_launches(&library)?;
        for launch in &launches1 { check_pointers(&fixture, &library, &entries[launch.index as usize], launch)?; }
        recorded.add(&launches1)?;

        // Verify live_rows_ptr points to each owner's `index_metadata` buffer and all qwen4moe2_*_live
        // stems launched with padded bucket_rows = 8, while eager qwen4moe_head ran at exact live = 5.
        let header_ptrs = [0usize, 1].map(|rank| {
            engine.workspace_slot(rank, true).unwrap().borrow().as_ref().unwrap().index_metadata.buffer.ptr as usize
        });
        let read_header_live_and_bucket = |rank: usize| -> Result<(u32, u32)> {
            let buf = engine.workspace_slot(rank, true).unwrap().borrow().as_ref().unwrap().index_metadata.buffer;
            assert_eq!(buf.ptr as usize, header_ptrs[rank]);
            let mut raw = [0u8; 8];
            let bytes = raw.len();
            engine.on_owner(rank, || library.copy_d2h_quiescent(&mut raw, CuteafdDeviceBuffer { bytes, ..buf }))?;
            Ok((
                u32::from_le_bytes(raw[0..4].try_into().unwrap()),
                u32::from_le_bytes(raw[4..8].try_into().unwrap()),
            ))
        };
        for rank in 0..2 {
            assert_eq!(
                read_header_live_and_bucket(rank)?,
                (5, 8),
                "step 1 GPU {rank} index_metadata header at header_ptrs[{rank}] must hold live=5, bucket=8"
            );
        }
        let names1: Vec<&str> = launches1.iter().map(|l| entries[l.index as usize]["name"].as_str().unwrap()).collect();
        for required_live in [
            "qwen4moe_hc_pre_live",
            "qwen4moe_hc_post_pre_live",
            "qwen4moe_hc_post_live",
            "qwen4moe_ple_fp8_live",
            "qwen4moe_index_expand_live",
            "qwen4moe2_gdn_m64_live",
            "qwen4moe2_attn_projection_m64_live",
            "qwen4moe2_attn_post_c_kv_fp8_live",
            "qwen4moe2_sparse_gqa_kv_fp8_m64_live",
            "qwen4moe2_attn_o_m64_live",
        ] {
            let matching: Vec<_> = launches1.iter()
                .filter(|l| entries[l.index as usize]["name"].as_str() == Some(required_live))
                .collect();
            assert!(!matching.is_empty(), "step 1 missing graphed live launch {required_live}; launched={names1:?}");
            for launch in matching {
                assert_eq!(launch.scalars[0], 8, "{required_live} must launch at padded bucket_rows=8");
                assert_eq!(
                    *launch.ptrs.last().unwrap(),
                    header_ptrs[launch.device as usize],
                    "{required_live} live_rows_ptr must point to GPU {} index_metadata header",
                    launch.device
                );
            }
        }
        // Eager `qwen4moe_hc_post` (final `Part::Finish` at `segment == LAYERS` bypassing
        // `replay_layer` when `live_bucket.is_some()`, #1679 Step 3) and `qwen4moe_head` each run
        // ONCE on GPU 0 outside capture at exact live_rows = 5 (never `qwen4moe_head_live`).
        let post1: Vec<_> = launches1.iter()
            .filter(|l| entries[l.index as usize]["name"].as_str() == Some("qwen4moe_hc_post"))
            .collect();
        assert_eq!(post1.len(), 1, "expected exactly 1 eager qwen4moe_hc_post launch for final Part::Finish on step 1");
        assert_eq!((post1[0].device, post1[0].scalars[0]), (0, 5));
        let post_live1: Vec<_> = launches1.iter()
            .filter(|l| entries[l.index as usize]["name"].as_str() == Some("qwen4moe_hc_post_live"))
            .collect();
        assert_eq!(post_live1.len(), 1, "qwen4moe_hc_post_live must capture only PLE Part::Finish (layer 1), not final segment={LAYERS}");
        assert!(!names1.contains(&"qwen4moe_head_live"), "head must run eagerly outside graph capture");
        let head1: Vec<_> = launches1.iter()
            .filter(|l| entries[l.index as usize]["name"].as_str() == Some("qwen4moe_head"))
            .collect();
        assert_eq!(head1.len(), 1, "expected exactly 1 eager qwen4moe_head launch on step 1");
        assert_eq!((head1[0].device, head1[0].scalars[0]), (0, 5));
        // GPU 0 bank must hold ONLY 4 Attention + 4 Ffn + 1 PLE Finish = 9 keys (NO final
        // `Part::Finish` key at `segment == LAYERS`), and GPU 1 holds 4 Attention + 4 Ffn = 8 keys.
        {
            let banks = engine.graphs.borrow();
            assert_eq!(banks[0].len(), LAYERS * 2 + 1, "GPU 0 live bank must omit final Part::Finish at segment={LAYERS}");
            assert_eq!(banks[1].len(), LAYERS * 2, "GPU 1 live bank must hold Attention + Ffn only");
            let skipped_finish = GraphKey::for_segment(LAYERS, None, 5, Some(8), false, false, [0; 3]);
            let skipped_finish = GraphKey { part: Part::Finish, ..skipped_finish };
            assert!(!banks[0].contains(&skipped_finish), "final live Part::Finish key must bypass replay_layer");
        }

        // Verify `heads_add` actually executed `sum_live` bounded to live = 5 rows (5 * hidden * 2 B),
        // NOT padded bucket_rows = 8 (8 * hidden * 2 B)!
        let live_sum_bytes = 5 * cfg.hidden * 2;
        let padded_sum_bytes = 8 * cfg.hidden * 2;
        let delta_ptrs = [0usize, 1].map(|rank| {
            engine.workspace_slot(rank, true).unwrap().borrow().as_ref().unwrap().delta.buffer.ptr as usize
        });
        let delta_sums: Vec<_> = recorded.last_sums.iter()
            .filter(|s| delta_ptrs.contains(&s.output.0))
            .collect();
        assert!(!delta_sums.is_empty(), "expected heads_add -> sum_live writes into workspace delta");
        assert!(
            delta_sums.iter().all(|s| s.output.1 == live_sum_bytes),
            "sum_live must bound every heads_add output to live=5 rows ({live_sum_bytes} B, not padded {padded_sum_bytes} B): {delta_sums:?}"
        );

        // Step 2: live = 6 rows -> SAME padded bucket = 8! Must replay cached graphs with ZERO new
        // captures, bound `sum_live` to 6 rows, and run eager `qwen4moe_head` + `select_greedy` for exact live = 6 rows.
        let events2 = fixture.events()?.len();
        fixture.record_program_launches(&library)?;
        let logits2 = {
            let [p0, p1] = &mut placements;
            let mut members: Vec<(&mut Qwen4Placement, &[u32])> = vec![(p0, &[20, 21, 22, 23]), (p1, &[24, 25])];
            engine.verify_device(&mut members, false)?
        }
        .context("bucketed graphed heads step 2 must return DeviceLogits")?;
        engine.drain_state()?;
        assert_eq!(logits2.rows, 6);
        assert!(logits2.greedy.is_some());

        let trace2 = &fixture.events()?[events2..];
        assert!(!trace2.contains('[') && !trace2.contains(']'),
            "step 2 (same bucket=8) must replay cached graphs without new captures: {trace2}");
        assert!(trace2.contains('!'), "step 2 must launch replayed cached graphs: {trace2}");
        assert_eq!(trace2.matches('p').count(), trace2.matches('w').count(), "push/wait mismatch step 2");
        let launches2 = fixture.program_launches(&library)?;
        for launch in &launches2 { check_pointers(&fixture, &library, &entries[launch.index as usize], launch)?; }
        recorded.add(&launches2)?;
        let post2: Vec<_> = launches2.iter()
            .filter(|l| entries[l.index as usize]["name"].as_str() == Some("qwen4moe_hc_post"))
            .collect();
        assert_eq!(post2.len(), 1, "expected 1 eager qwen4moe_hc_post launch for final Part::Finish on replayed step 2");
        assert_eq!((post2[0].device, post2[0].scalars[0]), (0, 6));
        assert!(
            launches2.iter().all(|l| entries[l.index as usize]["name"].as_str() != Some("qwen4moe_hc_post_live")),
            "PLE Part::Finish (layer 1) must replay from cached graph on step 2 without relaunching qwen4moe_hc_post_live"
        );
        let head2: Vec<_> = launches2.iter()
            .filter(|l| entries[l.index as usize]["name"].as_str() == Some("qwen4moe_head"))
            .collect();
        assert_eq!(head2.len(), 1, "expected 1 eager qwen4moe_head launch on replayed step 2");
        assert_eq!((head2[0].device, head2[0].scalars[0]), (0, 6));
        for rank in 0..2 {
            assert_eq!(
                read_header_live_and_bucket(rank)?,
                (6, 8),
                "step 2 GPU {rank} index_metadata header at header_ptrs[{rank}] must update live 5 -> 6 with bucket=8"
            );
        }
        // Step 2 replays layers 0..LAYERS + PLE Part::Finish from cached graphs, while the bypassed
        // final Part::Finish runs eager `heads_add` (`combine.sum`) bounded to exact live = 6 rows.
        let step2_delta_sums: Vec<_> = recorded.last_sums.iter()
            .filter(|s| delta_ptrs.contains(&s.output.0))
            .collect();
        assert_eq!(step2_delta_sums.len(), 1, "step 2 must run exactly 1 eager heads_add for bypassed final Part::Finish: {step2_delta_sums:?}");
        assert_eq!(step2_delta_sums[0].output, (delta_ptrs[0], 6 * cfg.hidden * 2));
        // Bypassing final Part::Finish emits zero missing_variants for `live=true ... head=true`.
        assert!(
            crate::shared::decode_graph::missing_variants().iter().all(|v| {
                !(v.family == "qwen4_moe" && v.shape.contains("live=true") && v.shape.contains("head=true"))
            }),
            "final live Part::Finish bypass must record zero eager missing_variants: {:?}",
            crate::shared::decode_graph::missing_variants()
        );

        order::check_reuse(&recorded.steps).map_err(anyhow::Error::msg)?;
        host_kernels::trace_sums(None);

        // The first speculative step in a different bucket must hit both banks.
        // Exercise the actual startup path and check the off switch separately.
        let chunk = cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64;
        let before = fixture.events()?.len();
        {
            let _off = crate::shared::decode_graph::testing::prewarm_off_on_this_thread();
            engine.prewarm_heads(SLOTS, true, chunk)?;
        }
        assert_eq!(fixture.events()?.len(), before);
        engine.prewarm_heads(SLOTS, true, chunk)?;
        assert!(fixture.events()?[before..].contains('['));
        let after = fixture.events()?.len();
        let mut cold = Allocator::new(engine.pages, engine.slots, &cfg).admit(UNIT_ROWS)?;
        let tokens = [10u32; 13];
        engine.verify_device(&mut [(&mut cold, &tokens)], true)?;
        engine.drain_state()?;
        let trace = &fixture.events()?[after..];
        assert!(!trace.contains('[') && trace.contains('!'), "first verify should replay bucket 16: {trace}");
        Ok(())
    }

    /// Regression for OCR #5516 [IMPORTANT 1b]: real Spark-hybrid and `sparks_only` `heads_layers`
    /// steps backed by `MockExchange` (`moe_router -> wave_send_only -> parallel shared halves ->
    /// GPU 0 FP32 shared sum into w0.routed -> land/reduce -> push_to w0.delta -> w1.delta`)
    /// verified with `check_pointers` and `order::check_reuse`.
    #[test]
    fn qwen4_moe_head_split_spark_hybrid_and_sparks_only_exchange_and_reuse_order() -> Result<()> {
        use crate::shared::spark_waves::test_support::{bind_reply_reduce, MockExchange};
        let _graphs = MOE_HEADS_GRAPHS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());

        let cfg = qwen4_moe_test_config()?;
        let manifest = qwen4_moe_head_split_manifest(&cfg, false, true)?;
        let entries = manifest["programs"].as_array().context("programs")?;
        let fixture = Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        for id in 0..2 { fixture.configure_memory(&library, id, 96 << 30)?; }
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.register_programs(&library, entries)?;
        fixture.accept_program_launches(&library)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let programs = [0, 1].map(|rank| devices[rank].run(|| library.programs()?.with_manifest_value(manifest.clone())).unwrap());
        let streams = [Rc::new(Stream::new(devices[0])?), Rc::new(Stream::new(devices[1])?)];
        let peers = [0, 1].map(|rank| RankDevice { device: devices[rank].id, stream: streams[rank].raw });
        let kv_format = cuteafd_core::GqaRowServingLayout::Fp8;

        // Run both: (A) mixed hybrid (`local_layers = [0, 1]`, Spark layers `[2, 3]`) and
        // (B) `sparks_only` (`local_layers = []`, all 4 layers `[0, 1, 2, 3]` on Sparks).
        for (label, local_layers, expected_spark_layers, cases) in [
            ("mixed_hybrid", vec![0usize, 1], vec![2u32, 3], [(512usize, false), (8, true)]),
            ("sparks_only", vec![], vec![0u32, 1, 2, 3], [(128usize, false), (6, true)]),
        ] {
            let halves = |rank: usize| (0..LAYERS).map(|layer| Qwen4Layer::stand_in(devices[rank], cfg.attention[layer], true)).collect::<Result<Vec<_>>>();
            let one = |rank: usize| Allocation::new(devices[rank], 64 << 20, crate::shared::memory::TEST);
            let weights = Qwen4Weights {
                layers: halves(0)?,
                peer_layers: halves(1)?,
                mixer: [one(0)?, one(0)?, one(0)?],
                head: Qwen4Head::Bf16(one(0)?),
                mtp: None,
            };
            let dir = tempfile::tempdir_in(fixture.directory())?;
            let path = dir.path().join("embedding.bin");
            std::fs::File::create(&path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;
            let source = crate::shared::token_io::EmbedSource {
                path, offset: 0, vocab: cfg.vocab_size, hidden: cfg.hidden, snapshot: None, tensor_name: "embedding".into(),
            };
            let (embedding, ()) = devices[0].run(|| TokenEmbedding::load(&library, source, crate::shared::token_io::EmbedPlacement::Gpu, || Ok(())))?;
            let ranks = [(devices[0], &programs[0], Rc::clone(&streams[0])), (devices[1], &programs[1], Rc::clone(&streams[1]))];
            let ple = Some(devices[0].run(|| crate::families::qwen4::ple::PleTable::stand_in(&library, dir.path().join("ple.bin"), &cfg, PREFILL, 1, DECODE_ROWS))?);

            const PAGES: usize = PREFILL * 4 + 16;
            let mut engine = Qwen4Engine::new_placed_with_decode_rows(
                &library, cfg.clone(), weights, ple, &[], &ranks, 8192, PREFILL, None, PAGES, SLOTS, DECODE_ROWS, kv_format, embedding,
            )?;
            engine.spark_bf16 = true;

            let split = if local_layers.is_empty() {
                let mut s = devices[0].run(|| HeadSplit::sparks_only(&library, peers, cfg.hidden, PREFILL, DECODE_ROWS, 1))?;
                s.attention = host_kernels::load(&library, ExchangeDtype::F32).0;
                s
            } else {
                let routed = |gpu: usize| -> Result<Box<dyn RtxExpertLayer + '_>> {
                    Ok(Box::new(MoeBf16Routed {
                        rank: gpu as u8,
                        layers: local_layers.clone(),
                        output: Allocation::new(devices[gpu], PREFILL * cfg.hidden * 2, crate::shared::memory::TEST)?,
                    }))
                };
                let remote_empty = expected_spark_layers.is_empty();
                let copy_streams = head_split_needs_copy_streams(true, remote_empty);
                assert!(!copy_streams, "{label}: remote Spark layers must disable copy streams");
                let mut s = devices[0].run(|| {
                    HeadSplit::unprimed_with_copy_streams(&library, peers, [routed(0)?, routed(1)?], cfg.hidden, cfg.topk, PREFILL, DECODE_ROWS, 1, copy_streams)
                })?;
                s.pair.as_mut().unwrap().combine.exchange = ExchangeDtype::Bf16;
                s.pair.as_mut().unwrap().sum_on_host();
                s.attention = host_kernels::load(&library, ExchangeDtype::F32).0;
                s.prime(&library, peers, cfg.hidden, cfg.topk, PREFILL)?;
                s
            };
            assert!(split.exchange.copy_stream(0).is_none() && split.exchange.copy_stream(1).is_none(),
                "{label}: Spark-hybrid heads must have no copy streams");
            engine.set_experts(Experts::Hybrid(HybridExperts {
                partial: None,
                local: Some(LocalRouted::Heads(split)),
                local_layers: local_layers.clone(),
                transport: Vec::new(),
                mtp: None,
                terminal: None,
            }));

            let reduce = bind_reply_reduce(&programs[0])?;
            let mut mock = MockExchange::new_with_masks(
                &library, 0, 2, PREFILL, cfg.hidden * 2, cfg.topk, cfg.hidden * 2, false, false, Some(reduce),
            )?;

            fixture.trace_program_launches(&library)?;
            host_kernels::trace_sums(Some(Fixture::event_emitter(&library)?));
            let mut recorded = Recorded::new(&fixture, &library, entries, peers, &engine)?;
            let mut expected_landed = 0u32;
            for (t, decode) in cases {
                let work = [
                    engine.on_owner(0, || engine.workspace(if decode { DECODE_ROWS } else { PREFILL }, decode, 1))?,
                    engine.on_owner(1, || engine.workspace(if decode { DECODE_ROWS } else { PREFILL }, decode, 1))?,
                ];
                let page_stride = if decode { 16 } else { 4 };
                let tables = StepTables { decode, spec: false, long: false, page_width: 4, page_stride, pool_stride: usize::from(decode) * 4, ..Default::default() };
                if let Some(ple) = &engine.ple {
                    let rows = StepTables { ple_ids: vec![0; t * cfg.ple_rows()], ..Default::default() };
                    *engine.ple_pending.borrow_mut() = Some(ple.mapped().begin(Arc::new(rows), decode)?);
                }
                let events = fixture.events()?.len();
                fixture.record_program_launches(&library)?;
                let step = engine
                    .heads_layers([&work[0], &work[1]], &tables, t, 0, false, false, None, None, Some(&mut mock.waves), None)
                    .and_then(|_| engine.drain_state());
                if let Err(error) = step {
                    std::mem::forget((work, engine));
                    return Err(error.context(format!("{label} t={t} decode={decode}")));
                }
                let trace = &fixture.events()?[events..];
                assert_eq!(trace.matches('p').count(), trace.matches('w').count(), "{label} push/wait mismatch t={t}");
                let launches = fixture.program_launches(&library)?;
                for launch in &launches { check_pointers(&fixture, &library, &entries[launch.index as usize], launch)?; }
                recorded.add(&launches)?;

                // Wait for the asynchronous `mock-spark-exchange` worker thread to finish
                // dispatching and publishing every wave submitted by this step (on the CPU mock
                // fixture `cuda_stream_wait_value32` does not block the host thread).
                expected_landed += expected_spark_layers.len() as u32;
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                while !crate::shared::spark_waves::reached(
                    mock.waves.words().load(crate::shared::spark_waves::Counter::Landed),
                    expected_landed,
                ) {
                    anyhow::ensure!(
                        std::time::Instant::now() < deadline,
                        "{label} t={t}: timed out waiting for mock Spark worker to land {expected_landed} waves (landed={})",
                        mock.waves.words().load(crate::shared::spark_waves::Counter::Landed),
                    );
                    std::thread::yield_now();
                }

                // Verify exact Spark waves captured (layers, BF16 dtype, row count).
                let waves = mock.take_captured();
                let wave_layers: Vec<u32> = waves.iter().map(|w| w.header.layer_id).collect();
                assert_eq!(wave_layers, expected_spark_layers, "{label} t={t} Spark layers");
                assert!(waves.iter().all(|w| w.rows.len() == t), "{label} t={t} wave rows");

                // Verify `expert_reply_reduce` ran once per Spark layer on GPU 0 reading `w0.routed` and writing `w0.delta`.
                let reduces: Vec<_> = launches.iter()
                    .filter(|l| entries[l.index as usize]["name"].as_str() == Some("expert_reply_reduce"))
                    .collect();
                assert_eq!(reduces.len(), expected_spark_layers.len(), "{label} t={t} reduce count");
                let w0_routed = work[0].routed.buffer.ptr as usize;
                let w0_delta = work[0].live(&work[0].delta, cfg.hidden * 2) as usize;
                let w1_delta = work[1].live(&work[1].delta, cfg.hidden * 2) as usize;
                for launch in &reduces {
                    assert_eq!(launch.device, 0, "{label} reduce must run on GPU 0");
                    assert_eq!(launch.scalars[0] as usize, t);
                    assert_eq!(launch.ptrs[8], w0_routed, "{label} reduce shared must read w0.routed");
                    assert_eq!(launch.ptrs[9], w0_delta, "{label} reduce out must write w0.delta");
                }

                // Verify FP32 shared sum into `w0.routed` ran once per Spark layer on GPU 0.
                let shared_sums_into_routed: Vec<_> = recorded.last_sums.iter()
                    .filter(|s| s.output == (w0_routed, t * cfg.hidden * 2))
                    .collect();
                assert_eq!(shared_sums_into_routed.len(), expected_spark_layers.len(),
                    "{label} t={t}: expected one FP32 shared sum into w0.routed per Spark layer");

                // Verify `push_to(0, slot, w0.delta -> w1.delta)` ran for non-finish Spark layers
                // (layers 1 and 2 are non-finish; layer 0 finishes before PLE layer 1 and layer 3 finishes at end).
                let non_finish_spark_pushes = expected_spark_layers.iter()
                    .filter(|&&l| l != 0 && l as usize + 1 < LAYERS)
                    .count();
                let delta_pushes: Vec<_> = recorded.last_peer_ops.iter()
                    .filter(|op| op.src == w0_delta && op.dst == w1_delta && op.bytes == t * cfg.hidden * 2)
                    .collect();
                assert_eq!(delta_pushes.len(), non_finish_spark_pushes,
                    "{label} t={t}: push_to w0.delta -> w1.delta count mismatch");

                // Verify GPU 0 launches the phase router (`qwen4moe_router_partials` on decode,
                // `qwen4moe_router_scores` on prefill) for all layers, while GPU 1 never launches
                // a router for Spark layers.
                let router_name = if decode { "qwen4moe_router_partials" } else { "qwen4moe_router_scores" };
                let gpu0_routers = launches.iter()
                    .filter(|l| l.device == 0 && entries[l.index as usize]["name"].as_str() == Some(router_name))
                    .count();
                let gpu1_routers = launches.iter()
                    .filter(|l| l.device == 1 && entries[l.index as usize]["name"].as_str() == Some(router_name))
                    .count();
                assert_eq!(gpu0_routers, LAYERS, "{label} t={t}: GPU 0 router launches");
                assert_eq!(gpu1_routers, local_layers.len(), "{label} t={t}: GPU 1 router launches");
            }
            order::check_reuse(&recorded.steps).map_err(anyhow::Error::msg)?;
            host_kernels::trace_sums(None);
        }
        Ok(())
    }

    #[test]
    fn head_split_copy_streams_predicate_covers_moe_and_flash_next_remote_states() {
        assert!(head_split_needs_copy_streams(false, false));
        assert!(head_split_needs_copy_streams(false, true));
        assert!(head_split_needs_copy_streams(true, true));
        assert!(!head_split_needs_copy_streams(true, false));
    }

    /// Cross-crate parity check for #5654 [IMPORTANT 1] and #5659 (#1641): proves the planner's
    /// `qwen4_moe_heads_exact_key_count` equals the exact `BTreeSet<GraphKey>` count produced
    /// by the runtime's real `GraphKey::heads(...)`, `scheduler::exact_row_shape`, real
    /// `cuteafd_engine::reserve::KvReserve` (`lease`, `admission_pages`, and `round` top-ups),
    /// and `decode_allocation_units` across concurrencies, drafting modes, context doublings,
    /// and `KV_DECODE_RESERVE_CHUNK` values — with ZERO hardcoded stride lists.
    #[test]
    fn qwen4_moe_heads_exact_key_count_matches_real_graph_key_heads() {
        use cuteafd_engine::reserve::{Demand, KvReserve, Ledger, Lease, ReserveConfig, Room};
        use cuteafd_loader_qwen4::serving_capacity::qwen_graphs::{
            qwen4_moe_heads_exact_key_count, qwen4_moe_heads_live_key_count,
            qwen4_moe_heads_short_stride_rungs, Qwen4MoeHeadsGraphInputs,
        };
        use std::collections::BTreeSet;

        const TOTAL_LAYERS: usize = 40;
        const DENSE_CONTEXT: usize = 2_051;
        let attention = |layer: usize| {
            if layer % 4 == 3 { Qwen4Attention::Full } else { Qwen4Attention::Gdn }
        };

        struct SingleReqLedger {
            lease: Lease,
            held: usize,
            committed: usize,
            room: usize,
        }
        impl Ledger for SingleReqLedger {
            fn room(&self) -> Room { Room::uniform(self.room) }
            fn settled(&self) -> bool { true }
            fn demands(&self) -> (Vec<Demand<'_>>, Vec<bool>) {
                (
                    vec![Demand {
                        lease: self.lease,
                        held: self.held,
                        pages: &[],
                        committed: self.committed,
                        produced: 0,
                        decoding: true,
                        draft: None,
                    }],
                    vec![false],
                )
            }
            fn end(&mut self, _: usize) { panic!("unlimited room must never terminate a request"); }
            fn grow(&mut self, _: usize, pages: usize) -> bool { self.held = pages; true }
            fn set_stalled(&mut self, _: usize, stalled: bool) { assert!(!stalled, "unlimited room must never stall"); }
        }

        // Derive every reachable `(long, page_stride, pool_stride)` directly from the real
        // `KvReserve` policy + `verify_step`'s `decode_allocation_units` stride formula.
        let derive_stride_geometries = |max_context: usize, chunk: usize| -> BTreeSet<(bool, usize, usize)> {
            let mut reserve = KvReserve::new(
                ReserveConfig::new(chunk, 0, -1, max_context).expect("valid ReserveConfig"),
                UNIT_ROWS,
            );
            let pool_units = max_context.div_ceil(UNIT_ROWS).max(1);
            let pool_pages = pool_units * UNIT_PAGES;
            let observe = |held_units: usize, live_tokens: usize| -> (bool, usize, usize) {
                let long = live_tokens > DENSE_CONTEXT;
                let pages = held_units * UNIT_PAGES;
                let page_stride = crate::shared::context::decode_allocation_units(pages, live_tokens, PAGE_ROWS)
                    .next_power_of_two()
                    .max(QWEN_MIN_PAGE_STRIDE)
                    .min(pool_pages);
                let pool_stride = crate::shared::context::decode_allocation_units(held_units, live_tokens, UNIT_ROWS)
                    .next_power_of_two()
                    .min(pool_units);
                (long, page_stride, if long { pool_stride } else { 0 })
            };

            let mut geometries: BTreeSet<(bool, usize, usize)> = BTreeSet::new();
            let max_short_prompt = (DENSE_CONTEXT - 1).min(max_context.saturating_sub(1));
            let mut prompts: BTreeSet<usize> = BTreeSet::new();
            for p in [1usize, 2, 255, 256, 500, 1_024, max_short_prompt.saturating_sub(1), max_short_prompt] {
                if p >= 1 && p < max_context {
                    prompts.insert(p);
                }
            }
            if max_context > DENSE_CONTEXT {
                prompts.insert(DENSE_CONTEXT);
                let mut boundary = 4_096usize;
                while boundary < max_context {
                    prompts.insert(boundary.saturating_sub(1));
                    prompts.insert(boundary);
                    if boundary + 1 < max_context {
                        prompts.insert(boundary + 1);
                    }
                    boundary = boundary.saturating_mul(2);
                }
                prompts.insert(max_context - 1);
            }

            let mut stride_targets: Vec<usize> = Vec::new();
            let mut s = QWEN_MIN_PAGE_STRIDE;
            while s <= pool_pages.next_power_of_two().max(QWEN_MIN_PAGE_STRIDE) {
                let rows = s * PAGE_ROWS;
                for delta in [-1isize, 0, 1] {
                    if let Ok(v) = usize::try_from(rows as isize + delta) {
                        if v >= 1 && v <= max_context {
                            stride_targets.push(v);
                        }
                    }
                }
                match s.checked_mul(2) {
                    Some(next) => s = next,
                    None => break,
                }
            }

            for prompt in prompts {
                let mut outputs: BTreeSet<usize> = BTreeSet::from([1, max_context - prompt]);
                let base_target = (prompt.saturating_add(chunk) / UNIT_ROWS * UNIT_ROWS)
                    .max((prompt + DECODE_ROWS).min(max_context));
                for target_lt in [
                    base_target,
                    base_target.saturating_add((chunk / 2).saturating_sub(1)),
                    base_target.saturating_add(chunk / 2),
                ]
                .into_iter()
                .chain(stride_targets.iter().copied())
                {
                    // `lease.lifetime = (prompt + output + DECODE_ROWS).min(max_context)`.
                    if let Some(end) = target_lt.checked_sub(DECODE_ROWS) {
                        if end > prompt && end <= max_context {
                            outputs.insert(end - prompt);
                        }
                    }
                    if target_lt > prompt && target_lt <= max_context {
                        outputs.insert(target_lt - prompt);
                    }
                }

                for output in outputs {
                    let lease = reserve.lease(prompt, output, DECODE_ROWS, max_context).unwrap();
                    let mut ledger = SingleReqLedger {
                        lease,
                        held: reserve.admission_pages(&lease),
                        committed: prompt,
                        room: pool_units * 4,
                    };
                    // First decode step right after admission (`live_tokens = prompt + 1`).
                    geometries.insert(observe(ledger.held, prompt + 1));
                    // Drive top-ups through real `KvReserve::round` while still short (`committed <= 2050`),
                    // plus across long decode milestones when `lease.end() > DENSE_CONTEXT`.
                    if prompt <= max_short_prompt {
                        let short_end = max_short_prompt.min(lease.end().saturating_sub(1));
                        while ledger.committed <= short_end {
                            let next_trigger = (ledger.held * UNIT_ROWS)
                                .saturating_sub(DECODE_ROWS)
                                .saturating_add(1)
                                .max(ledger.committed + 1);
                            if next_trigger > short_end {
                                break;
                            }
                            ledger.committed = next_trigger;
                            let prev_held = ledger.held;
                            reserve.round(&mut ledger);
                            geometries.insert(observe(ledger.held, ledger.committed + 1));
                            if ledger.held == prev_held {
                                break;
                            }
                        }
                    }
                    // Long decode observation at `lease.end()` when the request reaches `> 2,051`.
                    if lease.end() > DENSE_CONTEXT {
                        let target_committed = lease.end() - 1;
                        ledger.committed = target_committed;
                        reserve.round(&mut ledger);
                        geometries.insert(observe(ledger.held, lease.end()));
                    }
                }
            }
            geometries
        };

        // 1. Verify short-stride count derived from real `KvReserve` matches
        //    `qwen4_moe_heads_short_stride_rungs` across context and chunk boundaries
        //    (including `chunk = 1, 2, 3, 255` and `4098 / 4099 / 4100`, where `4098` at
        //    large context specifically distinguishes `(chunk / 2) - 1` from `chunk / 2`).
        let default_chunk = cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK;
        for max_context in [
            2usize, 256, 2_050, 2_051, 4_096, 4_097, 8_192, 16_384, 16_385, 32_768, 65_536, 131_072,
            1_048_576,
        ] {
            for chunk in [
                1usize, 2, 3, 255, 256, 1_024, 1_533, 1_534, 2_048, 4_096, 4_098, 4_099, 4_100,
                8_192, default_chunk, 24_576, 32_768, 65_536, 262_144,
            ] {
                let geometries = derive_stride_geometries(max_context, chunk);
                let real_short = geometries.iter().filter(|&&(long, _, _)| !long).count();
                let planned_short = qwen4_moe_heads_short_stride_rungs(
                    max_context as u64,
                    chunk as u64,
                    DECODE_ROWS,
                );
                assert_eq!(
                    real_short, planned_short,
                    "short stride rungs mismatch at ctx={max_context} chunk={chunk}: geometries={geometries:?}"
                );
            }
        }

        // 2. Full `BTreeSet<GraphKey>` parity across drafts, contexts, chunks, and concurrencies.
        for drafts in [false, true] {
            for (max_context, chunk) in [
                (2_051usize, default_chunk),
                (4_096, default_chunk),
                (8_192, default_chunk),
                (16_384, default_chunk),
                (32_768, default_chunk),
                (65_536, default_chunk),
                (131_072, default_chunk),
                (1_048_576, default_chunk),
                (32_768, 1_024),
                (32_768, 2_048),
                (32_768, 4_096),
                (1_048_576, 4_098),
                (1_048_576, 4_100),
                (65_536, 32_768),
                (1_048_576, 65_536),
                (1_048_576, 262_144),
            ] {
                let stride_geometries = derive_stride_geometries(max_context, chunk);
                for sequences in [1usize, 4, 8, 16, 32, 64] {
                    let mut row_specs: BTreeSet<(usize, bool)> = (1..=sequences).map(|r| (r, false)).collect();
                    if drafts {
                        for anchors in 1..=sequences {
                            for rows in (anchors + 1)..=DECODE_ROWS {
                                let shaped = crate::shared::qwen::scheduler::exact_row_shape(rows, anchors);
                                if shaped > anchors {
                                    row_specs.insert((shaped, true));
                                }
                            }
                        }
                    }
                    for rank in 0..2 {
                        let mut real_keys: BTreeSet<GraphKey> = BTreeSet::new();
                        for &(rows, spec) in &row_specs {
                            for &(long, page_stride, pool_stride) in &stride_geometries {
                                let tables = StepTables {
                                    decode: true,
                                    spec,
                                    long,
                                    page_width: page_stride,
                                    page_stride,
                                    pool_stride,
                                    ..Default::default()
                                };
                                for layer in 0..TOTAL_LAYERS {
                                    let attn = Some(attention(layer));
                                    real_keys.insert(GraphKey::heads(Part::Attention, layer, rows, attn, &tables));
                                    real_keys.insert(GraphKey::heads(Part::Ffn, layer, rows, attn, &tables));
                                    if rank == 0 {
                                        let next = layer + 1;
                                        if next == 1 {
                                            real_keys.insert(GraphKey::heads(Part::Finish, next, rows, Some(attention(next)), &tables));
                                        } else if next == TOTAL_LAYERS {
                                            real_keys.insert(GraphKey::heads(Part::Finish, next, rows, None, &tables));
                                        }
                                    }
                                }
                            }
                        }
                        let inputs = Qwen4MoeHeadsGraphInputs {
                            sequences,
                            decode_rows: DECODE_ROWS,
                            drafts,
                            max_context_tokens: max_context as u64,
                            decode_reserve_chunk: chunk as u64,
                        };
                        let planned = qwen4_moe_heads_exact_key_count(rank, inputs).unwrap();
                        assert_eq!(
                            real_keys.len() as u64,
                            planned,
                            "real GraphKey::heads mismatch at rank={rank} C={sequences} drafts={drafts} ctx={max_context} chunk={chunk}"
                        );

                        // Also prove `qwen4_moe_heads_live_key_count` equals the exact bucketed
                        // `BTreeSet<GraphKey>` produced by real `GraphKey::heads` + real
                        // `decode_graph_bucket` (with final `Part::Finish` at `segment == TOTAL_LAYERS`
                        // omitted because `live_bucket.is_some()` bypasses `replay_layer`, #1679).
                        let mut live_row_specs: BTreeSet<(usize, bool)> = (1..=sequences)
                            .map(|r| (cuteafd_loader_qwen4::families::qwen4::decode_graph_bucket(r, DECODE_ROWS).unwrap(), false))
                            .collect();
                        if drafts {
                            for anchors in 1..=sequences {
                                for rows in (anchors + 1)..=DECODE_ROWS {
                                    let bucket = cuteafd_loader_qwen4::families::qwen4::decode_graph_bucket(rows, DECODE_ROWS).unwrap();
                                    live_row_specs.insert((bucket, true));
                                }
                            }
                        }
                        // Compare the startup schedule to the independent scheduler/KvReserve
                        // enumeration, including #45045's C1 long stride and C8 partial bucket.
                        let expected: BTreeSet<_> = live_row_specs.iter().flat_map(|&(bucket, spec)|
                            stride_geometries.iter().map(move |&(long, stride, _)| (bucket, spec, long, stride))).collect();
                        let warm = heads_warmup_shapes(inputs, max_context.div_ceil(UNIT_ROWS) * UNIT_PAGES).unwrap();
                        assert_eq!(warm.len(), expected.len());
                        assert_eq!(warm.into_iter().collect::<BTreeSet<_>>(), expected);
                        let mut live_keys: BTreeSet<GraphKey> = BTreeSet::new();
                        for &(bucket, spec) in &live_row_specs {
                            for &(long, page_stride, pool_stride) in &stride_geometries {
                                let tables = StepTables {
                                    decode: true,
                                    spec,
                                    long,
                                    page_width: page_stride,
                                    page_stride,
                                    pool_stride,
                                    header: Some(cuteafd_ffi::DecodeStepHeader {
                                        live_rows: bucket as u32,
                                        bucket_rows: bucket as u32,
                                        flags: if spec { cuteafd_ffi::DECODE_STEP_FLAG_SPEC } else { 0 },
                                        stripe2_live_rows: 0,
                                    }),
                                    ..Default::default()
                                };
                                for layer in 0..TOTAL_LAYERS {
                                    let attn = Some(attention(layer));
                                    live_keys.insert(GraphKey::heads(Part::Attention, layer, bucket, attn, &tables));
                                    live_keys.insert(GraphKey::heads(Part::Ffn, layer, bucket, attn, &tables));
                                    if rank == 0 && layer + 1 == 1 {
                                        live_keys.insert(GraphKey::heads(Part::Finish, 1, bucket, Some(attention(1)), &tables));
                                    }
                                }
                            }
                        }
                        let planned_live = qwen4_moe_heads_live_key_count(rank, inputs).unwrap();
                        assert_eq!(
                            live_keys.len() as u64,
                            planned_live,
                            "real live GraphKey::heads mismatch at rank={rank} C={sequences} drafts={drafts} ctx={max_context} chunk={chunk}"
                        );
                    }
                }
            }
        }
    }

    /// End-to-end planner <-> runtime reserve agreement across `C=8, 16, 32, 64` and contexts
    /// `4096` vs `32768`: `QwenMoe::admit()` -> `execution(&solved)` feeds `exec.graph_reserves`
    /// directly into `Qwen4Engine::configure_graph_cache()`, verifying byte-identical reserves
    /// and `other_bytes == 0`.
    #[test]
    fn qwen4_moe_heads_planner_and_runtime_reserves_match_across_concurrency_and_context() -> Result<()> {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        use cuteafd_loader_placement::placement::planner::{Baseline, Budget, Location, Phase};
        use cuteafd_loader_placement::placement::planner::serving::BlasHead;
        use cuteafd_loader_placement::placement::AttentionPlacement;
        use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
        use cuteafd_loader_qwen4::placement::families::qwen4::moe_plan::{
            fixture::{build_union_program_kit_with_head_split, synthetic_qwen4_moe_checkpoint},
            Model, MountMode, ProgramKit, QwenMoe, Shape,
        };
        let _graphs = MOE_HEADS_GRAPHS.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let _namespace = crate::shared::decode_graph::device::scope_device_namespace("test/qwen4-moe-heads");

        let kit_dir = tempfile::tempdir()?;
        let (manifest_path, lib_path) = build_union_program_kit_with_head_split(kit_dir.path(), true, true)?;
        let (expert, core) = ProgramKit::beside(&manifest_path)
            .context("fixture kit")?
            .open_with_native_lib(true, Some(&lib_path))?;
        let model = Model::from_checkpoint(synthetic_qwen4_moe_checkpoint()?)?;

        let cfg = qwen4_moe_test_config()?;
        let manifest = qwen4_moe_head_split_manifest(&cfg, true, false)?;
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
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let embed_path = dir.path().join("embedding.bin");
        std::fs::File::create(&embed_path)?.set_len((cfg.vocab_size * cfg.hidden * 2) as u64)?;

        let make_budgets = || {
            vec![
                Budget {
                    id: "host".into(),
                    locations: vec![Location::HOST, Location::PINNED],
                    physical_bytes: 256 << 30,
                    logical_bytes: 256 << 30,
                    headroom: 0,
                    baseline: Baseline::Sampled { free: 200 << 30, phase: Phase::Load, source: "test host".into() },
                },
                Budget {
                    id: "rtx0".into(),
                    locations: vec![Location::coordinator(0)],
                    physical_bytes: 96 << 30,
                    logical_bytes: 96 << 30,
                    headroom: 0,
                    baseline: Baseline::Sampled { free: 90 << 30, phase: Phase::Load, source: "test rtx0".into() },
                },
                Budget {
                    id: "rtx1".into(),
                    locations: vec![Location::coordinator(1)],
                    physical_bytes: 96 << 30,
                    logical_bytes: 96 << 30,
                    headroom: 0,
                    baseline: Baseline::Sampled { free: 90 << 30, phase: Phase::Load, source: "test rtx1".into() },
                },
            ]
        };

        let default_chunk = cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64;
        cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| -> Result<()> {
            for (sequences, ctx, chunk, mtp, exp_mib) in [
                (8u32, 4_096u64, default_chunk, false, [372u64, 362]),
                (16, 4_096, default_chunk, true, [398, 386]),
                (16, 32_768, 1_024, true, [534, 522]),
                (16, 32_768, default_chunk, true, [670, 656]),
                (16, 65_536, 32_768, true, [760, 748]),
                (32, 4_096, default_chunk, false, [388, 376]),
                (32, 4_096, default_chunk, true, [558, 542]),
                (64, 4_096, default_chunk, false, [746, 726]),
                (64, 32_768, default_chunk, true, [1_498, 1_474]),
            ] {
                let mut s = Shape {
                    embedding_home: cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0),
                    attention: AttentionPlacement::Heads,
                    rtx: 2,
                    sparks: 0,
                    onboard: Some(40),
                    mtp,
                    mtp_on_sparks: false,
                    graphs: true,
                    live_core: false,
                    prefill_rows: 4096,
                    prefill_waves: 1,
                    decode_rows: DECODE_ROWS,
                    separate_prefill_slot: true,
                    context_pin: Some(ctx),
                    sequences,
                    retained_marks: 4,
                    mark_ring_bytes: 0,
                    pool_pin: None,
                    resident_weight_limit: None,
                    host_cache_bytes: Some(0),
                    mount_mode: MountMode::DirectMount,
                    kv_format: cuteafd_core::GqaRowServingLayout::Fp8,
                    decode_reserve_chunk: chunk,
                };
                model.resolve_live_core(&mut s, BucketsMode::Auto, true, true, false, &expert, &core)?;
                assert!(!s.live_core, "auto resolves to exact rows");
                let plan = QwenMoe::new(&model, &s, make_budgets(), &expert, &core, vec![0, 0], BlasHead::TensorLt)?;
                let solved = plan.admit()?;
                let exec = plan.execution(&solved)?;
                let admitted: Vec<u64> = exec.graph_reserves.iter().map(|r| r.bytes).collect();
                assert_eq!(admitted, vec![exp_mib[0] << 20, exp_mib[1] << 20], "C={sequences} ctx={ctx} chunk={chunk} mtp={mtp}");

                // Feed the exact admitted reserves into the runtime engine (`mod.rs:2929` contract).
                let halves = |rank: usize| {
                    (0..LAYERS)
                        .map(|layer| Qwen4Layer::stand_in(devices[rank], cfg.attention[layer], true))
                        .collect::<Result<Vec<_>>>()
                };
                let one = |rank: usize| Allocation::new(devices[rank], 64 << 20, crate::shared::memory::TEST);
                let weights = Qwen4Weights {
                    layers: halves(0)?,
                    peer_layers: halves(1)?,
                    mixer: [one(0)?, one(0)?, one(0)?],
                    head: Qwen4Head::Bf16(one(0)?),
                    mtp: None,
                };
                let source = crate::shared::token_io::EmbedSource {
                    path: embed_path.clone(),
                    offset: 0,
                    vocab: cfg.vocab_size,
                    hidden: cfg.hidden,
                    snapshot: None,
                    tensor_name: "embedding".into(),
                };
                let (embedding, ()) = devices[0].run(|| {
                    TokenEmbedding::load(&library, source, crate::shared::token_io::EmbedPlacement::Gpu, || Ok(()))
                })?;
                let ranks = [
                    (devices[0], &programs[0], Rc::clone(&streams[0])),
                    (devices[1], &programs[1], Rc::clone(&streams[1])),
                ];
                let mut engine = Qwen4Engine::new_placed_with_decode_rows(
                    &library,
                    cfg.clone(),
                    weights,
                    None,
                    &[],
                    &ranks,
                    ctx as usize,
                    PREFILL,
                    None,
                    128,
                    SLOTS,
                    DECODE_ROWS,
                    cuteafd_core::GqaRowServingLayout::Fp8,
                    embedding,
                )?;
                engine.use_graphs = true;
                engine.moe_graph_reserves = Some(exec.graph_reserves);
                engine.configure_buckets(DecodeGraphBuckets::Auto, s.live_core, None)?;
                assert!(!engine.bucketed);
                let runtime = engine.configure_graph_cache()?;
                assert_eq!(runtime, admitted, "planner vs runtime mismatch at C={sequences} ctx={ctx} mtp={mtp}");
            }

            // Explicit `DECODE_GRAPH_BUCKETS=on` (`live_core = true`, #1679): verify planner <->
            // runtime reserve agreement across 4K, 32K, 64K, and 1M contexts, C=8/16/32/64,
            // plain/MTP, and custom `KV_DECODE_RESERVE_CHUNK`, with `growth_headroom = 24 MiB`.
            for (sequences, ctx, chunk, mtp, exp_mib) in [
                (8u32, 4_096u64, default_chunk, false, [156u64, 156]),
                (16, 4_096, default_chunk, true, [156, 156]),
                (16, 32_768, default_chunk, false, [156, 156]),
                (16, 32_768, 1_024, true, [172, 174]),
                (16, 32_768, default_chunk, true, [212, 216]),
                (16, 65_536, 32_768, true, [240, 242]),
                (16, 1_048_576, default_chunk, true, [280, 284]),
                (32, 32_768, default_chunk, true, [240, 242]),
                (64, 1_048_576, default_chunk, true, [358, 364]),
            ] {
                let mut s = Shape {
                    embedding_home: cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(0),
                    attention: AttentionPlacement::Heads,
                    rtx: 2,
                    sparks: 0,
                    onboard: Some(40),
                    mtp,
                    mtp_on_sparks: false,
                    graphs: true,
                    live_core: false,
                    prefill_rows: 4096,
                    prefill_waves: 1,
                    decode_rows: DECODE_ROWS,
                    separate_prefill_slot: true,
                    context_pin: Some(ctx),
                    sequences,
                    retained_marks: 4,
                    mark_ring_bytes: 0,
                    pool_pin: None,
                    resident_weight_limit: None,
                    host_cache_bytes: Some(0),
                    mount_mode: MountMode::DirectMount,
                    kv_format: cuteafd_core::GqaRowServingLayout::Fp8,
                    decode_reserve_chunk: chunk,
                };
                model.resolve_live_core(&mut s, BucketsMode::On, true, true, false, &expert, &core)?;
                assert!(s.live_core, "explicit on must enable live_core");
                let plan = QwenMoe::new(&model, &s, make_budgets(), &expert, &core, vec![0, 0], BlasHead::TensorLt)?;
                let solved = plan.admit()?;
                let exec = plan.execution(&solved)?;
                let admitted: Vec<u64> = exec.graph_reserves.iter().map(|r| r.bytes).collect();
                assert_eq!(admitted, vec![exp_mib[0] << 20, exp_mib[1] << 20], "live C={sequences} ctx={ctx} chunk={chunk} mtp={mtp}");
                assert!(exec.graph_reserves.iter().all(|r| r.growth_headroom == Some(24 << 20)));

                let halves = |rank: usize| {
                    (0..LAYERS)
                        .map(|layer| Qwen4Layer::stand_in(devices[rank], cfg.attention[layer], true))
                        .collect::<Result<Vec<_>>>()
                };
                let one = |rank: usize| Allocation::new(devices[rank], 64 << 20, crate::shared::memory::TEST);
                let weights = Qwen4Weights {
                    layers: halves(0)?,
                    peer_layers: halves(1)?,
                    mixer: [one(0)?, one(0)?, one(0)?],
                    head: Qwen4Head::Bf16(one(0)?),
                    mtp: None,
                };
                let source = crate::shared::token_io::EmbedSource {
                    path: embed_path.clone(),
                    offset: 0,
                    vocab: cfg.vocab_size,
                    hidden: cfg.hidden,
                    snapshot: None,
                    tensor_name: "embedding".into(),
                };
                let (embedding, ()) = devices[0].run(|| {
                    TokenEmbedding::load(&library, source, crate::shared::token_io::EmbedPlacement::Gpu, || Ok(()))
                })?;
                let ranks = [
                    (devices[0], &programs[0], Rc::clone(&streams[0])),
                    (devices[1], &programs[1], Rc::clone(&streams[1])),
                ];
                let mut engine = Qwen4Engine::new_placed_with_decode_rows(
                    &library,
                    cfg.clone(),
                    weights,
                    None,
                    &[],
                    &ranks,
                    ctx as usize,
                    PREFILL,
                    None,
                    128,
                    SLOTS,
                    DECODE_ROWS,
                    cuteafd_core::GqaRowServingLayout::Fp8,
                    embedding,
                )?;
                engine.use_graphs = true;
                engine.moe_graph_reserves = Some(exec.graph_reserves);
                engine.configure_buckets(DecodeGraphBuckets::On, s.live_core, None)?;
                assert!(engine.bucketed);
                let runtime = engine.configure_graph_cache()?;
                assert_eq!(runtime, admitted, "live planner vs runtime mismatch at C={sequences} ctx={ctx} mtp={mtp}");
            }
            Ok(())
        })
    }
}
