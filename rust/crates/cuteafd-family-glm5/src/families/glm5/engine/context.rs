//! GLM 5.3 token-split (`context`) attention (PLAN.md "v3 attention placement
//! without latent replication", sections 1-3; K3). Projections stay
//! head-split; each 64-row page of the latent and index caches lives once:
//! logical page `j` on GPU `j mod 2`, at local page `id >> 1` of its parity
//! pool id (`RefPagePool::parity`). The residual is replicated after every
//! layer exactly as under `heads`.
//!
//! **Decode/verify**, per layer on both GPUs in queue order (the schedule
//! `order::fixtures::context_decode` checks): the producer writes each row's
//! record only on its page's owner (elsewhere the slot is this GPU's scratch
//! row) and this GPU's heads' absorbed query straight into its half of the
//! assembled exchange query; push q. Full-indexer layers score this GPU's
//! pages through each row's compact half table; push candidates, wait the
//! peer's, merge into the global top-k by (score desc, logical asc) keeping
//! this GPU's picks as physical local slots (the selection the layer's
//! shared-indexer layers reuse). Wait q; the sparse MLA partial of the peer's
//! heads over the local selection, push it; this GPU's heads; wait the peer's
//! partial of them; `lse_combine2` in GPU0, GPU1 order into the head-split
//! attention output; `glm2_o` and the attention all-reduce as under `heads`.
//!
//! **Prefill** gathers: per layer each GPU copies every history page's records
//! (and index pages on full-indexer layers) into a contiguous staging view at
//! its logical index, its own pages locally, the peer's through peer reads,
//! whole pages; the producers write the chunk's rows at their logical slots
//! there; the unchanged head-split programs read the staging through an
//! identity page table, so the top-k's (score, logical) selection, its slot
//! order and every record are those of `heads`; then the chunk's rows on this
//! GPU's pages are copied into its pool. Goldens and exact prefix restores
//! therefore do not depend on chunking or ownership.
//!
//! **Tables.** A step's per-rank tables (slots, compact half tables, shard
//! lengths, gather lists, commit blocks) are uploaded once at the step's start,
//! after both streams drained (as the head split's `peer_tables` does), so no
//! queued kernel ever reads a table the host rewrites.
use super::*;
use crate::shared::peer_split::context::{local_pages, page_owner, shard_rows, ContextExchange};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader::placement::families::glm5::{context_buffers_rows, context_commit_pages, context_gather,
    context_workspace_rows, record_page_bytes, GlmContext};

/// Bytes of an index page (64 x 128 E4M3 keys, then 64 FP32 scales).
const INDEX_KEYS: usize = PAGE_ROWS * 128;

/// One GPU's context buffers, in the order and sizes `glm5::context_workspace`
/// gives the solver (each with the engine's 256-byte floor), then staging.
pub(super) struct ContextRank<'a> {
    /// Scored top-k output: FP32 scores, then i32 logical indices, `[64, K]` each.
    candidates: Dev<'a>,
    /// This GPU's heads' and the peer's heads' partials: BF16 `[64, H/2, 512]`, then FP32 LSE.
    own: Dev<'a>,
    peer: Dev<'a>,
    topk_scratch: Dev<'a>,
    partial_scratch: Dev<'a>,
    /// Compact local-page lists of a prefill's history: GPU0's pages, then GPU1's.
    gather: Dev<'a>,
    /// Per prefill lane: records, index keys and index scales, each as `[src | dst | bytes]` u64.
    commit: Vec<Dev<'a>>,
    /// Two layer-parity views: `[pages, 64 x record]` records (the widest record over the
    /// layers; each layer views its own pitch), then `[pages, 8448]` index pages.
    staging: [Dev<'a>; 2],
}

/// Both GPUs' context buffers, the exchange and the per-GPU programs.
pub(super) struct GlmContextSplit<'a> {
    admitted_pages: i32,
    charged_extent: u64,
    ranks: [ContextRank<'a>; 2],
    /// Dropped before the head split's exchange (it borrows its abort words).
    pub exchange: ContextExchange<'a>,
    /// Logical pages one staging view holds: the compiled extent's.
    staging_pages: usize,
    /// Per record contract (`cfg.attention_kinds()` order), per GPU, one immutable partial
    /// recipe for each head range (`m64`, and `m128` when wide decode is active).
    pub(super) partial: Vec<[[String; 2]; 2]>,
    pub(super) partial_wide: Option<Vec<[[String; 2]; 2]>>,
    /// `lse_combine2`'s sink operand (unused without a sink; GLM 5.3 has none).
    sink: [Dev<'a>; 2],
}

/// A view of `bytes` at `offset` inside `dev`.
fn view(dev: &Dev<'_>, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    ensure!(offset + bytes <= dev.buffer.bytes, "view of {bytes} B at {offset} past a {} B buffer", dev.buffer.bytes);
    Ok(GlmEngine::region(dev.buffer, offset, bytes))
}

impl<'a> GlmContextSplit<'a> {
    /// Allocates both GPUs' context buffers and the exchange for `engine` (whose peer is
    /// attached) over `extent` tokens; `abort`: the head split's terminal abort words.
    pub fn new(engine: &GlmEngine<'a>, context: GlmContext, extent: usize, manifest: &serde_json::Value,
        abort: Option<[*const u32; 2]>) -> Result<Self> {
        let cfg = &engine.cfg;
        let (rows, lanes, decode_rows) = (engine.prefill_rows as u64, engine.prefill_lanes as u64, engine.decode_rows as u64);
        let buffers = context_buffers_rows(cfg, extent as u64, rows, decode_rows, lanes, context);
        let ranks = [RankDevice { device: engine.device, stream: engine.stream_of(0) },
            RankDevice { device: engine.peer()?.device, stream: engine.stream_of(1) }];
        let exchange = ContextExchange::new(engine.library, ranks, &buffers, abort)?;
        ensure!(exchange.heads() == cfg.heads / 2 && exchange.topk() == cfg.index_topk, "context exchange geometry");
        let staging_pages = extent.div_ceil(PAGE_ROWS);
        let list = context_workspace_rows(cfg, extent as u64, rows, decode_rows, lanes, context);
        let kinds = cfg.attention_kinds();
        let mut partial: Vec<[[String; 2]; 2]> = vec![Default::default(); kinds.len()];
        let mut partial_wide = (engine.decode_rows > DECODE_ROWS).then(|| vec![Default::default(); kinds.len()]);
        let rank = |rank: usize, partial: &mut Vec<[[String; 2]; 2]>, partial_wide: &mut Option<Vec<[[String; 2]; 2]>>| -> Result<(ContextRank<'a>, Dev<'a>)> {
            engine.on(rank, || {
                let sms = engine.library.sm_count()?;
                for (kind, slots) in kinds.iter().zip(partial.iter_mut()) {
                    for (slot, begin) in slots[rank].iter_mut().zip([0, cfg.heads / 2]) {
                        *slot = cuteafd_core::coordinator_programs::attention_partial_program_of(
                            manifest, cfg.program_family(), kind, "", begin, DECODE_ROWS, sms, &engine.attention_plan)?;
                    }
                }
                if let Some(wide) = partial_wide.as_mut() {
                    for (kind, slots) in kinds.iter().zip(wide.iter_mut()) {
                        for (slot, begin) in slots[rank].iter_mut().zip([0, cfg.heads / 2]) {
                            *slot = cuteafd_core::coordinator_programs::attention_partial_program_of(
                                manifest, cfg.program_family(), kind, "", begin, WIDE_DECODE_ROWS, sms, &engine.attention_plan)?;
                        }
                    }
                }
                let _scope = cuteafd_ffi::memory_ledger::scope("context-workspace");
                let mut allocations = list.iter().map(|&(_, bytes)| engine.alloc(bytes as usize))
                    .collect::<Result<Vec<_>>>()?.into_iter();
                let mut next = || allocations.next().context("context workspace list");
                let (candidates, own, peer, topk_scratch, partial_scratch, gather) =
                    (next()?, next()?, next()?, next()?, next()?, next()?);
                let commit = (0..lanes).map(|_| next()).collect::<Result<Vec<_>>>()?;
                let half = staging_pages.div_ceil(2);
                for owner in 0..2 {
                    // SAFETY: each full owner region and stream live with this split.
                    unsafe { engine.library.reserve_h2d_ordered(
                        view(&gather, owner * half * 4, half * 4)?, engine.stream_of(rank))?; }
                }
                for table in &commit {
                    // SAFETY: each lane's whole commit destination lives with this split.
                    unsafe { engine.library.reserve_h2d_ordered(table.buffer, engine.stream_of(rank))?; }
                }
                if let Some(tile) = context.selector_tile {
                    let admitted = cuteafd_core::coordinator_programs::scored_decode::admitted_pages(extent as u64, PAGE_ROWS as u64);
                    ensure!(topk_scratch.buffer.bytes as u64 == tile.bytes(admitted)?,
                        "captured selector tile differs from charged allocation");
                }
                engine.library.cuda_zero_bytes(topk_scratch.buffer, topk_scratch.buffer.bytes)?;
                let view = staging_pages * (record_page_bytes(cfg) as usize + INDEX_PAGE_BYTES);
                let staging = [engine.alloc_tagged(view, Tag::staging("glm/context-staging"))?,
                    engine.alloc_tagged(view, Tag::staging("glm/context-staging"))?];
                // The sink operand is never read (no sink): a 256-byte floor allocation, uncharged.
                let sink = engine.alloc(0)?;
                Ok((ContextRank { candidates, own, peer, topk_scratch, partial_scratch, gather, commit, staging }, sink))
            })
        };
        let (r0, s0) = rank(0, &mut partial, &mut partial_wide)?;
        let (r1, s1) = rank(1, &mut partial, &mut partial_wide)?;
        Ok(Self { charged_extent: extent as u64, admitted_pages: cuteafd_core::coordinator_programs::scored_decode::admitted_pages(
            extent as u64, PAGE_ROWS as u64).try_into()?, ranks: [r0, r1], exchange, staging_pages, partial, partial_wide, sink: [s0, s1] })
    }

    pub(super) fn partial_program(&self, kind: usize, rank: usize, cap: &str, heads_rank: usize) -> Result<&str> {
        let table = if cap == "m128" {
            self.partial_wide.as_ref().context("wide context split partial programs not bound")?
        } else {
            &self.partial
        };
        Ok(&table[kind][rank][heads_rank])
    }

    pub(super) fn allocation_receipts(&self, engine: &GlmEngine<'_>)
        -> Result<Vec<cuteafd_loader::placement::planner::Receipt>> {
        use super::allocation::Census;
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader::placement::planner::{Allocation, CoordinatorDevices, Lifetime, Location, Receipt};
        let mut out = Vec::new();
        let physical_devices = engine.census_physical_devices()?;
        let devices = CoordinatorDevices::new(&physical_devices)?;
        let storage = self.exchange.allocation_buffers();
        for (rank, r) in self.ranks.iter().enumerate() {
            let mut census = Census {
                prefix: format!("glm.exchange.rank.{rank}"), receipts: Vec::new(),
                devices, rank: u8::try_from(rank)?,
            };
            for (name, buffer, category) in [
                ("exchange", storage[rank], Category::Transport),
                ("candidates", r.candidates.buffer, Category::Workspace),
                ("own", r.own.buffer, Category::Workspace),
                ("peer", r.peer.buffer, Category::Workspace),
                ("topk_scratch", r.topk_scratch.buffer, Category::Workspace),
                ("partial_scratch", r.partial_scratch.buffer, Category::Workspace),
                ("gather", r.gather.buffer, Category::Workspace),
                ("sink", self.sink[rank].buffer, Category::Workspace),
            ] {
                census.record(&format!("context.{name}"), buffer, Lifetime::TARGET, category, "GLM exchanges")?;
            }
            let mut uploads = Vec::new();
            for (lane, table) in r.commit.iter().enumerate() {
                census.record(&format!("context.commit.{lane}"), table.buffer, Lifetime::TARGET,
                    Category::Workspace, "GLM exchanges")?;
                uploads.push((format!("commit.{lane}"), table.buffer));
            }
            for (parity, staging) in r.staging.iter().enumerate() {
                census.record(&format!("context.staging.{parity}"), staging.buffer, Lifetime::TARGET,
                    Category::Workspace, "GLM exchanges")?;
                let half = self.staging_pages.div_ceil(2);
                uploads.push((format!("gather.{parity}"), view(&r.gather, parity * half * 4, half * 4)?));
            }
            for (name, destination) in uploads {
                let Some(actual) = engine.library.ordered_h2d_staging_buffer(destination, engine.stream_of(rank))? else { continue };
                census.receipts.push(Receipt {
                    allocation: Allocation::buffer(format!("{}.context.upload.{name}", census.prefix),
                        Location::PINNED, actual.bytes as u64, Lifetime::TARGET, Category::Staging, "GLM exchanges"),
                    address: actual.ptr as u64,
                });
            }
            out.extend(census.receipts);
        }
        Ok(out)
    }

    /// Bytes this split allocated on each GPU beside the exchange (the solver's
    /// "context workspace" + "context staging").
    pub fn bytes(&self) -> [usize; 2] {
        self.ranks.each_ref().map(|r| [&r.candidates, &r.own, &r.peer, &r.topk_scratch, &r.partial_scratch, &r.gather]
            .into_iter().chain(&r.commit).chain(&r.staging).map(|d| d.buffer.bytes).sum())
    }
}

/// What a context prefill unit does per GPU at each layer: the history pages it gathers
/// (`[own, peer]` lengths, uploaded in `gather`), and the commit block count.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ContextUnit {
    pub history: usize,
    pub shards: [usize; 2],
    /// Source-pool pages including this unit's rows, for layers borrowing latent KV.
    pub source_shards: [usize; 2],
    pub commits: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefillSource {
    slot: usize,
    record_bytes: usize,
    shards: [usize; 2],
}

fn prefill_source(cfg: &GlmDsaConfig, index: usize, unit: ContextUnit) -> PrefillSource {
    let source = cfg.kv_source(index);
    PrefillSource { slot: source % 2, record_bytes: cfg.record_bytes(source),
        shards: if source == index { unit.shards } else { unit.source_shards } }
}

/// [`GlmEngine::record_contracts`].
fn record_contracts(cfg: &GlmDsaConfig) -> Vec<usize> {
    let mut out: Vec<usize> = (0..cfg.layers).map(|l| cfg.record_bytes(l)).collect();
    out.sort_unstable_by(|a, b| b.cmp(a));
    out.dedup();
    out
}

impl<'a> GlmEngine<'a> {
    /// Record row bytes of each record contract (`cfg.attention_kinds()` order).
    fn record_contracts(&self) -> Vec<usize> { record_contracts(&self.cfg) }

    /// Local pool pages per GPU (the scratch page follows them): half the logical ids under
    /// context, all of them otherwise.
    pub(super) fn local_pages(&self) -> usize {
        if self.context_mode.is_some() { self.pages / 2 } else { self.pages }
    }

    /// `rank`'s copy of a step's tables under context ([`rank_tables`]).
    pub(super) fn rank_tables(&self, tables: &StepTables, rank: usize) -> Result<StepTables> {
        rank_tables(tables, rank, self.pages)
    }

    /// Uploads a prefill unit's gather lists and commit blocks for `rank`, queued on its
    /// stream (earlier units' and steps' queued kernels keep reading their own lists until
    /// the stream reaches these copies). The unit gathers the pages holding rows
    /// `[0, gather)` (0: the step's first lane gathers for every lane) and commits rows
    /// `[start, start + rows)` of `pages` (the sequence's page ids).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn context_prefill_tables(&self, rank: usize, lane: usize, gather: usize, start: usize, rows: usize,
        pages: &[u32]) -> Result<ContextUnit> {
        let upload = |buffer: CuteafdDeviceBuffer, bytes: &[u8]| -> Result<()> {
            // SAFETY: a live buffer of this rank; the helper keeps the pinned source
            // until the stream passes the copy and orders it after earlier work.
            self.on(rank, || unsafe { self.library.copy_h2d_ordered(buffer, bytes, self.stream_of(rank)) })
        };
        let split = self.context.as_ref().context("context split")?;
        let own = &split.ranks[rank];
        ensure!((start + rows).div_ceil(PAGE_ROWS) <= pages.len(), "prefill past the sequence's pages");
        // Gathered pages include a partial tail (a restore's copied tail page continues
        // inside the chunk's first page: its earlier rows are history).
        let history = gather.div_ceil(PAGE_ROWS);
        let half = split.staging_pages.div_ceil(2);
        let mut shards = [0; 2];
        let mut source_shards = [0; 2];
        for owner in 0..2 {
            shards[owner] = local_pages(&pages[..history], owner)?.len();
            // History is a prefix of this list. Borrowers also need the current rows,
            // already committed by their source before its attention publication.
            let local = local_pages(&pages[..(start + rows).div_ceil(PAGE_ROWS)], owner)?;
            source_shards[owner] = local.len();
            if !local.is_empty() {
                // The owner's whole list region: ordered uploads size their staging
                // once per destination and never regrow it mid-call.
                upload(view(&own.gather, owner * half * 4, half * 4)?, bytes_of(&local))?;
            }
        }
        let limit = context_commit_pages(self.prefill_rows as u64) as usize;
        let (table, commits) = commit_blocks(&self.record_contracts(), rank, start, rows, pages, limit)?;
        let commit = own.commit.get(lane).context("commit lane")?;
        upload(commit.buffer, bytes_of(&table))?;
        Ok(ContextUnit { history, shards, source_shards, commits })
    }

    /// Decode attention of layer `index` on `rank` under context (module docs); leaves the
    /// rank's head-split o_proj partial in `delta`, as [`Self::attention_on`] does.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn context_decode_attention(&self, rank: usize, w: &Workspace<'_>, index: usize,
        layer: &GlmLayer<'_>, rows: Scalar, t: usize, cap: &str, tables: &StepTables) -> Result<()> {
        use crate::shared::peer_split::attention::{context_decode, Candidates, ContextKernels, Partial, Query};
        struct Bindings<'e, 'a, 'w, 'l, 'c> {
            engine: &'e GlmEngine<'a>, w: &'e Workspace<'w>, layer: &'e GlmLayer<'l>,
            tables: &'e StepTables, rank: usize, index: usize, rows: Scalar, t: usize, cap: &'c str,
        }
        impl ContextKernels for Bindings<'_, '_, '_, '_, '_> {
            fn produce(&mut self) -> Result<Query> {
                let e = self.engine;
                let (kv, _, _) = e.rank_caches(self.rank, self.index);
                if e.cfg.variant.ml4().is_some() {
                    // A latent-sharing layer holds no `kv_a`: it writes no record.
                    e.ml4_core_producer(self.rank, self.w, self.index, self.layer, scalar_rows(self.rows)?, self.cap,
                        kv.buffer, self.w.query.buffer.ptr, false)?;
                } else {
                    e.producer(self.rank, self.w, self.index, self.layer, self.rows, self.cap, kv.buffer, self.w.query.buffer.ptr)?;
                }
                // Each layer's own latent width (576, or 512 on NoPE layers): the assembled
                // [rows, 64, latent] query the layer's partial reads.
                let half = e.cfg.heads / 2 * e.cfg.latent_dim(self.index) * 2;
                Ok(Query { values: self.w.query.buffer.ptr, row_pitch: half,
                    width: (!e.cfg.variant.is_glm()).then_some(half) })
            }
            fn score(&mut self) -> Result<Option<Candidates>> {
                let (e, w, rank) = (self.engine, self.w, self.rank);
                let (_, cache, _) = e.rank_caches(rank, self.index);
                let Some(cache) = cache else { return Ok(None) };
                let own = &e.context.as_ref().context("context split")?.ranks[rank];
                e.index_producer(rank, w, self.index, self.layer, self.rows, self.cap, cache.buffer)?;
                let admitted = e.context.as_ref().context("context split")?.admitted_pages;
                ensure!(admitted as u64 == cuteafd_core::coordinator_programs::scored_decode::admitted_pages(
                    e.context.as_ref().context("context split")?.charged_extent, 64), "selector deployment capacity changed after admission");
                let k = e.cfg.index_topk;
                let candidates = Candidates { scores: own.candidates.buffer.ptr,
                    indices: view(&own.candidates, e.decode_rows * k * 4, self.t * k * 4)?.ptr };
                let width = Scalar::I32(self.tables.table_stride as i32);
                e.run_on(rank, &e.family_program(&format!("scored_index_topk_decode_{}", self.cap)), &[("q", w.q_fp8.buffer.ptr),
                    ("weights", w.head_weights.buffer.ptr), ("cache", cache.buffer.ptr),
                    ("table", w.page_table.buffer.ptr), ("lengths", w.cache_lengths.buffer.ptr),
                    ("indices", candidates.indices.cast_mut()), ("scores", candidates.scores.cast_mut()),
                    ("scratch", own.topk_scratch.buffer.ptr)],
                    &[self.rows, width, width, Scalar::I32(2), Scalar::I32(rank as i32),
                        Scalar::I32(admitted)])?;
                Ok(Some(candidates))
            }
            fn merge(&mut self, scores: *mut c_void, indices: *mut c_void) -> Result<()> {
                let (e, w, rank) = (self.engine, self.w, self.rank);
                let own = &e.context.as_ref().context("context split")?.ranks[rank];
                let k = e.cfg.index_topk;
                e.run_on(rank, &e.family_program("dsa_candidate_merge"), &[("scores", scores), ("indices", indices),
                    ("out_scores", own.candidates.buffer.ptr),
                    ("out_indices", view(&own.candidates, e.decode_rows * k * 4, self.t * k * 4)?.ptr),
                    ("table", w.page_table.buffer.ptr), ("local_slots", w.indices.buffer.ptr),
                    ("local_lengths", w.lengths.buffer.ptr)],
                    &[self.rows, Scalar::I32(self.tables.table_stride as i32), Scalar::I32(rank as i32)])
            }
            fn partial(&mut self, query: *mut c_void, heads_rank: usize) -> Result<Partial> {
                let (e, w, rank) = (self.engine, self.w, self.rank);
                let split = e.context.as_ref().context("context split")?;
                let own = &split.ranks[rank];
                let out = if heads_rank == rank { &own.own } else { &own.peer };
                let heads = e.cfg.heads / 2;
                let lse = view(out, e.decode_rows * heads * 512 * 2, self.t * heads * 4)?.ptr;
                let (kv, _, _) = e.rank_caches(rank, self.index);
                let kind = e.cfg.attention_kinds().iter().position(|k| *k == e.cfg.attention_kind(self.index))
                    .context("layer record contract")?;
                e.run_on(rank, split.partial_program(kind, rank, self.cap, heads_rank)?, &[("q", query), ("cache", kv.buffer.ptr),
                    ("indices", w.indices.buffer.ptr), ("lengths", w.lengths.buffer.ptr),
                    ("extra_cache", kv.buffer.ptr), ("extra_indices", w.indices.buffer.ptr),
                    ("extra_lengths", w.lengths.buffer.ptr), ("out", out.buffer.ptr), ("lse", lse),
                    ("scratch", own.partial_scratch.buffer.ptr)], &[self.rows])?;
                Ok(Partial { values: out.buffer.ptr, lse })
            }
            fn combine(&mut self, [first, second]: [Partial; 2]) -> Result<()> {
                let e = self.engine;
                let split = e.context.as_ref().context("context split")?;
                e.run_on(self.rank, &e.family_program("lse_combine2"), &[("o0", first.values), ("l0", first.lse),
                    ("o1", second.values), ("l1", second.lse), ("sink", split.sink[self.rank].buffer.ptr),
                    ("out", self.w.attn.buffer.ptr)], &[self.rows])
            }
        }
        let split = self.context.as_ref().context("context split")?;
        context_decode(&split.exchange, rank, index, 0, t,
            &mut Bindings { engine: self, w, layer, tables, rank, index, rows, t, cap })?;
        self.o_proj(rank, w, layer, cap, rows)
    }

    /// Rank-local decode attention phases for `engine/local_graph.rs` (`glm5.decode_local`):
    /// identical kernels and operand order as `context_decode_attention`, with every
    /// `ContextExchange` push/wait moved outside CUDA graph capture.
    pub(super) fn context_local_slot(&self, index: usize) -> usize {
        crate::shared::peer_split::context::slot(index, 0)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn context_local_produce_score(&self, rank: usize, w: &Workspace<'_>, index: usize,
        layer: &GlmLayer<'_>, rows: Scalar, t: usize, cap: &str, tables: &StepTables) -> Result<()> {
        let (kv, cache, _) = self.rank_caches(rank, index);
        if self.cfg.variant.ml4().is_some() {
            self.ml4_core_producer(rank, w, index, layer, scalar_rows(rows)?, cap,
                kv.buffer, w.query.buffer.ptr, false)?;
        } else {
            self.producer(rank, w, index, layer, rows, cap, kv.buffer, w.query.buffer.ptr)?;
        }
        let Some(cache) = cache else { return Ok(()) };
        let split = self.context.as_ref().context("context split")?;
        let own = &split.ranks[rank];
        self.index_producer(rank, w, index, layer, rows, cap, cache.buffer)?;
        let admitted = split.admitted_pages;
        ensure!(admitted as u64 == cuteafd_core::coordinator_programs::scored_decode::admitted_pages(
            split.charged_extent, 64), "selector deployment capacity changed after admission");
        let k = self.cfg.index_topk;
        let indices = view(&own.candidates, self.decode_rows * k * 4, t * k * 4)?.ptr;
        let width = Scalar::I32(tables.table_stride as i32);
        self.run_on(rank, &self.family_program(&format!("scored_index_topk_decode_{cap}")), &[("q", w.q_fp8.buffer.ptr),
            ("weights", w.head_weights.buffer.ptr), ("cache", cache.buffer.ptr),
            ("table", w.page_table.buffer.ptr), ("lengths", w.cache_lengths.buffer.ptr),
            ("indices", indices), ("scores", own.candidates.buffer.ptr),
            ("scratch", own.topk_scratch.buffer.ptr)],
            &[rows, width, width, Scalar::I32(2), Scalar::I32(rank as i32), Scalar::I32(admitted)])
    }

    pub(super) fn context_local_push_query(&self, rank: usize, w: &Workspace<'_>, index: usize,
        slot: usize, t: usize) -> Result<()> {
        let split = self.context.as_ref().context("context split")?;
        let half = self.cfg.heads / 2 * self.cfg.latent_dim(index) * 2;
        if !self.cfg.variant.is_glm() {
            split.exchange.push_query_width(rank, slot, w.query.buffer.ptr, half, t, half)
        } else {
            split.exchange.push_query(rank, slot, w.query.buffer.ptr, half, t)
        }
    }

    pub(super) fn context_local_wait_query(&self, rank: usize, slot: usize) -> Result<*mut c_void> {
        self.context.as_ref().context("context split")?.exchange.wait_query(rank, slot)
    }

    pub(super) fn context_local_push_candidates(&self, rank: usize, slot: usize, t: usize) -> Result<()> {
        let split = self.context.as_ref().context("context split")?;
        let own = &split.ranks[rank];
        let k = self.cfg.index_topk;
        let indices = view(&own.candidates, self.decode_rows * k * 4, t * k * 4)?.ptr;
        split.exchange.push_candidates(rank, slot, own.candidates.buffer.ptr, indices, t)
    }

    pub(super) fn context_local_wait_candidates(&self, rank: usize, slot: usize)
        -> Result<(*mut c_void, *mut c_void)> {
        self.context.as_ref().context("context split")?.exchange.wait_candidates(rank, slot)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn context_local_merge_and_partials(&self, rank: usize, w: &Workspace<'_>, index: usize,
        rows: Scalar, t: usize, cap: &str, tables: &StepTables, peer_scores: *mut c_void, peer_indices: *mut c_void,
        assembled_query: *mut c_void) -> Result<()> {
        let split = self.context.as_ref().context("context split")?;
        let own = &split.ranks[rank];
        let k = self.cfg.index_topk;
        self.run_on(rank, &self.family_program("dsa_candidate_merge"), &[("scores", peer_scores),
            ("indices", peer_indices), ("out_scores", own.candidates.buffer.ptr),
            ("out_indices", view(&own.candidates, self.decode_rows * k * 4, t * k * 4)?.ptr),
            ("table", w.page_table.buffer.ptr), ("local_slots", w.indices.buffer.ptr),
            ("local_lengths", w.lengths.buffer.ptr)],
            &[rows, Scalar::I32(tables.table_stride as i32), Scalar::I32(rank as i32)])?;
        self.context_local_partial(rank, w, index, rows, t, cap, assembled_query, 1 - rank)?;
        self.context_local_partial(rank, w, index, rows, t, cap, assembled_query, rank)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn context_local_partial(&self, rank: usize, w: &Workspace<'_>, index: usize,
        rows: Scalar, t: usize, cap: &str, query: *mut c_void, heads_rank: usize) -> Result<()> {
        let split = self.context.as_ref().context("context split")?;
        let own = &split.ranks[rank];
        let out = if heads_rank == rank { &own.own } else { &own.peer };
        let heads = self.cfg.heads / 2;
        let lse = view(out, self.decode_rows * heads * 512 * 2, t * heads * 4)?.ptr;
        let (kv, _, _) = self.rank_caches(rank, index);
        let kind = self.cfg.attention_kinds().iter().position(|k| *k == self.cfg.attention_kind(index))
            .context("layer record contract")?;
        self.run_on(rank, split.partial_program(kind, rank, cap, heads_rank)?, &[("q", query), ("cache", kv.buffer.ptr),
            ("indices", w.indices.buffer.ptr), ("lengths", w.lengths.buffer.ptr),
            ("extra_cache", kv.buffer.ptr), ("extra_indices", w.indices.buffer.ptr),
            ("extra_lengths", w.lengths.buffer.ptr), ("out", out.buffer.ptr), ("lse", lse),
            ("scratch", own.partial_scratch.buffer.ptr)], &[rows])
    }

    pub(super) fn context_local_push_partial(&self, rank: usize, slot: usize, t: usize) -> Result<()> {
        let split = self.context.as_ref().context("context split")?;
        let own = &split.ranks[rank];
        let heads = self.cfg.heads / 2;
        let lse = view(&own.peer, self.decode_rows * heads * 512 * 2, t * heads * 4)?.ptr;
        split.exchange.push_partial(rank, slot, own.peer.buffer.ptr, lse, t)
    }

    pub(super) fn context_local_wait_partial(&self, rank: usize, slot: usize)
        -> Result<(*mut c_void, *mut c_void)> {
        self.context.as_ref().context("context split")?.exchange.wait_partial(rank, slot)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn context_local_combine_out(&self, rank: usize, w: &Workspace<'_>, layer: &GlmLayer<'_>,
        rows: Scalar, t: usize, cap: &str, received: (*mut c_void, *mut c_void)) -> Result<()> {
        let split = self.context.as_ref().context("context split")?;
        let own = &split.ranks[rank];
        let heads = self.cfg.heads / 2;
        let own_lse = view(&own.own, self.decode_rows * heads * 512 * 2, t * heads * 4)?.ptr;
        let [first, second] = crate::shared::peer_split::context::combine_order(
            rank, (own.own.buffer.ptr, own_lse), received);
        self.run_on(rank, &self.family_program("lse_combine2"), &[("o0", first.0), ("l0", first.1),
            ("o1", second.0), ("l1", second.1), ("sink", split.sink[rank].buffer.ptr),
            ("out", w.attn.buffer.ptr)], &[rows])?;
        self.o_proj(rank, w, layer, cap, rows)
    }

    /// Prefill attention of layer `index` on `rank` under context (module docs): gather the
    /// history into the layer parity's staging view, the head-split programs over it, then
    /// this GPU's chunk rows into its pools. Leaves the o_proj partial in `delta`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn context_prefill_attention(&self, rank: usize, w: &Workspace<'_>, index: usize,
        layer: &GlmLayer<'_>, rows: Scalar, cap: &str, tables: &StepTables, lane: usize, unit: ContextUnit)
        -> Result<()> {
        let split = self.context.as_ref().context("context split")?;
        let own = &split.ranks[rank];
        let source = prefill_source(&self.cfg, index, unit);
        let staging = &own.staging[source.slot];
        // Parity staging may have been overwritten since the source layer. Borrowers
        // re-gather its committed records, including this unit, at the source's pitch.
        let record_bytes = source.record_bytes;
        let widest = record_page_bytes(&self.cfg) as usize;
        let records = view(staging, 0, split.staging_pages * PAGE_ROWS * record_bytes)?;
        let keys = view(staging, split.staging_pages * widest, split.staging_pages * INDEX_PAGE_BYTES)?;
        let kv_gather = context_gather(&self.cfg, self.cfg.attention_kind(self.cfg.kv_source(index)));
        let index_gather = self.family_program("paged_staging_gather_index");
        let (kv, index_cache, _) = self.rank_caches(rank, index);
        let half = split.staging_pages.div_ceil(2);
        for owner in 0..2 {
            let (pool, pool_keys, _) = self.rank_caches(owner, index);
            let gather = |name: &str, pool: *mut c_void, staging: *mut c_void, shard: usize| -> Result<()> {
                if shard == 0 { return Ok(()); }
                let table = view(&own.gather, owner * half * 4, shard * 4)?.ptr;
                self.run_on(rank, name, &[("pool", pool), ("table", table), ("staging", staging)],
                    &[Scalar::I32((shard * PAGE_ROWS) as i32), Scalar::I32(2), Scalar::I32(owner as i32)])
            };
            gather(&kv_gather, pool.buffer.ptr, records.ptr, source.shards[owner])?;
            if let (Some(pool_keys), true) = (pool_keys, index_cache.is_some()) {
                gather(&index_gather, pool_keys.buffer.ptr, keys.ptr, unit.shards[owner])?;
            }
        }
        self.attention_over(rank, w, index, layer, rows, cap, tables, records,
            index_cache.map(|_| keys))?;
        if unit.commits == 0 {
            return Ok(());
        }
        let commit = own.commit.get(lane).context("commit lane")?;
        let limit = context_commit_pages(self.prefill_rows as u64) as usize;
        let list = |kind: usize, part: usize| -> Result<*const c_void> {
            Ok(view(commit, ((kind * 3 + part) * limit) * 8, unit.commits * 8)?.ptr.cast_const())
        };
        let copy = |kind: usize, source: CuteafdDeviceBuffer, pool: &Dev<'_>| -> Result<()> {
            // SAFETY: staging and pool are this GPU's live buffers; each listed block lies inside
            // both (built from the pages in `context_prefill_tables`), and the lists stay unchanged
            // until the next step, which follows a drain of this stream.
            self.on(rank, || unsafe { self.library.cuda_kv_cache_write_blocks_async(source.ptr, pool.buffer.ptr,
                list(kind, 0)?, list(kind, 1)?, list(kind, 2)?, unit.commits, self.stream_of(rank)) })
        };
        // One record plane per record contract, then the index keys and scales. A
        // latent-sharing layer's records are its source's (already committed by that layer).
        let contracts = self.record_contracts();
        let plane = contracts.iter().position(|&bytes| bytes == record_bytes).context("layer record contract")?;
        if self.cfg.owns_kv(index) { copy(plane, records, kv)?; }
        if let Some(index_cache) = index_cache {
            copy(contracts.len(), keys, index_cache)?;
            copy(contracts.len() + 1, keys, index_cache)?;
        }
        Ok(())
    }
}

/// `rank`'s copy of a step's tables under context, over `pages` logical page ids (an even
/// pool: GPU `rank` holds `pages / 2` local pages, then its scratch page). Rows on the
/// peer's pages, and padded rows (slots past the logical pool, `pad_rows`), write this
/// GPU's scratch row. Decode: each row's compact half table (its own pages' local indices,
/// padded with the scratch page) and its shard's row count (0 for padded rows). Prefill:
/// the staging view's identity table, logical slots.
///
/// When `bucket` is `Some(target)`, pre-sizes all output buffers to `target` rows and
/// appends rows `live..target` directly under the AUDIT A8c local-scratch sentinel contract
/// (`positions = 0`, `slots = (pages / 2) * PAGE_ROWS`, `cache_lengths = 0`, `lengths = 0`,
/// `page_table = pages / 2`, `exchange_rows = live`) without cloning an intermediate table.
pub(super) fn rank_tables_bucketed(
    tables: &StepTables,
    rank: usize,
    pages: usize,
    bucket: Option<usize>,
) -> Result<StepTables> {
    if let Some(target) = bucket {
        tables.validate_bucket_padding(target)?;
        let _ = i32::try_from(pages).context("GLM scratch page index overflow")?;
    }
    let local_count = pages / 2;
    let local_scratch = i32::try_from(local_count).context("GLM scratch page index overflow")?;
    let scratch = i64::from(local_scratch) * PAGE_ROWS as i64;
    if !tables.decode {
        return Ok(StepTables {
            segments: tables.segments.clone(),
            decode: false,
            spec: tables.spec,
            positions: tables.positions.clone(),
            slots: tables.positions.clone(),
            page_table: (0..tables.table_width as i32).collect(),
            table_width: tables.table_width,
            table_stride: tables.table_stride,
            cache_lengths: tables.cache_lengths.clone(),
            lengths: tables.lengths.clone(),
            exchange_rows: tables.exchange_rows,
        });
    }
    let live = tables.positions.len();
    let target = bucket.unwrap_or(live);
    let half = tables.table_stride.div_ceil(2);
    let pool_slots = (pages * PAGE_ROWS) as i64;
    let mut positions = Vec::with_capacity(target);
    positions.extend_from_slice(&tables.positions);
    positions.resize(target, 0);
    let mut slots = Vec::with_capacity(target);
    let mut cache_lengths = Vec::with_capacity(target);
    let mut lengths = Vec::with_capacity(target);
    lengths.extend_from_slice(&tables.lengths);
    lengths.resize(target, 0);
    let mut page_table = Vec::with_capacity(target * half);
    for row in 0..live {
        let slot = tables.slots[row];
        let padded = slot >= pool_slots;
        let position = tables.positions[row] as usize;
        slots.push(if !padded && page_owner(position / PAGE_ROWS) == rank {
            ensure!((slot / PAGE_ROWS as i64) as usize % 2 == rank, "row {row}: slot {slot} on the wrong GPU");
            (slot / PAGE_ROWS as i64 >> 1) * PAGE_ROWS as i64 + slot % PAGE_ROWS as i64
        } else { scratch });
        let cached = tables.cache_lengths[row] as usize;
        let local = if padded { Vec::new() } else {
            let used = cached.div_ceil(PAGE_ROWS).min(tables.table_stride);
            let ids: Vec<u32> = tables.page_table[row * tables.table_stride..][..used].iter().map(|&p| p as u32).collect();
            local_pages(&ids, rank)?
        };
        page_table.extend(local.iter().map(|&p| p as i32));
        page_table.extend(std::iter::repeat_n(local_scratch, half - local.len()));
        cache_lengths.push(if padded { 0 } else { shard_rows(cached, PAGE_ROWS, rank) as i32 });
    }
    if target > live {
        slots.resize(target, scratch);
        cache_lengths.resize(target, 0);
        page_table.resize(target * half, local_scratch);
    }
    Ok(StepTables {
        segments: tables.segments.clone(),
        decode: true,
        spec: tables.spec,
        positions,
        slots,
        page_table,
        table_width: tables.table_width.div_ceil(2),
        table_stride: half,
        cache_lengths,
        lengths,
        exchange_rows: tables.exchange_rows,
    })
}

fn rank_tables(tables: &StepTables, rank: usize, pages: usize) -> Result<StepTables> {
    rank_tables_bucketed(tables, rank, pages, None)
}

/// The commit blocks of rows `[start, start + rows)` on `rank`'s pages, staging -> pool: the
/// records of each record contract in `records` (row bytes; GLM's 656, Mistral Large 4's 656
/// and 528), then index keys and index scales, each as `[src | dst | bytes]` lists of `limit`
/// u64 (zero padded); and the block count per kind.
fn commit_blocks(records: &[usize], rank: usize, start: usize, rows: usize, pages: &[u32], limit: usize)
    -> Result<(Vec<u64>, usize)> {
    use crate::shared::peer_split::context::{commit_blocks, CommitPlane};
    let planes: Vec<_> = records.iter().map(|&bytes| (bytes, 0, PAGE_ROWS * bytes))
        .chain([(128, 0, INDEX_PAGE_BYTES), (4, INDEX_KEYS, INDEX_PAGE_BYTES)])
        .map(|(row_bytes, base, unit_bytes)| CommitPlane {
            first: start, rows, rows_per_unit: PAGE_ROWS, row_bytes, base, unit_bytes,
        }).collect();
    let blocks = commit_blocks(rank, pages, &planes, limit)?;
    Ok((blocks.table, blocks.counts[0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A parity pool's ids for logical pages `0..n` (page `j` of parity `j % 2`).
    fn ids(n: usize, base: u32) -> Vec<u32> {
        (0..n as u32).map(|j| 2 * (base + j) + (j & 1)).collect()
    }

    #[test]
    fn borrowers_gather_current_source_rows_after_intervening_formats_with_overlapping_units() -> Result<()> {
        use crate::shared::prefill_pipeline::{run_prefill_units, sequence_units, FfnRoute, PrefillHooks, Unit};
        let mut cfg = GlmDsaConfig::from_hf(&cuteafd_loader::plan::testing::mistral_large4_config())?;
        assert_eq!((cfg.kv_source(39), cfg.record_bytes(35), cfg.record_bytes(37)), (35, 528, 656));
        // A different-parity borrower still selects its source's slot and pitch;
        // this mechanism must not depend on ML4's every-fourth-layer schedule.
        if let cuteafd_loader::families::glm5::GlmVariant::MistralLarge4(ml4) = &mut cfg.variant {
            ml4.kv_sources[40] = 35;
        }
        assert_eq!(prefill_source(&cfg, 40, ContextUnit::default()),
            PrefillSource { slot: 1, record_bytes: 528, shards: [0; 2] });
        struct Hooks {
            cfg: GlmDsaConfig,
            pools: [Vec<u8>; 2],
            staging: [[Vec<u8>; 2]; 2],
            published: [usize; 2],
            live: usize,
            peak: usize,
            checked: Vec<usize>,
        }
        impl PrefillHooks for Hooks {
            type Ticket = ();
            fn route(&self, _: usize) -> FfnRoute { FfnRoute::Spark }
            fn begin_unit(&mut self, _: &Unit) -> Result<()> {
                self.live += 1;
                self.peak = self.peak.max(self.live);
                Ok(())
            }
            fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
                let mut plan = ContextUnit::default();
                let history = unit.rows.start.div_ceil(PAGE_ROWS);
                let current = unit.rows.end.div_ceil(PAGE_ROWS);
                for rank in 0..2 {
                    plan.shards[rank] = (rank..history).step_by(2).count();
                    plan.source_shards[rank] = (rank..current).step_by(2).count();
                }
                let source = prefill_source(&self.cfg, layer, plan);
                if layer == 35 {
                    // Both stream-local commits precede the source attention's
                    // projection push/wait, which publishes them to the other rank.
                    for rank in 0..2 {
                        assert!(self.published[rank] >= unit.rows.start);
                        for row in unit.rows.clone() {
                            let value = (row / PAGE_ROWS + 1) as u8;
                            self.pools[rank][row * 528..(row + 1) * 528].fill(value);
                        }
                        self.published[rank] = unit.rows.end;
                    }
                } else if layer == 37 {
                    // Same parity as 35/39, but a different record format.
                    assert_eq!(source.record_bytes, 656);
                    for rank in 0..2 { self.staging[rank][source.slot].fill(0xff); }
                } else if layer == 39 {
                    assert_eq!((source.slot, source.record_bytes), (35 % 2, 528));
                    assert_eq!(source.shards.iter().sum::<usize>(), current);
                    assert!(source.shards.iter().sum::<usize>() > plan.shards.iter().sum::<usize>());
                    for rank in 0..2 {
                        // The real hook publishes source commits on BOTH ranks
                        // before either rank can advance this unit past layer 35.
                        assert!(self.published.iter().all(|&end| end >= unit.rows.end));
                        let records = &mut self.staging[rank][source.slot];
                        for row in 0..unit.rows.end {
                            let owner = page_owner(row / PAGE_ROWS);
                            records[row * 528..(row + 1) * 528]
                                .copy_from_slice(&self.pools[owner][row * 528..(row + 1) * 528]);
                            assert!(records[row * 528..(row + 1) * 528].iter()
                                .all(|&v| v == (row / PAGE_ROWS + 1) as u8));
                        }
                    }
                    self.checked.push(unit.index);
                }
                Ok(())
            }
            fn local_ffn(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn send_experts(&mut self, _: usize, _: &Unit) -> Result<()> { Ok(()) }
            fn land_experts(&mut self, _: usize, _: &Unit, _: ()) -> Result<()> { Ok(()) }
            fn end_unit(&mut self, _: &Unit) -> Result<()> { self.live -= 1; Ok(()) }
            fn commit_unit(&mut self, _: &Unit) -> Result<()> { Ok(()) }
        }
        let units = sequence_units(4 * PAGE_ROWS, PAGE_ROWS, 3, 40)?;
        let mut hooks = Hooks { cfg, pools: std::array::from_fn(|_| vec![0; 4 * PAGE_ROWS * 528]),
            staging: std::array::from_fn(|_| std::array::from_fn(|_| vec![0; 4 * PAGE_ROWS * 656])),
            published: [0; 2], live: 0, peak: 0, checked: Vec::new() };
        run_prefill_units(&mut hooks, &units, 3)?;
        assert_eq!(hooks.peak, 3, "the test must overlap units at the shared depth");
        assert_eq!(hooks.checked, [0, 1, 2, 3]);
        // Bind the modeled cross-rank publication to the runtime hook: source
        // KV commits precede projection publication, and both ranks wait on it.
        let context = include_str!("context.rs");
        let prefill = context.split("pub(super) fn context_prefill_attention(").nth(1).unwrap();
        assert!(prefill.contains("copy(plane, records, kv)?"));
        let engine = include_str!("../engine.rs");
        let peer = engine.split("fn peer_attention(").nth(1).unwrap().split("fn peer_ffn(").next().unwrap();
        assert!(peer.find("self.attention_unit(1,").unwrap() < peer.find("self.publish_projection(1,").unwrap());
        assert!(peer.find("self.publish_projection(1,").unwrap() < peer.find("exchange.wait(1, attended)").unwrap());
        let own = engine.split("let attention = |index: usize, unit: usize|").nth(1).unwrap()
            .split("let post = |index").next().unwrap();
        assert!(own.find("self.attention_unit(0,").unwrap() < own.find("self.publish_projection(0,").unwrap());
        assert!(own.find("self.publish_projection(0,").unwrap() < own.find("self.exchange()?.wait(0, attended)").unwrap());
        Ok(())
    }

    #[test]
    fn partial_variants_follow_the_split_plan_per_sm_count_and_row_cap() {
        let manifest = serde_json::json!({"programs": [
            {"name": "glm_sparse_mla_partial_h0_s1_m64", "params": {"device_sm_counts": [170], "row_caps": {"170": [64]}}},
            {"name": "glm_sparse_mla_partial_h0_s4_m64", "params": {"device_sm_counts": [188], "row_caps": {"188": [64]}}},
            {"name": "glm_sparse_mla_partial_h0_s8_m64", "params": {"device_sm_counts": [170], "row_caps": {"170": [8]}}},
            {"name": "glm_sparse_mla_partial_h0_s11_m64", "params": {"device_sm_counts": [188], "row_caps": {"188": [8]}}},
            {"name": "glm_sparse_mla_partial_h0_s32_m64", "params": {"device_sm_counts": [170, 188],
                "row_caps": {"170": [1], "188": [1]}}},
            {"name": "glm_sparse_mla_partial_h32_s4_m64", "params": {"device_sm_counts": [188]}}]});
        let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(DECODE_ROWS, Some(7), None).unwrap();
        assert_eq!(cuteafd_core::coordinator_programs::attention_partial_program(&manifest, "glm", "", 0, DECODE_ROWS, 188, &plan).unwrap(),
            "glm_sparse_mla_partial_h0_s11_m64");
        assert_eq!(cuteafd_core::coordinator_programs::attention_partial_program(&manifest, "glm", "", 0, DECODE_ROWS, 170, &plan).unwrap(),
            "glm_sparse_mla_partial_h0_s8_m64");
        // A legacy single variant serves the plan on either card.
        for sms in [170, 188] {
            assert_eq!(cuteafd_core::coordinator_programs::attention_partial_program(&manifest, "glm", "", 32, DECODE_ROWS, sms, &plan).unwrap(),
                "glm_sparse_mla_partial_h32_s4_m64");
        }
        assert!(cuteafd_core::coordinator_programs::attention_partial_program(&serde_json::json!({"programs": []}), "glm", "", 0, DECODE_ROWS, 188, &plan).is_err());
    }

    #[test]
    fn decode_tables_split_by_page_parity_and_pad_to_scratch() {
        let pages = 64; // 32 local pages per GPU, scratch at local 32
        let seq = ids(5, 3); // 300 rows: pages 0..4, tail of 44 rows on page 4 (GPU0)
        let width = 16;
        let mut tables = StepTables { segments: Vec::new(), decode: true, spec: false, positions: vec![299, 300], slots: Vec::new(),
            page_table: Vec::new(), table_width: width, table_stride: width, cache_lengths: vec![300, 301],
            lengths: vec![300, 301], exchange_rows: 2 };
        for &p in &tables.positions.clone() {
            let page = seq[p as usize / PAGE_ROWS] as i64;
            tables.slots.push(page * PAGE_ROWS as i64 + p % PAGE_ROWS as i64);
            tables.page_table.extend(seq.iter().map(|&x| x as i32));
            tables.page_table.extend(std::iter::repeat_n(0, width - seq.len()));
        }
        tables.pad_rows(pages, 4);
        for rank in 0..2 {
            let r = rank_tables(&tables, rank, pages).unwrap();
            assert_eq!((r.table_width, r.table_stride), (8, 8));
            let scratch = 32 * PAGE_ROWS as i64;
            // Both rows sit on logical page 4 (GPU0).
            for row in 0..2 {
                let expected = if rank == 0 { (seq[4] as i64 >> 1) * 64 + tables.positions[row] % 64 } else { scratch };
                assert_eq!(r.slots[row], expected, "rank {rank} row {row}");
                let local: Vec<i32> = seq.iter().skip(rank).step_by(2).map(|&p| (p >> 1) as i32).collect();
                assert_eq!(&r.page_table[row * 8..][..local.len()], &local[..]);
                assert!(r.page_table[row * 8 + local.len()..(row + 1) * 8].iter().all(|&p| p == 32));
            }
            assert_eq!(r.cache_lengths[..2], [shard_rows(300, 64, rank) as i32, shard_rows(301, 64, rank) as i32]);
            assert_eq!(r.cache_lengths[0] + rank_tables(&tables, 1 - rank, pages).unwrap().cache_lengths[0], 300);
            // Padded rows: scratch slot, empty shard, all-scratch table.
            for row in 2..4 {
                assert_eq!((r.slots[row], r.cache_lengths[row]), (scratch, 0));
                assert!(r.page_table[row * 8..(row + 1) * 8].iter().all(|&p| p == 32));
            }
        }
        // A slot whose page id has the wrong parity for its logical page is refused.
        let mut wrong = tables.clone();
        wrong.slots[0] += PAGE_ROWS as i64;
        assert!(rank_tables(&wrong, 0, pages).is_err());
    }

    #[test]
    fn prefill_tables_are_the_staging_identity_and_commits_cover_owned_rows_once() {
        let seq = ids(9, 1);
        let tables = StepTables { segments: Vec::new(), decode: false, spec: false, positions: (100..550).collect(), slots: vec![0; 450],
            page_table: seq.iter().map(|&p| p as i32).collect(), table_width: 9, table_stride: 0,
            cache_lengths: vec![0; 450], lengths: vec![0; 450], exchange_rows: 450 };
        let r = rank_tables(&tables, 1, 64).unwrap();
        assert_eq!(r.slots, tables.positions);
        assert_eq!(r.page_table, (0..9).collect::<Vec<_>>());
        let limit = context_commit_pages(512) as usize;
        let mut covered = vec![0u8; 550];
        for rank in 0..2 {
            let (table, commits) = commit_blocks(&[RECORD_BYTES], rank, 100, 450, &seq, limit).unwrap();
            assert_eq!(table.len(), 9 * limit);
            for i in 0..commits {
                let (src, dst, bytes) = (table[i] as usize, table[limit + i] as usize, table[2 * limit + i] as usize);
                assert_eq!(bytes % RECORD_BYTES, 0);
                let (page, first) = (src / RECORD_PAGE_BYTES, src % RECORD_PAGE_BYTES / RECORD_BYTES);
                assert_eq!(page_owner(page), rank);
                assert_eq!(dst, (seq[page] >> 1) as usize * RECORD_PAGE_BYTES + first * RECORD_BYTES);
                for row in page * 64 + first..page * 64 + first + bytes / RECORD_BYTES { covered[row] += 1; }
                // Keys and scales of the same rows.
                let (keys, scales) = (3 * limit, 6 * limit);
                assert_eq!(table[keys + 2 * limit + i] as usize, bytes / RECORD_BYTES * 128);
                assert_eq!(table[scales + i] as usize, page * INDEX_PAGE_BYTES + INDEX_KEYS + first * 4);
                assert_eq!(table[scales + limit + i] as usize, (seq[page] >> 1) as usize * INDEX_PAGE_BYTES
                    + INDEX_KEYS + first * 4);
            }
        }
        assert!(covered[..100].iter().all(|&c| c == 0) && covered[100..].iter().all(|&c| c == 1));
        // A 4,096-row lane at an odd page offset needs the full limit on one GPU.
        assert_eq!(commit_blocks(&[RECORD_BYTES], 0, 32, 4096, &ids(66, 0), context_commit_pages(4096) as usize).unwrap().1, 33);
    }

    /// Split-context prefill with every record, on both models' real layers: each layer's staging
    /// has its source's record size, its commit plane is that size's, and the commits copy whole
    /// records. The sizes are written by hand.
    #[test]
    fn every_record_gathers_and_commits_at_its_own_size() {
        use cuteafd_core::MlaKvLayout::{Bf16, Fp8, I4RopeI8, I8RopeI8, I4, I8};
        let limit = context_commit_pages(512) as usize;
        let seq = ids(9, 1);
        for config in [cuteafd_loader::plan::testing::glm5_full_config(), cuteafd_loader::plan::testing::mistral_large4_config()] {
            for (record, rope, nope) in [(Fp8, 656, 528), (Bf16, 1152, 1024), (I8, 672, 544), (I8RopeI8, 608, 544), (I4, 416, 288), (I4RopeI8, 352, 288)] {
                let cfg = GlmDsaConfig::from_hf(&config).unwrap().with_kv_cache(record);
                let contracts = record_contracts(&cfg);
                assert_eq!(contracts, if cfg.variant.is_glm() { vec![rope] } else { vec![rope, nope] }, "{record}");
                assert_eq!(contracts.len(), cfg.attention_kinds().len());
                assert_eq!(record_page_bytes(&cfg) as usize, 64 * rope);
                for layer in 0..cfg.layers {
                    let unit = ContextUnit { history: 0, shards: [1, 2], source_shards: [3, 4], commits: 1 };
                    let bytes = if cfg.rope(layer) { rope } else { nope };
                    let source = prefill_source(&cfg, layer, unit);
                    // A layer reading another's latent reads the same record.
                    assert_eq!((source.record_bytes, cfg.rope(cfg.kv_source(layer))), (bytes, cfg.rope(layer)), "{record} {layer}");
                    assert_eq!(source.shards, if cfg.owns_kv(layer) { [1, 2] } else { [3, 4] });
                    assert!(contracts.contains(&bytes));
                }
                for rank in 0..2 {
                    let (table, commits) = commit_blocks(&contracts, rank, 100, 450, &seq, limit).unwrap();
                    for (plane, &bytes) in contracts.iter().enumerate() {
                        let at = plane * 3 * limit;
                        for i in 0..commits {
                            let (src, dst, size) = (table[at + i] as usize, table[at + limit + i] as usize, table[at + 2 * limit + i] as usize);
                            assert!(size > 0 && size % bytes == 0 && src % bytes == 0 && dst % bytes == 0, "{record}");
                            assert_eq!(dst / (64 * bytes), (seq[src / (64 * bytes)] >> 1) as usize, "{record}");
                        }
                    }
                }
            }
        }
    }

    /// Mistral Large 4: one record plane per record contract (656-byte RoPE, 528-byte NoPE pages),
    /// each at its own page pitch, then the shared index keys and scales of the same rows.
    #[test]
    fn two_record_contracts_commit_their_own_page_pitch() {
        let seq = ids(9, 1);
        let limit = context_commit_pages(512) as usize;
        let records = [656, 528];
        for rank in 0..2 {
            let (table, commits) = commit_blocks(&records, rank, 100, 450, &seq, limit).unwrap();
            assert_eq!(table.len(), 4 * 3 * limit);
            let (glm, _) = commit_blocks(&[656], rank, 100, 450, &seq, limit).unwrap();
            // The 656-byte plane and the index planes are exactly GLM's.
            assert_eq!(table[..3 * limit], glm[..3 * limit]);
            assert_eq!(table[2 * 3 * limit..], glm[3 * limit..]);
            for i in 0..commits {
                let (src, dst, bytes) = (table[3 * limit + i] as usize, table[4 * limit + i] as usize,
                    table[5 * limit + i] as usize);
                let (rope_src, rope_bytes) = (table[i] as usize, table[2 * limit + i] as usize);
                let (page, first) = (rope_src / (64 * 656), rope_src % (64 * 656) / 656);
                assert_eq!((src, bytes), (page * 64 * 528 + first * 528, rope_bytes / 656 * 528));
                assert_eq!(dst, (seq[page] >> 1) as usize * 64 * 528 + first * 528);
            }
        }
    }
}
