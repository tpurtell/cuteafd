//! `ling33-golden`: what a served Ling-3.3-flash launch must prove beside answering requests.
//!
//! It takes the engine options of `serve-ling33` and mounts the same runtime ([`with_runtime`]), so what it finds holds for
//! the served launch. Every case compares two ways to run the same rows bit for bit, in the logits and in what the sequence
//! has left on the cards, and has a verdict of its own that names the first difference: one request and several at once,
//! prefill units in flight and one after the other, a prompt in one call and in two, packed prompts and each alone, steps of
//! 1, 8 and `DECODE_ROWS` rows, rows that were proposed and kept or rejected, and a slot that another sequence has used. A
//! launch with pushed weights is compared with a mounted one through `--report` and `--baseline`. A request that goes on
//! from a snapshot is compared with the one that computed the rows itself: from the cards and from main memory, behind a
//! prompt and behind an answer, alone and four at once. What a launch has no memory for is in the report as not run, and
//! so is what the family refuses by design. How good the model's answers are is not its business.
//!
//! With `--map-lossless` it runs one check instead, on a launch with the drafter and online expert swaps
//! ([`map_lossless`](crate::shared::golden_identity::map_lossless)).
use super::{
    dump,
    engine::Engine,
    host::{Rows as TapRows, Taps},
    layers::Buf,
    options::EngineArgs,
    pools::{self, UNIT_ROWS},
    prefix::{Keep, Kept},
    scheduler::{Backend, DraftState, Placement, Sizes, RequestProcessor},
    startup::with_runtime,
};
use crate::shared::{
    bms_mla::open_pages::page_parts,
    bms_seal::append_pieces,
    experts::cache::{Boundary, OnlineCacheTelemetry, Ruled},
    golden_identity::{map_lossless::{self, map_lossless, most_likely, Drafting},
        hex, packed, proposals, restores, restores_after_decode, restores_at_once, reuse, run_tokens, shapes, Cases, Packed, Part,
        Proposer, Report, Route, Rows, RunArgs, Runner, Tier},
    prefix::{view, HostCopyEngine, PrefixArgs},
    qwen::scheduler::{seal_appends, Backend as _, DraftSeq, DraftTiming, PrefillSeq, Verified},
    token_io::DeviceLogits,
};
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{After, PrefixCache, PrefixFamily, RefPagePool, SnapshotKind};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_ling33::families::ling33::{cache::{kda_ordinal, mla_bank, INDEX_POOLS_PER_PAGE, INDEX_RECORD_BYTES, PAGE_ROWS}, launch::Launch};
use sha2::{Digest, Sha256};
use std::ops::Range;
use cuteafd_ffi::ling33::{INDEX_KEY_BYTES, INDEX_PAGE_BLOCKS, INDEX_SCALE_BYTES};

// The loader counts a block's key and its scale as one record of an index page. The programs write a page's keys first and
// the scales behind them, and that is how a sequence's part of a page is read here.
const _: () = assert!(INDEX_RECORD_BYTES == INDEX_KEY_BYTES + INDEX_SCALE_BYTES && INDEX_POOLS_PER_PAGE == INDEX_PAGE_BLOCKS);

/// Rows at the end of every prefill whose logits are compared. Not a whole page.
const SCORED: usize = 40;
/// Requests of the batch that is compared with each of them alone.
const BATCH: usize = 4;
/// Rows of the longest packed prompt, if the unit has room for all of them.
const PACKED: usize = 300;
/// The prompts of the second run end here: their decode rows cross row 256, the end of a record page, of an index page
/// and of a unit of the cache.
const BEFORE_INDEX_PAGE: usize = 250;
/// Where snapshots are taken and requests go on from them: inside a unit of the cache, at its end, one row behind it, which
/// is inside a block of four, and behind three units.
const RESUME_AT: [usize; 4] = [100, 256, 257, 1000];
/// Tokens of the prompts of `--map-lossless`, each a text of its own. Their decode rows begin inside a unit, cross its end and
/// that of an index page, and run where the MLA layers read all blocks and where they select some (from 2,048 tokens on).
/// The first group of [`BATCH`] has short ones, the second long ones.
const MAP_PROMPTS: [usize; 2 * BATCH] = [40, 131, BEFORE_INDEX_PAGE, 700, 1000, 2030, 3000, 9000];

#[derive(Debug, Clone, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    #[command(flatten)]
    pub run: RunArgs,
    #[command(flatten)]
    pub dump: dump::DumpArgs,
    /// Runs only this check: every row that a verify step of the drafter keeps equals plain decode on the expert map of that
    /// step, bit for bit, while swaps change the map between the steps. Needs `--draft` and `--expert-swap-boundary on`.
    #[arg(long)]
    pub map_lossless: bool,
    /// Rows that `--map-lossless` decodes behind every prompt, alone and in a group.
    #[arg(long, default_value_t = 64, requires = "map_lossless")]
    pub map_rows: usize,
}

/// What the engine keeps of a sequence between steps, layer by layer, so that the first part that differs is where a
/// difference began: of a KDA layer the recurrent state and the convolution tail of the slot on each GPU, and of an MLA
/// layer the open block of the slot, the records of the committed rows and the index keys of their complete blocks, with
/// the keys' scales, on the GPU that has the layer. With BMS records also each page's headers, and the BF16 rows of the open
/// page, from which its last row makes the page's records. `read` copies a buffer of a GPU once the steps queued there have run.
pub fn sequence_state(engine: &Engine<'_>, s: &Placement, mut read: impl FnMut(usize, Buffer, &mut [u8]) -> Result<()>) -> Result<Vec<Part>> {
    let (cfg, slot) = (&engine.cfg, s.slot);
    let (mut parts, mut bytes) = (Vec::new(), Vec::new());
    // `whole` begins `first` bytes into what the ranges count from.
    let mut part = |name: String, gpu: usize, whole: Buffer, pieces: &[Range<usize>], first: usize| -> Result<()> {
        let mut hash = Sha256::new();
        for piece in pieces {
            bytes.resize(piece.len(), 0);
            read(gpu, view(whole, piece.start - first, piece.len())?, &mut bytes)?;
            hash.update(&bytes);
        }
        parts.push(Part { name, sha256: hex(hash) });
        Ok(())
    };
    for layer in 0..cfg.layers {
        for (n, gpu) in engine.gpus.iter().enumerate() {
            let (states, cache) = (&gpu.states.layout, &gpu.cache.layout);
            ensure!(slot < states.slots, "Ling-3.3 has no slot {slot}");
            if let Some(kda) = kda_ordinal(cfg, layer) {
                part(format!("layer {layer} KDA state, GPU {n}"), n, engine.buffer(n, 0, Buf::KdaState(kda))?, &[states.slot(kda, slot)],
                    states.layer_state(kda).start)?;
                part(format!("layer {layer} convolution tail, GPU {n}"), n, engine.buffer(n, 0, Buf::KdaConv(kda))?, &[states.conv_slot(kda, slot)],
                    states.conv_layer(kda).start)?;
            } else if let (Some(local), Some(bank)) = (states.owned_mla_layers.iter().position(|&owned| owned == layer), mla_bank(cfg, layer)) {
                part(format!("layer {layer} CSA tail, GPU {n}"), n, engine.buffer(n, 0, Buf::Tails(bank))?, &[states.tail(local, slot)],
                    states.tail(local, 0).start)?;
                // A page is its rows' records one after the other; the rows behind the last committed one are nobody's.
                let (page, bms) = (cache.page_bytes, cache.kv_cache.bms_page(cfg.qk_rope_dim, PAGE_ROWS));
                ensure!(pools::units(s.len) <= s.pages.len(), "a sequence of {} rows on {} units", s.len, s.pages.len());
                let records = (0..s.len.div_ceil(PAGE_ROWS)).flat_map(|at| {
                    let (start, rows) = (pools::record_page(&s.pages, at) as usize * page, PAGE_ROWS.min(s.len - at * PAGE_ROWS));
                    let parts = bms.map_or_else(|| vec![(0, rows * page / PAGE_ROWS)], |page| page_parts(page, rows).into());
                    parts.into_iter().map(move |(at, bytes)| start + at..start + at + bytes)
                }).collect::<Vec<_>>();
                part(format!("layer {layer} records, GPU {n}"), n, engine.buffer(n, 0, Buf::Records(bank))?, &records, 0)?;
                if let Some(open) = gpu.cache.open.as_ref().filter(|_| s.len % PAGE_ROWS > 0) {
                    let row = cuteafd_core::KV_BMS_MLA_CHANNELS * 2;
                    let first = local * PAGE_ROWS * row;
                    part(format!("layer {layer} open page, GPU {n}"), n, open.slot(slot)?, &[first..first + s.len % PAGE_ROWS * row], 0)?;
                }
                // A key of a block that is not complete may be a rejected row's; the row that completes the block writes it.
                let blocks = pools::blocks(s.len);
                let keys = (0..pools::pages(s.len)).flat_map(|at| {
                    let (start, blocks) = (s.pages[at] as usize * cache.index_page_bytes, INDEX_PAGE_BLOCKS.min(blocks - at * INDEX_PAGE_BLOCKS));
                    let scales = start + INDEX_PAGE_BLOCKS * INDEX_KEY_BYTES;
                    [start..start + blocks * INDEX_KEY_BYTES, scales..scales + blocks * INDEX_SCALE_BYTES]
                }).collect::<Vec<_>>();
                part(format!("layer {layer} index keys, GPU {n}"), n, engine.buffer(n, 0, Buf::IndexKeys(bank))?, &keys, 0)?;
            }
        }
    }
    Ok(parts)
}

/// The runs of the check: a long prompt, and short ones that decode across the end of an index page.
/// Refuses what no launch could run, before one is loaded.
fn check_args(args: &GoldenArgs) -> Result<()> {
    ensure!(
        !args.engine.prefix.kv_tier.into_mode().is_enabled(),
        "ling33-golden does not support KV_TIER={} (golden verification runs without KV tiering; set KV_TIER=off; #1521)",
        args.engine.prefix.kv_tier.into_mode().label()
    );
    if args.map_lossless {
        ensure!(args.engine.draft.is_some() && args.engine.expert_swap_boundary.is_online(), "--map-lossless needs --draft and --expert-swap-boundary on");
        ensure!(args.engine.max_sequences >= 3 * BATCH, "--map-lossless runs {} sequences at once: --max-sequences {} is too few", 3 * BATCH,
            args.engine.max_sequences);
        ensure!(args.map_rows > 1, "--map-rows {} leaves nothing to draft", args.map_rows);
    }
    ensure!(args.engine.max_sequences >= BATCH, "ling33-golden runs {BATCH} requests at once: --max-sequences {} is too few", args.engine.max_sequences);
    ensure!(args.run.prompt_rows.is_none_or(|rows| rows > BEFORE_INDEX_PAGE + 64), "--prompt-rows {} is no long prompt", args.run.prompt_rows.unwrap_or(0));
    Ok(())
}

/// Whether prefill units of different sizes give a row the same bits. With INT8 they do not: the experts run the decode
/// programs up to 64 rows and another export for each size above, and the dense core rounds by the rows of its launch
/// (measured on GLM-5.4, #1416). So a prompt in two calls and a pack are gated on the 16-bit routes alone.
fn sizes_give_the_same_bits(launch: &Launch) -> bool {
    launch.activations().iter().flatten().any(|(phase, runs)| *phase == "prefill" && !runs.core.is_int8() && !runs.routed.is_int8())
}

/// Whether a prompt in two calls must give the bits of one call. With BMS records it cannot, wherever the cut is: the attention
/// reads the last page of a call from its open rows, also where the call ends with a page and a unit, and that page is sealed
/// behind it. A call that goes on seals the same page before the attention of the same unit, which then reads the i4 records
/// (`bms::tests`, `a_call_that_ends_with_a_unit_reads_its_last_page_open`).
fn cuts_give_the_same_bits(same_bits: bool, kv: cuteafd_core::MlaKvLayout) -> bool { same_bits && !kv.is_bms() }

/// Up to how many rows of a unit the 16-bit routes do: the projections' programs attest one arithmetic route up to their
/// `exact_row_cap` and pick their tiles by the rows of a launch above it, the rule that Ling 3 holds its prefill programs to
/// (`decode_graph::require_exact_prefill_rows`). `None` if they attest a whole unit of `unit` rows.
fn one_route_rows(backend: &Served<'_>, unit: usize) -> Option<usize> {
    backend.engine().gpus.iter().filter_map(|gpu| gpu.projections.exact_prefill_rows()).min().filter(|&rows| rows < unit)
}

/// What a run says of the cases that it only reports. With BMS records those are the prompts in two calls on every route
/// ([`cuts_give_the_same_bits`]); a pack follows the rules of the prefill programs with every record.
fn gate_notes(same_bits: bool, one_route: Option<usize>, kv: cuteafd_core::MlaKvLayout) -> Vec<String> {
    let mut notes = Vec::new();
    let (cases, are, them) = if kv.is_bms() { ("a pack", "is", "it") } else { ("a prompt in two calls and a pack", "are", "them") };
    if kv.is_bms() {
        notes.push(format!("with {} records the attention reads the last page of a call open, so a prompt in two calls is reported, not gated, on every route", kv.label()));
    }
    if !same_bits { notes.push(format!("prefill runs INT8, so {cases} {are} reported, not gated; EXL3_PREFILL=exact gates {them}")); }
    if let Some(rows) = one_route {
        notes.push(format!("the 16-bit projections keep one route up to {rows} rows of a unit (exact_row_cap) and pick their tiles by its rows above that; \
            {cases} {are} gated in units of up to {rows} rows and reported in longer ones"));
    }
    notes
}

/// `same_bits`: [`sizes_give_the_same_bits`]. `one_route`: [`one_route_rows`], for which a longer prompt in two calls is
/// reported and one of that many rows gated.
fn plan_runs(args: &GoldenArgs, tokens: &[u32], sizes: &Sizes, same_bits: bool, one_route: Option<usize>) -> Result<[Cases; 2]> {
    check_args(args)?;
    let (waves, decode_rows, context) = (sizes.prefill.waves, sizes.decode_rows, sizes.context);
    let prompt_rows = args.run.prompt_rows.unwrap_or(sizes.prefill.rows * waves + SCORED);
    ensure!(prompt_rows > BEFORE_INDEX_PAGE + 64, "a prompt of {prompt_rows} rows is no long prompt");
    let decode = decode_rows.max(64);
    let most = prompt_rows.checked_add(decode).with_context(|| format!("--prompt-rows {prompt_rows} is too many"))?;
    ensure!(most <= context, "the checks run {most} rows, and this launch serves {context}");
    let run = |title: &str, prefill: usize| -> Result<Cases> {
        // Every request has a text of its own.
        let prompts = (0..BATCH).map(|n| tokens.get(n * 7..n * 7 + most).map(<[u32]>::to_vec)).collect::<Option<Vec<_>>>()
            .with_context(|| format!("the checks need {} tokens, not {}", most + (BATCH - 1) * 7, tokens.len()))?;
        let cuts_must_match = cuts_give_the_same_bits(same_bits, args.engine.mla_kv_cache);
        let cases = Cases { title: title.into(), graphs: args.engine.decode_graphs, page_rows: UNIT_ROWS, scored: SCORED, cuts_must_match, one_route_rows: one_route, prompts, prefill, decode,
            waves, decode_rows, every_bucket: true, resume_at: Vec::new(), tiers: vec![Tier::Device] };
        cases.validate(true)?;
        Ok(cases)
    };
    Ok([run("", prompt_rows)?, run("across an index page: ", BEFORE_INDEX_PAGE)?])
}

/// Rows of the longest of [`BATCH`] packed prompts, each 17 rows shorter than the one before: [`PACKED`], or what a unit of
/// `unit` rows has room for.
fn packed_rows(unit: usize) -> Result<usize> {
    let shorter = 17 * (BATCH * (BATCH - 1) / 2);
    let rows = PACKED.min((unit + shorter) / BATCH);
    ensure!(rows > 17 * (BATCH - 1), "a prefill unit of {unit} rows has no room for {BATCH} packed prompts");
    Ok(rows)
}

/// Stands where a drafter would, so that a step's rows may be rejected. It reads nothing.
struct NoDrafter;

impl Taps for NoDrafter {
    fn tap(&self, _: usize, _: Buffer, _: Option<Buffer>, _: TapRows) -> Result<()> { Ok(()) }
}

type Served<'a> = Backend<'a, RequestProcessor, Keep>;
type Cache<'a> = PrefixCache<HostCopyEngine<'a>, ()>;

/// The served backend with a prefix cache of its own.
struct Mounted<'r, 'a> {
    backend: &'r Served<'a>,
    /// The launch's options of the prefix cache, with the memory of its plan.
    prefix: PrefixArgs,
    /// The cache first: its copies end before the family gives up what they read.
    cache: Option<(Cache<'a>, Kept<'a>)>,
    /// Where a restored request has to come from.
    tier: Tier,
}

/// Runs `steps` without graphs.
fn eagerly<T>(backend: &Served<'_>, steps: impl FnOnce() -> Result<T>) -> Result<T> {
    let Some(graphs) = &backend.engine().graphs else { return steps() };
    graphs.paused.set(true);
    let done = steps();
    graphs.paused.set(false);
    done
}

fn rows_of(backend: &Served<'_>, logits: DeviceLogits) -> Result<Rows> {
    Ok(logits.to_host(backend.library())?.chunks_exact(logits.vocab).map(<[f32]>::to_vec).collect())
}

impl<'r, 'a> Mounted<'r, 'a> {
    /// With the cache that the launch serves.
    fn new(backend: &'r Served<'a>, prefix: &PrefixArgs) -> Result<Self> {
        let mut mounted = Self { backend, prefix: prefix.clone(), cache: None, tier: Tier::Device };
        mounted.mount(if backend.sizes().host_bytes > 0 { Tier::Host } else { Tier::Device })?;
        Ok(mounted)
    }

    /// A new cache that keeps its snapshots on the cards alone, or in main memory too, as the launch serves them. With
    /// the main memory, a mark leaves the cards as soon as its copy is there, so only without it is a request sure to go
    /// on from the cards' copy.
    fn mount(&mut self, tier: Tier) -> Result<()> {
        // One cache at a time owns the units and the marks.
        if let Some((mut cache, family)) = self.cache.take() { cache.clear(&family)?; }
        let (family, cache) = match tier {
            Tier::Device => self.backend.prefix_cache_on_cards(&self.prefix, 1)?,
            Tier::Host => self.backend.prefix_cache(&self.prefix, 1)?,
        };
        (self.tier, self.cache) = (tier, Some((cache, family)));
        Ok(())
    }

    fn cache(&mut self) -> Result<(&mut Cache<'a>, &Kept<'a>)> {
        let (cache, family) = self.cache.as_mut().context("ling33-golden has no prefix cache")?;
        Ok((cache, family))
    }

    fn pool(&self) -> Result<&RefPagePool> { Ok(self.cache.as_ref().context("ling33-golden has no prefix cache")?.0.pool()) }

    fn keep(&mut self, kind: SnapshotKind, s: &Placement, tokens: &[u32], last: &[f32]) -> Result<()> {
        let (cache, family) = self.cache()?;
        ensure!(cache.capture(family, kind, tokens, s, After::from_logits(last, true))?, "no snapshot of {} rows was kept", tokens.len());
        Ok(())
    }

    /// Tells the backend what became of the rows of the last step, as the scheduler does: of each sequence the first
    /// `keep` rows stay.
    fn accept(&self, s: &mut [(&mut Placement, &[u32], usize)], proposed: bool) -> Result<()> {
        let (mut first, mut drafts) = (0, s.iter().map(|_| DraftState::default()).collect::<Vec<_>>());
        let mut verified = s.iter_mut().zip(&mut drafts).map(|((placement, rows, keep), seq)| {
            let first_row = first;
            first += rows.len();
            Verified { start: placement.len, placement: &mut **placement, seq, history: (), rows: *rows, first_row, kept: Some((*keep, 0)), finished: false,
                neural: false }
        }).collect::<Vec<_>>();
        self.backend.accept(&mut verified, proposed)
    }

    /// What the scheduler does after a commit: seals the pages that the last rows of each sequence have completed.
    fn seal<'p>(&self, s: impl IntoIterator<Item = (&'p Placement, usize)>) -> Result<()> {
        seal_appends(self.backend, UNIT_ROWS, s.into_iter().map(|(placement, rows)| (placement, placement.len - rows..placement.len)))
    }

    fn one_step(&mut self, s: &mut [(&mut Placement, &[u32])], route: Route) -> Result<Rows> {
        let (backend, pool) = (self.backend, self.pool()?);
        let logits = match route {
            Route::Eager => eagerly(backend, || backend.score_device(s, pool))?,
            Route::Served => {
                let logits = backend.verify_device(s, false, pool)?;
                self.accept(&mut s.iter_mut().map(|(placement, rows)| (&mut **placement, *rows, rows.len())).collect::<Vec<_>>(), false)?;
                logits
            }
        }.context("a decode step without logits")?;
        backend.at_expert_boundary(Boundary::Tick)?;
        self.seal(s.iter().map(|(placement, rows)| (&**placement, rows.len())))?;
        rows_of(backend, logits)
    }
}

impl Runner for Mounted<'_, '_> {
    type Sequence = Placement;

    fn open(&mut self, slot: usize, capacity: usize) -> Result<Placement> {
        let backend = self.backend;
        let (cache, family) = self.cache()?;
        Ok(cache.admit_cold(family, capacity, capacity, |pages| backend.placement(pages, slot as i32))?.placement)
    }

    /// The last rows are calls of their own in every run, so that equal prompts end in equal units. The rows before them
    /// run as the scheduler runs them, or one unit after the other.
    fn prefill(&mut self, s: &mut Placement, tokens: &[u32], waves: usize, rows: usize) -> Result<Rows> {
        let (backend, limits) = (self.backend, self.backend.sizes().prefill);
        ensure!(waves == 1 || waves == limits.waves, "{waves} units in flight are neither one nor the launch's");
        let (before, scored) = tokens.split_at(tokens.len().saturating_sub(SCORED.max(rows)));
        if waves == 1 {
            backend.prefill_alone(s, before, self.pool()?)?;
        } else {
            for tokens in before.chunks(limits.rows * limits.waves) {
                backend.prefill_device(s, tokens, 0, self.pool()?)?;
                // As behind `prefill_alone`, so that both runs score the same rows with the same map.
                backend.at_expert_boundary(Boundary::Land)?;
            }
        }
        let mut out = Rows::new();
        backend.prefill_scored(s, scored, self.pool()?, |_, logits| { out.extend(rows_of(backend, logits)?); Ok(()) })?;
        backend.at_expert_boundary(Boundary::Land)?;
        ensure!(rows <= out.len(), "{rows} rows of logits wanted, {} there", out.len());
        Ok(out.split_off(out.len() - rows))
    }

    /// With BMS records no step crosses the end of a page. The scheduler ends it there, so one sequence takes several.
    fn step(&mut self, s: &mut [(&mut Placement, &[u32])], route: Route) -> Result<Rows> {
        let [(placement, tokens)] = s else { return self.one_step(s, route) };
        let (start, mut out) = (placement.len, Rows::new());
        for rows in append_pieces(start..start + tokens.len(), self.backend.bms_pages()) {
            out.extend(self.one_step(&mut [(&mut **placement, &tokens[rows.start - start..rows.end - start])], route)?);
        }
        Ok(out)
    }

    /// How many graphs ran again.
    fn replayed(&self) -> u64 { self.backend.engine().graphs.as_ref().map_or(0, |graphs| graphs.ran.get()[0] as u64) }

    fn state(&mut self, s: &Placement) -> Result<Vec<Part>> {
        // A restore copies on streams of its own, which a read on the engine's does not wait for.
        self.cache()?.1.drain().map_err(anyhow::Error::from_boxed)?;
        sequence_state(self.backend.engine(), s, |gpu, buffer, out| self.backend.read(gpu, buffer, out))
    }

    fn retain_on(&mut self, tier: Tier) -> Result<()> { self.mount(tier) }
    fn retain(&mut self, s: &Placement, tokens: &[u32], last: &[f32]) -> Result<()> { self.keep(SnapshotKind::Prompt, s, tokens, last) }
    fn retain_turn(&mut self, s: &Placement, tokens: &[u32], last: &[f32]) -> Result<()> { self.keep(SnapshotKind::Turn, s, tokens, last) }

    fn restore(&mut self, slot: usize, tokens: &[u32], capacity: usize) -> Result<(Placement, usize, Option<Vec<f32>>)> {
        let (tier, backend) = (self.tier, self.backend);
        let (cache, family) = self.cache()?;
        // The cards give up their snapshots, each once its copy in main memory is complete, so this one comes from there.
        if tier == Tier::Host { cache.clear(family)?; }
        let before = cache.stats().host_promotions;
        let admitted = cache.admit(family, tokens, capacity, true, |units| backend.placement(units, slot as i32))?;
        let source = admitted.source.with_context(|| {
            let stats = cache.stats();
            format!("no snapshot to go on from ({} copies to main memory skipped, {} dropped as the cards gave theirs up)", stats.host_store_skips,
                stats.host_evict_uncached)
        })?;
        // A mark alone may come from main memory while its units are still on the cards: that is no snapshot brought back.
        let brought_back = cache.stats().host_promotions - before;
        ensure!(source.host == (tier == Tier::Host) && brought_back == u64::from(tier == Tier::Host),
            "the check of the {} tier got a snapshot from elsewhere ({brought_back} brought back from main memory): {source:?}", tier.name());
        ensure!(!source.partial && source.approximate_from.is_none(), "not a request that goes on where a snapshot ends: {source:?}");
        Ok((admitted.placement, admitted.resume, admitted.after.and_then(|after| after.logits).map(|row| row.to_vec())))
    }

    fn close(&mut self, s: Placement) -> Result<()> {
        let (cache, family) = self.cache()?;
        Ok(cache.release(family, &s.pages)?)
    }
}

impl Packed for Mounted<'_, '_> {
    fn prefill_packed(&mut self, s: &mut [(&mut Placement, &[u32])]) -> Result<Rows> {
        let backend = self.backend;
        let mut drafts = s.iter().map(|_| DraftState::default()).collect::<Vec<_>>();
        let mut members = s.iter_mut().zip(&mut drafts).map(|((placement, tokens), draft)| PrefillSeq { start: placement.len,
            placement: &mut **placement, tokens, next: None, draft, neural: false }).collect::<Vec<_>>();
        let mut out = Rows::new();
        let outcomes = backend.prefill_packed(&mut members, self.pool()?, &mut |_, logits| {
            out.extend(rows_of(backend, logits)?);
            Ok(Ok(()))
        })?;
        outcomes.into_iter().collect::<Result<()>>()?;
        backend.at_expert_boundary(Boundary::Land)?;
        Ok(out)
    }

    /// With BMS records one call, as in a pack: the attention reads the last page of each call from its open rows, and
    /// [`Runner::prefill`] ends a call before the scored rows and at the next end of a page.
    fn prefill_solo(&mut self, s: &mut Placement, tokens: &[u32]) -> Result<Rows> {
        if self.backend.bms_pages() { self.prefill_packed(&mut [(s, tokens)]) } else { self.prefill(s, tokens, 1, 1) }
    }
}

impl Proposer for Mounted<'_, '_> {
    fn propose(&mut self, s: &mut [(&mut Placement, &[u32], usize)]) -> Result<Rows> {
        let backend = self.backend;
        // Only a launch with a drafter may reject a step's rows. Its own drafter stays and gets the states of these rows
        // as of any others; a launch without one has a stand-in for this step.
        let stands_in = backend.host().taps.is_none();
        if stands_in { backend.host().taps = Some(Box::new(NoDrafter)); }
        let mut rows = s.iter_mut().map(|(placement, rows, _)| (&mut **placement, *rows)).collect::<Vec<_>>();
        let logits = backend.verify_device(&mut rows, true, self.pool()?)?.context("a step of proposed rows without logits")?;
        let logits = rows_of(backend, logits)?;
        self.accept(s, true)?;
        backend.at_expert_boundary(Boundary::Tick)?;
        if stands_in { backend.host().taps = None; }
        self.seal(s.iter().map(|(placement, _, keep)| (&**placement, *keep)))?;
        Ok(logits)
    }

    fn proposal_room(&self, s: &Placement) -> usize {
        if self.backend.bms_pages() { PAGE_ROWS - s.len % PAGE_ROWS } else { usize::MAX }
    }
}

/// As the server drafts: prompts in its calls, the drafter's rings behind every kept row, and the map held from the draft on.
impl Drafting for Mounted<'_, '_> {
    type Draft = DraftState;

    fn prefill_drafting(&mut self, s: &mut Placement, draft: &mut DraftState, prompt: &[u32]) -> Result<Vec<f32>> {
        let (backend, limits, mut last) = (self.backend, self.backend.sizes().prefill, Rows::new());
        for chunk in prompt.chunks(limits.rows * limits.waves) {
            let start = s.len;
            last = rows_of(backend, backend.prefill_device(s, chunk, 1, self.pool()?)?.context("a prefill call without logits")?)?;
            backend.at_expert_boundary(Boundary::Land)?;
            let next = match prompt.get(s.len) { Some(&token) => token, None => most_likely(&last[0])? };
            backend.prefill_draft(s, start, chunk, Some(next), draft)?;
        }
        last.pop().context("an empty prompt")
    }

    fn draft_room(&self, s: &Placement) -> Result<usize> {
        let block = self.backend.drafter()?.common.cfg.block;
        Ok(if self.backend.has_draft_block(s) { block.min(self.proposal_room(s) - 1) } else { 0 })
    }

    fn draft(&mut self, s: &mut [(&Placement, &mut DraftState, usize)]) -> Result<Vec<Vec<u32>>> {
        let mut asks = s.iter_mut().map(|(placement, seq, depth)| DraftSeq { placement: *placement, seq: &mut **seq, depth: *depth }).collect::<Vec<_>>();
        self.backend.drafter()?.draft(self.backend.engine(), &self.backend.host(), &mut asks, &mut DraftTiming::default())
    }

    fn verify(&mut self, s: &mut [(&mut Placement, &[u32])]) -> Result<Rows> {
        self.backend.at_expert_boundary(Boundary::Pump)?;
        if let Some(online) = self.backend.host().online_expert_cache_mut() { online.map_verify(s.len()); }
        rows_of(self.backend, self.backend.verify_device(s, true, self.pool()?)?.context("a verify step without logits")?)
    }

    fn commit_kept(&mut self, s: &mut [map_lossless::Kept<'_, Placement, DraftState>]) -> Result<()> {
        let mut first = 0;
        let mut verified = s.iter_mut().map(|kept| {
            let first_row = first;
            first += kept.rows.len();
            Verified { start: kept.sequence.len, placement: &mut *kept.sequence, seq: &mut *kept.draft, history: (), rows: kept.rows, first_row,
                kept: Some((kept.keep, kept.next)), finished: false, neural: true }
        }).collect::<Vec<_>>();
        self.backend.accept(&mut verified, true)?;
        self.backend.at_expert_boundary(Boundary::Tick)?;
        self.seal(s.iter().map(|kept| (&*kept.sequence, kept.keep)))
    }

    fn hold_map(&mut self, hold: bool) -> Result<()> {
        if hold { return self.backend.at_expert_boundary(Boundary::Hold).map(drop); }
        self.backend.release_expert_map();
        Ok(())
    }

    fn ask_share(&mut self, turn: usize) -> Result<()> {
        map_lossless::ask_share(self.backend.host().online_expert_cache_mut().context("this launch swaps no experts")?, turn)
    }

    fn take_share(&mut self) -> Result<OnlineCacheTelemetry> {
        self.backend.host().online_expert_cache_mut().context("this launch swaps no experts")?.take_decode_sets()
    }

    fn rule(&mut self, start: bool) -> Result<Ruled> {
        map_lossless::rule(self.backend.host().online_expert_cache_mut().context("this launch swaps no experts")?, start)
    }

    fn swaps(&mut self, commit: bool) -> Result<OnlineCacheTelemetry> {
        if commit { self.backend.tick_experts()? } else { self.backend.host().online_expert_cache_telemetry() }.context("this launch swaps no experts")
    }
}

/// The prompts of `--map-lossless`, one behind the other in `tokens`.
fn map_prompts(tokens: &[u32]) -> Result<Vec<Vec<u32>>> {
    let mut rest = tokens;
    MAP_PROMPTS.iter().map(|&rows| {
        let (prompt, behind) = rest.split_at_checked(rows).with_context(|| format!("--map-lossless needs {} tokens, not {}",
            MAP_PROMPTS.iter().sum::<usize>(), tokens.len()))?;
        rest = behind;
        Ok(prompt.to_vec())
    }).collect()
}

/// Runs the cases on a launch that is ready. `runs[0]` is the long prompt. A pack is gated with `same_bits`, and only if its
/// unit has no more than `one_route` rows; if the usual one has more, a pack that fits is added, so that the gate covers one.
pub(super) fn check(backend: &Served<'_>, args: &PrefixArgs, runs: &[Cases], same_bits: bool, one_route: Option<usize>, baseline: Option<&Report>,
    report: &mut Report) -> Result<()> {
    let sizes = backend.sizes();
    let mut mounted = Mounted::new(backend, args)?;
    // First, while nothing has run in the last slot.
    reuse(&mut mounted, &runs[0], sizes.slots - 1, report)?;
    for cases in runs { shapes(&mut mounted, cases, report)?; }
    let (rows, shorter) = (packed_rows(sizes.prefill.rows)?, 17 * (BATCH * (BATCH - 1) / 2));
    let fits = one_route.is_none_or(|most| BATCH * rows - shorter <= most);
    packed(&mut mounted, &runs[0], rows, same_bits && fits, report)?;
    if let Some(most) = one_route.filter(|_| same_bits && !fits) {
        let rows = (most + shorter) / BATCH;
        if rows > 17 * (BATCH - 1) { packed(&mut mounted, &runs[0], rows, true, report)?; }
    }
    for cases in runs { proposals(&mut mounted, cases, report)?; }
    if let Some(baseline) = baseline { report.compare(baseline); }
    restored(&mut mounted, &runs[0], &RESUME_AT, report)
}

/// The cases that go on from a snapshot, the first prompt of `long` at each of `lengths`, from every tier the launch has.
/// What it does not run is in the report under its name.
fn restored(mounted: &mut Mounted<'_, '_>, long: &Cases, lengths: &[usize], report: &mut Report) -> Result<()> {
    let (sizes, entries, shortest) = (mounted.backend.sizes(), mounted.prefix.prefix_cache_entries, mounted.prefix.prefix_cache_min_tokens);
    let mut tiers = Vec::new();
    for tier in [Tier::Device, Tier::Host] {
        let why = if entries == 0 || sizes.marks == 0 {
            format!("the launch keeps no snapshots (--prefix-cache-entries {entries}, {} marks on a card)", sizes.marks)
        } else if tier == Tier::Host && sizes.host_bytes == 0 {
            "the launch has no main memory for snapshots (--host-cache-bytes 0)".to_owned()
        } else {
            tiers.push(tier);
            continue;
        };
        report.skipped(long.name(format!("restores from the {} tier", tier.name())), why);
    }
    let mut cases = Cases { resume_at: lengths.to_vec(), tiers, ..long.clone() };
    let (tokens, mut fit) = (long.prompts[0].len(), Vec::new());
    for &at in lengths {
        let reads = cases.restore_rows(at);
        let why = if at < shortest {
            format!("--prefix-cache-min-tokens {shortest} keeps no snapshot that short")
        } else if reads > tokens {
            format!("they read {reads} tokens of the long prompt, which has {tokens}; a larger --prompt-rows runs them")
        } else {
            fit.push(at);
            continue;
        };
        report.skipped(long.name(format!("restores at row {at}")), why);
    }
    cases.resume_at = fit;
    if cases.tiers.is_empty() || cases.resume_at.is_empty() { return Ok(()); }
    let record = mounted.backend.engine().lead().cache.layout.kv_cache;
    restores(mounted, &cases, record, report)?;
    restores_after_decode(mounted, &cases, record, report)?;
    restores_at_once(mounted, &cases, report)?;
    inside_a_snapshot(mounted, &cases, report)
}

/// A request that shares only the first half of a snapshot's rows. Ling-3.3-flash has its recurrent states where a snapshot
/// ends and nowhere before, so the request starts cold. That is its design, and no restore that passed: the report says so.
fn inside_a_snapshot(mounted: &mut Mounted<'_, '_>, cases: &Cases, report: &mut Report) -> Result<()> {
    let (Some(&at), Some(&tier)) = (cases.resume_at.iter().max(), cases.tiers.first()) else { return Ok(()) };
    let (kept, shared) = (&cases.prompts[0][..at], at / 2);
    let leaving = [&kept[..shared], &cases.prompts[1][shared..at]].concat();
    ensure!(leaving[shared] != kept[shared], "the first two prompts have the same token at row {shared}");
    mounted.mount(tier)?;
    let mut source = mounted.open(0, at)?;
    let last = mounted.prefill(&mut source, kept, cases.waves, 1)?;
    mounted.retain(&source, kept, &last[0])?;
    mounted.close(source)?;
    let backend = mounted.backend;
    let (cache, family) = mounted.cache()?;
    let admitted = cache.admit(family, &leaving, at, true, |units| backend.placement(units, 1))?;
    cache.release(family, &admitted.placement.pages)?;
    let name = cases.name(format!("a request that leaves a snapshot of {at} rows at row {shared} goes on from it"));
    match admitted.resume {
        0 => report.skipped(name, "by design: Ling-3.3-flash has its recurrent states only where a snapshot ends, so the request starts cold"),
        row => report.push(name, true, vec![format!("the request went on at row {row}, where no snapshot has its states")]),
    }
    Ok(())
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> { tokio::task::spawn_blocking(move || run(args)).await? }

fn run(mut args: GoldenArgs) -> Result<()> {
    args.engine.check()?;
    if args.dump.dump_hidden.is_some() { return dump::run(&args.engine, &args.dump); }
    check_args(&args)?;
    let (baseline, tokens) = (args.run.baseline()?, args.run.tokens()?);
    let mut report = Report::new("ling33-golden");
    let finished = with_runtime(&args.engine, |runtime| {
        runtime.check_ready_alone(&args.engine.prefix)?;
        let (backend, sizes) = (&runtime.backend, runtime.planned.sizes()?);
        let tokens = run_tokens(tokens, sizes.context, backend.geometry().vocab_size)?;
        if args.map_lossless {
            let mut mounted = Mounted::new(backend, &runtime.planned.prefix(&args.engine.prefix))?;
            return map_lossless(&mut mounted, &map_prompts(&tokens)?, args.map_rows, BATCH, &mut report);
        }
        let same_bits = sizes_give_the_same_bits(&runtime.planned.launch);
        let one_route = one_route_rows(backend, sizes.prefill.rows).filter(|_| same_bits);
        for note in gate_notes(same_bits, one_route, args.engine.mla_kv_cache) { println!("ling33-golden: {note}"); }
        let runs = plan_runs(&args, &tokens, &sizes, same_bits, one_route)?;
        check(backend, &runtime.planned.prefix(&args.engine.prefix), &runs, same_bits, one_route, baseline.as_ref(), &mut report)
    });
    args.run.finish(&report, finished)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        families::ling33::{prefill::Limits, prefix::tests::{coded, fill, on_the_cards, served, write, HOST}, scheduler::fixture::{on_cards, on_fixture, Rig, Setup, MARKS, SLOTS}},
        shared::{golden_identity::some_tokens, prefix::budget::HostBudget},
    };
    use clap::Parser;

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        args: GoldenArgs,
    }

    const SIZES: Sizes = Sizes { slots: 16, decode_rows: 64, context: 1 << 20, prefill: Limits { rows: 2752, waves: 3, logit_rows: 64 }, marks: 0, host_bytes: 0 };

    fn planned(flags: &[&str], tokens: usize, sizes: Sizes) -> Result<[Cases; 2]> {
        let line = ["ling33-golden", "--snapshot", "/s", "--native-lib", "/n.so"];
        plan_runs(&Line::try_parse_from(line.iter().chain(flags))?.args, &some_tokens(tokens), &sizes, true, None)
    }

    /// The long prompt keeps every unit in flight and ends inside a page. The short ones end before row 256 and decode past
    /// it, the end of a record page and of an index page. A prompt in two calls must give the same bits.
    #[test]
    fn the_runs_reach_every_unit_and_the_end_of_an_index_page() -> Result<()> {
        let [long, short] = planned(&[], 1 << 16, SIZES)?;
        assert!(long.prefill - SCORED == SIZES.prefill.rows * SIZES.prefill.waves && long.prefill % PAGE_ROWS != 0 && long.page_rows == UNIT_ROWS);
        assert!((0..BATCH).all(|n| short.prefilled(n) < 256 && short.prefilled(n) + short.decode > 256));
        for cases in [&long, &short] {
            assert!(cases.cuts_must_match && !cases.graphs && cases.resume_at.is_empty() && cases.decode >= SIZES.decode_rows);
            assert!(cases.prompts.len() == BATCH && cases.prompts.windows(2).all(|pair| pair[0] != pair[1]));
        }
        let [wide, _] = planned(&["--max-sequences", "64", "--decode-rows", "128"], 1 << 16, Sizes { decode_rows: 128, ..SIZES })?;
        assert_eq!((wide.decode, wide.decode_rows), (128, 128));
        // With INT8 prefill a cut only reports.
        let line = ["ling33-golden", "--snapshot", "/s", "--native-lib", "/n.so"];
        assert!(plan_runs(&Line::try_parse_from(line)?.args, &some_tokens(1 << 16), &SIZES, false, None)?.iter().all(|cases| !cases.cuts_must_match));
        // And with BMS records, on the 16-bit routes too.
        assert!(planned(&["--mla-kv-cache", "i4m"], 1 << 16, SIZES)?.iter().all(|cases| !cases.cuts_must_match));
        // Programs that keep one route up to 129 rows: every run knows it.
        let capped = plan_runs(&Line::try_parse_from(line)?.args, &some_tokens(1 << 16), &SIZES, true, Some(129))?;
        assert!(capped.iter().all(|cases| cases.cuts_must_match && cases.one_route_rows == Some(129)) && long.one_route_rows.is_none());
        Ok(())
    }

    #[test]
    fn a_run_says_what_it_only_reports() {
        use cuteafd_core::MlaKvLayout::{Fp8, I4m};
        let both = "a prompt in two calls and a pack are";
        assert_eq!(gate_notes(false, None, Fp8), [format!("prefill runs INT8, so {both} reported, not gated; EXL3_PREFILL=exact gates them")]);
        assert_eq!(gate_notes(true, Some(129), Fp8), [format!("the 16-bit projections keep one route up to 129 rows of a unit (exact_row_cap) and pick their \
            tiles by its rows above that; {both} gated in units of up to 129 rows and reported in longer ones")]);
        assert!(gate_notes(true, None, Fp8).is_empty());
        for (same_bits, one_route, pack) in [(false, None, "a pack is reported, not gated; EXL3_PREFILL=exact gates it"), (true, Some(129), "a pack is gated in units of up to 129 rows")] {
            let notes = gate_notes(same_bits, one_route, I4m);
            assert!(notes.len() == 2 && notes[0].ends_with("a prompt in two calls is reported, not gated, on every route") && notes[1].contains(pack), "{notes:?}");
        }
    }

    #[test]
    fn runs_that_would_prove_nothing_are_refused_by_name() {
        for (flags, tokens, context, message) in [
            (&["--kv-tier", "host-ddr5"][..], 1 << 16, 1 << 20, "ling33-golden does not support KV_TIER=host_ddr5"),
            (&["--max-sequences", "3"][..], 1 << 16, 1 << 20, "--max-sequences 3"),
            (&["--prompt-rows", "300"], 1 << 16, 1 << 20, "--prompt-rows 300"),
            (&["--map-lossless", "--draft", "/d"], 1 << 16, 1 << 20, "--map-lossless needs --draft and --expert-swap-boundary on"),
            (&["--map-lossless", "--expert-swap-boundary", "on"], 1 << 16, 1 << 20, "--map-lossless needs --draft and --expert-swap-boundary on"),
            (&["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--max-sequences", "11"], 1 << 16, 1 << 20, "--max-sequences 11"),
            (&["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--map-rows", "1"], 1 << 16, 1 << 20, "--map-rows 1"),
            (&[], 500, 1 << 20, "tokens, not 500"),
            (&[], 1 << 16, 4096, "this launch serves 4096"),
        ] {
            let error = planned(flags, tokens, Sizes { context, ..SIZES }).expect_err(message);
            assert!(format!("{error:#}").contains(message), "{error:#}");
        }
    }

    #[test]
    fn the_map_check_runs_eight_texts_of_their_own() -> Result<()> {
        let tokens = some_tokens(1 << 16);
        let prompts = map_prompts(&tokens)?;
        assert_eq!(prompts.iter().map(Vec::len).collect::<Vec<_>>(), MAP_PROMPTS);
        assert_eq!(prompts.concat(), tokens[..MAP_PROMPTS.iter().sum()]);
        assert!(map_prompts(&tokens[..16_000]).unwrap_err().to_string().contains("not 16000"));
        Ok(())
    }

    /// The map check's side of the backend: the drafter's rings and its anchor follow the rows that were kept, whatever was
    /// rejected, and a sequence without drafts decodes beside it. Without online swaps the check refuses to run.
    #[test]
    fn a_drafting_sequence_ends_where_its_kept_rows_do() -> Result<()> {
        use cuteafd_core::MlaKvLayout::Fp8;
        crate::families::ling33::draft::tests::drafting(1, Fp8, Fp8, |bench| {
            let mut mounted = Mounted::new(&bench.rig.backend, &on_the_cards(MARKS))?;
            let prompt = (0..300u32).map(|n| 9 + n % 100).collect::<Vec<_>>();
            let (mut ours, mut plain) = (mounted.open(0, 400)?, mounted.open(1, 400)?);
            let (mut draft, mut idle) = (DraftState::default(), DraftState::default());
            let last = mounted.prefill_drafting(&mut ours, &mut draft, &prompt)?;
            assert_eq!(mounted.prefill_drafting(&mut plain, &mut idle, &prompt)?, last);
            assert_eq!((bench.frontier(0)?, ours.len, draft.anchor), ((0, 300), 300, Some(most_likely(&last)?)));
            for keep in [1, 3, 6] {
                let (start, room) = (ours.len, mounted.draft_room(&ours)?);
                assert_eq!(room, 5);
                let drafted = mounted.draft(&mut [(&ours, &mut draft, room)])?.remove(0);
                let rows = [vec![draft.anchor.context("no anchor")?], drafted].concat();
                assert_eq!(mounted.verify(&mut [(&mut ours, &rows)])?.len(), 6);
                mounted.commit_kept(&mut [map_lossless::Kept { sequence: &mut ours, draft: &mut draft, rows: &rows, keep, next: 7 }])?;
                assert_eq!((ours.len, bench.frontier(0)?, draft.anchor), (start + keep, (0, start + keep), Some(7)), "{keep} of 6 rows");
                for &token in &rows[..keep] { mounted.step(&mut [(&mut plain, &[token])], Route::Served)?; }
                assert_eq!(mounted.state(&ours)?, mounted.state(&plain)?);
            }
            mounted.close(ours)?;
            mounted.close(plain)?;
            let error = map_lossless(&mut mounted, &[prompt], 8, 1, &mut Report::new("ling33-golden")).expect_err("there are no swaps");
            assert!(error.to_string().contains("swaps no experts"), "{error:#}");
            Ok(())
        })
    }

    /// The packed prompts fit one unit.
    #[test]
    fn the_packs_fit_the_launch() -> Result<()> {
        for (unit, rows) in [(2752, 300), (1152, 300), (256, 89)] {
            assert_eq!(packed_rows(unit)?, rows);
            assert!((0..BATCH).map(|n| rows - 17 * n).sum::<usize>() <= unit);
        }
        assert!(packed_rows(64).is_err());
        Ok(())
    }

    /// Every layer has its parts under its own name, and a part is exactly the bytes of its slot: a changed byte at either
    /// end of one changes that part of that slot and nothing else.
    #[test]
    fn the_parts_of_a_slot_are_its_own_bytes_of_every_layer() -> Result<()> {
        on_fixture(1, |rig| {
            let (engine, library) = (rig.backend.engine(), rig.backend.library());
            let state = |s: &Placement| sequence_state(engine, s, |gpu, buffer, out| rig.backend.read(gpu, buffer, out));
            let all = || (0..SLOTS).map(|slot| state(&Placement { slot, ..Default::default() })).collect::<Result<Vec<_>>>();
            let mut before = all()?;
            let cfg = &engine.cfg;
            let names = (0..cfg.layers).flat_map(|layer| match kda_ordinal(cfg, layer) {
                Some(_) => vec![format!("layer {layer} KDA state, GPU 0"), format!("layer {layer} convolution tail, GPU 0")],
                None => vec![format!("layer {layer} CSA tail, GPU 0"), format!("layer {layer} records, GPU 0"), format!("layer {layer} index keys, GPU 0")],
            }).collect::<Vec<_>>();
            let (kda, mla) = (cfg.kda_layers(), cfg.mla_layers());
            assert!(kda.len() > 1 && mla.len() > 1 && names.len() == 2 * kda.len() + 3 * mla.len());
            for parts in &before { assert_eq!(parts.iter().map(|part| part.name.clone()).collect::<Vec<_>>(), names); }
            let flip = |buffer: Buffer, at: usize| -> Result<()> {
                let byte = view(buffer, at, 1)?;
                let mut old = [0];
                rig.backend.read(0, byte, &mut old)?;
                Ok(library.copy_h2d(byte, &[!old[0]])?)
            };

            for (buf, name) in [(Buf::KdaState(1), format!("layer {} KDA state, GPU 0", kda[1])),
                (Buf::KdaConv(1), format!("layer {} convolution tail, GPU 0", kda[1])), (Buf::Tails(1), format!("layer {} CSA tail, GPU 0", mla[1]))] {
                let of_layer = engine.buffer(0, 0, buf)?;
                let per_slot = of_layer.bytes / SLOTS;
                for (slot, at) in [(2, 2 * per_slot), (2, 3 * per_slot - 1), (SLOTS - 1, of_layer.bytes - 1), (0, 0)] {
                    flip(of_layer, at)?;
                    let after = all()?;
                    for (n, (was, is)) in before.iter().zip(&after).enumerate() {
                        let changed = was.iter().zip(is).filter(|(was, is)| was != is).map(|(_, is)| is.name.as_str()).collect::<Vec<_>>();
                        assert_eq!(changed, if n == slot { vec![name.as_str()] } else { Vec::new() }, "byte {at} of {buf:?}, slot {n}");
                    }
                    before = after;
                }
            }
            assert!(state(&Placement { slot: SLOTS, ..Default::default() }).is_err());
            Ok(())
        })
    }

    /// The records of a sequence are those of its committed rows, and its index keys those of its complete blocks, on its
    /// own units and in the order of the sequence.
    #[test]
    fn the_records_and_keys_of_a_sequence_are_its_committed_rows() -> Result<()> {
        on_fixture(1, |rig| {
            let (engine, library) = (rig.backend.engine(), rig.backend.library());
            let state = |s: &Placement| sequence_state(engine, s, |gpu, buffer, out| rig.backend.read(gpu, buffer, out));
            // 70 rows: a record page and six rows of the next one, and 17 complete blocks, all in unit 5.
            const SCALES: usize = INDEX_PAGE_BLOCKS * INDEX_KEY_BYTES;
            let sequence = Placement { slot: 1, pages: vec![5, 2, 9], len: 70, ..Default::default() };
            let layer = engine.cfg.mla_layers()[1];
            let layout = &engine.gpus[0].cache.layout;
            let (page, keys) = (layout.page_bytes, layout.index_page_bytes);
            let row = page / PAGE_ROWS;
            let mut before = state(&sequence)?;
            for (buf, what, at, own) in [(Buf::Records(1), "records", 20 * page, true), (Buf::Records(1), "records", 21 * page - 1, true),
                (Buf::Records(1), "records", 21 * page, true), (Buf::Records(1), "records", 21 * page + 6 * row - 1, true),
                (Buf::Records(1), "records", 21 * page + 6 * row, false), (Buf::Records(1), "records", 22 * page, false),
                (Buf::Records(1), "records", 8 * page, false), (Buf::Records(1), "records", 0, false),
                (Buf::IndexKeys(1), "index keys", 5 * keys, true), (Buf::IndexKeys(1), "index keys", 5 * keys + 17 * INDEX_KEY_BYTES - 1, true),
                // The key of the open block, the scales of the 17 complete ones behind all 64 keys, and the open block's scale.
                (Buf::IndexKeys(1), "index keys", 5 * keys + 17 * INDEX_KEY_BYTES, false), (Buf::IndexKeys(1), "index keys", 5 * keys + SCALES, true),
                (Buf::IndexKeys(1), "index keys", 5 * keys + SCALES + 17 * INDEX_SCALE_BYTES - 1, true),
                (Buf::IndexKeys(1), "index keys", 5 * keys + SCALES + 17 * INDEX_SCALE_BYTES, false), (Buf::IndexKeys(1), "index keys", 2 * keys, false)] {
                let byte = view(engine.buffer(0, 0, buf)?, at, 1)?;
                let mut old = [0];
                rig.backend.read(0, byte, &mut old)?;
                library.copy_h2d(byte, &[!old[0]])?;
                let after = state(&sequence)?;
                let changed = before.iter().zip(&after).filter(|(was, is)| was != is).map(|(_, is)| is.name.clone()).collect::<Vec<_>>();
                assert_eq!(changed, if own { vec![format!("layer {layer} {what}, GPU 0")] } else { Vec::new() }, "byte {at} of the {what}");
                before = after;
            }
            // The same rows on other units, or fewer of them, are another state; rows without their unit are refused.
            assert_ne!(state(&Placement { pages: vec![2, 5, 9], ..sequence.clone() })?, before);
            assert_ne!(state(&Placement { len: 66, ..sequence.clone() })?, before);
            assert!(state(&Placement { len: 800, ..sequence }).is_err());
            Ok(())
        })
    }

    /// Every case runs through the served backend on the fixture, whose programs compute nothing: the calls, the pages, the
    /// slots and the index pages of every case are the real ones, and each case reports under its name.
    #[test]
    fn every_case_runs_through_the_backend() -> Result<()> {
        on_fixture(2, |rig| {
            let sizes = rig.backend.sizes();
            let tokens = (0..2000u32).map(|n| 3 + n * 31 % 200).collect::<Vec<_>>();
            let cases = |title: &str, prefill: usize| Cases { title: title.into(), graphs: false, page_rows: UNIT_ROWS, scored: SCORED, cuts_must_match: true,
                one_route_rows: None, prompts: (0..BATCH).map(|n| tokens[n * 7..n * 7 + 700].to_vec()).collect(), prefill, decode: 64, waves: sizes.prefill.waves,
                decode_rows: sizes.decode_rows, every_bucket: true, resume_at: Vec::new(), tiers: vec![Tier::Device] };
            let runs = [cases("", 600), cases("across an index page: ", BEFORE_INDEX_PAGE)];
            let mut report = Report::new("ling33-golden");
            check(&rig.backend, &crate::families::ling33::prefix::tests::on_the_cards(8), &runs, true, None, None, &mut report)?;
            assert!(report.failed().is_empty(), "{:?}", report.failed());
            assert!(report.checks.iter().all(|check| check.gated || !(check.name.contains("packed") || check.name.contains("cut at row 256"))));
            // With programs that keep one route up to 129 rows, the long cuts and the pack of 1,098 rows are reported, and a
            // prompt of 129 rows in two calls and a pack of 126 rows are gated in their place.
            let capped = runs.clone().map(|cases| Cases { one_route_rows: Some(129), ..cases });
            let mut short = Report::new("ling33-golden");
            check(&rig.backend, &crate::families::ling33::prefix::tests::on_the_cards(8), &capped, true, Some(129), None, &mut short)?;
            assert!(short.failed().is_empty(), "{:?}", short.failed());
            let gated = |name: &str| short.checks.iter().find(|check| check.name == name).unwrap_or_else(|| panic!("{name} missing from {:?}",
                short.checks.iter().map(|check| &check.name).collect::<Vec<_>>())).gated;
            assert!(!gated("prefill in two calls, cut at row 256 (600 rows: the programs keep one route up to 129)"));
            // A page has 256 rows, so a prompt of 129 has no boundary and is cut in its middle.
            assert!(UNIT_ROWS > 129 && gated("prefill of 129 rows in two calls, cut at row 64") && gated("across an index page: prefill of 129 rows in two calls, cut at row 64"));
            let usual = short.checks.iter().filter(|check| check.name.starts_with("prompt 0 packed with 3 others equals it alone (")).collect::<Vec<_>>();
            assert!(usual.len() == 1 && !usual[0].gated && usual[0].name.ends_with(" in the pack)"), "{:?}", usual.iter().map(|check| &check.name).collect::<Vec<_>>());
            assert!(gated("prompt 0 packed with 3 others equals it alone") && gated("prompt 3 packed with 3 others equals it alone"));
            let names = report.checks.iter().map(|check| check.name.as_str()).collect::<Vec<_>>();
            for name in ["a sequence in a reused slot equals it in a fresh one", "prefill with 2 units in flight equals one",
                "prefill in two calls, cut at row 256", "eager decode equals served decode", "decode at 8 rows per step equals one row per step",
                "decode at 64 rows per step equals one row per step", "sequence 3 in a batch of 4 equals it alone",
                "across an index page: sequence 0 in a batch of 4 equals it alone", "prompt 3 packed with 3 others equals it alone",
                "proposed rows that are all kept equal the same rows as final ones",
                "across an index page: rows after a partial keep equal never having proposed the rejected ones",
                "sequence 2 in a batch of 4: rows after a partial keep equal never having proposed the rejected ones"] {
                assert!(names.contains(&name), "{name} missing from {names:?}");
            }
            // This launch keeps its snapshots on the cards alone, and its prompts are too short for a restore at row 1,000:
            // the restores it runs are there, and the ones it does not run are named with the reason.
            for name in ["restore at row 100 from the device tier", "restore at row 256, the end of 16 decoded rows, from the device tier",
                "4 restores at once at row 256 from the device tier: request 3 equals it restored alone"] {
                assert!(names.contains(&name), "{name} missing from {names:?}");
            }
            let skipped = report.checks.iter().filter(|check| check.skipped).map(|check| (check.name.as_str(), check.detail.as_str())).collect::<Vec<_>>();
            assert_eq!(skipped, [("restores from the host tier", "not run: the launch has no main memory for snapshots (--host-cache-bytes 0)"),
                ("restores at row 1000", "not run: they read 1120 tokens of the long prompt, which has 700; a larger --prompt-rows runs them"),
                ("a request that leaves a snapshot of 257 rows at row 128 goes on from it",
                    "not run: by design: Ling-3.3-flash has its recurrent states only where a snapshot ends, so the request starts cold")]);
            assert!(report.checks.iter().all(|check| check.waits_for.is_none() && (check.skipped || !check.name.contains("host tier"))));
            // The drafter's stand-in is gone again, and every page is back.
            assert!(rig.backend.host().taps.is_none());
            Ok(())
        })
    }

    /// Beside a drafter the proposed rows are still the case's own, the drafter gets the states of every row of them, and it is
    /// still there afterwards: the next prefill hands it its states, and its rings end where a request that drafts does.
    /// Planted mistake: the launch has no drafter after a step of proposed rows.
    #[test]
    fn a_drafter_stays_and_gets_the_states_of_the_cases_own_rows() -> Result<()> {
        use crate::families::ling33::draft::tests::drafting;
        use cuteafd_core::MlaKvLayout::Fp8;
        type Tapped = std::rc::Rc<std::cell::RefCell<Vec<(usize, TapRows)>>>;
        struct Recorder(Tapped);
        impl Taps for Recorder {
            fn tap(&self, boundary: usize, _: Buffer, _: Option<Buffer>, rows: TapRows) -> Result<()> { self.0.borrow_mut().push((boundary, rows)); Ok(()) }
        }
        drafting(1, Fp8, Fp8, |mut bench| {
            let tokens = prompts(700).remove(0);
            // Six rows behind a prompt of 100, two of them kept. The card has their tokens, and none that the drafter chose.
            let own = [11, 7, 13, 5, 17, 3];
            let step = |backend: &Served<'_>, frontier: &dyn Fn(usize) -> Result<(usize, usize)>| -> Result<()> {
                let mut mounted = Mounted::new(backend, &on_the_cards(8))?;
                let mut request = mounted.open(0, 300)?;
                mounted.prefill(&mut request, &tokens[..100], 1, 1)?;
                let logits = mounted.propose(&mut [(&mut request, &own, 2)])?;
                assert_eq!((logits.len(), request.len), (6, 102));
                let mut ids = [0u8; 6 * 4];
                let buffer = backend.engine().lead().wave_buffer(0, "ids")?;
                backend.engine().drain()?;
                backend.read(0, view(buffer, 0, ids.len())?, &mut ids)?;
                assert_eq!(ids, own.map(u32::to_le_bytes).concat()[..]);
                // The requests of the check do not draft, so nothing goes into their rings.
                assert_eq!(frontier(0)?, (0, 0));
                mounted.close(request)
            };
            step(&bench.rig.backend, &|slot| bench.frontier(slot))?;
            let (mut request, mut draft) = (bench.admit(1, 300)?, DraftState::default());
            bench.prefill(&bench.rig.pages, &mut request, &mut draft, 100)?;
            for kept in [3, 0, 6] {
                let start = request.len;
                bench.round(&mut request, &mut draft, kept)?;
                assert_eq!((request.len, bench.frontier(1)?), (start + kept, (0, start + kept)));
            }

            // The small model's list hands no states to a drafter, so here every layer does.
            let (tapped, layers) = (Tapped::default(), bench.rig.cfg().layers);
            bench.rig.backend.tap_every_layer(Box::new(Recorder(tapped.clone())));
            step(&bench.rig.backend, &|slot| bench.frontier(slot))?;
            // The prefill's last call, whose rows are scored, and the step.
            assert_eq!(tapped.take(), [SCORED, 6].iter().flat_map(|&rows| (1..=layers).map(move |boundary| (boundary, TapRows { first: 0, rows, to: 0 })))
                .collect::<Vec<_>>());
            let sizes = bench.rig.backend.sizes();
            let cases = Cases { title: String::new(), graphs: false, page_rows: UNIT_ROWS, scored: SCORED, cuts_must_match: true, one_route_rows: None,
                prompts: prompts(700), prefill: 600, decode: 64, waves: 1, decode_rows: sizes.decode_rows, every_bucket: true, resume_at: Vec::new(),
                tiers: vec![Tier::Device] };
            let mut report = Report::new("ling33-golden");
            proposals(&mut Mounted::new(&bench.rig.backend, &on_the_cards(8))?, &cases, &mut report)?;
            assert!(report.failed().is_empty() && report.checks.len() == 2 + BATCH, "{:?}", report.checks.iter().map(|check| &check.name).collect::<Vec<_>>());
            assert!(tapped.borrow().iter().any(|&(_, rows)| rows.rows == 8));
            Ok(())
        })
    }

    /// The cases of [`check`] in its order. The stand-in lists what two GPUs send each other, and all the cases together would
    /// fill the list, so it is emptied in between.
    fn check_in_parts(rig: &super::super::scheduler::fixture::Rig<'_>, args: &PrefixArgs, runs: &[Cases], report: &mut Report) -> Result<()> {
        let (sizes, (fixture, library)) = (rig.backend.sizes(), rig.fixture());
        let mut mounted = Mounted::new(&rig.backend, args)?;
        let forget = |mounted: &mut Mounted<'_, '_>| -> Result<()> {
            mounted.cache()?.1.drain().map_err(anyhow::Error::from_boxed)?;
            rig.backend.engine().drain()?;
            fixture.forget_peer_operations(library)
        };
        forget(&mut mounted)?;
        reuse(&mut mounted, &runs[0], sizes.slots - 1, report)?;
        for cases in runs {
            shapes(&mut mounted, cases, report)?;
            forget(&mut mounted)?;
        }
        packed(&mut mounted, &runs[0], packed_rows(sizes.prefill.rows)?, true, report)?;
        for cases in runs { proposals(&mut mounted, cases, report)?; }
        for at in RESUME_AT {
            forget(&mut mounted)?;
            restored(&mut mounted, &runs[0], &[at], report)?;
        }
        Ok(())
    }

    /// With BMS records every case runs too: steps end with the page, proposed rows as well, and restores go on inside a page
    /// from the cards and from main memory. Of the cases that are gated with FP8 records all are gated here but one, the cut
    /// at the end of a page.
    #[test]
    fn every_case_runs_with_bms_records() -> Result<()> {
        use crate::{families::ling33::prefix::tests::{served, with, HOST}, shared::prefix::budget::HostBudget};
        use cuteafd_core::MlaKvLayout::{Fp8, I4m, I4mRopeI8};
        let mut fp8 = Vec::new();
        for (gpus, kv) in [(1, Fp8), (1, I4m), (2, I4mRopeI8), (2, I4m)] {
            let mut gates = Vec::new();
            on_cards(with(gpus, kv), |rig| {
                let rig = rig.with_host(HOST);
                let sizes = rig.backend.sizes();
                let cases = |title: &str, prefill: usize| Cases { title: title.into(), graphs: false, page_rows: UNIT_ROWS, scored: SCORED, cuts_must_match: cuts_give_the_same_bits(true, kv),
                    one_route_rows: None, prompts: prompts(700), prefill, decode: 64, waves: 1, decode_rows: sizes.decode_rows, every_bucket: true,
                    resume_at: Vec::new(), tiers: vec![Tier::Device] };
                let mut report = Report::new("ling33-golden");
                let args = PrefixArgs { prefix_cache_entries: 8, host_cache_bytes: HostBudget::Bytes(HOST), ..served() };
                check_in_parts(&rig, &args, &[cases("", 600), cases("across an index page: ", BEFORE_INDEX_PAGE)], &mut report)?;
                assert!(report.failed().is_empty(), "{kv} on {gpus} GPUs: {:?}", report.failed());
                // The names of restores begin with the record, unless it is FP8.
                let record = if kv == Fp8 { String::new() } else { format!("{} ", kv.label()) };
                let names = report.checks.iter().map(|check| check.name.clone()).collect::<Vec<_>>();
                for name in ["decode at 64 rows per step equals one row per step".to_owned(), "rows after a partial keep equal never having proposed the rejected ones".to_owned(),
                    format!("{record}restore at row 100 from the device tier"), format!("{record}restore at row 257 from the host tier, then 100 prefilled and 16 decoded rows")] {
                    assert!(names.contains(&name), "{name} missing from {names:?}");
                }
                let of = |gated: bool| report.checks.iter().filter(|check| check.gated == gated && !check.skipped)
                    .map(|check| if record.is_empty() { check.name.clone() } else { check.name.replace(&record, "") }).collect::<Vec<_>>();
                gates = of(true);
                let cuts = ["prefill in two calls, cut at row 256", "prefill in two calls, cut at row 383", "across an index page: prefill in two calls, cut at row 127"];
                assert_eq!(of(false), cuts[usize::from(!kv.is_bms())..], "what {kv} on {gpus} GPUs reports only");
                Ok(())
            })?;
            if kv == Fp8 { fp8 = gates; continue; }
            fp8.retain(|name| name != "prefill in two calls, cut at row 256");
            assert_eq!(gates, fp8, "what {kv} on {gpus} GPUs gates");
            assert_eq!(gates.len(), 111);
        }
        Ok(())
    }

    /// With BMS records a prompt alone is one call, as each prompt of a pack: its full page is sealed before the attention of each
    /// MLA layer in both, and nothing behind it. In calls that end where the scored rows begin and at the page's end, the
    /// attention reads that page open. With FP8 records the prompt alone runs in those calls as before.
    #[test]
    fn a_prompt_alone_seals_its_pages_where_a_pack_does() -> Result<()> {
        use crate::families::ling33::prefix::tests::with;
        use cuteafd_core::MlaKvLayout::{Fp8, I4m, I4mRopeI8};
        for (gpus, kv) in [(1, Fp8), (1, I4m), (2, I4m), (1, I4mRopeI8)] {
            on_cards(with(gpus, kv), |rig| {
                let mut mounted = Mounted::new(&rig.backend, &on_the_cards(8))?;
                // What GPU 0 launches for its MLA layers: rows, or pages that are sealed.
                let mut launched = |run: &mut dyn FnMut(&mut Mounted<'_, '_>, &mut [Placement]) -> Result<Rows>| -> Result<Vec<(&'static str, u64)>> {
                    let mut s = [72, 89].into_iter().enumerate().map(|(slot, rows)| mounted.open(slot, rows)).collect::<Result<Vec<_>>>()?;
                    rig.record()?;
                    run(&mut mounted, &mut s)?;
                    let found = rig.all_launched()?.into_iter().filter(|launch| launch.gpu == 0).filter_map(|launch|
                        [("bms_seal_from", 1), ("bms_seal", 2), ("sparse_mla", 0)].into_iter().find(|(part, _)| launch.name.contains(part)).map(|(part, at)| (part, launch.scalars[at])))
                        .collect();
                    s.into_iter().try_for_each(|s| mounted.close(s))?;
                    Ok(found)
                };
                let tokens = prompts(89);
                let packed = launched(&mut |mounted, s| {
                    let [first, second] = s else { unreachable!() };
                    mounted.prefill_packed(&mut [(first, &tokens[0][..72]), (second, &tokens[1])])
                })?;
                let alone = launched(&mut |mounted, s| mounted.prefill_solo(&mut s[0], &tokens[0][..72]))?;
                let in_calls = launched(&mut |mounted, s| mounted.prefill(&mut s[0], &tokens[0][..72], 1, 1))?;
                let layers = 2 / gpus;
                if kv == Fp8 {
                    assert_eq!((packed, &alone), ([("sparse_mla", 161)].repeat(layers), &in_calls));
                    assert_eq!(alone, [("sparse_mla", 32), ("sparse_mla", 32), ("sparse_mla", 40), ("sparse_mla", 40)]);
                    return Ok(());
                }
                assert_eq!(packed, [("bms_seal_from", 2), ("sparse_mla", 161)].repeat(layers), "a pack with {kv} on {gpus} GPUs");
                assert_eq!(alone, [("bms_seal_from", 1), ("sparse_mla", 72)].repeat(layers), "alone with {kv} on {gpus} GPUs");
                let calls = [vec![("sparse_mla", 32)].repeat(layers), vec![("sparse_mla", 32), ("bms_seal", 1)].repeat(layers), vec![("sparse_mla", 8)].repeat(layers)].concat();
                assert_eq!(in_calls, calls, "in calls with {kv} on {gpus} GPUs");
                Ok(())
            })?;
        }
        Ok(())
    }

    /// BMS records: the state has the rows' records, the headers of their pages and the open page's rows, and nothing else.
    #[test]
    fn the_state_has_the_headers_and_the_open_rows_of_bms_records() -> Result<()> {
        use crate::families::ling33::prefix::tests::{setups, with};
        for (gpus, kv) in setups().filter(|(_, kv)| kv.is_bms()) {
            on_cards(with(gpus, kv), |rig| {
                let engine = rig.backend.engine();
                let state = |s: &Placement| sequence_state(engine, s, |gpu, buffer, out| rig.backend.read(gpu, buffer, out));
                // 70 rows: the pages 20 and 21 in unit 5, and six open rows in slot 1.
                let sequence = Placement { slot: 1, pages: vec![5, 2, 9], len: 70, ..Default::default() };
                let gpu = engine.lead().cache.layout.owners.card(1, gpus);
                let (layer, cache) = (engine.cfg.mla_layers()[1], &engine.gpus[gpu].cache);
                let (page, record) = (cache.layout.page_bytes, kv.record_bytes_for(512, 64));
                let (records, open) = (engine.buffer(gpu, 0, Buf::Records(1))?, engine.buffer(gpu, 0, Buf::OpenRows(1))?);
                let slot = cache.open.as_ref().context("open pages")?.segment().bytes();
                let mut before = state(&sequence)?;
                for (buffer, what, at, own) in [(records, "records", 20 * page, true), (records, "records", 21 * page - 1, true),
                    (records, "records", 21 * page + 6 * record - 1, true), (records, "records", 21 * page + 6 * record, false),
                    (records, "records", 21 * page + 64 * record - 1, false), (records, "records", 21 * page + 64 * record, true), (records, "records", 22 * page - 1, true),
                    (records, "records", 22 * page, false), (open, "open page", slot, true), (open, "open page", slot + 6 * 1024 - 1, true),
                    (open, "open page", slot + 6 * 1024, false), (open, "open page", 0, false), (open, "open page", 2 * slot, false)] {
                    let byte = view(buffer, at, 1)?;
                    let mut old = [0];
                    rig.backend.read(gpu, byte, &mut old)?;
                    rig.backend.library().copy_h2d(byte, &[!old[0]])?;
                    let after = state(&sequence)?;
                    let changed = before.iter().zip(&after).filter(|(was, is)| was != is).map(|(_, is)| is.name.clone()).collect::<Vec<_>>();
                    assert_eq!(changed, if own { vec![format!("layer {layer} {what}, GPU {gpu}")] } else { Vec::new() }, "{kv}: byte {at} of the {what}");
                    before = after;
                }
                // At the end of a page nothing is open.
                assert!(state(&Placement { len: 128, ..sequence })?.iter().all(|part| !part.name.contains("open page")));
                Ok(())
            })?;
        }
        Ok(())
    }

    /// With graphs the same cases run, in the order of [`check`]: the served decode replays graphs at every bucket, the eager
    /// one replays none, and rows that may be rejected get their graphs at their first step.
    #[test]
    fn every_case_runs_with_graphs() -> Result<()> {
        // Graph admission subtracts process-wide ledger growth from the fixture's last free-memory sample.
        // Other tests can allocate an official model on the same ordinals between prewarm and the first proposal.
        // GRAPHS serializes graph owners only, so give this fixture its own ledger.
        const CHILD: &str = "CUTEAFD_LING33_GOLDEN_GRAPHS_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe()?)
                .args(["--exact", "families::ling33::golden::tests::every_case_runs_with_graphs", "--nocapture"])
                .env(CHILD, "1").output()?;
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed; 0 failed"),
                "isolated graph golden failed ({}): {stdout}\n{}", output.status, String::from_utf8_lossy(&output.stderr));
            return Ok(());
        }
        for device in [0, 1] {
            use cuteafd_ffi::memory_ledger::{current_bytes, Space};
            assert_eq!(current_bytes(Space::Device, device), 0, "golden fixture shares GPU {device}'s ledger");
        }
        for gpus in [1, 2] {
            on_cards(Setup { gpus, waves: 2, plan: |_, planned| planned, marks: MARKS, sparks: &[], kv: cuteafd_core::MlaKvLayout::Fp8 }, |rig| {
                let rig = rig.with_graphs()?;
                let sizes = rig.backend.sizes();
                let tokens = (0..2000u32).map(|n| 3 + n * 31 % 200).collect::<Vec<_>>();
                let cases = |title: &str, prefill: usize| Cases { title: title.into(), graphs: true, page_rows: UNIT_ROWS, scored: SCORED, cuts_must_match: true, one_route_rows: None,
                    prompts: (0..BATCH).map(|n| tokens[n * 7..n * 7 + 700].to_vec()).collect(), prefill, decode: 64, waves: sizes.prefill.waves,
                    decode_rows: sizes.decode_rows, every_bucket: true, resume_at: Vec::new(), tiers: vec![Tier::Device] };
                let runs = [cases("", 600), cases("across an index page: ", BEFORE_INDEX_PAGE)];
                let mut report = Report::new("ling33-golden");
                let held = rig.backend.engine().graphs.as_ref().context("no graphs")?.held();
                check_in_parts(&rig, &crate::families::ling33::prefix::tests::on_the_cards(8), &runs, &mut report)?;
                assert!(report.failed().is_empty(), "{gpus} GPUs: {:?}", report.failed());
                let names = report.checks.iter().map(|check| check.name.as_str()).collect::<Vec<_>>();
                for name in ["the reference decode replays captured graphs", "a batch of 4 replays captured graphs", "eager decode equals graph decode",
                    "decode at 4 rows per step equals one row per step", "eager decode at 48 rows per step equals graph decode",
                    "across an index page: eager decode at 64 rows per step equals graph decode", "restore at row 257 from the device tier",
                    "rows after a partial keep equal never having proposed the rejected ones"] {
                    assert!(names.contains(&name), "{gpus} GPUs: {name} missing from {names:?}");
                }
                // Only the steps whose rows may be rejected made graphs after the start.
                let graphs = rig.backend.engine().graphs.as_ref().context("no graphs")?;
                let (after, ran) = (graphs.held(), graphs.ran.get());
                assert!(after.iter().zip(&held).all(|(after, held)| after > held && after < &(2 * held)) && ran[0] > 0 && ran[2] == 0, "{gpus} GPUs: {held:?} {after:?} {ran:?}");
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Four prompts of `tokens` tokens, each with a text of its own.
    fn prompts(tokens: usize) -> Vec<Vec<u32>> {
        let text = (0..tokens as u32 + 21).map(|n| 3 + n * 31 % 200).collect::<Vec<_>>();
        (0..BATCH).map(|n| text[n * 7..n * 7 + tokens].to_vec()).collect()
    }

    fn long(rig: &Rig<'_>, tokens: usize) -> Cases {
        let sizes = rig.backend.sizes();
        Cases { title: String::new(), graphs: false, page_rows: UNIT_ROWS, scored: SCORED, cuts_must_match: true, one_route_rows: None, prompts: prompts(tokens), prefill: 600, decode: 64,
            waves: sizes.prefill.waves, decode_rows: sizes.decode_rows, every_bucket: false, resume_at: Vec::new(), tiers: Vec::new() }
    }

    /// Bytes in all that a snapshot keeps, since the kernels of the fixture write none. Every slot's states get bytes of
    /// their own, so a slot that no mark was copied into is seen. Every unit gets the same bytes: rows that two requests
    /// compute for the same tokens are then equal in whatever units they lie, as they are on a card.
    fn fill_as_computed(rig: &Rig<'_>) -> Result<()> {
        fill(rig)?;
        for (gpu, card) in rig.backend.engine().gpus.iter().enumerate() {
            let layout = &card.cache.layout;
            for (which, buffer, unit) in [(3, card.cache.records(), pools::UNIT_PAGES * layout.page_bytes), (4, card.cache.keys(), layout.index_page_bytes)] {
                let (mut data, pattern) = (coded(gpu, which, buffer.bytes), coded(gpu, which, unit));
                for bank in 0..layout.banks {
                    let units = if which == 3 { layout.bank(bank) } else { layout.index_bank(bank) };
                    for (at, byte) in data[units].iter_mut().enumerate() { *byte = pattern[at % unit]; }
                }
                write(rig, gpu, buffer, &data)?;
            }
        }
        Ok(())
    }

    /// A launch with `--prefix-cache-entries 0`, whose plan has no marks and no main memory for snapshots, on one GPU and on
    /// two: the self-test opens the cache that keeps nothing, runs every other case through it, and names the restores.
    #[test]
    fn a_launch_that_keeps_no_snapshots_runs_every_other_case() -> Result<()> {
        for gpus in [1, 2] {
            on_cards(Setup { gpus, waves: 2, plan: |_, planned| planned, marks: 0, sparks: &[], kv: cuteafd_core::MlaKvLayout::Fp8 }, |rig| {
                let sizes = rig.backend.sizes();
                assert_eq!((sizes.marks, sizes.host_bytes), (0, 0));
                let tokens = (0..2000u32).map(|n| 3 + n * 31 % 200).collect::<Vec<_>>();
                let cases = |title: &str, prefill: usize| Cases { title: title.into(), graphs: false, page_rows: UNIT_ROWS, scored: SCORED, cuts_must_match: true, one_route_rows: None,
                    prompts: (0..BATCH).map(|n| tokens[n * 7..n * 7 + 1300].to_vec()).collect(), prefill, decode: 64, waves: sizes.prefill.waves,
                    decode_rows: sizes.decode_rows, every_bucket: false, resume_at: Vec::new(), tiers: vec![Tier::Device] };
                let runs = [cases("", 600), cases("across an index page: ", BEFORE_INDEX_PAGE)];
                let mut report = Report::new("ling33-golden");
                check(&rig.backend, &crate::families::ling33::prefix::tests::on_the_cards(0), &runs, true, None, None, &mut report)?;
                assert!(report.failed().is_empty(), "{gpus} GPUs: {:?}", report.failed());
                let why = "not run: the launch keeps no snapshots (--prefix-cache-entries 0, 0 marks on a card)";
                let skipped = report.checks.iter().filter(|check| check.skipped).map(|check| (check.name.as_str(), check.detail.as_str())).collect::<Vec<_>>();
                assert_eq!(skipped, [("restores from the device tier", why), ("restores from the host tier", why)], "{gpus} GPUs");
                let run = report.checks.iter().filter(|check| !check.skipped).collect::<Vec<_>>();
                assert!(run.len() > 20 && run.iter().all(|check| check.pass && !check.name.contains("restore")), "{gpus} GPUs: {} checks", run.len());
                report.verdict()
            })?;
        }
        Ok(())
    }

    /// The restores of a launch with main memory for snapshots, on one GPU and on two: from the cards and from main memory,
    /// behind a prompt and behind an answer, alone and four at once, at every length. Only the requests that leave a
    /// snapshot inside it are not run, and say that this is the family's design.
    #[test]
    fn requests_go_on_from_snapshots_on_the_cards_and_in_main_memory() -> Result<()> {
        for gpus in [1, 2] {
            on_cards(Setup { gpus, waves: 2, plan: |_, planned| planned, marks: MARKS, sparks: &[], kv: cuteafd_core::MlaKvLayout::Fp8 }, |rig| {
                let rig = rig.with_host(HOST);
                let args = PrefixArgs { prefix_cache_entries: 8, host_cache_bytes: HostBudget::Bytes(HOST), ..served() };
                let mut mounted = Mounted::new(&rig.backend, &args)?;
                fill_as_computed(&rig)?;
                let (mut report, (fixture, library)) = (Report::new("ling33-golden"), rig.fixture());
                for at in RESUME_AT {
                    restored(&mut mounted, &long(&rig, 1300), &[at], &mut report)?;
                    // The stand-in lists what two GPUs send each other, and all the lengths together would fill the list.
                    mounted.cache()?.1.drain().map_err(anyhow::Error::from_boxed)?;
                    rig.backend.engine().drain()?;
                    fixture.forget_peer_operations(library)?;
                }
                assert!(report.failed().is_empty(), "{gpus} GPUs: {:?}", report.failed());
                // Three checks behind a prompt, three behind an answer and four requests at once, at four lengths on two tiers.
                let (run, skipped): (Vec<_>, Vec<_>) = report.checks.iter().partition(|check| !check.skipped);
                assert!(run.len() == (3 + 3 + 4) * 4 * 2 && run.iter().all(|check| check.pass && check.gated), "{gpus} GPUs: {} checks", run.len());
                for tier in ["device", "host"] {
                    for name in [format!("restore at row 1000 from the {tier} tier"), format!("restore at row 257 from the {tier} tier, again after both continued"),
                        format!("restore at row 100, the end of 16 decoded rows, from the {tier} tier, then 100 prefilled and 16 decoded rows"),
                        format!("4 restores at once at row 1000 from the {tier} tier: request 0 equals it restored alone")] {
                        assert!(run.iter().any(|check| check.name == name), "{name} missing");
                    }
                }
                assert_eq!(skipped.iter().map(|check| (check.name.clone(), check.pass, check.gated)).collect::<Vec<_>>(),
                    RESUME_AT.map(|at| (format!("a request that leaves a snapshot of {at} rows at row {} goes on from it", at / 2), false, false)));
                assert!(skipped.iter().all(|check| check.detail.starts_with("not run: by design")), "{}", skipped[0].detail);
                // Nothing is left of the cases: every unit and every mark on the cards is free again.
                let (cache, family) = mounted.cache()?;
                cache.clear(family)?;
                assert_eq!((cache.pool().free(), cache.arena().free()), (cache.pool().capacity(), MARKS));
                Ok(())
            })?;
        }
        Ok(())
    }

    /// What a launch has no memory for is not run and is in the report under its name: no snapshots at all, none in main
    /// memory, snapshots only from a length on, and prompts too short for a restore.
    #[test]
    fn restores_that_a_launch_does_not_run_are_named_with_the_reason() -> Result<()> {
        on_fixture(2, |rig| {
            let skipped = |args: PrefixArgs, tokens: usize| -> Result<(Vec<(String, String)>, usize)> {
                let (mut mounted, mut report) = (Mounted::new(&rig.backend, &args)?, Report::new("ling33-golden"));
                restored(&mut mounted, &long(&rig, tokens), &RESUME_AT, &mut report)?;
                assert!(report.failed().is_empty(), "{:?}", report.failed());
                let run = report.checks.iter().filter(|check| !check.skipped).count();
                Ok((report.checks.into_iter().filter(|check| check.skipped).map(|check| (check.name, check.detail)).collect(), run))
            };
            let none = "not run: the launch keeps no snapshots (--prefix-cache-entries 0, 3 marks on a card)".to_owned();
            assert_eq!(skipped(on_the_cards(0), 1300)?, (vec![("restores from the device tier".to_owned(), none.clone()), ("restores from the host tier".to_owned(), none)], 0));
            let (names, run) = skipped(PrefixArgs { prefix_cache_min_tokens: 200, ..on_the_cards(8) }, 500)?;
            assert_eq!(names, [("restores from the host tier", "not run: the launch has no main memory for snapshots (--host-cache-bytes 0)"),
                ("restores at row 100", "not run: --prefix-cache-min-tokens 200 keeps no snapshot that short"),
                ("restores at row 1000", "not run: they read 1120 tokens of the long prompt, which has 500; a larger --prompt-rows runs them"),
                ("a request that leaves a snapshot of 257 rows at row 128 goes on from it",
                    "not run: by design: Ling-3.3-flash has its recurrent states only where a snapshot ends, so the request starts cold")]
                .map(|(name, why)| (name.to_owned(), why.to_owned())));
            assert_eq!(run, (3 + 3 + 4) * 2);
            // Nothing fits: no case is run, and nothing is mounted for one.
            let (names, run) = skipped(on_the_cards(8), 150)?;
            assert_eq!((names.len(), run), (5, 0), "{names:?}");
            Ok(())
        })
    }

    /// A request goes on from the tier that is checked or stops the run: cards that gave their snapshot up have no copy in
    /// main memory to bring back unless the cache keeps one there.
    #[test]
    fn a_request_goes_on_from_the_tier_that_is_checked_or_not_at_all() -> Result<()> {
        on_fixture(1, |rig| {
            let rig = rig.with_host(HOST);
            let args = PrefixArgs { prefix_cache_entries: 8, host_cache_bytes: HostBudget::Bytes(HOST), ..served() };
            let mut mounted = Mounted::new(&rig.backend, &args)?;
            let tokens = &prompts(400)[0];
            for (kept_on, asked) in [(Tier::Device, Tier::Host), (Tier::Device, Tier::Device), (Tier::Host, Tier::Host)] {
                mounted.retain_on(kept_on)?;
                let mut source = mounted.open(0, 400)?;
                let last = mounted.prefill(&mut source, &tokens[..300], 1, 1)?;
                mounted.retain(&source, &tokens[..300], &last[0])?;
                mounted.close(source)?;
                mounted.tier = asked;
                match mounted.restore(1, tokens, 400) {
                    Ok((restored, rows, _)) => {
                        assert_eq!((kept_on, rows), (asked, 300));
                        mounted.close(restored)?;
                    }
                    // Cards alone have no copy in main memory to come back from.
                    Err(error) => assert!(kept_on != asked && format!("{error:#}").contains("no snapshot to go on from"), "{error:#}"),
                }
            }
            Ok(())
        })
    }
}
