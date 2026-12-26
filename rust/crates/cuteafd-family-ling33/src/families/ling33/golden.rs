//! `ling33-golden`: what a served Ling-3.3-flash launch must prove beside answering requests.
//!
//! It takes the engine options of `serve-ling33` and mounts the same runtime ([`with_runtime`]), so what it finds holds for
//! the served launch. Every case compares two ways to run the same rows bit for bit, in the logits and in what the sequence
//! has left on the cards, and has a verdict of its own that names the first difference: one request and several at once,
//! prefill units in flight and one after the other, a prompt in one call and in two, packed prompts and each alone, steps of
//! 1, 8 and `DECODE_ROWS` rows, rows that were proposed and kept or rejected, and a slot that another sequence has used. A
//! launch with pushed weights is compared with a mounted one through `--report` and `--baseline`. The cases that continue
//! from a snapshot are listed as waiting for the prefix cache (#1399). How good the model's answers are is not its business.
use super::{
    dump,
    engine::Engine,
    host::{Rows as TapRows, Taps},
    layers::Buf,
    options::EngineArgs,
    pools::{self, UNIT_ROWS},
    prefill::MIN_ROWS,
    prefix::{Keep, Kept},
    scheduler::{Backend, DraftState, Placement, Sizes, TextOnly},
    startup::with_runtime,
};
use crate::shared::{
    golden_identity::{hex, packed, proposals, reuse, run_tokens, shapes, Cases, Packed, Part, Proposer, Report, Route, Rows, RunArgs, Runner, Tier},
    prefill_pipeline::prefill_units,
    prefix::{view, HostCopyEngine, PrefixArgs},
    qwen::scheduler::{Backend as _, PrefillSeq, Verified},
    token_io::DeviceLogits,
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::prefix::PrefixCache;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_ling33::families::ling33::{cache::{kda_ordinal, mla_bank, INDEX_POOLS_PER_PAGE, INDEX_RECORD_BYTES, PAGE_ROWS}, launch::Launch};
use sha2::{Digest, Sha256};
use std::ops::Range;

/// Rows at the end of every prefill whose logits are compared. Not a whole page.
const SCORED: usize = 40;
/// Requests of the batch that is compared with each of them alone.
const BATCH: usize = 4;
/// Rows of the longest packed prompt, if the unit has room for all of them.
const PACKED: usize = 300;
/// The prompts of the second run end here: their decode rows cross row 256, the end of a record page, of an index page
/// and of a unit of the cache.
const BEFORE_INDEX_PAGE: usize = 250;
/// The prefix lengths of the cases that wait for the prefix cache.
const RESUME_AT: [usize; 3] = [100, 256, 1000];
const PREFIX_CACHE: u32 = 1399;

#[derive(Debug, Clone, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    #[command(flatten)]
    pub run: RunArgs,
    #[command(flatten)]
    pub dump: dump::DumpArgs,
}

/// What the engine keeps of a sequence between steps, layer by layer, so that the first part that differs is where a
/// difference began: of a KDA layer the recurrent state and the convolution tail of the slot on each GPU, and of an MLA
/// layer the open block of the slot, the records of the committed rows and the index keys of their complete blocks on the
/// GPU that has the layer. `read` copies a buffer of a GPU once the steps queued there have run.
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
                ensure!(!cache.kv_cache.is_bms(), "the records of {} pages are not read row by row", cache.kv_cache);
                let (page, row) = (cache.page_bytes, cache.page_bytes / PAGE_ROWS);
                ensure!(pools::units(s.len) <= s.pages.len(), "a sequence of {} rows on {} units", s.len, s.pages.len());
                let records = (0..s.len.div_ceil(PAGE_ROWS)).map(|at| {
                    let start = pools::record_page(&s.pages, at) as usize * page;
                    start..start + row * PAGE_ROWS.min(s.len - at * PAGE_ROWS)
                }).collect::<Vec<_>>();
                part(format!("layer {layer} records, GPU {n}"), n, engine.buffer(n, 0, Buf::Records(bank))?, &records, 0)?;
                // A key of a block that is not complete may be a rejected row's; the row that completes the block writes it.
                let blocks = pools::blocks(s.len);
                let keys = (0..pools::pages(s.len)).map(|at| {
                    let start = s.pages[at] as usize * cache.index_page_bytes;
                    start..start + INDEX_RECORD_BYTES * INDEX_POOLS_PER_PAGE.min(blocks - at * INDEX_POOLS_PER_PAGE)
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
    ensure!(args.engine.max_sequences >= BATCH, "ling33-golden runs {BATCH} requests at once: --max-sequences {} is too few", args.engine.max_sequences);
    ensure!(args.run.prompt_rows.is_none_or(|rows| rows > BEFORE_INDEX_PAGE + 64), "--prompt-rows {} is no long prompt", args.run.prompt_rows.unwrap_or(0));
    Ok(())
}

/// Whether prefill units of different sizes give a row the same bits. With INT8 they do not: the experts run the decode
/// programs up to 64 rows and another export for each size above, and the dense core rounds by the rows of its launch
/// (measured on GLM-5.4, #1416). So a prompt in two calls and a pack are gated on the 16-bit routes alone.
fn sizes_give_the_same_bits(launch: &Launch) -> bool {
    launch.activations().iter().any(|(phase, runs)| *phase == "prefill" && !runs.core.is_int8() && !runs.routed.is_int8())
}

fn plan_runs(args: &GoldenArgs, tokens: &[u32], sizes: &Sizes, same_bits: bool) -> Result<[Cases; 2]> {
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
        let cases = Cases { title: title.into(), graphs: false, page_rows: UNIT_ROWS, scored: SCORED, cuts_must_match: same_bits, prompts, prefill, decode,
            waves, decode_rows, resume_at: Vec::new(), tiers: vec![Tier::Device] };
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

/// The longest call of whole pages that runs as one unit, with nothing else in flight, in a launch of `waves` units.
fn alone_rows(unit: usize, waves: usize) -> Result<usize> {
    for rows in (PAGE_ROWS..=unit).rev().step_by(PAGE_ROWS) {
        if prefill_units(rows, unit, waves, MIN_ROWS)?.len() == 1 { return Ok(rows); }
    }
    bail!("no call of whole pages is a single unit of {unit} rows")
}

/// Stands where a drafter would, so that a step's rows may be rejected. It reads nothing.
struct NoDrafter;

impl Taps for NoDrafter {
    fn tap(&self, _: usize, _: Buffer, _: Option<Buffer>, _: TapRows) -> Result<()> { Ok(()) }
}

type Served<'a> = Backend<'a, TextOnly, Keep>;

/// The served backend with the pages of a prefix cache that keeps nothing.
struct Mounted<'r, 'a> {
    backend: &'r Served<'a>,
    family: Kept<'a>,
    cache: PrefixCache<HostCopyEngine<'a>, ()>,
    /// Rows of a prefill call that is one unit.
    alone: usize,
}

fn rows_of(backend: &Served<'_>, logits: DeviceLogits) -> Result<Rows> {
    Ok(logits.to_host(backend.library())?.chunks_exact(logits.vocab).map(<[f32]>::to_vec).collect())
}

impl Mounted<'_, '_> {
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
}

impl Runner for Mounted<'_, '_> {
    type Sequence = Placement;

    fn open(&mut self, slot: usize, capacity: usize) -> Result<Placement> {
        let backend = self.backend;
        Ok(self.cache.admit_cold(&self.family, capacity, capacity, |pages| backend.placement(pages, slot as i32))?.placement)
    }

    /// The last rows are calls of their own in every run, so that equal prompts end in equal units. The rows before them
    /// run as the scheduler runs them, or with one unit in flight in calls that are no longer than one unit.
    fn prefill(&mut self, s: &mut Placement, tokens: &[u32], waves: usize, rows: usize) -> Result<Rows> {
        let (backend, limits) = (self.backend, self.backend.sizes().prefill);
        ensure!(waves == 1 || waves == limits.waves, "{waves} units in flight are neither one nor the launch's");
        let (before, scored) = tokens.split_at(tokens.len().saturating_sub(SCORED.max(rows)));
        let call = if waves == 1 { self.alone } else { limits.rows * limits.waves };
        for tokens in before.chunks(call) { backend.prefill_device(s, tokens, 0, self.cache.pool())?; }
        let mut out = Rows::new();
        backend.prefill_scored(s, scored, self.cache.pool(), |_, logits| { out.extend(rows_of(backend, logits)?); Ok(()) })?;
        ensure!(rows <= out.len(), "{rows} rows of logits wanted, {} there", out.len());
        Ok(out.split_off(out.len() - rows))
    }

    fn step(&mut self, s: &mut [(&mut Placement, &[u32])], route: Route) -> Result<Rows> {
        let (backend, pool) = (self.backend, self.cache.pool());
        let logits = match route {
            Route::Eager => backend.score_device(s, pool)?,
            Route::Served => {
                let logits = backend.verify_device(s, false, pool)?;
                self.accept(&mut s.iter_mut().map(|(placement, rows)| (&mut **placement, *rows, rows.len())).collect::<Vec<_>>(), false)?;
                logits
            }
        }.context("a decode step without logits")?;
        rows_of(backend, logits)
    }

    /// This launch has no graphs.
    fn replayed(&self) -> u64 { 0 }

    fn state(&mut self, s: &Placement) -> Result<Vec<Part>> {
        sequence_state(self.backend.engine(), s, |gpu, buffer, out| self.backend.read(gpu, buffer, out))
    }

    fn retain_on(&mut self, _: Tier) -> Result<()> { bail!("Ling-3.3-flash keeps no snapshots yet (#{PREFIX_CACHE})") }
    fn retain(&mut self, _: &Placement, _: &[u32], _: &[f32]) -> Result<()> { self.retain_on(Tier::Device) }
    fn restore(&mut self, _: usize, _: &[u32], _: usize) -> Result<(Placement, usize, Option<Vec<f32>>)> {
        bail!("Ling-3.3-flash restores no snapshots yet (#{PREFIX_CACHE})")
    }

    fn close(&mut self, s: Placement) -> Result<()> { Ok(self.cache.release(&self.family, &s.pages)?) }
}

impl Packed for Mounted<'_, '_> {
    fn prefill_packed(&mut self, s: &mut [(&mut Placement, &[u32])]) -> Result<Rows> {
        let backend = self.backend;
        let mut drafts = s.iter().map(|_| DraftState::default()).collect::<Vec<_>>();
        let mut members = s.iter_mut().zip(&mut drafts).map(|((placement, tokens), draft)| PrefillSeq { start: placement.len,
            placement: &mut **placement, tokens, next: None, draft, neural: false }).collect::<Vec<_>>();
        let mut out = Rows::new();
        let outcomes = backend.prefill_packed(&mut members, self.cache.pool(), &mut |_, logits| {
            out.extend(rows_of(backend, logits)?);
            Ok(Ok(()))
        })?;
        outcomes.into_iter().collect::<Result<()>>()?;
        Ok(out)
    }
}

impl Proposer for Mounted<'_, '_> {
    fn propose(&mut self, s: &mut [(&mut Placement, &[u32], usize)]) -> Result<Rows> {
        let backend = self.backend;
        // The launch has no drafter, and only with one may a step's rows be rejected.
        backend.host().taps = Some(Box::new(NoDrafter));
        let mut rows = s.iter_mut().map(|(placement, rows, _)| (&mut **placement, *rows)).collect::<Vec<_>>();
        let logits = backend.verify_device(&mut rows, true, self.cache.pool())?.context("a step of proposed rows without logits")?;
        let logits = rows_of(backend, logits)?;
        self.accept(s, true)?;
        backend.host().taps = None;
        Ok(logits)
    }
}

/// Runs the cases on a launch that is ready. `runs[0]` is the long prompt.
pub(super) fn check(backend: &Served<'_>, args: &PrefixArgs, runs: &[Cases], same_bits: bool, baseline: Option<&Report>, report: &mut Report) -> Result<()> {
    let sizes = backend.sizes();
    let (family, cache) = backend.prefix_cache(args, 1)?;
    let mut mounted = Mounted { backend, family, cache, alone: alone_rows(sizes.prefill.rows, sizes.prefill.waves)? };
    // First, while nothing has run in the last slot.
    reuse(&mut mounted, &runs[0], sizes.slots - 1, report)?;
    for cases in runs { shapes(&mut mounted, cases, report)?; }
    packed(&mut mounted, &runs[0], packed_rows(sizes.prefill.rows)?, same_bits, report)?;
    for cases in runs { proposals(&mut mounted, cases, report)?; }
    if let Some(baseline) = baseline { report.compare(baseline); }
    for at in RESUME_AT {
        for tier in ["device", "host"] { report.waiting(format!("restore at row {at} from the {tier} tier"), PREFIX_CACHE); }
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
        runtime.check_ready()?;
        let (backend, sizes) = (&runtime.backend, runtime.planned.sizes()?);
        let tokens = run_tokens(tokens, sizes.context, backend.geometry().vocab_size)?;
        let same_bits = sizes_give_the_same_bits(&runtime.planned.launch);
        if !same_bits { println!("ling33-golden: prefill runs INT8, so a prompt in two calls and a pack are reported, not gated; EXL3_PREFILL=exact gates them"); }
        let runs = plan_runs(&args, &tokens, &sizes, same_bits)?;
        check(backend, &runtime.planned.prefix(&args.engine.prefix), &runs, same_bits, baseline.as_ref(), &mut report)
    });
    args.run.finish(&report, finished)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        families::ling33::{prefill::Limits, scheduler::fixture::{on_fixture, SLOTS}},
        shared::golden_identity::some_tokens,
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
        plan_runs(&Line::try_parse_from(line.iter().chain(flags))?.args, &some_tokens(tokens), &sizes, true)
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
        assert!(plan_runs(&Line::try_parse_from(line)?.args, &some_tokens(1 << 16), &SIZES, false)?.iter().all(|cases| !cases.cuts_must_match));
        Ok(())
    }

    #[test]
    fn runs_that_would_prove_nothing_are_refused_by_name() {
        for (flags, tokens, context, message) in [
            (&["--max-sequences", "3"][..], 1 << 16, 1 << 20, "--max-sequences 3"),
            (&["--prompt-rows", "300"], 1 << 16, 1 << 20, "--prompt-rows 300"),
            (&[], 500, 1 << 20, "tokens, not 500"),
            (&[], 1 << 16, 4096, "this launch serves 4096"),
        ] {
            let error = planned(flags, tokens, Sizes { context, ..SIZES }).expect_err(message);
            assert!(format!("{error:#}").contains(message), "{error:#}");
        }
    }

    /// The packed prompts fit one unit, and the reference prefill runs calls that are one unit each.
    #[test]
    fn the_packs_and_the_single_units_fit_the_launch() -> Result<()> {
        for (unit, rows) in [(2752, 300), (1152, 300), (256, 89)] {
            assert_eq!(packed_rows(unit)?, rows);
            assert!((0..BATCH).map(|n| rows - 17 * n).sum::<usize>() <= unit);
        }
        assert!(packed_rows(64).is_err());
        for (unit, waves) in [(2752, 3), (2752, 1), (256, 2), (1024, 4)] {
            let alone = alone_rows(unit, waves)?;
            assert!(alone % PAGE_ROWS == 0 && alone <= unit && prefill_units(alone, unit, waves, MIN_ROWS)?.len() == 1, "{unit} x {waves}: {alone}");
            assert!(alone == unit || prefill_units(alone + PAGE_ROWS, unit, waves, MIN_ROWS)?.len() > 1, "{unit} x {waves}: {alone} is not the longest");
        }
        assert_eq!(alone_rows(2752, 1)?, 2752);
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
                (Buf::IndexKeys(1), "index keys", 5 * keys, true), (Buf::IndexKeys(1), "index keys", 5 * keys + 17 * INDEX_RECORD_BYTES - 1, true),
                (Buf::IndexKeys(1), "index keys", 5 * keys + 17 * INDEX_RECORD_BYTES, false), (Buf::IndexKeys(1), "index keys", 2 * keys, false)] {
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
                prompts: (0..BATCH).map(|n| tokens[n * 7..n * 7 + 700].to_vec()).collect(), prefill, decode: 64, waves: sizes.prefill.waves,
                decode_rows: sizes.decode_rows, resume_at: Vec::new(), tiers: vec![Tier::Device] };
            let runs = [cases("", 600), cases("across an index page: ", BEFORE_INDEX_PAGE)];
            let mut report = Report::new("ling33-golden");
            check(&rig.backend, &crate::families::ling33::prefix::tests::on_the_cards(8), &runs, true, None, &mut report)?;
            assert!(report.failed().is_empty(), "{:?}", report.failed());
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
            let waiting = report.checks.iter().filter(|check| check.waits_for == Some(PREFIX_CACHE)).map(|check| check.name.as_str()).collect::<Vec<_>>();
            assert_eq!(waiting.len(), 6);
            assert!(waiting.contains(&"restore at row 256 from the host tier"), "{waiting:?}");
            // The drafter's stand-in is gone again, and every page is back.
            assert!(rig.backend.host().taps.is_none());
            Ok(())
        })
    }
}
