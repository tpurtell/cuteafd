//! `glm54-golden`: what a served GLM-5.4 launch must prove beside answering requests.
//!
//! It takes the engine options of `serve-glm54` and mounts the same runtime ([`with_runtime`]), so what it finds holds for
//! the served launch. [`golden_identity`](crate::shared::golden_identity) compares the bits of the logits and of the cache
//! between one request and a batch of them, between different prefill units and decode steps, and between a request and its
//! continuation from a snapshot. A prompt cut into other prefill units may differ in the last bits; that is reported and
//! not a failure. The cache is compared by cycle: the records and index keys of the first one, and the window
//! of the second. How good the model's answers are is not its business; the server's scoring says that.
//!
//! With `--map-lossless` it runs one check instead, on a launch with a drafter and online expert swaps
//! ([`map_lossless`](crate::shared::golden_identity::map_lossless)).
use super::{backend::{Backend, DraftState, Sizes}, options::EngineArgs, prefill::MIN_ROWS, prefix::{Placement, Prefix}, startup::{with_runtime, Runtime}};
use crate::shared::{
    bms_seal::append_pieces,
    draft::length::DraftLength,
    experts::cache::{Boundary, OnlineCacheTelemetry, Ruled},
    golden_identity::{
        hex,
        map_lossless::{self, map_lossless, most_likely, Drafting},
        restores, run_tokens, served_units, shapes, Cases, Part, Report, Route, Rows, RunArgs, Runner, Tier,
    },
    prefix::{budget::HostBudget, HostCopyEngine, PrefixArgs},
    qwen::scheduler::{seal_appends, Backend as _, DraftSeq, DraftTiming, Verified},
    token_io::{DeviceLogits, TokenSelector},
    vision::glm54::Glm54Images,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_engine::prefix::{After, PrefixCache, PrefixFamily, RefPagePool, SnapshotKind};
use cuteafd_loader_glm54::families::glm54::window::PAGE_ROWS;
use sha2::{Digest, Sha256};

mod draft;

/// Rows at the end of every prefill whose logits are compared. Not a whole page.
const SCORED: usize = 40;
/// Requests of the batch that is compared with each of them alone.
const BATCH: usize = 4;
/// Prompts that end before the second cycle's window of 128 rows is full, and decode past it.
const BEFORE_WINDOW: usize = 96;
/// Tokens of the prompts of `--map-lossless`, each a text of its own. Their decode rows begin inside a page, cross the
/// end of a 64-row page and of the 128-row cycle-2 window, cross the 2,048-token DSA top-k selection and DFlash2 ring
/// boundary, and span multi-unit prefills. The first group of [`BATCH`] has short prompts, the second long ones.
const MAP_PROMPTS: [usize; 2 * BATCH] = [40, BEFORE_WINDOW, 131, 700, 1000, 2030, 3000, 9000];

#[derive(Debug, Clone, Copy, clap::ValueEnum)]
pub enum DraftCheck {
    /// C1 through C4, crossing each attention bound.
    Short,
    /// C5 through C16 with mixed lengths including a wrapped ring.
    Wide,
}

impl DraftCheck {
    fn widths(self) -> std::ops::RangeInclusive<usize> {
        match self {
            Self::Short => 1..=BATCH,
            Self::Wide => BATCH + 1..=16,
        }
    }
}

#[derive(Debug, Clone, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    #[command(flatten)]
    pub run: RunArgs,
    /// Continue from snapshots at these lengths: inside the window, at its end, and behind it.
    #[arg(long, value_delimiter = ',', default_values_t = [100, 128, 1000])]
    pub resume_at: Vec<usize>,
    /// Restore tap-derived DFlash2 rings in fresh slots and compare eager steps with graph replay.
    #[arg(long, value_enum, num_args = 0..=1, require_equals = true, default_missing_value = "short")]
    pub check_draft_graphs: Option<DraftCheck>,
    /// Runs only this check: every row that a verify step of the drafter keeps equals plain decode on the expert map of that
    /// step, bit for bit, while swaps change the map between the steps. Needs a drafter (`--draft` or `--native-mtp-depth`)
    /// and `--expert-swap-boundary on`.
    #[arg(long)]
    pub map_lossless: bool,
    /// Rows that `--map-lossless` decodes behind every prompt, alone and in a group.
    #[arg(long, default_value_t = 64, requires = "map_lossless")]
    pub map_rows: usize,
}

/// The runs of the check: a long prompt, and a short one that decodes past the window's end.
fn plan_runs(args: &GoldenArgs, tokens: &[u32], sizes: &Sizes, host: bool) -> Result<[Cases; 2]> {
    let (waves, decode_rows, context) = (sizes.prefill.waves, sizes.decode_rows, sizes.context);
    let prompt_rows = args.run.prompt_rows.unwrap_or(sizes.prefill.rows * waves + SCORED);
    let shortest = args.engine.prefix.prefix_cache_min_tokens.max(1);
    ensure!(args.resume_at.iter().all(|&at| at >= shortest), "--resume-at: the prefix cache keeps no snapshot of fewer than {shortest} rows (--prefix-cache-min-tokens)");
    ensure!(args.engine.max_sequences >= BATCH, "glm54-golden runs {BATCH} requests at once: --max-sequences {} is too few", args.engine.max_sequences);
    ensure!(args.engine.prefix.prefix_cache_entries > 0 || args.resume_at.is_empty(), "--resume-at needs the prefix cache");
    ensure!(prompt_rows > BEFORE_WINDOW + 64, "--prompt-rows {prompt_rows} is no long prompt");
    let decode = decode_rows.max(64);
    let draft_rows = if args.check_draft_graphs.is_some() { draft::LENGTHS[BATCH - 1] + 1 } else { 0 };
    let most = args.resume_at.iter().max().map_or(0, |at| at + 256).max(prompt_rows + decode).max(draft_rows);
    ensure!(most <= context, "the checks run {most} rows, and this launch serves {context}");
    let run = |title: &str, prefill: usize, resume_at: &[usize]| -> Result<Cases> {
        // Every request has a text of its own.
        let prompts = (0..BATCH).map(|n| tokens.get(n * 7..n * 7 + most).map(<[u32]>::to_vec)).collect::<Option<Vec<_>>>()
            .with_context(|| format!("the checks need {} tokens, not {}", most + (BATCH - 1) * 7, tokens.len()))?;
        let cases = Cases { title: title.into(), graphs: args.engine.decode_graphs, page_rows: PAGE_ROWS, scored: SCORED,
            cuts_must_match: false, one_route_rows: None, prompts, prefill, decode, waves, decode_rows, every_bucket: false,
            resume_at: resume_at.to_vec(), tiers: if host { vec![Tier::Device, Tier::Host] } else { vec![Tier::Device] } };
        cases.validate(true)?;
        Ok(cases)
    };
    Ok([run("", prompt_rows, &args.resume_at)?, run("across the window's end: ", BEFORE_WINDOW, &[])?])
}

type Cache<'a> = PrefixCache<HostCopyEngine<'a>, ()>;

/// The served backend with a prefix cache of its own.
struct Mounted<'r, 'a> {
    backend: &'r Backend<'a, Glm54Images>,
    prefix: PrefixArgs,
    /// The cache first: its copies end before what they read is released.
    cache: Option<(Cache<'a>, Prefix<'a>)>,
    tier: Tier,
    draft_length: DraftLength,
    selector: Option<TokenSelector<'a>>,
}

fn rows_of(backend: &Backend<'_, Glm54Images>, logits: DeviceLogits) -> Result<Rows> {
    Ok(logits.to_host(backend.library())?.chunks_exact(logits.vocab).map(<[f32]>::to_vec).collect())
}

fn map_draft_room(native: usize, draft_length: DraftLength, decode_rows: usize, group: usize, bms: bool, position: usize) -> usize {
    let per_seq_cap = (decode_rows / group.max(1)).saturating_sub(1);
    draft_length.effective(native).min(per_seq_cap).min(DraftLength::page_clamp(bms, position))
}

impl<'r, 'a> Mounted<'r, 'a> {
    fn new(
        backend: &'r Backend<'a, Glm54Images>,
        prefix: PrefixArgs,
        draft_length: DraftLength,
        selector: Option<TokenSelector<'a>>,
    ) -> Result<Self> {
        let mut mounted = Self { backend, prefix, cache: None, tier: Tier::Device, draft_length, selector };
        mounted.retain_on(Tier::Device)?;
        Ok(mounted)
    }

    fn cache(&mut self) -> Result<(&mut Cache<'a>, &Prefix<'a>)> {
        let (cache, family) = self.cache.as_mut().context("no prefix cache")?;
        Ok((cache, family))
    }

    fn pool(&self) -> Result<&RefPagePool> {
        Ok(self.cache.as_ref().context("no prefix cache")?.0.pool())
    }

    /// What the scheduler does after a commit: seals the pages that the last rows of each sequence have completed.
    fn seal<'p>(&self, s: impl IntoIterator<Item = (&'p Placement, usize)>) -> Result<()> {
        seal_appends(self.backend, PAGE_ROWS, s.into_iter().map(|(placement, rows)| (placement, placement.len - rows..placement.len)))
    }

    fn one_step(&mut self, s: &mut [(&mut Placement, &[u32])], route: Route) -> Result<Rows> {
        let backend = self.backend;
        let pool = self.pool()?;
        let logits = match route {
            Route::Eager => backend.eagerly(|| backend.score_device(s, pool))?,
            Route::Served => {
                let logits = backend.verify_device(s, false, pool)?;
                // The rows become part of the sequences the way the scheduler does it.
                let (mut first, mut drafts) = (0, s.iter().map(|_| DraftState::default()).collect::<Vec<_>>());
                let mut verified = s.iter_mut().zip(&mut drafts).map(|((placement, rows), seq)| {
                    let first_row = first;
                    first += rows.len();
                    Verified { start: placement.len, placement: &mut **placement, seq, history: (), rows, first_row, kept: Some((rows.len(), 0)),
                        finished: false, neural: false }
                }).collect::<Vec<_>>();
                backend.accept(&mut verified, false)?;
                logits
            }
        }.context("a decode step without logits")?;
        backend.at_expert_boundary(Boundary::Tick)?;
        // What the scheduler does after a commit.
        self.seal(s.iter().map(|(placement, tokens)| (&**placement, tokens.len())))?;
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

    fn prefill(&mut self, s: &mut Placement, tokens: &[u32], waves: usize, rows: usize) -> Result<Rows> {
        let backend = self.backend;
        let limits = backend.sizes().prefill;
        // INT8 prefill may give a row other last bits in a unit of another size, so equal prompts always get equal
        // units, however many of them are in flight: the last rows as a call of their own, and the others as served.
        // The continuation of a snapshot with BMS records asks for more rows than those.
        let (before, scored) = tokens.split_at(tokens.len().saturating_sub(SCORED.max(rows)));
        ensure!(waves == 1 || waves == limits.waves, "{waves} units in flight are neither one nor the launch's");
        for units in served_units(before.len(), limits.rows, limits.waves, MIN_ROWS)? {
            if waves == limits.waves {
                backend.prefill_device(s, &before[units[0].start..units[units.len() - 1].end], 0, self.cache()?.0.pool())?;
            } else {
                for unit in units { backend.prefill_alone(s, &before[unit], self.cache()?.0.pool())?; }
            }
        }
        let mut out = Rows::new();
        backend.prefill_scored(s, scored, self.cache()?.0.pool(), |_, logits| { out.extend(rows_of(backend, logits)?); Ok(()) })?;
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

    fn replayed(&self) -> u64 { self.backend.replayed() }

    fn state(&mut self, s: &Placement) -> Result<Vec<Part>> {
        let backend = self.backend;
        let family = self.cache()?.1;
        family.drain().map_err(anyhow::Error::from_boxed)?;
        let mut bytes = Vec::new();
        family.rows(s)?.into_iter().map(|(name, buffers)| {
            let mut hash = Sha256::new();
            for (gpu, buffer) in buffers {
                bytes.resize(buffer.bytes, 0);
                backend.read(gpu, buffer, &mut bytes)?;
                hash.update(&bytes);
            }
            Ok(Part { name, sha256: hex(hash) })
        }).collect()
    }

    fn retain_on(&mut self, tier: Tier) -> Result<()> {
        // One cache at a time owns the pages and the snapshots.
        if let Some((mut cache, family)) = self.cache.take() { cache.clear(&family)?; }
        let mut args = self.prefix.clone();
        if tier == Tier::Device { args.host_cache_bytes = HostBudget::Bytes(0); }
        let (family, cache) = self.backend.prefix_cache(&args, 1)?;
        (self.tier, self.cache) = (tier, Some((cache, family)));
        Ok(())
    }

    fn retain(&mut self, s: &Placement, tokens: &[u32], last: &[f32]) -> Result<()> {
        let (cache, family) = self.cache()?;
        ensure!(cache.capture(family, SnapshotKind::Prompt, tokens, s, After::from_logits(last, true))?, "no snapshot of {} rows was kept", tokens.len());
        Ok(())
    }

    fn restore(&mut self, slot: usize, tokens: &[u32], capacity: usize) -> Result<(Placement, usize, Option<Vec<f32>>)> {
        let (tier, backend) = (self.tier, self.backend);
        let (cache, family) = self.cache()?;
        // This gives up the snapshots on the card, once their copies on the host are complete.
        if tier == Tier::Host { cache.clear(family)?; }
        let retained = cache.admit(family, tokens, capacity, true, |pages| backend.placement(pages, slot as i32))?;
        let source = retained.source.context("the prefix cache has no match")?;
        ensure!(source.host == (tier == Tier::Host), "the {tier:?} check got a snapshot from elsewhere: {source:?}");
        ensure!(!source.partial && source.approximate_from.is_none(), "not an exact snapshot: {source:?}");
        Ok((retained.placement, retained.resume, retained.after.and_then(|after| after.logits).map(|row| row.to_vec())))
    }

    fn close(&mut self, s: Placement) -> Result<()> {
        let (cache, family) = self.cache()?;
        Ok(cache.release(family, &s.pages)?)
    }
}

/// As the server drafts (DFlash2 or native MTP): prompts in its calls, the drafter's state behind every kept row, and the
/// expert map held from the draft through serial verification.
impl Drafting for Mounted<'_, '_> {
    type Draft = DraftState;

    fn prefill_drafting(&mut self, s: &mut Placement, draft: &mut DraftState, prompt: &[u32]) -> Result<Vec<f32>> {
        let (backend, limits) = (self.backend, self.backend.sizes().prefill);
        let chunks = limits.rows * limits.waves;
        let pool = self.pool()?;
        let mut last = None;
        for chunk in prompt.chunks(chunks) {
            let start = s.len;
            let is_last = start + chunk.len() == prompt.len();
            let logits = backend.prefill_device(s, chunk, usize::from(is_last), pool)?;
            let next = if is_last {
                let mut rows = rows_of(backend, logits.context("a prefill call without logits")?)?;
                let row = rows.pop().context("a prefill call without a logit row")?;
                let token = most_likely(&row)?;
                last = Some(row);
                token
            } else {
                prompt[s.len]
            };
            backend.prefill_draft(s, start, chunk, Some(next), draft)?;
        }
        last.context("an empty prompt")
    }

    fn draft_room(&self, s: &Placement) -> Result<usize> {
        let native = self.backend.draft_depth().context("GLM-5.4 has no drafter")?;
        Ok(map_draft_room(native, self.draft_length, self.backend.sizes().decode_rows, BATCH, self.backend.bms_pages(), s.len))
    }

    fn draft(&mut self, s: &mut [(&Placement, &mut DraftState, usize)]) -> Result<Vec<Vec<u32>>> {
        let selector = self.selector.as_mut().context("glm54-golden has no token selector")?;
        let mut asks = s.iter_mut().map(|(placement, seq, depth)| DraftSeq {
            placement: *placement,
            seq: &mut **seq,
            depth: *depth,
        }).collect::<Vec<_>>();
        self.backend.draft(&mut asks, &mut DraftTiming::default(), selector)
    }

    fn verify(&mut self, s: &mut [(&mut Placement, &[u32])]) -> Result<Rows> {
        self.backend.at_expert_boundary(Boundary::Pump)?;
        self.backend.map_verify(s.len());
        let pool = self.pool()?;
        rows_of(self.backend, self.backend.verify_device(s, true, pool)?.context("a verify step without logits")?)
    }

    fn commit_kept(&mut self, s: &mut [map_lossless::Kept<'_, Placement, DraftState>]) -> Result<()> {
        let mut first = 0;
        let mut verified = s.iter_mut().map(|kept| {
            let first_row = first;
            first += kept.rows.len();
            Verified {
                start: kept.sequence.len,
                placement: &mut *kept.sequence,
                seq: &mut *kept.draft,
                history: (),
                rows: kept.rows,
                first_row,
                kept: Some((kept.keep, kept.next)),
                finished: false,
                neural: true,
            }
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
        self.backend.online_experts(|online| map_lossless::ask_share(online, turn))
    }

    fn take_share(&mut self) -> Result<OnlineCacheTelemetry> {
        self.backend.online_experts(|online| online.take_decode_sets())
    }

    fn rule(&mut self, start: bool) -> Result<Ruled> {
        self.backend.online_experts(|online| map_lossless::rule(online, start))
    }

    fn swaps(&mut self, commit: bool) -> Result<OnlineCacheTelemetry> {
        if commit { self.backend.tick_experts()? } else { self.backend.online_expert_cache_telemetry() }
            .context("this launch swaps no experts")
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

fn check_map_lossless_context(prompts: &[Vec<u32>], map_rows: usize, context: usize) -> Result<()> {
    let longest = prompts.iter().map(Vec::len).max().unwrap_or(0)
        .checked_add(map_rows)
        .with_context(|| format!("--map-rows {map_rows} is too many"))?;
    ensure!(longest <= context, "--map-lossless runs {longest} rows, and this launch serves {context}");
    Ok(())
}

fn run_map_lossless_with<R: Drafting>(
    runner: &mut R,
    prompts: &[Vec<u32>],
    rows: usize,
    group: usize,
    context: usize,
    report: &mut Report,
) -> Result<()> {
    check_map_lossless_context(prompts, rows, context)?;
    map_lossless(runner, prompts, rows, group, report)
}

/// Runs the checks. The restores continue the first of `runs`.
pub(super) fn check(backend: &Backend<'_, Glm54Images>, prefix: PrefixArgs, runs: &[Cases], kv: MlaKvLayout, baseline: Option<&Report>, report: &mut Report) -> Result<()> {
    let mut mounted = Mounted::new(backend, prefix, DraftLength::default(), None)?;
    for cases in runs { shapes(&mut mounted, cases, report)?; }
    if let Some(baseline) = baseline { report.compare(baseline); }
    restores(&mut mounted, &runs[0], kv, report)
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> { tokio::task::spawn_blocking(move || run(args)).await? }

/// Validates `glm54-golden` CLI flags before probing devices or loading weights.
///
/// Golden runs exercise exact Device/Host prefix-cache identity across multiple `prefix_cache()`
/// mounts without attaching a `KvTierRuntime`, so any enabled `KV_TIER` mode fails closed up
/// front (Review #5437 #4).
fn check_golden_args(args: &mut GoldenArgs) -> Result<()> {
    if args.map_lossless {
        ensure!(
            args.check_draft_graphs.is_none(),
            "--map-lossless runs only the map-lossless check and cannot be combined with --check-draft-graphs"
        );
        let has_drafter = args.engine.draft.is_some() || args.engine.native_depth().is_some();
        ensure!(
            has_drafter && args.engine.expert_swap_boundary.is_online(),
            "--map-lossless needs --draft (or --native-mtp-depth) and --expert-swap-boundary on"
        );
        ensure!(
            args.engine.draft_length.effective(1) > 0,
            "--map-lossless needs active drafting (do not set --draft-policy off without --draft-length)"
        );
        ensure!(
            args.engine.max_sequences >= 3 * BATCH,
            "--map-lossless runs {} sequences at once: --max-sequences {} is too few",
            3 * BATCH,
            args.engine.max_sequences
        );
        ensure!(args.map_rows > 1, "--map-rows {} leaves nothing to draft", args.map_rows);
    }
    if let Some(check) = args.check_draft_graphs {
        ensure!(args.engine.draft.is_some() && args.engine.decode_graphs,
            "--check-draft-graphs needs --draft and --decode-graphs true");
        let width = *check.widths().end();
        ensure!(args.engine.max_sequences >= width && args.engine.draft_sequences >= width && args.engine.context_slots() > width,
            "--check-draft-graphs needs {width} concurrent draft sequences and a spare draft context slot");
    }
    let kv_tier = args.engine.prefix.kv_tier.into_mode();
    ensure!(
        !kv_tier.is_enabled(),
        "glm54-golden does not support KV_TIER={} (--kv-tier {}); golden identity checks do not attach KvTierRuntime (use --kv-tier off)",
        kv_tier.label(),
        kv_tier.label()
    );
    args.engine.check()?;
    if args.map_lossless {
        let decode_rows = args.engine.resolved_decode_rows()?;
        ensure!(
            decode_rows >= 2 * BATCH,
            "--map-lossless runs grouped verify over {BATCH} sequences: --decode-rows {decode_rows} needs at least {}",
            2 * BATCH
        );
    }
    Ok(())
}

fn run(mut args: GoldenArgs) -> Result<()> {
    check_golden_args(&mut args)?;
    let (baseline, tokens) = (args.run.baseline()?, args.run.tokens()?);
    let mut report = Report::new("glm54-golden");
    let finished = with_runtime(&args.engine, |Runtime { planned, backend, check_usage, .. }| {
        check_usage()?;
        let (sizes, prefix) = (planned.sizes()?, planned.prefix(&args.engine.prefix));
        let host = prefix.host_cache_bytes != HostBudget::Bytes(0);
        let token_need = if args.map_lossless { sizes.context.max(MAP_PROMPTS.iter().sum()) } else { sizes.context };
        let tokens = run_tokens(tokens, token_need, backend.geometry().vocab_size)?;
        if args.map_lossless {
            let prompts = map_prompts(&tokens)?;
            check_map_lossless_context(&prompts, args.map_rows, sizes.context)?;
            let geometry = backend.geometry();
            let mut selector = TokenSelector::new(backend.library(), args.engine.token_io.token_select, geometry.vocab_size, geometry.decode_rows)?;
            backend.selector_ready(&mut selector)?;
            let mut mounted = Mounted::new(&backend, prefix, args.engine.draft_length, Some(selector))?;
            return run_map_lossless_with(&mut mounted, &prompts, args.map_rows, BATCH, sizes.context, &mut report);
        }
        let runs = plan_runs(&args, &tokens, &sizes, host)?;
        if let Some(check) = args.check_draft_graphs {
            let mut mounted = Mounted::new(&backend, prefix.clone(), args.engine.draft_length, None)?;
            draft::check(&mut mounted, &runs[0], check, args.engine.token_io.token_select, &mut report)?;
        }
        check(&backend, prefix, &runs, planned.launch.catalog.cfg.kv_cache, baseline.as_ref(), &mut report)
    });
    args.run.finish(&report, finished)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{families::glm54::prefill::Limits, shared::golden_identity::some_tokens};
    use clap::Parser;

    #[derive(Parser)]
    struct Line {
        #[command(flatten)]
        args: GoldenArgs,
    }

    const SIZES: Sizes = Sizes { slots: 16, decode_rows: 64, context: 1 << 20, prefill: Limits { rows: 2752, waves: 3, logit_rows: 64 }, marks: 20 };

    fn planned(flags: &[&str], tokens: usize, sizes: Sizes) -> Result<[Cases; 2]> {
        let line = ["glm54-golden", "--snapshot", "/s", "--native-lib", "/n.so", "--peers", "192.0.2.1:19441,192.0.2.2:19441"];
        plan_runs(&Line::try_parse_from(line.iter().chain(flags))?.args, &some_tokens(tokens), &sizes, true)
    }

    /// The long prompt keeps all three units in flight. The short ones end before row 128, and one of them passes it.
    #[test]
    fn the_runs_reach_every_unit_and_the_end_of_the_window() -> Result<()> {
        let [long, short] = planned(&[], 1 << 16, SIZES)?;
        assert!(long.prefill - SCORED == SIZES.prefill.rows * SIZES.prefill.waves && long.prefill % PAGE_ROWS != 0);
        assert!((0..BATCH).all(|n| short.prefilled(n) < 128) && short.prefill + short.decode > 128);
        assert!([long.decode, short.decode].iter().all(|&rows| rows >= SIZES.decode_rows));
        assert_eq!((long.resume_at.as_slice(), short.resume_at.len(), long.tiers.len()), (&[100, 128, 1000][..], 0, 2));
        assert!(!long.graphs && long.prompts.windows(2).all(|pair| pair[0] != pair[1]));
        Ok(())
    }

    #[test]
    fn runs_that_would_prove_nothing_are_refused_by_name() {
        for (flags, tokens, context, message) in [
            (&["--max-sequences", "3"][..], 1 << 16, 1 << 20, "--max-sequences 3"),
            (&["--prompt-rows", "100"], 1 << 16, 1 << 20, "--prompt-rows 100"),
            (&["--resume-at", "10"], 1 << 16, 1 << 20, "--resume-at"),
            (&["--prefix-cache-entries", "0"], 1 << 16, 1 << 20, "--resume-at"),
            (&[], 500, 1 << 20, "tokens, not 500"),
            (&[], 1 << 16, 4096, "this launch serves 4096"),
        ] {
            let error = planned(flags, tokens, Sizes { context, ..SIZES }).expect_err(message);
            assert!(format!("{error:#}").contains(message), "{error:#}");
        }
    }

    #[test]
    fn wide_draft_check_requires_a_single_batch_and_a_spare_slot() -> Result<()> {
        let base = ["glm54-golden", "--snapshot", "/s", "--native-lib", "/n.so", "--check-draft-graphs=wide",
            "--peers", "192.0.2.1:19441,192.0.2.2:19441", "--draft", "/d", "--decode-graphs", "true"];
        let mut args = Line::try_parse_from(base)?.args;
        check_golden_args(&mut args)?;
        assert_eq!(args.check_draft_graphs.unwrap().widths(), 5..=16);
        for flags in [["--draft-sequences", "15"], ["--max-sequences", "8"], ["--draft-context-slots", "16"]] {
            let mut args = Line::try_parse_from(base.into_iter().chain(flags))?.args;
            assert!(check_golden_args(&mut args).unwrap_err().to_string().contains("--check-draft-graphs"));
        }
        Ok(())
    }

    #[test]
    fn draft_graph_check_needs_a_drafter_replay_capacity_and_a_wrapped_ring() -> Result<()> {
        let base = ["glm54-golden", "--snapshot", "/s", "--native-lib", "/n.so", "--check-draft-graphs",
            "--peers", "192.0.2.1:19441,192.0.2.2:19441"];
        let draft = ["--draft", "/d", "--decode-graphs", "true"];
        check_golden_args(&mut Line::try_parse_from(base.iter().chain(&draft))?.args)?;
        for flags in [
            vec!["--draft", "/d"], vec!["--decode-graphs", "true"],
            [&draft[..], &["--draft-sequences", "3"]].concat(),
            [&draft[..], &["--draft-context-slots", "4", "--draft-sequences", "4"]].concat(),
        ] {
            let mut args = Line::try_parse_from(base.iter().chain(&flags))?.args;
            assert!(check_golden_args(&mut args).unwrap_err().to_string().contains("--check-draft-graphs"));
        }
        let flags = [&draft[..], &["--check-draft-graphs", "--prompt-rows", "256"]].concat();
        let [long, _] = planned(&flags, 4096, SIZES)?;
        assert!(long.prompts[BATCH - 1].len() > draft::LENGTHS[BATCH - 1]);
        assert!(planned(&flags, 4096, Sizes { context: 2048, ..SIZES }).is_err());
        Ok(())
    }

    #[test]
    fn glm54_golden_rejects_kv_tier_before_loading() {
        let base = ["glm54-golden", "--snapshot", "/s", "--native-lib", "/n.so", "--peers", "192.0.2.1:19441,192.0.2.2:19441"];
        for mode in ["spark", "spark-ddr5", "host-ddr5"] {
            let mut parsed = Line::try_parse_from(base.iter().chain(["--kv-tier", mode].iter())).unwrap();
            let err = check_golden_args(&mut parsed.args)
                .expect_err(&format!("glm54-golden --kv-tier {mode} must fail closed up front"));
            let msg = format!("{err:#}");
            assert!(msg.contains("glm54-golden") && msg.contains("--kv-tier off"), "{mode}: {msg}");
        }
        let mut off = Line::try_parse_from(base.iter().chain(["--kv-tier", "off"].iter())).unwrap();
        assert!(check_golden_args(&mut off.args).is_ok());
    }

    #[test]
    fn map_lossless_cli_validation_and_swap_boundary_drafter_matrix() -> Result<()> {
        let base = [
            "glm54-golden",
            "--snapshot",
            "/s",
            "--native-lib",
            "/n.so",
            "--peers",
            "192.0.2.1:19441,192.0.2.2:19441",
        ];
        let check_flags = |extra: &[&str]| -> Result<GoldenArgs> {
            let mut args = Line::try_parse_from(base.iter().chain(extra.iter()))?.args;
            check_golden_args(&mut args)?;
            Ok(args)
        };

        // `--map-rows` alone without `--map-lossless` is rejected by clap (`requires = "map_lossless"`).
        assert!(Line::try_parse_from(base.iter().chain(["--map-rows", "32"].iter())).is_err());

        // Valid `--map-lossless` combinations: DFlash2 + `on` (default & custom rows, graphs, draft-length, BMS).
        let default_on = check_flags(&["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on"])?;
        assert!(default_on.map_lossless && default_on.map_rows == 64);
        let custom = check_flags(&[
            "--map-lossless",
            "--draft",
            "/d",
            "--expert-swap-boundary",
            "on",
            "--map-rows",
            "32",
            "--decode-graphs",
            "true",
            "--draft-length",
            "4",
            "--max-sequences",
            "12",
        ])?;
        assert_eq!(custom.map_rows, 32);
        check_flags(&[
            "--map-lossless",
            "--draft",
            "/d",
            "--expert-swap-boundary",
            "on",
            "--mla-kv-cache",
            "i4m",
        ])?;

        // Without `--map-lossless`, `EXPERT_SWAP_BOUNDARY=static|on` + drafter remain accepted for normal golden runs.
        for mode in ["static", "on"] {
            let parsed = check_flags(&["--draft", "/d", "--expert-swap-boundary", mode])?;
            assert!(!parsed.map_lossless);
            check_flags(&["--expert-swap-boundary", mode])?;
        }

        // Native MTP (`dev-glm54-mtp`) works with `--map-lossless` + `on`, and refuses `static`/`off`.
        if cfg!(feature = "dev-glm54-mtp") {
            check_flags(&["--map-lossless", "--native-mtp-depth", "4", "--expert-swap-boundary", "on"])?;
            let err = check_flags(&["--map-lossless", "--native-mtp-depth", "4", "--expert-swap-boundary", "static"])
                .expect_err("native MTP --map-lossless must refuse static");
            assert!(format!("{err:#}").contains("--expert-swap-boundary on"), "{err:#}");
        }

        // Refusals for incompatible `--map-lossless` flag combinations.
        for (flags, expected) in [
            (&["--map-lossless", "--expert-swap-boundary", "on"][..], "--expert-swap-boundary on"),
            (&["--map-lossless", "--draft", "/d"], "--expert-swap-boundary on"),
            (&["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "off"], "--expert-swap-boundary on"),
            (&["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "static"], "--expert-swap-boundary on"),
            (&["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--max-sequences", "11"], "--max-sequences 11"),
            (&["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--map-rows", "1"], "--map-rows 1"),
            (&["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--map-rows", "0"], "--map-rows 0"),
            (
                &[
                    "--map-lossless",
                    "--draft",
                    "/d",
                    "--expert-swap-boundary",
                    "on",
                    "--decode-graphs",
                    "true",
                    "--check-draft-graphs",
                ],
                "--check-draft-graphs",
            ),
            (
                &["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--draft-policy", "off"],
                "--draft-policy off",
            ),
            (
                &["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--decode-rows", "4"],
                "--decode-rows",
            ),
            (
                &["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--kv-tier", "host-ddr5"],
                "--kv-tier off",
            ),
            (
                &["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--split-device", "1"],
                "1 coordinator GPU",
            ),
            (
                &["--map-lossless", "--draft", "/d", "--expert-swap-boundary", "on", "--rtx-expert-layers", "all"],
                "--rtx-expert-layers all",
            ),
        ] {
            let err = check_flags(flags).expect_err(&format!("expected refusal for {flags:?}"));
            assert!(format!("{err:#}").contains(expected), "{flags:?}: {err:#}");
        }

        // EP>1 Spark world (3 Sparks -> EP3xTP1) fails closed for `--map-lossless --expert-swap-boundary on`.
        let mut ep3 = Line::try_parse_from([
            "glm54-golden",
            "--snapshot",
            "/s",
            "--native-lib",
            "/n.so",
            "--peers",
            "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441",
            "--map-lossless",
            "--draft",
            "/d",
            "--expert-swap-boundary",
            "on",
        ])?.args;
        let ep3_err = check_golden_args(&mut ep3).expect_err("EP3xTP1 must fail closed for online swaps");
        assert!(format!("{ep3_err:#}").contains("EP3xTP1"), "{ep3_err:#}");
        Ok(())
    }

    #[test]
    fn map_prompts_covers_window_page_index_and_multi_unit_boundaries() -> Result<()> {
        let tokens = some_tokens(1 << 16);
        let prompts = map_prompts(&tokens)?;
        assert_eq!(prompts.iter().map(Vec::len).collect::<Vec<_>>(), MAP_PROMPTS);
        assert_eq!(prompts.concat(), tokens[..MAP_PROMPTS.iter().sum()]);
        // Short group crosses page (64) and cycle-2 window (128); long group crosses DSA top-k / DFlash2 ring (2048) and multi-unit prefill (> 3 * 2752).
        assert!(prompts[0].len() < PAGE_ROWS && prompts[0].len() + 64 > PAGE_ROWS);
        assert!(prompts[1].len() < 128 && prompts[1].len() + 64 > 128);
        assert!(prompts[5].len() < 2048 && prompts[5].len() + 64 > 2048);
        assert!(prompts[7].len() > SIZES.prefill.rows * SIZES.prefill.waves);
        let short_err = map_prompts(&tokens[..15_000]).expect_err("short token stream must fail");
        assert!(short_err.to_string().contains("not 15000"), "{short_err:#}");
        check_map_lossless_context(&prompts, 64, 9064)?;
        let ctx_err = check_map_lossless_context(&prompts, 64, 9063).expect_err("context below longest+map_rows must fail");
        assert!(ctx_err.to_string().contains("9064 rows"), "{ctx_err:#}");
        Ok(())
    }

    #[test]
    fn map_draft_room_respects_draft_length_decode_rows_and_bms_boundary() {
        let auto = DraftLength::default();
        let fixed3 = DraftLength { draft_length: Some(3), ..Default::default() };
        // Non-BMS: DFlash2 (7) and native MTP (4) run at full native width on default decode_rows=64, clamp on tight decode_rows.
        for pos in [0, 40, 63, 64, 127, 2047] {
            assert_eq!(map_draft_room(7, auto, 64, BATCH, false, pos), 7);
            assert_eq!(map_draft_room(4, auto, 64, BATCH, false, pos), 4);
            assert_eq!(map_draft_room(7, fixed3, 64, BATCH, false, pos), 3);
            assert_eq!(map_draft_room(7, auto, 16, BATCH, false, pos), 3);
        }
        // BMS (`i4m` / `i4m:i8`): clamps cleanly to end of 64-row page (RFC C5).
        assert_eq!(map_draft_room(7, auto, 64, BATCH, true, 0), 7);
        assert_eq!(map_draft_room(7, auto, 64, BATCH, true, 56), 7);
        assert_eq!(map_draft_room(7, auto, 64, BATCH, true, 60), 3);
        assert_eq!(map_draft_room(7, auto, 64, BATCH, true, 62), 1);
        assert_eq!(map_draft_room(7, auto, 64, BATCH, true, 63), 0);
        assert_eq!(map_draft_room(7, auto, 64, BATCH, true, 64), 7);
        assert_eq!(map_draft_room(7, auto, 64, BATCH, true, 127), 0);
    }

    /// Real GLM-5.4 `Mounted` + `Drafting` adapter on the CPU fixture with DFlash2: prefill, draft, verify,
    /// partial/full keep commits, bit-for-bit target state parity with serial decode, map pin round hooks,
    /// and fail-closed refusal when online expert swaps are not enabled.
    #[test]
    fn mounted_drafting_adapter_matches_serial_decode_and_refuses_no_swaps_on_fixture() -> Result<()> {
        use crate::families::glm54::{
            backend::Memory,
            draft::Drafter,
            fixture_tests::{with_programs, Deployment, DRAFT},
            media_tests::images,
        };
        use cuteafd_loader_plan::plan::MediaMode;

        let deployment = Deployment::with(1, MediaMode::Off, |_| false, &[&DRAFT[..], &["--draft-sequences", "2"]].concat())?;
        let (args, planned) = (&deployment.args, &deployment.planned);
        with_programs(&deployment, true, &[], |fixture, library, programs, engine, mut host| {
            fixture.accept_fp8_linear(library)?;
            let admitted = &planned.inputs.draft.as_ref().context("no drafter in the plan")?.drafter;
            let drafter = Drafter::start(library, programs, admitted, &engine, &host, args.decode_graphs, |load| load())?;
            host.drafter = Some(drafter);
            let sizes = planned.sizes()?;
            let window = engine.window_pool(sizes.slots)?;
            let memory = Memory { plan: planned.admitted.solved.clone(), devices: args.devices() };
            let backend = Backend::new(engine, host, window, images(), sizes, memory, args.prefill_packing);
            let geometry = backend.geometry();
            let selector = TokenSelector::new(library, args.token_io.token_select, geometry.vocab_size, geometry.decode_rows)?;
            let prefix = PrefixArgs { host_cache_bytes: HostBudget::Bytes(0), ..planned.prefix(&args.prefix) };
            let mut mounted = Mounted::new(&backend, prefix, args.draft_length, Some(selector))?;

            let prompt = (0..150u32).map(|n| 9 + n % 100).collect::<Vec<_>>();
            let (mut ours, mut plain) = (mounted.open(0, 220)?, mounted.open(1, 220)?);
            let (mut draft_state, mut idle) = (DraftState::default(), DraftState::default());

            mounted.hold_map(true)?;
            let last = mounted.prefill_drafting(&mut ours, &mut draft_state, &prompt)?;
            assert_eq!(mounted.prefill_drafting(&mut plain, &mut idle, &prompt)?, last);
            assert_eq!((ours.len, plain.len, draft_state.anchor), (prompt.len(), prompt.len(), Some(most_likely(&last)?)));
            assert_eq!(mounted.state(&ours)?, mounted.state(&plain)?);
            mounted.hold_map(false)?;

            let native_depth = backend.draft_depth().context("missing drafter depth")?;
            assert!(native_depth >= 1);
            for keep in [1, (native_depth / 2).max(1), 1 + native_depth] {
                mounted.hold_map(true)?;
                let (start, room) = (ours.len, mounted.draft_room(&ours)?);
                assert_eq!(room, native_depth);
                let drafted = mounted.draft(&mut [(&ours, &mut draft_state, room)])?.remove(0);
                assert_eq!(drafted.len(), room);
                let rows = [vec![draft_state.anchor.context("no anchor")?], drafted].concat();
                let logits = mounted.verify(&mut [(&mut ours, &rows)])?;
                assert_eq!(logits.len(), 1 + room);
                mounted.commit_kept(&mut [map_lossless::Kept {
                    sequence: &mut ours,
                    draft: &mut draft_state,
                    rows: &rows,
                    keep,
                    next: 7,
                }])?;
                assert_eq!((ours.len, draft_state.anchor), (start + keep, Some(7)));
                for &token in &rows[..keep] {
                    mounted.step(&mut [(&mut plain, &[token])], Route::Served)?;
                }
                assert_eq!(mounted.state(&ours)?, mounted.state(&plain)?, "keep={keep}");
                mounted.hold_map(false)?;
            }

            mounted.close(ours)?;
            mounted.close(plain)?;
            let err = run_map_lossless_with(&mut mounted, &[prompt], 8, 1, sizes.context, &mut Report::new("glm54-golden"))
                .expect_err("launch without online expert swaps must fail closed");
            assert!(err.to_string().contains("swaps no experts"), "{err:#}");
            Ok(())
        })
    }

    /// Planted-fault contract tests over GLM-5.4's `run_map_lossless_with` entrypoint (`BATCH = 4`,
    /// 8 prompts, both DFlash2 depth=7 and native MTP depth=4 shapes):
    /// 1) Verify-vs-plain logit/token mismatch caught.
    /// 2) Rejected draft state corruption caught.
    /// 3) Unpinned / drifting map epoch (both visible epoch bump and quiet bit flip) caught.
    /// 4) Independent single vs grouped coverage gates caught (no aggregate masking, `#1675`).
    /// 5) Error at EVERY call releases map pin (`!held`), closes EVERY sequence (`open == 0`), and preserves first error (`#1651`).
    #[test]
    fn map_lossless_adapter_contract_catches_planted_faults_and_cleans_up_on_error() -> Result<()> {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum PlantedFault {
            None,
            VerifyLogitMismatch,
            RejectedDraftStateLeak,
            UnpinnedMapDriftVisible,
            UnpinnedMapDriftQuiet,
            NoSwaps,
            AllKept,
        }

        #[derive(Clone, Debug, Default)]
        struct Seq {
            fold: u64,
            rows: Vec<u32>,
            capacity: usize,
        }

        struct FakeAdapter {
            fault: PlantedFault,
            /// `Some(false)` = single runs only, `Some(true)` = grouped runs only without a changing share, `None` = all.
            only_grouped: Option<bool>,
            draft_depth: usize,
            map: u64,
            telemetry: OnlineCacheTelemetry,
            held: bool,
            asked: bool,
            /// Sets the rule for the share has changed, once it decides.
            ruled: Option<u64>,
            ticks: usize,
            drafts: usize,
            open: usize,
            opened: usize,
            verified: Vec<Seq>,
            fail_at_call: usize,
            calls: usize,
        }

        impl FakeAdapter {
            const VOCAB: u64 = 13;
            const PROMPT_COUNT: usize = 2 * BATCH;

            fn new(fault: PlantedFault, only_grouped: Option<bool>, draft_depth: usize) -> Self {
                Self {
                    fault,
                    only_grouped,
                    draft_depth,
                    map: 1,
                    telemetry: OnlineCacheTelemetry { current_epoch: 1, ..Default::default() },
                    held: false,
                    asked: false,
                    ruled: None,
                    ticks: 0,
                    drafts: 0,
                    open: 0,
                    opened: 0,
                    verified: Vec::new(),
                    fail_at_call: usize::MAX,
                    calls: 0,
                }
            }

            fn mix(a: u64, b: u64) -> u64 {
                (a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15))
                    .rotate_left(23)
                    .wrapping_mul(0x100_0000_01b3)
            }

            fn call(&mut self) -> Result<()> {
                self.calls += 1;
                ensure!(self.calls != self.fail_at_call, "injected failure at call {}", self.calls);
                ensure!(self.calls < self.fail_at_call, "secondary error after call {}", self.fail_at_call);
                Ok(())
            }

            fn has(&self, fault: PlantedFault) -> bool {
                self.fault == fault
                    && self
                        .only_grouped
                        .is_none_or(|grouped| self.opened.saturating_sub(1) / (3 * Self::PROMPT_COUNT) == usize::from(grouped))
            }

            fn row(&self, s: &mut Seq, token: u32) -> Vec<f32> {
                s.fold = Self::mix(Self::mix(s.fold, u64::from(token)), self.map);
                s.rows.push(token);
                assert!(s.rows.len() <= s.capacity, "rows past admitted sequence capacity");
                (0..Self::VOCAB)
                    .map(|n| (Self::mix(s.fold, n) % 1009) as f32)
                    .collect()
            }

            fn bump_map(&mut self) {
                self.map += 1;
                if !self.has(PlantedFault::UnpinnedMapDriftQuiet) || !self.held {
                    self.telemetry.current_epoch += 1;
                }
            }

            fn new_share(&mut self) {
                if !std::mem::take(&mut self.asked) { return; }
                self.telemetry.decode_shares_committed += 1;
                self.bump_map();
            }

            fn ruled_set(&mut self) {
                let Some(sets) = &mut self.ruled else { return };
                *sets += 1;
                self.telemetry.decode_sets_ruled = *sets;
                self.telemetry.decode_shares_committed += 1;
                self.bump_map();
            }

            fn tick(&mut self) {
                if !self.held { self.new_share(); }
                self.ticks += 1;
                // At every fifth free boundary the rule has another set.
                if !self.held && self.ticks % 5 == 0 { self.ruled_set(); }
                if self.has(PlantedFault::NoSwaps) || self.ticks % 7 != 0 {
                    return;
                }
                if self.held {
                    self.telemetry.swaps_deferred_by_pin += 1;
                    self.ticks -= 1;
                    return;
                }
                self.telemetry.swaps_committed += 1;
                self.bump_map();
            }
        }

        impl Runner for FakeAdapter {
            type Sequence = Seq;

            fn open(&mut self, _: usize, capacity: usize) -> Result<Seq> {
                self.call()?;
                self.open += 1;
                self.opened += 1;
                Ok(Seq { capacity, ..Default::default() })
            }

            fn prefill(&mut self, _: &mut Seq, _: &[u32], _: usize, _: usize) -> Result<Rows> {
                anyhow::bail!("unused in map_lossless")
            }

            fn step(&mut self, s: &mut [(&mut Seq, &[u32])], route: Route) -> Result<Rows> {
                assert!(route == Route::Served && s.len() == 1 && s[0].1.len() == 1);
                self.call()?;
                let row = self.row(s[0].0, s[0].1[0]);
                self.tick();
                Ok(vec![row])
            }

            fn replayed(&self) -> u64 { 0 }

            fn state(&mut self, s: &Seq) -> Result<Vec<Part>> {
                self.call()?;
                Ok(vec![
                    Part { name: "cycle 1 records".into(), sha256: s.fold.to_string() },
                    Part { name: "cycle 2 window".into(), sha256: format!("{:?}", s.rows) },
                ])
            }

            fn retain_on(&mut self, _: Tier) -> Result<()> { anyhow::bail!("unused") }
            fn retain(&mut self, _: &Seq, _: &[u32], _: &[f32]) -> Result<()> { anyhow::bail!("unused") }
            fn restore(&mut self, _: usize, _: &[u32], _: usize) -> Result<(Seq, usize, Option<Vec<f32>>)> { anyhow::bail!("unused") }

            fn close(&mut self, _: Seq) -> Result<()> {
                self.open -= 1;
                self.call()
            }
        }

        impl Drafting for FakeAdapter {
            type Draft = Option<u32>;

            fn prefill_drafting(&mut self, s: &mut Seq, draft: &mut Option<u32>, prompt: &[u32]) -> Result<Vec<f32>> {
                self.call()?;
                let last = prompt.iter().map(|&tok| self.row(s, tok)).last().context("empty prompt")?;
                *draft = Some(most_likely(&last)?);
                self.tick();
                Ok(last)
            }

            fn draft_room(&self, _: &Seq) -> Result<usize> { Ok(self.draft_depth) }

            fn draft(&mut self, s: &mut [(&Seq, &mut Option<u32>, usize)]) -> Result<Vec<Vec<u32>>> {
                assert!(self.held, "draft called without map pin");
                self.call()?;
                let mut out = Vec::with_capacity(s.len());
                for (seq, anchor, depth) in s {
                    let mut ahead = (*seq).clone();
                    ahead.capacity += *depth;
                    let mut next = anchor.context("missing anchor")?;
                    let keep_n = if self.has(PlantedFault::AllKept) {
                        *depth
                    } else {
                        self.drafts % (self.draft_depth + 1)
                    };
                    let mut proposal = Vec::with_capacity(*depth);
                    for at in 0..*depth {
                        next = most_likely(&self.row(&mut ahead, next))?;
                        proposal.push(if at < keep_n { next } else { (next + 1) % Self::VOCAB as u32 });
                    }
                    self.drafts += 1;
                    out.push(proposal);
                }
                Ok(out)
            }

            fn verify(&mut self, s: &mut [(&mut Seq, &[u32])]) -> Result<Rows> {
                assert!(self.held, "verify called without map pin");
                self.call()?;
                self.verified = s.iter().map(|(seq, _)| (**seq).clone()).collect();
                let mut out = Rows::new();
                for (seq, tokens) in s.iter_mut() {
                    let mut rows: Rows = tokens.iter().map(|&tok| self.row(seq, tok)).collect();
                    if self.has(PlantedFault::VerifyLogitMismatch) && tokens.len() > 1 {
                        rows[0][0] += 0.25;
                    }
                    out.extend(rows);
                }
                Ok(out)
            }

            fn commit_kept(&mut self, s: &mut [map_lossless::Kept<'_, Seq, Option<u32>>]) -> Result<()> {
                self.call()?;
                for (item, before) in s.iter_mut().zip(std::mem::take(&mut self.verified)) {
                    *item.sequence = before;
                    for &tok in &item.rows[..item.keep] {
                        self.row(item.sequence, tok);
                    }
                    if item.keep < item.rows.len() && self.has(PlantedFault::RejectedDraftStateLeak) {
                        item.sequence.fold ^= 1;
                    }
                    *item.draft = Some(item.next);
                }
                self.tick();
                if self.has(PlantedFault::UnpinnedMapDriftVisible) || self.has(PlantedFault::UnpinnedMapDriftQuiet) {
                    self.bump_map();
                }
                Ok(())
            }

            fn hold_map(&mut self, hold: bool) -> Result<()> {
                assert_ne!(self.held, hold, "nested map pin");
                if hold { self.call()?; }
                self.held = hold;
                if hold { Ok(()) } else { self.call() }
            }

            fn ask_share(&mut self, _: usize) -> Result<()> {
                self.call()?;
                ensure!(self.ruled.is_none(), "a share is asked for while the rule decides");
                self.asked = true;
                Ok(())
            }

            fn take_share(&mut self) -> Result<OnlineCacheTelemetry> {
                assert!(!self.held, "a boundary while a round holds the map");
                self.call()?;
                self.new_share();
                self.ruled_set();
                Ok(self.telemetry)
            }

            fn rule(&mut self, start: bool) -> Result<Ruled> {
                self.call()?;
                if start {
                    ensure!(self.ruled.is_none(), "the rule begins once");
                    self.ruled = Some(0);
                }
                let sets = self.ruled.context("no rule decides")?;
                Ok(Ruled { kept: 1.0 / (1 + sets) as f64, sets, trip_known: true, decided: 1, layers: 1, ..Default::default() })
            }

            fn swaps(&mut self, commit: bool) -> Result<OnlineCacheTelemetry> {
                self.call()?;
                if commit { self.tick(); }
                Ok(self.telemetry)
            }
        }

        let prompts: Vec<Vec<u32>> = (0..FakeAdapter::PROMPT_COUNT as u32)
            .map(|n| (0..8 + n).map(|at| (at * 5 + n) % FakeAdapter::VOCAB as u32).collect())
            .collect();

        // 1) Healthy baseline for BOTH DFlash2 (depth=7) and native MTP (depth=4) over 8 prompts, BATCH=4.
        for (label, depth) in [("dflash2", 7usize), ("native_mtp", 4)] {
            let mut host = FakeAdapter::new(PlantedFault::None, None, depth);
            let mut report = Report::new("glm54-golden");
            run_map_lossless_with(&mut host, &prompts, 24, BATCH, 256, &mut report)?;
            report.verdict()?;
            // 8 single runs + single coverage + 2 grouped runs (4+4) + grouped coverage = 12 checks, and the last 3 twice
            // more, with a changing share and with the rule for it.
            assert_eq!((report.checks.len(), host.open, host.held), (18, 0, false), "{label}");
            assert!(report.checks.iter().all(|c| c.gated && c.pass), "{label}");
            assert!(host.telemetry.swaps_committed > 0 && host.telemetry.swaps_deferred_by_pin > 0, "{label}");
            assert!(report.checks[8].name.starts_with("the single runs had something to find"), "{label}");
            assert!(report.checks[11].name.starts_with("the grouped runs had something to find"), "{label}");
            assert!(report.checks[14].name.starts_with("the changing-share runs had something to find"), "{label}");
            assert!(report.checks[17].name.starts_with("the rule runs had something to find"), "{label}");
        }

        // 2) Planted faults: verify-vs-plain mismatch, rejected state leak, visible & quiet unpinned map drift.
        for (fault, expected_detail) in [
            (PlantedFault::VerifyLogitMismatch, "logits rows differ"),
            (PlantedFault::RejectedDraftStateLeak, "state parts differ, first cycle 1 records"),
            (PlantedFault::UnpinnedMapDriftVisible, "the map changed while it was held"),
            (PlantedFault::UnpinnedMapDriftQuiet, "logits rows differ"),
        ] {
            let mut host = FakeAdapter::new(fault, None, 7);
            let mut report = Report::new("glm54-golden");
            run_map_lossless_with(&mut host, &prompts, 24, BATCH, 256, &mut report)?;
            assert!(report.verdict().is_err(), "{fault:?} must fail verdict");
            assert_eq!((host.open, host.held), (0, false), "{fault:?} leaked state");
            let failed = report.checks.iter().find(|c| !c.pass).context("expected failed check")?;
            assert!(failed.detail.contains(expected_detail), "{fault:?}: {}", failed.detail);
        }

        // 3) Independent single vs grouped coverage gate (no aggregate masking, matching #1675).
        for (fault, expected_detail) in [
            (PlantedFault::NoSwaps, "no swap was committed"),
            (PlantedFault::AllKept, "no draft was rejected"),
        ] {
            for (only_grouped, kind) in [(false, "the single runs"), (true, "the grouped runs")] {
                let mut host = FakeAdapter::new(fault, Some(only_grouped), 7);
                let mut report = Report::new("glm54-golden");
                run_map_lossless_with(&mut host, &prompts, 24, BATCH, 256, &mut report)?;
                assert!(report.verdict().is_err(), "{fault:?} in {kind} must fail");
                assert_eq!((host.open, host.held), (0, false));
                let failed: Vec<_> = report.checks.iter().filter(|c| !c.pass).collect();
                assert!(
                    failed.len() == 1 && failed[0].name.starts_with(kind) && failed[0].detail.contains(expected_detail),
                    "{fault:?} in {kind}: {failed:#?}"
                );
            }
        }

        // 4) RAII error cleanup at EVERY call index (`#1651` `8769658e4c`): releases map pin, closes all sequences,
        //    and returns the FIRST error without masking it.
        let small_prompts = &prompts[..4];
        let mut probe = FakeAdapter::new(PlantedFault::None, None, 4);
        run_map_lossless_with(&mut probe, small_prompts, 8, 2, 256, &mut Report::new("glm54-golden"))?;
        assert!(probe.calls > 150, "expected thorough call coverage, got {}", probe.calls);
        for fail_at in 1..=probe.calls {
            let mut host = FakeAdapter { fail_at_call: fail_at, ..FakeAdapter::new(PlantedFault::None, None, 4) };
            let err = run_map_lossless_with(&mut host, small_prompts, 8, 2, 256, &mut Report::new("glm54-golden"))
                .expect_err(&format!("call {fail_at} must fail"));
            assert!(!host.held && host.open == 0, "call {fail_at} leaked held={} open={}", host.held, host.open);
            assert_eq!(err.root_cause().to_string(), format!("injected failure at call {fail_at}"));
        }
        Ok(())
    }
}
