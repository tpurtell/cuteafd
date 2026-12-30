//! `glm54-golden`: what a served GLM-5.4 launch must prove beside answering requests.
//!
//! It takes the engine options of `serve-glm54` and mounts the same runtime ([`with_runtime`]), so what it finds holds for
//! the served launch. [`golden_identity`](crate::shared::golden_identity) compares the bits of the logits and of the cache
//! between one request and a batch of them, between different prefill units and decode steps, and between a request and its
//! continuation from a snapshot. A prompt cut into other prefill units may differ in the last bits; that is reported and
//! not a failure. The cache is compared by cycle: the records and index keys of the first one, and the window
//! of the second. How good the model's answers are is not its business; the server's scoring says that.
use super::{backend::{Backend, DraftState, Sizes}, options::EngineArgs, prefill::MIN_ROWS, prefix::{Placement, Prefix}, startup::{with_runtime, Runtime}};
use crate::shared::{
    bms_seal::append_pieces,
    golden_identity::{hex, restores, run_tokens, served_units, shapes, Cases, Part, Report, Route, Rows, RunArgs, Runner, Tier},
    prefix::{budget::HostBudget, HostCopyEngine, PrefixArgs},
    qwen::scheduler::{seal_appends, Backend as _, Verified},
    token_io::DeviceLogits,
    vision::glm54::Glm54Images,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_engine::prefix::{After, PrefixCache, PrefixFamily, SnapshotKind};
use cuteafd_loader_glm54::families::glm54::window::PAGE_ROWS;
use sha2::{Digest, Sha256};

mod draft;

/// Rows at the end of every prefill whose logits are compared. Not a whole page.
const SCORED: usize = 40;
/// Requests of the batch that is compared with each of them alone.
const BATCH: usize = 4;
/// Prompts that end before the second cycle's window of 128 rows is full, and decode past it.
const BEFORE_WINDOW: usize = 96;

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
}

fn rows_of(backend: &Backend<'_, Glm54Images>, logits: DeviceLogits) -> Result<Rows> {
    Ok(logits.to_host(backend.library())?.chunks_exact(logits.vocab).map(<[f32]>::to_vec).collect())
}

impl<'a> Mounted<'_, 'a> {
    fn cache(&mut self) -> Result<(&mut Cache<'a>, &Prefix<'a>)> {
        let (cache, family) = self.cache.as_mut().context("no prefix cache")?;
        Ok((cache, family))
    }

    fn one_step(&mut self, s: &mut [(&mut Placement, &[u32])], route: Route) -> Result<Rows> {
        let backend = self.backend;
        let pool = self.cache()?.0.pool();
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
        // What the scheduler does after a commit.
        seal_appends(backend, PAGE_ROWS, s.iter().map(|(placement, tokens)| (&**placement, placement.len - tokens.len()..placement.len)))?;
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

/// Runs the checks. The restores continue the first of `runs`.
pub(super) fn check(backend: &Backend<'_, Glm54Images>, prefix: PrefixArgs, runs: &[Cases], kv: MlaKvLayout, baseline: Option<&Report>, report: &mut Report) -> Result<()> {
    let mut mounted = Mounted { backend, prefix, cache: None, tier: Tier::Device };
    mounted.retain_on(Tier::Device)?;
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
    args.engine.check()
}

fn run(mut args: GoldenArgs) -> Result<()> {
    check_golden_args(&mut args)?;
    let (baseline, tokens) = (args.run.baseline()?, args.run.tokens()?);
    let mut report = Report::new("glm54-golden");
    let finished = with_runtime(&args.engine, |Runtime { planned, backend, check_usage, .. }| {
        check_usage()?;
        let (sizes, prefix) = (planned.sizes()?, planned.prefix(&args.engine.prefix));
        let host = prefix.host_cache_bytes != HostBudget::Bytes(0);
        let tokens = run_tokens(tokens, sizes.context, backend.geometry().vocab_size)?;
        let runs = plan_runs(&args, &tokens, &sizes, host)?;
        if let Some(check) = args.check_draft_graphs {
            let mut mounted = Mounted { backend: &backend, prefix: prefix.clone(), cache: None, tier: Tier::Device };
            mounted.retain_on(Tier::Device)?;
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
}
