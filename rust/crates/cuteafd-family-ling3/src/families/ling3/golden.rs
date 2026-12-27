//! `ling3-golden`: what a served Ling launch must prove beside answering requests.
//!
//! It takes `serve-ling3`'s own options and mounts the runtime serve mounts
//! ([`startup::with_runtime`]), so its checks hold for the served layout. `--identity`
//! compares logits and cache bytes across prefill waves, call cuts, decode routes, step
//! widths and batches; `--resume-at` compares restored prefixes with their source on each
//! tier ([`identity`](crate::shared::golden_identity)); `--nll` scores published reference windows through both paths with
//! the generated-row verdict; `--baseline` compares this launch with an earlier one (the
//! same rows with the prefix cache off, say). Nothing here runs a drafter: speculative
//! commit has no owners until a launch mounts one.
use super::{execution::LingExecution, prefix::{LingPrefix, Placement}, scheduler, serve::{self, ServeArgs}, startup};
use crate::shared::{
    golden_identity::{self as identity, Cases, Part, Report, Route, Rows, Runner, Tier},
    golden_scores::{load_published_reference, score_window_direct_tail},
    l2_prefetch::{L2PrefetchArgs, OTHER_DEFAULT},
    prefix::{HostCopyEngine, PrefixArgs},
    probe::RowConsumer,
    qwen::scheduler::{Backend, seal_appends},
};
use anyhow::{ensure, Context, Result};
use cuteafd_bench::{fidelity::{verdict, Run}, fidelity_dataset, fidelity_precision, reference::{Fidelity, Reference, Window}};
use cuteafd_engine::prefix::{After, PrefixCache, PrefixFamily, SnapshotKind};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_ling3::{families::ling3::cache, families::ling3::Ling3Config};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, path::{Path, PathBuf}};

const PAGE_ROWS: usize = cache::PAGE_ROWS as usize;
/// Sequences of the batch check, and the decode rows per step of `--nll`'s decode path
/// (the fidelity bench's scoring width).
const BATCH: usize = 4;
const SCORE_ROWS: usize = 8;

/// Only the ignored restore tests can construct this launch permission.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct BmsRestore(());

#[derive(Debug, Clone, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub serve: ServeArgs,
    /// Experimental Spark exchange weight prefetch during graph identity checks (off, auto or MiB).
    #[arg(long)]
    pub l2_prefetch: Option<String>,
    /// The published fidelity set (`manifest.json`): its windows are every check's tokens.
    #[arg(long)]
    pub golden: PathBuf,
    /// Check the launch, the reference and the selected rows without CUDA, then stop.
    #[arg(long)]
    pub check_headers: bool,
    /// Byte-compare logits and cache state across prefill, decode and batch shapes.
    #[arg(long)]
    pub identity: bool,
    /// Byte-compare prefixes of these lengths (`P1,P2,...`) restored from each cache tier.
    #[arg(long, value_delimiter = ',')]
    pub resume_at: Vec<usize>,
    /// Score `--window`s by prefill and by decode; the generated-row verdict gates the run.
    #[arg(long)]
    pub nll: bool,
    /// Reference windows of `--nll` (comma-separated; default: the quick tier's eight).
    #[arg(long, value_delimiter = ',', requires = "nll")]
    pub window: Vec<String>,
    /// Rows the identity checks prefill; off a page boundary by default.
    #[arg(long, default_value_t = 1000)]
    pub prompt_rows: usize,
    /// Write the checks, reference digests and verdicts as JSON.
    #[arg(long)]
    pub report: Option<PathBuf>,
    /// An earlier run's `--report`: its reference digests must equal this run's.
    #[arg(long, requires = "identity")]
    pub baseline: Option<PathBuf>,
}

/// Everything the golden decides before it loads anything.
struct Selected {
    reference: Reference,
    windows: Vec<Window>,
    /// With `--identity` or `--resume-at`.
    cases: Option<Cases>,
    baseline: Option<Report>,
}

fn select(args: &GoldenArgs, resolved: &super::options::Resolved, prefix: &PrefixArgs, reference: Reference)
    -> Result<Selected> {
    ensure!(args.identity || args.nll || !args.resume_at.is_empty(),
        "ling3-golden needs --identity, --resume-at or --nll");
    ensure!(resolved.decode_graphs || !args.identity,
        "--identity compares graph decode with eager decode: keep --decode-graphs on");
    ensure!(prefix.prefix_cache_entries > 0 || args.resume_at.is_empty(), "--resume-at needs the prefix cache");
    if let Some(&cut) = args.resume_at.iter().min() {
        let minimum = prefix.prefix_cache_min_tokens.max(1);
        ensure!(cut >= minimum,
            "--resume-at {cut} is below the prefix cache minimum of {minimum} tokens (--prefix-cache-min-tokens)");
    }
    let windows = if !args.nll { Vec::new() }
        else if args.window.is_empty() { fidelity_dataset::quick_windows(&reference)? }
        else {
            args.window.iter().map(|id| reference.windows.iter().find(|w| w.id == *id).cloned()
                .with_context(|| format!("the Ling reference has no window {id:?}"))).collect::<Result<Vec<_>>>()?
        };
    ensure!(windows.iter().all(|w| w.score_from > 0 && w.tokens.len() <= resolved.context),
        "a Ling reference window is longer than the served context");
    let cases = if args.identity || !args.resume_at.is_empty() { Some(cases(args, resolved, prefix, &reference)?) }
        else { None };
    let baseline = args.baseline.as_ref().map(|path| -> Result<Report> {
        let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(path)
            .with_context(|| format!("reading {}", path.display()))?)?;
        Ok(serde_json::from_value(saved["identity"].clone())?)
    }).transpose()?;
    Ok(Selected { reference, windows, cases, baseline })
}

/// The byte checks' tokens, from the reference windows long enough for all of them.
fn cases(args: &GoldenArgs, resolved: &super::options::Resolved, prefix: &PrefixArgs, reference: &Reference)
    -> Result<Cases> {
    // The batch check runs four sequences; the restore checks use slots 0 to 2.
    let slots = if args.identity { BATCH } else { 3 };
    ensure!(resolved.concurrency >= slots, "these checks use {slots} sequence slots: --max-sequences {} is too few",
        resolved.concurrency);
    let decode = resolved.decode_rows;
    let shapes = if args.identity { args.prompt_rows.checked_add(decode).context("--prompt-rows overflows")? } else { 0 };
    // A restore's continuation and its per-case token shift.
    let resumed = match args.resume_at.iter().max() {
        Some(at) => at.checked_add(2 * PAGE_ROWS + 2 * args.resume_at.len()).context("--resume-at overflows")?,
        None => 0,
    };
    let (rows, count) = (shapes.max(resumed), if args.identity { BATCH } else { 1 });
    ensure!(rows <= resolved.context, "the checks read {rows} rows, over the served context");
    let prompts = reference.windows.iter().filter(|w| w.tokens.len() >= rows &&
        (!resolved.record.is_bms() || w.media.is_empty())).take(count)
        .map(|w| w.tokens[..rows].to_vec()).collect::<Vec<_>>();
    ensure!(prompts.len() == count, "the Ling reference has {} windows of {rows} tokens, the checks read {count}",
        prompts.len());
    let cases = Cases { title: String::new(), graphs: resolved.decode_graphs, page_rows: PAGE_ROWS,
        // The last two pages of rows: several units, a partial one included.
        scored: 2 * PAGE_ROWS, cuts_must_match: true, one_route_rows: None, prompts, prefill: args.prompt_rows, decode, waves: usize::try_from(resolved.prefill.waves)?,
        decode_rows: decode, every_bucket: false, resume_at: args.resume_at.clone(),
        tiers: if prefix.host_cache_bytes.enabled() { vec![Tier::Device, Tier::Host] } else { vec![Tier::Device] } };
    ensure!(!args.identity || cases.prefilled(count - 1) > 2 * PAGE_ROWS, "--prompt-rows {} is under three pages for every prompt",
        args.prompt_rows);
    cases.validate(args.identity)?;
    Ok(cases)
}

type Cache<'a> = PrefixCache<HostCopyEngine<'a>, ()>;

/// The mounted adapter and a prefix cache over its owners.
struct Mounted<'m, 'r, 'a> {
    adapter: &'m scheduler::Adapter<'r, 'a, LingExecution<'a>>,
    prefix: &'m PrefixArgs,
    lanes: usize,
    tier: Tier,
    /// The cache first: its host copies end before the owners they read are released.
    cache: Option<(Cache<'a>, LingPrefix<'a>)>,
    /// Host copy of one state buffer.
    scratch: Vec<u8>,
}

/// Every scored row, in order.
struct Collect(RefCell<Rows>);

impl RowConsumer for Collect {
    fn wants(&self, _: usize) -> bool { true }
    fn row(&self, position: usize, values: &[f32]) -> Result<()> {
        let mut rows = self.0.borrow_mut();
        ensure!(position == rows.len(), "logits row {position} arrived after {} rows", rows.len());
        rows.push(values.to_vec());
        Ok(())
    }
}

/// The leading rows of `page` (its index in the sequence) that hold committed records.
fn page_rows(len: usize, page: usize) -> usize { (len - page * PAGE_ROWS).min(PAGE_ROWS) }

impl<'m, 'r, 'a> Mounted<'m, 'r, 'a> {
    /// Starts on the device tier alone.
    fn new(adapter: &'m scheduler::Adapter<'r, 'a, LingExecution<'a>>, prefix: &'m PrefixArgs, lanes: usize)
        -> Result<Self> {
        let mut mounted = Self { adapter, prefix, lanes, tier: Tier::Device, cache: None, scratch: Vec::new() };
        mounted.mount(Tier::Device)?;
        Ok(mounted)
    }

    /// Without a host tier every mark stays on the GPU; with one, marks are staged to the host.
    fn mount(&mut self, tier: Tier) -> Result<()> {
        // One cache at a time owns the page pool and the marks.
        if let Some((mut cache, family)) = self.cache.take() {
            cache.clear(&family)?;
            drop(cache);
        }
        let host_bytes = if tier == Tier::Host { self.adapter.host_prefix_bytes() } else { 0 };
        ensure!(tier == Tier::Device || host_bytes > 0, "the launch admitted no host prefix tier");
        let (family, cache) = self.adapter.cache_with_host(self.prefix, self.lanes, host_bytes)?;
        (self.tier, self.cache) = (tier, Some((cache, family)));
        Ok(())
    }

    fn cache(&mut self) -> Result<(&mut Cache<'a>, &LingPrefix<'a>)> {
        let (cache, family) = self.cache.as_mut().context("the Ling golden has no prefix cache")?;
        Ok((cache, family))
    }

    fn read(&mut self, rank: usize, buffer: CuteafdDeviceBuffer, hash: &mut Sha256) -> Result<()> {
        self.scratch.resize(buffer.bytes, 0);
        let device = self.adapter.owners().kda[rank].stream.device;
        let scratch = &mut self.scratch;
        // `state` drained every writer of this buffer.
        device.run(|| device.library.copy_d2h_quiescent(scratch, buffer))?;
        hash.update(&self.scratch);
        Ok(())
    }
}

impl Runner for Mounted<'_, '_, '_> {
    type Sequence = Placement;

    fn open(&mut self, slot: usize, capacity: usize) -> Result<Placement> {
        let (cache, family) = self.cache()?;
        Ok(cache.admit_cold(family, capacity, capacity, |pages| Placement { slot, pages, ..Default::default() })?
            .placement)
    }

    fn prefill(&mut self, p: &mut Placement, tokens: &[u32], waves: usize, rows: usize) -> Result<Rows> {
        let collect = Collect(RefCell::new(Vec::with_capacity(rows)));
        let adapter = self.adapter;
        adapter.prefill_rows(p, tokens, waves, rows, &collect, self.cache()?.0.pool())?;
        let got = collect.0.into_inner();
        ensure!(got.len() == rows, "Ling prefill returned {} of {rows} logits rows", got.len());
        Ok(got)
    }

    fn step(&mut self, s: &mut [(&mut Placement, &[u32])], route: Route) -> Result<Rows> {
        let adapter = self.adapter;
        let pool = self.cache()?.0.pool();
        let logits = match route {
            Route::Served => adapter.verify_device(s, false, pool)?,
            Route::Eager => adapter.score_device(s, pool)?,
        }.context("a Ling decode step returned no logits")?;
        // Golden steps bypass the shared scheduler's post-commit hook.
        seal_appends(adapter, PAGE_ROWS, s.iter().map(|(p, tokens)| (&**p, p.len - tokens.len()..p.len)))?;
        Ok(logits.to_host(adapter.library())?.chunks_exact(logits.vocab).map(<[f32]>::to_vec).collect())
    }

    fn replayed(&self) -> u64 { self.adapter.replayed() }

    fn state(&mut self, p: &Placement) -> Result<Vec<Part>> {
        // Fences the lane streams and every queued prefix copy.
        self.cache()?.1.drain().map_err(anyhow::Error::from_boxed)?;
        let mut parts = Vec::new();
        for rank in 0..self.adapter.owners().kda.len() {
            let (kda, mla) = (self.adapter.owners().kda[rank].clone(), self.adapter.owners().mla[rank].clone());
            for layer in self.adapter.config().kda_layers() {
                for (name, buffer) in ["recurrent state", "conv tails"].into_iter().zip(kda.slot(layer, p.slot)?) {
                    let mut hash = Sha256::new();
                    self.read(rank, buffer, &mut hash)?;
                    parts.push(Part { name: format!("rank {rank} layer {layer} {name}"), sha256: identity::hex(hash) });
                }
            }
            for layer in mla.layout().owned_layers() {
                let mut hash = Sha256::new();
                for (index, &page) in p.pages[..p.len.div_ceil(PAGE_ROWS)].iter().enumerate() {
                    let rows = page_rows(p.len, index);
                    let record = mla.layout().record();
                    if rows < PAGE_ROWS && record.is_bms() {
                        for buffer in mla.open_records(layer, page as usize, rows)? {
                            self.read(rank, buffer, &mut hash)?;
                        }
                        let mut staging = Sha256::new();
                        self.read(rank, mla.bms_binding(layer, None)?.staged_rows(p.slot, 0, rows)?, &mut staging)?;
                        parts.push(Part { name: format!("rank {rank} layer {layer} BMS open rows"),
                            sha256: identity::hex(staging) });
                    } else {
                        self.read(rank, mla.page(layer, page as usize, rows)?, &mut hash)?;
                    }
                }
                parts.push(Part { name: format!("rank {rank} layer {layer} MLA records"), sha256: identity::hex(hash) });
            }
        }
        Ok(parts)
    }

    fn retain_on(&mut self, tier: Tier) -> Result<()> { self.mount(tier) }

    fn retain(&mut self, p: &Placement, tokens: &[u32], last: &[f32]) -> Result<()> {
        let (cache, family) = self.cache()?;
        ensure!(cache.capture(family, SnapshotKind::Prompt, tokens, p, After::from_logits(last, true))?,
            "the prefix cache did not retain {} rows", tokens.len());
        Ok(())
    }

    fn restore(&mut self, slot: usize, tokens: &[u32], capacity: usize)
        -> Result<(Placement, usize, Option<Vec<f32>>)> {
        let tier = self.tier;
        let (cache, family) = self.cache()?;
        // `clear` evicts the device snapshots only, each once its host copy is complete: the hit
        // must then come from the host.
        if tier == Tier::Host { cache.clear(family)?; }
        let retained = cache.admit(family, tokens, capacity, true,
            |pages| Placement { slot, pages, ..Default::default() })?;
        let source = retained.source.with_context(|| {
            let stats = cache.stats();
            format!("the prefix cache had no match ({} host copies skipped, {} dropped at eviction)",
                stats.host_store_skips, stats.host_evict_uncached)
        })?;
        ensure!(source.host == (tier == Tier::Host), "a {tier:?}-tier restore came from the other tier: {source:?}");
        ensure!(!source.partial && source.approximate_from.is_none(), "the restore was not exact: {source:?}");
        Ok((retained.placement, retained.resume, retained.after.and_then(|after| after.logits).map(|row| row.to_vec())))
    }

    fn close(&mut self, p: Placement) -> Result<()> {
        self.adapter.cancel(&p)?;
        let (cache, family) = self.cache()?;
        Ok(cache.release(family, &p.pages)?)
    }
}

/// The logits row that predicts each token from `score_from` on, by one path.
fn scored_rows<R: Runner>(runner: &mut R, tokens: &[u32], score_from: usize, waves: usize, decode: bool) -> Result<Rows> {
    let (first, end) = (score_from - 1, tokens.len() - 1);
    let mut s = runner.open(0, tokens.len())?;
    // Row `i` predicts token `i + 1`; the last token has nothing to score.
    let rows = if decode {
        if first > 0 { runner.prefill(&mut s, &tokens[..first], waves, 0)?; }
        let mut rows = Rows::with_capacity(end - first);
        for step in tokens[first..end].chunks(SCORE_ROWS) {
            rows.extend(runner.step(&mut [(&mut s, step)], Route::Eager)?);
        }
        rows
    } else { runner.prefill(&mut s, &tokens[..end], waves, end - first)? };
    runner.close(s)?;
    Ok(rows)
}

/// Score `windows` by one path; their records in window order.
fn score<R: Runner>(runner: &mut R, windows: &[Window], vocab: usize, waves: usize, decode: bool) -> Result<Fidelity> {
    let mut records = Vec::new();
    for w in windows {
        let mut rows = scored_rows(runner, &w.tokens, w.score_from, waves, decode)?;
        let rows = w.positions.iter().map(|p| {
            let row = p.pos.checked_sub(w.score_from).and_then(|row| rows.get_mut(row)).map(std::mem::take);
            Ok((p.pos, row.with_context(|| format!("window {} scores row {} outside its tokens", w.id, p.pos))?))
        }).collect::<Result<Vec<_>>>()?;
        let fidelity = score_window_direct_tail(w, &rows, vocab);
        println!("ling3-golden {} window {}: {} rows, top-1 {:.2}%, KL {:.6}", if decode { "decode" } else { "prefill" },
            w.id, fidelity.positions, fidelity.top1 * 100.0, fidelity.kl);
        records.extend(fidelity.records);
    }
    Ok(Fidelity::from_records(records))
}

/// The scored windows as a fidelity run; the verdict reads generated rows only.
fn fidelity_run(args: &GoldenArgs, selected: &Selected, resolved: &super::options::Resolved, score: Fidelity, decode: bool,
    seconds: f64) -> Result<Run> {
    let model = args.serve.model_id.clone().or_else(|| cuteafd_api::openai::snapshot_model_id(&args.serve.snapshot))
        .context("the Ling snapshot needs --model-id")?;
    let reference = &selected.reference;
    let precision = fidelity_precision::resolve(&model, Some(&args.serve.snapshot), &serde_json::json!([]),
        &reference.checkpoint, None)?;
    Ok(Run { schema: "cuteafd.fidelity.run/2".into(), arm: "ling3-golden".into(), checkpoint: model,
        family: Some("ling3".into()), set_sha256: reference.set_sha256.clone(),
        reference_sha256: fidelity_dataset::LING3_MANIFEST_SHA256.into(), tier: "quick".into(),
        path_shape: if decode { "decode-shaped" } else { "prefill-shaped" }.into(),
        kl_kind: "reference-top1024-plus-tail".into(), verify_rows: decode.then_some(SCORE_ROWS),
        dataset: Some(serde_json::json!({"repository": fidelity_dataset::REPOSITORY,
            "revision": fidelity_dataset::LING3_REVISION, "config": fidelity_dataset::LING3_CONFIG})),
        reference_selection: None, standard_balance: None, engine: "ling3-golden".into(),
        settings: serde_json::json!({"mla_kv_cache": resolved.record.label(), "decode_rows": resolved.decode_rows,
            "prefill_rows": resolved.prefill.unit_rows, "prefill_waves": resolved.prefill.waves}),
        seconds, score, floor_top1: reference.expect.top1_min, floor_kl: reference.expect.kl_max,
        precision: Some(precision), tripwire_expect: reference.expect.tripwires.clone() })
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> { tokio::task::spawn_blocking(move || run(&args)).await? }

fn identity_prefetch(args: &GoldenArgs) -> Result<Option<L2PrefetchArgs>> {
    // Explicit diagnostic only. Serving and the eager comparison keep prefetch disabled.
    let l2 = L2PrefetchArgs { l2_prefetch: args.l2_prefetch.clone() };
    if !l2.enabled(OTHER_DEFAULT)? { return Ok(None); }
    ensure!(args.identity, "Ling --l2-prefetch requires --identity");
    Ok(Some(l2))
}

fn run(args: &GoldenArgs) -> Result<()> {
    cuteafd_bench::context::set_family("ling3");
    let prefetch = identity_prefetch(args)?;
    let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(&args.serve.snapshot, cuteafd_loader_ling3::FAMILIES)?;
    let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
    let (resolved, prefix) = serve::checked(&args.serve, &input, &cfg)?;
    let reference = load_published_reference(&args.golden, cfg.vocab, fidelity_dataset::LING3_CONFIG,
        fidelity_dataset::LING3_MANIFEST_SHA256, "Ling")?;
    let selected = select(args, &resolved, &prefix, reference)?;
    if args.check_headers {
        println!("ling3-golden check-headers OK: {} windows to score", selected.windows.len());
        if let Some(cases) = &selected.cases {
            println!("ling3-golden check-headers OK: {} prompts of {} rows, restores at {:?} from {:?}", cases.prompts.len(),
                cases.prompts[0].len(), cases.resume_at, cases.tiers);
        }
        return Ok(());
    }
    let mut report = Report::new("ling3-golden");
    let mut fidelity = Vec::new();
    let request = startup::Request { args: &args.serve, input: &input, cfg: &cfg, resolved, prefix };
    let finished = startup::with_runtime(request, prefetch.as_ref(), |runtime| {
        let mut mounted = Mounted::new(runtime.adapter, runtime.prefix, runtime.resolved.concurrency)?;
        if let Some(cases) = &selected.cases {
            if args.identity { identity::shapes(&mut mounted, cases, &mut report)?; }
            if let Some(baseline) = &selected.baseline { report.compare(baseline); }
            if !args.resume_at.is_empty() { identity::restores(&mut mounted, cases, runtime.resolved.record, &mut report)?; }
        }
        if args.nll {
            let waves = usize::try_from(runtime.resolved.prefill.waves)?;
            for decode in [false, true] {
                let started = std::time::Instant::now();
                let scored = score(&mut mounted, &selected.windows, cfg.vocab, waves, decode)?;
                let run = fidelity_run(args, &selected, runtime.resolved, scored, decode, started.elapsed().as_secs_f64())?;
                let decision = verdict(&run);
                println!("ling3-golden {} verdict: pass={} over {} generated rows, top-1 {:.2}% (min {:.2}%), KL {:.6} \
                    (max {:.3}) {:?}", run.path_shape, decision.pass, decision.generated.positions,
                    decision.generated.top1 * 100.0, decision.top1_min * 100.0, decision.generated.kl, decision.kl_max,
                    decision.reasons);
                fidelity.push(serde_json::json!({"run": run, "verdict": decision}));
            }
        }
        Ok(())
    });
    // A run an engine error stopped still leaves the checks it finished.
    if let Some(path) = &args.report { write_report(path, &report, &fidelity)?; }
    finished?;
    outcome(&report, &fidelity)
}

fn write_report(path: &Path, report: &Report, fidelity: &[serde_json::Value]) -> Result<()> {
    std::fs::write(path, serde_json::to_vec_pretty(&serde_json::json!({"schema": "cuteafd.ling3-golden/1",
        "identity": report, "fidelity": fidelity}))?).with_context(|| format!("writing {}", path.display()))
}

/// The run fails on any gated check or verdict.
fn outcome(report: &Report, fidelity: &[serde_json::Value]) -> Result<()> {
    let failed = report.failed();
    ensure!(failed.is_empty(), "ling3-golden: {} of {} checks failed: {}", failed.len(), report.checks.len(), failed.join("; "));
    let misses = fidelity.iter().filter(|one| one["verdict"]["pass"] != true)
        .map(|one| format!("{} {}", one["run"]["path_shape"], one["verdict"]["reasons"])).collect::<Vec<_>>();
    ensure!(misses.is_empty(), "ling3-golden: the generated-row verdict failed: {}", misses.join("; "));
    println!("ling3-golden PASS: {} checks, {} verdicts", report.checks.len(), fidelity.len());
    Ok(())
}

#[cfg(test)]
mod tests;
