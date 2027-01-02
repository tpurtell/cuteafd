//! `v41-golden` (`cuteafd golden --family deepseek_v41`): teacher-forced scoring of a
//! golden prompt through the serving worker's scoring probe. The worker runs as
//! `serve-native` does, with no HTTP listener; one cold, speculation-free probed
//! request scores every row from `--score-from`, then the worker drains and stops.
//! The golden directory holds `tokens.bin` (u32/i32 LE) and, optionally,
//! `logits.bin` (F32 `[T, vocab]`) from `python/reference/families/deepseek_v41/golden.py`.
//! The probe hashes every scored row's raw F32 logits (FNV-1a); the digest folds
//! those hashes in position order, so equal digests are byte-identical runs.
//! With `--map-lossless` the worker instead runs a comparison directly on its
//! decode lane, with one resident expert map held through verify and serial replay.
use super::v41_native_serve::scores::VOCAB;
use anyhow::{ensure, Context, Result};
use cuteafd_api::openai::probe::{Probe, ProbeSpec};
use cuteafd_api::openai::{InferenceChunk, NativeRequest};
use std::path::PathBuf;
use std::sync::Arc;

#[derive(Debug, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub serve: crate::cli::NativeServeArgs,
    /// Directory with tokens.bin and (optionally) logits.bin from golden.py.
    #[arg(long)]
    pub golden: PathBuf,
    /// First scored position; every row predicting `score_from..len` is recorded.
    #[arg(long, default_value_t = 1)]
    pub score_from: usize,
    /// Score only the first N golden tokens.
    #[arg(long)]
    pub tokens: Option<usize>,
    /// Scoring kernel shape: `prefill` (48-row prefill continuation, the legacy
    /// V4.1 path) or `decode` (teacher-forced verify waves of --verify-rows).
    #[arg(long, value_parser = ["prefill", "decode"], default_value = "prefill")]
    pub score_path: String,
    #[arg(long)]
    pub verify_rows: Option<usize>,
    /// Save the scored rows' F32 logits here (`[rows, vocab]`, little endian).
    #[arg(long)]
    pub save_logits: Option<PathBuf>,
    /// Prefix-cache restore check instead of scoring: for each P, serve `tokens[..P]` (retained
    /// as a prompt snapshot), repeat it (an exact hit: every generated row must be byte-identical),
    /// then continue it by a short (<128) and a long (>=128) suffix of the golden tokens (exact
    /// ancestor restores, compared with the same request served cold) and branch it at P - 37
    /// (inside the retained frontier: must miss, restores are exact only). Comma separated.
    #[arg(long, value_delimiter = ',')]
    pub resume_at: Vec<usize>,
    /// Generated rows recorded per request in --resume-at.
    #[arg(long, default_value_t = 16)]
    pub resume_rows: usize,
    /// Require an exact host-tier promotion after evicting the device snapshot.
    #[arg(long)]
    pub resume_host: bool,
    /// Run the restore cases on an existing keyed serving daemon (real Spark layout). Without it --resume-at takes the
    /// URL from CUTEAFD_SMOKE_URL, if that is set.
    // Not clap's `env`: that counts as given, and --map-lossless would refuse to start wherever the variable is set.
    #[arg(long)]
    pub resume_url: Option<String>,
    /// Compare dSpark verify with serial decode while the online expert map is pinned.
    #[arg(long, conflicts_with_all = ["resume_at", "resume_host", "resume_url", "resume_rows",
        "score_from", "score_path", "verify_rows", "save_logits"])]
    pub map_lossless: bool,
    /// Decode rows per prompt, both alone and grouped.
    #[arg(long, default_value_t = 64, requires = "map_lossless")]
    pub map_rows: usize,
    /// Insert a native image into the first map prompt and require mixed draft and text hint coverage.
    #[arg(long, requires = "map_lossless")]
    pub map_image: Option<PathBuf>,
    /// Directory for the exact-state or map-lossless report.
    #[arg(long)]
    pub output: Option<PathBuf>,
}

/// Rows the probe records, in position order: each row's log-probabilities
/// and the hash of its raw logits.
struct Rows {
    positions: Vec<usize>,
    logits: Vec<f32>,
    hashes: Vec<String>,
}

pub async fn run_golden(args: GoldenArgs) -> Result<()> {
    tokio::task::spawn_blocking(move || golden(args)).await?
}

fn read_tokens(args: &GoldenArgs) -> Result<Vec<u32>> {
    let bytes = std::fs::read(args.golden.join("tokens.bin"))
        .with_context(|| format!("reading {}", args.golden.join("tokens.bin").display()))?;
    ensure!(bytes.len() % 4 == 0, "golden tokens must be 4-byte ids");
    let mut tokens: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    if let Some(n) = args.tokens { tokens.truncate(n); }
    ensure!(tokens.len() >= 2 && tokens.iter().all(|&t| (t as usize) < VOCAB), "invalid golden tokens");
    Ok(tokens)
}

/// The daemon for --resume-at: the one given, else that of the environment.
fn resume_url(given: Option<String>) -> Result<Option<String>> {
    if given.is_some() { return Ok(given); }
    match std::env::var("CUTEAFD_SMOKE_URL") {
        Err(std::env::VarError::NotPresent) => Ok(None),
        url => url.map(Some).context("CUTEAFD_SMOKE_URL"),
    }
}

fn golden(args: GoldenArgs) -> Result<()> {
    let tokens = read_tokens(&args)?;
    if args.map_lossless {
        let check = MapCheck::new(&args, &tokens)?;
        return super::v41_native_serve::check_map(args.serve, check);
    }
    if !args.resume_at.is_empty() {
        let url = resume_url(args.resume_url)?;
        return resume::check(args.serve, &tokens, &args.resume_at, args.resume_rows, args.resume_host, url.as_deref(), args.output.as_deref());
    }
    ensure!((1..tokens.len()).contains(&args.score_from), "--score-from must be inside the golden prompt");
    let GoldenArgs { serve, golden, score_from, score_path, verify_rows, save_logits, .. } = args;
    let dump = tempdir()?;
    let spec = ProbeSpec {
        cold: true,
        no_speculation: true,
        prompt_ids: Some(tokens.clone()),
        score_from: Some(score_from),
        score_path: Some(score_path.clone()),
        verify_rows,
        dump_rows: Some(dump.join("rows")),
        top_k: 1,
        ..ProbeSpec::default()
    };
    let started = std::time::Instant::now();
    let rows = score(serve, spec, &dump);
    let _ = std::fs::remove_dir_all(&dump);
    let rows = rows?;
    let seconds = started.elapsed().as_secs_f64();
    let expected: Vec<usize> = (score_from..tokens.len()).collect();
    ensure!(rows.positions == expected, "scored positions differ from {score_from}..{}", tokens.len());
    report(&Report { golden, score_path, save_logits }, &tokens, &rows, seconds)
}

// The 640-token reference prompt covers an odd compressor carry, a window
// wrap, a source page boundary and a full KV unit during the default run.
const MAP_LENGTHS: [usize; 4] = [65, 119, 247, 505];
pub(super) struct MapCheck {
    pub prompts: Vec<Vec<u32>>,
    pub image: Option<cuteafd_loader_io::V41ImageSpan>,
    pub rows: usize,
    pub output: Option<PathBuf>,
}

impl MapCheck {
    fn new(args: &GoldenArgs, tokens: &[u32]) -> Result<Self> {
        let serve = &args.serve;
        ensure!(serve.dspark && serve.draft_length.effective(cuteafd_core::MAX_DSPARK_PROPOSALS) > 0
            && serve.expert_swap_boundary.is_online(), "--map-lossless needs active --dspark and --expert-swap-boundary on");
        ensure!((1..=2).contains(&serve.rtx_gpus) && serve.resolved_decode_lanes() == 1 && (1..=8).contains(&serve.peers.len()),
            "--map-lossless needs 1 or 2 RTX, 1 decode lane and Spark peers");
        ensure!(serve.concurrency as usize >= 3 * MAP_LENGTHS.len(),
            "--map-lossless needs --concurrency of at least {} for three copies per prompt", 3 * MAP_LENGTHS.len());
        ensure!(serve.resolved_decode_rows() as usize > MAP_LENGTHS.len(), "--decode-rows leaves no room for grouped drafts");
        ensure!(args.map_rows > 1, "--map-rows must be at least 2");
        let mut prompts = Vec::new();
        for (i, len) in MAP_LENGTHS.into_iter().enumerate() {
            let start = i * 45;
            prompts.push(tokens.get(start..start + len).context("--map-lossless needs 640 golden tokens")?.to_vec());
        }
        let image = if let Some(path) = &args.map_image {
            use cuteafd_loader_io::{V41Image, V41VisionPrompt, V41_IMAGE_TOKEN_ID};
            ensure!(cuteafd_api::openai::vision_input_enabled(), "--map-image requires vision");
            let image = V41Image::decode(&std::fs::read(path).with_context(|| format!("reading {}", path.display()))?)?;
            prompts[0].insert(1, V41_IMAGE_TOKEN_ID);
            let mut expanded = V41VisionPrompt::expand(&prompts[0], vec![image], 1 << 20)?;
            prompts[0] = expanded.tokens;
            Some(expanded.images.pop().context("missing expanded map image")?)
        } else { None };
        let check = Self { prompts, image, rows: args.map_rows, output: args.output.clone() };
        // Avoid mounting a checkpoint for a request that cannot fit even
        // before admission resolves the actual context of an automatic plan.
        check.check_context(if serve.max_context_tokens == 0 { 1 << 20 } else { serve.max_context_tokens as usize })?;
        Ok(check)
    }

    pub fn check_context(&self, context: usize) -> Result<()> {
        ensure!(self.prompts.iter().all(|p| p.len().checked_add(self.rows).is_some_and(|end| end <= context)),
            "--map-lossless needs room for every prompt and {} decode rows in the served context of {context}", self.rows);
        Ok(())
    }
}

/// The outputs `report` writes and where the reference lives.
struct Report {
    golden: PathBuf,
    score_path: String,
    save_logits: Option<PathBuf>,
}

/// A private scratch directory for the probe's row dump (the dump leaf must not exist).
fn tempdir() -> Result<PathBuf> {
    let base = std::env::temp_dir().join(format!("cuteafd-v41-golden-{}", std::process::id()));
    ensure!(!base.exists(), "{} already exists", base.display());
    std::fs::create_dir_all(&base)?;
    Ok(base)
}

/// Start the serving worker, submit one scoring request and collect its rows.
fn score(serve: crate::cli::NativeServeArgs, spec: ProbeSpec, dump: &std::path::Path) -> Result<Rows> {
    let probe = Probe::new(spec);
    let (queue, worker) = super::v41_native_serve::start_worker(serve)?;
    let result = (|| -> Result<()> {
        let (events, mut receive) = tokio::sync::mpsc::unbounded_channel();
        let request = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(),
            prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(), prompt: String::new(),
            constraint: None,
            images: Vec::new(),
            media: Vec::new(),
            audio: Vec::new(),
            max_tokens: 1,
            sampling: cuteafd_core::TargetSamplingParams::greedy(),
            stop_token_ids: Vec::new(),
            events,
            probe: Some(Arc::clone(&probe)),
            usage: None,
        };
        queue.blocking_send(request).map_err(|_| anyhow::anyhow!("V4.1 worker stopped before scoring"))?;
        let mut finished = false;
        while let Some(event) = receive.blocking_recv() {
            match event {
                Ok(InferenceChunk::Finish { .. }) => finished = true,
                Ok(_) => {}
                Err(failure) => anyhow::bail!("scoring request failed: {failure}"),
            }
        }
        ensure!(finished, "scoring request ended without finishing");
        Ok(())
    })();
    drop(queue);
    let joined = worker.join();
    result?;
    joined?;
    let record = probe.record();
    ensure!(record.error.is_none(), "probe error: {}", record.error.unwrap_or_default());
    ensure!(record.engine.as_deref() == Some("deepseek_v41") && record.cold && record.no_speculation
        && record.cached_tokens == 0, "the worker did not honour the cold, speculation-free scoring probe");
    let mut rows = read_dump(&dump.join("rows"))?;
    let mut recorded: Vec<_> = record.rows.iter().map(|row| (row.position, row.hash.clone())).collect();
    recorded.sort();
    ensure!(recorded.iter().map(|r| r.0).eq(rows.positions.iter().copied()), "probe rows and row dump differ");
    rows.hashes = recorded.into_iter().map(|r| r.1).collect();
    Ok(rows)
}

/// The probe's row dump stores log-softmax F32 rows; read them back in position order.
fn read_dump(directory: &std::path::Path) -> Result<Rows> {
    let manifest = std::fs::read_to_string(directory.join("manifest.jsonl"))?;
    let mut entries: Vec<(usize, PathBuf)> = Vec::new();
    for line in manifest.lines() {
        let row: serde_json::Value = serde_json::from_str(line)?;
        ensure!(row["vocab_size"].as_u64() == Some(VOCAB as u64), "dumped row vocabulary differs");
        entries.push((row["position"].as_u64().context("row position")? as usize,
            directory.join(row["file"].as_str().context("row file")?)));
    }
    entries.sort_by_key(|(position, _)| *position);
    let mut rows = Rows { positions: Vec::with_capacity(entries.len()), logits: Vec::with_capacity(entries.len() * VOCAB),
        hashes: Vec::new() };
    for (position, path) in entries {
        let bytes = std::fs::read(&path)?;
        let header = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
        let data = &bytes[8 + header..];
        ensure!(data.len() == VOCAB * 4, "dumped row {position} extent differs");
        rows.positions.push(position);
        rows.logits.extend(data.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())));
    }
    Ok(rows)
}

fn report(args: &Report, tokens: &[u32], rows: &Rows, seconds: f64) -> Result<()> {
    let digest = cuteafd_api::openai::probe::fnv1a(rows.hashes.concat().as_bytes());
    let argmax = |row: &[f32]| row.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
    // Rows are log-probabilities, so the NLL is the negated entry of the next token.
    let (mut nll, mut next_ok) = (0f64, 0usize);
    for (row, &position) in rows.logits.chunks_exact(VOCAB).zip(&rows.positions) {
        let next = tokens[position] as usize;
        nll -= f64::from(row[next]);
        next_ok += usize::from(argmax(row) == next);
    }
    let n = rows.positions.len();
    println!("v41 golden: {} rows scored ({} path) in {seconds:.1} s | mean NLL engine {:.4} | next-token accuracy {:.1}% \
        | logits digest {digest:016x}", n, args.score_path, nll / n as f64, 100.0 * next_ok as f64 / n as f64);
    let reference = args.golden.join("logits.bin");
    if reference.is_file() {
        let golden = crate::shared::golden_scores::read_reference_logits(&reference, VOCAB)?;
        // golden.py writes the row predicting token t at index t - 1.
        let mut golden_nll = 0f64;
        for (ours, &position) in rows.logits.chunks_exact(VOCAB).zip(&rows.positions) {
            let theirs = golden.get((position - 1) * VOCAB..position * VOCAB).context("golden logits are short")?;
            let top = theirs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = top + theirs.iter().map(|&x| (x as f64 - top).exp()).sum::<f64>().ln();
            golden_nll += lse - theirs[tokens[position] as usize] as f64;
        }
        println!("v41 golden vs reference (context-only, {n} rows): NLL sanity bound engine {:.4} reference {:.4} \
            delta {:+.4} (not a verdict)\n{}", nll / n as f64, golden_nll / n as f64,
            (nll - golden_nll) / n as f64, crate::shared::golden_scores::CONTEXT_ONLY_NOTE);
    }
    if let Some(path) = &args.save_logits {
        std::fs::write(path, rows.logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    }
    Ok(())
}

#[path = "v41_golden/resume.rs"]
mod resume;

#[cfg(test)]
mod tests {
    use super::{resume_url, GoldenArgs, MapCheck, MAP_LENGTHS};
    use clap::Parser;

    fn parse(extra: &[&str]) -> Result<GoldenArgs, clap::Error> {
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "v41-golden", "--snapshot", "/m", "--native-lib",
            "/lib.so", "--peers", "127.0.0.1:9,127.0.0.1:10", "--golden", "/g"].into_iter().chain(extra.iter().copied()))?;
        let crate::cli::Commands::V41Golden(args) = cli.command else { panic!("v41-golden") };
        Ok(args)
    }

    #[test]
    fn a_smoke_url_in_the_environment_is_for_resume_only() {
        const URL: &str = "http://127.0.0.1:1";
        let map = ["--map-lossless", "--dspark", "--expert-swap-boundary", "on"];
        // The environment of a process of its own: the other tests run beside this one.
        if std::env::var("CUTEAFD_SMOKE_URL").as_deref() != Ok(URL) {
            let name = format!("{}::a_smoke_url_in_the_environment_is_for_resume_only", module_path!().split_once("::").unwrap().1);
            let run = std::process::Command::new(std::env::current_exe().unwrap()).args(["--exact", &name]).env("CUTEAFD_SMOKE_URL", URL).output().unwrap();
            let said = String::from_utf8_lossy(&run.stdout);
            assert!(run.status.success() && said.contains("1 passed"), "{said}{}", String::from_utf8_lossy(&run.stderr));
            return;
        }
        assert!(parse(&map).expect("--map-lossless beside CUTEAFD_SMOKE_URL").map_lossless);
        let refused = parse(&[&map[..], &["--resume-url", "http://other"]].concat()).unwrap_err();
        assert_eq!(refused.kind(), clap::error::ErrorKind::ArgumentConflict);
        let url = |extra: &[&str]| resume_url(parse(&[&["--resume-at", "128"], extra].concat()).unwrap().resume_url).unwrap();
        assert_eq!((url(&[]).as_deref(), url(&["--resume-url", "http://other"]).as_deref()), (Some(URL), Some("http://other")));
    }

    #[test]
    fn map_lossless_expands_only_the_image_member_before_admission() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../assets/brand/cuteafd-logo.png");
        assert!(parse(&["--map-image", path]).is_err());
        let flags = ["--map-lossless", "--dspark", "--expert-swap-boundary", "on", "--map-image", path];
        let tokens = crate::shared::golden_identity::some_tokens(640);
        let mut args = parse(&flags).unwrap();
        let check = MapCheck::new(&args, &tokens).unwrap();
        let span = check.image.unwrap();
        let end = span.start + span.image.grid().tokens();
        assert_eq!(span.start, 1);
        assert!(check.prompts[0][1..end].iter().all(|&id| id == cuteafd_loader_io::V41_IMAGE_TOKEN_ID));
        assert_eq!(check.prompts[0][end..], tokens[1..MAP_LENGTHS[0]]);
        assert_eq!(check.prompts[1], tokens[45..45 + MAP_LENGTHS[1]]);
        args.map_image = Some(args.golden.join("missing-image.png"));
        assert!(MapCheck::new(&args, &tokens).is_err());
    }

    #[test]
    fn map_lossless_requires_an_online_drafter_and_space_for_the_comparison() {
        let tokens = crate::shared::golden_identity::some_tokens(640);
        let flags = ["--map-lossless", "--dspark", "--expert-swap-boundary", "on"];
        let args = parse(&flags).unwrap();
        let check = MapCheck::new(&args, &tokens).unwrap();
        assert_eq!(check.rows, 64);
        assert_eq!(check.prompts.iter().map(Vec::len).collect::<Vec<_>>(), MAP_LENGTHS);
        assert_eq!(check.prompts.last().unwrap(), &tokens[135..]);
        assert!(check.check_context(569).is_ok());
        assert!(check.check_context(568).is_err());
        assert!(MapCheck::new(&args, &tokens[..639]).is_err());
        assert!(parse(&["--map-rows", "5"]).is_err());
        for pair in [["--resume-at", "128"], ["--score-path", "decode"], ["--save-logits", "/scores"]] {
            assert!(parse(&[&flags[..], &pair].concat()).is_err(), "{pair:?}");
        }
        for pair in [["--concurrency", "11"], ["--map-rows", "1"], ["--decode-rows", "4"], ["--max-context-tokens", "568"],
            ["--decode-lanes", "2"]] {
            let args = parse(&[&flags[..], &pair].concat()).unwrap();
            assert!(MapCheck::new(&args, &tokens).is_err(), "{pair:?}");
        }
        for flags in [&["--map-lossless", "--expert-swap-boundary", "on"][..],
            &["--map-lossless", "--dspark", "--expert-swap-boundary", "static"]] {
            assert!(MapCheck::new(&parse(flags).unwrap(), &tokens).is_err());
        }
        let two_cards = ["--rtx-gpus", "2", "--decode-lanes", "1", "--concurrency", "16", "--decode-rows", "128", "--prefill-batch-tokens", "2752",
            "--prefill-waves", "3", "--pool-tokens", "2097152", "--kv-max-tokens", "2097152", "--rtx-expert-layers", "0", "--vision", "off"];
        assert!(MapCheck::new(&parse(&[&flags[..], &two_cards].concat()).unwrap(), &tokens).is_ok());
        let args = parse(&[&flags[..], &["--map-rows", "18", "--draft-length", "3"]].concat()).unwrap();
        assert_eq!(MapCheck::new(&args, &tokens).unwrap().rows, 18);
    }

    #[test]
    fn golden_takes_the_serving_options_and_defaults_to_the_prefill_path() {
        let cli = crate::cli::Cli::try_parse_from(["cuteafd", "v41-golden", "--snapshot", "/m",
            "--native-lib", "/lib.so", "--peers", "127.0.0.1:9,127.0.0.1:10,127.0.0.1:11,127.0.0.1:12",
            "--golden", "/g", "--score-from", "17", "--dspark"]).unwrap();
        let crate::cli::Commands::V41Golden(args) = cli.command else { panic!("v41-golden") };
        assert_eq!((args.score_from, args.score_path.as_str(), args.serve.peers.len()), (17, "prefill", 4));
        assert!(args.serve.dspark);
        assert!(crate::cli::Cli::try_parse_from(["cuteafd", "v41-golden", "--snapshot", "/m",
            "--native-lib", "/lib.so", "--golden", "/g", "--score-path", "other"]).is_err());
    }
}
