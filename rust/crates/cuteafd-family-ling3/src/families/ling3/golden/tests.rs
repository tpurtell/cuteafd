use super::*;
use clap::Parser as _;

#[derive(clap::Parser)]
struct Cmd {
    #[command(flatten)]
    args: GoldenArgs,
}

const LAUNCH: [&str; 9] = ["ling3-golden", "--snapshot", "/s", "--native-lib", "/n.so", "--golden", "/g", "--peers",
    "192.0.2.1:19441,192.0.2.2:19441,192.0.2.3:19441,192.0.2.4:19441"];

fn parse(flags: &[&str]) -> Result<GoldenArgs, clap::Error> {
    Cmd::try_parse_from(LAUNCH.iter().chain(flags)).map(|cmd| cmd.args)
}

#[test]
fn weight_prefetch_needs_an_explicit_identity_run() -> Result<()> {
    assert!(identity_prefetch(&parse(&["--identity"])?)?.is_none());
    assert!(identity_prefetch(&parse(&["--nll", "--l2-prefetch", "00"])?)?.is_none());
    for value in ["auto", "32"] {
        assert!(identity_prefetch(&parse(&["--nll", "--l2-prefetch", value])?).is_err());
        assert!(identity_prefetch(&parse(&["--identity", "--l2-prefetch", value])?)?.is_some());
    }
    for value in ["32MiB", "bad", "17592186044416"] {
        assert!(identity_prefetch(&parse(&["--identity", "--l2-prefetch", value])?).is_err());
    }
    Ok(())
}

/// Tokens only: choosing rows reads no reference logits.
fn window(id: &str, tokens: usize, score_from: usize) -> Window {
    let tokens = (0..tokens as u32).map(|i| i * 7 + id.len() as u32).collect::<Vec<_>>();
    Window { id: id.into(), block: "A".into(), bucket: "short".into(), roles: vec!["gen".into(); tokens.len()], tokens,
        score_from, top_k: 0, positions: vec![], media: vec![] }
}

fn reference(windows: Vec<Window>) -> Reference {
    serde_json::from_value(serde_json::json!({"name": "ling", "models": [], "vocab": 157_184, "windows": windows,
        "expect": {"top1_min": 0.9, "kl_max": 0.06}})).unwrap()
}

fn selected(flags: &[&str], windows: Vec<Window>) -> Result<Selected> {
    let args = parse(flags)?;
    let resolved = super::super::options::resolve(&args.serve.engine, &super::super::options::tests::config(), 4)?;
    let mut prefix = args.serve.engine.prefix.clone();
    prefix.resolve_entries(resolved.concurrency);
    select(&args, &resolved, &prefix, reference(windows))
}

fn windows() -> Vec<Window> {
    [("short", 600), ("a", 1900), ("bb", 2000), ("ccc", 1300), ("dddd", 1400), ("eeeee", 1500)]
        .map(|(id, tokens)| window(id, tokens, tokens - 64)).to_vec()
}


#[test]
fn rows_come_from_windows_long_enough_for_every_check() -> Result<()> {
    let one = selected(&["--identity", "--resume-at", "1000,1024"], windows())?;
    assert_eq!(one.windows.len(), 0);
    let cases = one.cases.context("identity cases")?;
    // 1,024 restored rows, two pages of continuation and one token of shift per case.
    assert_eq!(cases.prompts.iter().map(Vec::len).collect::<Vec<_>>(), [1156; 4]);
    assert_eq!(cases.prompts[0][..8], windows()[1].tokens[..8], "the 600-token window is skipped");
    assert_eq!(cases.tiers, [Tier::Device, Tier::Host]);
    assert_eq!((cases.waves, cases.decode_rows), (3, 64));
    // The prefix cache may be off, except for a restore.
    assert!(selected(&["--identity", "--prefix-cache-entries", "0"], windows()).is_ok());
    for (flags, reason) in [(&["--resume-at", "1000", "--prefix-cache-entries", "0"][..], "needs the prefix cache"),
        (&[], "needs --identity"), (&["--identity", "--max-sequences", "2"], "--max-sequences 2"),
        (&["--identity", "--decode-graphs", "false"], "graph decode"), (&["--identity", "--prompt-rows", "1800"], "windows of 1864"),
        (&["--identity", "--prompt-rows", "18446744073709551615"], "--prompt-rows overflows"),
        (&["--resume-at", "18446744073709551615"], "--resume-at overflows"),
        (&["--nll", "--window", "z"], "no window \"z\""), (&["--identity", "--baseline", "/missing.json"], "/missing.json")] {
        let error = format!("{:#}", selected(flags, windows()).err().with_context(|| format!("{flags:?} must refuse"))?);
        assert!(error.contains(reason), "{flags:?}: {error}");
    }
    Ok(())
}

#[test]
fn each_mode_asks_only_for_what_it_runs() -> Result<()> {
    // Scoring runs one sequence, at any window length.
    let nll = selected(&["--nll", "--window", "bb,short", "--max-sequences", "1", "--decode-graphs", "false",
        "--prefix-cache-entries", "0"], windows())?;
    assert!(nll.cases.is_none());
    assert_eq!(nll.windows.iter().map(|w| w.id.as_str()).collect::<Vec<_>>(), ["bb", "short"]);
    // A restore reads one prompt in three slots, whatever --identity would prefill.
    let one = [window("only", 700, 600)].to_vec();
    let restore = selected(&["--resume-at", "500", "--max-sequences", "3", "--host-cache-bytes", "0"], one.clone())?
        .cases.context("restore cases")?;
    assert_eq!((restore.prompts.len(), restore.prompts[0].len(), restore.tiers.as_slice()), (1, 630, &[Tier::Device][..]));
    for (flags, reason) in [(&["--resume-at", "500", "--max-sequences", "2"][..], "use 3 sequence slots"),
        (&["--resume-at", "500", "--identity"], "0 windows of 1064")] {
        let error = format!("{:#}", selected(flags, one.clone()).err().with_context(|| format!("{flags:?} must refuse"))?);
        assert!(error.contains(reason), "{flags:?}: {error}");
    }
    Ok(())
}

/// Serves one known text: the logits after its first `n` tokens are `row(n)`.
struct Text<'t> { tokens: &'t [u32], row: &'t dyn Fn(usize) -> Vec<f32>, steps: Vec<usize> }

impl Text<'_> {
    fn rows(&self, s: &mut usize, tokens: &[u32], rows: usize) -> Result<Rows> {
        ensure!(self.tokens[*s..].starts_with(tokens), "tokens after {s} are not the text's");
        *s += tokens.len();
        Ok((*s + 1 - rows..=*s).map(self.row).collect())
    }
}

impl Runner for Text<'_> {
    type Sequence = usize;
    fn open(&mut self, _: usize, _: usize) -> Result<usize> { Ok(0) }
    fn prefill(&mut self, s: &mut usize, tokens: &[u32], _: usize, rows: usize) -> Result<Rows> { self.rows(s, tokens, rows) }
    fn step(&mut self, s: &mut [(&mut usize, &[u32])], _: Route) -> Result<Rows> {
        let (s, tokens) = &mut s[0];
        self.steps.push(tokens.len());
        self.rows(s, tokens, tokens.len())
    }
    fn replayed(&self) -> u64 { unreachable!() }
    fn state(&mut self, _: &usize) -> Result<Vec<Part>> { unreachable!() }
    fn retain_on(&mut self, _: Tier) -> Result<()> { unreachable!() }
    fn retain(&mut self, _: &usize, _: &[u32], _: &[f32]) -> Result<()> { unreachable!() }
    fn restore(&mut self, _: usize, _: &[u32], _: usize) -> Result<(usize, usize, Option<Vec<f32>>)> { unreachable!() }
    fn close(&mut self, _: usize) -> Result<()> { Ok(()) }
}

/// Both paths return the row that follows the tokens before each scored one, from the first on.
#[test]
fn both_paths_score_the_row_before_each_position() -> Result<()> {
    let tokens = (0..300).collect::<Vec<u32>>();
    for (score_from, len, steps) in [(280, 300, &[8, 8, 4][..]), (1, 40, &[8, 8, 8, 8, 7])] {
        let mut text = Text { tokens: &tokens[..len], row: &|n| vec![n as f32], steps: vec![] };
        let expected = (score_from..len).map(|pos| vec![pos as f32]).collect::<Rows>();
        for decode in [false, true] {
            assert_eq!(scored_rows(&mut text, &tokens[..len], score_from, 3, decode)?, expected, "decode={decode}");
        }
        assert_eq!(text.steps.iter().sum::<usize>(), len - score_from);
        assert_eq!(text.steps, steps);
    }
    Ok(())
}

/// The published reference scored against its own recorded distributions: a perfect verdict, and
/// a clear miss once every row is taken one token late.
#[test]
#[ignore = "requires the published Ling fidelity dataset in ~/.cache/cuteafd/fidelity"]
fn installed_ling_reference_scores_its_own_rows_as_perfect() -> Result<()> {
    let root = std::path::PathBuf::from(std::env::var("HOME")?).join(".cache/cuteafd/fidelity/wrldsuksgo2mars--cuteafd-fidelity")
        .join(fidelity_dataset::LING3_REVISION).join(fidelity_dataset::LING3_CONFIG);
    let vocab = 157_184;
    let reference = load_published_reference(&root, vocab, fidelity_dataset::LING3_CONFIG,
        fidelity_dataset::LING3_MANIFEST_SHA256, "Ling")?;
    let mut window = reference.windows.iter().min_by_key(|w| w.tokens.len()).context("a reference window")?.clone();
    // Enough rows for a verdict, few enough to hold as full logits.
    window.tokens.truncate(window.score_from + 64);
    window.roles.truncate(window.tokens.len());
    window.positions.retain(|p| p.pos < window.tokens.len());
    assert_eq!(window.positions.len(), 64);
    for late in [0, 1] {
        let row = |n: usize| {
            let at = window.positions.iter().find(|p| p.pos == (n + late).min(window.tokens.len() - 1)).expect("a scored row");
            let tail = at.tail_lp - ((vocab - at.top.len()) as f64).ln();
            let mut row = vec![tail as f32; vocab];
            for top in &at.top { row[top.id as usize] = top.lp as f32; }
            row
        };
        let mut text = Text { tokens: &window.tokens, row: &row, steps: vec![] };
        for decode in [false, true] {
            let fidelity = score(&mut text, std::slice::from_ref(&window), vocab, 3, decode)?;
            assert_eq!(fidelity.positions, 64);
            if late == 0 { assert!(fidelity.top1 == 1.0 && fidelity.kl < 1e-4, "{} {}", fidelity.top1, fidelity.kl); }
            else { assert!(fidelity.top1 < 0.5 && fidelity.kl > 1.0, "{} {}", fidelity.top1, fidelity.kl); }
        }
    }
    Ok(())
}

#[test]
fn the_run_fails_on_gated_checks_and_verdicts_only() {
    let check = |gated, pass| identity::Check { name: "cut at row 903".into(), pass, gated, detail: String::new(), waits_for: None, skipped: false };
    let report = |checks| { let mut report = Report::new("ling3-golden"); report.checks = checks; report };
    let verdict = |pass: bool| serde_json::json!({"run": {"path_shape": "decode-shaped"}, "verdict": {"pass": pass, "reasons": ["KL"]}});
    assert!(outcome(&report(vec![check(true, true), check(false, false)]), &[verdict(true)]).is_ok());
    assert!(outcome(&report(vec![check(true, false)]), &[]).unwrap_err().to_string().contains("cut at row 903"));
    assert!(outcome(&report(vec![check(true, true)]), &[verdict(true), verdict(false)]).unwrap_err().to_string()
        .contains("decode-shaped"));
}

#[test]
fn the_last_page_counts_committed_rows_only() {
    assert_eq!([page_rows(1000, 0), page_rows(1000, 15), page_rows(1024, 15), page_rows(1, 0)], [64, 40, 64, 1]);
}

/// Run alone with the installed coordinator kit and live Spark peers. Supply
/// ling3-golden arguments (without argv[0]) as a JSON string array. This is a
/// byte identity diagnostic, independent of the generated-row fidelity gate.
#[test]
#[ignore = "requires SM120, Spark workers, a Ling checkpoint and CUTEAFD_LING3_PACKED_ARGS"]
fn native_packed_text_matches_singleton_heads_and_cache() -> Result<()> {
    use crate::shared::qwen::scheduler::PrefillSeq;
    use cuteafd_loader_ling3::families::ling3::workspace::PrefillMembers;

    cuteafd_bench::context::set_family("ling3");
    let flags: Vec<String> = serde_json::from_str(&std::env::var("CUTEAFD_LING3_PACKED_ARGS")?)?;
    let args = Cmd::try_parse_from(std::iter::once(String::from("ling3-golden")).chain(flags))?.args;
    ensure!(!args.check_headers, "native packed text requires hardware execution");
    let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(&args.serve.snapshot, cuteafd_loader_ling3::FAMILIES)?;
    let cfg = Ling3Config::from_hf(&input.checkpoint().config)?;
    let (mut resolved, prefix) = serve::checked(&args.serve, &input, &cfg)?;
    ensure!(resolved.mtp == 0 && !resolved.record.is_bms() && resolved.concurrency >= 2 && resolved.context >= 65,
        "packed text needs two slots, 65 tokens of context and no NextN or BMS");
    assert_eq!(resolved.prefill_members, PrefillMembers::default());
    resolved.prefill_members = PrefillMembers::qualification(2);
    let reference = load_published_reference(&args.golden, cfg.vocab, fidelity_dataset::LING3_CONFIG,
        fidelity_dataset::LING3_MANIFEST_SHA256, "Ling")?;
    let mut windows = reference.windows.iter().filter(|w| w.media.is_empty() && w.tokens.len() >= 65);
    let x = &windows.next().context("first Ling text window")?.tokens[..65];
    let y = &windows.find(|w| w.tokens[..61] != x[..61]).context("distinct Ling text window")?.tokens[..61];
    let request = startup::Request { args: &args.serve, input: &input, cfg: &cfg, resolved, prefix };
    startup::with_runtime(request, None, |runtime| {
        let adapter = runtime.adapter;
        let mut mounted = Mounted::new(adapter, runtime.prefix, runtime.resolved.concurrency)?;
        (runtime.check_usage)()?;
        let limits = adapter.checked_packed_limits()?.context("packed prefill unavailable")?;
        ensure!(limits.rows >= 63, "packed unit must hold 63 rows");

        // Keep the singleton cuts identical. Member zero crosses a page
        // boundary while member one starts cold in the other KDA slot.
        let mut expected = Vec::new();
        for (slot, tokens, start) in [(0, x, 63), (1, y, 0)] {
            let mut p = mounted.open(slot, tokens.len())?;
            if start > 0 { mounted.prefill(&mut p, &tokens[..start], 1, 0)?; }
            let head = mounted.prefill(&mut p, &tokens[start..], 1, 1)?;
            expected.push((head, mounted.state(&p)?));
            mounted.close(p)?;
        }

        let mut a = mounted.open(1, x.len())?;
        let mut b = mounted.open(0, y.len())?;
        mounted.prefill(&mut a, &x[..63], 1, 0)?;
        let (mut da, mut db) = (scheduler::LingDraft::default(), scheduler::LingDraft::default());
        let mut heads = Vec::new();
        let results = adapter.prefill_packed(&mut [
            PrefillSeq { placement: &mut a, tokens: &x[63..], start: 63, next: None, draft: &mut da, neural: false },
            PrefillSeq { placement: &mut b, tokens: y, start: 0, next: None, draft: &mut db, neural: false },
        ], mounted.cache()?.0.pool(), &mut |i, logits| {
            ensure!(i == heads.len() && logits.rows == 1, "unexpected packed head {i}");
            heads.push(logits.to_host(adapter.library())?);
            Ok(Ok(()))
        })?;
        ensure!(results.len() == 2 && heads.len() == 2, "missing packed outputs");
        for result in results { result?; }
        assert_eq!((a.len, b.len), (x.len(), y.len()));
        for (i, p) in [a, b].into_iter().enumerate() {
            let (head, state) = &expected[i];
            let differences = identity::row_differences(&heads[i..=i], head);
            ensure!(differences.is_empty(), "member {i} {differences:?}");
            let actual = mounted.state(&p)?;
            ensure!(actual.len() == state.len(), "member {i} state extent changed");
            for (part, want) in actual.iter().zip(state) {
                ensure!(part == want, "member {i} differs at {}", want.name);
            }
            mounted.close(p)?;
        }
        Ok(())
    })
}

#[cfg(test)]
fn bms_restore(mut args: GoldenArgs, record: cuteafd_core::MlaKvLayout) -> Result<GoldenArgs> {
    let engine = &mut args.serve.engine;
    ensure!(record.is_bms() && engine.mtp == 0 && engine.prefix.host_cache_bytes.enabled(),
        "Ling BMS restore requires BMS, NextN off and the host tier");
    ensure!(!args.check_headers && !args.identity && !args.nll && args.resume_at.is_empty(),
        "Ling BMS restore runs only its fixed restore cases");
    engine.kv_cache = record;
    engine.bms_restore = Some(BmsRestore(()));
    // Both sides of a seal, plus a mixed snapshot whose 100-row prefill
    // continuation reaches row 184 and seals again during single-row decode.
    args.resume_at = vec![63, 64, 65, 84];
    // The serving minimum skips the first cut. For a mark family this
    // minimum also bounds the host tier's retention threshold.
    engine.prefix.prefix_cache_min_tokens = args.resume_at[0];
    Ok(args)
}

#[test]
fn restore_selection_requires_cacheable_cuts() -> Result<()> {
    let err = selected(&["--resume-at", "65,63", "--prefix-cache-min-tokens", "64"], windows())
        .err().context("short cut passed preflight")?;
    assert!(err.to_string().contains("--resume-at 63 is below the prefix cache minimum"), "{err}");
    for mode in ["i4m", "i4m:i8"] {
        let args = bms_restore(parse(&[])?, cuteafd_ffi::ling3::parse_kv_mode(mode)?)?;
        let engine = &args.serve.engine;
        let resolved = super::super::options::resolve(engine, &super::super::options::tests::config(), 4)?;
        let mut prefix = engine.prefix.clone();
        prefix.resolve_entries(resolved.concurrency);
        let cases = select(&args, &resolved, &prefix, reference(windows()))?.cases.context("restore cases")?;
        assert_eq!(cases.resume_at, [63, 64, 65, 84]);
        assert_eq!(cases.tiers, [Tier::Device, Tier::Host]);
    }
    Ok(())
}

#[test]
fn bms_restore_permission_is_private_and_page_bounded() -> Result<()> {
    use super::super::{execution, options};
    let cfg = options::tests::config();
    for mode in ["i4m", "i4m:i8"] {
        assert!(parse(&["--mla-kv-cache", mode]).is_err());
        let record = cuteafd_ffi::ling3::parse_kv_mode(mode)?;
        let args = bms_restore(parse(&[])?, record)?;
        let mut resolved = options::resolve(&args.serve.engine, &cfg, 4)?;
        execution::check_launch(&resolved)?;
        scheduler::Shape::new(&resolved, 0)?;
        resolved.bms_restore = None;
        assert!(execution::check_launch(&resolved).is_err());
        assert!(scheduler::Shape::new(&resolved, 0).is_err());
        let wide = bms_restore(parse(&["--decode-rows", "128"])?, record)?;
        assert!(options::resolve(&wide.serve.engine, &cfg, 4).is_err());
        for flags in [&["--check-headers"][..], &["--host-cache-bytes", "0"], &["--mtp", "1"],
            &["--identity"], &["--nll"], &["--resume-at", "42"]] {
            assert!(bms_restore(parse(flags)?, record).is_err());
        }
    }
    Ok(())
}

// Run one mode per isolated process. CUTEAFD_LING_BMS_ARGS is a JSON
// array of ling3-golden launch arguments, including --golden (the pinned
// text manifest), --snapshot and --native-lib. The test owns the mode and cuts.
fn installed_bms_restore(record: cuteafd_core::MlaKvLayout) -> Result<()> {
    let flags: Vec<String> = serde_json::from_str(&std::env::var("CUTEAFD_LING_BMS_ARGS")?)?;
    let cmd = Cmd::try_parse_from(std::iter::once("ling3-golden".to_owned()).chain(flags))?;
    run(&bms_restore(cmd.args, record)?)
}

#[test]
#[ignore = "needs CUDA, Ling programs, checkpoint and CUTEAFD_LING_BMS_ARGS"]
fn installed_i4m_restore() -> Result<()> {
    installed_bms_restore(cuteafd_core::MlaKvLayout::I4m)
}

#[test]
#[ignore = "needs CUDA, Ling programs, checkpoint and CUTEAFD_LING_BMS_ARGS"]
fn installed_i4m_i8_restore() -> Result<()> {
    installed_bms_restore(cuteafd_core::MlaKvLayout::I4mRopeI8)
}
