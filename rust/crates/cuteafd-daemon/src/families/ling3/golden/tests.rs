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
fn the_family_command_reaches_the_golden_with_serve_options() -> Result<()> {
    let argv = crate::commands::family::resolve(crate::commands::family::Kind::Golden, crate::commands::family::FamilyArgs {
        family: Some("ling3".into()), args: LAUNCH[1..].iter().chain(&["--identity", "--resume-at", "1000,1024", "--nll",
            "--window", "d00,e00", "--kda-state", "bf16"]).map(|arg| (*arg).to_owned()).collect() })?
        .context("Ling golden dispatch")?.argv;
    assert_eq!(argv[1], "ling3-golden");
    let args = Cmd::try_parse_from(&argv[1..])?.args;
    assert!(args.identity && args.nll && !args.check_headers);
    assert_eq!((args.resume_at.as_slice(), args.window.len(), args.serve.peers.len()), (&[1000, 1024][..], 2, 4));
    assert!(parse(&["--window", "d00"]).is_err(), "windows are scored by --nll");
    assert!(parse(&["--baseline", "/b.json"]).is_err(), "a baseline compares --identity's rows");
    Ok(())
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
    let check = |gated, pass| identity::Check { name: "cut at row 903".into(), pass, gated, detail: String::new() };
    let report = |checks| Report { checks, outputs: Default::default() };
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
