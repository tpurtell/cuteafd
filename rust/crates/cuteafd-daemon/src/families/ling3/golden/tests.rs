use super::*;
use clap::Parser as _;
use cuteafd_bench::reference::CompactPosition;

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

/// A window of `tokens` distinct ids whose reference is certain of every next token.
fn window(id: &str, tokens: usize, score_from: usize) -> Window {
    let tokens = (0..tokens as u32).map(|i| (i * 7 + id.len() as u32) % VOCAB as u32).collect::<Vec<_>>();
    let positions = (score_from..tokens.len()).map(|pos| CompactPosition { pos, next: tokens[pos], next_lp: 0.0,
        top: vec![cuteafd_bench::reference::Top { id: tokens[pos], lp: 0.0 }], tail_lp: f64::NEG_INFINITY }).collect();
    Window { id: id.into(), block: "A".into(), bucket: "short".into(), roles: vec!["gen".into(); tokens.len()], tokens,
        score_from, top_k: 1, positions, media: vec![] }
}

const VOCAB: usize = 512;

fn reference(windows: Vec<Window>) -> Reference {
    let empty = serde_json::json!({"name": "ling", "models": [], "vocab": VOCAB, "expect": {"top1_min": 0.9, "kl_max": 0.06}});
    // A certain row's tail is minus infinity, which JSON cannot carry.
    Reference { windows, ..serde_json::from_value(empty).unwrap() }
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
    // 1,024 restored rows, two pages of continuation and one token of shift per case.
    assert_eq!(one.cases.prompts.iter().map(Vec::len).collect::<Vec<_>>(), [1156; 4]);
    assert_eq!(one.cases.prompts[0][..8], windows()[1].tokens[..8], "the 600-token window is skipped");
    assert_eq!(one.cases.tiers, [Tier::Device, Tier::Host]);
    assert_eq!((one.cases.waves, one.cases.decode_rows, one.windows.len()), (3, 64, 0));
    let device = selected(&["--resume-at", "1000", "--host-cache-bytes", "0"], windows())?;
    assert_eq!(device.cases.tiers, [Tier::Device]);
    assert_eq!(selected(&["--nll", "--window", "bb,a"], windows())?.windows.iter().map(|w| w.id.as_str()).collect::<Vec<_>>(),
        ["bb", "a"]);
    // The prefix cache may be off, except for a restore.
    assert!(selected(&["--identity", "--prefix-cache-entries", "0"], windows()).is_ok());
    for (flags, reason) in [(&["--resume-at", "1000", "--prefix-cache-entries", "0"][..], "needs the prefix cache"),
        (&[], "needs --identity"), (&["--identity", "--max-sequences", "2"], "--max-sequences 2"),
        (&["--identity", "--decode-graphs", "false"], "graph decode"), (&["--identity", "--prompt-rows", "1800"], "windows of 1864"),
        (&["--nll", "--window", "z"], "no window \"z\""), (&["--identity", "--baseline", "/missing.json"], "/missing.json")] {
        let error = format!("{:#}", selected(flags, windows()).err().with_context(|| format!("{flags:?} must refuse"))?);
        assert!(error.contains(reason), "{flags:?}: {error}");
    }
    Ok(())
}

/// Knows every window's text: the row after token `i` is certain of token `i + 1 + shift`.
struct Oracle { windows: Vec<Window>, shift: usize, steps: Vec<usize> }

impl Runner for Oracle {
    type Sequence = Vec<u32>;
    fn open(&mut self, _: usize, _: usize) -> Result<Vec<u32>> { Ok(vec![]) }
    fn prefill(&mut self, s: &mut Vec<u32>, tokens: &[u32], _: usize, rows: usize) -> Result<Rows> {
        let mut all = Rows::new();
        for &token in tokens {
            s.push(token);
            let text = &self.windows.iter().find(|w| w.tokens.starts_with(s)).context("a known window")?.tokens;
            let mut row = vec![-50.0; VOCAB];
            row[text[(s.len() + self.shift).min(text.len() - 1)] as usize] = 50.0;
            all.push(row);
        }
        Ok(all.split_off(tokens.len() - rows))
    }
    fn step(&mut self, s: &mut [(&mut Vec<u32>, &[u32])], _: Route) -> Result<Rows> {
        self.steps.push(s[0].1.len());
        let tokens = s[0].1;
        self.prefill(s[0].0, tokens, 1, tokens.len())
    }
    fn state(&mut self, _: &Vec<u32>) -> Result<Vec<Part>> { unreachable!() }
    fn retain(&mut self, _: &Vec<u32>, _: &[u32], _: &[f32]) -> Result<()> { unreachable!() }
    fn restore(&mut self, _: usize, _: &[u32], _: usize, _: Tier) -> Result<(Vec<u32>, usize, Option<Vec<f32>>)> { unreachable!() }
    fn close(&mut self, _: Vec<u32>) -> Result<()> { Ok(()) }
}

/// Both paths score the row that predicts each position, from the first token on.
#[test]
fn both_paths_score_the_row_before_each_position() -> Result<()> {
    let scored = vec![window("a", 300, 280), window("bb", 40, 1)];
    for (shift, top1) in [(0, 1.0), (1, 0.0)] {
        let mut oracle = Oracle { windows: scored.clone(), shift, steps: vec![] };
        for decode in [false, true] {
            let fidelity = score(&mut oracle, &scored, VOCAB, 3, decode)?;
            assert_eq!(fidelity.positions, 20 + 39);
            // The last scored row of a window has no token further on to be shifted to.
            let right = fidelity.records.iter().filter(|p| p.agree).count();
            assert_eq!(right, if top1 == 1.0 { 59 } else { 2 }, "decode={decode} shift={shift}");
        }
        assert_eq!(oracle.steps, [8, 8, 4, 8, 8, 8, 8, 7]);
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
