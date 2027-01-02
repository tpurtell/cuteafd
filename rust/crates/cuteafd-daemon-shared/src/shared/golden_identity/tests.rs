//! The checks on a host model: an exact engine passes every one, and each injected fault
//! fails the checks that exist to catch it, by name.
use super::*;

const PAGE_ROWS: usize = 64;

/// Faults a real engine could have, one per test.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    /// A third unit in flight reads stale state.
    Waves,
    /// A prefill call restarts its fold at a page boundary.
    Calls,
    Eager,
    /// The graph bank never attached (a zero reserve): every graph step runs eagerly.
    NoGraphs,
    /// A step of several rows of one sequence folds differently.
    Width,
    /// A row's logits depend on its position in the batch.
    Position,
    /// Only the cache bytes are wrong: no logits row shows it.
    StateOnly,
    /// A restore loses the last page's tail rows.
    Tail(Tier),
    /// A restored sequence writes into the retained snapshot.
    Shared,
    /// The retained last row is not the prefill's.
    LastRow,
    Frontier,
    /// A slot keeps something of the sequence before.
    Stale,
    /// A prompt's last row depends on its place in a packed unit.
    Pack,
    /// Kept rows are not what the same rows are as final ones.
    Commit,
    /// A rejected row stays in the state of its sequence.
    Reject,
    /// A rejected row reaches the sequence after it in the step.
    Neighbour,
    /// The snapshot at the end of an answer misses what its last decode step left.
    Turn,
    /// A restore beside another restored sequence takes something of that one.
    Crowd,
}

/// Cache state: a fold of every committed token, and the records themselves.
#[derive(Clone, Debug, PartialEq)]
struct Model { fold: u64, records: Vec<u32> }

struct Sequence { model: Model, capacity: usize, restored: bool }

struct Host {
    fault: Fault,
    open: usize,
    tier: Option<Tier>,
    /// Steps by their rows: the first runs eagerly, the second is captured, later ones replay.
    touched: BTreeMap<usize, usize>,
    replayed: u64,
    retained: BTreeMap<Vec<u32>, (Model, Vec<f32>)>,
    /// Rows one step may carry: the launch's DECODE_ROWS.
    limit: usize,
    /// Slots that a sequence has run in.
    used: std::collections::BTreeSet<usize>,
    /// Restored sequences that are open.
    restored: usize,
    /// Snapshots kept at the end of an answer.
    turns: usize,
}

impl Host {
    fn new(fault: Fault) -> Self { Self { fault, open: 0, tier: None, touched: BTreeMap::new(), replayed: 0, retained: BTreeMap::new(),
        limit: 64, used: Default::default(), restored: 0, turns: 0 } }

    fn fold(model: &mut Model, token: u32) -> Vec<f32> {
        model.fold = model.fold.wrapping_mul(0x100_0000_01b3) ^ u64::from(token);
        model.records.push(token);
        (0..4).map(|i| (model.fold >> (16 * i)) as u16 as f32).collect()
    }

    fn commit(&mut self, s: &mut Sequence, tokens: &[u32]) -> Result<Rows> {
        ensure!(s.model.records.len() + tokens.len() <= s.capacity, "rows past the admitted pages");
        let rows = tokens.iter().map(|&token| Self::fold(&mut s.model, token)).collect();
        if self.fault == Fault::Shared && s.restored {
            for (retained, _) in self.retained.values_mut() { retained.fold ^= 1; }
        }
        Ok(rows)
    }
}

impl Runner for Host {
    type Sequence = Sequence;
    fn open(&mut self, slot: usize, capacity: usize) -> Result<Sequence> {
        self.open += 1;
        let stale = !self.used.insert(slot) && self.fault == Fault::Stale;
        Ok(Sequence { model: Model { fold: 7 + u64::from(stale), records: vec![] }, capacity, restored: false })
    }
    fn prefill(&mut self, s: &mut Sequence, tokens: &[u32], waves: usize, rows: usize) -> Result<Rows> {
        if self.fault == Fault::Waves && waves > 1 { s.model.fold ^= 1; }
        if self.fault == Fault::Calls && !s.model.records.is_empty() { s.model.fold ^= 1; }
        let mut logits = self.commit(s, tokens)?;
        Ok(logits.split_off(tokens.len() - rows))
    }
    fn step(&mut self, s: &mut [(&mut Sequence, &[u32])], route: Route) -> Result<Rows> {
        ensure!(s.iter().map(|(_, tokens)| tokens.len()).sum::<usize>() <= self.limit, "over DECODE_ROWS");
        if route == Route::Served && self.fault != Fault::NoGraphs {
            let launches = self.touched.entry(s.iter().map(|(_, tokens)| tokens.len()).sum()).or_default();
            *launches += 1;
            self.replayed += u64::from(*launches > 2);
        }
        let mut rows = Rows::new();
        for (position, (s, tokens)) in s.iter_mut().enumerate() {
            if self.fault == Fault::Width && tokens.len() > 1 { s.model.fold ^= 1; }
            let mut own = self.commit(s, tokens)?;
            if self.fault == Fault::Eager && route == Route::Eager { own[0][1] += 0.5; }
            if self.fault == Fault::Position && position == 2 { own[0][3] += 0.25; }
            rows.extend(own);
        }
        // Only the batch can corrupt this state: no logits row reads it afterwards.
        if self.fault == Fault::StateOnly && s.len() > 1 && s[0].0.model.records.len() == s[0].0.capacity {
            s[0].0.model.records[3] ^= 1;
        }
        Ok(rows)
    }
    fn replayed(&self) -> u64 { self.replayed }
    fn retain_on(&mut self, tier: Tier) -> Result<()> {
        ensure!(self.open == 0, "a sequence is open while the cache changes");
        self.tier = Some(tier);
        self.retained.clear();
        Ok(())
    }
    fn state(&mut self, s: &Sequence) -> Result<Vec<Part>> {
        let part = |name: &str, bytes: &[u8]| Part { name: name.into(), sha256: hex(Sha256::new_with_prefix(bytes)) };
        let records = s.model.records.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>();
        Ok(vec![part("fold", &s.model.fold.to_le_bytes()), part("records", &records)])
    }
    fn retain(&mut self, s: &Sequence, tokens: &[u32], last: &[f32]) -> Result<()> {
        ensure!(s.model.records == tokens, "retained frontier");
        self.retained.insert(tokens.to_vec(), (s.model.clone(), last.to_vec()));
        Ok(())
    }
    fn retain_turn(&mut self, s: &Sequence, tokens: &[u32], last: &[f32]) -> Result<()> {
        self.turns += 1;
        self.retain(s, tokens, last)?;
        if self.fault == Fault::Turn { self.retained.get_mut(tokens).context("the turn just kept")?.0.fold ^= 1; }
        Ok(())
    }
    fn restore(&mut self, _: usize, tokens: &[u32], capacity: usize) -> Result<(Sequence, usize, Option<Vec<f32>>)> {
        let hit = self.retained.iter().filter(|(prefix, _)| tokens.starts_with(prefix)).max_by_key(|(prefix, _)| prefix.len());
        let (_, (model, last)) = hit.context("no retained prefix")?;
        let (mut model, mut last) = (model.clone(), last.clone());
        let mut rows = model.records.len();
        if self.tier.is_some_and(|tier| self.fault == Fault::Tail(tier)) {
            let tail = rows / PAGE_ROWS * PAGE_ROWS;
            model.records[tail..].fill(0);
        }
        if self.fault == Fault::LastRow { last[0] += 1.0; }
        if self.fault == Fault::Frontier { rows -= 1; }
        if self.fault == Fault::Crowd && self.restored > 0 { model.fold ^= 1; }
        self.open += 1;
        self.restored += 1;
        let last = (tokens.len() == model.records.len()).then_some(last);
        Ok((Sequence { model, capacity, restored: true }, rows, last))
    }
    fn close(&mut self, s: Sequence) -> Result<()> {
        self.open -= 1;
        self.restored -= usize::from(s.restored);
        Ok(())
    }
}

impl Packed for Host {
    fn prefill_packed(&mut self, s: &mut [(&mut Sequence, &[u32])]) -> Result<Rows> {
        let mut rows = Rows::new();
        for (position, (s, tokens)) in s.iter_mut().enumerate() {
            let mut last = self.commit(s, tokens)?.pop().context("a packed prompt without rows")?;
            if self.fault == Fault::Pack && position == 1 { last[2] += 0.125; }
            rows.push(last);
        }
        Ok(rows)
    }
}

impl Proposer for Host {
    fn propose(&mut self, s: &mut [(&mut Sequence, &[u32], usize)]) -> Result<Rows> {
        ensure!(s.iter().map(|(_, tokens, _)| tokens.len()).sum::<usize>() <= self.limit, "over DECODE_ROWS");
        let (mut rows, mut rejected) = (Rows::new(), false);
        for (s, tokens, keep) in s.iter_mut() {
            ensure!(*keep <= tokens.len(), "more rows kept than proposed");
            let before = s.model.clone();
            rows.extend(self.commit(s, tokens)?);
            // Only the kept rows stay.
            s.model = before;
            self.commit(s, &tokens[..*keep])?;
            if self.fault == Fault::Commit && *keep > 0 { s.model.fold ^= 1; }
            if self.fault == Fault::Reject && *keep < tokens.len() { s.model.fold ^= 1; }
            if self.fault == Fault::Neighbour && rejected { s.model.fold ^= 1; }
            rejected = *keep < tokens.len();
        }
        Ok(rows)
    }
}

fn cases() -> Cases {
    let prompt = |seed: u32| (0..1400u32).map(|i| (i * 2_654_435 + seed * 977) % 157_184).collect::<Vec<_>>();
    Cases { title: String::new(), graphs: true, page_rows: PAGE_ROWS, scored: 2 * PAGE_ROWS, cuts_must_match: true, one_route_rows: None, prompts: (0..4).map(prompt).collect(), prefill: 1000, decode: 64, waves: 3, decode_rows: 64, every_bucket: false,
        resume_at: vec![1000, 1024], tiers: vec![Tier::Device, Tier::Host] }
}

fn run(fault: Fault) -> Result<(Report, usize)> {
    let (mut host, mut report) = (Host::new(fault), Report::new("test"));
    shapes(&mut host, &cases(), &mut report)?;
    restores(&mut host, &cases(), cuteafd_core::MlaKvLayout::Fp8, &mut report)?;
    Ok((report, host.open))
}

#[test]
fn an_exact_engine_passes_every_check_and_closes_every_sequence() -> Result<()> {
    let (report, open) = run(Fault::None)?;
    assert_eq!(open, 0);
    assert!(report.failed().is_empty() && report.checks.iter().all(|check| check.pass));
    // Two replay checks, one wave shape, two call cuts, four decode routes, four batched
    // sequences, then three checks for each of two prefixes on two tiers.
    assert_eq!(report.checks.len(), 2 + 1 + 2 + 4 + 4 + 3 * 2 * 2);
    assert_eq!(report.checks.iter().filter(|check| !check.gated).count(), 1);
    assert_eq!(report.outputs.len(), 4);
    Ok(())
}

#[test]
fn each_fault_fails_the_checks_that_exist_for_it() -> Result<()> {
    let expected: [(Fault, &[&str]); 9] = [
        (Fault::Waves, &["prefill with 3 units in flight equals one"]),
        (Fault::Calls, &["prefill in two calls, cut at row 448"]),
        (Fault::Eager, &["eager decode equals graph decode", "eager decode at 64 rows per step equals graph decode"]),
        (Fault::NoGraphs, &["the reference decode replays captured graphs",
            "decode at 8 rows per step equals one row per step", "decode at 64 rows per step equals one row per step",
            "a batch of 4 replays captured graphs"]),
        (Fault::Width, &["decode at 8 rows per step equals one row per step",
            "decode at 64 rows per step equals one row per step", "eager decode at 64 rows per step equals graph decode"]),
        (Fault::Position, &["sequence 0 in a batch of 4 equals it alone", "sequence 1 in a batch of 4 equals it alone",
            "sequence 2 in a batch of 4 equals it alone", "sequence 3 in a batch of 4 equals it alone"]),
        (Fault::Tail(Tier::Device), &["restore at row 1000 from the device tier",
            "restore at row 1000 from the device tier, then 100 prefilled and 16 decoded rows",
            "restore at row 1000 from the device tier, again after both continued"]),
        (Fault::Tail(Tier::Host), &["restore at row 1000 from the host tier",
            "restore at row 1000 from the host tier, then 100 prefilled and 16 decoded rows",
            "restore at row 1000 from the host tier, again after both continued"]),
        (Fault::Shared, &["restore at row 1000 from the device tier, again after both continued",
            "restore at row 1024 from the device tier, again after both continued",
            "restore at row 1000 from the host tier, again after both continued",
            "restore at row 1024 from the host tier, again after both continued"]),
    ];
    for (fault, names) in expected {
        let (report, _) = run(fault)?;
        let failed = report.failed();
        if fault == Fault::Waves {
            // Every later prefill runs at the launch's waves, so its check comes first and names the cause.
            assert_eq!(failed.first(), names.first(), "{fault:?}");
        } else {
            assert_eq!(failed, names, "{fault:?}");
        }
    }
    let (report, _) = run(Fault::LastRow)?;
    assert_eq!(report.failed().len(), 4, "a wrong retained last row fails the exact restore of every case");
    let error = run(Fault::Frontier).unwrap_err();
    assert!(format!("{error:#}").contains("resumed at row 999"), "{error:#}");
    Ok(())
}

#[test]
fn wrong_cache_bytes_fail_even_when_no_logits_row_shows_them() -> Result<()> {
    let (report, _) = run(Fault::StateOnly)?;
    let failed = report.checks.iter().filter(|check| !check.pass).collect::<Vec<_>>();
    assert!(!failed.is_empty());
    for check in failed { assert_eq!(check.detail, "1 of 2 state parts differ, first records"); }
    Ok(())
}

#[test]
fn another_launch_is_compared_by_its_reference_outputs() -> Result<()> {
    let (base, _) = run(Fault::None)?;
    let (mut same, _) = run(Fault::None)?;
    same.compare(&serde_json::from_slice(&serde_json::to_vec(&base)?)?);
    assert!(same.failed().is_empty());
    let mut other = base.clone();
    *other.outputs.get_mut("decode of 64 rows: logits").unwrap() = "0".into();
    same.compare(&other);
    assert_eq!(same.checks.last().unwrap().detail, "decode of 64 rows: logits differs");
    // A launch that ran nothing, or other rows, proves nothing.
    same.compare(&Report::default());
    assert!(!same.checks.last().unwrap().pass);
    let mut empty = Report::default();
    empty.compare(&Report::default());
    assert_eq!(empty.failed(), ["same outputs as the baseline launch"]);
    Ok(())
}

#[test]
fn cases_the_prompts_cannot_cover_are_refused() {
    assert!(cases().validate(true).is_ok());
    for bad in [Cases { prompts: vec![], ..cases() }, Cases { resume_at: vec![1300], ..cases() },
        Cases { resume_at: vec![0], ..cases() }, Cases { waves: 0, ..cases() }] {
        assert!(bad.validate(true).is_err() && bad.validate(false).is_err(), "{bad:?}");
    }
    // The shape checks' own needs do not stop a restore. The first step must
    // be full, so a prompt needs as many decode tokens as the step has rows.
    for bad in [Cases { decode: 32, ..cases() }, Cases { prefill: 51, ..cases() }, Cases { prefill: 1390, ..cases() },
        Cases { decode: 4, decode_rows: 8, ..cases() }, Cases { decode: 64, decode_rows: 3, ..cases() }, Cases { decode: 128, decode_rows: 0, ..cases() }] {
        assert!(bad.validate(true).is_err() && bad.validate(false).is_ok(), "{bad:?}");
    }
}

/// A DECODE_ROWS 128 launch runs every check at its own width.
#[test]
fn a_wide_launch_checks_its_128_row_steps() -> Result<()> {
    let wide = Cases { decode: 128, decode_rows: 128, ..cases() };
    wide.validate(true)?;
    let (mut host, mut report) = (Host::new(Fault::None), Report::default());
    host.limit = 128;
    shapes(&mut host, &wide, &mut report)?;
    assert!(report.failed().is_empty(), "{:?}", report.failed());
    let names = report.checks.iter().map(|check| check.name.as_str()).collect::<Vec<_>>();
    for name in ["decode at 8 rows per step equals one row per step", "decode at 128 rows per step equals one row per step",
        "eager decode at 128 rows per step equals graph decode"] {
        assert!(names.contains(&name), "{name} missing from {names:?}");
    }
    Ok(())
}

/// A family that asks for it compares every bucket, with graphs and without.
#[test]
fn every_bucket_is_compared_on_request() -> Result<()> {
    let wide = Cases { decode: 128, decode_rows: 128, every_bucket: true, ..cases() };
    wide.validate(true)?;
    let (mut host, mut report) = (Host::new(Fault::None), Report::default());
    host.limit = 128;
    shapes(&mut host, &wide, &mut report)?;
    assert!(report.failed().is_empty(), "{:?}", report.failed());
    let names = report.checks.iter().map(|check| check.name.as_str()).collect::<Vec<_>>();
    for bucket in [4, 8, 16, 32, 48, 64, 96, 128] {
        for name in [format!("decode at {bucket} rows per step equals one row per step"), format!("eager decode at {bucket} rows per step equals graph decode")] {
            assert!(names.contains(&name.as_str()), "{name} missing from {names:?}");
        }
    }
    Ok(())
}

/// No step is wider than the launch allows, which the host model refuses.
#[test]
fn a_narrow_launch_runs_no_wider_step() -> Result<()> {
    let narrow = Cases { decode_rows: 4, ..cases() };
    narrow.validate(true)?;
    let (mut host, mut report) = (Host::new(Fault::None), Report::default());
    host.limit = 4;
    shapes(&mut host, &narrow, &mut report)?;
    assert!(report.failed().is_empty(), "{:?}", report.failed());
    let names = report.checks.iter().map(|check| check.name.as_str()).collect::<Vec<_>>();
    assert!(names.contains(&"decode at 4 rows per step equals one row per step") && !names.iter().any(|name| name.contains("at 8 rows")), "{names:?}");
    Ok(())
}

/// Both calls always have rows. The gated cut is on a page boundary, and prompts of up to two pages have none; the
/// reported one is not.
#[test]
fn both_cuts_split_every_accepted_prompt() {
    let mut accepted = 0;
    for prefill in 1..=1300 {
        let cases = Cases { prefill, ..cases() };
        if cases.validate(true).is_err() { continue; }
        accepted += 1;
        let cuts = cases.cuts();
        assert!(cuts.iter().all(|&(cut, gated)| 0 < cut && cut < prefill && gated == (cut % PAGE_ROWS == 0)), "{prefill}: {cuts:?}");
        assert_eq!(cuts.iter().map(|cut| cut.1).collect::<Vec<_>>(), if prefill < 2 * PAGE_ROWS { vec![false] } else { vec![true, false] });
    }
    assert_eq!(accepted, 1300 - 51);
}

/// A launch without decode graphs has nothing to replay, and says so by leaving those checks out.
#[test]
fn a_launch_without_graphs_runs_the_other_checks() -> Result<()> {
    let plain = |fault| -> Result<Report> {
        let (mut host, mut report) = (Host::new(fault), Report::new("test"));
        for prefill in [1000, 96] {
            shapes(&mut host, &Cases { title: format!("{prefill} rows: "), graphs: false, prefill, ..cases() }, &mut report)?;
        }
        Ok(report)
    };
    let report = plain(Fault::NoGraphs)?;
    assert!(report.failed().is_empty(), "{:?}", report.failed());
    assert_eq!(report.outputs.len(), 8);
    assert!(report.checks.iter().all(|check| !check.name.contains("graph")));
    let mut unequal = Report::new("test");
    shapes(&mut Host::new(Fault::Calls), &Cases { cuts_must_match: false, ..cases() }, &mut unequal)?;
    assert!(unequal.failed().is_empty() && unequal.checks.iter().any(|check| !check.pass && check.name.contains("two calls")));
    // Programs that keep one route up to 96 rows: the long prompt's cuts are reported with that reason, and a prompt of 96
    // rows is cut and gated. Without such rows, or with a prompt that is no longer, nothing changes.
    let mut capped = Report::new("test");
    shapes(&mut Host::new(Fault::Calls), &Cases { one_route_rows: Some(96), ..cases() }, &mut capped)?;
    let two = |report: &Report| report.checks.iter().filter(|check| check.name.contains("two calls")).map(|check| (check.name.clone(), check.gated)).collect::<Vec<_>>();
    let aligned = 1000 / 2 / PAGE_ROWS * PAGE_ROWS;
    assert_eq!(two(&capped), [(format!("prefill in two calls, cut at row {aligned} (1000 rows: the programs keep one route up to 96)"), false),
        (format!("prefill in two calls, cut at row {} (1000 rows: the programs keep one route up to 96)", aligned + PAGE_ROWS / 2 - 1), false),
        (format!("prefill of 96 rows in two calls, cut at row {}", 95 / PAGE_ROWS * PAGE_ROWS), true), ("prefill of 96 rows in two calls, cut at row 48".to_owned(), false)]);
    assert_eq!(capped.failed(), [format!("prefill of 96 rows in two calls, cut at row {}", 95 / PAGE_ROWS * PAGE_ROWS)]);
    let mut whole = Report::new("test");
    shapes(&mut Host::new(Fault::NoGraphs), &Cases { graphs: false, one_route_rows: Some(96), ..cases() }, &mut whole)?;
    assert!(whole.failed().is_empty() && two(&whole).len() == 4, "{:?}", whole.failed());
    for same in [Cases { one_route_rows: Some(1000), ..cases() }, Cases { cuts_must_match: false, one_route_rows: Some(96), ..cases() }] {
        let mut report = Report::new("test");
        shapes(&mut Host::new(Fault::Calls), &same, &mut report)?;
        assert!(two(&report).iter().all(|(name, _)| !name.contains("one route") && !name.contains("prefill of")), "{:?}", two(&report));
    }
    assert_eq!(plain(Fault::Eager)?.failed(), ["1000 rows: eager decode equals served decode",
        "1000 rows: eager decode at 64 rows per step equals served decode", "96 rows: eager decode equals served decode",
        "96 rows: eager decode at 64 rows per step equals served decode"]);
    Ok(())
}

/// The last call of a prompt is cut by itself: here into halves, though every other unit is full.
#[test]
fn the_reference_runs_the_units_of_every_served_call() -> Result<()> {
    let (unit, waves, least) = (2752, 3, 256);
    assert_eq!(served_units(11008, unit, waves, least)?, [vec![0..2752, 2752..5504, 5504..8256], vec![8256..9664, 9664..11008]]);
    for rows in [0, 1, 56, 2752, 8256, 8257, 9000, 20000] {
        let units = served_units(rows, unit, waves, least)?;
        for call in &units {
            // What a backend makes of the same call.
            let (first, end) = (call[0].start, call[call.len() - 1].end);
            let cut = prefill_units(end - first, unit, waves, least)?;
            assert_eq!(call.iter().map(|unit| unit.start - first..unit.end - first).collect::<Vec<_>>(), cut);
        }
        assert!(units.iter().flatten().scan(0, |at, unit| { let next = unit.start == *at; *at = unit.end; Some(next) }).all(|next| next));
        assert_eq!(units.last().map_or(0, |call| call[call.len() - 1].end), rows);
    }
    Ok(())
}

/// A case that waits for a ticket is in the report under its name and with its ticket, and neither passes nor fails the run.
#[test]
fn a_case_that_waits_for_a_ticket_is_listed_and_fails_nothing() -> Result<()> {
    let mut report = Report::new("test");
    report.push("a case that ran", true, Vec::new());
    report.waiting("restore at row 100", 1399);
    assert!(report.failed().is_empty());
    report.verdict()?;
    let waiting = &report.checks[1];
    assert_eq!((waiting.name.as_str(), waiting.pass, waiting.gated, waiting.waits_for), ("restore at row 100", false, false, Some(1399)));
    assert!(waiting.detail.contains("#1399"), "{}", waiting.detail);
    // The file says which is which, and a report from before this field still reads.
    let written = serde_json::to_value(&report)?;
    assert_eq!((written["checks"][0].get("waits_for"), &written["checks"][1]["waits_for"]), (None, &serde_json::json!(1399)));
    assert_eq!(serde_json::from_value::<Report>(written)?.checks, report.checks);
    Ok(())
}

/// What a run leaves behind: its report, also after an error, and a verdict that names every failed check.
#[test]
fn a_run_writes_its_report_and_names_what_failed() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let args = RunArgs { tokens: None, prompt_rows: None, report: Some(dir.path().join("report.json")), baseline: None };
    let mut report = Report::new("test");
    report.push("first", true, vec!["row 3 differs".into()]);
    report.push("reported", false, vec!["last bits".into()]);
    report.waiting("later", 1);
    report.skipped("another tier", "no memory");
    report.outputs.insert("prefill: logits".into(), "00".into());
    let stopped = args.finish(&report, Err(anyhow::anyhow!("the engine stopped"))).unwrap_err();
    assert_eq!(stopped.to_string(), "the engine stopped");
    let again = RunArgs { baseline: args.report.clone(), ..args.clone() };
    assert_eq!(again.baseline()?.map(|read| (read.checks, read.outputs)), Some((report.checks.clone(), report.outputs.clone())));
    assert_eq!(args.finish(&report, Ok(())).unwrap_err().to_string(), "test: 1 of 2 checks failed: first");
    Ok(())
}

#[test]
fn the_tokens_of_a_run_lie_in_the_vocabulary() -> Result<()> {
    let ordinary = run_tokens(None, 1 << 20, 200_000)?;
    assert!(ordinary.len() == 1 << 16 && ordinary.windows(2).all(|pair| pair[0] != pair[1]));
    assert_eq!(run_tokens(Some(vec![5, 9]), 4096, 10)?, [5, 9]);
    assert!(run_tokens(Some(vec![5, 10]), 4096, 10).unwrap_err().to_string().contains("past the vocabulary"));
    assert!(run_tokens(None, 4096, 100_000).is_err());
    Ok(())
}

/// The cases beyond the shapes: a reused slot, packed prompts, and rows that were proposed.
fn more(fault: Fault) -> Result<(Report, usize)> {
    let (mut host, mut report) = (Host::new(fault), Report::new("test"));
    let cases = Cases { graphs: false, ..cases() };
    reuse(&mut host, &cases, 5, &mut report)?;
    packed(&mut host, &cases, 300, true, &mut report)?;
    proposals(&mut host, &cases, &mut report)?;
    Ok((report, host.open))
}

#[test]
fn an_exact_engine_passes_the_cases_of_slots_packs_and_proposals() -> Result<()> {
    let (report, open) = more(Fault::None)?;
    assert_eq!(open, 0);
    assert!(report.checks.iter().all(|check| check.pass && check.gated), "{:?}", report.failed());
    // One reused slot, four packed prompts, two ways to keep the rows of one sequence, and four sequences in a batch.
    assert_eq!(report.checks.len(), 1 + 4 + 2 + 4);
    Ok(())
}

#[test]
fn each_fault_of_slots_packs_and_proposals_fails_its_own_checks() -> Result<()> {
    let partial = "rows after a partial keep equal never having proposed the rejected ones";
    let batch = |i: usize| format!("sequence {i} in a batch of 4: {partial}");
    let expected: [(Fault, Vec<String>); 5] = [
        (Fault::Stale, vec!["a sequence in a reused slot equals it in a fresh one".into()]),
        (Fault::Pack, vec!["prompt 1 packed with 3 others equals it alone".into()]),
        (Fault::Commit, [vec!["proposed rows that are all kept equal the same rows as final ones".into(), partial.into()], (0..4).map(batch).collect()].concat()),
        (Fault::Reject, [vec![partial.into()], (0..4).map(batch).collect()].concat()),
        (Fault::Neighbour, (1..4).map(batch).collect()),
    ];
    for (fault, names) in expected {
        let (report, _) = more(fault)?;
        let failed = report.failed();
        // A slot that keeps something fails every later case that opens it again; its own check comes first.
        if fault == Fault::Stale { assert_eq!(failed.first().copied(), names.first().map(String::as_str)); } else { assert_eq!(failed, names, "{fault:?}"); }
    }
    Ok(())
}

/// A partial keep rejects rows in every step shape: none kept, some, and all.
#[test]
fn a_partial_keep_keeps_none_some_and_all() -> Result<()> {
    struct Counting(Host, std::collections::BTreeSet<(usize, usize)>);
    impl Runner for Counting {
        type Sequence = Sequence;
        fn open(&mut self, slot: usize, capacity: usize) -> Result<Sequence> { self.0.open(slot, capacity) }
        fn prefill(&mut self, s: &mut Sequence, tokens: &[u32], waves: usize, rows: usize) -> Result<Rows> { self.0.prefill(s, tokens, waves, rows) }
        fn step(&mut self, s: &mut [(&mut Sequence, &[u32])], route: Route) -> Result<Rows> { self.0.step(s, route) }
        fn replayed(&self) -> u64 { self.0.replayed() }
        fn state(&mut self, s: &Sequence) -> Result<Vec<Part>> { self.0.state(s) }
        fn retain_on(&mut self, tier: Tier) -> Result<()> { self.0.retain_on(tier) }
        fn retain(&mut self, s: &Sequence, tokens: &[u32], last: &[f32]) -> Result<()> { self.0.retain(s, tokens, last) }
        fn retain_turn(&mut self, s: &Sequence, tokens: &[u32], last: &[f32]) -> Result<()> { self.0.retain_turn(s, tokens, last) }
        fn restore(&mut self, slot: usize, tokens: &[u32], capacity: usize) -> Result<(Sequence, usize, Option<Vec<f32>>)> { self.0.restore(slot, tokens, capacity) }
        fn close(&mut self, s: Sequence) -> Result<()> { self.0.close(s) }
    }
    impl Proposer for Counting {
        fn propose(&mut self, s: &mut [(&mut Sequence, &[u32], usize)]) -> Result<Rows> {
            for (_, tokens, keep) in s.iter() { self.1.insert((tokens.len(), *keep)); }
            self.0.propose(s)
        }
    }
    let (mut runner, mut report) = (Counting(Host::new(Fault::None), Default::default()), Report::new("test"));
    proposals(&mut runner, &Cases { graphs: false, ..cases() }, &mut report)?;
    assert!(report.failed().is_empty());
    for shape in [(8, 0), (8, 3), (8, 8), (8, 7)] { assert!(runner.1.contains(&shape), "{shape:?} of {:?}", runner.1); }
    Ok(())
}

/// The restores beyond a prompt's snapshot: at the end of an answer, and several at once.
fn more_restores(fault: Fault) -> Result<(Report, Host)> {
    let (mut host, mut report) = (Host::new(fault), Report::new("test"));
    restores_after_decode(&mut host, &cases(), cuteafd_core::MlaKvLayout::Fp8, &mut report)?;
    restores_at_once(&mut host, &cases(), &mut report)?;
    Ok((report, host))
}

#[test]
fn an_exact_engine_passes_the_restores_of_answers_and_of_several_at_once() -> Result<()> {
    let (report, host) = more_restores(Fault::None)?;
    assert_eq!((host.open, host.restored), (0, 0));
    assert!(report.checks.iter().all(|check| check.pass && check.gated), "{:?}", report.failed());
    // Two prefixes on two tiers: three checks behind an answer, each kept as a turn, and four requests at once.
    assert_eq!((report.checks.len(), host.turns), ((3 + 4) * 2 * 2, 2 * 2));
    let names = report.checks.iter().map(|check| check.name.as_str()).collect::<Vec<_>>();
    for name in ["restore at row 1000, the end of 16 decoded rows, from the device tier",
        "restore at row 1024, the end of 16 decoded rows, from the host tier, then 100 prefilled and 16 decoded rows",
        "4 restores at once at row 1024 from the host tier: request 3 equals it restored alone"] {
        assert!(names.contains(&name), "{name} missing from {names:?}");
    }
    // A snapshot of a prompt is no turn.
    let (mut host, mut report) = (Host::new(Fault::None), Report::new("test"));
    restores(&mut host, &cases(), cuteafd_core::MlaKvLayout::Fp8, &mut report)?;
    assert_eq!(host.turns, 0);
    // The decoded rows need a prompt before them.
    let short = Cases { resume_at: vec![16], ..cases() };
    assert!(restores_after_decode(&mut host, &short, cuteafd_core::MlaKvLayout::Fp8, &mut report).is_err());
    Ok(())
}

#[test]
fn each_fault_of_answers_and_of_restores_at_once_fails_its_own_checks() -> Result<()> {
    let (report, _) = more_restores(Fault::Turn)?;
    let failed = report.failed();
    // The restored copy has other bytes than the answer, at once and after both went on, and so has the next one.
    assert_eq!(failed.len(), 3 * 2 * 2, "{failed:?}");
    assert!(failed.iter().all(|name| name.contains("the end of 16 decoded rows")), "{failed:?}");
    let (report, _) = more_restores(Fault::Crowd)?;
    let expected = [Tier::Device, Tier::Host].into_iter().flat_map(|tier| [1000, 1024].into_iter().flat_map(move |at| (1..4).map(move |i|
        format!("4 restores at once at row {at} from the {} tier: request {i} equals it restored alone", tier.name())))).collect::<Vec<_>>();
    assert_eq!(report.failed(), expected);
    // Neither fault is one of a prompt's snapshot restored alone.
    for fault in [Fault::Turn, Fault::Crowd] { assert!(run(fault)?.0.failed().is_empty(), "{fault:?}"); }
    Ok(())
}

/// A case that the launch does not run is in the report under its name with the reason, and neither passes nor fails the run.
#[test]
fn a_case_that_a_launch_does_not_run_is_listed_and_fails_nothing() -> Result<()> {
    let mut report = Report::new("test");
    report.push("a case that ran", true, Vec::new());
    report.skipped("restores from the host tier", "the launch has no main memory for snapshots");
    report.waiting("a case of a later ticket", 7);
    assert!(report.failed().is_empty());
    report.verdict()?;
    assert_eq!(report.summary(), "test PASS: 1 checks; 1 not run, waiting for their tickets; 1 not run in this launch");
    let skipped = &report.checks[1];
    assert_eq!((skipped.pass, skipped.gated, skipped.skipped, skipped.waits_for), (false, false, true, None));
    assert_eq!(skipped.detail, "not run: the launch has no main memory for snapshots");
    assert!(!report.checks[0].skipped && !report.checks[2].skipped);
    // The file says which is which, and a report from before this field still reads.
    let written = serde_json::to_value(&report)?;
    assert_eq!((written["checks"][0].get("skipped"), &written["checks"][1]["skipped"]), (None, &serde_json::json!(true)));
    assert_eq!(serde_json::from_value::<Report>(written)?.checks, report.checks);
    Ok(())
}

/// A cut that moves all logits of a row alike, or a token that is never chosen, changes the largest difference and not the
/// answer. Another top token in a sure row does.
#[test]
fn a_cut_says_what_it_means_for_the_next_token() {
    let expected = vec![vec![9.0, 1.0, -30.0], vec![3.0, 2.5, -30.0]];
    assert!(token_differences(&expected, &expected).is_empty());
    let harmless = vec![vec![17.0, 9.0, -22.0], vec![3.0, 2.5, -2.0]];
    assert_eq!(row_differences(&harmless, &expected), ["2 of 2 logits rows differ, first 0, largest difference 2.800e1"]);
    let found = token_differences(&harmless, &expected);
    assert!(found[0].ends_with("same top token in 2 of 2 rows, and in 1 of the 1 where it leads by more than 1"), "{found:?}");
    assert!(found[0].starts_with("KL mean 2."), "{found:?}");
    let other = token_differences(&[vec![1.0, 9.0, -30.0], vec![2.5, 3.0, -30.0]], &expected);
    assert!(other[0].ends_with("same top token in 0 of 2 rows, and in 0 of the 1 where it leads by more than 1"), "{other:?}");
}
