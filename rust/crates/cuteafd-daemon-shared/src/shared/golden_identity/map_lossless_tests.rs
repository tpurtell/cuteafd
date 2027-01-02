//! The check on a model of a launch: an exact one passes, and each fault fails the verdict that exists for it.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    None,
    /// A verify step of several rows computes its kept rows differently.
    Width,
    /// A rejected row stays in the state and shows in the next row.
    Reject,
    /// A rejected row stays in the state, and no logits show it.
    RejectQuiet,
    /// The second sequence of a step is computed differently.
    Neighbour,
    /// A swap changes the map between a verify step and the serial decode.
    Unheld,
    /// The same, and the counters do not say so.
    UnheldQuiet,
    /// The same prompt gives other bits the second time.
    Prefill,
    /// The end of a prefill changes the map although it is held.
    PrefillUnheld,
    /// A sequence decoded again on the same map gives other bits.
    Again,
    NoSwaps,
    /// Swaps are counted and the map stays the same.
    NoChange,
    /// The map changes and no bit depends on it.
    Inert,
    AllKept,
    NoneKept,
    TransportDown,
    /// A share that is asked for never comes.
    NoShare,
    /// It comes although a round holds the map.
    ShareUnheld,
    /// It is counted as a new map, and the experts are computed where they were. The swaps go on.
    ShareInert,
    /// A swap comes at the boundary for the share alone.
    ShareWithSwap,
    /// The rule decides and changes no set. No fault of a launch, as the next ones.
    RuleIdle,
    /// It never learns how long a trip to the Sparks is. Sets that came back with another number of requests change the map all the same.
    RuleUnknown,
    /// It learns it only behind the first time through the groups.
    RuleSlow,
    /// It knows it at once, and decides on one of four layers only.
    RuleFew,
    /// It changes sets only at the boundaries that swaps can use too.
    RuleNeverAlone,
    /// Its sets are counted as a new map, and the experts are computed where they were. The swaps go on.
    RuleInert,
    /// The same, but only for its first set at a boundary without swaps, as if no row needed those experts. No fault of a launch.
    RuleLate,
    /// It changes one although a round holds the map.
    RuleUnheld,
    /// The same, and the counters do not say so.
    RuleUnheldQuiet,
}

#[derive(Clone, Debug, Default)]
struct Sequence { third: bool, fold: u64, rows: Vec<u32>, capacity: usize }

struct Host {
    fault: Fault,
    /// Another fault, from the rule's first step on.
    beside: Option<Fault>,
    /// Whether only the grouped runs have the fault, or only the single ones. Those with a changing share then don't.
    only: Option<bool>,
    /// What the experts compute with, and what the counters call it.
    map: u64,
    telemetry: OnlineCacheTelemetry,
    held: bool,
    asked: bool,
    /// Sets the rule has changed by decisions, once it decides.
    ruled: Option<u64>,
    /// Verify steps since then.
    ruled_rounds: usize,
    /// Boundaries for the share alone, counted afresh for the rule.
    alone: usize,
    ticks: usize,
    prefills: usize,
    /// The sequences of the last verify step before it.
    verified: Vec<Sequence>,
    drafts: usize,
    open: usize,
    opened: usize,
    /// The call that fails, counted from 1. Every call behind it fails too, with another error.
    fails: usize,
    calls: usize,
}

const VOCAB: u64 = 11;

fn mix(a: u64, b: u64) -> u64 { (a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(23).wrapping_mul(0x100_0000_01b3) }

impl Host {
    fn new(fault: Fault, only: Option<bool>) -> Self {
        Self { fault, beside: None, only, map: 1, telemetry: OnlineCacheTelemetry { current_epoch: 1, ..Default::default() }, held: false, asked: false, ruled: None, ruled_rounds: 0, alone: 0, ticks: 0, prefills: 0, verified: Vec::new(), drafts: 0, open: 0, opened: 0, fails: usize::MAX, calls: 0 }
    }

    fn call(&mut self) -> Result<()> {
        self.calls += 1;
        ensure!(self.calls != self.fails, "call {} fails", self.calls);
        ensure!(self.calls < self.fails, "an error behind the first");
        Ok(())
    }

    /// The single runs come first, with three sequences for each prompt.
    fn has(&self, fault: Fault) -> bool {
        self.beside == Some(fault) && self.ruled.is_some() || self.fault == fault && self.only.is_none_or(|grouped| self.opened.saturating_sub(1) / (3 * PROMPTS) == usize::from(grouped))
    }

    fn row(&self, s: &mut Sequence, token: u32) -> Vec<f32> {
        let map = if self.has(Fault::Inert) { 0 } else { self.map };
        s.fold = mix(mix(s.fold, u64::from(token)), map);
        s.rows.push(token);
        assert!(s.rows.len() <= s.capacity, "rows past the admitted pages");
        (0..VOCAB).map(|n| (mix(s.fold, n) % 1009) as f32).collect()
    }

    fn change(&mut self) {
        self.map += 1;
        if !self.has(Fault::UnheldQuiet) || !self.held { self.telemetry.current_epoch += 1; }
    }

    fn new_share(&mut self) {
        if !std::mem::take(&mut self.asked) { return; }
        self.telemetry.decode_shares_committed += 1;
        if self.has(Fault::ShareInert) { self.telemetry.current_epoch += 1 } else { self.change() }
    }

    fn trip_known(&self) -> bool {
        self.ruled_rounds > match self.fault { Fault::RuleUnknown => usize::MAX, Fault::RuleSlow => 3 * ROWS, _ => 0 }
    }

    fn ruled_set(&mut self) {
        let known = self.trip_known();
        let Some(sets) = self.ruled.as_mut().filter(|_| self.fault != Fault::RuleIdle) else { return };
        *sets += u64::from(known);
        self.telemetry.decode_sets_ruled = *sets;
        self.telemetry.decode_shares_committed += 1;
        self.map += u64::from(self.fault != Fault::RuleInert && !(self.fault == Fault::RuleLate && self.alone == 2));
        if !self.held || self.fault == Fault::RuleUnheld { self.telemetry.current_epoch += 1; }
    }

    /// The boundary of a step: every 17th has a swap that is ready, so some rounds change the map and some do not. A held map
    /// makes it wait.
    fn tick(&mut self) {
        if !self.held || self.has(Fault::ShareUnheld) { self.new_share(); }
        self.ticks += 1;
        // Three of four split waves end with the Sparks, and with the rule one.
        self.telemetry.split_waves += 4;
        self.telemetry.sparks_last += if self.ruled.is_some() { 1 } else { 3 };
        // At every fifth free boundary the rule has another set.
        let unheld = self.has(Fault::RuleUnheld) || self.has(Fault::RuleUnheldQuiet);
        if (!self.held || unheld) && self.ticks % 5 == 0 { self.ruled_set(); }
        if self.has(Fault::NoSwaps) || self.ticks % 17 != 0 { return; }
        if self.held { self.telemetry.swaps_deferred_by_pin += 1; self.ticks -= 1; return; }
        self.telemetry.swaps_committed += 1;
        if !self.has(Fault::NoChange) { self.change(); }
    }
}

impl Runner for Host {
    type Sequence = Sequence;
    fn open(&mut self, _: usize, capacity: usize) -> Result<Sequence> {
        self.call()?;
        self.open += 1;
        self.opened += 1;
        // The check opens a control last.
        Ok(Sequence { third: self.opened % 3 == 0, capacity, ..Default::default() })
    }
    fn prefill(&mut self, _: &mut Sequence, _: &[u32], _: usize, _: usize) -> Result<Rows> { anyhow::bail!("no plain prefill") }
    fn step(&mut self, s: &mut [(&mut Sequence, &[u32])], route: Route) -> Result<Rows> {
        assert!(route == Route::Served && s.len() == 1 && s[0].1.len() == 1, "serial decode is one row per step");
        self.call()?;
        let row = self.row(s[0].0, s[0].1[0]);
        if self.has(Fault::Again) && s[0].0.third { s[0].0.fold ^= 1; }
        self.tick();
        Ok(vec![row])
    }
    fn replayed(&self) -> u64 { 0 }
    fn state(&mut self, s: &Sequence) -> Result<Vec<Part>> {
        self.call()?;
        let part = |name: &str, value: String| Part { name: name.into(), sha256: value };
        Ok(vec![part("fold", s.fold.to_string()), part("records", format!("{:?}", s.rows))])
    }
    fn retain_on(&mut self, _: Tier) -> Result<()> { anyhow::bail!("no snapshots") }
    fn retain(&mut self, _: &Sequence, _: &[u32], _: &[f32]) -> Result<()> { anyhow::bail!("no snapshots") }
    fn restore(&mut self, _: usize, _: &[u32], _: usize) -> Result<(Sequence, usize, Option<Vec<f32>>)> { anyhow::bail!("no snapshots") }
    fn close(&mut self, _: Sequence) -> Result<()> { self.open -= 1; self.call() }
}

impl Drafting for Host {
    type Draft = Option<u32>;
    fn prefill_drafting(&mut self, s: &mut Sequence, draft: &mut Option<u32>, prompt: &[u32]) -> Result<Vec<f32>> {
        self.call()?;
        self.prefills += 1;
        if self.has(Fault::Prefill) { s.fold = self.prefills as u64; }
        let last = prompt.iter().map(|&token| self.row(s, token)).last().context("an empty prompt")?;
        *draft = Some(most_likely(&last)?);
        self.tick();
        if self.has(Fault::PrefillUnheld) { self.change(); }
        Ok(last)
    }
    fn draft_room(&self, _: &Sequence) -> Result<usize> { Ok(3) }
    /// What the model will say, from the first token that a drafter gets wrong on replaced by another.
    fn draft(&mut self, s: &mut [(&Sequence, &mut Option<u32>, usize)]) -> Result<Vec<Vec<u32>>> {
        assert!(self.held, "a draft while the map may change");
        self.call()?;
        let mut out = Vec::new();
        for (s, draft, depth) in s {
            let (mut ahead, mut next, mut tokens) = ((*s).clone(), draft.context("no token to draft from")?, Vec::new());
            ahead.capacity += *depth;
            let right = if self.has(Fault::AllKept) { *depth } else if self.has(Fault::NoneKept) { 0 } else { self.drafts % 4 };
            for at in 0..*depth {
                next = most_likely(&self.row(&mut ahead, next))?;
                tokens.push(if at < right { next } else { (next + 1) % VOCAB as u32 });
            }
            self.drafts += 1;
            out.push(tokens);
        }
        Ok(out)
    }
    fn verify(&mut self, s: &mut [(&mut Sequence, &[u32])]) -> Result<Rows> {
        assert!(self.held, "a verify step while the map may change");
        self.call()?;
        self.ruled_rounds += usize::from(self.ruled.is_some());
        self.verified = s.iter().map(|(s, _)| (**s).clone()).collect();
        let mut out = Rows::new();
        for (n, (s, tokens)) in s.iter_mut().enumerate() {
            let mut rows = tokens.iter().map(|&token| self.row(s, token)).collect::<Rows>();
            if self.has(Fault::Width) && tokens.len() > 1 || self.has(Fault::Neighbour) && n == 1 { rows[0][0] += 0.25; }
            out.extend(rows);
        }
        Ok(out)
    }
    fn commit_kept(&mut self, s: &mut [Kept<'_, Sequence, Option<u32>>]) -> Result<()> {
        self.call()?;
        for (kept, before) in s.iter_mut().zip(std::mem::take(&mut self.verified)) {
            *kept.sequence = before;
            for &token in &kept.rows[..kept.keep] { self.row(kept.sequence, token); }
            if kept.keep < kept.rows.len() {
                if self.has(Fault::Reject) { kept.sequence.fold ^= 1; }
                if self.has(Fault::RejectQuiet) { kept.sequence.rows[0] ^= 1; }
            }
            *kept.draft = Some(kept.next);
        }
        self.tick();
        if self.has(Fault::Unheld) || self.has(Fault::UnheldQuiet) { self.change(); }
        Ok(())
    }
    fn hold_map(&mut self, hold: bool) -> Result<()> {
        assert_ne!(self.held, hold, "holds do not nest here");
        if hold { self.call()?; }
        self.held = hold;
        if hold { Ok(()) } else { self.call() }
    }
    fn ask_share(&mut self, _: usize) -> Result<()> {
        assert!(self.held, "the check asks in the middle of a round");
        ensure!(self.ruled.is_none(), "a share is asked for while the rule decides");
        self.asked = !self.has(Fault::NoShare);
        self.call()
    }
    fn rule(&mut self, start: bool) -> Result<Ruled> {
        assert!(!self.held && self.open == 0, "the rule begins or is read outside a run");
        self.call()?;
        if start {
            // At least the single runs and those with a share lie behind; with the rule on, no share can be asked for.
            ensure!(self.ruled.is_none() && self.opened >= 6 * PROMPTS, "the rule begins once, behind the other runs");
            (self.ruled, self.alone) = (Some(0), 0);
        }
        let sets = self.ruled.context("no rule decides")?;
        let trip_known = self.trip_known();
        let decided = if !trip_known { 0 } else if self.fault == Fault::RuleFew { 1 } else { LAYERS };
        Ok(Ruled { kept: 1.0 / (1 + sets) as f64, sets, trip_known, decided, layers: LAYERS, diagnostics: Vec::new() })
    }
    fn take_share(&mut self) -> Result<OnlineCacheTelemetry> {
        assert!(!self.held, "a boundary while a round holds the map");
        self.call()?;
        self.new_share();
        // The rule has another set at every second one.
        self.alone += 1;
        if self.alone % 2 == 0 && self.fault != Fault::RuleNeverAlone { self.ruled_set(); }
        if self.has(Fault::ShareWithSwap) { self.telemetry.swaps_committed += 1; self.change(); }
        Ok(self.telemetry)
    }
    fn swaps(&mut self, commit: bool) -> Result<OnlineCacheTelemetry> {
        self.call()?;
        if commit { self.tick(); }
        self.telemetry.transport_down = self.has(Fault::TransportDown) && self.ticks > 20;
        Ok(self.telemetry)
    }
}

const PROMPTS: usize = 4;
const GROUP: usize = 2;
const ROWS: usize = 24;
const LAYERS: usize = 4;

fn run(fault: Fault) -> Result<(Report, Host)> { run_with(fault, None, GROUP) }

fn run_with(fault: Fault, only: Option<bool>, group: usize) -> Result<(Report, Host)> {
    let (mut host, mut report) = (Host::new(fault, only), Report::new("test"));
    map_lossless(&mut host, &prompts(), ROWS, group, &mut report)?;
    Ok((report, host))
}

fn prompts() -> Vec<Vec<u32>> {
    (0..PROMPTS as u32).map(|n| (0..9 + n).map(|at| (at * 5 + n) % VOCAB as u32).collect()).collect()
}

#[test]
fn an_exact_launch_passes_alone_and_in_groups() -> Result<()> {
    let (report, host) = run(Fault::None)?;
    report.verdict()?;
    // Four prompts alone and whether that proves anything, then the same for two groups, without and with a changing share
    // and with the rule for it.
    assert_eq!((report.checks.len(), host.open, host.held), (14, 0, false));
    assert!(report.checks.iter().all(|check| check.gated && check.pass));
    for (at, kind, widest) in [(4, "single", 4), (7, "grouped", 8), (10, "changing-share", 8), (13, "rule", 8)] {
        let all = &report.checks[at].name;
        // Some rounds change the map and some leave it, so that the controls meet both.
        let number = |before: &str| all.split(before).nth(1).and_then(|rest| rest.split(' ').next()).and_then(|n| n.parse::<usize>().ok());
        let (rounds, changes) = (number(" kept rows of ").context("rounds")?, number("map changed after ").context("changes")?);
        assert!(0 < changes && changes < rounds, "{all}");
        assert_eq!(number(" rounds, ").context("shares alone")? > 0, ["changing-share", "rule"].contains(&kind), "{all}");
        // Each of the four sequences has one control, whatever the number of map changes.
        for part in [format!("the {kind} runs"), format!(" {} kept rows", PROMPTS * ROWS), "in 4 of 4 comparisons".into(), format!("rounds of up to {widest} rows")] {
            assert!(all.contains(&part), "{part}: {all}");
        }
        assert_eq!(all.contains("1.00 of the residents' use kept on the card at first and 0."), kind == "rule", "{all}");
        assert_eq!(all.contains(&format!("{} sets changed by the rule beside {rounds} held rounds", host.ruled.unwrap())), kind == "rule", "{all}");
        // Of its own waves only.
        assert!(all.contains(if kind == "rule" { " split waves (25.0 %)" } else { " split waves (75.0 %)" }), "{all}");
    }
    Ok(())
}

#[test]
fn each_fault_fails_its_own_verdict() -> Result<()> {
    for (fault, failed, detail) in [
        (Fault::Width, 10..=10, "logits rows differ"),
        (Fault::Reject, 10..=10, "state parts differ, first fold"),
        (Fault::RejectQuiet, 10..=10, "1 of 2 state parts differ, first records"),
        (Fault::Neighbour, 6..=6, "sequence 1, round 0"),
        (Fault::Unheld, 10..=10, "the map changed while it was held"),
        (Fault::UnheldQuiet, 10..=10, "logits rows differ"),
        (Fault::Prefill, 10..=10, "the same prefill again"),
        (Fault::PrefillUnheld, 10..=10, "the map changed while it was held for the prefills"),
        // Only where a round leaves the map as it is: after its first change a control ends.
        (Fault::Again, 1..=10, "again on the same map"),
        (Fault::NoSwaps, 0..=0, "no swap was committed; the map never changed; a changed map never changed a bit"),
        (Fault::NoChange, 0..=0, "the map never changed; a changed map never changed a bit"),
        (Fault::Inert, 0..=0, "a changed map never changed a bit"),
        (Fault::AllKept, 0..=0, "no draft was rejected"),
        (Fault::NoneKept, 0..=0, "no draft was kept"),
        (Fault::NoShare, 0..=0, "the share never changed alone; the share alone never changed a bit"),
        (Fault::ShareWithSwap, 4..=4, "a swap came with the share"),
        (Fault::ShareUnheld, 2..=2, "the map changed while it was held"),
        (Fault::RuleNeverAlone, 0..=0, "the share never changed alone; the share alone never changed a bit"),
        (Fault::RuleUnheld, 2..=2, "the map changed while it was held"),
        (Fault::RuleUnheldQuiet, 1..=2, "differ"),
    ] {
        let (report, host) = run(fault)?;
        assert!(report.verdict().is_err(), "{fault:?} passed");
        let (proof, groups) = report.checks.iter().partition::<Vec<_>, _>(|check| check.name.contains("had something to find"));
        assert_eq!((groups.len(), proof.len()), (10, 4));
        assert!(failed.contains(&groups.iter().filter(|check| !check.pass).count()), "{fault:?}: {groups:#?}");
        let first = groups.iter().chain(&proof).find(|check| !check.pass).context("no failed check")?;
        assert!(first.detail.contains(detail), "{fault:?}: {}", first.detail);
        assert_eq!(host.open, 0, "{fault:?} left sequences open");
    }
    assert!(run(Fault::TransportDown).err().context("a broken transport passed")?.to_string().contains("transport"));
    Ok(())
}

/// Swaps change the map and its bits all the time, and yet a share that only the counters know is noticed.
#[test]
fn a_share_that_changes_no_bit_is_noticed_beside_swaps_that_do() -> Result<()> {
    for (fault, kind) in [(Fault::ShareInert, "the changing-share runs"), (Fault::RuleInert, "the rule runs")] {
        let (report, _) = run(fault)?;
        let failed = report.checks.iter().filter(|check| !check.pass).collect::<Vec<_>>();
        assert!(failed.len() == 1 && failed[0].name.starts_with(kind), "{fault:?}: {failed:#?}");
        // Nothing else is missing, so there were swaps, and shares that came alone.
        assert_eq!(failed[0].detail, "the share alone never changed a bit");
    }
    Ok(())
}

/// A new share may miss the few rows behind it. Then the controls go on to the next one.
#[test]
fn a_share_that_no_row_meets_is_followed_by_another() -> Result<()> {
    let (report, _) = run(Fault::RuleLate)?;
    report.verdict()?;
    let rule = &report.checks[13].name;
    assert!(rule.starts_with("the rule runs") && rule.contains("in 4 of 6 comparisons"), "{rule}");
    Ok(())
}

/// What the last check says, and the rounds of the groups under the rule.
fn ruled(fault: Fault) -> Result<(Report, usize)> {
    let (report, _) = run(fault)?;
    assert!(report.checks.len() == 14 && report.checks[..13].iter().all(|check| check.pass && check.gated && !check.not_shown), "{fault:?}: {report:#?}");
    assert!(report.checks[13].name.starts_with("the rule runs had something to find"));
    let rounds = report.checks[13].name.split(" kept rows of ").nth(1).and_then(|rest| rest.split(' ').next()).and_then(|n| n.parse().ok());
    Ok((report, rounds.context("no rounds")?))
}

/// The groups under the rule run again until it has decided on enough layers, and not once more.
#[test]
fn the_rule_gets_more_rounds_until_it_has_decided() -> Result<()> {
    let (report, once) = ruled(Fault::None)?;
    report.verdict()?;
    assert!(once <= 2 * ROWS && report.checks[13].name.contains("length of a trip to the Sparks known, 4 of 4 layers decided with it"), "{report:#?}");
    let (report, rounds) = ruled(Fault::RuleSlow)?;
    report.verdict()?;
    assert!(once < rounds && 3 * ROWS < rounds && rounds < MOST, "{rounds} rounds, {once} at once");
    // Its sets reach the upper limit, and count although they are of one layer.
    let (report, rounds) = ruled(Fault::RuleFew)?;
    report.verdict()?;
    assert_eq!(rounds, MOST);
    assert!(report.checks[13].name.contains("1 of 4 layers decided with it"));
    Ok(())
}

/// Two groups at their upper limit.
const MOST: usize = PROMPTS / GROUP * RULED_ROUNDS_PER_ROW * ROWS;

/// A rule that changes no set is neither a pass nor a fault, and the run says which of the three it is.
#[test]
fn a_rule_without_a_set_is_not_shown() -> Result<()> {
    let (_, once) = ruled(Fault::None)?;
    for (fault, rounds, why) in [
        (Fault::RuleIdle, once, "not shown: the rule had nothing to decide: it decided on 4 of 4 layers and changed no set"),
        (Fault::RuleUnknown, MOST, "not shown: the rule decided on no layer within 96 rounds for each group, with the length of a trip to the Sparks unknown"),
    ] {
        let (report, ran) = ruled(fault)?;
        let last = &report.checks[13];
        // Rounds vary with the map, which an idle rule leaves alone.
        assert!(if rounds == MOST { ran == MOST } else { ran <= 2 * ROWS }, "{fault:?}: {ran} rounds");
        assert!(!last.pass && last.gated && last.not_shown && last.detail == why, "{fault:?}: {last:#?}");
        assert!(last.name.contains(" 0 of them by the share alone") && last.name.contains(" 0 sets changed by the rule"), "{fault:?}: {}", last.name);
        assert!(report.failed().is_empty());
        let verdict = report.verdict().unwrap_err().to_string();
        assert!(verdict.contains("none of 14 checks failed, but 1 NOT SHOWN, which is no pass") && verdict.contains(why), "{verdict}");
        let directory = tempfile::tempdir()?;
        report.write(&directory.path().join("result.json"))?;
        assert_eq!(Report::read(&directory.path().join("result.json"))?.checks, report.checks);
    }
    Ok(())
}

/// What is wrong beside an idle rule is a fault, and the verdict says so.
#[test]
fn a_fault_beside_an_idle_rule_still_fails() -> Result<()> {
    for (beside, failed, detail) in [
        // Both groups, and then the last check.
        (Fault::Width, 3, "the rule changed no set"),
        (Fault::NoSwaps, 1, "no swap was committed; the map never changed; the rule changed no set"),
    ] {
        let (mut host, mut report) = (Host { beside: Some(beside), ..Host::new(Fault::RuleIdle, None) }, Report::new("test"));
        map_lossless(&mut host, &prompts(), ROWS, GROUP, &mut report)?;
        assert_eq!(report.failed(), report.checks[14 - failed..].iter().map(|check| check.name.as_str()).collect::<Vec<_>>(), "{beside:?}: {report:#?}");
        assert!(report.checks.iter().all(|check| !check.not_shown) && report.checks[13].detail == detail, "{beside:?}: {:#?}", report.checks[13]);
        assert!(report.verdict().unwrap_err().to_string().contains(&format!("{failed} of 14 checks failed")));
    }
    Ok(())
}

/// What only the single runs met says nothing about the grouped ones, and the other way round.
#[test]
fn single_and_grouped_runs_each_need_something_to_find() -> Result<()> {
    for (fault, detail) in [
        (Fault::NoSwaps, "no swap was committed; the map never changed; a changed map never changed a bit"),
        (Fault::NoChange, "the map never changed; a changed map never changed a bit"),
        (Fault::Inert, "a changed map never changed a bit"),
        (Fault::AllKept, "no draft was rejected"),
        (Fault::NoneKept, "no draft was kept"),
    ] {
        for (grouped, kind) in [(true, "the grouped runs"), (false, "the single runs")] {
            let (report, _) = run_with(fault, Some(grouped), GROUP)?;
            let failed = report.checks.iter().filter(|check| !check.pass).collect::<Vec<_>>();
            assert!(failed.len() == 1 && failed[0].name.starts_with(kind) && failed[0].detail == detail, "{fault:?} in {kind}: {failed:#?}");
            assert!(report.verdict().is_err());
        }
    }
    Ok(())
}

#[test]
fn a_launch_without_a_group_says_so_and_fails() -> Result<()> {
    let (report, _) = run_with(Fault::None, None, 1)?;
    // Four prompts alone with their proof, the missing groups, and the changing share and the rule on single prompts.
    assert_eq!(report.checks.len(), 16, "{:#?}", report.checks);
    assert!(report.checks.iter().enumerate().all(|(at, check)| check.pass == (at != 5)), "{:#?}", report.checks);
    assert_eq!(report.checks[5].detail, "no grouped run: nothing grouped was checked");
    assert!(report.verdict().is_err());
    Ok(())
}

/// The rule is the last to decide, and only once.
#[test]
fn the_rule_begins_only_behind_the_other_runs() -> Result<()> {
    let mut host = Host::new(Fault::None, None);
    assert!(host.rule(false).is_err() && host.rule(true).is_err(), "nothing has run yet");
    map_lossless(&mut host, &prompts(), ROWS, GROUP, &mut Report::new("test"))?;
    assert!(host.rule(false)?.sets > 0 && host.rule(true).is_err());
    assert!(map_lossless(&mut host, &prompts(), ROWS, GROUP, &mut Report::new("test")).is_err(), "a second check on the same launch");
    assert_eq!((host.open, host.held), (0, false));
    Ok(())
}

/// Whatever call fails, the map is let go, every sequence is closed, and the first error is the one that is returned.
#[test]
fn an_error_leaves_no_held_map_and_no_open_sequence() {
    let run = |fails| {
        let mut host = Host { fails, ..Host::new(Fault::None, None) };
        let result = map_lossless(&mut host, &prompts(), 6, GROUP, &mut Report::new("test"));
        assert!(!host.held && host.open == 0, "call {fails}: held {}, {} open", host.held, host.open);
        (result, host.calls)
    };
    let (whole, calls) = run(usize::MAX);
    whole.unwrap();
    assert!(calls > 200, "{calls} calls");
    for fails in 1..=calls {
        assert_eq!(run(fails).0.unwrap_err().root_cause().to_string(), format!("call {fails} fails"));
    }
}

#[test]
fn every_turn_asks_for_another_share_of_the_residents() {
    let resident = [0b1011_u64, 1 << 63];
    assert_eq!([0, 1, 2, 3, 4].map(|turn| resident.map(|word| share(turn, word))), [[0, 0], [0b1, 0], resident, [0b1010, 1 << 63], [0, 0]]);
}

#[test]
fn a_row_that_is_no_number_has_no_most_likely_token() {
    assert_eq!(most_likely(&[1.0, 3.0, 3.0, -2.0]).unwrap(), 1);
    assert!(most_likely(&[]).is_err() && most_likely(&[0.0, f32::NAN]).is_err() && most_likely(&[f32::INFINITY]).is_err());
}
