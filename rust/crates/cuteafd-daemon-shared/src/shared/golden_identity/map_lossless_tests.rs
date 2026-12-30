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
}

#[derive(Clone, Debug, Default)]
struct Sequence { third: bool, fold: u64, rows: Vec<u32>, capacity: usize }

struct Host {
    fault: Fault,
    /// What the experts compute with, and what the counters call it.
    map: u64,
    telemetry: OnlineCacheTelemetry,
    held: bool,
    ticks: usize,
    prefills: usize,
    /// The sequences of the last verify step before it.
    verified: Vec<Sequence>,
    drafts: usize,
    open: usize,
    opened: usize,
}

const VOCAB: u64 = 11;

fn mix(a: u64, b: u64) -> u64 { (a ^ b.wrapping_mul(0x9e37_79b9_7f4a_7c15)).rotate_left(23).wrapping_mul(0x100_0000_01b3) }

impl Host {
    fn new(fault: Fault) -> Self {
        Self { fault, map: 1, telemetry: OnlineCacheTelemetry { current_epoch: 1, ..Default::default() }, held: false, ticks: 0, prefills: 0, verified: Vec::new(), drafts: 0, open: 0, opened: 0 }
    }

    fn row(&self, s: &mut Sequence, token: u32) -> Vec<f32> {
        let map = if self.fault == Fault::Inert { 0 } else { self.map };
        s.fold = mix(mix(s.fold, u64::from(token)), map);
        s.rows.push(token);
        assert!(s.rows.len() <= s.capacity, "rows past the admitted pages");
        (0..VOCAB).map(|n| (mix(s.fold, n) % 1009) as f32).collect()
    }

    fn change(&mut self) {
        self.map += 1;
        if self.fault != Fault::UnheldQuiet || !self.held { self.telemetry.current_epoch += 1; }
    }

    /// The boundary of a step: every 17th has a swap that is ready, so some rounds change the map and some do not. A held map
    /// makes it wait.
    fn tick(&mut self) {
        self.ticks += 1;
        if self.fault == Fault::NoSwaps || self.ticks % 17 != 0 { return; }
        if self.held { self.telemetry.swaps_deferred_by_pin += 1; self.ticks -= 1; return; }
        self.telemetry.swaps_committed += 1;
        if self.fault != Fault::NoChange { self.change(); }
    }
}

impl Runner for Host {
    type Sequence = Sequence;
    fn open(&mut self, _: usize, capacity: usize) -> Result<Sequence> {
        self.open += 1;
        self.opened += 1;
        // The check opens a control last.
        Ok(Sequence { third: self.opened % 3 == 0, capacity, ..Default::default() })
    }
    fn prefill(&mut self, _: &mut Sequence, _: &[u32], _: usize, _: usize) -> Result<Rows> { anyhow::bail!("no plain prefill") }
    fn step(&mut self, s: &mut [(&mut Sequence, &[u32])], route: Route) -> Result<Rows> {
        assert!(route == Route::Served && s.len() == 1 && s[0].1.len() == 1, "serial decode is one row per step");
        let row = self.row(s[0].0, s[0].1[0]);
        if self.fault == Fault::Again && s[0].0.third { s[0].0.fold ^= 1; }
        self.tick();
        Ok(vec![row])
    }
    fn replayed(&self) -> u64 { 0 }
    fn state(&mut self, s: &Sequence) -> Result<Vec<Part>> {
        let part = |name: &str, value: String| Part { name: name.into(), sha256: value };
        Ok(vec![part("fold", s.fold.to_string()), part("records", format!("{:?}", s.rows))])
    }
    fn retain_on(&mut self, _: Tier) -> Result<()> { anyhow::bail!("no snapshots") }
    fn retain(&mut self, _: &Sequence, _: &[u32], _: &[f32]) -> Result<()> { anyhow::bail!("no snapshots") }
    fn restore(&mut self, _: usize, _: &[u32], _: usize) -> Result<(Sequence, usize, Option<Vec<f32>>)> { anyhow::bail!("no snapshots") }
    fn close(&mut self, _: Sequence) -> Result<()> { self.open -= 1; Ok(()) }
}

impl Drafting for Host {
    type Draft = Option<u32>;
    fn prefill_drafting(&mut self, s: &mut Sequence, draft: &mut Option<u32>, prompt: &[u32]) -> Result<Vec<f32>> {
        self.prefills += 1;
        if self.fault == Fault::Prefill { s.fold = self.prefills as u64; }
        let last = prompt.iter().map(|&token| self.row(s, token)).last().context("an empty prompt")?;
        *draft = Some(most_likely(&last)?);
        self.tick();
        if self.fault == Fault::PrefillUnheld { self.change(); }
        Ok(last)
    }
    fn draft_room(&self, _: &Sequence) -> Result<usize> { Ok(3) }
    /// What the model will say, from the first token that a drafter gets wrong on replaced by another.
    fn draft(&mut self, s: &mut [(&Sequence, &mut Option<u32>, usize)]) -> Result<Vec<Vec<u32>>> {
        assert!(self.held, "a draft while the map may change");
        let mut out = Vec::new();
        for (s, draft, depth) in s {
            let (mut ahead, mut next, mut tokens) = ((*s).clone(), draft.context("no token to draft from")?, Vec::new());
            ahead.capacity += *depth;
            let right = match self.fault { Fault::AllKept => *depth, Fault::NoneKept => 0, _ => self.drafts % 4 };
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
        self.verified = s.iter().map(|(s, _)| (**s).clone()).collect();
        let mut out = Rows::new();
        for (n, (s, tokens)) in s.iter_mut().enumerate() {
            let mut rows = tokens.iter().map(|&token| self.row(s, token)).collect::<Rows>();
            if self.fault == Fault::Width && tokens.len() > 1 || self.fault == Fault::Neighbour && n == 1 { rows[0][0] += 0.25; }
            out.extend(rows);
        }
        Ok(out)
    }
    fn commit_kept(&mut self, s: &mut [Kept<'_, Sequence, Option<u32>>]) -> Result<()> {
        for (kept, before) in s.iter_mut().zip(std::mem::take(&mut self.verified)) {
            *kept.sequence = before;
            for &token in &kept.rows[..kept.keep] { self.row(kept.sequence, token); }
            if kept.keep < kept.rows.len() {
                if self.fault == Fault::Reject { kept.sequence.fold ^= 1; }
                if self.fault == Fault::RejectQuiet { kept.sequence.rows[0] ^= 1; }
            }
            *kept.draft = Some(kept.next);
        }
        self.tick();
        if matches!(self.fault, Fault::Unheld | Fault::UnheldQuiet) { self.change(); }
        Ok(())
    }
    fn hold_map(&mut self, hold: bool) -> Result<()> {
        assert_ne!(self.held, hold, "holds do not nest here");
        self.held = hold;
        Ok(())
    }
    fn swaps(&mut self, commit: bool) -> Result<OnlineCacheTelemetry> {
        if commit { self.tick(); }
        self.telemetry.transport_down = self.fault == Fault::TransportDown && self.ticks > 20;
        Ok(self.telemetry)
    }
}

const GROUP: usize = 2;
const ROWS: usize = 24;

fn run(fault: Fault) -> Result<(Report, Host)> {
    let (mut host, mut report) = (Host::new(fault), Report::new("test"));
    let prompts = (0..4u32).map(|n| (0..9 + n).map(|at| (at * 5 + n) % VOCAB as u32).collect()).collect::<Vec<Vec<u32>>>();
    map_lossless(&mut host, &prompts, ROWS, GROUP, &mut report)?;
    Ok((report, host))
}

#[test]
fn an_exact_launch_passes_alone_and_in_groups() -> Result<()> {
    let (report, host) = run(Fault::None)?;
    report.verdict()?;
    // Four prompts alone, two groups, and whether that proves anything.
    assert_eq!((report.checks.len(), host.open, host.held), (7, 0, false));
    assert!(report.checks.iter().all(|check| check.gated && check.pass));
    let all = &report.checks[6].name;
    // Some rounds change the map and some leave it, so that the controls meet both.
    let number = |before: &str| all.split(before).nth(1).and_then(|rest| rest.split(' ').next()).and_then(|n| n.parse::<usize>().ok());
    let (rounds, changes) = (number(" kept rows of ").context("rounds")?, number("map changed after ").context("changes")?);
    assert!(0 < changes && changes < rounds, "{all}");
    // Every prompt decodes its rows twice. Each of the eight sequences has one control, whatever the number of map changes.
    assert!(all.contains(&format!("{} kept rows", 8 * ROWS)) && all.contains("in 8 of 8 sequences") && all.contains("rounds of up to 8 rows"), "{all}");
    Ok(())
}

#[test]
fn each_fault_fails_its_own_verdict() -> Result<()> {
    for (fault, failed, detail) in [
        (Fault::Width, 6..=6, "logits rows differ"),
        (Fault::Reject, 6..=6, "state parts differ, first fold"),
        (Fault::RejectQuiet, 6..=6, "1 of 2 state parts differ, first records"),
        (Fault::Neighbour, 2..=2, "sequence 1, round 0"),
        (Fault::Unheld, 6..=6, "the map changed while it was held"),
        (Fault::UnheldQuiet, 6..=6, "logits rows differ"),
        (Fault::Prefill, 6..=6, "the same prefill again"),
        (Fault::PrefillUnheld, 6..=6, "the map changed while it was held for the prefills"),
        // Only where a round leaves the map as it is: after its first change a control ends.
        (Fault::Again, 1..=6, "again on the same map"),
        (Fault::NoSwaps, 0..=0, "no swap was committed; the map never changed; a changed map never changed a bit"),
        (Fault::NoChange, 0..=0, "the map never changed; a changed map never changed a bit"),
        (Fault::Inert, 0..=0, "a changed map never changed a bit"),
        (Fault::AllKept, 0..=0, "no draft was rejected"),
        (Fault::NoneKept, 0..=0, "no draft was kept"),
    ] {
        let (report, host) = run(fault)?;
        assert!(report.verdict().is_err(), "{fault:?} passed");
        let (groups, proof) = report.checks.split_at(6);
        assert!(failed.contains(&groups.iter().filter(|check| !check.pass).count()), "{fault:?}: {groups:#?}");
        let first = groups.iter().chain(proof).find(|check| !check.pass).context("no failed check")?;
        assert!(first.detail.contains(detail), "{fault:?}: {}", first.detail);
        assert_eq!(host.open, 0, "{fault:?} left sequences open");
    }
    assert!(run(Fault::TransportDown).err().context("a broken transport passed")?.to_string().contains("transport"));
    Ok(())
}

#[test]
fn a_row_that_is_no_number_has_no_most_likely_token() {
    assert_eq!(most_likely(&[1.0, 3.0, 3.0, -2.0]).unwrap(), 1);
    assert!(most_likely(&[]).is_err() && most_likely(&[0.0, f32::NAN]).is_err() && most_likely(&[f32::INFINITY]).is_err());
}
