//! BMS records on the machine of hashes: which rows a page is sealed from, when, and what the attention finds until then.
use super::*;
use crate::families::glm54::bms::{unit, window_commits, Part, UnitSeals};
use crate::shared::bms_seal::{commit_seals, BmsSeal, FROM_STAGING};
use cuteafd_core::MlaKvLayout;
use std::collections::HashSet;

const HISTORIES: usize = 78;
const LOOPED: usize = 26;

/// What lies next to the banks, and which pages have their final form.
#[derive(Default)]
pub(super) struct Open {
    /// By bank of open pages, request slot and row of the page.
    staged: HashMap<(usize, i32, i64), u64>,
    launch: Vec<u64>,
    /// Of the step's rows.
    slots: Vec<i32>,
    seals: UnitSeals,
    /// By records bank and page.
    sealed: HashSet<(usize, i64)>,
    /// The pages that a step may read before they have their final form: the last one of every sequence.
    last: HashSet<i64>,
}

impl Open {
    fn last_pages(window: &WindowPool, spans: &[Span<'_>], ends: &[usize]) -> Result<HashSet<i64>> {
        let mut out = HashSet::new();
        for (span, end) in spans.iter().zip(ends) {
            let last = (end - 1) / PAGE_ROWS;
            out.insert(i64::from(span.pages[last]));
            out.extend(window.pages(span.slot)?.filter(|page| page.logical == last).map(|page| i64::from(page.id)));
        }
        Ok(out)
    }

    pub(super) fn begin_unit(&mut self, window: &WindowPool, spans: &[Span<'_>], ends: &[usize]) -> Result<()> {
        let parts = spans.iter().zip(ends).map(|(span, &end)| Part { slot: span.slot, pages: span.pages, rows: span.start..span.start + span.rows, end }).collect::<Vec<_>>();
        (self.slots, self.seals) = unit(&parts, window)?;
        self.last = Self::last_pages(window, spans, ends)?;
        Ok(())
    }

    /// A page is read in its final form, and only a sequence's last one while it is open.
    pub(super) fn check(&self, bank: usize, slot: i64) -> Result<()> {
        let page = slot / PAGE_ROWS as i64;
        ensure!(self.sealed.contains(&(bank, page)) != self.last.contains(&page), "page {page} of bank {bank} is read {}",
            if self.last.contains(&page) { "sealed too early" } else { "before it is sealed" });
        Ok(())
    }
}

impl Banks {
    /// The writer's part for open pages, after the rows have gone into `bank`.
    pub(super) fn write_open(&mut self, bank: usize, staging: Buf, slots: &[i64]) -> Result<()> {
        let open = self.open.as_mut().context("no open pages")?;
        let Buf::OpenRows(to) = staging else { anyhow::bail!("{staging:?} are no open pages") };
        ensure!(open.slots.len() == slots.len(), "{} open slots for {} rows", open.slots.len(), slots.len());
        open.launch.clear();
        for (&slot, &request) in slots.iter().zip(&open.slots) {
            let (page, row) = (slot / PAGE_ROWS as i64, slot % PAGE_ROWS as i64);
            open.sealed.remove(&(bank, page));
            open.launch.push(self.records[&(bank, slot)]);
            if request >= 0 {
                open.staged.insert((to, request, row), self.records[&(bank, slot)]);
            } else {
                // Good for nothing until the seal.
                self.records.insert((bank, slot), 0);
            }
        }
        Ok(())
    }

    fn seal(&mut self, from: usize, bank: usize, seals: &[BmsSeal]) -> Result<()> {
        let open = self.open.as_mut().context("no open pages")?;
        for seal in seals {
            ensure!(seal.row == 0);
            for row in 0..PAGE_ROWS as i64 {
                let value = if seal.start == FROM_STAGING { open.staged.get(&(from, seal.slot, row)).copied() } else { open.launch.get((i64::from(seal.start) + row) as usize).copied() };
                self.records.insert((bank, i64::from(seal.unit) * PAGE_ROWS as i64 + row), value.context("a seal of rows nobody wrote")?);
            }
            open.sealed.insert((bank, i64::from(seal.unit)));
        }
        Ok(())
    }

    /// As [`super::super::bms::Bms::seal`] has it.
    pub(super) fn seal_unit(&mut self, bank: usize, second: bool, after: bool) -> Result<()> {
        let seals = &self.open.as_ref().context("no open pages")?.seals;
        let (seals, from) = if second { (&seals.window, HISTORIES + bank - LOOPED) } else { (&seals.history, bank) };
        let seals = seals.lists()[usize::from(after)].to_vec();
        self.seal(from, bank, &seals)
    }
}

impl Host {
    fn with_bms(slots: usize) -> Self {
        let mut host = Self::new(slots, 128);
        host.banks.open = Some(Open::default());
        host
    }

    pub(super) fn begin_open(&mut self, sizes: &[(usize, usize)]) -> Result<()> {
        let last = self.spans(sizes, |spans| {
            for span in spans { ensure!(span.start % PAGE_ROWS + span.rows <= PAGE_ROWS, "a step past the end of a page"); }
            Open::last_pages(&self.pool, spans, &spans.iter().map(|span| span.start + span.rows).collect::<Vec<_>>())
        })?;
        let open = self.banks.open.as_mut().context("no open pages")?;
        open.slots = sizes.iter().flat_map(|&(slot, rows)| std::iter::repeat_n(slot as i32, rows)).collect();
        open.last = last;
        Ok(())
    }

    pub(super) fn seal_committed(&mut self, slot: usize, before: usize) -> Result<()> {
        let history = commit_seals(slot as i32, &self.pages(slot), PAGE_ROWS, before, self.texts[slot].len())?;
        let windows = window_commits(&history, &self.pool)?;
        for bank in 0..HISTORIES { self.banks.seal(bank, bank, &history)?; }
        for n in 0..28 { self.banks.seal(HISTORIES + n, LOOPED + n, &windows)?; }
        Ok(())
    }

    /// Every record that may be read again is the model's, and in its final form if its page is full.
    fn check_records(&self) -> Result<()> {
        let open = self.banks.open.as_ref().context("no open pages")?;
        for (slot, text) in self.texts.iter().enumerate() {
            let pages = self.pages(slot);
            for logical in 0..106 {
                let second = (54..82).contains(&logical);
                let bank = if logical < 54 { logical } else { logical - 28 };
                let first = if second { text.len().saturating_sub(127) } else { 0 };
                for p in first..text.len() {
                    let page = if second { self.pool.pages(slot)?.find(|page| page.logical == p / PAGE_ROWS).context("a page is gone")?.id } else { pages[p / PAGE_ROWS] };
                    let at = i64::from(page) * PAGE_ROWS as i64 + (p % PAGE_ROWS) as i64;
                    ensure!(self.banks.records.get(&(bank, at)) == Some(&self.models[slot].records[logical][p]), "row {p} of slot {slot} in layer {logical}");
                    ensure!(open.sealed.contains(&(bank, i64::from(page))) == (p / PAGE_ROWS < text.len() / PAGE_ROWS), "page of row {p} of slot {slot} in layer {logical}");
                }
            }
        }
        Ok(())
    }
}

fn lists() -> [Schedule; 2] {
    let cfg = cfg().with_kv_cache(MlaKvLayout::I4m);
    let plan = LayerPlan::new(&cfg);
    [Schedule::new(&cfg, &plan, &TAPS), Schedule::prefill(&cfg, &plan, &TAPS)]
}

/// Prefill calls that begin and end anywhere, packed ones, and decode steps with drafts of which some are kept.
fn runs(decode: &Schedule, prefill: &Schedule, rounds: u64) -> Result<()> {
    let (mut host, mut random) = (Host::with_bms(3), Random(rounds));
    let text = |seed: u64, rows: usize| (0..rows as u64).map(|n| seed * 1000 + n).collect::<Vec<_>>();
    // Up to the end of a page, over several units, from inside a page over its end, and exactly up to its end.
    for (n, rows) in [64, 300, 37, 47].into_iter().enumerate() {
        let start = host.texts[0].len();
        let (out, _) = host.prefill(prefill, &[(0, text(n as u64, rows))], false, usize::MAX)?;
        ensure!(out == host.models[0].out[start..], "call {n}");
        host.check_records().with_context(|| format!("after call {n}"))?;
    }
    let (out, _) = host.prefill(prefill, &[(1, text(5, 64)), (2, text(6, 33))], false, usize::MAX)?;
    ensure!(out == [&host.models[1].out[..], &host.models[2].out[..]].concat(), "the packed prompts");
    host.check_records().context("after the packed prompts")?;
    for step in 0..rounds {
        let parts = (0..3).filter_map(|slot| {
            let at = host.texts[slot].len();
            let rows = random.below(PAGE_ROWS.min(1000 - at) - at % PAGE_ROWS + 1);
            (rows > 0).then(|| (slot, text(100 + step, rows)))
        }).collect::<Vec<_>>();
        if parts.is_empty() { continue; }
        let planes = host.step(&decode.ops, &parts, parts.iter().map(|(_, tokens)| tokens.len()).sum())?;
        let mut row = 0;
        for (slot, tokens) in &parts {
            let start = host.texts[*slot].len();
            // Often all of them, so that pages fill up.
            let kept = if random.below(2) == 0 { tokens.len() } else { random.below(tokens.len() + 1) };
            host.commit(*slot, &tokens[..kept])?;
            for n in 0..kept { ensure!(planes.row(row + n) == host.models[*slot].out[start + n], "step {step} slot {slot}"); }
            row += tokens.len();
        }
        host.check_records().with_context(|| format!("after step {step}"))?;
    }
    Ok(())
}

#[test]
fn pages_are_sealed_from_the_rows_of_the_model() {
    let [decode, prefill] = lists();
    runs(&decode, &prefill, 24).unwrap();
}

#[test]
fn wrong_seals_are_noticed() {
    let [decode, prefill] = lists();
    let seals = prefill.ops.iter().enumerate().filter(|(_, op)| matches!(op, Op::Seal { .. })).map(|(n, _)| n).collect::<Vec<_>>();
    // Before the attention and after it, once for each bank of the history and of the windows.
    assert_eq!(seals.len(), 2 * (HISTORIES + 28));
    assert!(!decode.seals() && prefill.seals());
    for &at in &seals {
        let mut without = prefill.clone();
        // Another one twice, so that the layers' ranges stay as they are.
        without.ops[at] = prefill.ops[if at == seals[0] { seals[1] } else { seals[0] }].clone();
        assert!(runs(&decode, &without, 0).is_err(), "nobody misses {:?}", prefill.ops[at]);
    }
    // The page with which a call ends takes its final form right after the first cycle's attention.
    let mut early = prefill.clone();
    let find = |wanted: Op| prefill.ops.iter().position(|op| *op == wanted).unwrap();
    let (first, last) = (find(Op::Seal { bank: 26, second: false, after: false }), find(Op::Seal { bank: 26, second: false, after: true }));
    assert!(matches!(prefill.ops[first + 1], Op::Program { kernel: Kernel::Attention, .. }));
    early.ops[first + 2..=last].rotate_right(1);
    let error = format!("{:#}", runs(&decode, &early, 0).unwrap_err());
    assert!(error.contains("of bank 26 is read sealed too early"), "{error}");
    // The last bank of the history and the first one of the windows in one place.
    let mut open = prefill.clone();
    for op in &mut open.ops {
        if let Op::Program { kernel: Kernel::RankPack, pointers, .. } = op {
            for (_, buf) in pointers { if *buf == Buf::OpenRows(77) { *buf = Buf::OpenRows(78); } }
        }
    }
    assert!(runs(&decode, &open, 0).is_err(), "rows in another bank's open page");
}
