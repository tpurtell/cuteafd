//! Native NextN (DeepSeek-style MTP) draft cache over the shared [`DraftPagePool`]:
//! per-slot bindings, the pending row, canonical updates from accepted target
//! rows, chained proposals that never become canonical, and exact prefix
//! capture and restore. Host bookkeeping only: the family executor runs the
//! returned [`Row`]s and [`TailCopy`]s on its own stream, in the order given.
//!
//! Row `r` of a sequence consumes the target's final-normed hidden of position
//! `r` and the token at `r + 1`, at RoPE position `r`. A committed frontier `F`
//! is the target's: rows `0..F-1` hold records and row `F-1` is *pending*, its
//! hidden waiting in its page's sidecar until token `F` exists (the request's
//! next input). Every pending record is written from exactly those inputs, so
//! the cache after any mix of prefill chunks, speculative rounds, `k = 0`,
//! partial or full acceptance, and restores equals a teacher-forced cold pass.
//!
//! Chained rows (drafts 2..=depth) read the previous step's MTP output as their
//! hidden. They live in a provisional reservation that [`NextnPages::rewind`]
//! rolls back every round, accepted or not: they are never canonical, and the
//! accepted rows are recomputed from the target's hidden in the next update.
//! Captures copy the pending row's page even when it is full, since its record
//! is still written after the capture ([`DraftPagePool::capture_writable`]).
use anyhow::{ensure, Context, Result};
use cuteafd_engine::prefix::{DraftBinding, DraftPageAttachment, DraftPagePool, DraftReservation, TailCopy,
    DRAFT_PAGE_ROWS};
use cuteafd_engine::reserve::DraftDemand;

/// Where one row's hidden input comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Hidden {
    /// The pending hidden saved in this draft page's sidecar.
    Sidecar(u32),
    /// Row `n` of the caller's captured target hidden (final-normed).
    Target(usize),
    /// The previous chain step's MTP output of the same sequence.
    Feedback,
}

/// One NextN row: its inputs, RoPE position and record destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Row {
    pub slot: usize,
    pub position: usize,
    pub token: u32,
    pub hidden: Hidden,
    /// Physical record row: `page * 64 + offset` in the draft pool.
    pub destination: i64,
}

/// The pending row an update leaves: target hidden row `source` goes to `page`'s sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Pending {
    pub page: u32,
    pub source: usize,
}

/// One sequence's canonical catch-up: rows to run (in order), the attention page table
/// they read, then the new pending row. Finish with [`NextnPages::finish`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Update {
    pub slot: usize,
    pub rows: Vec<Row>,
    pub pages: Vec<i32>,
    pub pending: Pending,
    reservation: DraftReservation,
}

/// One sequence's provisional chain: destinations of draft rows 2..=depth.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Chain {
    pub slot: usize,
    /// The resolved pending row (step 0): position `F-1`, token = the anchor.
    pub first: Row,
    /// Record destinations of steps `1..depth`, at positions `F..F+depth-1`.
    pub provisional: Vec<i64>,
    /// Committed and provisional pages, for every step's attention.
    pub pages: Vec<i32>,
    reservation: Option<DraftReservation>,
}

impl Chain {
    /// Step `step >= 1`'s row: the previous step's token, the previous output as hidden.
    pub(crate) fn row(&self, step: usize, token: u32) -> Result<Row> {
        let destination = *self.provisional.get(step.checked_sub(1).context("chain step 0 is the pending row")?)
            .context("NextN chain step past its reservation")?;
        Ok(Row { slot: self.slot, position: self.first.position + step, token, hidden: Hidden::Feedback, destination })
    }

    pub(crate) fn depth(&self) -> usize { self.provisional.len() + 1 }
}

/// Every slot's NextN cache binding in one draft page pool.
pub(crate) struct NextnPages {
    pool: DraftPagePool,
    bindings: Vec<Option<DraftBinding>>,
    /// The chain depth `admit` reserves headroom for (one provisional block).
    depth: usize,
    /// Rows one update may carry (the executor's step capacity).
    capacity: usize,
}

fn destination(pages: &[i32], position: usize) -> Result<i64> {
    let page = *pages.get(position / DRAFT_PAGE_ROWS).context("NextN row past its pages")?;
    Ok(i64::from(page) * DRAFT_PAGE_ROWS as i64 + (position % DRAFT_PAGE_ROWS) as i64)
}

impl NextnPages {
    /// `tokens` pool rows (the target's KV pool), `slots` request slots, `context` rows,
    /// `layout` the record identity, `depth` the longest chain and `capacity` rows per step.
    pub(crate) fn new(tokens: usize, slots: usize, context: usize, layout: u64, depth: usize, capacity: usize)
        -> Result<Self> {
        ensure!(depth >= 1 && capacity >= 1, "NextN chain depth and step capacity are positive");
        Ok(Self { pool: DraftPagePool::new(tokens, slots, context, layout)?, bindings: vec![None; slots], depth,
            capacity })
    }

    pub(crate) fn capacity(&self) -> usize { self.pool.capacity() }
    #[cfg(test)]
    pub(crate) fn step_rows(&self) -> usize { self.capacity }

    fn binding(&self, slot: usize) -> Result<DraftBinding> {
        self.bindings.get(slot).copied().flatten().with_context(|| format!("NextN slot {slot} is not bound"))
    }

    /// The slot's committed frontier (the target rows its cache covers, pending row included).
    pub(crate) fn frontier(&self, slot: usize) -> Result<usize> { Ok(self.pool.frontier(self.binding(slot)?)?.1) }

    pub(crate) fn bound(&self, slot: usize) -> bool { self.bindings.get(slot).is_some_and(Option::is_some) }

    /// Drop the slot's binding. The caller drained every queued reader and writer of its pages.
    pub(crate) fn discard(&mut self, slot: usize) -> Result<()> {
        ensure!(slot < self.bindings.len(), "NextN slot {slot} outside admission");
        if let Some(binding) = self.bindings[slot].take() { self.pool.release(binding)?; }
        Ok(())
    }

    /// A fresh request: an empty cache at frontier 0.
    pub(crate) fn reset(&mut self, slot: usize) -> Result<()> {
        self.discard(slot)?;
        self.bindings[slot] = Some(self.pool.bind(slot, 0)?);
        Ok(())
    }

    /// Reserve the request's growth to `end` rows plus one chain block before it publishes.
    pub(crate) fn admit(&mut self, slot: usize, end: usize) -> Result<()> {
        let binding = self.binding(slot)?;
        Ok(self.pool.admit(binding, end, self.depth)?)
    }

    pub(crate) fn reservation(&self, slot: usize) -> Option<DraftDemand> {
        self.pool.reservation(self.binding(slot).ok()?, self.depth).ok()
    }
    pub(crate) fn admission(&self, origin: usize) -> DraftDemand {
        DraftDemand { origin, headroom: self.depth.div_ceil(DRAFT_PAGE_ROWS) + 1, held: 0 }
    }
    pub(crate) fn reservable(&self) -> usize { self.pool.reservable() }
    pub(crate) fn lifetime_rows(&self) -> usize { self.pool.lifetime_rows(self.depth) }

    pub(crate) fn quarantine(&mut self, slot: usize) -> Result<()> {
        let binding = self.binding(slot)?;
        Ok(self.pool.quarantine(binding)?)
    }

    /// The canonical catch-up of target rows `start..start + tokens.len()` (their input
    /// tokens, hidden rows `0..` of the caller's capture): resolve the pending row `start-1`
    /// with `tokens[0]`, run rows `start..` with their successors, and leave the last row
    /// pending. At most [`Self::step_rows`] rows; longer extents go block by block.
    pub(crate) fn update(&mut self, slot: usize, start: usize, tokens: &[u32]) -> Result<Update> {
        let binding = self.binding(slot)?;
        ensure!(!tokens.is_empty() && tokens.len() <= self.capacity,
            "NextN update of {} rows outside 1..={}", tokens.len(), self.capacity);
        ensure!(self.pool.frontier(binding)?.1 == start, "NextN update at {start} differs from the cache frontier");
        let committed = if start > 0 { Some(self.pool.committed_page_table(binding)?) } else { None };
        let reservation = self.pool.reserve(binding, start, tokens.len())?;
        let plan = (|| -> Result<Update> {
            let pages = self.pool.page_table(reservation)?;
            let mut rows = Vec::with_capacity(tokens.len());
            if let Some(committed) = committed {
                let position = start - 1;
                let page = committed[position / DRAFT_PAGE_ROWS] as u32;
                rows.push(Row { slot, position, token: tokens[0], hidden: Hidden::Sidecar(page),
                    destination: destination(&pages, position)? });
            }
            for (offset, &token) in tokens.iter().enumerate().skip(1) {
                let position = start + offset - 1;
                rows.push(Row { slot, position, token, hidden: Hidden::Target(offset - 1),
                    destination: destination(&pages, position)? });
            }
            let last = start + tokens.len() - 1;
            let pending = Pending { page: pages[last / DRAFT_PAGE_ROWS] as u32, source: tokens.len() - 1 };
            Ok(Update { slot, rows, pages, pending, reservation })
        })();
        if plan.is_err() { self.pool.commit(reservation, 0)?; }
        plan
    }

    /// Publish an update once its rows and sidecar write are enqueued (`ok`), or roll it back.
    pub(crate) fn finish(&mut self, update: Update, ok: bool) -> Result<()> {
        let rows = update.reservation.end() - update.reservation.start();
        Ok(self.pool.commit(update.reservation, if ok { rows } else { 0 })?)
    }

    /// A chain of `depth` drafts at the committed frontier `frontier` (the target's length):
    /// step 0 resolves the pending row with `anchor`; steps `1..depth` take provisional
    /// records, rolled back by [`Self::rewind`].
    pub(crate) fn chain(&mut self, slot: usize, frontier: usize, anchor: u32, depth: usize) -> Result<Chain> {
        let binding = self.binding(slot)?;
        ensure!((1..=self.depth).contains(&depth), "NextN chain depth {depth} outside 1..={}", self.depth);
        ensure!(frontier > 0 && self.pool.frontier(binding)?.1 == frontier,
            "NextN chain at {frontier} differs from the cache frontier (or has no pending row)");
        let committed = self.pool.committed_page_table(binding)?;
        let position = frontier - 1;
        let page = committed[position / DRAFT_PAGE_ROWS] as u32;
        let first = Row { slot, position, token: anchor, hidden: Hidden::Sidecar(page),
            destination: destination(&committed, position)? };
        if depth == 1 {
            return Ok(Chain { slot, first, provisional: Vec::new(), pages: committed, reservation: None });
        }
        let reservation = self.pool.reserve(binding, frontier, depth - 1)?;
        let provisional = self.pool.destinations(reservation).and_then(|d| Ok((d, self.pool.page_table(reservation)?)));
        match provisional {
            Ok((provisional, pages)) => Ok(Chain { slot, first, provisional, pages, reservation: Some(reservation) }),
            Err(error) => {
                self.pool.commit(reservation, 0)?;
                Err(error.into())
            }
        }
    }

    /// Roll the chain's provisional rows back. The caller ordered every reader of them first.
    pub(crate) fn rewind(&mut self, chain: Chain) -> Result<()> {
        if let Some(reservation) = chain.reservation { self.pool.commit(reservation, 0)?; }
        Ok(())
    }

    /// Retain the slot's cache at its committed frontier `len`: the returned copies (the
    /// pending row's page included) must run before the attachment is published.
    pub(crate) fn capture(&mut self, slot: usize, len: usize) -> Result<(DraftPageAttachment, Vec<TailCopy>)> {
        let binding = self.binding(slot)?;
        ensure!(len > 0 && self.pool.frontier(binding)?.1 == len, "NextN capture at {len} differs from the frontier");
        let (snapshot, copies) = self.pool.capture_writable(binding, len - 1)?;
        Ok((self.pool.attachment(snapshot)?, copies))
    }

    /// Abandon a capture whose copies failed before publication.
    pub(crate) fn abandon(&mut self, saved: &DraftPageAttachment) -> Result<()> {
        Ok(self.pool.release_snapshot(saved.snapshot)?)
    }

    pub(crate) fn valid(&self, saved: &DraftPageAttachment) -> bool { self.pool.check_attachment(saved).is_ok() }
    pub(crate) fn revocable(&self, saved: &DraftPageAttachment) -> bool {
        self.valid(saved) && self.pool.snapshot_revocable(saved.snapshot)
    }
    pub(crate) fn retain(&mut self, saved: &DraftPageAttachment) -> Result<()> {
        self.pool.check_attachment(saved)?;
        Ok(self.pool.retain_snapshot(saved.snapshot)?)
    }
    /// The caller retired every reader of the attachment.
    pub(crate) fn release(&mut self, saved: &DraftPageAttachment) -> Result<()> {
        self.pool.check_attachment(saved)?;
        Ok(self.pool.release_snapshot(saved.snapshot)?)
    }
    pub(crate) fn promote(&mut self, saved: &DraftPageAttachment) -> Result<DraftPageAttachment> {
        Ok(self.pool.promote(saved)?)
    }

    /// Restore `slot` to an exact attachment at the target frontier `frontier`: a private
    /// continuation whose copies (the pending row's page included) run before any producer.
    /// The caller drained the slot's previous binding; `finish_restore` unpins the source.
    pub(crate) fn restore(&mut self, slot: usize, saved: &DraftPageAttachment, frontier: usize)
        -> Result<Vec<TailCopy>> {
        ensure!(frontier > 0 && saved.origin == 0 && saved.frontier == frontier,
            "NextN restore at {frontier} differs from its attachment");
        ensure!(slot < self.bindings.len(), "NextN restore outside admitted slots");
        self.pool.check_attachment(saved)?;
        self.pool.pin_snapshot(saved.snapshot)?;
        let restored = self.discard(slot)
            .and_then(|()| Ok(self.pool.restore_writable(slot, saved.snapshot, frontier, frontier - 1)?));
        match restored {
            Ok((binding, copies)) => {
                self.bindings[slot] = Some(binding);
                Ok(copies)
            }
            Err(error) => {
                self.pool.unpin_snapshot(saved.snapshot)?;
                Err(error)
            }
        }
    }

    /// Unpin a restore's source once its copies retired.
    pub(crate) fn finish_restore(&mut self, saved: &DraftPageAttachment) -> Result<()> {
        Ok(self.pool.unpin_snapshot(saved.snapshot)?)
    }

    #[cfg(test)]
    pub(crate) fn free_pages(&self) -> usize { self.pool.free() }

    #[cfg(test)]
    pub(crate) fn committed_pages(&self, slot: usize) -> Result<Vec<i32>> {
        Ok(self.pool.committed_page_table(self.binding(slot)?)?)
    }
}

/// How a NextN cache's pages are ordered on its device: queue tail copies, and prove that
/// every queued reader and writer of the pages retired.
pub(crate) trait PageOrder {
    fn enqueue(&self, copies: &[TailCopy]) -> Result<()>;
    fn drain(&self) -> Result<()>;
}

/// Why a copy failed: its queue was refused (and the drain proved nothing is in flight),
/// or the drain itself failed, so queued work may still read or write its pages.
#[derive(Debug)]
enum CopyFailure {
    Retired(anyhow::Error),
    Unproven(anyhow::Error),
}

/// A NextN cache's bookkeeping ordered on its device. Pages are released or unpinned only
/// after a proven drain; after an unproven one, whatever queued work may still touch stays
/// held (a quarantined binding, a pinned source, an unreleased snapshot) until the pool goes.
pub(crate) struct NextnCache<O> {
    table: std::cell::RefCell<NextnPages>,
    order: O,
}

impl<O: PageOrder> NextnCache<O> {
    pub(crate) fn new(table: NextnPages, order: O) -> Self { Self { table: std::cell::RefCell::new(table), order } }

    pub(crate) fn table(&self) -> std::cell::RefMut<'_, NextnPages> { self.table.borrow_mut() }
    pub(crate) fn order(&self) -> &O { &self.order }

    fn copy(&self, copies: &[TailCopy]) -> std::result::Result<(), CopyFailure> {
        // Never publish or recycle a page before its queued copy retires, even on an error.
        let queued = self.order.enqueue(copies);
        match (queued, self.order.drain()) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) => Err(CopyFailure::Retired(error)),
            (queued, Err(error)) => Err(CopyFailure::Unproven(match queued {
                Ok(()) => error,
                Err(first) => first.context(format!("then the NextN drain failed: {error:#}")),
            })),
        }
    }

    /// Drop `slot`'s binding after its queued work retired; an unproven drain quarantines it.
    pub(crate) fn discard(&self, slot: usize) -> Result<()> {
        if let Err(error) = self.order.drain() {
            let mut table = self.table();
            if table.bound(slot) { table.quarantine(slot)?; }
            return Err(error.context(format!("NextN slot {slot} quarantined: its pages' drain failed")));
        }
        self.table().discard(slot)
    }

    /// A fresh request: an empty cache at frontier 0.
    pub(crate) fn reset(&self, slot: usize) -> Result<()> {
        self.discard(slot)?;
        self.table().reset(slot)
    }

    /// Retain `slot`'s cache at its frontier `len`, the pending page copied. A refused copy
    /// whose drain succeeded abandons the snapshot; an unproven drain keeps it held.
    pub(crate) fn capture(&self, slot: usize, len: usize) -> Result<DraftPageAttachment> {
        let (saved, copies) = self.table().capture(slot, len)?;
        match self.copy(&copies) {
            Ok(()) => Ok(saved),
            Err(CopyFailure::Retired(error)) => {
                self.table().abandon(&saved)?;
                Err(error)
            }
            Err(CopyFailure::Unproven(error)) =>
                Err(error.context("NextN capture destination held: its copy may still be in flight")),
        }
    }

    /// Restore `slot` to an exact attachment at the target frontier `frontier`. The source is
    /// unpinned once the copies provably retired; after an unproven drain it stays pinned and
    /// the new binding is quarantined.
    pub(crate) fn restore(&self, slot: usize, saved: &DraftPageAttachment, frontier: usize) -> Result<()> {
        // The slot's previous binding retires before its pages recycle.
        self.discard(slot)?;
        let copies = self.table().restore(slot, saved, frontier)?;
        match self.copy(&copies) {
            Ok(()) => self.table().finish_restore(saved),
            Err(CopyFailure::Retired(error)) => {
                self.table().finish_restore(saved)?;
                Err(error)
            }
            Err(CopyFailure::Unproven(error)) => {
                self.table().quarantine(slot)?;
                Err(error.context("NextN restore source kept pinned: its copy may still be in flight"))
            }
        }
    }

    /// Release a snapshot once its readers provably retired; otherwise keep it held.
    pub(crate) fn release(&self, saved: &DraftPageAttachment) -> Result<()> {
        self.order.drain()?;
        self.table().release(saved)
    }
}

#[cfg(test)]
pub(crate) mod host {
    //! A host model of NextN records for CPU tests of this protocol and its executors.
    use super::*;
    use std::collections::BTreeMap;

    /// A host model of one NextN cache: each written record is its `(hidden, token)` inputs,
    /// each sidecar a hidden. Target hidden of position `p` is `Target(p)`; chain feedback is
    /// tagged so a provisional record can never pass for a canonical one.
    #[derive(Default)]
    pub(crate) struct Model {
        pub(crate) records: BTreeMap<i64, (Source, u32, usize)>,
        pub(crate) sidecars: BTreeMap<u32, Source>,
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Source { Target(usize), Feedback(usize) }

    impl Model {
        /// Run an update whose capture holds target hidden rows `start..`.
        pub(crate) fn update(&mut self, pages: &mut NextnPages, slot: usize, start: usize, tokens: &[u32]) -> Result<()> {
            self.update_from(pages, slot, start, tokens, |n| Ok(Source::Target(start + n)))
        }

        /// An update whose capture row `n` (relative to `start`) holds `hidden(n)`.
        pub(crate) fn update_from(&mut self, pages: &mut NextnPages, slot: usize, start: usize, tokens: &[u32],
            hidden: impl Fn(usize) -> Result<Source>) -> Result<()> {
            let update = pages.update(slot, start, tokens)?;
            for row in &update.rows {
                let input = match row.hidden {
                    Hidden::Sidecar(page) => *self.sidecars.get(&page).context("sidecar never written")?,
                    Hidden::Target(n) => hidden(n)?,
                    Hidden::Feedback => unreachable!("updates never read feedback"),
                };
                self.records.insert(row.destination, (input, row.token, row.position));
            }
            self.sidecars.insert(update.pending.page, hidden(update.pending.source)?);
            pages.finish(update, true)
        }

        /// Draft `depth` tokens: drafts are `token + 1000 * step` (any proposal will do).
        pub(crate) fn draft(&mut self, pages: &mut NextnPages, slot: usize, frontier: usize, anchor: u32, depth: usize)
            -> Result<Vec<u32>> {
            let chain = pages.chain(slot, frontier, anchor, depth)?;
            let first = chain.first;
            let Hidden::Sidecar(page) = first.hidden else { panic!("step 0 reads the sidecar") };
            let hidden = *self.sidecars.get(&page).context("pending sidecar")?;
            self.records.insert(first.destination, (hidden, first.token, first.position));
            let mut drafts = vec![anchor + 1000];
            for step in 1..chain.depth() {
                let row = chain.row(step, drafts[step - 1])?;
                assert_eq!(row.hidden, Hidden::Feedback);
                self.records.insert(row.destination, (Source::Feedback(row.position), row.token, row.position));
                drafts.push(row.token + 1000);
            }
            pages.rewind(chain)?;
            Ok(drafts)
        }

        /// The canonical records of `slot` below its pending row, by position, through its pages.
        pub(crate) fn canonical(&self, pages: &NextnPages, slot: usize) -> Result<Vec<(Source, u32, usize)>> {
            let frontier = pages.frontier(slot)?;
            let table = pages.committed_pages(slot)?;
            (0..frontier.saturating_sub(1)).map(|position| {
                self.records.get(&destination(&table, position)?).copied().context("missing record")
            }).collect()
        }

        pub(crate) fn pending(&self, pages: &NextnPages, slot: usize) -> Result<Source> {
            let frontier = pages.frontier(slot)?;
            let table = pages.committed_pages(slot)?;
            Ok(*self.sidecars.get(&(table[(frontier - 1) / 64] as u32)).context("pending sidecar")?)
        }
    }

    /// The teacher-forced cold cache: row `r` reads target hidden `r` and token `r + 1`.
    pub(crate) fn cold(tokens: &[u32]) -> Vec<(Source, u32, usize)> {
        (0..tokens.len() - 1).map(|r| (Source::Target(r), tokens[r + 1], r)).collect()
    }

    pub(crate) fn tokens(n: usize) -> Vec<u32> { (0..n as u32).map(|t| 7 * t + 3).collect() }

}

#[cfg(test)]
mod tests {
    use super::{host::*, *};

    fn pages() -> NextnPages { NextnPages::new(64 * 64, 4, 8192, 11, 3, 64).unwrap() }

    /// Feed prompt chunks of `chunk` rows (blocks of the step capacity).
    fn prefill(model: &mut Model, pages: &mut NextnPages, slot: usize, prompt: &[u32], chunk: usize) -> Result<()> {
        pages.reset(slot)?;
        for start in (0..prompt.len()).step_by(chunk) {
            let end = (start + chunk).min(prompt.len());
            for block in (start..end).step_by(pages.step_rows()) {
                let last = (block + pages.step_rows()).min(end);
                model.update(pages, slot, block, &prompt[block..last])?;
            }
        }
        Ok(())
    }

    /// One speculative round over the true continuation `truth`: draft `depth`, keep the first
    /// `accepted` drafts (the verifier's choice), catch up the kept input rows.
    fn round(model: &mut Model, pages: &mut NextnPages, slot: usize, sequence: &mut Vec<u32>, truth: &[u32],
        depth: usize, accepted: usize) -> Result<()> {
        let frontier = sequence.len() - 1;
        let anchor = *sequence.last().unwrap();
        let drafts = model.draft(pages, slot, frontier, anchor, depth)?;
        assert_eq!(drafts.len(), depth);
        // Verify rows: the anchor and the drafts; kept = anchor + accepted drafts (the
        // verifier substitutes the true tokens), then the correction/bonus follows.
        let at = sequence.len();
        let kept: Vec<u32> = std::iter::once(anchor).chain(truth[at..at + accepted].iter().copied()).collect();
        model.update(pages, slot, frontier, &kept)?;
        sequence.extend_from_slice(&truth[at..at + accepted + 1]);
        assert_eq!(pages.frontier(slot)?, sequence.len() - 1);
        Ok(())
    }

    /// A fake device order: enqueues can be refused and drains fail from the `fail_drain`-th
    /// one on (counted from 0); every call is logged.
    struct Order {
        fail_enqueue: std::cell::Cell<bool>,
        fail_drain: std::cell::Cell<usize>,
        drains: std::cell::Cell<usize>,
        log: std::cell::RefCell<Vec<&'static str>>,
    }

    impl Default for Order {
        fn default() -> Self {
            Self { fail_enqueue: Default::default(), fail_drain: std::cell::Cell::new(usize::MAX),
                drains: Default::default(), log: Default::default() }
        }
    }

    impl Order {
        /// Fail every drain after the next `n`.
        fn fail_after(&self, n: usize) { self.fail_drain.set(self.drains.get() + n); }
        fn heal(&self) {
            self.fail_drain.set(usize::MAX);
            self.fail_enqueue.set(false);
        }
    }

    impl PageOrder for Order {
        fn enqueue(&self, _: &[TailCopy]) -> Result<()> {
            self.log.borrow_mut().push("enqueue");
            if self.fail_enqueue.get() { anyhow::bail!("enqueue refused") }
            Ok(())
        }
        fn drain(&self) -> Result<()> {
            self.log.borrow_mut().push("drain");
            let n = self.drains.get();
            self.drains.set(n + 1);
            if n >= self.fail_drain.get() { anyhow::bail!("drain failed") }
            Ok(())
        }
    }

    /// A cache with slot 1 prefilled to 100 rows.
    fn ordered() -> Result<NextnCache<Order>> {
        let cache = NextnCache::new(pages(), Order::default());
        let mut model = Model::default();
        cache.reset(1)?;
        model.update(&mut cache.table(), 1, 0, &tokens(64))?;
        model.update(&mut cache.table(), 1, 64, &tokens(100)[64..])?;
        Ok(cache)
    }

    /// Restore: a refused copy whose drain succeeded unpins the source; a failed copy drain
    /// keeps it pinned (never revocable) and quarantines the new binding, so neither the
    /// source nor the copy's destination is reused while the copy may be in flight.
    #[test]
    fn restore_keeps_the_source_pinned_until_its_copy_provably_retired() -> Result<()> {
        for (enqueue, drain) in [(false, false), (true, false), (false, true), (true, true)] {
            let case = format!("enqueue fails {enqueue}, copy drain fails {drain}");
            let cache = ordered()?;
            let saved = cache.capture(1, 100)?;
            cache.table().retain(&saved)?;
            let order = cache.order();
            order.log.borrow_mut().clear();
            order.fail_enqueue.set(enqueue);
            // The restore's leading drain of the slot's old binding succeeds; the copy's fails.
            if drain { order.fail_after(1); }
            assert_eq!(cache.restore(2, &saved, 100).is_ok(), !enqueue && !drain, "{case}");
            assert_eq!(order.log.borrow().as_slice(), ["drain", "enqueue", "drain"], "{case}");
            order.heal();
            assert_eq!(cache.table().revocable(&saved), !drain, "{case}: the source pin");
            assert!(cache.table().bound(2), "{case}");
            let free = cache.table().free_pages();
            // A quarantined binding keeps its pages through cleanup; a retired one returns them.
            cache.discard(2)?;
            assert_eq!(cache.table().free_pages() == free, drain, "{case}: the restored binding");
        }
        Ok(())
    }

    /// Capture: a refused copy whose drain succeeded abandons the snapshot; a failed drain
    /// keeps its destination pages held.
    #[test]
    fn capture_holds_its_destination_until_its_copy_provably_retired() -> Result<()> {
        for (enqueue, drain) in [(true, false), (false, true), (true, true)] {
            let cache = ordered()?;
            let free = cache.table().free_pages();
            cache.order().fail_enqueue.set(enqueue);
            if drain { cache.order().fail_after(0); }
            assert!(cache.capture(1, 100).is_err());
            assert_eq!(cache.table().free_pages() == free, !drain, "enqueue {enqueue} drain {drain}");
        }
        Ok(())
    }

    /// Discard drains before releasing; an unproven drain quarantines the binding (its pages
    /// and admission credit stay held, the slot cannot be rebound) instead of leaving it live.
    #[test]
    fn discard_releases_only_after_a_proven_drain() -> Result<()> {
        let cache = ordered()?;
        cache.order().log.borrow_mut().clear();
        let reservable = cache.table().reservable();
        cache.table().admit(1, 1000)?;
        assert!(cache.table().reservable() < reservable);
        cache.discard(1)?;
        assert_eq!(cache.order().log.borrow().as_slice(), ["drain"]);
        // Its pages and the admitted growth's credit all return.
        let bound = cache.table().bound(1);
        let capacity = cache.table().capacity();
        let reservable = cache.table().reservable();
        assert_eq!((bound, reservable), (false, capacity));
        let cache = ordered()?;
        let free = cache.table().free_pages();
        cache.order().fail_after(0);
        assert!(cache.discard(1).is_err());
        cache.order().heal();
        cache.discard(1)?;
        assert_eq!(cache.table().free_pages(), free, "quarantined pages survive cleanup");
        assert!(cache.reset(1).is_err(), "a quarantined slot is never rebound");
        Ok(())
    }

    /// k = 0, partial and full acceptance at every depth leave exactly the cold cache: the
    /// rejected tail is rewound and accepted rows are recomputed from target hidden.
    #[test]
    fn rounds_of_any_acceptance_equal_the_teacher_forced_cache() -> Result<()> {
        let truth = tokens(600);
        for depth in 1..=3 {
            for pattern in [vec![0usize], vec![depth], vec![1.min(depth), 0, depth, depth.saturating_sub(1)]] {
                let (mut model, mut pages) = (Model::default(), pages());
                let prompt = 61;
                prefill(&mut model, &mut pages, 2, &truth[..prompt], 64)?;
                // The prompt's first sampled token closes the prefill.
                let mut sequence = truth[..prompt + 1].to_vec();
                for (index, &accepted) in pattern.iter().cycle().take(90).enumerate() {
                    let accepted = accepted.min(depth);
                    round(&mut model, &mut pages, 2, &mut sequence, &truth, depth, accepted)
                        .with_context(|| format!("depth {depth} round {index}"))?;
                }
                let len = sequence.len() - 1;
                assert_eq!(model.canonical(&pages, 2)?, cold(&truth[..len]), "depth {depth} pattern {pattern:?}");
                assert_eq!(model.pending(&pages, 2)?, Source::Target(len - 1));
            }
        }
        Ok(())
    }

    /// Prefill chunks and step blocks of any width give the same cache.
    #[test]
    fn prefill_chunking_is_invisible() -> Result<()> {
        let prompt = tokens(300);
        let mut reference = None;
        for chunk in [1, 5, 63, 64, 65, 128, 300] {
            let (mut model, mut pages) = (Model::default(), pages());
            prefill(&mut model, &mut pages, 1, &prompt, chunk)?;
            assert_eq!(pages.frontier(1)?, 300);
            let records = model.canonical(&pages, 1)?;
            assert_eq!(records, cold(&prompt));
            assert_eq!(model.pending(&pages, 1)?, Source::Target(299));
            if let Some(reference) = &reference { assert_eq!(&records, reference, "chunk {chunk}"); }
            reference = Some(records);
        }
        Ok(())
    }

    /// Rewind returns every provisional page; nothing a chain wrote survives as committed.
    #[test]
    fn chains_never_grow_the_committed_cache() -> Result<()> {
        let (mut model, mut pages) = (Model::default(), pages());
        // 63 rows: the pending row ends page 0, so a chain of 3 needs a fresh page.
        prefill(&mut model, &mut pages, 0, &tokens(64), 64)?;
        let free = pages.reservable();
        let before = pages.committed_pages(0)?;
        let drafts = model.draft(&mut pages, 0, 64, 5, 3)?;
        assert_eq!(drafts, [1005, 2005, 3005]);
        assert_eq!((pages.frontier(0)?, pages.committed_pages(0)?, pages.reservable()), (64, before, free));
        // A depth outside the admitted block, a stale frontier or no pending row is refused.
        assert!(pages.chain(0, 64, 5, 4).is_err());
        assert!(pages.chain(0, 63, 5, 1).is_err());
        pages.reset(3)?;
        assert!(pages.chain(3, 0, 5, 1).is_err());
        // Refusals leave no reservation behind: a canonical update still lands at the frontier.
        model.update(&mut pages, 0, 64, &[5, 6])?;
        assert_eq!(pages.frontier(0)?, 66);
        Ok(())
    }

    /// A failed update rolls back: the frontier and pages are unchanged, the retry lands.
    #[test]
    fn a_failed_update_rolls_back() -> Result<()> {
        let (mut model, mut pages) = (Model::default(), pages());
        prefill(&mut model, &mut pages, 0, &tokens(70), 64)?;
        let before = (pages.frontier(0)?, pages.committed_pages(0)?, pages.reservable());
        let update = pages.update(0, 70, &tokens(64))?;
        assert_eq!(update.rows.len(), 64);
        pages.finish(update, false)?;
        assert_eq!((pages.frontier(0)?, pages.committed_pages(0)?, pages.reservable()), before);
        assert!(pages.update(0, 69, &[1]).is_err(), "a stale start is refused");
        assert!(pages.update(0, 70, &tokens(65)).is_err(), "past the step capacity");
        assert!(pages.update(0, 70, &[]).is_err());
        model.update(&mut pages, 0, 70, &[9])?;
        assert_eq!(pages.frontier(0)?, 71);
        Ok(())
    }

    /// A capture copies the pending row's page (records are still written after it); a restore
    /// continues privately and the restored cache drafts and updates exactly as the original.
    #[test]
    fn capture_and_restore_are_exact_and_private() -> Result<()> {
        for len in [64usize, 100, 128] {
            let (mut model, mut pages) = (Model::default(), pages());
            let truth = tokens(len + 40);
            prefill(&mut model, &mut pages, 0, &truth[..len], 64)?;
            let (saved, copies) = pages.capture(0, len)?;
            // The pending row's page is always a private copy, full or not.
            let pending_page = pages.committed_pages(0)?[(len - 1) / 64] as u32;
            assert!(copies.iter().any(|c| c.from == pending_page), "len {len}: {copies:?}");
            for copy in &copies {
                for row in 0..copy.rows {
                    let from = i64::from(copy.from) * 64 + row as i64;
                    if let Some(record) = model.records.get(&from).copied() {
                        model.records.insert(i64::from(copy.to) * 64 + row as i64, record);
                    }
                }
                if let Some(hidden) = model.sidecars.get(&copy.from).copied() { model.sidecars.insert(copy.to, hidden); }
            }
            pages.retain(&saved)?;
            // The live request moves on; its writes never reach the snapshot's pages.
            let mut live = truth[..len + 1].to_vec();
            round(&mut model, &mut pages, 0, &mut live, &truth, 3, 2)?;
            let restored_copies = pages.restore(1, &saved, len)?;
            for copy in &restored_copies {
                for row in 0..copy.rows {
                    let from = i64::from(copy.from) * 64 + row as i64;
                    if let Some(record) = model.records.get(&from).copied() {
                        model.records.insert(i64::from(copy.to) * 64 + row as i64, record);
                    }
                }
                if let Some(hidden) = model.sidecars.get(&copy.from).copied() { model.sidecars.insert(copy.to, hidden); }
            }
            pages.finish_restore(&saved)?;
            assert_eq!(model.canonical(&pages, 1)?, cold(&truth[..len]));
            assert_eq!(model.pending(&pages, 1)?, Source::Target(len - 1));
            // The restored request replays the same round and matches the original cache.
            let mut again = truth[..len + 1].to_vec();
            round(&mut model, &mut pages, 1, &mut again, &truth, 3, 2)?;
            assert_eq!(model.canonical(&pages, 1)?, model.canonical(&pages, 0)?);
            assert_eq!(model.canonical(&pages, 0)?, cold(&live[..live.len() - 1]));
            assert!(pages.restore(2, &saved, len + 1).is_err(), "a restore names its exact frontier");
            pages.discard(0)?;
            pages.discard(1)?;
            pages.release(&saved)?;
        }
        Ok(())
    }

    /// Admission credits the request's growth plus one chain block; discard frees everything.
    #[test]
    fn admission_reserves_growth_and_one_chain_block() -> Result<()> {
        let mut pages = pages();
        let total = pages.reservable();
        pages.reset(0)?;
        pages.admit(0, 200)?;
        let demand = pages.reservation(0).unwrap();
        assert_eq!((demand.origin, demand.headroom), (0, 2));
        assert_eq!(pages.admission(0), DraftDemand { origin: 0, headroom: 2, held: 0 });
        assert_eq!(total - pages.reservable(), 200usize.div_ceil(64) + 2);
        pages.discard(0)?;
        assert_eq!(pages.reservable(), total);
        assert!(pages.update(0, 0, &[1]).is_err(), "a discarded slot is unbound");
        Ok(())
    }
}
