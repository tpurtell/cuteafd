//! GLM 5.3 / Mistral Large 4 open-page staging slots of BMS latent pages (#419 stage 1).
//!
//! A BMS writer stages each row of a request's open page into that request's slot of the
//! per-GPU open-page staging (`kv bms open pages`, `[slot][latent owner][64][512]` BF16). GLM
//! packs decode rows in `active` order and keeps no stable per-request device slot, so a BMS
//! launch hands each request one of the admitted [`DECODE_ROWS`](super::engine::DECODE_ROWS)
//! slots when it is admitted, and takes it back when the request releases its pages: prefill,
//! decode and every seal of the request use that one slot. Admission charges exactly
//! `DECODE_ROWS` slots, so a BMS launch serves at most that many sequences at once.
//!
//! The pool is the whole interface ([`BmsSlots::take`], [`BmsSlots::give`]); nothing else knows
//! how a slot is chosen.
use anyhow::{ensure, Result};
use std::cell::RefCell;
use std::rc::Rc;

/// The free open-page staging slots of one engine.
#[derive(Debug)]
pub(crate) struct BmsSlots {
    /// Free slots, the lowest taken first.
    free: Vec<usize>,
    slots: usize,
}

/// The engine's slot pool, shared with the page allocators of its goldens and benchmarks.
pub(crate) type SlotPool = Rc<RefCell<BmsSlots>>;

impl BmsSlots {
    /// A pool of `slots` slots, all free.
    pub(crate) fn new(slots: usize) -> Self {
        Self { free: (0..slots).rev().collect(), slots }
    }

    /// A shared pool of `slots` slots.
    pub(crate) fn pool(slots: usize) -> SlotPool { Rc::new(RefCell::new(Self::new(slots))) }

    /// Take a free slot; fails when every slot is held (more sequences than admission staged).
    pub(crate) fn take(&mut self) -> Result<usize> {
        self.free.pop().ok_or_else(|| anyhow::anyhow!(
            "every one of the {} BMS open-page staging slots is held: a BMS launch serves at most {} sequences at once",
            self.slots, self.slots))
    }

    /// Give `slot` back; a slot outside the pool or already free is refused.
    pub(crate) fn give(&mut self, slot: usize) -> Result<()> {
        ensure!(slot < self.slots && !self.free.contains(&slot), "BMS staging slot {slot} is not held");
        self.free.push(slot);
        Ok(())
    }

    /// Slots free now.
    #[cfg(test)]
    pub(crate) fn free(&self) -> usize { self.free.len() }
}

/// Take a slot from `pool`, if the engine has one (`None`: no BMS pages, no slot).
pub(crate) fn take(pool: Option<&SlotPool>) -> Result<Option<usize>> {
    pool.map(|pool| pool.borrow_mut().take()).transpose()
}

/// Give `slot` back to `pool`; logged, never fatal, since a release must still free its pages.
pub(crate) fn give(pool: Option<&SlotPool>, slot: Option<usize>) {
    let (Some(pool), Some(slot)) = (pool, slot) else { return };
    if let Err(error) = pool.borrow_mut().give(slot) {
        tracing::error!(%error, "releasing a GLM BMS staging slot");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slots_are_taken_once_and_come_back() {
        let pool = BmsSlots::pool(3);
        let taken: Vec<usize> = (0..3).map(|_| take(Some(&pool)).unwrap().unwrap()).collect();
        assert_eq!(taken, [0, 1, 2]);
        let error = take(Some(&pool)).unwrap_err().to_string();
        assert!(error.contains("every one of the 3 BMS open-page staging slots is held"), "{error}");
        give(Some(&pool), Some(1));
        assert_eq!(pool.borrow().free(), 1);
        assert_eq!(take(Some(&pool)).unwrap(), Some(1));
        // A slot given twice, or one the pool never had, is refused and the pool is unchanged.
        give(Some(&pool), Some(2));
        assert!(pool.borrow_mut().give(2).is_err() && pool.borrow_mut().give(3).is_err());
        assert_eq!(pool.borrow().free(), 1);
        // Without BMS pages there is no pool and no slot.
        assert_eq!(take(None).unwrap(), None);
        give(None, Some(0));
        give(Some(&pool), None);
        assert_eq!(pool.borrow().free(), 1);
    }
}
