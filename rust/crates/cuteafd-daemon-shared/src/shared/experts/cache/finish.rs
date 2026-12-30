//! When the card and when the Sparks were done with each decode wave of a layer they share (#1667), as the
//! [`Observation`]s of the balancing loop. Measures only, and only with `EXPERT_SWAP_BOUNDARY=on`.
//!
//! Each card writes the wave's sequence into host memory at the point where it would next wait for the Sparks
//! ([`Waves::card_done`]). Nothing waits for that word: the exchange worker looks for it in its loop, so all it knows
//! is an interval, from its last look without the word to its first look with it. The Sparks are done when the worker
//! publishes the landing, which is what the card waits for.
//!
//! [`Waves::card_done`]: crate::shared::spark_waves::Waves::card_done

use crate::shared::experts::pull::now_ns;
use cuteafd_core::expert_balance::{Finish, Observation};
use std::time::Duration;

/// A card's finish is known when the interval it lies in is at most this part of the wave's time.
const EXACT_PART: u64 = 4;
/// How long after the landing a card's finish is still looked for. No card needs that long for one decode layer; the
/// word of a wave the engine gave up never comes.
const LATEST_NS: u64 = 5_000_000;
/// With nothing else to do the worker looks this often.
const LOOK_EVERY: Duration = Duration::from_micros(10);

/// What a posted decode wave asks of either side.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeWave {
    /// Index into the layers that are balanced.
    pub layer: usize,
    pub rows: usize,
    /// Distinct experts.
    pub card_experts: usize,
    pub spark_experts: usize,
    /// Cards that write a word for it.
    pub cards: usize,
}

/// One wave that is no longer open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Finished {
    /// When it was closed.
    pub now_ns: u64,
    pub sequence: u32,
    pub wave: Observation,
    /// Still without the card's word [`LATEST_NS`] after its landing.
    pub overdue: bool,
}

struct Open {
    wave: DecodeWave,
    slot: usize,
    sequence: u32,
    /// The card had handed over its routes.
    start_ns: u64,
    landed_ns: Option<u64>,
    /// The last look at which a card wasn't done.
    looked_ns: u64,
    /// The first look at which every card was.
    done_ns: Option<u64>,
}

impl Open {
    /// `None` while a time is still to come.
    fn finish(&self) -> Option<Finish> {
        let done_ns = self.done_ns?;
        let exact = |wave_ns: u64| (done_ns - self.looked_ns) * EXACT_PART <= wave_ns;
        let card_ns = done_ns - self.start_ns;
        if self.wave.spark_experts == 0 {
            // Such a wave goes through the exchange too, but its landing belongs to no expert.
            return Some(if exact(card_ns) { Finish::NoSparkRoute { card_ns } } else { Finish::Missing });
        }
        let landed_ns = self.landed_ns?;
        let spark_ns = landed_ns - self.start_ns;
        let ordered = landed_ns <= self.looked_ns || done_ns < landed_ns;
        Some(if ordered && exact(card_ns.max(spark_ns)) { Finish::Both { card_ns, spark_ns } } else { Finish::Missing })
    }

    fn closed(&self, now_ns: u64, finish: Finish, overdue: bool) -> Finished {
        let DecodeWave { layer, rows, card_experts, spark_experts, .. } = self.wave;
        let wave = Observation { layer, rows, card_experts, spark_experts, finish };
        Finished { now_ns, sequence: self.sequence, wave, overdue }
    }
}

/// The exchange worker's open waves, at most one per return slot. Reads no clock while there is none.
#[derive(Default)]
pub struct FinishClock {
    open: Vec<Open>,
    /// Until the worker takes them.
    pub ready: Vec<Finished>,
}

impl FinishClock {
    pub fn posted(&mut self, wave: DecodeWave, slot: usize, sequence: u32, start_ns: u64) {
        self.give_up(start_ns, false, |open| open.slot == slot);
        self.open.push(Open { wave, slot, sequence, start_ns, landed_ns: None, looked_ns: start_ns, done_ns: None });
    }

    /// `done(slot, sequence, cards)`: whether every card is done with that wave.
    pub fn look(&mut self, done: impl Fn(usize, u32, usize) -> bool) {
        if !self.open.is_empty() {
            self.look_at(now_ns, done);
        }
    }

    fn look_at(&mut self, clock: impl Fn() -> u64, done: impl Fn(usize, u32, usize) -> bool) {
        // Read before the words: a word that isn't there now came later than this.
        let now = clock();
        for open in self.open.iter_mut().filter(|open| open.done_ns.is_none()) {
            if done(open.slot, open.sequence, open.wave.cards) {
                open.done_ns = Some(clock());
            } else {
                open.looked_ns = now;
            }
        }
        self.settle(now);
        self.give_up(now, true, |open| open.landed_ns.is_some_and(|landed_ns| now.saturating_sub(landed_ns) > LATEST_NS));
    }

    /// Right after the landing of `sequence` was published.
    pub fn landed(&mut self, sequence: u32) {
        if !self.open.is_empty() {
            self.landed_at(sequence, now_ns());
        }
    }

    fn landed_at(&mut self, sequence: u32, now: u64) {
        if let Some(open) = self.open.iter_mut().find(|open| open.sequence == sequence) {
            open.landed_ns = Some(now);
        }
        self.settle(now);
    }

    /// How long the worker may sleep although nothing is queued: a step's last layer has no wave behind it that would
    /// keep the worker looking, and only the waves in which the card is last would lose their time.
    pub fn nap(&self) -> Option<Duration> {
        (!self.open.is_empty()).then_some(LOOK_EVERY)
    }

    /// The worker ends: no word is looked for any more.
    pub fn stop(&mut self) {
        if !self.open.is_empty() {
            self.give_up(now_ns(), false, |_| true);
        }
    }

    fn settle(&mut self, now: u64) {
        let ready = &mut self.ready;
        self.open.retain(|open| {
            let finish = open.finish();
            ready.extend(finish.map(|finish| open.closed(now, finish, false)));
            finish.is_none()
        });
    }

    fn give_up(&mut self, now: u64, overdue: bool, lost: impl Fn(&Open) -> bool) {
        let ready = &mut self.ready;
        self.open.retain(|open| {
            let lost = lost(open);
            if lost {
                ready.push(open.closed(now, Finish::Missing, overdue));
            }
            !lost
        });
    }
}

#[cfg(test)]
#[path = "finish_tests.rs"]
mod tests;
