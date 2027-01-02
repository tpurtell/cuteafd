//! When the card and when the Sparks were done with each decode wave of a layer they share (#1667), as the
//! [`Observation`]s of the balancing loop. Measures only, and only with `EXPERT_SWAP_BOUNDARY=on`.
//!
//! Each card writes the wave's sequence into host memory at the point where it would next wait for the Sparks
//! ([`Waves::card_done`]). Nothing waits for that word: the exchange worker looks for it in its loop, so all it knows
//! is an interval, from its last look without the word to its first look with it. The Sparks are done when the worker
//! publishes the landing, which is what the card waits for.
//!
//! Where that interval is long (the worker came late or was off its core), the order of the two is often certain all the
//! same. Then the observation says so with the end of the interval that is nearer to the landing: the distance between
//! card and Sparks is too small, but never on the wrong side. The landing has such an interval too, around its publication. Leaving such waves out would favour one side, as a pause of
//! the worker delays its landings.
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
/// With nothing else to do the worker first looks all the time for this long, and then every [`LOOK_EVERY`].
const LINGER: Duration = Duration::from_micros(200);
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

/// What an observation rests on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Told {
    Measured,
    /// Both came within one short interval: equal times.
    Tied,
    /// The order is certain, but a time is only a bound: the one nearer to the other side.
    Bounded,
    /// Both came between two looks that lie far apart: missing.
    Unordered,
    /// Still without the card's word [`LATEST_NS`] after the landing: missing.
    Overdue,
    /// Missing for another reason: a wave without a Spark route seen late, or one that was given up.
    Lost,
}

impl Told {
    /// In the swap trace.
    pub fn name(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Tied => "tied",
            Self::Bounded => "bounded",
            Self::Unordered => "unordered",
            Self::Overdue => "overdue",
            Self::Lost => "lost",
        }
    }
}

/// One wave that is no longer open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Finished {
    /// When it was closed.
    pub now_ns: u64,
    pub sequence: u32,
    pub wave: Observation,
    pub told: Told,
}

struct Open {
    wave: DecodeWave,
    slot: usize,
    sequence: u32,
    /// The card had handed over its routes.
    start_ns: u64,
    /// Right before and right after the landing was published.
    landed_ns: Option<(u64, u64)>,
    /// The last look at which a card wasn't done. `None`: it was done at the first, maybe before the start.
    looked_ns: Option<u64>,
    /// The first look at which every card was.
    done_ns: Option<u64>,
    /// After that look the Sparks' replies were still not all there.
    unanswered: bool,
}

impl Open {
    /// `None` while a time is still to come.
    fn finish(&self) -> Option<(Finish, Told)> {
        let done_ns = self.done_ns?;
        let since = |ns: u64| ns - self.start_ns;
        // Whether everything since the last look without the word is short against the wave.
        let short = |end_ns: u64| self.looked_ns.is_some_and(|looked_ns| (end_ns - looked_ns) * EXACT_PART <= since(end_ns));
        let card_ns = since(done_ns);
        if self.wave.spark_experts == 0 {
            // Such a wave goes through the exchange too, but its landing belongs to no expert.
            return Some(if short(done_ns) { (Finish::NoSparkRoute { card_ns }, Told::Measured) } else { (Finish::Missing, Told::Lost) });
        }
        // The card can see the landing from some moment between these two on. So the card is last if it was still out at a
        // look after `after_ns`, and the Sparks are if its word was there at a look before `before_ns`; the worker never
        // looks in between, and a word it first finds afterwards proves nothing.
        let (before_ns, after_ns) = self.landed_ns?;
        let card_out_ns = self.looked_ns.filter(|looked_ns| *looked_ns >= after_ns);
        if card_out_ns.is_none() && !self.unanswered {
            // From the last look without the word to the first with it or the landing, whichever is later.
            return Some(if short(done_ns.max(after_ns)) {
                (Finish::Both { card_ns: since(after_ns), spark_ns: since(after_ns) }, Told::Tied)
            } else {
                (Finish::Missing, Told::Unordered)
            });
        }
        // Always the end of the publication that is nearer to the card.
        let spark_ns = since(if card_out_ns.is_some() { after_ns } else { before_ns });
        let exact = |from_ns: u64, to_ns: u64| (to_ns - from_ns) * EXACT_PART <= card_ns.max(spark_ns);
        Some(if self.looked_ns.is_some_and(|looked_ns| exact(looked_ns, done_ns)) && exact(before_ns, after_ns) {
            (Finish::Both { card_ns, spark_ns }, Told::Measured)
        } else {
            (Finish::Both { card_ns: card_out_ns.map_or(card_ns, since), spark_ns }, Told::Bounded)
        })
    }

    fn closed(&self, now_ns: u64, (finish, told): (Finish, Told)) -> Finished {
        let DecodeWave { layer, rows, card_experts, spark_experts, .. } = self.wave;
        let wave = Observation { layer, rows, card_experts, spark_experts, finish };
        Finished { now_ns, sequence: self.sequence, wave, told }
    }
}

/// The exchange worker's open waves, at most one per return slot. Reads no clock while there is none.
#[derive(Default)]
pub struct FinishClock {
    open: Vec<Open>,
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) mock_ns: Option<u64>,
    /// Until the worker takes them.
    pub ready: Vec<Finished>,
}

impl FinishClock {
    fn now_ns(&self) -> u64 {
        #[cfg(any(test, feature = "test-support"))]
        if let Some(ns) = self.mock_ns { return ns; }
        now_ns()
    }

    pub fn posted(&mut self, wave: DecodeWave, slot: usize, sequence: u32, start_ns: u64) {
        #[cfg(any(test, feature = "test-support"))]
        let start_ns = self.mock_ns.unwrap_or(start_ns);
        self.give_up(start_ns, Told::Lost, |open| open.slot == slot);
        self.open.push(Open { wave, slot, sequence, start_ns, landed_ns: None, looked_ns: None, done_ns: None, unanswered: false });
    }

    /// `done(slot, sequence, cards)`: whether every card is done with that wave.
    pub fn look(&mut self, done: impl Fn(usize, u32, usize) -> bool) {
        if !self.open.is_empty() {
            #[cfg(any(test, feature = "test-support"))]
            if let Some(ns) = self.mock_ns { return self.look_at(|| ns, done); }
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
                open.looked_ns = Some(now);
            }
        }
        self.settle(now);
        self.give_up(now, Told::Overdue, |open| open.landed_ns.is_some_and(|(_, after_ns)| now.saturating_sub(after_ns) > LATEST_NS));
    }

    /// The worker asked for the replies of `sequence` after its last look, and not all were there.
    pub fn unanswered(&mut self, sequence: u32) {
        if let Some(open) = self.open.iter_mut().find(|open| open.sequence == sequence) {
            open.unanswered = open.done_ns.is_some();
        }
    }

    /// The time for [`Self::landed`], right before a landing is published; no clock is read while no wave is open.
    pub fn publishing(&self) -> u64 {
        if self.open.is_empty() { 0 } else { self.now_ns() }
    }

    /// Right after the landing of `sequence` was published.
    pub fn landed(&mut self, sequence: u32, before_ns: u64) {
        if !self.open.is_empty() {
            self.landed_at(sequence, before_ns, self.now_ns());
        }
    }

    fn landed_at(&mut self, sequence: u32, before_ns: u64, after_ns: u64) {
        if let Some(open) = self.open.iter_mut().find(|open| open.sequence == sequence) {
            open.landed_ns = Some((before_ns, after_ns));
        }
        self.settle(after_ns);
    }

    /// How long the worker keeps looking without a sleep although nothing is queued: a step's last layer has no wave
    /// behind it that would keep the worker awake, and only the waves in which the card is last would lose their time.
    pub fn linger(&self) -> Duration {
        if self.open.is_empty() { Duration::ZERO } else { LINGER }
    }

    /// How long it may sleep after that.
    pub fn nap(&self) -> Option<Duration> {
        (!self.open.is_empty()).then_some(LOOK_EVERY)
    }

    /// The worker ends: no word is looked for any more.
    pub fn stop(&mut self) {
        if !self.open.is_empty() {
            self.give_up(self.now_ns(), Told::Lost, |_| true);
        }
    }

    fn settle(&mut self, now: u64) {
        let ready = &mut self.ready;
        self.open.retain(|open| {
            let finish = open.finish();
            ready.extend(finish.map(|finish| open.closed(now, finish)));
            finish.is_none()
        });
    }

    fn give_up(&mut self, now: u64, told: Told, lost: impl Fn(&Open) -> bool) {
        let ready = &mut self.ready;
        self.open.retain(|open| {
            let lost = lost(open);
            if lost {
                ready.push(open.closed(now, (Finish::Missing, told)));
            }
            !lost
        });
    }
}

#[cfg(test)]
#[path = "finish_tests.rs"]
mod tests;
