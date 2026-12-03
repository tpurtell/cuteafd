//! Receive-plane reuse on the resident pair.
//!
//! A push writes into the other GPU's receive slot, so the previous reader of
//! that slot on the other GPU must have finished first. That reader is ordered
//! before the push without a fence when the reader's GPU queued a later push
//! of its own behind the read and the pushing GPU waited on that push before
//! pushing again: stream order, then the device-side wait. A section therefore
//! needs a bilateral fence only when a rank pushes, before its first wait in
//! the section, into a slot its peer read after the peer's own last push.
//! Every section below states its exchange operations in each rank's stream
//! order; the ledger keeps, per rank, the slots read since that rank's last
//! push (its uncovered reads) and fences exactly when such a push would land.
use anyhow::{Result, ensure};
use cuteafd_loader::families::ernie55_flash::execution::PairTransportAdmission as Slots;

/// One exchange operation on a rank's stream, by receive slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Op {
    /// Copy into the peer's receive slot and publish its next sequence.
    Push(usize),
    /// Device-side wait for the peer's next push into this rank's slot.
    Wait(usize),
    /// A queued reader of this rank's own receive slot.
    Read(usize),
}
use Op::{Push, Read, Wait};

/// Entry embedding halves. The OUTPUT plane holds exactly the BF16 half
/// columns of every mHC copy (`rows * 4 * 2048 * 2`).
pub(super) const BEGIN_SLOT: usize = Slots::OUTPUT;
/// HCA attention: the F32 VHA z meet, then the F32 output projection meet.
pub(super) const ATTENTION_SLOTS: [usize; 2] = [Slots::VHA, Slots::OUTPUT];
/// The dense FFN down-projection meet.
pub(super) const DENSE_SLOT: usize = Slots::OUTPUT;
/// Routed layer: the shared-expert K-split meet, then the routed latent sum.
/// The shared meet takes the VHA plane (it holds `rows * 4096 * 4` with room
/// to spare) so that neither the attention before it nor the attention after
/// it pushes first into a plane the peer has just read.
pub(super) const ROUTED_SLOTS: [usize; 2] = [Slots::VHA, Slots::LATENT];

/// One section's exchange operations, in each rank's stream order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub ranks: [&'static [Op]; 2],
}

const BEGIN_OPS: &[Op] = &[Push(BEGIN_SLOT), Wait(BEGIN_SLOT), Read(BEGIN_SLOT)];
const HCA_OPS: &[Op] = &[
    Push(ATTENTION_SLOTS[0]), Wait(ATTENTION_SLOTS[0]), Read(ATTENTION_SLOTS[0]),
    Push(ATTENTION_SLOTS[1]), Wait(ATTENTION_SLOTS[1]), Read(ATTENTION_SLOTS[1]),
];
const MLA_OWNER_OPS: &[Op] = &[Push(ATTENTION_SLOTS[1])];
const MLA_PEER_OPS: &[Op] = &[Wait(ATTENTION_SLOTS[1]), Read(ATTENTION_SLOTS[1])];
const DENSE_OPS: &[Op] = &[Push(DENSE_SLOT), Wait(DENSE_SLOT), Read(DENSE_SLOT)];
const ROUTED_OPS: &[Op] = &[
    Push(ROUTED_SLOTS[0]), Wait(ROUTED_SLOTS[0]), Read(ROUTED_SLOTS[0]),
    Push(ROUTED_SLOTS[1]), Wait(ROUTED_SLOTS[1]), Read(ROUTED_SLOTS[1]),
];

impl Shape {
    /// `begin_resident`: both ranks swap their embedding column halves.
    pub const BEGIN: Self = Self { ranks: [BEGIN_OPS; 2] };
    /// `ordinary_attention` on an HCA layer: two F32 meets.
    pub const HCA: Self = Self { ranks: [HCA_OPS; 2] };
    /// `ordinary_local_ffn` on the pair.
    pub const DENSE: Self = Self { ranks: [DENSE_OPS; 2] };
    /// `ordinary_resident_pair_ffn`: shared meet, then latent meet.
    pub const ROUTED: Self = Self { ranks: [ROUTED_OPS; 2] };

    /// `ordinary_attention` on an MLA layer: only the owner publishes its
    /// BF16 delta; the peer waits and its mHC post reads the plane in place.
    pub fn mla(owner: usize) -> Result<Self> {
        ensure!(owner < 2, "ERNIE MLA owner rank {owner}");
        let mut ranks = [MLA_PEER_OPS; 2];
        ranks[owner] = MLA_OWNER_OPS;
        Ok(Self { ranks })
    }

    /// Each wait matches one push of this section on the other rank, every
    /// read follows its slot's wait, and a slot is pushed at most once per
    /// rank (so a read inside the section never meets a second push of it).
    fn validate(&self) -> Result<()> {
        for rank in 0..2 {
            let (mine, theirs) = (self.ranks[rank], self.ranks[1 - rank]);
            let mut pushed = 0u8;
            let mut waited = 0u8;
            for op in mine {
                let (Push(slot) | Wait(slot) | Read(slot)) = *op;
                ensure!(slot < 8, "ERNIE pair receive slot {slot}");
                let bit = 1 << slot;
                match op {
                    Push(_) => { ensure!(pushed & bit == 0, "ERNIE pair section pushes slot {slot} twice"); pushed |= bit; }
                    Wait(_) => {
                        ensure!(waited & bit == 0 && theirs.contains(&Push(slot)),
                            "ERNIE pair section wait on slot {slot} has no single matching push");
                        waited |= bit;
                    }
                    Read(_) => ensure!(waited & bit != 0, "ERNIE pair section reads slot {slot} before its wait"),
                }
            }
            ensure!(theirs.iter().all(|op| !matches!(op, Push(s) if waited & (1 << s) == 0)),
                "ERNIE pair section push has no matching wait");
        }
        Ok(())
    }

    /// Slots `rank` pushes before its first wait in this section.
    fn leading_pushes(&self, rank: usize) -> u8 {
        self.ranks[rank].iter().take_while(|op| !matches!(op, Wait(_)))
            .fold(0, |mask, op| match op { Push(slot) => mask | 1 << slot, _ => mask })
    }

    /// `rank`'s uncovered reads after this section. A rank that pushes covers
    /// every read before its last push: the peer waits on that push in this
    /// section, before any later push of its own.
    fn tail(&self, rank: usize, before: u8) -> u8 {
        let ops = self.ranks[rank];
        let reads = |ops: &[Op]| ops.iter().fold(0, |mask, op| match op { Read(slot) => mask | 1 << slot, _ => mask });
        match ops.iter().rposition(|op| matches!(op, Push(_))) {
            Some(last) => reads(&ops[last + 1..]),
            None => before | reads(ops),
        }
    }
}

/// Per rank, the receive slots read since that rank's last covered push.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Ledger {
    tails: [u8; 2],
}

const UNKNOWN: u8 = u8::MAX;

impl Ledger {
    /// Nothing is known about earlier exchange users: the first section fences.
    pub fn new() -> Self {
        Self { tails: [UNKNOWN; 2] }
    }

    /// Another owner (the draft wave) used the planes: forget what is covered.
    pub fn forget(&mut self) {
        self.tails = [UNKNOWN; 2];
    }

    /// Whether anything is uncovered (a fence is the only safe entry for an
    /// exchange user the ledger does not model).
    pub fn dirty(&self) -> bool {
        self.tails != [0; 2]
    }

    /// A bilateral fence orders every queued reader before both streams' next work.
    pub fn fenced(&mut self) {
        self.tails = [0; 2];
    }

    /// Record `shape` as the next section. Returns whether a bilateral fence
    /// must be queued on both streams before any of its work; the recorded
    /// state already includes that fence.
    pub fn enter(&mut self, shape: &Shape) -> Result<bool> {
        shape.validate()?;
        let fence = (0..2).any(|rank| shape.leading_pushes(rank) & self.tails[1 - rank] != 0);
        if fence {
            self.fenced();
        }
        self.tails = [shape.tail(0, self.tails[0]), shape.tail(1, self.tails[1])];
        Ok(fence)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::prefill_pipeline::{FfnRoute, Step, prefill_schedule, sequence_units};
    use cuteafd_loader::families::ernie55_flash::Ernie55FlashConfig;

    fn cfg() -> Result<Ernie55FlashConfig> {
        Ernie55FlashConfig::from_hf(&serde_json::from_str(include_str!(
            "../../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"))?)
    }

    fn attention(cfg: &Ernie55FlashConfig, layer: usize) -> Result<Shape> {
        match cfg.mla_owner(layer, 2) { Some(owner) => Shape::mla(owner), None => Ok(Shape::HCA) }
    }

    fn ffn(cfg: &Ernie55FlashConfig, layer: usize) -> Shape {
        if layer < cfg.first_dense { Shape::DENSE } else { Shape::ROUTED }
    }

    /// Independent happens-before check with vector clocks. Each op carries
    /// the newest op index of each rank ordered before it (stream order, a
    /// push before its matching wait, a fence). A push into the peer's slot
    /// must follow the peer's last queued read of that slot. Sections are
    /// queued in host order, so every earlier section's reads are recorded.
    #[derive(Default)]
    struct Clocks {
        clock: [[usize; 2]; 2],
        index: [usize; 2],
        published: std::collections::HashMap<(usize, usize), std::collections::VecDeque<[usize; 2]>>,
        last_read: [[Option<usize>; 8]; 2],
        races: Vec<String>,
    }

    impl Clocks {
        fn op(&mut self, rank: usize, op: Op) {
            self.index[rank] += 1;
            self.clock[rank][rank] = self.index[rank];
            match op {
                Push(slot) => {
                    if let Some(read) = self.last_read[1 - rank][slot].filter(|&read| self.clock[rank][1 - rank] < read) {
                        self.races.push(format!("rank {rank} push into slot {slot} races peer read #{read}"));
                    }
                    self.published.entry((rank, slot)).or_default().push_back(self.clock[rank]);
                }
                Wait(slot) => {
                    let push = self.published.get_mut(&(1 - rank, slot)).and_then(|q| q.pop_front())
                        .expect("every modeled wait has a queued push");
                    for r in 0..2 { self.clock[rank][r] = self.clock[rank][r].max(push[r]); }
                }
                Read(slot) => self.last_read[rank][slot] = Some(self.index[rank]),
            }
        }

        fn fence(&mut self) {
            let joined = [self.clock[0][0].max(self.clock[1][0]), self.clock[0][1].max(self.clock[1][1])];
            self.clock = [joined; 2];
        }

        /// Run both ranks' ops; a wait runs once its matching push is queued.
        fn section(&mut self, shape: &Shape) {
            let mut at = [0; 2];
            while at[0] < shape.ranks[0].len() || at[1] < shape.ranks[1].len() {
                let mut progressed = false;
                for r in 0..2 {
                    while let Some(&op) = shape.ranks[r].get(at[r]) {
                        let blocked = matches!(op, Wait(slot)
                            if self.published.get(&(1 - r, slot)).is_none_or(|q| q.is_empty()));
                        if blocked { break; }
                        self.op(r, op);
                        at[r] += 1;
                        progressed = true;
                    }
                }
                assert!(progressed, "modeled section deadlocks");
            }
        }
    }

    /// What the pair queues on its two streams.
    enum Event { Section(Shape), Fence }

    fn hazards(events: &[Event]) -> Vec<String> {
        let mut clocks = Clocks::default();
        for event in events {
            match event {
                Event::Fence => clocks.fence(),
                Event::Section(shape) => clocks.section(shape),
            }
        }
        clocks.races
    }

    impl Shape {
        /// The draft wave's own embedding swap on the VHA plane (`wave::pair`),
        /// an exchange user the ledger does not model.
        const DRAFT_ENTRY: Self = Self { ranks: [&[Push(Slots::VHA), Wait(Slots::VHA), Read(Slots::VHA)]; 2] };
    }

    /// The pair's own placement of fences around `sections`.
    fn with_ledger(ledger: &mut Ledger, sections: impl IntoIterator<Item = Option<Shape>>) -> Result<(Vec<Event>, usize)> {
        let mut events = Vec::new();
        let mut fences = 0;
        for section in sections {
            match section {
                Some(shape) => {
                    if ledger.enter(&shape)? { events.push(Event::Fence); fences += 1; }
                    events.push(Event::Section(shape));
                }
                None => {
                    if ledger.dirty() { events.push(Event::Fence); fences += 1; }
                    events.push(Event::Section(Shape::DRAFT_ENTRY));
                    ledger.forget();
                }
            }
        }
        Ok((events, fences))
    }

    fn pass(cfg: &Ernie55FlashConfig) -> Result<Vec<Option<Shape>>> {
        let mut out = vec![Some(Shape::BEGIN)];
        for layer in 0..cfg.layers {
            out.push(Some(attention(cfg, layer)?));
            out.push(Some(ffn(cfg, layer)));
        }
        Ok(out)
    }

    #[test]
    fn every_pair_section_shape_is_matched() -> Result<()> {
        let cfg = cfg()?;
        for shape in [Shape::BEGIN, Shape::HCA, Shape::DENSE, Shape::ROUTED, Shape::mla(0)?, Shape::mla(1)?] {
            shape.validate()?;
        }
        assert!(Shape::mla(2).is_err());
        assert!(Shape { ranks: [&[Push(0)], &[]] }.validate().is_err());
        assert!(Shape { ranks: [&[Push(0), Push(0)], &[Wait(0), Wait(0)]] }.validate().is_err());
        assert!(Shape { ranks: [&[Push(0)], &[Read(0), Wait(0)]] }.validate().is_err());
        assert_eq!((cfg.layers, cfg.first_dense, cfg.mla_layers().len()), (43, 1, 6));
        Ok(())
    }

    /// The old order fenced all 87 sections of a decode pass; the ledger keeps
    /// the one at the dense layer plus the entry after an unmodeled owner, and
    /// the independent happens-before check finds no receive-plane race.
    #[test]
    fn decode_passes_keep_only_needed_fences_and_no_receive_race() -> Result<()> {
        let cfg = cfg()?;
        let one = pass(&cfg)?;
        assert_eq!(one.len(), 87);
        let mut ledger = Ledger::new();
        let mut sections = one.clone();
        sections.extend(one.clone());
        sections.push(None);
        sections.extend(one.clone());
        let (events, fences) = with_ledger(&mut ledger, sections)?;
        // Pass 1: entry (nothing known) and the dense layer. Pass 2: the
        // dense layer. Draft wave: one fence before an unmodeled owner.
        // Pass 3: entry after that owner and the dense layer.
        assert_eq!(fences, 2 + 1 + 1 + 2);
        assert_eq!(hazards(&events), Vec::<String>::new());
        Ok(())
    }

    /// The check is not vacuous: without any fence the same passes race.
    #[test]
    fn receive_race_check_detects_missing_fences() -> Result<()> {
        let cfg = cfg()?;
        let events = pass(&cfg)?.into_iter().flatten().map(Event::Section).collect::<Vec<_>>();
        let found = hazards(&events);
        assert!(!found.is_empty());
        // The old placement (a fence after every section) is race free too.
        let mut fenced = Vec::new();
        for shape in pass(&cfg)?.into_iter().flatten() { fenced.push(Event::Section(shape)); fenced.push(Event::Fence); }
        assert_eq!(hazards(&fenced), Vec::<String>::new());
        Ok(())
    }

    /// The executor's packed prefill order: up to three units in flight
    /// interleave their sections; every ledger placement is race free.
    #[test]
    fn interleaved_prefill_units_have_no_receive_race() -> Result<()> {
        let cfg = cfg()?;
        let routes = vec![FfnRoute::Local; cfg.layers];
        for (span, rows, waves) in [(128, 128, 1), (8192, 128, 3), (4096, 1024, 3), (3000, 512, 2)] {
            let units = sequence_units(span, rows, waves, cfg.layers)?;
            let steps = prefill_schedule(&routes, &units, waves)?;
            let sections = steps.iter().filter_map(|step| match *step {
                Step::Begin { .. } => Some(Ok(Some(Shape::BEGIN))),
                Step::Attention { layer, .. } => Some(attention(&cfg, layer).map(Some)),
                Step::Local { layer, .. } => Some(Ok(Some(ffn(&cfg, layer)))),
                _ => None,
            }).collect::<Result<Vec<_>>>()?;
            let mut ledger = Ledger::new();
            let (events, fences) = with_ledger(&mut ledger, sections.clone())?;
            assert_eq!(hazards(&events), Vec::<String>::new(), "span {span} rows {rows} waves {waves}");
            assert!(fences <= 2 * units.len(), "span {span}: {fences} fences for {} units", units.len());
            assert!(fences < sections.len() / 10);
        }
        Ok(())
    }

    /// The body of `function` in `source`: a method ends at its indented
    /// closing brace, a free function at the first column.
    fn body<'s>(source: &'s str, function: &str) -> &'s str {
        let (head, rest) = source.split_once(function).unwrap_or_else(|| panic!("missing {function}"));
        let method = head.rsplit('\n').next().unwrap().starts_with("    ");
        rest.split(if method { "\n    }\n" } else { "\n}\n" }).next().unwrap()
    }

    /// Each needle occurs in `body`, in this order.
    fn in_order(body: &str, needles: &[&str]) {
        let mut at = 0;
        for needle in needles {
            let found = body[at..].find(needle).unwrap_or_else(|| panic!("{needle:?} missing or out of order"));
            at += found + needle.len();
        }
    }

    /// The modeled shapes are the code's: same slots and the same per-rank
    /// order of pushes, waits and reads, and every section enters the
    /// ledger before its first exchange operation.
    #[test]
    fn section_shapes_follow_the_exchange_code() {
        let executor = include_str!("../executor.rs");
        let forward = include_str!("../forward.rs");
        in_order(body(executor, "fn begin_resident("), &["self.enter(receive::Shape::BEGIN)?",
            "let slot = receive::BEGIN_SLOT;", "self.exchange.push(rank, slot,", "self.exchange.wait(rank, slot)?",
            "self.exchange.recv(rank, slot)?", "join_embedding_halves("]);
        in_order(body(executor, "unsafe fn attention_resident_mode("), &["self.enter(match cfg.mla_owner(layer, 2) {",
            "Some(owner) => receive::Shape::mla(owner)?", "None => receive::Shape::HCA",
            "let ranks = [", "receive::ATTENTION_SLOTS"]);
        in_order(body(executor, "unsafe fn ffn_resident("), &[
            "self.enter(if layer < cfg.first_dense { receive::Shape::DENSE } else { receive::Shape::ROUTED })?",
            "let ranks = [", "receive::DENSE_SLOT", "receive::ROUTED_SLOTS"]);
        assert!(!executor.split("#[cfg(test)]").next().unwrap().contains("PairTransportAdmission::VHA"));
        let attention = body(forward, "pub(super) unsafe fn attention_with_commits(");
        // MLA: the owner publishes on the output slot; the other rank waits and reads it.
        in_order(attention, &["if let Some(owner) = cfg.mla_owner(layer, ranks.len())",
            "let (peer, _, [_, slot]) = exchange.unwrap();", "peer.push(owner, slot,", "peer.wait(other, slot)?",
            "peer.recv(other, slot)?", "ranks[other].post(rows, remote)"]);
        // HCA: VHA meet, then output meet.
        in_order(attention, &["let (peer, meet, [vha_slot, output_slot]) = exchange.unwrap();",
            "meet.sum(peer, vha_slot,", "meet.sum(peer, output_slot,"]);
        in_order(body(forward, "pub(crate) unsafe fn ordinary_local_ffn("),
            &["let (peer, meet, slot) = exchange.unwrap();", "meet.sum(peer, slot,"]);
        // Routed: shared push before the experts, then shared land, latent
        // push, shared egress, latent land; each rank keeps P W R P W R.
        in_order(body(forward, "pub(crate) unsafe fn ordinary_resident_pair_ffn("),
            &["let [shared_slot, latent_slot] = slots;", "meet.publish(peer, shared_slot,", "enqueue_resident_pair(",
              "meet.land(peer, rank, shared_slot,", "meet.publish(peer, latent_slot,", "shared_experts.w2",
              "meet.land(peer, rank, latent_slot,", "r.land(layer, rows)?"]);
        // A meet queues both pushes before either rank waits, then reads.
        in_order(body(forward, "pub unsafe fn sum("), &["self.publish(exchange, slot, count, local)?",
            "self.land(exchange, rank, slot,"]);
        in_order(body(forward, "pub unsafe fn publish("), &["exchange.push(rank, slot,"]);
        in_order(body(forward, "pub unsafe fn land("), &["exchange.wait(rank, slot)?",
            "exchange.recv(rank, slot)?", "self.adds[rank].launch("]);
    }
}
