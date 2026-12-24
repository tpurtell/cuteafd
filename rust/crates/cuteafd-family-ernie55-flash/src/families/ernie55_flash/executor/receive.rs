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
//!
//! Graphed decode and verify (`execute_resident_graphed`) run the same
//! sections with captured compute between their exchange ops:
//! - Every push, wait, meet add and fence is an eager launch between graph
//!   launches, never captured, so a replay issues exactly what the first run
//!   did, and the ledger's decisions depend only on the section order.
//! - Every reader of a receive plane consumes it inside its modeled section.
//!   On MLA, the non-owner's captured post+pre (in `HcaPostAndRoute`) reads
//!   the OUTPUT plane directly after the eager wait, while the eager/prefill
//!   path copies the BF16 delta out into its slot buffer before leaving
//!   `Shape::mla`. Both keep the read on OUTPUT inside the MLA section, and
//!   the FFN section enters afterwards.
//! - Captured launches that merge the previous FFN's finish into the next
//!   attention (`MlaPre`, `HcaPre`, `HcaProduce`, `Tail`) read rank-local
//!   sums written by eager meet adds, never a receive plane.
//! - The planes graphed steps choose are those of the eager meets and the
//!   eager entry swap: the routed shared meet on VHA, the entry on OUTPUT,
//!   as on the modeled path. Choosing them changes no captured graph.
//! A graphed step thus fences once in steady state (the dense layer)
//! instead of after each of its 87 sections, and prefill, graphed steps and
//! the draft wave (still unmodeled, entered through `enter_external`) share
//! one ledger.
use anyhow::{Result, ensure};
use cuteafd_loader_ernie55_flash::families::ernie55_flash::execution::PairTransportAdmission as Slots;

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
/// Off-home prefill shared-expert meet on Spark layers (`#842`): uses OUTPUT
/// (`rows * 4096 * 4`) so the home rank's trailing read on OUTPUT never blocks
/// the next wave's HCA VHA meet on rank 1.
pub(super) const REMOTE_ROUTE_OFF_HOME_SLOT: usize = Slots::OUTPUT;

/// One section's exchange operations, in each rank's stream order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    pub ranks: [&'static [Op]; 2],
}

use super::super::forward::{ExchangeStep, exchange_steps};

/// Derive one rank's receive-slot operations directly from production `forward::exchange_steps`
/// so reordering `exchange_steps` updates the ledger and race-check model in lockstep (`#842`).
const fn off_home_rank_ops(home: usize, target_rank: usize, slot: usize) -> [Op; 3] {
    let steps = exchange_steps(home);
    let mut out = [Wait(slot); 3];
    let mut count = 0usize;
    let mut i = 0usize;
    while i < steps.len() {
        let (rank, step) = steps[i];
        if rank == target_rank {
            out[count] = match step {
                ExchangeStep::PushHalf | ExchangeStep::PushSum => Push(slot),
                ExchangeStep::Wait => Wait(slot),
                ExchangeStep::Sum | ExchangeStep::TakeSum => Read(slot),
            };
            count += 1;
        }
        i += 1;
    }
    assert!(count == 3, "off-home exchange must emit 3 ops per rank");
    out
}

const BEGIN_OPS: &[Op] = &[Push(BEGIN_SLOT), Wait(BEGIN_SLOT), Read(BEGIN_SLOT)];
const HCA_OPS: &[Op] = &[
    Push(ATTENTION_SLOTS[0]), Wait(ATTENTION_SLOTS[0]), Read(ATTENTION_SLOTS[0]),
    Push(ATTENTION_SLOTS[1]), Wait(ATTENTION_SLOTS[1]), Read(ATTENTION_SLOTS[1]),
];
const HCA_OFF_HOME_LEAD_TAIL: [Op; 3] = off_home_rank_ops(0, 0, ATTENTION_SLOTS[1]);
const HCA_OFF_HOME_PEER_TAIL: [Op; 3] = off_home_rank_ops(0, 1, ATTENTION_SLOTS[1]);
const _: () = {
    // Rank 0's off-home HCA output exchange matches `HCA_OPS[3..6]` so `Shape::HCA_OFF_HOME`
    // reuses `HCA_OPS` directly without duplicating the slice.
    let mut i = 0usize;
    while i < 3 {
        let matches = match (HCA_OPS[3 + i], HCA_OFF_HOME_LEAD_TAIL[i]) {
            (Push(a), Push(b)) | (Wait(a), Wait(b)) | (Read(a), Read(b)) => a == b,
            _ => false,
        };
        assert!(matches, "HCA_OPS tail diverged from off_home_rank_ops(0, 0, OUTPUT)");
        i += 1;
    }
};
const HCA_OFF_HOME_PEER_OPS: &[Op] = &[
    Push(ATTENTION_SLOTS[0]), Wait(ATTENTION_SLOTS[0]), Read(ATTENTION_SLOTS[0]),
    HCA_OFF_HOME_PEER_TAIL[0], HCA_OFF_HOME_PEER_TAIL[1], HCA_OFF_HOME_PEER_TAIL[2],
];
const MLA_OWNER_OPS: &[Op] = &[Push(ATTENTION_SLOTS[1])];
const MLA_PEER_OPS: &[Op] = &[Wait(ATTENTION_SLOTS[1]), Read(ATTENTION_SLOTS[1])];
const DENSE_OPS: &[Op] = &[Push(DENSE_SLOT), Wait(DENSE_SLOT), Read(DENSE_SLOT)];
const ROUTED_OPS: &[Op] = &[
    Push(ROUTED_SLOTS[0]), Wait(ROUTED_SLOTS[0]), Read(ROUTED_SLOTS[0]),
    Push(ROUTED_SLOTS[1]), Wait(ROUTED_SLOTS[1]), Read(ROUTED_SLOTS[1]),
];

const REMOTE_ROUTE_OPS: &[Op] = &[Push(ROUTED_SLOTS[0]), Wait(ROUTED_SLOTS[0]), Read(ROUTED_SLOTS[0])];
const REMOTE_ROUTE_OFF_HOME_LEAD_OPS: [Op; 3] = off_home_rank_ops(0, 0, REMOTE_ROUTE_OFF_HOME_SLOT);
const REMOTE_ROUTE_OFF_HOME_PEER_OPS: [Op; 3] = off_home_rank_ops(0, 1, REMOTE_ROUTE_OFF_HOME_SLOT);
const REMOTE_LEAD_OPS: &[Op] = &[Push(ROUTED_SLOTS[1])];
const REMOTE_PEER_OPS: &[Op] = &[Wait(ROUTED_SLOTS[1]), Read(ROUTED_SLOTS[1])];

impl Shape {
    /// `begin_resident`: both ranks swap their embedding column halves.
    pub const BEGIN: Self = Self { ranks: [BEGIN_OPS; 2] };
    /// `ordinary_attention` on an HCA layer: two F32 meets.
    pub const HCA: Self = Self { ranks: [HCA_OPS; 2] };
    /// `ordinary_attention` on an HCA Spark layer in prefill (`#842`): two-way F32 VHA meet,
    /// then off-home `o_proj` addition on rank 1 returning one BF16 delta to rank 0.
    pub const HCA_OFF_HOME: Self = Self { ranks: [HCA_OPS, HCA_OFF_HOME_PEER_OPS] };
    /// `ordinary_local_ffn` on the pair.
    pub const DENSE: Self = Self { ranks: [DENSE_OPS; 2] };
    /// `ordinary_resident_pair_ffn`: shared meet, then latent meet.
    pub const ROUTED: Self = Self { ranks: [ROUTED_OPS; 2] };

    /// Remote routed FFN shared meet and separate full latent broadcast.
    pub const REMOTE_ROUTE: Self = Self { ranks: [REMOTE_ROUTE_OPS; 2] };
    /// Off-home prefill shared-expert meet on Spark layers (`#842`): rank 0 pushes its FP32
    /// half on OUTPUT, rank 1 adds and egresses to BF16, and returns the BF16 sum to rank 0.
    pub const REMOTE_ROUTE_OFF_HOME: Self = Self {
        ranks: [&REMOTE_ROUTE_OFF_HOME_LEAD_OPS, &REMOTE_ROUTE_OFF_HOME_PEER_OPS],
    };
    pub const REMOTE_LAND: Self = Self { ranks: [REMOTE_LEAD_OPS, REMOTE_PEER_OPS] };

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
    use cuteafd_loader_ernie55_flash::families::ernie55_flash::Ernie55FlashConfig;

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
        for shape in [
            Shape::BEGIN, Shape::HCA, Shape::HCA_OFF_HOME, Shape::DENSE, Shape::ROUTED,
            Shape::REMOTE_ROUTE, Shape::REMOTE_ROUTE_OFF_HOME, Shape::REMOTE_LAND,
            Shape::mla(0)?, Shape::mla(1)?,
        ] {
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

    /// Two-way Spark sections (decode and `execute_inner` packed-decode fallback) keep every
    /// receive plane ordered across mixed resident + Spark schedules.
    #[test]
    fn mixed_pair_two_way_fallback_and_decode_receive_planes_are_ordered() -> Result<()> {
        let cfg = cfg()?;
        for resident in [0, 7, 19, 42] {
            let routes = (0..cfg.layers).map(|layer| if layer <= resident {
                FfnRoute::Local
            } else { FfnRoute::Spark }).collect::<Vec<_>>();
            for (span, rows, waves) in [(128, 128, 1), (8192, 2752, 3), (8192, 128, 4)] {
                let units = sequence_units(span, rows, waves, cfg.layers)?;
                let steps = prefill_schedule(&routes, &units, waves)?;
                let sections = steps.iter().filter_map(|step| match *step {
                    Step::Begin { .. } => Some(Ok(Some(Shape::BEGIN))),
                    Step::Attention { layer, .. } => Some(attention(&cfg, layer).map(Some)),
                    Step::Local { layer, .. } => Some(Ok(Some(ffn(&cfg, layer)))),
                    Step::Send { .. } => Some(Ok(Some(Shape::REMOTE_ROUTE))),
                    Step::Land { .. } => Some(Ok(Some(Shape::REMOTE_LAND))),
                    _ => None,
                }).collect::<Result<Vec<_>>>()?;
                let mut ledger = Ledger::new();
                let (events, _) = with_ledger(&mut ledger, sections)?;
                assert!(hazards(&events).is_empty(), "resident {resident}, rows {rows}, waves {waves}");
            }
        }
        Ok(())
    }

    #[test]
    fn off_home_spark_prefill_receive_planes_are_ordered_and_avoid_hca_fences() -> Result<()> {
        let cfg = cfg()?;
        for resident in [0, 7, 19, 42] {
            let routes = (0..cfg.layers).map(|layer| if layer <= resident {
                FfnRoute::Local
            } else { FfnRoute::Spark }).collect::<Vec<_>>();
            for (span, rows, waves) in [(128, 128, 1), (8192, 2752, 3), (8192, 1408, 3), (8192, 128, 4)] {
                let units = sequence_units(span, rows, waves, cfg.layers)?;
                let steps = prefill_schedule(&routes, &units, waves)?;
                let sections = steps.iter().filter_map(|step| match *step {
                    Step::Begin { .. } => Some(Ok(Some(Shape::BEGIN))),
                    Step::Attention { layer, .. } => Some(match cfg.mla_owner(layer, 2) {
                        Some(owner) => Shape::mla(owner).map(Some),
                        None if routes[layer] == FfnRoute::Spark => Ok(Some(Shape::HCA_OFF_HOME)),
                        None => Ok(Some(Shape::HCA)),
                    }),
                    Step::Local { layer, .. } => Some(Ok(Some(ffn(&cfg, layer)))),
                    Step::Send { .. } => Some(Ok(Some(Shape::REMOTE_ROUTE_OFF_HOME))),
                    Step::Land { .. } => Some(Ok(Some(Shape::REMOTE_LAND))),
                    _ => None,
                }).collect::<Result<Vec<_>>>()?;
                let mut ledger = Ledger::new();
                let (events, off_home_fences) = with_ledger(&mut ledger, sections)?;
                assert!(hazards(&events).is_empty(), "off-home resident {resident}, rows {rows}, waves {waves}");
                // Also test transition from off-home prefill straight into decode (two-way REMOTE_ROUTE/HCA).
                let mut decode = vec![Some(Shape::BEGIN)];
                for layer in 0..cfg.layers {
                    decode.push(Some(attention(&cfg, layer)?));
                    if routes[layer] == FfnRoute::Spark {
                        decode.push(Some(Shape::REMOTE_ROUTE));
                        decode.push(Some(Shape::REMOTE_LAND));
                    } else {
                        decode.push(Some(ffn(&cfg, layer)));
                    }
                }
                let (decode_events, _) = with_ledger(&mut ledger, decode)?;
                let mut combined = events;
                combined.extend(decode_events);
                assert!(hazards(&combined).is_empty(), "prefill->decode resident {resident}, rows {rows}, waves {waves}");
                if resident == 0 && span == 8192 {
                    // Using OUTPUT for off-home shared meet avoids the per-layer VHA fence into HCA.
                    let two_way = steps.iter().filter_map(|step| match *step {
                        Step::Begin { .. } => Some(Ok(Some(Shape::BEGIN))),
                        Step::Attention { layer, .. } => Some(attention(&cfg, layer).map(Some)),
                        Step::Local { layer, .. } => Some(Ok(Some(ffn(&cfg, layer)))),
                        Step::Send { .. } => Some(Ok(Some(Shape::REMOTE_ROUTE))),
                        Step::Land { .. } => Some(Ok(Some(Shape::REMOTE_LAND))),
                        _ => None,
                    }).collect::<Result<Vec<_>>>()?;
                    let mut baseline = Ledger::new();
                    let (_, two_way_fences) = with_ledger(&mut baseline, two_way)?;
                    assert!(off_home_fences < two_way_fences,
                        "expected fewer fences off-home ({off_home_fences}) than two-way ({two_way_fences})");
                }
            }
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
        // The embedding swap itself is shared with the graphed step; both
        // entries pass the ledger's plane.
        in_order(body(executor, "fn begin_resident("), &["self.enter(receive::Shape::BEGIN)?",
            "self.begin_resident_tokens(unit_slot, &input.tokens, receive::BEGIN_SLOT)"]);
        in_order(body(executor, "fn begin_resident_tokens("), &["self.exchange.push(rank, slot,",
            "self.exchange.wait(rank, slot)?", "self.exchange.recv(rank, slot)?", "join_embedding_halves("]);
        in_order(body(executor, "unsafe fn attention_resident_mode("), &["self.enter(match cfg.mla_owner(layer, 2) {",
            "Some(owner) => receive::Shape::mla(owner)?", "None if off_home.is_some() => receive::Shape::HCA_OFF_HOME",
            "None => receive::Shape::HCA", "let ranks = [", "receive::ATTENTION_SLOTS"]);
        in_order(body(executor, "unsafe fn ffn_resident("), &[
            "self.enter(if layer < cfg.first_dense { receive::Shape::DENSE } else { receive::Shape::ROUTED })?",
            "let ranks = [", "receive::DENSE_SLOT", "receive::ROUTED_SLOTS"]);
        in_order(body(executor, "unsafe fn send_remote("), &[
            "receive::Shape::REMOTE_ROUTE_OFF_HOME", "receive::Shape::REMOTE_ROUTE",
            "let ranks = [", "receive::REMOTE_ROUTE_OFF_HOME_SLOT", "receive::ROUTED_SLOTS[0]",
            "ordinary_pair_shared_ffn"]);
        in_order(body(executor, "unsafe fn land_remote("), &[
            "self.enter(receive::Shape::REMOTE_LAND)?", "let ranks = [", "self.exchange.push(0", "self.exchange.wait(1", "self.exchange.recv(1"]);
        // The modeled sections name planes only through the ledger's constants.
        for modeled in ["fn begin_resident(", "unsafe fn attention_resident_mode(", "unsafe fn ffn_resident("] {
            assert!(!body(executor, modeled).contains("PairTransportAdmission::VHA"), "{modeled}");
        }
        let attention = body(forward, "pub(super) unsafe fn attention_with_commits(");
        // MLA: the owner publishes on the output slot; the other rank waits and
        // copies its delta out of the plane before leaving Shape::mla.
        in_order(attention, &["if let Some(owner) = cfg.mla_owner(layer, ranks.len())",
            "let (peer, _, [_, slot]) = exchange.unwrap();", "peer.push(owner, slot,", "peer.wait(other, slot)?",
            "peer.recv(other, slot)?", "ranks[other].receive_remote_delta(remote, bytes)?"]);
        in_order(body(forward, "pub(super) unsafe fn receive_remote_delta("),
            &["self.b(\"delta\")?", "copy_d2d_async(delta, remote, bytes,"]);
        // HCA: VHA meet, then output meet.
        in_order(attention, &["let (peer, meet, [vha_slot, output_slot]) = exchange.unwrap();",
            "meet.sum(peer, vha_slot,", "meet.sum(peer, output_slot,"]);
        in_order(body(forward, "pub unsafe fn ordinary_local_ffn("),
            &["let (peer, meet, slot) = exchange.unwrap();", "meet.sum(peer, slot,"]);
        // Routed: shared push before the experts, then shared land, latent
        // push, shared egress, latent land; each rank keeps P W R P W R.
        in_order(body(forward, "pub unsafe fn ordinary_resident_pair_ffn("),
            &["let [shared_slot, latent_slot] = slots;", "meet.publish(peer, shared_slot,", "enqueue_resident_pair(",
              "meet.land(peer, rank, shared_slot,", "meet.publish(peer, latent_slot,", "shared_experts.w2",
              "meet.land(peer, rank, latent_slot,", "r.land(layer, rows)?"]);
        // Off-home shapes are derived directly from production `forward::exchange_steps(0)`,
        // and `sum_egress_off_home` drives `exchange_steps(home)` in that exact order.
        let derived = |slot: usize| -> [Vec<Op>; 2] {
            let mut per_rank = [Vec::new(), Vec::new()];
            for (rank, step) in exchange_steps(0) {
                per_rank[rank].push(match step {
                    ExchangeStep::PushHalf | ExchangeStep::PushSum => Push(slot),
                    ExchangeStep::Wait => Wait(slot),
                    ExchangeStep::Sum | ExchangeStep::TakeSum => Read(slot),
                });
            }
            per_rank
        };
        let hca_tail = derived(ATTENTION_SLOTS[1]);
        assert_eq!(Shape::HCA_OFF_HOME.ranks[0], HCA_OPS);
        assert_eq!(&Shape::HCA_OFF_HOME.ranks[0][3..], hca_tail[0].as_slice());
        assert_eq!(&Shape::HCA_OFF_HOME.ranks[1][3..], hca_tail[1].as_slice());
        let remote_ops = derived(REMOTE_ROUTE_OFF_HOME_SLOT);
        assert_eq!(Shape::REMOTE_ROUTE_OFF_HOME.ranks[0], remote_ops[0].as_slice());
        assert_eq!(Shape::REMOTE_ROUTE_OFF_HOME.ranks[1], remote_ops[1].as_slice());
        in_order(body(forward, "pub(super) unsafe fn sum_egress_off_home("), &[
            "for (rank, step) in exchange_steps(home)",
            "ExchangeStep::PushHalf =>", "exchange.push(rank, slot,",
            "ExchangeStep::Wait => exchange.wait(rank, slot)?",
            "ExchangeStep::Sum =>", "exchange.recv(rank, slot)?", "self.adds[rank].launch(", "weights.egress(",
            "ExchangeStep::PushSum =>", "exchange.push(rank, slot,",
            "ExchangeStep::TakeSum =>", "exchange.recv(rank, slot)?", "copy_d2d_async(",
        ]);
        // A meet queues both pushes before either rank waits, then reads.
        in_order(body(forward, "pub unsafe fn sum("), &["self.publish(exchange, slot, count, local)?",
            "self.land(exchange, rank, slot,"]);
        in_order(body(forward, "pub unsafe fn publish("), &["exchange.push(rank, slot,"]);
        in_order(body(forward, "pub unsafe fn land("), &["exchange.wait(rank, slot)?",
            "exchange.recv(rank, slot)?", "self.adds[rank].launch("]);
    }

    /// The planes the graphed step used before it joined the ledger: the
    /// embedding swap on VHA and the routed shared meet on OUTPUT.
    const OLD_GRAPHED_BEGIN: Shape = Shape { ranks: [&[Push(Slots::VHA), Wait(Slots::VHA), Read(Slots::VHA)]; 2] };
    const OLD_GRAPHED_ROUTED: Shape = Shape { ranks: [&[Push(Slots::OUTPUT), Wait(Slots::OUTPUT), Read(Slots::OUTPUT),
        Push(Slots::LATENT), Wait(Slots::LATENT), Read(Slots::LATENT)]; 2] };

    /// One graphed decode or verify step as `execute_resident_graphed` queues
    /// it: the entry, then per layer the attention section (its captured
    /// pre/post launches carry only rank-local work, except the MLA
    /// non-owner's captured post, which reads OUTPUT after the eager wait)
    /// and the FFN section entered after it. Verify (deferred commits)
    /// changes only captured compute, never an exchange op.
    fn graphed_step(cfg: &Ernie55FlashConfig) -> Result<Vec<Option<Shape>>> {
        pass(cfg)
    }

    /// Queue `step` through `ledger`; the fences it took.
    fn step_fences(ledger: &mut Ledger, events: &mut Vec<Event>, step: Vec<Option<Shape>>) -> Result<usize> {
        let (more, fences) = with_ledger(ledger, step)?;
        events.extend(more);
        Ok(fences)
    }

    /// Graphed decode and verify steps share the ledger with prefill and the
    /// draft wave. In steady state a graphed step fences once (the dense
    /// layer) instead of after all 87 sections; after an unmodeled owner it
    /// also fences its entry. No receive plane races across any boundary.
    #[test]
    fn graphed_steps_share_the_ledger_with_prefill_and_draft_waves() -> Result<()> {
        let cfg = cfg()?;
        let mut ledger = Ledger::new();
        let mut events = Vec::new();
        // Packed prefill (three units in flight), then graphed decode steps.
        let routes = vec![FfnRoute::Local; cfg.layers];
        let units = sequence_units(4096, 1024, 3, cfg.layers)?;
        let prefill = prefill_schedule(&routes, &units, 3)?.iter().filter_map(|step| match *step {
            Step::Begin { .. } => Some(Ok(Some(Shape::BEGIN))),
            Step::Attention { layer, .. } => Some(attention(&cfg, layer).map(Some)),
            Step::Local { layer, .. } => Some(Ok(Some(ffn(&cfg, layer)))),
            _ => None,
        }).collect::<Result<Vec<_>>>()?;
        step_fences(&mut ledger, &mut events, prefill.clone())?;
        for _ in 0..3 {
            assert_eq!(step_fences(&mut ledger, &mut events, graphed_step(&cfg)?)?, 1, "steady graphed decode");
        }
        // A draft wave (unmodeled owner), a graphed verify, graphed decodes.
        assert_eq!(step_fences(&mut ledger, &mut events, vec![None])?, 1);
        assert_eq!(step_fences(&mut ledger, &mut events, graphed_step(&cfg)?)?, 2, "verify after the draft wave");
        assert_eq!(step_fences(&mut ledger, &mut events, graphed_step(&cfg)?)?, 1);
        // Prefill again straight after a graphed step, then a graphed step.
        step_fences(&mut ledger, &mut events, prefill)?;
        assert_eq!(step_fences(&mut ledger, &mut events, graphed_step(&cfg)?)?, 1);
        assert_eq!(hazards(&events), Vec::<String>::new());
        // The steady fence is the dense layer's: the entry and every other
        // section of a graphed step enter unfenced.
        let mut fenced = Vec::new();
        for section in graphed_step(&cfg)?.into_iter().flatten() { fenced.push(ledger.enter(&section)?); }
        assert_eq!(fenced.iter().enumerate().filter(|(_, f)| **f).map(|(i, _)| i).collect::<Vec<_>>(), vec![2]);
        // Unfenced graphed steps race; the old planes through the ledger
        // would still fence at every attention-to-FFN boundary (44 a step).
        let bare = graphed_step(&cfg)?.into_iter().flatten().map(Event::Section).collect::<Vec<_>>();
        assert!(!hazards(&bare).is_empty());
        let old = |cfg: &Ernie55FlashConfig| -> Result<Vec<Option<Shape>>> {
            let mut out = vec![Some(OLD_GRAPHED_BEGIN)];
            for layer in 0..cfg.layers {
                out.push(Some(attention(cfg, layer)?));
                out.push(Some(if layer < cfg.first_dense { Shape::DENSE } else { OLD_GRAPHED_ROUTED }));
            }
            Ok(out)
        };
        let mut ledger = Ledger::new();
        let mut events = Vec::new();
        step_fences(&mut ledger, &mut events, old(&cfg)?)?;
        assert_eq!(step_fences(&mut ledger, &mut events, old(&cfg)?)?, 44);
        assert_eq!(hazards(&events), Vec::<String>::new());
        Ok(())
    }

    /// Spans of each direct graph launch or target section wrapper in `body`.
    /// The wrapper may run exact-row eager or graph-captured work; neither may
    /// touch the transport ledger inside the passed closure.
    fn captured(body: &str) -> Vec<&str> {
        ["graphs.run(", "run_target_section(", "run_section_then("].into_iter()
            .flat_map(|kind| body.match_indices(kind)).map(|(at, needle)| {
            let mut depth = 0usize;
            let open = at + needle.len() - 1;
            let close = body[open..].char_indices().find_map(|(i, c)| {
                match c { '(' => depth += 1, ')' => { depth -= 1; if depth == 0 { return Some(open + i); } } _ => {} }
                None
            }).expect("balanced graph section call");
            &body[at..=close]
        }).collect()
    }

    /// The graphed step in the code: it enters the ledger before each
    /// section's first push, with the ledger's planes, and every exchange op
    /// and fence is eager, outside any captured launch, so replays issue the
    /// same pushes, waits and fences as the first run.
    #[test]
    fn graphed_pair_step_enters_the_ledger_with_eager_exchange_ops() {
        let executor = include_str!("../executor.rs");
        let graphed = body(executor, "unsafe fn execute_resident_graphed(");
        in_order(graphed, &["self.enter(receive::Shape::BEGIN)?",
            "self.begin_resident_tokens(unit_slot, &step.tokens, receive::BEGIN_SLOT)?",
            "for layer in 0..cfg.layers {", "self.enter(match cfg.mla_owner(layer, 2) {",
            "Some(owner) => receive::Shape::mla(owner)?", "None => receive::Shape::HCA",
            // MLA: the owner pushes its delta on OUTPUT; the non-owner waits
            // and its captured post reads the plane; then the routed FFN.
            "if let Some(owner) = cfg.mla_owner(layer, 2) {", "let slot = receive::ATTENTION_SLOTS[1];",
            "self.exchange.push(owner, slot,", "self.exchange.wait(other, slot)?", "self.exchange.recv(other, slot)?",
            "Section::HcaPostAndRoute", "attn.post_pre(layer, true, rows, delta)?", "self.enter(receive::Shape::ROUTED)?",
            "self.meet.sum(&self.exchange, receive::ROUTED_SLOTS[0],", "self.meet.sum(&self.exchange, receive::ROUTED_SLOTS[1],",
            // HCA: VHA meet, captured finish, output meet, then the FFN.
            "} else {", "self.meet.sum(&self.exchange, receive::ATTENTION_SLOTS[0],", "Section::HcaFinish",
            "self.meet.sum(&self.exchange, receive::ATTENTION_SLOTS[1],",
            "self.enter(if dense { receive::Shape::DENSE } else { receive::Shape::ROUTED })?",
            "Section::HcaPostAndRoute", "let shared = if dense { receive::DENSE_SLOT } else { receive::ROUTED_SLOTS[0] };",
            "self.meet.sum(&self.exchange, shared,", "self.meet.sum(&self.exchange, receive::ROUTED_SLOTS[1],"]);
        assert_eq!(graphed.matches("self.enter(").count(), 4);
        assert_eq!(graphed.matches("self.meet.sum(").count(), 6);
        assert_eq!(graphed.matches("self.exchange.push(").count() + graphed.matches("self.exchange.wait(").count(), 2);
        for absent in ["fence_section", "enter_external", "self.ledger", "PairTransportAdmission::"] {
            assert!(!graphed.contains(absent), "{absent}");
        }
        let launches = captured(graphed);
        assert!(launches.len() >= 9);
        for launch in launches {
            for eager in ["meet.", "exchange.push", "exchange.wait", "exchange.recv", "fence", "enter("] {
                assert!(!launch.contains(eager), "{eager} inside a captured launch: {launch}");
            }
        }
        in_order(body(executor, "fn enter_external("), &["if self.ledger.dirty()", "self.fence_section()?",
            "self.ledger.forget()"]);
    }

    /// #482: a ContextSplit commit seals on both ranks, then joins both streams (both fence
    /// events recorded before either wait) and records the fence in the ledger, all under the
    /// pair's submission guard: a rank failing part way, a failed join or an unwind makes the
    /// pair terminal (review #1404 I2). Without ContextSplit the seals are unchanged: no join.
    #[test]
    fn context_split_commit_seals_join_both_streams_or_retire_the_pair() {
        let executor = include_str!("../executor.rs").split("#[cfg(test)]").next().unwrap();
        let seal = body(executor, "pub(super) fn seal(");
        in_order(seal, &["pair.ranks.iter().try_for_each(", ".seal(site, seals)",
            "if self.ranks[0].cache.context_rank().is_none() { return seal_ranks(self); }",
            "self.require_live()?;", "let mut guard = PairSubmission { owner: self, complete: false };",
            "seal_ranks(guard.owner)?;", "guard.owner.fence_section()?;", "guard.owner.ledger.fenced();",
            "guard.complete = true;"]);
        assert!(!seal.contains("drain()"), "a failed commit retires through the terminal sequence");
        // Resident decode marks an engine step, inside the submission: its failure path may drain prefix copies (#1231).
        let step = "let _step = crate::shared::prefix::copy_stream::engine_step();";
        in_order(body(executor, "pub unsafe fn execute_resident_unit("), &["let mut submission = PairSubmission {", step, "execute_inner("]);
        in_order(body(include_str!("dspark.rs"), "pub(super) unsafe fn verify_draft("),
            &["let mut guard = super::PairSubmission {", step, "execute_resident_graphed("]);
        // An incomplete submission is terminal: abort, drain both ranks, quarantine on a failed drain.
        in_order(body(executor, "impl Drop for PairSubmission"), &["if !self.complete {", "self.owner.terminate();"]);
        in_order(body(executor, "fn terminate(&mut self)"), &["self.terminal = true;", "peer_split::terminal_sequence(",
            "self.prefix.drain_ranks()?;", "quarantine_module_after_failed_drain()"]);
        let fence = body(executor, "fn fence_section(");
        in_order(fence, &["for rank in 0..2 {", "self.fence[rank].record(", "for rank in 0..2 {", "cuda_stream_wait_event("]);
        let backend = include_str!("backend.rs").split("#[cfg(test)]").next().unwrap();
        in_order(body(backend, "fn seal("), &["Target::Pair(pair) => pair.seal(site, seals)"]);
        // Each rank's prefix copies are ordered against its own stream alone, which the join
        // orders after the peer's seals into this rank's bank.
        in_order(executor, &["let cache = Rc::new(CacheRank::new(vec![stream.clone()], geometry, rows)?);"]);
    }
}
