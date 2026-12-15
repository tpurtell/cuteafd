//! The static step plan of one Ling launch: every rank's launches and host
//! joins for one whole step (entry, each layer, final norm), in stream order.
//!
//! A [`Local`] is a rank-local device launch (`layers::Layer::run`). A
//! [`Join`] touches something a capture never holds: the Spark link, the RTX
//! expert owner, or the TP2 peer exchange. The plan depends only on the
//! config, the rank count and each layer's static FFN route, never on a step's
//! rows, so decode, verify and every prefill unit run the same order.
//!
//! Two views are derived once, at [`Plan::build`]:
//!
//! * [`Plan::step`]: the whole step in host order for decode and verify. Each
//!   rank runs until it reaches a wait whose push its peer has not queued yet,
//!   so every wait follows its push in host order (the exchange's deadlock
//!   rule, `shared::peer_split::order`). A run of consecutive locals on one
//!   rank is one section (`graphs`) until the exact-row norm + head tail.
//! * [`Plan::hook`]: the same entries cut by prefill hook ([`Phase`]); every
//!   hook queues each of its waits after its push, so hooks of different
//!   units interleave freely on the rank streams.
//!
//! # The pair exchange (TP2)
//!
//! Each lane (a prefill wave slot, or decode's own lane) has two receive slots
//! per rank with static roles ([`Slot`]), so a captured section's receive
//! pointers never change:
//!
//! * KDA layer (head-split): both ranks push their F32 `o_proj` partial to the
//!   peer's attention slot, wait, and reduce in rank order.
//! * MLA layer (one whole owner, `cache::mla_owner`): the owner pushes its
//!   post-attention BF16 residual to the peer's attention slot; the peer
//!   adopts it.
//! * Dense FFN (neuron-split): as KDA, on the FFN slot.
//! * Local MoE (RTX-onboarded): both ranks compute their TP2 shared-expert F32
//!   partial (rank 1 pushes to rank 0's FFN slot; rank 0 reduces the shared
//!   expert and signals rank 1) and their TP2 routed-expert BF16 partial; rank 1
//!   pushes its routed partial to rank 0's FFN slot; rank 0 reduces both routed
//!   partials with the shared output (`ReduceLocalFfn`) and pushes the BF16 FFN
//!   delta back; rank 1 adds it from the slot.
//! * Spark MoE: rank 1 pushes its shared-expert F32 partial to rank 0, which
//!   holds the Spark link; rank 0 reduces the shared expert, lands the wave
//!   and pushes the BF16 FFN delta back; rank 1 adds it from the slot.
//! * Entry: rank 0 embeds and pushes the BF16 rows to rank 1's FFN slot.
//! * Exit: rank 1 signals rank 0 after its last read, so the next step's (or
//!   the lane's next unit's) entry push is ordered behind it.
//!
//! A receive slot may be rewritten only after its last reader is ordered
//! before the rewriting push through the streams and the pushes themselves;
//! [`Plan::build`] proves that for the step repeated on one lane and refuses
//! a plan that does not hold it ([`PlanError::SlotReuse`]).
use super::layers::Ffn;
use cuteafd_loader_ling3::{families::ling3::cache::mla_owner, families::ling3::Ling3Config};
use std::{collections::HashMap, ops::Range};

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum PlanError {
    #[error("Ling runs on one or two coordinator GPUs, not {0}")]
    Ranks(usize),
    #[error("Ling step plan deadlocks: rank 0 blocked at {0:?}, rank 1 blocked at {1:?}")]
    Deadlock(Option<usize>, Option<usize>),
    #[error("Ling {0:?} hook of layer {1} does not queue every peer wait after its push")]
    Unbalanced(Phase, usize),
    #[error("Ling rank {rank} {slot:?} receive slot is rewritten by peer op {push} before its reader op {reader} \
        is ordered behind it")]
    SlotReuse { rank: usize, slot: Slot, push: usize, reader: usize },
}

/// A receive slot role of one lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Slot {
    Attention,
    Ffn,
}

/// Receive slots of one lane (`loader::families::ling3::workspace::PEER_SLOTS_PER_LANE`).
pub const SLOTS: usize = 2;

impl Slot {
    /// The exchange slot of this role in `lane`.
    pub fn index(self, lane: usize) -> usize { lane * SLOTS + self as usize }
}

/// What a push ships: this rank's F32 `partial` plane or a BF16 `[rows, hidden]` plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Payload {
    Partial,
    Hidden,
    Update,
    Delta,
}

/// A rank-local device launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Local {
    /// `hidden` = the embedded rows rank 0 pushed (FFN slot).
    AdoptHidden,
    NormIn,
    /// The KDA mixer over this rank's heads: `delta`, or this rank's F32 partial on a pair.
    Kda,
    Mla,
    /// `delta = bf16(rank 0 partial + rank 1 partial)` from this rank's plane and the slot.
    ReduceDelta(Slot),
    /// `update` = the MLA owner's post-attention residual (attention slot).
    AdoptUpdate,
    ResidualAttn,
    NormPost,
    Dense,
    Shared,
    /// The shared expert's output from both ranks' partials (FFN slot), on rank 0.
    ReduceShared,
    /// `delta = bf16(bf16(rank 0 routed + rank 1 routed) + shared)` (rank 1 routed in FFN slot), on rank 0.
    ReduceLocalFfn,
    Router,
    ResidualFfn,
    /// `hidden = update + delta`, the delta read from the FFN slot rank 0 pushed.
    ResidualFfnPeer,
    NormFinal,
}

impl Local {
    /// The receive slot this launch reads.
    pub fn reads(self) -> Option<Slot> {
        match self {
            Self::AdoptHidden | Self::ReduceShared | Self::ReduceLocalFfn | Self::ResidualFfnPeer => Some(Slot::Ffn),
            Self::AdoptUpdate => Some(Slot::Attention),
            Self::ReduceDelta(slot) => Some(slot),
            _ => None,
        }
    }
}

/// A host join: never captured.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Join {
    /// Push the live rows of `Payload` into the peer's slot and publish it.
    Push(Slot, Payload),
    /// Publish the peer's slot flag without a payload.
    Signal(Slot),
    /// Device wait for the peer's next publication of this rank's slot.
    Wait(Slot),
    SparkSend,
    /// Device wait for the wave, then `delta = shared + routed`.
    SparkLand,
    /// The RTX expert owner: `delta = routed + shared`.
    LocalExperts,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    Local(Local),
    Join(Join),
}

/// The prefill hook an entry belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    /// After the embedding (`begin_prefill_unit`).
    Entry,
    Attention,
    /// A coordinator-local FFN (`local_ffn`).
    Ffn,
    Send,
    Land,
    /// The final norm of a decode/verify step (a prefill unit norms in `head`).
    Tail,
    /// Pair reuse fence after the last read (end_unit in prefill).
    Exit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Entry {
    pub layer: usize,
    pub phase: Phase,
    pub op: Op,
}

/// A run of one rank's entries in host order: one join, or one section of locals.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub rank: usize,
    pub range: Range<usize>,
    pub section: bool,
}

#[derive(Debug)]
pub struct Plan {
    /// Each rank's entries of one step, in stream order.
    pub ranks: Vec<Vec<Entry>>,
    /// The whole step in host order.
    pub step: Vec<Chunk>,
    hooks: HashMap<(usize, Phase), Vec<Chunk>>,
}

impl Plan {
    pub fn build(cfg: &Ling3Config, ranks: usize, route: impl Fn(usize) -> Ffn) -> Result<Self, PlanError> {
        if !matches!(ranks, 1 | 2) { return Err(PlanError::Ranks(ranks)); }
        let pair = ranks == 2;
        let mut steps: Vec<Vec<Entry>> = vec![Vec::new(); ranks];
        let mut put = |rank: usize, layer: usize, phase: Phase, ops: &[Op]| {
            steps[rank].extend(ops.iter().map(|&op| Entry { layer, phase, op }));
        };
        use {Join::*, Local::*, Op::{Join as J, Local as L}};
        if pair {
            put(0, 0, Phase::Entry, &[J(Push(Slot::Ffn, Payload::Hidden))]);
            put(1, 0, Phase::Entry, &[J(Wait(Slot::Ffn)), L(AdoptHidden)]);
        }
        let exchange = |slot: Slot| [J(Push(slot, Payload::Partial)), J(Wait(slot)), L(ReduceDelta(slot))];
        for layer in 0..cfg.layers {
            for rank in 0..ranks {
                let phase = Phase::Attention;
                match mla_owner(cfg, layer, ranks) {
                    None => {
                        put(rank, layer, phase, &[L(NormIn), L(Kda)]);
                        if pair { put(rank, layer, phase, &exchange(Slot::Attention)); }
                        put(rank, layer, phase, &[L(ResidualAttn), L(NormPost)]);
                    }
                    Some(owner) if owner == rank => {
                        put(rank, layer, phase, &[L(NormIn), L(Mla), L(ResidualAttn)]);
                        if pair { put(rank, layer, phase, &[J(Push(Slot::Attention, Payload::Update))]); }
                        put(rank, layer, phase, &[L(NormPost)]);
                    }
                    Some(_) => put(rank, layer, phase, &[J(Wait(Slot::Attention)), L(AdoptUpdate), L(NormPost)]),
                }
            }
            match route(layer) {
                Ffn::Dense => {
                    for rank in 0..ranks {
                        put(rank, layer, Phase::Ffn, &[L(Dense)]);
                        if pair { put(rank, layer, Phase::Ffn, &exchange(Slot::Ffn)); }
                        put(rank, layer, Phase::Ffn, &[L(ResidualFfn)]);
                    }
                }
                Ffn::Local => {
                    if pair {
                        put(0, layer, Phase::Ffn, &[
                            L(Shared), J(Wait(Slot::Ffn)), L(ReduceShared), J(Signal(Slot::Ffn)),
                            L(Router), J(LocalExperts), J(Wait(Slot::Ffn)), L(ReduceLocalFfn),
                            J(Push(Slot::Ffn, Payload::Delta)), L(ResidualFfn),
                        ]);
                        put(1, layer, Phase::Ffn, &[
                            L(Shared), J(Push(Slot::Ffn, Payload::Partial)),
                            L(Router), J(LocalExperts),
                            J(Wait(Slot::Ffn)), J(Push(Slot::Ffn, Payload::Delta)),
                            J(Wait(Slot::Ffn)), L(ResidualFfnPeer),
                        ]);
                    } else {
                        put(0, layer, Phase::Ffn, &[L(Router), L(Shared), J(LocalExperts), L(ResidualFfn)]);
                    }
                }
                Ffn::Spark => {
                    put(0, layer, Phase::Send, &[L(Router), J(SparkSend), L(Shared)]);
                    if pair {
                        put(0, layer, Phase::Send, &[J(Wait(Slot::Ffn)), L(ReduceShared)]);
                        put(1, layer, Phase::Send, &[L(Shared), J(Push(Slot::Ffn, Payload::Partial))]);
                        put(0, layer, Phase::Land, &[J(SparkLand), J(Push(Slot::Ffn, Payload::Delta)), L(ResidualFfn)]);
                        put(1, layer, Phase::Land, &[J(Wait(Slot::Ffn)), L(ResidualFfnPeer)]);
                    } else {
                        put(0, layer, Phase::Land, &[J(SparkLand), L(ResidualFfn)]);
                    }
                }
            };
        }
        // Keep the last residual, norm and vocabulary head on the same
        // stream before the pair reuse fence. Native capture discards graphs
        // of two nodes or fewer. Prefill issues the fence in end_unit.
        put(ranks - 1, cfg.layers, Phase::Tail, &[L(NormFinal)]);
        if pair {
            put(1, cfg.layers, Phase::Exit, &[J(Signal(Slot::Attention))]);
            put(0, cfg.layers, Phase::Exit, &[J(Wait(Slot::Attention))]);
        }
        let spans: Vec<Range<usize>> = steps.iter().map(|entries| 0..entries.len()).collect();
        let (step, _) = order(&steps, &spans).map_err(|(a, b)| PlanError::Deadlock(a, b))?;
        let mut keys: Vec<(usize, Phase)> = Vec::new();
        for entry in steps.iter().flatten() {
            if !keys.contains(&(entry.layer, entry.phase)) { keys.push((entry.layer, entry.phase)); }
        }
        let mut hooks = HashMap::new();
        for (layer, phase) in keys {
            let spans: Vec<Range<usize>> = steps.iter().map(|entries| {
                let of = |entry: &Entry| entry.layer == layer && entry.phase == phase;
                let start = entries.iter().position(of).unwrap_or(0);
                start..start + entries[start..].iter().take_while(|entry| of(entry)).count()
            }).collect();
            let (chunks, balanced) = order(&steps, &spans).map_err(|_| PlanError::Unbalanced(phase, layer))?;
            if !balanced { return Err(PlanError::Unbalanced(phase, layer)); }
            hooks.insert((layer, phase), chunks);
        }
        let plan = Self { ranks: steps, step, hooks };
        plan.check_reuse()?;
        Ok(plan)
    }

    /// The host-ordered chunks of one prefill hook (empty when the hook has no entry).
    pub fn hook(&self, layer: usize, phase: Phase) -> &[Chunk] {
        self.hooks.get(&(layer, phase)).map_or(&[], Vec::as_slice)
    }

    /// The receive slot rule over the step repeated on one lane: a push into a slot follows,
    /// through a wait on the pusher's stream, a peer publication queued after the last reader
    /// of the slot's previous payload.
    fn check_reuse(&self) -> Result<(), PlanError> {
        if self.ranks.len() != 2 { return Ok(()); }
        let ops: Vec<Vec<Op>> = self.ranks.iter()
            .map(|entries| entries.iter().chain(entries).map(|entry| entry.op).collect()).collect();
        let slot_of = |op: Op, publish: bool| match op {
            Op::Join(Join::Push(slot, _) | Join::Signal(slot)) if publish => Some(slot),
            Op::Join(Join::Wait(slot)) if !publish => Some(slot),
            _ => None,
        };
        for to in 0..2 {
            let from = 1 - to;
            // The peer op index each wait on `from`'s stream is ordered behind (prefix maximum).
            let mut known = vec![None; ops[from].len()];
            let mut latest: Option<usize> = None;
            let mut published: HashMap<Slot, Vec<usize>> = HashMap::new();
            for (index, &op) in ops[to].iter().enumerate() {
                if let Some(slot) = slot_of(op, true) { published.entry(slot).or_default().push(index); }
            }
            let mut taken: HashMap<Slot, usize> = HashMap::new();
            for (index, &op) in ops[from].iter().enumerate() {
                if let Some(slot) = slot_of(op, false) {
                    let nth = taken.entry(slot).or_default();
                    latest = latest.max(published.get(&slot).and_then(|pushes| pushes.get(*nth)).copied());
                    *nth += 1;
                }
                known[index] = latest;
            }
            for slot in [Slot::Attention, Slot::Ffn] {
                // Payload pushes into `to`'s slot, and the last reader of each on `to`'s stream.
                let pushes: Vec<usize> = ops[from].iter().enumerate()
                    .filter(|(_, op)| matches!(op, Op::Join(Join::Push(s, _)) if *s == slot)).map(|(i, _)| i).collect();
                let mut payload = ops[from].iter().filter_map(|&op| match op {
                    Op::Join(Join::Push(s, _)) if s == slot => Some(true),
                    Op::Join(Join::Signal(s)) if s == slot => Some(false),
                    _ => None,
                });
                let mut readers: Vec<usize> = Vec::new();
                for (index, &op) in ops[to].iter().enumerate() {
                    match op {
                        Op::Join(Join::Wait(s)) if s == slot => {
                            if payload.next() == Some(true) { readers.push(index); }
                        }
                        Op::Local(local) if local.reads() == Some(slot) => {
                            if let Some(last) = readers.last_mut() { *last = index; }
                        }
                        _ => {}
                    }
                }
                for (reader, &push) in readers.iter().zip(pushes.iter().skip(1)) {
                    if known[push].is_none_or(|peer| peer <= *reader) {
                        return Err(PlanError::SlotReuse { rank: to, slot, push, reader: *reader });
                    }
                }
            }
        }
        Ok(())
    }
}

/// Host order of `spans` (one entry range per rank): each rank runs until a wait whose
/// publication the peer has not queued. Returns the chunks and whether every publication
/// was waited; the blocked entries on a deadlock.
#[allow(clippy::type_complexity)]
fn order(steps: &[Vec<Entry>], spans: &[Range<usize>]) -> Result<(Vec<Chunk>, bool), (Option<usize>, Option<usize>)> {
    let mut at: Vec<usize> = spans.iter().map(|span| span.start).collect();
    let mut pending: HashMap<(usize, Slot), usize> = HashMap::new();
    let mut chunks: Vec<Chunk> = Vec::new();
    loop {
        let mut progressed = false;
        for rank in 0..steps.len() {
            while at[rank] < spans[rank].end {
                let index = at[rank];
                match steps[rank][index].op {
                    Op::Local(_) => match chunks.last_mut() {
                        Some(chunk) if chunk.section && chunk.rank == rank && chunk.range.end == index
                            && steps[rank].get(index + 1).is_none_or(|next| next.phase != Phase::Tail) => {
                            chunk.range.end += 1;
                        }
                        _ => chunks.push(Chunk { rank, range: index..index + 1, section: true }),
                    },
                    Op::Join(join) => {
                        match join {
                            Join::Push(slot, _) | Join::Signal(slot) => *pending.entry((1 - rank, slot)).or_default() += 1,
                            Join::Wait(slot) => match pending.get_mut(&(rank, slot)) {
                                Some(count) if *count > 0 => *count -= 1,
                                _ => break,
                            },
                            Join::SparkSend | Join::SparkLand | Join::LocalExperts => {}
                        }
                        chunks.push(Chunk { rank, range: index..index + 1, section: false });
                    }
                }
                at[rank] += 1;
                progressed = true;
            }
        }
        if at.iter().zip(spans).all(|(at, span)| *at == span.end) {
            return Ok((chunks, pending.values().all(|&count| count == 0)));
        }
        if !progressed {
            let blocked = |rank: usize| (rank < at.len() && at[rank] < spans[rank].end).then(|| at[rank]);
            return Err((blocked(0), blocked(1)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::peer_split::order::{check, Schedule};
    use cuteafd_loader_ling3::families::ling3::Ling3Attention;

    fn config() -> Ling3Config { super::super::options::tests::config() }

    /// Dense below `first_dense`, Spark above: the only pair layout this stage runs.
    fn spark(cfg: &Ling3Config) -> impl Fn(usize) -> Ffn + '_ {
        |layer| if layer < cfg.first_dense { Ffn::Dense } else { Ffn::Spark }
    }

    fn locals(plan: &Plan, rank: usize, layer: usize) -> Vec<Local> {
        plan.ranks[rank].iter().filter(|entry| entry.layer == layer)
            .filter_map(|entry| match entry.op { Op::Local(local) => Some(local), Op::Join(_) => None }).collect()
    }

    /// One GPU keeps the reference order, and a whole step is one section between host joins.
    #[test]
    fn one_rank_runs_the_reference_order_in_sections_between_joins() {
        use Local::*;
        let cfg = config();
        let plan = Plan::build(&cfg, 1, spark(&cfg)).unwrap();
        assert_eq!(locals(&plan, 0, 0), [NormIn, Kda, ResidualAttn, NormPost, Dense, ResidualFfn]);
        assert_eq!(locals(&plan, 0, 7), [NormIn, Mla, ResidualAttn, NormPost, Router, Shared, ResidualFfn]);
        assert_eq!(locals(&plan, 0, cfg.layers), [NormFinal]);
        let joins = |join: Join| plan.ranks[0].iter().filter(|entry| entry.op == Op::Join(join)).count();
        let moe = cfg.layers - cfg.first_dense;
        assert_eq!((joins(Join::SparkSend), joins(Join::SparkLand), joins(Join::LocalExperts)), (moe, moe, 0));
        // Sections: the dense layers through the first router, then shared and residual through
        // the next router between every send and land.
        let sections: Vec<&Chunk> = plan.step.iter().filter(|chunk| chunk.section).collect();
        assert_eq!(sections.len(), 2 * moe + 1);
        assert_eq!(sections.last().unwrap().range.len(), 2);
        assert_eq!(sections[0].range, 0..6 * cfg.first_dense + 5);
        assert!(plan.step.iter().all(|chunk| chunk.rank == 0));
        assert_eq!(plan.step.iter().map(|chunk| chunk.range.len()).sum::<usize>(), plan.ranks[0].len());
        // Onboarded layers run the RTX owner between two sections.
        let local = Plan::build(&cfg, 1, |layer| if layer < cfg.first_dense { Ffn::Dense } else { Ffn::Local }).unwrap();
        assert_eq!(local.hook(9, Phase::Ffn).iter().map(|chunk| chunk.section).collect::<Vec<_>>(), [true, false, true]);
        assert!(local.hook(9, Phase::Send).is_empty());
    }

    /// The pair: KDA and dense FFN reduce both ranks' partials, an MLA layer has one whole
    /// owner, a Spark layer reduces the shared expert on rank 0 and returns the delta.
    #[test]
    fn a_pair_splits_kda_and_ffn_and_gives_each_mla_layer_one_owner() {
        use Local::*;
        let cfg = config();
        let plan = Plan::build(&cfg, 2, spark(&cfg)).unwrap();
        for rank in 0..2 {
            let mut expected = vec![NormIn, Kda, ReduceDelta(Slot::Attention), ResidualAttn, NormPost, Dense,
                ReduceDelta(Slot::Ffn), ResidualFfn];
            if rank == 1 { expected.insert(0, AdoptHidden); }
            assert_eq!(locals(&plan, rank, 0), expected, "rank {rank}");
        }
        let mla: Vec<usize> = (0..cfg.layers).filter(|&layer| cfg.attention[layer] == Ling3Attention::Mla).collect();
        assert_eq!(mla, [7, 15, 23, 31, 39, 47, 55, 63, 71]);
        for (ordinal, &layer) in mla.iter().enumerate() {
            let owner = ordinal % 2;
            assert_eq!(mla_owner(&cfg, layer, 2), Some(owner));
            assert_eq!(locals(&plan, owner, layer)[..3], [NormIn, Mla, ResidualAttn]);
            assert_eq!(locals(&plan, 1 - owner, layer)[..2], [AdoptUpdate, NormPost]);
            assert!(!locals(&plan, 1 - owner, layer).contains(&Mla));
        }
        assert_eq!(locals(&plan, 0, 8), [NormIn, Kda, ReduceDelta(Slot::Attention), ResidualAttn, NormPost, Router,
            Shared, ReduceShared, ResidualFfn]);
        assert_eq!(locals(&plan, 1, 8), [NormIn, Kda, ReduceDelta(Slot::Attention), ResidualAttn, NormPost, Shared,
            ResidualFfnPeer]);
        // Only rank 0 touches the Spark link; the head rank norms.
        assert!(plan.ranks[1].iter().all(|entry| !matches!(entry.op, Op::Join(Join::SparkSend | Join::SparkLand))));
        assert_eq!((locals(&plan, 0, cfg.layers), locals(&plan, 1, cfg.layers)), (vec![], vec![NormFinal]));
        // RTX-onboarded routed experts on a pair: both ranks compute TP2 shared + routed,
        // rank 0 reduces shared then routed+shared and returns delta to rank 1.
        let local_plan = Plan::build(&cfg, 2, |layer| if layer < cfg.first_dense { Ffn::Dense } else { Ffn::Local }).unwrap();
        assert_eq!(locals(&local_plan, 0, 8), [NormIn, Kda, ReduceDelta(Slot::Attention), ResidualAttn, NormPost,
            Shared, ReduceShared, Router, ReduceLocalFfn, ResidualFfn]);
        assert_eq!(locals(&local_plan, 1, 8), [NormIn, Kda, ReduceDelta(Slot::Attention), ResidualAttn, NormPost,
            Shared, Router, ResidualFfnPeer]);
        assert_eq!(local_plan.ranks[0].iter().filter(|e| e.op == Op::Join(Join::LocalExperts)).count(),
            cfg.layers - cfg.first_dense);
        assert_eq!(local_plan.ranks[1].iter().filter(|e| e.op == Op::Join(Join::LocalExperts)).count(),
            cfg.layers - cfg.first_dense);
        assert_eq!(Plan::build(&cfg, 3, spark(&cfg)).unwrap_err(), PlanError::Ranks(3));
    }

    /// A section never contains a join, and what it reads from the peer was waited before it.
    #[test]
    fn sections_hold_only_rank_local_launches() {
        let cfg = config();
        for ranks in [1, 2] {
            let plan = Plan::build(&cfg, ranks, spark(&cfg)).unwrap();
            let mut covered = vec![0usize; ranks];
            for chunk in &plan.step {
                assert_eq!(chunk.range.start, covered[chunk.rank], "each rank's chunks are its stream order");
                covered[chunk.rank] = chunk.range.end;
                let entries = &plan.ranks[chunk.rank][chunk.range.clone()];
                if chunk.section { assert!(entries.iter().all(|entry| matches!(entry.op, Op::Local(_)))); }
                else { assert!(entries.len() == 1 && matches!(entries[0].op, Op::Join(_))); }
            }
            let tail = plan.step.iter().find(|chunk| chunk.section &&
                plan.ranks[chunk.rank][chunk.range.end - 1].phase == Phase::Tail).unwrap();
            assert_eq!(tail.rank, ranks - 1);
            assert_eq!(tail.range.len(), 2);
            assert_eq!(plan.ranks[tail.rank][tail.range.start].op, Op::Local(
                if ranks == 1 { Local::ResidualFfn } else { Local::ResidualFfnPeer }));
            assert_eq!(covered, plan.ranks.iter().map(Vec::len).collect::<Vec<_>>());
        }
    }

    fn record(schedule: &mut Schedule, plan: &Plan, chunks: &[Chunk], lane: usize) {
        for chunk in chunks.iter().filter(|chunk| !chunk.section) {
            let entry = plan.ranks[chunk.rank][chunk.range.start];
            let label = format!("lane {lane} layer {} {:?}", entry.layer, entry.op);
            match entry.op {
                Op::Join(Join::Push(slot, _) | Join::Signal(slot)) => schedule.push(chunk.rank, "ling3", slot.index(lane), label),
                Op::Join(Join::Wait(slot)) => schedule.wait(chunk.rank, "ling3", slot.index(lane), label),
                _ => {}
            }
        }
    }

    /// The shared cross-exchange order proof: decode steps back to back, and prefill units
    /// of several lanes whose hooks interleave layer by layer with every Spark wave out.
    #[test]
    fn the_pair_schedule_never_deadlocks() {
        let cfg = config();
        // Cover all-Spark, all-local (0 Sparks), and mixed onboarding transitions across
        // KDA and both alternating MLA owners (layers 7, 8, 15, 16, 63, 64, 71).
        for onboard in [0usize, 1, 4, 12, 60, 68] {
            let cut = cfg.first_dense + onboard;
            let plan = Plan::build(&cfg, 2, |layer| {
                if layer < cfg.first_dense { Ffn::Dense }
                else if layer < cut { Ffn::Local }
                else { Ffn::Spark }
            }).unwrap();
            let mut decode = Schedule::default();
            for _ in 0..3 {
                record(&mut decode, &plan, &plan.step, 0);
                decode.end_request();
            }
            check(&decode).unwrap();
            assert!(decode.streams.iter().all(|stream| !stream.is_empty()));
            for lanes in [1usize, 2, 4] {
                let mut prefill = Schedule::default();
                for lane in 0..lanes { record(&mut prefill, &plan, plan.hook(0, Phase::Entry), lane); }
                for layer in 0..cfg.layers {
                    for lane in 0..lanes {
                        record(&mut prefill, &plan, plan.hook(layer, Phase::Attention), lane);
                        record(&mut prefill, &plan, plan.hook(layer, Phase::Ffn), lane);
                        record(&mut prefill, &plan, plan.hook(layer, Phase::Send), lane);
                    }
                    // Lands in reverse: the order of landings is the pipeline's, not the plan's.
                    for lane in (0..lanes).rev() { record(&mut prefill, &plan, plan.hook(layer, Phase::Land), lane); }
                }
                for lane in 0..lanes { record(&mut prefill, &plan, plan.hook(cfg.layers, Phase::Exit), lane); }
                prefill.end_request();
                check(&prefill).unwrap();
            }
        }
    }

    /// Two slots per lane are enough: every rewrite of a receive slot is ordered behind the
    /// previous payload's last reader. Without the exit signal the next entry push is not.
    #[test]
    fn receive_slots_are_rewritten_only_behind_their_readers() {
        let cfg = config();
        let mut plan = Plan::build(&cfg, 2, spark(&cfg)).unwrap();
        plan.check_reuse().unwrap();
        for rank in 0..2 {
            plan.ranks[rank].retain(|entry| !matches!(entry.op,
                Op::Join(Join::Signal(_) | Join::Wait(Slot::Attention)) if entry.phase == Phase::Exit));
        }
        let error = plan.check_reuse().unwrap_err();
        assert!(matches!(error, PlanError::SlotReuse { rank: 1, slot: Slot::Ffn, .. }), "{error}");
        assert_eq!((Slot::Attention.index(0), Slot::Ffn.index(0), Slot::Attention.index(3)), (0, 1, 6));
        assert_eq!(SLOTS as u64, cuteafd_loader_ling3::families::ling3::workspace::PEER_SLOTS_PER_LANE);
    }
}
