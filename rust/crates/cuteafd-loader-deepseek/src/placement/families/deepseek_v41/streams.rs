//! CUDA streams of a V4.1 server, per GPU. The driver keeps 2 MiB for every four of them
//! ([`cuda_stream_slab_bytes`]), outside the allocator ledger.
use cuteafd_core::memory_layout::Basis;
use cuteafd_loader_placement::placement::planner::{cuda_stream_slab_bytes, Lifetime, Location, Refusal};
use super::admission::Opaque;

/// Allowance of the driver's stream slabs; a measured start replaces it.
pub const STREAM_SLABS: &str = "v41/driver-stream-slabs";
/// What the streams opened after that measurement add to them: prefix queues and replica streams.
pub const LATE_STREAM_SLABS: &str = "v41/late-stream-slabs";
/// The cache constructor opens these inside the GPU 1 backing sample. Producer passes follow it.
pub const REPLICA_BANK_SLABS: &str = "v41/late-stream-slabs/replica-bank";
pub const REPLICA_PASS_SLABS: &str = "v41/late-stream-slabs/replica-passes";
/// Snapshot streams of the KV bank, on GPU 0.
const KV_STREAMS: u64 = 3;

/// What decides how many streams a server holds at Ready, beside the solver's choices in [`Solved`].
#[derive(Debug, Clone, Copy)]
pub struct ServingStreams {
    pub gpus: usize,
    pub decode_lanes: u64,
    /// Prefill units in flight; each has its own pass over one shared storage set.
    pub prefill_slots: u64,
    /// Spark peers, which get links once a routed layer stays with them.
    pub sparks: bool,
    /// Decode lanes that draft, 0 without a drafter.
    pub draft_lanes: u64,
    /// The drafter's experts run as TP2 (`--tp2-dspark-experts`), with three peer streams per drafting lane.
    pub draft_pair: bool,
    /// Each rank keeps one sparse stream per direction instead of one local stream.
    pub dual_attention: bool,
    pub projections: super::owners::ProjectionSplit,
    /// GPU of a vision tower that is no candidate of the solve.
    pub vision: Option<usize>,
    /// Prefix host cache in coordinator memory.
    pub host_cache: bool,
    pub expert_usage: bool,
}

/// The solver's choices that open streams.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Solved {
    /// Routed layers run on RTX.
    pub local: bool,
    /// Routed layers stay on the Sparks.
    pub remote: bool,
    /// GPU of the chosen vision tower.
    pub vision: Option<usize>,
}

impl Solved {
    pub fn new(onboard: usize, routed: usize, vision: Option<usize>) -> Self {
        Self { local: onboard > 0, remote: onboard < routed, vision }
    }
}

impl ServingStreams {
    // Encoder/decoder placement: each destination gets the other GPU's 20 windows and
    // its compressed sources (one decoder, three encoder). The bank owns restore streams,
    // each pass owns independent commit publications, including slots sharing prefill storage.
    fn replica_streams(&self, gpu: usize) -> (u64, u64) {
        if self.gpus != 2 || !self.dual_attention { return (0, 0); }
        let bank = [20 + 1, 20 + 3][gpu];
        (bank, bank * (self.decode_lanes + self.prefill_slots))
    }

    /// Live streams per GPU at Ready.
    pub fn live(&self, solved: Solved) -> Vec<u64> {
        let mut live = self.without_media(solved);
        for gpu in self.vision.into_iter().chain(solved.vision) { live[gpu] += 1; }
        for (gpu, count) in live.iter_mut().enumerate() {
            let (bank, passes) = self.replica_streams(gpu);
            *count += bank + passes;
        }
        live
    }

    fn without_media(&self, solved: Solved) -> Vec<u64> {
        let (lanes, slots, drafts) = (self.decode_lanes, self.prefill_slots, self.draft_lanes);
        // Own and prefill links: each decode lane's, and one for all prefill slots.
        let links = if self.sparks && solved.remote { lanes + 1 } else { 0 };
        // Per GPU: usage snapshots, host cache store and restore.
        let each = u64::from(self.expert_usage) + 2 * u64::from(self.host_cache);
        if self.gpus == 1 {
            // Embedding, backbone 7 (mHC 2, query, output, shared, router, sparse), index 2, taps, Engram gates 2.
            let storage = 1 + 7 + 2 + 1 + 2;
            // A decode lane adds windows 2, a compressor per source 4, window batch, Engram rows 3, head 2, chain.
            let decode = storage + 2 + 4 + 1 + 3 + 2 + 1;
            // The slots share windows 2, one compressor and the Engram planes; only slot 0 owns a head (2 streams);
            // each slot has its batch, Engram 2, chain.
            let (shared, slot) = (storage + 2 + 1 + 1 + 2 * u64::from(slots > 0), 1 + 2 + 1);
            // Each lane's and slot's expert transport, with a local expert wave on it.
            let transports = (lanes + slots) * (1 + u64::from(solved.local));
            // Three windows of 3; main context, chain and terminal per lane.
            let drafter = if drafts > 0 { 9 + 3 * drafts } else { 0 };
            return vec![lanes * decode + shared + slots * slot + transports + links + drafter + each + KV_STREAMS];
        }
        // Backbone 6 (shared experts run as TP2) and index 2 on both. GPU 0: embedding, Engram gates 2. GPU 1: taps.
        // One rank stream for each layer owner on both GPUs, per decode
        // lane and once for the storage shared by all prefill slots.
        let extra = u64::from(self.dual_attention) + 2 * self.projections.enabled().count() as u64;
        let storage = [6 + 2 + 1 + 2 + extra, 6 + 2 + 1 + extra];
        // Windows 2 and the compressors (3 and 1); peer hop and chain; Engram rows 3 and the suffix; head 2 and 7
        // (for prefill slots, only slot 0 owns a target head; slots 1.. only run encoder units).
        let decode = [storage[0] + 2 + 3 + 2 + 4 + 2, storage[1] + 2 + 1 + 2 + 7];
        let shared = [storage[0] + 2 + 1 + 1 + 2 * u64::from(slots > 0), storage[1] + 2 + 1 + 7 * u64::from(slots > 0)];
        let slot = [2 + 2 + 1, 2];
        // One TP2 expert set per decode lane and one for the slots: execution, shared, routed, reduce, transfer.
        let tp2 = 5 * (lanes + 1);
        // GPU 1: windows 9, per lane main context, chain, terminal and head 2. GPU 0 per lane: head, and three peers
        // of split experts.
        let drafter = if drafts > 0 { [(1 + 3 * u64::from(self.draft_pair)) * drafts, 9 + 5 * drafts] } else { [0, 0] };
        vec![lanes * decode[0] + shared[0] + slots * slot[0] + tp2 + drafter[0] + each + KV_STREAMS,
            lanes * decode[1] + shared[1] + slots * slot[1] + tp2 + drafter[1] + each + lanes + slots + links]
    }

    /// The slabs as allowances of a plan with these choices.
    pub fn allowances(&self, solved: Solved) -> Result<Vec<Opaque>, Refusal> {
        self.allowances_with_partial(solved, 0, 0)
    }

    /// Like [`Self::allowances`], charging additional GPU 0 streams opened by partial expert
    /// caching (`extra_before`: GPU 0 local expert wave stream when `P == 0 && S > 0`;
    /// `extra_late`: `GpuRepackExecutor` stream created after the pre-pool measurement when
    /// `EXPERT_SWAP_BOUNDARY=on` is active).
    pub fn allowances_with_partial(
        &self,
        solved: Solved,
        extra_before: u64,
        extra_late: u64,
    ) -> Result<Vec<Opaque>, Refusal> {
        let mut before_delta = vec![0i64; self.gpus];
        let mut late_extra = vec![0u64; self.gpus];
        if self.gpus > 0 {
            before_delta[0] = i64::try_from(extra_before)
                .map_err(|_| Refusal::Overflow("V4.1 partial stream delta"))?;
            late_extra[0] = extra_late;
        }
        self.allowances_with_partial_per_gpu(solved, &before_delta, &late_extra)
    }

    /// Per-GPU generalization of [`Self::allowances_with_partial`]:
    /// - `before_delta[gpu]`: signed stream delta opened before the pre-pool measurement
    ///   (e.g. `+1` on 1×RTX when `P == 0`, or `-2` per card on 2×RTX when `P == 0` omits
    ///   prefill's `OwnerPair` routed streams).
    /// - `late_extra[gpu]`: streams opened after the pre-pool measurement (e.g. `1` per card
    ///   for `GpuRepackExecutor` under `EXPERT_SWAP_BOUNDARY=on`).
    pub fn allowances_with_partial_per_gpu(
        &self,
        solved: Solved,
        before_delta: &[i64],
        late_extra: &[u64],
    ) -> Result<Vec<Opaque>, Refusal> {
        if self.dual_attention && self.gpus != 2 {
            return Err(Refusal::InvalidFact("V4.1 dual attention requires two GPUs".into()));
        }
        if before_delta.len() != self.gpus || late_extra.len() != self.gpus {
            return Err(Refusal::InvalidFact("V4.1 partial stream deltas differ from GPU count".into()));
        }
        if self.gpus != 2 && self.projections.enabled().next().is_some() {
            return Err(Refusal::InvalidFact("V4.1 split projections require two GPUs".into()));
        }
        let owner = |gpu: usize, bytes, group: &str, live: u64| Opaque {
            location: Location::coordinator(gpu as u8), bytes, basis: Basis::Calibrated, lifetime: Lifetime::RESIDENT,
            source: format!("{group}/gpu{gpu} ({live} live streams, SM120 driver/runtime13020 LAZY, #1511 2026-11-08)"),
            // The driver holds them whatever `GPU_RESERVE` says.
            physical: true,
        };
        let mut out = Vec::new();
        for (gpu, base_live) in self.live(solved).into_iter().enumerate() {
            let adjusted_base = if before_delta[gpu] >= 0 {
                base_live.checked_add(before_delta[gpu] as u64)
            } else {
                base_live.checked_sub(before_delta[gpu].unsigned_abs())
            }
            .ok_or(Refusal::Overflow("V4.1 partial stream count"))?;
            let gpu_late = late_extra[gpu];
            let live = adjusted_base
                .checked_add(gpu_late)
                .ok_or(Refusal::Overflow("V4.1 partial late stream count"))?;
            let late = (if gpu == 0 { KV_STREAMS } else { 0 }) + 2 * u64::from(self.host_cache) + gpu_late;
            let (bank, passes) = self.replica_streams(gpu);
            let before = live
                .checked_sub(late + bank + passes)
                .ok_or(Refusal::Overflow("V4.1 pre-pool stream count"))?;
            let mut charged = cuda_stream_slab_bytes(before)?;
            out.push(owner(gpu, charged, STREAM_SLABS, before));
            // Round cumulative counts at each measurement boundary. Local prefix queues
            // can move into the pre-pool sample. Neither replica owner can.
            for (group, count) in [(LATE_STREAM_SLABS, before + late),
                (REPLICA_BANK_SLABS, live - passes), (REPLICA_PASS_SLABS, live)] {
                let bytes = cuda_stream_slab_bytes(count)?;
                if bytes > charged { out.push(owner(gpu, bytes - charged, group, count)); }
                charged = bytes;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL_LOCAL: Solved = Solved { local: true, remote: false, vision: None };
    const ALL_REMOTE: Solved = Solved { local: false, remote: true, vision: None };
    const MIXED: Solved = Solved { local: true, remote: true, vision: None };

    fn exl3_min() -> ServingStreams {
        ServingStreams { gpus: 1, decode_lanes: 1, prefill_slots: 3, sparks: true, draft_lanes: 0, draft_pair: false, dual_attention: false, projections: Default::default(),
            vision: None, host_cache: true, expert_usage: true }
    }
    fn exl3_max() -> ServingStreams {
        ServingStreams { gpus: 2, decode_lanes: 2, prefill_slots: 1, sparks: false, vision: Some(0), ..exl3_min() }
    }
    fn official_max() -> ServingStreams {
        ServingStreams { gpus: 2, decode_lanes: 2, draft_lanes: 2, draft_pair: true, host_cache: false, ..exl3_min() }
    }

    /// `stream_census` of starts on 2026-12-15 and 12-16 (#899), minus the idle heads on prefill slots 1.. (#911):
    /// 2 streams/slot on 1 GPU (-4 for 3 slots) and [2, 7] streams/slot on 2 GPUs (-4 / -14 for 3 slots).
    #[test]
    fn counts_match_the_census_of_real_starts() {
        let total = |streams: ServingStreams, solved| streams.live(solved).iter().sum::<u64>();
        assert_eq!(total(exl3_min(), ALL_REMOTE), 69);
        assert_eq!(total(ServingStreams { draft_lanes: 1, ..exl3_min() }, ALL_REMOTE), 81);
        assert_eq!(total(exl3_max(), ALL_LOCAL), 176);
        assert_eq!(total(ServingStreams { draft_lanes: 2, draft_pair: true, ..exl3_max() }, ALL_LOCAL), 203);
        assert_eq!(total(ServingStreams { draft_lanes: 1, host_cache: false, ..exl3_min() }, MIXED), 83);
        assert_eq!(total(official_max(), MIXED), 217);
    }

    #[test]
    fn split_projection_streams_join_the_pre_pool_sample_once_per_storage_set() {
        use super::super::owners::ProjectionSplit;
        for (query, output, extra) in [(true, false, 2), (false, true, 2), (true, true, 4)] {
            let projections = ProjectionSplit { query, output };
            assert!(ServingStreams { projections, ..exl3_min() }.allowances(MIXED).is_err());
            for decode_lanes in [1, 2] {
                let base = ServingStreams { dual_attention: true, decode_lanes, ..official_max() };
                let split = ServingStreams { projections, ..base };
                assert!(split.allowances_with_partial_per_gpu(MIXED, &[0], &[0, 0]).is_err());
                assert!(split.allowances_with_partial_per_gpu(MIXED, &[0, 0], &[0]).is_err());
                // Before measurement each GPU loses two routed streams and opens one repack stream.
                let slabs = split.allowances_with_partial_per_gpu(MIXED, &[-1, -1], &[0, 0]).unwrap();
                for gpu in 0..2 {
                    let live = base.live(MIXED)[gpu] + extra * (decode_lanes + 1);
                    assert_eq!(split.live(MIXED)[gpu], live);
                    let (bank, passes) = split.replica_streams(gpu);
                    let before = live - 1 - bank - passes - if gpu == 0 { KV_STREAMS } else { 0 };
                    let local = || slabs.iter().filter(|s| s.location == Location::coordinator(gpu as u8));
                    assert_eq!(local().find(|s| s.source.starts_with(STREAM_SLABS)).unwrap().bytes,
                        cuda_stream_slab_bytes(before).unwrap());
                    assert_eq!(local().map(|s| s.bytes).sum::<u64>(), cuda_stream_slab_bytes(live - 1).unwrap());
                }
            }
        }
    }

    /// The measurement sees the slabs of the streams open by then; the KV bank's three on GPU 0 and the host cache's
    /// two per GPU come later.
    #[test]
    fn streams_opened_after_the_measurement_keep_their_own_slabs() {
        let slabs = |streams: ServingStreams, solved| [STREAM_SLABS, LATE_STREAM_SLABS].map(|group| {
            let owners = streams.allowances(solved).unwrap();
            assert!(owners.iter().all(|owner| owner.physical));
            (0..streams.gpus).map(|gpu| owners.iter().filter(|owner| owner.location == Location::coordinator(gpu as u8)
                && owner.source.starts_with(group)).map(|owner| owner.bytes >> 20).sum()).collect::<Vec<u64>>()
        });
        // 3 prefill slots: slot 0 keeps its head ([2, 7] streams); slots 1..2 save 4 streams on GPU 0 and 14 on GPU 1.
        assert_eq!(slabs(official_max(), MIXED), [vec![52, 56], vec![2, 0]]);
        // 1 prefill slot: unchanged (100 and 103 live streams, 95 and 101 at the measurement).
        let drafting = ServingStreams { draft_lanes: 2, draft_pair: true, ..exl3_max() };
        assert_eq!(drafting.live(ALL_LOCAL), [100, 103]);
        let dual = ServingStreams { dual_attention: true, ..drafting };
        assert_eq!(dual.live(ALL_LOCAL), [103 + 4 * 21, 106 + 4 * 23]);
        assert_eq!(slabs(dual, ALL_LOCAL), [vec![50, 52], vec![44, 48]]);
        // Three slots share the additional prefill stream even with one decode lane.
        let one = ServingStreams { decode_lanes: 1, draft_lanes: 0, ..official_max() };
        let split = ServingStreams { dual_attention: true, ..one };
        assert_eq!(split.live(MIXED), [one.live(MIXED)[0] + 2 + 5 * 21, one.live(MIXED)[1] + 2 + 5 * 23]);
        assert_eq!(slabs(drafting, ALL_LOCAL), [vec![48, 50], vec![2, 2]]);
        assert_eq!(slabs(exl3_max(), ALL_LOCAL), [vec![44, 42], vec![2, 0]]);
        let split = ServingStreams { dual_attention: true, ..exl3_max() };
        assert_eq!(split.live(ALL_LOCAL), [179, 179]);
        assert_eq!(slabs(split, ALL_LOCAL), [vec![46, 42], vec![44, 48]]);
        assert!(ServingStreams { dual_attention: true, ..exl3_min() }.allowances(ALL_REMOTE).is_err());
        // 69 and 81 live streams, 64 and 76 at the measurement (-4 from slots 1..2 having no head).
        assert_eq!(slabs(exl3_min(), ALL_REMOTE), [vec![32], vec![2]]);
        assert_eq!(slabs(ServingStreams { draft_lanes: 1, ..exl3_min() }, ALL_REMOTE), [vec![38], vec![2]]);
    }

    #[test]
    fn peer_bank_growth_depends_on_prefix_slab_occupancy() {
        let plain = ServingStreams { dual_attention: true, ..exl3_max() };
        let drafting = ServingStreams { draft_lanes: 2, draft_pair: true, ..plain };
        // GPU 1 starts the bank at 87 or 106 streams. Adding the same 23 streams
        // costs six or five slabs respectively, before producer passes begin.
        for (recipe, mib) in [(plain, 12u64), (drafting, 10)] {
            let owners = recipe.allowances(ALL_LOCAL).unwrap();
            let bank = owners.iter().find(|a| a.location == Location::coordinator(1)
                && a.source.starts_with(REPLICA_BANK_SLABS)).unwrap();
            assert_eq!(bank.bytes, mib << 20);
        }
    }

    /// Only split drafter experts open peer streams on GPU 0: three per drafting lane.
    #[test]
    fn whole_drafter_experts_open_no_peer_streams() {
        let (split, whole) = (official_max().live(MIXED),
            ServingStreams { draft_pair: false, ..official_max() }.live(MIXED));
        assert_eq!([split[0] - whole[0], split[1] - whole[1]], [6, 0]);
    }

    #[test]
    fn each_choice_of_the_solve_opens_its_own_streams() {
        let min = exl3_min();
        // One transport per slot and lane gets a local wave; the links of one lane and the slots go with the last remote layer.
        assert_eq!(min.live(MIXED)[0] - min.live(ALL_REMOTE)[0], 4);
        assert_eq!(min.live(MIXED)[0] - min.live(ALL_LOCAL)[0], 2);
        for gpu in 0..2 {
            let mut live = official_max().live(MIXED);
            live[gpu] += 1;
            assert_eq!(official_max().live(Solved { vision: Some(gpu), ..MIXED }), live);
        }
    }
}
