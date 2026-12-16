//! CUDA streams of a V4.1 server, per GPU. The driver keeps 2 MiB for every four of them
//! ([`cuda_stream_slab_bytes`]), outside the allocator ledger.
use cuteafd_core::memory_layout::Basis;
use cuteafd_loader_placement::placement::planner::{cuda_stream_slab_bytes, Lifetime, Location, Refusal};
use super::admission::Opaque;

/// Allowance of the driver's stream slabs; a measured start replaces it.
pub const STREAM_SLABS: &str = "v41/driver-stream-slabs";

/// What decides how many streams a server holds at Ready.
#[derive(Debug, Clone, Copy)]
pub struct ServingStreams {
    pub gpus: usize,
    pub decode_lanes: u64,
    /// Prefill units in flight; each has its own pass over one shared storage set.
    pub prefill_slots: u64,
    pub spark_links: bool,
    pub local_experts: bool,
    /// Decode lanes that draft, 0 without a drafter.
    pub draft_lanes: u64,
    /// Vision tower on GPU 0.
    pub vision: bool,
    /// Prefix host cache in coordinator memory.
    pub host_cache: bool,
    pub expert_usage: bool,
}

impl ServingStreams {
    /// Live streams per GPU at Ready.
    pub fn live(&self) -> Vec<u64> {
        let (lanes, slots, drafts) = (self.decode_lanes, self.prefill_slots, self.draft_lanes);
        // Own and prefill links: each decode lane's, and one for all prefill slots.
        let links = if self.spark_links { lanes + 1 } else { 0 };
        // Per GPU: usage snapshots, host cache store and restore.
        let each = u64::from(self.expert_usage) + 2 * u64::from(self.host_cache);
        // GPU 0 also has the vision tower and the KV bank's three snapshot streams.
        let first = u64::from(self.vision) + 3;
        if self.gpus == 1 {
            // Embedding, backbone 7 (mHC 2, query, output, shared, router, sparse), index 2, taps, Engram gates 2.
            let storage = 1 + 7 + 2 + 1 + 2;
            // A decode lane adds windows 2, a compressor per source 4, window batch, Engram rows 3, head 2, chain.
            let decode = storage + 2 + 4 + 1 + 3 + 2 + 1;
            // The slots share windows 2, one compressor and the Engram planes; each has its batch, Engram 2, head 2, chain.
            let (shared, slot) = (storage + 2 + 1 + 1, 1 + 2 + 2 + 1);
            // Each lane's and slot's expert transport, with a local expert wave on it.
            let transports = (lanes + slots) * (1 + u64::from(self.local_experts));
            // Three windows of 3; main context, chain and terminal per lane.
            let drafter = if drafts > 0 { 9 + 3 * drafts } else { 0 };
            return vec![lanes * decode + shared + slots * slot + transports + links + drafter + each + first];
        }
        // Backbone 6 (shared experts run as TP2) and index 2 on both. GPU 0: embedding, Engram gates 2. GPU 1: taps.
        let storage = [6 + 2 + 1 + 2, 6 + 2 + 1];
        // Windows 2 and the compressors (3 and 1); peer hop and chain; Engram rows 3 and the suffix; head 2 and 7.
        let decode = [storage[0] + 2 + 3 + 2 + 4 + 2, storage[1] + 2 + 1 + 2 + 7];
        let shared = [storage[0] + 2 + 1 + 1, storage[1] + 2 + 1];
        let slot = [2 + 2 + 1 + 2, 2 + 7];
        // One TP2 expert set per decode lane and one for the slots: execution, shared, routed, reduce, transfer.
        let tp2 = 5 * (lanes + 1);
        // GPU 1: windows 9, per lane main context, chain, terminal and head 2. GPU 0 per lane: head, three expert peers.
        let drafter = if drafts > 0 { [4 * drafts, 9 + 5 * drafts] } else { [0, 0] };
        vec![lanes * decode[0] + shared[0] + slots * slot[0] + tp2 + drafter[0] + each + first,
            lanes * decode[1] + shared[1] + slots * slot[1] + tp2 + drafter[1] + each + lanes + slots + links]
    }

    /// The slabs as allowances of the plan.
    pub fn allowances(&self) -> Result<Vec<Opaque>, Refusal> {
        self.live().into_iter().enumerate().map(|(gpu, live)| Ok(Opaque {
            location: Location::coordinator(gpu as u8), bytes: cuda_stream_slab_bytes(live)?, basis: Basis::Calibrated,
            lifetime: Lifetime::RESIDENT,
            source: format!("{STREAM_SLABS}/gpu{gpu} ({live} live streams, SM120 driver/runtime13020 LAZY, #1511 2026-11-08)"),
            physical: false,
        })).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `stream_census` of starts on 2026-12-15 and 12-16 (#899).
    #[test]
    fn counts_match_the_census_of_real_starts() {
        let exl3_min = ServingStreams { gpus: 1, decode_lanes: 1, prefill_slots: 3, spark_links: true,
            local_experts: false, draft_lanes: 0, vision: false, host_cache: true, expert_usage: true };
        let exl3_max = ServingStreams { gpus: 2, decode_lanes: 2, prefill_slots: 1, spark_links: false,
            local_experts: true, vision: true, ..exl3_min };
        let official = ServingStreams { local_experts: true, draft_lanes: 1, host_cache: false, ..exl3_min };
        let total = |streams: ServingStreams| streams.live().iter().sum::<u64>();
        assert_eq!(total(exl3_min), 73);
        assert_eq!(total(ServingStreams { draft_lanes: 1, ..exl3_min }), 85);
        assert_eq!(total(exl3_max), 176);
        assert_eq!(total(ServingStreams { draft_lanes: 2, ..exl3_max }), 203);
        assert_eq!(total(official), 87);
        let official_max = ServingStreams { gpus: 2, decode_lanes: 2, draft_lanes: 2, ..official };
        assert_eq!(total(official_max), 235);
        // Before its KV bank exists, that start had 54 and 62 MiB outside the ledger.
        let live = official_max.live();
        assert_eq!([live[0] - 3, live[1]].map(|n| cuda_stream_slab_bytes(n).unwrap() >> 20), [54, 62]);
    }
}
