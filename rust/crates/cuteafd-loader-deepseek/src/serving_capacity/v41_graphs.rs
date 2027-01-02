//! Trace-qualified V4.1 inventories: each physical rank owns its measured base.

use anyhow::{ensure, Result};
use cuteafd_core::unqualified_work::UnqualifiedWorkWarning;
use cuteafd_loader_placement::placement::graph_reserve::{self, Resolved, WorkingSet};

/// One device's graph budget. Dual sparse attention adds incoming peer
/// graphs and replaces the local owner graph. Layer counts are per rank.
#[derive(Clone, Copy)]
pub struct V41GraphLayout {
    pub ranks: usize,
    pub lanes: u8,
    pub dual: Option<(u64, u64)>,
}

impl V41GraphLayout {
    /// Sparse startup_key retains (layer, exact rows) for each stable bank.
    /// Bucketed startup fills untraced widths. Exact mode can reach those same
    /// keys lazily. Neither the trace nor the extension is a second inventory.
    pub fn dual_working_set(self, rank: usize, rows: u32, buckets: bool) -> Result<WorkingSet> {
        ensure!(self.ranks == 2 && rank < 2 && self.lanes > 0, "invalid dual attention graph layout");
        ensure!((1..=cuteafd_core::V41_VOCAB_ROWS as u32).contains(&rows), "invalid V4.1 decode rows: {rows}");
        let (local, incoming) = self.dual.ok_or_else(|| anyhow::anyhow!("missing dual layer counts"))?;
        // #43916, SM120. Both 20-layer directions had identical page
        // growth, including the direction with two window-only layers.
        // Each entry is the first cumulative MiB sample containing every
        // width 1..=cap. Width 17 was first captured after all 54 traced
        // widths, so its envelope includes the traced 114 MiB. Width 59
        // completed the full 134 MiB set. Never add the two samples.
        const PREFIX_MIB: [u64; 64] = [
              2,   2,   6,   6,   8,  12,  12,  14,  16,  18,  22,  22,  26,  28,  28,  32,
            114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114, 114,
            114, 116, 116, 120, 122, 122, 122, 122, 122, 122, 122, 124, 124, 124, 124, 124,
            124, 128, 130, 130, 130, 130, 130, 130, 130, 130, 134, 134, 134, 134, 134, 134,
        ];
        let keys = incoming * u64::from(rows);
        let peer_bytes = if incoming == 20 && rows <= 64 {
            PREFIX_MIB[rows as usize - 1] << 20
        } else {
            // Beyond the sweep estimate by reachable keys, using the
            // full-bank average. This is not a measured upper bound.
            (keys * (134 << 20)).div_ceil(1280)
        };
        let mut measured = graph_reserve::v41_working_set(2, rank, self.lanes, rows, buckets)
            .ok_or_else(|| anyhow::anyhow!("missing V4.1 TP2 graph working set"))?;
        // #43946, SM120, both ranks. The base includes the fused owner.
        // Its local half + FFN handoff tail replace it. At 20 layers x 64
        // exact widths the net growth is 302 - 174 MiB per decode lane.
        // The earlier 254 - 148 MiB sample covers 54 noncontiguous widths,
        // not cap 54. Use the full-set mean per key for unmeasured shapes.
        const OWNER_DELTA: u64 = (302 - 174) << 20;
        let owner_bytes = (local * u64::from(rows) * OWNER_DELTA).div_ceil(20 * 64);
        measured.w1 += u64::from(self.lanes) * (peer_bytes + owner_bytes);
        Ok(measured)
    }

    pub fn dual_warning(self, rank: usize, rows: u32, policy: &Resolved) -> Option<UnqualifiedWorkWarning> {
        if policy.bytes == 0 || policy.is_user_total() { return None; }
        let (local, incoming) = self.dual?;
        let balanced = local == 20 && incoming == 20;
        if balanced && rows == 64 && self.lanes == 1 { return None; }
        Some(UnqualifiedWorkWarning::new("graph_reserve", "deepseek_v41",
            format!("dual GPU {rank}, {incoming} incoming layers, {local} local layers, {rows} rows, {} lanes", self.lanes),
            if balanced && rows == 64 {
                "peer graphs and local replacement delta use the SM120 one-lane census per lane"
            } else if balanced && rows < 64 {
                "peer graphs use the enclosing SM120 census, local replacement delta estimated by exact key count"
            } else {
                "peer graphs and local replacement delta extrapolated from 1280 keys each per lane on SM120"
            }))
    }

    pub fn reserve(self, rank: usize, rows: u32, graphs: bool, buckets: bool) -> Result<Resolved> {
        if graphs && self.dual.is_some() {
            let measured = self.dual_working_set(rank, rows, buckets)?;
            return Ok(graph_reserve::current_working_set(rank, measured)?);
        }
        Ok(graph_reserve::v41_current(self.ranks, rank, self.lanes, rows, graphs, buckets)?)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V41PrewarmEntry {
    pub rows: usize,
    pub pin: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V41DraftPrewarmEntry {
    pub requests: usize,
    pub width: usize,
    pub pin: bool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V41RankPrewarm {
    pub rank: usize,
    /// Sum of selected identities' measured capture shares, rounded once.
    pub reserve_base_bytes: u64,
    /// One physical allocation tail, not runtime policy headroom.
    pub reserve_extra_bytes: u64,
    pub entries: Vec<V41PrewarmEntry>,
    pub draft_entries: Vec<V41DraftPrewarmEntry>,
    pub prefill_entries: Vec<V41PrewarmEntry>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V41LayoutPrewarm {
    pub layout: usize,
    pub ranks: Vec<V41RankPrewarm>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct V41PrewarmList {
    pub schema_version: u32,
    pub family: String,
    pub layouts: Vec<V41LayoutPrewarm>,
}

pub fn v41_prewarm_list() -> &'static V41PrewarmList {
    static LIST: std::sync::OnceLock<V41PrewarmList> = std::sync::OnceLock::new();
    LIST.get_or_init(|| {
        let list: V41PrewarmList = serde_json::from_str(include_str!("../../../cuteafd-loader/src/serving_capacity/v41_prewarm.json"))
            .expect("checked-in V4.1 prewarm inventories");
        assert_eq!(list.schema_version, 2);
        assert_eq!(list.family, "deepseek_v41");
        list
    })
}

/// Unknown layouts never inherit another layout's measurements or pins.
pub fn v41_prewarm(ranks: usize, rank: usize) -> Option<&'static V41RankPrewarm> {
    v41_prewarm_list().layouts.iter().find(|list| list.layout == ranks)?
        .ranks.iter().find(|list| list.rank == rank)
}

pub fn v41_prewarm_rows(ranks: usize, rank: usize, decode_rows: usize) -> Vec<V41PrewarmEntry> {
    v41_prewarm(ranks, rank).into_iter().flat_map(|list| &list.entries)
        .copied().filter(|entry| entry.rows <= decode_rows).collect()
}

/// Only traced replay demand qualifies prefill startup geometry. Production
/// windowed full chunks remain eager; a changed chunk never borrows their pins.
pub fn v41_prefill_rows(ranks: usize, rank: usize, capacity: usize, chunk: Option<usize>) -> Vec<usize> {
    let replay = cuteafd_core::coordinator_programs::V41_DECODER_REPLAY_ROWS as usize;
    v41_prewarm(ranks, rank).into_iter().flat_map(|list| &list.prefill_entries)
        .filter_map(|entry| (entry.rows <= capacity && (entry.rows == replay || Some(entry.rows) == chunk))
            .then_some(entry.rows)).collect()
}

/// Joined startup owners capture only geometry measured on every participant.
/// Rank-local lanes still consume their own inventory and pin policy.
pub fn v41_joint_prewarm_rows(ranks: usize, decode_rows: usize) -> Vec<usize> {
    v41_prewarm_rows(ranks, 0, decode_rows).into_iter().filter_map(|entry| {
        (1..ranks).all(|rank| v41_prewarm_rows(ranks, rank, decode_rows)
            .iter().any(|other| other.rows == entry.rows)).then_some(entry.rows)
    }).collect()
}

pub fn v41_prewarm_drafts(ranks: usize, rank: usize, requests: usize, maximum_width: usize) -> Vec<V41DraftPrewarmEntry> {
    v41_prewarm(ranks, rank).into_iter().flat_map(|list| &list.draft_entries).copied()
        .filter(|entry| entry.requests <= requests && entry.width <= maximum_width).collect()
}

pub fn v41_pinned_draft(ranks: usize, rank: usize, requests: usize, width: usize) -> bool {
    v41_prewarm(ranks, rank).is_some_and(|list| list.draft_entries.iter()
        .any(|entry| entry.requests == requests && entry.width == width && entry.pin))
}

pub fn v41_pinned_rows(ranks: usize, rank: usize, decode_rows: usize) -> Vec<usize> {
    v41_prewarm_rows(ranks, rank, decode_rows).into_iter().filter(|entry| entry.pin).map(|entry| entry.rows).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_in_inventories_are_rank_specific_and_roundtrip() {
        let list = v41_prewarm_list();
        let _: V41PrewarmList = serde_json::from_value(serde_json::to_value(list).unwrap()).unwrap();
        for ranks in [1, 2] {
            for rank in 0..ranks {
                let inventory = v41_prewarm(ranks, rank).unwrap();
                assert!(inventory.reserve_base_bytes > 0);
                assert_eq!(inventory.reserve_base_bytes % (2 << 20), 0);
                assert_eq!(inventory.reserve_extra_bytes, 2 << 20);
                let rows = v41_prewarm_rows(ranks, rank, cuteafd_core::V41_VERIFY_ROWS);
                assert_eq!(rows, inventory.entries);
                let mut seen = std::collections::HashSet::new();
                assert!(rows.iter().all(|entry| entry.rows > 0 && entry.rows <= 64 && seen.insert(entry.rows)));
                assert!(v41_prewarm_rows(ranks, rank, 1).iter().all(|entry| entry.rows == 1));
                assert!(v41_prewarm_drafts(ranks, rank, 0, 7).is_empty());
                assert!(v41_prefill_rows(ranks, rank, 127, Some(2752)).is_empty());
                assert_eq!(v41_prefill_rows(ranks, rank, 4096, Some(2048)), vec![128]);
            }
        }
        assert_ne!(v41_prewarm(2, 0).unwrap().reserve_base_bytes, v41_prewarm(2, 1).unwrap().reserve_base_bytes);
        let joined = v41_joint_prewarm_rows(2, 64);
        for rank in 0..2 {
            assert!(joined.iter().all(|rows| v41_prewarm_rows(2, rank, 64)
                .iter().any(|entry| entry.rows == *rows)));
        }
    }
    #[test]
    fn unknown_layouts_have_no_borrowed_inventory() {
        for (ranks, rank) in [(0, 0), (3, 0), (1, 1), (2, 2)] {
            assert!(v41_prewarm(ranks, rank).is_none());
            assert!(v41_prewarm_rows(ranks, rank, 64).is_empty());
            assert!(v41_prefill_rows(ranks, rank, 4096, Some(2752)).is_empty());
            assert!(v41_prewarm_drafts(ranks, rank, 64, 7).is_empty());
            assert!(!v41_pinned_draft(ranks, rank, 1, 5));
        }
    }
}
