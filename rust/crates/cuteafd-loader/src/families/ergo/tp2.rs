//! Ergo TP2 (head-split RTX pair): peer-to-peer receive slot bounds.
//!
//! Ergo splits attention (`wqkv` Output, `wo` Input -> `Attention` F32 swap),
//! dense layer 0 (`up` Output, `down` Input -> `Moe` F32 swap), and MoE shared
//! experts (`shared_up_proj` Output, `shared_down_proj` Input -> `Moe` F32 swap).
//! Because router inputs and pre-expert RMSNorm activations stay replicated
//! (`[rows, 8192]`) on both GPUs, routed Spark layers require no MoE P2P pre/post
//! halves, while TP2-onboarded routed layers swap BF16 `Partials` (`[rows, topk, H]`).
use anyhow::{ensure, Result};

/// TP2 peer-to-peer exchange channels on Ergo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Channel {
    /// Input-split `attention.wo` F32 partial swap (every layer).
    Attention,
    /// Input-split `feed_forward.{down,shared_down_proj}` F32 partial swap (every layer).
    Moe,
    /// Rank-0 `routed_out` BF16 broadcast to rank 1 (every routed layer).
    RoutedOut,
    /// Rank-0 `route_ids` I32 broadcast to rank 1 (TP2-onboarded layers).
    RouteIds,
    /// Per-expert BF16 routed partials (`[rows, topk, hidden]`) for TP2-onboarded layers.
    Partials,
}

impl Channel {
    pub const ALL: [Channel; 5] = [
        Channel::Attention,
        Channel::Moe,
        Channel::RoutedOut,
        Channel::RouteIds,
        Channel::Partials,
    ];

    pub fn row_bytes(self, hidden: usize, topk: usize) -> usize {
        match self {
            Channel::Attention | Channel::Moe => hidden * 4,
            Channel::RoutedOut => hidden * 2,
            Channel::RouteIds => topk * 4,
            Channel::Partials => topk * hidden * 2,
        }
    }
}

pub fn receive_slots(channel: Channel) -> usize {
    match channel {
        Channel::Attention
        | Channel::Moe
        | Channel::RoutedOut
        | Channel::RouteIds
        | Channel::Partials => 2,
    }
}

pub fn channel_slot_base(channel: Channel) -> usize {
    Channel::ALL
        .iter()
        .take_while(|&&c| c != channel)
        .map(|&c| receive_slots(c))
        .sum()
}

pub fn receive_slot(channel: Channel, ordinal: u64) -> usize {
    (ordinal % receive_slots(channel) as u64) as usize
}

pub fn slot_bytes(channel: Channel, hidden: usize, topk: usize, rows: usize) -> Result<usize> {
    ensure!(rows > 0, "Ergo TP2 slot rows must be positive");
    rows.checked_mul(channel.row_bytes(hidden, topk))
        .ok_or_else(|| anyhow::anyhow!("Ergo TP2 slot byte extent overflow"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn receive_slot_budgets_and_payloads_match_ergo_geometry() -> Result<()> {
        assert_eq!(slot_bytes(Channel::Attention, 8192, 8, 2048)?, 2048 * 8192 * 4);
        assert_eq!(slot_bytes(Channel::Moe, 8192, 8, 2048)?, 2048 * 8192 * 4);
        assert_eq!(slot_bytes(Channel::RoutedOut, 8192, 8, 2048)?, 2048 * 8192 * 2);
        assert_eq!(slot_bytes(Channel::RouteIds, 8192, 8, 2048)?, 2048 * 8 * 4);
        assert_eq!(slot_bytes(Channel::Partials, 8192, 8, 2048)?, 2048 * 8 * 8192 * 2);
        for c in Channel::ALL {
            assert_eq!(receive_slots(c), 2);
        }
        assert_eq!(channel_slot_base(Channel::Attention), 0);
        assert_eq!(channel_slot_base(Channel::Moe), 2);
        assert_eq!(channel_slot_base(Channel::RoutedOut), 4);
        assert_eq!(channel_slot_base(Channel::RouteIds), 6);
        assert_eq!(channel_slot_base(Channel::Partials), 8);
        assert!(slot_bytes(Channel::Partials, 8192, 8, 0).is_err());
        Ok(())
    }
}
