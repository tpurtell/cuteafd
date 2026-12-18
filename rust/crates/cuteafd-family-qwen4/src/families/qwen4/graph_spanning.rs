//! Capture-site classification at c64f8cb386, including host issue order.
//!
//! TP2 residual hops enqueue their push before their wait outside replay
//! (engine.rs:3250,3314; shared/peer_split/hop.rs:321,335). OwnerTp2 enqueues
//! both expert halves and the peer partial publication before returning
//! (shared/experts/rtx/owner_tp2.rs:226-255), also outside replay. Thus no
//! peer is waiting for a producer that this thread only submits after capture.

use crate::shared::decode_graph::{
    device::{Basis, Cycle, Preference, Site},
    sites::{Scope, Table},
};
use cuteafd_loader_qwen4::families::qwen4::config::Qwen4Architecture;
use cuteafd_loader_qwen4::{serving_capacity::qwen_graphs::QWEN4_MOE_GRAPH_BYTES_PER_GRAPH, serving_capacity::qwen_graphs::QWEN4_MOE_LIVE_BYTES_PER_GRAPH, serving_capacity::qwen_graphs::QWEN_GRAPH_BYTES_PER_GRAPH};

// (visitor site, scope, capture/dependency evidence).
pub(super) const SITES: &Table = &[
    ("qwen4.segment", Scope::Local, "engine.rs:2917 local embedding/enter/attention/post_pre; :2961 local head; :3118 TP1 local segment; hops and experts outside replay at :2905,:2942,:2953; head split: engine_heads.rs heads_layers, each GPU's parts alone, every push and wait outside replay"),
    ("qwen4_moe.segment.live", Scope::Local, "engine.rs:3638 rank-local bucketed replay_layer; :3665 routed experts and :3690 live head execute outside replay"),
    ("qwen4_moe.segment", Scope::Local, "engine.rs:1589 Qwen4 MoE local segment; TP2 hops and routed experts execute outside replay"),
];

/// DeviceCache learns per-site costs. Keep exact and live MoE captures in separate classes.
pub(super) fn segment(architecture: Qwen4Architecture, bucketed: bool) -> Site {
    let flash = Site { name: "qwen4.segment", cycle: Cycle::Decode, preference: Preference::Adaptive,
        bootstrap: QWEN_GRAPH_BYTES_PER_GRAPH, basis: Basis::Bytes, spans_devices: false };
    let mut site = match (architecture, bucketed) {
        (Qwen4Architecture::FlashNext, _) => flash,
        (Qwen4Architecture::Moe, false) => Site { name: "qwen4_moe.segment",
            bootstrap: QWEN4_MOE_GRAPH_BYTES_PER_GRAPH, ..flash },
        // Golden census substitutes its provisional ticket while measuring a fresh class.
        (Qwen4Architecture::Moe, true) => Site { name: "qwen4_moe.segment.live", bootstrap: QWEN4_MOE_LIVE_BYTES_PER_GRAPH, ..flash },
    };
    site.spans_devices = spans(site.name);
    site
}

/// An unclassified site is spanning: it stays prewarmed and sealed (#2303).
pub(super) fn spans(name: &str) -> bool {
    crate::shared::decode_graph::sites::spans(SITES, name, false)
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_qwen4_site_is_classified_and_unknown_sites_span() {
        crate::shared::decode_graph::sites::testing::assert_classified("qwen4", super::SITES);
        use crate::shared::decode_graph::sites::testing::{family_source, site_names};
        assert_eq!(site_names(&family_source("qwen4")),
            super::SITES.iter().map(|(name, _, _)| name.to_string()).collect(),
            "every classified segment must be issued by production code");
        assert!(super::spans("new-unreviewed-site"));
    }

    #[test]
    fn graph_prewarm_off_warms_spanning_and_defers_local() {
        let off = |name, declared| crate::shared::decode_graph::sites::testing::assert_off_transitions(super::SITES, name, declared);
        // Rank-local on one and two GPUs: TP2 hops and experts run outside replay.
        assert!(!off("qwen4.segment", false));
        assert!(!off("qwen4_moe.segment", false));
        assert!(!off("qwen4_moe.segment.live", false));
    }
}
