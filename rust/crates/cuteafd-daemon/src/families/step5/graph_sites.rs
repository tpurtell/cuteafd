//! Graph capture-site classification (#2303). An unclassified site is
//! spanning: it stays prewarmed under `GRAPH_PREWARM=off` and sealed after
//! readiness (#1878). Evidence line numbers refer to dev 672a7e25f1.
use crate::shared::decode_graph::sites::{Scope, Table};

// (site, scope, capture and host-issue-order evidence).
pub(super) const SITES: &Table = &[
    ("step5.section", Scope::Local, "execution.rs: rank-local Projection (optionally prefixed by deferred previous routed Finish + copy), Attention (optionally suffixed by Whole-layer copy + Dense/Frontend/Shared), HeadSplit Dense, and HeadSplit Frontend (including TP2 onboarded copy + frontend + shared) on each rank stream; step.stage KV writes, head_partials, Spark exchange send/land/reduce + RDMA-shadow shared_on, hop finish_on, TP2 pair push_to/wait, and replicate_result stay outside capture"),
];

pub(super) fn spans(name: &str, declared: bool) -> bool {
    crate::shared::decode_graph::sites::spans(SITES, name, declared)
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_site_is_classified_and_unknown_sites_span() {
        crate::shared::decode_graph::sites::testing::assert_classified("step5", super::SITES);
        assert!(super::spans("new-unreviewed-site", false));
    }

    #[test]
    fn graph_prewarm_off_warms_spanning_and_defers_local() {
        let off = |name, declared| crate::shared::decode_graph::sites::testing::assert_off_transitions(super::SITES, name, declared);
        // Rank-local on one and two GPUs: no layout flag promotes this site.
        assert_eq!(off("step5.section", false), false, "step5 one-GPU layout");
    }
}
