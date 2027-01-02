//! Which expert workspace the cards get (#1775). It is part of what the fill has to leave free, and only the fill shows
//! whether a layer gets all its experts and prefills on the cards.
use super::{Fitq2PartialCacheAdmission, PartialCacheFallback};
use anyhow::{Context, Result};
use cuteafd_core::expert_cache::{local_slot_cap, StartupFillPlan};

/// What the experts' workspace on the cards is large enough for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheWorkspace {
    /// Prefill units. The fill may complete layers, which then need no Spark.
    Prefill,
    /// Decode steps. Every layer of the cache leaves an expert to the Sparks.
    Decode,
}

/// What an attempt with one workspace came to. `F` is the family's own reason, if it has one.
#[derive(Debug)]
pub enum Attempt<T, F = PartialCacheFallback> {
    Admitted(T),
    /// No prefill runs on the cards, so its workspace would lie idle.
    Idle,
    Refused(F),
}

impl CacheWorkspace {
    /// What the cards use the workspace of `cache` for. Its rows don't tell, as a prefill unit may be as small as a decode step.
    pub fn of(cache: &Fitq2PartialCacheAdmission) -> Self { Self::of_fill(&cache.plan, cache.split.prefill.is_some()) }

    /// The same for a family whose admission is a type of its own.
    pub fn of_fill(fill: &StartupFillPlan, splits_prefill: bool) -> Self {
        let prefills = fill.pinned_layer_count > 0 || splits_prefill || complete_layers(fill).next().is_some();
        if prefills { Self::Prefill } else { Self::Decode }
    }

    /// Rows of the workspace. Layers pinned whole and split layers prefill on the cards whatever the fill does.
    pub fn rows(self, prefills_anyway: bool, decode_rows: usize, most_rows: usize) -> usize {
        if prefills_anyway || self == Self::Prefill { most_rows } else { decode_rows }
    }

    /// The most experts of a layer with `experts` that the fill may give the cards.
    pub fn layer_cap(self, experts: usize) -> usize {
        match self { Self::Prefill => local_slot_cap(experts), Self::Decode => local_slot_cap(experts).min(experts.saturating_sub(1)) }
    }

    /// Whether `fill` leaves the workspace without a use.
    pub fn idles(self, prefills_anyway: bool, fill: &StartupFillPlan) -> bool {
        self == Self::Prefill && !prefills_anyway && complete_layers(fill).next().is_none()
    }
}

/// The layers of the cache, not the pinned ones, whose every expert is on the cards.
/// In [`SolvedSlots`](cuteafd_core::expert_cache::backing::SolvedSlots) that is `cards == experts` in every pool of the layer.
pub fn complete_layers(fill: &StartupFillPlan) -> impl Iterator<Item = usize> + '_ {
    fill.layers.iter().filter(|layer| !layer.pinned_whole && layer.skip_spark_wave).map(|layer| layer.layer_id)
}

/// Solves a launch with the workspace for prefill. If that completes no layer or doesn't fit, the workspace for decode
/// decides, and the launch pays nothing for the prefill that it doesn't do on the cards.
pub fn solve_workspace<T, F>(mut solve: impl FnMut(CacheWorkspace) -> Result<Attempt<T, F>>) -> Result<Result<T, F>> {
    if let Attempt::Admitted(solved) = solve(CacheWorkspace::Prefill)? { return Ok(Ok(solved)); }
    Ok(match solve(CacheWorkspace::Decode)? {
        Attempt::Admitted(solved) => Some(Ok(solved)),
        Attempt::Refused(reason) => Some(Err(reason)),
        Attempt::Idle => None,
    }.context("the expert workspace for decode cannot lie idle")?)
}

/// The choice for `cuteafd plan --layout` and the start's log.
pub fn workspace_note(cache: &Fitq2PartialCacheAdmission) -> String {
    fill_workspace_note(&cache.plan, cache.split.prefill.is_some(), cache.workspace_rows, cache.card_workspace.iter().sum())
}

/// The same for a family whose admission is a type of its own.
pub fn fill_workspace_note(fill: &StartupFillPlan, splits_prefill: bool, rows: usize, bytes: u64) -> String {
    let complete = complete_layers(fill).collect::<Vec<_>>();
    let kind = match CacheWorkspace::of_fill(fill, splits_prefill) { CacheWorkspace::Prefill => "prefill", CacheWorkspace::Decode => "decode" };
    format!("expert workspace on each card for {kind}: {rows} rows, {bytes} bytes; {} layers of the cache are complete {complete:?}", complete.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::expert_cache::{plan_balanced_static_startup_fill, ExpertSwapBoundary, PlanarProjectionCost, PlanarProjectionKind,
        StartupExpertSpec, StartupFillBudget, StartupLayerSpec};

    const EXPERTS: usize = 4;
    const EXPERT: u64 = 1000;

    /// Two layers of four experts, filled with `bytes` minus what `workspace` takes.
    fn fill(workspace: CacheWorkspace, bytes: u64, [decode, prefill]: [u64; 2]) -> StartupFillPlan {
        let layers = (0..2).map(|layer_id| StartupLayerSpec { layer_id, priority_tier: 0, pinned_whole: false, gated: false,
            rotation_bytes: 0, per_layer_fixed_bytes: 0, experts: (0..EXPERTS).map(|expert_id| StartupExpertSpec { expert_id,
                projections: [PlanarProjectionKind::Up, PlanarProjectionKind::Down]
                    .map(|projection| PlanarProjectionCost { projection, code_marker: 1, slot_bytes: EXPERT / 2 }).to_vec() }).collect() })
            .collect::<Vec<_>>();
        let meta = 2 * cuteafd_core::expert_cache::lane_meta_table_bytes(EXPERTS).unwrap();
        let taken = workspace.rows(false, decode as usize, prefill as usize) as u64;
        plan_balanced_static_startup_fill(&layers, &StartupFillBudget { boundary: ExpertSwapBoundary::Static, cache_bytes: bytes + meta - taken,
            per_layer_local_cap: workspace.layer_cap(EXPERTS), arena_alignment_bytes: 1, exec_workspace_bytes: 0, decode_lanes: 1,
            split_work_bytes: 0 }, None).unwrap()
    }

    /// The choice, the experts on the cards and how many layers are complete.
    fn chosen(bytes: u64, sizes: [u64; 2]) -> (CacheWorkspace, usize, usize) {
        solve_workspace(|workspace| {
            let plan = fill(workspace, bytes, sizes);
            Ok(if workspace.idles(false, &plan) { Attempt::<_>::Idle } else {
                Attempt::Admitted((workspace, plan.cached_expert_count, complete_layers(&plan).count()))
            })
        }).unwrap().unwrap_or_else(|reason| panic!("{reason:?}"))
    }

    #[test]
    fn the_last_expert_of_a_layer_decides() {
        use CacheWorkspace::{Decode, Prefill};
        let sizes = [100, 600];
        // Room for the seventh expert, which completes the first layer, beside the workspace for prefill, to the byte.
        assert_eq!(chosen(7 * EXPERT + 600, sizes), (Prefill, 7, 1));
        // One byte less: that workspace is what keeps the layer from completing. The one for decode has room for the expert,
        // but then the layer would have to prefill without workspace, so its last expert stays on the Sparks.
        assert_eq!(chosen(7 * EXPERT + 599, sizes), (Decode, 6, 0));
        assert_eq!(chosen(7 * EXPERT + 100, sizes), (Decode, 6, 0));
        // With all experts both layers are complete, and without room for a layer there is nothing to choose.
        assert_eq!(chosen(8 * EXPERT + 600, sizes), (Prefill, 8, 2));
        assert_eq!(chosen(5 * EXPERT + 100, sizes), (Decode, 5, 0));
        assert_eq!(chosen(5 * EXPERT + 99, sizes), (Decode, 4, 0));
    }

    #[test]
    fn prefill_that_runs_anyway_keeps_its_workspace() {
        for workspace in [CacheWorkspace::Prefill, CacheWorkspace::Decode] {
            assert_eq!(workspace.rows(true, 64, 4096), 4096);
            assert!(!workspace.idles(true, &fill(workspace, 5000, [100, 100])));
        }
        assert_eq!([CacheWorkspace::Prefill, CacheWorkspace::Decode].map(|workspace| workspace.rows(false, 64, 4096)), [4096, 64]);
    }

    #[test]
    fn only_a_complete_layer_gets_512_slots() {
        for (experts, caps) in [(256, [256, 255]), (384, [384, 383]), (511, [511, 510]), (512, [512, 511]), (513, [511, 511]), (896, [511, 511])] {
            assert_eq!([CacheWorkspace::Prefill, CacheWorkspace::Decode].map(|workspace| workspace.layer_cap(experts)), caps, "{experts}");
        }
    }

    #[test]
    fn the_workspace_for_decode_gives_the_reason_of_a_refusal() {
        let refused = |detail: &str| PartialCacheFallback::CardVramShortfall { detail: detail.into() };
        let reason = solve_workspace::<(), PartialCacheFallback>(|workspace| Ok(Attempt::Refused(refused(if workspace == CacheWorkspace::Prefill { "prefill" } else { "decode" }))))
            .unwrap().unwrap_err();
        assert!(matches!(reason, PartialCacheFallback::CardVramShortfall { detail } if detail == "decode"));
        assert!(solve_workspace::<(), PartialCacheFallback>(|_| Ok(Attempt::Idle)).is_err());
    }
}
