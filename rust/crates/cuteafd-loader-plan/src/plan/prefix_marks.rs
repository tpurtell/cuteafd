//! The automatic `PREFIX_CACHE_MARK_MIB`: how many prefix marks a launch keeps on its cards.
//!
//! A family whose requests carry recurrent or ring state can only go on from a snapshot that has a mark, and the KV
//! pages of a snapshot without one are of no use. The default budget holds few of the larger marks while most of the
//! pool stays empty, so a plan may give marks a part of the pool ([`PrefixMarks::resolve`]). It measures that part by
//! planning the launch again: page rounding, uneven cards and the drafter's marks are then counted as they are served.
//! The server gets the resulting budget as its setting and does not decide again.
use super::{PlanError, PlanOptions, PlanReport};
use cuteafd_core::prefix::PrefixMarks;
use std::sync::{Arc, Mutex};

/// What the last plan sized its marks with, or nothing if it has none to move. Planners solve on copies of their
/// options and on candidates they drop, so all copies share one entry.
#[derive(Clone, Debug, Default)]
pub struct PlannedMarks(Arc<Mutex<Option<PrefixMarks>>>);

impl PlannedMarks {
    pub fn get(&self) -> Option<PrefixMarks> { *self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) }
    pub fn set(&self, marks: Option<PrefixMarks>) {
        *self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner()) = marks;
    }
}

/// A mark budget that a plan raised over the default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RaisedMarks {
    pub mib: u64,
    pub slots: u64,
    /// The marks and the pool of the default budget.
    pub default_slots: u64,
    pub default_pool_tokens: u64,
}

impl RaisedMarks {
    pub fn rule(&self, pool_tokens: u64) -> String {
        format!("{} prefix marks instead of {}, for {} of {} pool tokens", self.slots, self.default_slots,
            self.default_pool_tokens.saturating_sub(pool_tokens), self.default_pool_tokens)
    }
}

/// Whether two plans of one launch differ in nothing but the pool and the marks.
fn same_launch(a: &PlanReport, b: &PlanReport) -> bool {
    fn homes(report: &PlanReport) -> Option<(usize, Vec<cuteafd_loader_placement::placement::ExpertHome>)> {
        report.solver_placement.as_ref()
            .map(|placement| (placement.onboard_layers, placement.layers.iter().map(|layer| layer.experts).collect()))
    }
    // The picture and the sound tower are placed apart, and either may be the one that gives way.
    fn encoders(report: &PlanReport) -> [Option<(&super::encoder::EncoderKind, &[usize])>; 2] {
        [&report.encoder, &report.audio_encoder].map(|encoder| encoder.as_ref()
            .map(|encoder| (&encoder.kind, encoder.replicas.as_slice())))
    }
    (a.fits, a.placement_supported, a.placement, a.spark_ranks, a.attention_placement, a.onboard_layers)
        == (b.fits, b.placement_supported, b.placement, b.spark_ranks, b.attention_placement, b.onboard_layers)
        && (a.prefill_unit_rows, a.prefill_waves, a.prefill_transports, a.prefill_reserve_rows, a.decode_lanes)
            == (b.prefill_unit_rows, b.prefill_waves, b.prefill_transports, b.prefill_reserve_rows, b.decode_lanes)
        && (a.speculator, a.tp2_dflash, a.replay_records) == (b.speculator, b.tp2_dflash, b.replay_records)
        && homes(a) == homes(b) && encoders(a) == encoders(b)
}

/// Plans a launch whose `PREFIX_CACHE_MARK_MIB` is not set. The plan stays the one of the default budget unless more
/// marks pay ([`PrefixMarks::resolve`]) and nothing but the pool gives way to them. `config` is the checkpoint's, whose
/// longest context has to fit if the launch names none.
pub fn plan_automatic(options: &PlanOptions, config: &serde_json::Value, mut plan: impl FnMut(&PlanOptions) -> Result<PlanReport, PlanError>)
    -> Result<(PlanReport, Option<RaisedMarks>), PlanError> {
    if let Some(layout) = &options.layout { layout.planned_marks.set(None); }
    let default = plan(options)?;
    let pool_of = |report: &PlanReport| report.memory_layout.as_ref().map(|layout| layout.pool_tokens).filter(|&n| n > 0);
    let (Some(marks), Some(pool), true) = (options.layout.as_ref().and_then(|layout| layout.planned_marks.get()),
        pool_of(&default), default.fits && default.placement_supported) else { return Ok((default, None)) };
    let context = options.layout.as_ref().map(|layout| layout.context_tokens).filter(|&n| n > 0)
        .or_else(|| cuteafd_loader_placement::serving_capacity::checkpoint_context_limit(config).ok().flatten())
        .unwrap_or(u64::MAX);
    let mut plans = std::collections::BTreeMap::new();
    let slots = marks.resolve(pool, context, |slots| {
        let mut options = options.clone();
        if let Some(layout) = &mut options.layout { layout.mimo_prefix_mark_bytes = marks.budget_mib(slots) << 20; }
        // A plan that fails with more marks says no more than that they do not fit.
        let Ok(report) = plan(&options) else { return Ok(None) };
        // The count is the planner's: a budget it reads otherwise is no answer to the question.
        let counted = options.layout.as_ref().and_then(|layout| layout.planned_marks.get())
            .is_some_and(|planned| planned.slots == slots);
        let left = pool_of(&report).filter(|_| counted && same_launch(&default, &report));
        plans.insert(slots, report);
        Ok::<_, PlanError>(left)
    })?;
    let raised = RaisedMarks { mib: marks.budget_mib(slots), slots, default_slots: marks.slots, default_pool_tokens: pool };
    Ok(match plans.remove(&slots) { Some(report) => (report, Some(raised)), None => (default, None) })
}
