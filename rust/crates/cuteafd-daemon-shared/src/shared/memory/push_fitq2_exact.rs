//! Whole, unchanged FITQ coordinator weights. Every named view must be an
//! active exact record. Never interpret encoded payloads as resident bytes.
use super::weight_arena::{DeviceWeightArena, ReadyArena};
use crate::shared::experts::rtx::dense::Rect;
use anyhow::{Context, Result, ensure};
use cuteafd_loader_placement::{
    formats::fitq2::plan_exact_staging, plan::checkpoint::CheckpointView,
    serving_capacity::WeightArenaLayout,
};

pub struct CoordinatorWeights<'d> {
    pub core: DeviceWeightArena<'d>,
    pub exact: Option<DeviceWeightArena<'d>>,
    pub routed: Vec<ReadyArena<'d>>,
}

#[cfg(test)]
pub(crate) fn exact_lands(
    view: &CheckpointView,
    layouts: &[WeightArenaLayout; 2],
) -> Result<Vec<Vec<(Rect, usize)>>> {
    layouts
        .iter()
        .map(|layout| exact_views(view, layout, |_| false))
        .collect()
}

pub(super) fn exact_views(
    view: &CheckpointView,
    layout: &WeightArenaLayout,
    encoded: impl Fn(&str) -> bool,
) -> Result<Vec<(Rect, usize)>> {
    let exact = plan_exact_staging(view)?
        .into_iter()
        .map(|record| (record.record_name, record.part))
        .collect::<std::collections::HashMap<_, _>>();
    ensure!(!layout.views().is_empty(), "empty FITQ exact layout");
    layout
        .views()
        .iter()
        .filter(|(name, _)| !encoded(name))
        .map(|(name, target)| {
            let part = exact
                .get(name)
                .with_context(|| format!("{name}: expected active FITQ exact weight"))?;
            ensure!(
                target.bytes() > 0 && u64::try_from(target.bytes())? == part.byte_length,
                "{name}: FITQ exact view differs from record"
            );
            let rect = Rect {
                name: name.clone(),
                path: view.snapshot().join(&part.shard),
                base: part.byte_offset,
                row_bytes: target.bytes(),
                rows: 0..1,
                cols: 0..target.bytes(),
            };
            Ok((rect, target.offset()))
        })
        .collect()
}
