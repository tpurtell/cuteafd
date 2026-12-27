//! Whole, unchanged FITQ coordinator weights. Every named view must be an
//! active exact record. Never interpret encoded payloads as resident bytes.
use super::weight_arena::{DeviceWeightArena, ReadyArena};
use crate::shared::experts::{fp8::Fp8Layer, rtx::{dense::Rect, push::PushedExperts}};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_loader_placement::{
    formats::fitq2::plan_exact_staging, plan::checkpoint::CheckpointView,
    serving_capacity::WeightArenaLayout,
};

pub struct CoordinatorWeights<'d> {
    pub core: DeviceWeightArena<'d>,
    pub exact: Option<DeviceWeightArena<'d>>,
    pub routed: Vec<ReadyArena<'d>>,
}

impl<'d> CoordinatorWeights<'d> {
    /// Every card's owners after its group has committed.
    pub(crate) fn committed<const N: usize>(
        core: [Option<ReadyArena<'d>>; N],
        exact: [Option<ReadyArena<'d>>; N],
        received: Vec<Vec<PushedExperts<'d>>>,
    ) -> Result<Vec<Self>> {
        ensure!(received.len() == N, "FITQ coordinator rank count changed");
        let weights = |owner: ReadyArena<'d>| owner.into_weights(ArenaTag::weights("fitq2/coordinator"));
        core.into_iter()
            .zip(exact)
            .zip(received)
            .map(|((core, exact), sets)| {
                let routed = sets.into_iter().map(|set| match set {
                    PushedExperts::Fitq2(owner) => Ok(owner),
                    _ => anyhow::bail!("non-FITQ owner in FITQ group"),
                });
                Ok(Self {
                    core: weights(core.context("missing delivered FITQ core")?)?,
                    exact: exact.map(weights).transpose()?,
                    routed: routed.collect::<Result<_>>()?,
                })
            })
            .collect()
    }
}

/// As [`CoordinatorWeights`] with FP8 experts.
pub struct CoordinatorFp8<'d> {
    pub core: DeviceWeightArena<'d>,
    /// None on a card without experts.
    pub experts: Vec<Fp8Layer<'d>>,
}

impl<'d> CoordinatorFp8<'d> {
    pub(crate) fn committed<const N: usize>(
        core: [Option<ReadyArena<'d>>; N],
        received: Vec<Vec<PushedExperts<'d>>>,
    ) -> Result<Vec<Self>> {
        ensure!(received.len() == N, "FP8 coordinator rank count changed");
        core.into_iter()
            .zip(received)
            .map(|(core, mut sets)| {
                ensure!(sets.len() <= 1, "{} expert sets on one card", sets.len());
                Ok(Self {
                    // The tag of the dense receiver, whatever it received.
                    core: core
                        .context("missing delivered dense core")?
                        .into_weights(ArenaTag::weights("fitq2/coordinator"))?,
                    experts: sets.pop().map(PushedExperts::fp8).transpose()?.unwrap_or_default(),
                })
            })
            .collect()
    }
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
