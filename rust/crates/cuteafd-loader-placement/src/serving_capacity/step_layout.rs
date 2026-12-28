//! Step, per-wave and pinned upload arenas shared by the Ling-3.3 and GLM-5.4 loaders.
use super::WeightArenaLayout;
use anyhow::{Context, Result};

/// Who runs in a wave arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wave {
    Decode,
    Prefill { slot: usize },
}

impl std::fmt::Display for Wave {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Decode => f.write_str("decode"),
            Self::Prefill { slot } => write!(f, "prefill.{slot}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepLayout {
    /// Buffers that live within one layer. Sized for the larger of a decode step and a prefill unit.
    pub step: WeightArenaLayout,
    /// One arena for decode, then one per prefill unit in flight.
    pub waves: Vec<(Wave, WeightArenaLayout)>,
    /// The pinned host copy of each wave's uploaded tables, in the same order and under the same names.
    pub uploads: Vec<(Wave, WeightArenaLayout)>,
}

impl StepLayout {
    /// The family defines each buffer list. Device and upload arenas use the same
    /// order so the engine can bind decode at index zero and prefill at slot + 1.
    pub fn new(
        family: &str,
        display_name: &str,
        gpu: usize,
        prefill_waves: usize,
        step: Vec<(String, usize)>,
        wave_fields: impl Fn(Wave) -> Vec<(String, usize)>,
        upload_fields: impl Fn(Wave) -> Vec<(String, usize)>,
    ) -> Result<Self> {
        let arenas = |kind: &str, fields: &dyn Fn(Wave) -> Vec<(String, usize)>| {
            std::iter::once(Wave::Decode)
                .chain((0..prefill_waves).map(|slot| Wave::Prefill { slot }))
                .map(|wave| {
                    let id = format!("{family}.{kind}.{gpu}.{wave}");
                    Ok((wave, WeightArenaLayout::new(id, fields(wave))?))
                })
                .collect::<Result<_>>()
        };
        Ok(Self {
            step: WeightArenaLayout::new(format!("{family}.step.{gpu}"), step)
                .with_context(|| format!("{display_name} step arena"))?,
            waves: arenas("wave", &wave_fields)?,
            uploads: arenas("upload", &upload_fields)?,
        })
    }
}
