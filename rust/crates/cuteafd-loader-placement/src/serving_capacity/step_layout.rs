//! Step, per-wave and pinned upload arenas shared by the Ling-3.3 and GLM-5.4 loaders.
use super::WeightArenaLayout;
use anyhow::{ensure, Context, Result};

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
        let step = WeightArenaLayout::new(format!("{family}.step.{gpu}"), step)
            .with_context(|| format!("{display_name} step arena"))?;
        let mut waves = Vec::new();
        let mut uploads = Vec::new();
        for wave in std::iter::once(Wave::Decode)
            .chain((0..prefill_waves).map(|slot| Wave::Prefill { slot }))
        {
            let device =
                WeightArenaLayout::new(format!("{family}.wave.{gpu}.{wave}"), wave_fields(wave))?;
            let upload = WeightArenaLayout::new(
                format!("{family}.upload.{gpu}.{wave}"),
                upload_fields(wave),
            )?;
            // Engines bind each complete table by name, then copy its parts at
            // table-relative offsets. Arena offsets and field order may differ.
            for (name, table) in upload.views() {
                let target = device
                    .view(name)
                    .with_context(|| format!("{} missing upload table {name}", device.id()))?;
                ensure!(
                    target.bytes() == table.bytes(),
                    "{} table {name} has {} device bytes and {} upload bytes",
                    device.id(),
                    target.bytes(),
                    table.bytes()
                );
            }
            waves.push((wave, device));
            uploads.push((wave, upload));
        }
        Ok(Self {
            step,
            waves,
            uploads,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout(
        prefill_waves: usize,
        uploads: impl Fn(Wave) -> Vec<(String, usize)>,
    ) -> Result<StepLayout> {
        StepLayout::new(
            "glm54",
            "GLM-5.4",
            1,
            prefill_waves,
            vec![("scratch".into(), 256)],
            |_| {
                vec![
                    ("hidden".into(), 512),
                    ("positions".into(), 8),
                    ("ids".into(), 4),
                ]
            },
            uploads,
        )
    }

    #[test]
    fn decode_only_binds_tables_by_name_across_different_offsets() -> Result<()> {
        let layout = layout(0, |_| vec![("ids".into(), 4), ("positions".into(), 8)])?;
        assert_eq!(layout.waves.len(), 1);
        assert_eq!(layout.uploads.len(), 1);
        assert_eq!(layout.waves[0].0, Wave::Decode);
        assert_eq!(layout.uploads[0].0, Wave::Decode);
        assert_ne!(
            layout.waves[0].1.view("ids").unwrap().offset(),
            layout.uploads[0].1.view("ids").unwrap().offset()
        );
        Ok(())
    }

    #[test]
    fn rejects_missing_or_mismatched_upload_targets() {
        let err = layout(0, |_| vec![("select".into(), 8)]).unwrap_err();
        assert!(err.to_string().contains("missing upload table select"));
        for bytes in [2, 8] {
            let err = layout(2, |wave| {
                let size = if matches!(wave, Wave::Prefill { slot: 1 }) {
                    bytes
                } else {
                    4
                };
                vec![("ids".into(), size)]
            })
            .unwrap_err();
            assert!(err.to_string().contains("glm54.wave.1.prefill.1 table ids"));
        }
    }
}
