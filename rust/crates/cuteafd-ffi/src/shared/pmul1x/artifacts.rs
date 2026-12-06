//! Sizes of the selected code files in the source-bound native export.
use super::Schedule;
use anyhow::{Context, Result, ensure};
use serde::Serialize;
use serde_json::Value;

/// Object files contain the embedded cubins. Neither size measures CUDA residency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct ArtifactBytes {
    pub object_bytes: u64,
    pub cubin_bytes: u64,
}

impl ArtifactBytes {
    fn add_entry(&mut self, entry: &Value) -> Result<()> {
        let object = entry["object_bytes"]
            .as_u64()
            .context("missing native object byte count")?;
        let cubin = entry["cubin_bytes"]
            .as_u64()
            .context("missing native cubin byte count")?;
        ensure!(
            cubin > 0 && cubin <= object,
            "invalid native object or embedded cubin byte count"
        );
        self.object_bytes = self
            .object_bytes
            .checked_add(object)
            .context("native object byte count overflow")?;
        self.cubin_bytes = self
            .cubin_bytes
            .checked_add(cubin)
            .context("native cubin byte count overflow")?;
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct RoleArtifacts {
    direct: ArtifactBytes,
    segmented: ArtifactBytes,
}

impl RoleArtifacts {
    pub(super) fn record(&mut self, schedule: Schedule, entry: &Value) -> Result<()> {
        self.segmented.add_entry(entry)?;
        if schedule != Schedule::Segments {
            self.direct.add_entry(entry)?;
        }
        Ok(())
    }

    pub(super) fn selected(&self, segments: bool) -> ArtifactBytes {
        if segments {
            self.segmented
        } else {
            self.direct
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pmul1x::Role;

    #[test]
    #[ignore = "requires sealed native SM120 and SM121 export manifests"]
    fn pmul_native_artifact_sizes_cover_only_warmed_schedules() -> Result<()> {
        let directory = std::path::PathBuf::from(std::env::var("CUTEAFD_PMUL_NATIVE_EXPORTS")?);
        let revision = std::env::var("CUTEAFD_PMUL_NATIVE_REVISION")?;
        for (role, arch) in [(Role::Rtx, "sm120"), (Role::Spark, "sm121")] {
            let native: Value = serde_json::from_slice(&std::fs::read(
                directory.join(format!("manifest_{arch}.json")),
            )?)?;
            ensure!(
                native["source_commit"] == revision
                    && native["role"] == role.name()
                    && native["arch"] == arch,
                "native export source or role differs"
            );
            let entries = native["programs"].as_array().context("native programs")?;
            ensure!(entries.len() == 6, "incomplete native role");
            let mut damaged = entries[0].clone();
            damaged
                .as_object_mut()
                .context("native program")?
                .remove("cubin_bytes");
            assert!(ArtifactBytes::default().add_entry(&damaged).is_err());
            damaged["cubin_bytes"] = Value::from(u64::MAX);
            assert!(ArtifactBytes::default().add_entry(&damaged).is_err());
            let mut artifacts = RoleArtifacts::default();
            let mut segments = ArtifactBytes::default();
            for schedule in Schedule::ALL {
                for name in schedule.names(role) {
                    let entry = entries
                        .iter()
                        .find(|e| e["name"] == name.as_str())
                        .context("missing scheduled program")?;
                    artifacts.record(schedule, entry)?;
                    if schedule == Schedule::Segments {
                        segments.add_entry(entry)?;
                    }
                }
            }
            let full = artifacts.selected(true);
            let direct = artifacts.selected(false);
            assert_eq!(
                Some(full.object_bytes),
                native["total_object_bytes"].as_u64()
            );
            assert_eq!(Some(full.cubin_bytes), native["total_cubin_bytes"].as_u64());
            assert_eq!(
                full.object_bytes - segments.object_bytes,
                direct.object_bytes
            );
            assert_eq!(full.cubin_bytes - segments.cubin_bytes, direct.cubin_bytes);
        }
        Ok(())
    }
}
