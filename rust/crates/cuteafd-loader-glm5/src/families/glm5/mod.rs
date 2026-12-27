//! GLM 5.x (glm_moe_dsa) family: configuration for the generic engine.

pub mod config;
pub mod core;
pub mod names;
pub use config::{GlmDsaConfig, GlmIndexer, GlmVariant};

/// Replicated heads cannot restore the host prefix tier; marks remain device-resident.
pub fn host_prefix_enabled(gpus: usize, attention: cuteafd_loader_placement::placement::AttentionPlacement,
    requested: bool, entries: u64) -> bool {
    requested && entries > 0 && !(gpus == 2 && attention == cuteafd_loader_placement::placement::AttentionPlacement::Heads)
}

/// Stage ABIs follow the checkpoint's dense core, not the build's union of exports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DensePrograms { Fp8, Trellis }

impl DensePrograms {
    pub fn stage(self, name: &str, split: bool) -> bool {
        let stage = name.strip_prefix("glm_stage_")
            .or_else(|| if split { name.strip_prefix("glm2_stage_") } else { None });
        let Some(stage) = stage else { return false; };
        if cuteafd_core::coordinator_programs::fp8_base_record(name) != cuteafd_core::MlaKvLayout::Fp8 { return false; }
        match self {
            Self::Fp8 => false,
            Self::Trellis => true,
        }
    }

    pub fn program_set(self, manifest: &serde_json::Value, split: bool) -> cuteafd_loader_placement::placement::ProgramSet {
        let mut families = vec!["glm"];
        if split { families.push("glm2"); }
        if self != Self::Fp8 {
            families.push("glm_stage");
            if split { families.push("glm2_stage"); }
        }
        let mut set = cuteafd_loader_placement::placement::ProgramSet::from_manifest(manifest, &families);
        let keep = |name: &str| match cuteafd_core::coordinator_programs::program_namespace(name) {
            Some("glm_stage" | "glm2_stage") => self.stage(name, split),
            _ => true,
        };
        set.names.retain(|name| keep(name));
        set.scratch.retain(|(name, _)| keep(name));
        set
    }
}

#[cfg(test)]
mod exported_manifest {
    #[test]
    fn dense_stages_exclude_other_mla_records() {
        use super::DensePrograms;
        for tag in ["_kvbf16", "_kvi8", "_kvi8_i8", "_kvi4", "_kvi4_i8"] {
            for prefix in ["glm_stage", "glm2_stage"] {
                let name = format!("{prefix}_rank_pack{tag}_m64");
                assert!(!DensePrograms::Trellis.stage(&name, true), "{name}");
            }
        }
        assert!(DensePrograms::Trellis.stage("glm_stage_rank_pack_m64", false));
    }
}
