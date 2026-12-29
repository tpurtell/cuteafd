//! The external DFlash2 drafter of Qwen4 MoE: its pinned release and its parsed config.
use anyhow::{Context, Result, ensure};
use cuteafd_loader_plan::draft_physical::GlmDflashConfig;
use std::{
    fs,
    path::{Path, PathBuf},
};

pub const MODEL_ID: &str = "RadixArk/Qwen4-35B-A3B-Dflash2";
pub const REVISION: &str = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8";

/// One parsed descriptor for program selection, owners and (when installed) execution.
/// Reading cold does not inspect weight files or require a published snapshot.
#[derive(Debug, Clone)]
pub struct ParsedDrafter {
    snapshot: Option<PathBuf>,
    config: GlmDflashConfig,
}

impl ParsedDrafter {
    pub fn read(snapshot: &Path) -> Result<Self> {
        let path = snapshot.join("config.json");
        let value =
            serde_json::from_slice(&fs::read(&path).with_context(|| {
                format!("read Qwen4 DFlash2 drafter config {}", path.display())
            })?)
            .with_context(|| format!("parse Qwen4 DFlash2 drafter config {}", path.display()))?;
        let mut parsed = Self::from_value(&value)
            .with_context(|| format!("validate Qwen4 DFlash2 drafter config {}", path.display()))?;
        parsed.snapshot = Some(snapshot.to_owned());
        Ok(parsed)
    }

    pub fn from_value(value: &serde_json::Value) -> Result<Self> {
        Ok(Self { snapshot: None, config: GlmDflashConfig::from_value(value)? })
    }

    pub fn config(&self) -> &GlmDflashConfig {
        &self.config
    }

    pub fn snapshot(&self) -> Option<&Path> {
        self.snapshot.as_deref()
    }

    /// An already parsed launch descriptor cannot be reused for another snapshot.
    pub fn require_snapshot(&self, snapshot: &Path) -> Result<()> {
        ensure!(
            self.snapshot.as_deref() == Some(snapshot),
            "Qwen4 DFlash2 descriptor belongs to another checkpoint"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "explicit real pinned snapshot header-only check; not a unit fixture"]
    fn the_published_drafters_header_matches_its_physical_layout() -> Result<()> {
        use cuteafd_core::GqaPlaneKvLayout;
        use cuteafd_loader_plan::{draft_physical::GlmDflashPhysicalLayout, draft_physical::gqa_arena_requests, draft_physical::gqa_checkpoint_arena_requests_with_config};
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation};
        let home = PathBuf::from(std::env::var("CUTEAFD_QWEN560_HF_HOME")?);
        let snapshot = cuteafd_loader_io::model_cache_dir(&home, MODEL_ID).join("snapshots").join(REVISION);
        let parsed = ParsedDrafter::read(&snapshot)?;
        let cfg = parsed.config();
        let representation = GlmDraftRepresentation::Bf16Only;
        let arena = gqa_checkpoint_arena_requests_with_config(&snapshot, cfg, representation, 0, 1)?;
        assert_eq!(arena, gqa_arena_requests(cfg, representation, 0, 1)?);
        let capacity = GlmDraftCapacity::new(8, 8, cfg.block)?;
        let physical = GlmDflashPhysicalLayout::read_tp_with_config(&snapshot, cfg, representation, capacity, 188, 0,
            GqaPlaneKvLayout::Fp8, 0, 1)?;
        assert_eq!(physical, GlmDflashPhysicalLayout::new(cfg, representation, capacity, 188, 0, GqaPlaneKvLayout::Fp8)?);
        Ok(())
    }
}
