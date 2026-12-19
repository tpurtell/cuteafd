//! Model-level serving-capacity requirement queries (Layer 1C: uses `FamilyModel`).
use cuteafd_loader_placement::serving_capacity::{
    checkpoint_context_limit, CacheGeometryError, CacheOptions, FamilyCacheGeometry,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheRequirements {
    pub checkpoint_max_context_tokens: Option<u64>,
    /// Indexed families require the concrete serving manifest, not a guessed
    /// exporter default. This storage-only report does not inspect that file.
    pub compiled_index_extent_required: bool,
    pub requested_kv_floor_tokens: Option<u64>,
    pub concurrency: u32,
    pub state_slots: u32,
    /// Target-only caches; native/external drafters are opt-in reservations.
    pub target_only_layouts: Vec<FamilyCacheGeometry>,
    pub unavailable_layouts: Vec<CacheLayoutFailure>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CacheLayoutFailure {
    pub coordinator_ranks: usize,
    pub reason: String,
}

pub fn cache_requirements(
    model: &dyn crate::plan::FamilyModel,
    checkpoint: &Value,
) -> Result<Option<CacheRequirements>, CacheGeometryError> {
    cache_requirements_with(model, checkpoint, CacheOptions::default())
}

pub fn cache_requirements_with(
    model: &dyn crate::plan::FamilyModel,
    checkpoint: &Value,
    options: CacheOptions,
) -> Result<Option<CacheRequirements>, CacheGeometryError> {
    let mut layouts = Vec::new();
    let mut failures = Vec::new();
    for coordinator_ranks in [1, 2] {
        let selected = CacheOptions { coordinator_ranks, ..options };
        if let Err(error) = model.check_target_cache(selected) {
            failures.push(CacheLayoutFailure { coordinator_ranks, reason: error.to_string() });
            continue;
        }
        match model.cache_geometry(selected) {
            Ok(Some(layout)) => layouts.push(layout),
            Ok(None) => return Ok(None),
            Err(error) => failures.push(CacheLayoutFailure {
                coordinator_ranks,
                reason: error.to_string(),
            }),
        }
    }
    let checkpoint_max = checkpoint_context_limit(checkpoint)?;
    let requested_floor = Some(cuteafd_core::serving_capacity::DEFAULT_GPU_KV_TOKENS);
    Ok(Some(CacheRequirements {
        checkpoint_max_context_tokens: checkpoint_max,
        compiled_index_extent_required: matches!(
            model.spec().family,
            "glm5" | "glm5_flash" | "qwen4" | "deepseek_v4" | "mistral_large4"
        ),
        requested_kv_floor_tokens: requested_floor,
        concurrency: cuteafd_core::serving_capacity::CapacityPolicy::default().concurrency,
        state_slots: cuteafd_core::concurrency::state_slots(u64::from(cuteafd_core::serving_capacity::CapacityPolicy::default().concurrency)) as u32,
        target_only_layouts: layouts,
        unavailable_layouts: failures,
    }))
}

