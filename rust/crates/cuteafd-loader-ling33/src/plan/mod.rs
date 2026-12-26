//! The Ling-3.3-flash family descriptor.
use crate::families::ling33::{config::MODEL_TYPE, Ling33Config};
use anyhow::{anyhow, Result};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_plan::plan::{self, family::*, family_policy::family_policy, spec::*};
use serde_json::Value;

pub struct Ling33;
pub static LING33: Ling33 = Ling33;
pub const ID: &str = "ling33";
const NOT_BUILT: &str = "Ling-3.3-flash is recognized, but this build has no tensor catalog for it yet (#1394)";

impl Family for Ling33 {
    fn id(&self) -> &'static str { ID }
    fn runtime(&self) -> RuntimeStatus { RuntimeStatus::Planned }
    fn detect(&self, checkpoint: &Checkpoint) -> bool { Ling33Config::detect(&checkpoint.config) }
    fn decode_lanes(&self) -> plan::decode_lanes::LaneSupport { family_policy(ID).unwrap().decode_lanes }
    fn decode_rows(&self) -> plan::decode_rows::DecodeRowSupport { family_policy(ID).unwrap().decode_rows }
    fn spark_decode(&self) -> Option<plan::spark_executions::SparkDecode> { family_policy(ID).unwrap().spark_decode }
    fn attention_precision(&self) -> plan::attention_precision::PrecisionSupport {
        plan::attention_precision::MLA_BF16_ONLY
    }
    fn launch_description(&self, config: &Value) -> Result<LaunchDescription> {
        let cfg = Ling33Config::from_hf(config)?;
        Ok(LaunchDescription {
            family: ID,
            model_type: MODEL_TYPE.into(),
            first_expert_layer: cfg.first_dense,
            last_expert_layer: Some(cfg.layers - 1),
        })
    }
    /// A wrong configuration is named first.
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        Err(ConfigError::from_anyhow(Ling33Config::from_hf(&checkpoint.config).err().unwrap_or_else(|| anyhow!(NOT_BUILT))))
    }
    fn classify(&self, _: &ModelSpec, _: &str) -> Option<TensorRole> { None }
    fn component_hint(&self, _: Component) -> Option<Hint> { None }
    // Without these two, the experts would be read as DeepSeek V4.1's.
    fn matches_expert_catalog_config(&self, config: &Value) -> bool { Ling33Config::detect(config) }
    fn read_expert_catalog(&self, _: &std::path::Path, _: &Value, _: Option<&Checkpoint>)
        -> Option<Result<cuteafd_loader_placement::ExpertCatalog>> {
        Some(Err(anyhow!(NOT_BUILT)))
    }
}
