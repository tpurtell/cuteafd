//! Family registry: detection, the canonical model a family parses from a
//! checkpoint's configuration, and tensor classification.
use super::checkpoint::Checkpoint;
use super::format::QuantOperand;
use super::spec::{Component, ModelSpec, TensorRole};
use crate::serving_capacity::{CacheGeometryError, CacheOptions, FamilyCacheGeometry};

/// Where a family's implementation stands in this build.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RuntimeStatus {
    /// Serves end to end.
    Serving,
    /// Recognized and planned; the execution path is not written yet.
    Planned,
}

/// Guidance a code agent needs to make one requirement work.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Hint {
    pub what: String,
    pub how: String,
}

/// A configuration the family's runtime would refuse (the runtime parser's
/// own message, so the planner and the engine say the same thing).
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct ConfigError(pub String);

impl ConfigError {
    pub fn from_anyhow(error: anyhow::Error) -> Self {
        Self(format!("{error:#}"))
    }
}

/// How this build places a checkpoint's routed experts, by storage format:
/// the expert package family and the layouts it is built in.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct ExpertContract {
    /// The package (`mimo:fp8`, `glm:exl3-k45`, `dsv4f:mxfp4`, ...).
    pub package: String,
    /// Intermediate rows per slice block: ranks own whole blocks (128 for
    /// FP8 and EXL3, 32 for MXFP4), each rank's slice stored padded to 128.
    pub block: usize,
    /// Spark worlds with a package layout (the transport runs 2, 3, 4 or 6).
    pub spark_worlds: Vec<usize>,
    /// Local-only placement (every routed layer on the coordinator GPU):
    /// the coordinator package and serve option, or why there is none.
    pub local: Result<String, String>,
}

/// A family's validated view of one checkpoint, parsed once: the spec, the
/// tensor contract and the expert placement all derive from it.
pub trait FamilyModel: Send + Sync {
    fn spec(&self) -> &ModelSpec;

    /// Validate checkpoint-only execution requirements before checking the tensor contract.
    fn configure(&mut self) -> Result<(), ConfigError> { Ok(()) }

    /// One contract owns host admission and prefill selection, including refusals.
    fn contract_admission(&self) -> bool { false }

    /// The joint recipe excludes unavailable remote packages before choosing expert homes.
    fn admits_expert_packages(&self) -> bool { false }

    /// Placement accounts for executable runtime owners, not only checkpoint inventory.
    fn native_serving_admission(&self) -> bool { false }

    /// The runtime holds every mapped table in host memory when
    /// `--mapped-table-preload-gib` admits them; the plan admits it only then.
    fn mapped_table_preload(&self) -> bool { false }

    /// A mapped-only table contract with verified family-specific headers.
    /// When present, replaces the generic shard census and preload policy;
    /// incomplete/invalid headers may report zero verified tables and a reason.
    fn mapped_only_table_placement(&self, _checkpoint: &Checkpoint)
        -> Option<crate::formats::mapped_preload::MappedPlacement> { None }

    /// Resolve automatic vision to the mode this executor can actually admit.
    fn vision_mode(&self, mode: super::MediaMode) -> super::MediaMode { mode }

    /// The family's memory layout: its own adapter over the shared solver,
    /// solving the same request its runtime admits. `None` means the family
    /// has no adapter: `plan` refuses its layout.
    fn placement(&self, _input: &super::PlanInput, _report: &mut super::PlanReport,
        _options: &mut super::layout::LayoutOptions, _requested: super::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        None
    }

    /// Physical cache records and state from the same parsed configuration as
    /// the runtime. Weight/workspace admission remains a separate requirement.
    fn cache_geometry(&self, _options: CacheOptions) -> Result<Option<FamilyCacheGeometry>, CacheGeometryError> {
        Ok(None)
    }

    /// Per-layer routed/dense or shared FFN arithmetic, when declared by a family.
    fn activation(&self, _layer: usize, _shared: bool) -> Option<cuteafd_core::FfnActivation> { None }

    /// The tensor contract: whether this build's loaders take `operand` (the
    /// logical weight `stem`) for `role`, and the precise reason when not.
    /// A contract may refine the operand (resolve a segmented scale grid).
    fn accepts(&self, _role: &TensorRole, _stem: &str, _operand: &mut QuantOperand) -> Result<(), String> {
        Err("the family has no execution path in this build".into())
    }

    /// Placement contract for routed experts stored as `operand`; `None`
    /// when no expert package serves that format.
    fn experts(&self, _operand: &QuantOperand) -> Option<ExpertContract> {
        None
    }
}

/// A [`FamilyModel`] that only describes (families without a runtime).
pub struct Described(pub ModelSpec);

impl FamilyModel for Described {
    fn spec(&self) -> &ModelSpec {
        &self.0
    }
}

/// Native dense execution and routed onboarding are independently implemented.
#[derive(Debug, Clone, Copy, Default)]
pub struct Exlr8Execution {
    pub dense_worlds: &'static [usize],
    pub onboard_worlds: &'static [usize],
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("EXLR8 native {operation} is unsupported for {world} coordinator GPUs (supported worlds: {supported:?})")]
pub struct Exlr8ExecutionError {
    pub operation: &'static str,
    pub world: usize,
    pub supported: &'static [usize],
}
impl Exlr8ExecutionError {
    pub fn hint(&self) -> Hint {
        Hint { what: self.to_string(),
            how: "Select a supported coordinator world; routed onboarding additionally requires an implemented native RTX expert owner.".into() }
    }
}
impl Exlr8Execution {
    pub fn check(self, world: usize, onboarded: bool) -> Result<(), Exlr8ExecutionError> {
        for (operation, supported, required) in [("dense execution", self.dense_worlds, true),
            ("routed onboarding", self.onboard_worlds, onboarded)] {
            if required && !supported.contains(&world) {
                return Err(Exlr8ExecutionError { operation, world, supported });
            }
        }
        Ok(())
    }
}

/// Precision boundary between a complete routed expert sum and shared FFN.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WholeExpertCombine {
    #[default]
    SumThenRound,
    RoundRoutedThenAdd,
}

pub trait Family: Sync {
    /// Activation routes over already-resident FP8 weights; never weight conversion.
    fn fp8_prefill_groups(&self) -> &'static [super::fp8_prefill::Group] { &[] }
    fn whole_expert_combine(&self) -> WholeExpertCombine { WholeExpertCombine::SumThenRound }
    fn id(&self) -> &'static str;
    /// Core inventory resolves native projections before role ownership is known.
    /// Keep their headers for classification without charging their payload to the role.
    fn eager_native_core_headers(&self) -> bool { false }
    /// Native MTP stages that stay at source precision in a derived FP8 target-core view.
    /// This config-only boundary is separate from executable FP8 role validation.
    fn fp8_native_mtp_layers(&self, _config: &serde_json::Value)
        -> Option<(&'static str, std::ops::Range<usize>)> { None }
    /// The native MTP non-routed core has a qualified FP8 executor under MC
    /// selection. Experts never enter core_tensors; this is not a global mode.
    fn fp8_mtp_core_qualified(&self) -> bool { false }
    /// Whether a derived FP8 view keeps the original core tensor `name` at source
    /// precision: an unqualified native MTP stage (`fp8_native_mtp_layers`), or a
    /// family's own bundled drafter core.
    fn fp8_native_tensor(&self, config: &serde_json::Value, name: &str) -> bool {
        !self.fp8_mtp_core_qualified() && self.fp8_native_mtp_layers(config).is_some_and(|(prefix, layers)|
            super::names::indexed(name, prefix).is_some_and(|(layer, _)| layers.contains(&layer)))
    }
    /// Header-only routed storage evidence needed before opening a role. Names
    /// and formats remain family facts; the shared view owns the header pass.
    fn eager_expert_header(&self, _name: &str) -> bool { false }
    /// Shipping native trellis widths for the resident head borrowed by drafters.
    fn native_head_widths(&self) -> &'static [usize] { &[] }
    fn exlr8_execution(&self) -> Exlr8Execution { Exlr8Execution::default() }
    /// Base timing estimate and hard executor limits, consumed unchanged by
    /// shared planning, serving and golden. Pins bypass only the estimate.
    fn prefill_limits(&self) -> crate::serving_capacity::prefill_waves::PrefillLimits {
        Default::default()
    }
    /// Decode lanes the executor runs (PLAN "Two decode lanes"). Every target
    /// family states its own entry and reason; the default is a drafter's.
    fn decode_lanes(&self) -> super::decode_lanes::LaneSupport {
        super::decode_lanes::LaneSupport::One { reason: super::decode_lanes::DRAFTER }
    }
    /// Per-lane verify-row budget capacity (`DECODE_ROWS` / `--decode-rows`, #2184).
    fn decode_rows(&self) -> super::decode_rows::DecodeRowSupport {
        super::decode_rows::DRAFTER_SUPPORT
    }
    /// Attention QK/PV operand modes (`ATTENTION_PRECISION`).
    fn attention_precision(&self) -> super::attention_precision::PrecisionSupport {
        super::attention_precision::BF16_ONLY
    }
    /// Spark decode compute owners: one per decode lane, each admitting the
    /// family's decode rows (its covering export comes from the backend ladder).
    /// `None` for families without Spark experts.
    fn spark_decode(&self) -> Option<super::spark_executions::SparkDecode> { None }
    /// How the executor feeds the single Spark prefill owner.
    fn detect(&self, checkpoint: &Checkpoint) -> bool;
    fn runtime(&self) -> RuntimeStatus;
    /// Runtime reserves a shared host embedding cache via `with_media_headroom`
    /// when a bundled media tower is admitted.
    fn media_cache_headroom(&self) -> bool { false }
    /// Parses the checkpoint's configuration into the family's canonical model
    /// (the same parser its runtime uses), or the reason the runtime refuses it.
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError>;
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole>;
    /// Implementation notes for components this build cannot execute yet.
    fn component_hint(&self, component: Component) -> Option<Hint>;

    /// `component_hint` knowing the checkpoint's spec and the component's
    /// detected formats (labels); families whose checkpoints differ in
    /// storage (MiMo V2 Flash FP8 vs V2.6 Pro MXFP4) override it.
    fn component_hint_for(&self, _spec: &ModelSpec, component: Component, _formats: &[String]) -> Option<Hint> {
        self.component_hint(component)
    }

    /// Components the engine can serve without (a speculator it does not run yet).
    fn optional(&self, _component: Component) -> bool {
        false
    }

    /// Whether the Spark expert service (and the coordinator's local expert
    /// path) opens this family's routed experts through
    /// `read_expert_catalog`: the plan then runs it too, so the staging
    /// contract (storage maps, every projection's header) is checked as
    /// the service checks it.
    fn expert_catalog(&self) -> bool {
        false
    }
}

static REGISTRY: [&dyn Family; 23] = [
    &super::families::deepseek::DEEPSEEK_V41,
    &super::families::deepseek::DEEPSEEK_V4,
    &super::families::glm::GLM5,
    &super::families::glm::GLM5_FLASH,
    &super::families::mimo::MIMO_V2,
    &super::families::qwen::QWEN4,
    &super::families::qwen4_moe::QWEN4_MOE,
    &super::families::qwen35::QWEN35,
    &super::families::lfm3::LFM3,
    &super::families::step5::STEP5,
    &super::families::kimi::KIMI_K3,
    &super::families::muse_spark::MUSE_SPARK,
    &super::families::ergo::ERGO,
    &super::families::mistral_large4::MISTRAL_LARGE4,
    &super::families::minimax::MINIMAX_M3,
    &super::families::inkling2::INKLING2,
    &super::families::inkling2_mini::INKLING2_MINI,
    &super::families::hy4_flash::HY4_FLASH,
    &super::families::hy4::HY4,
    &super::families::ernie55_flash::ERNIE55_FLASH,
    &super::families::ling3::LING3,
    &super::families::dflash::DFLASH2,
    &super::families::dspark::DSPARK,
];

pub fn registry() -> &'static [&'static dyn Family] {
    &REGISTRY
}

pub fn detect(checkpoint: &Checkpoint) -> Option<&'static dyn Family> {
    registry().iter().copied().find(|family| family.detect(checkpoint))
}

#[cfg(test)]
mod exlr8_execution_tests {
    use super::*;
    use crate::plan::families::glm::{GLM5, GLM5_FLASH};

    #[test]
    fn dense_and_onboarding_worlds_are_independent_family_capabilities() {
        assert!(GLM5.exlr8_execution().check(1, false).is_ok());
        assert!(GLM5.exlr8_execution().check(1, true).is_ok());
        for onboarded in [false, true] {
            assert!(GLM5.exlr8_execution().check(2, onboarded).is_ok());
            assert!(GLM5_FLASH.exlr8_execution().check(1, onboarded).is_ok());
            assert!(GLM5_FLASH.exlr8_execution().check(2, onboarded).is_ok());
            let error = GLM5_FLASH.exlr8_execution().check(3, onboarded).unwrap_err();
            assert_eq!(error.operation, "dense execution");
            assert_eq!(error.supported, &[1, 2]);
        }
        assert!(Exlr8Execution::default().check(1, false).is_err());
    }
}
