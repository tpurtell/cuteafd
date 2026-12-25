//! Family registry: detection, the canonical model a family parses from a
//! checkpoint's configuration, and tensor classification.
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::plan::format::QuantOperand;
use super::spec::{Component, ModelSpec, TensorRole};
use cuteafd_loader_placement::serving_capacity::{CacheGeometryError, CacheOptions, FamilyCacheGeometry};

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
        -> Option<cuteafd_loader_io::formats::mapped_preload::MappedPlacement> { None }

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

    /// Check launch restrictions for the target-only capacity report. Physical
    /// geometry remains available for accounting and pre-qualification checks.
    fn check_target_cache(&self, _options: CacheOptions) -> Result<(), ConfigError> { Ok(()) }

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

/// Declared contract for a family's bundled native-MTP speculator.
///
/// Families declaring this policy let shared planning (`commands/plan.rs`) resolve
/// default speculator selection, depth bounds, checkpoint weight availability, and
/// setting provenance without matching family ID strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeMtpPolicy {
    /// Display label used in user-facing diagnostics (e.g., `"NemoChonk"`, `"Ling"`).
    pub label: &'static str,
    /// Default draft depth when `SPECULATOR=mtp` and `SPECULATOR_DEPTH` is omitted.
    pub default_depth: usize,
    /// Minimum valid `SPECULATOR_DEPTH` when `SPECULATOR=mtp`.
    pub min_depth: usize,
    /// Maximum valid `SPECULATOR_DEPTH` when `SPECULATOR=mtp`.
    pub max_depth: usize,
    /// Whether explicit `SPECULATOR=mtp` fails closed when [`Family::has_native_mtp_weights`]
    /// reports no MTP layer in the checkpoint.
    pub require_weights_on_explicit_mtp: bool,
    /// Whether `resolve_settings` emits a `native_mtp_layers` provenance entry.
    pub record_resolved_setting: bool,
    /// Provenance message when native MTP is active.
    pub enabled_reason: &'static str,
    /// Provenance message when native MTP is disabled or absent.
    pub disabled_reason: &'static str,
}

/// Checks whether `snapshot` declares tensor `target` in its safetensors index
/// (`model.safetensors.index.json` / `consolidated.safetensors.index.json`) or
/// in any top-level `.safetensors` header without loading tensor payloads.
pub fn snapshot_contains_tensor(snapshot: &std::path::Path, target: &str) -> anyhow::Result<bool> {
    let index_name = cuteafd_loader_placement::plan::checkpoint::index_name(snapshot)?;
    let index_path = snapshot.join(&index_name);
    if index_path.is_file() {
        let index = cuteafd_loader_io::read_json_file::<serde_json::Value>(&index_path)?;
        return Ok(index
            .get("weight_map")
            .and_then(serde_json::Value::as_object)
            .is_some_and(|map| map.contains_key(target)));
    }
    if let Ok(entries) = std::fs::read_dir(snapshot) {
        let mut shards: Vec<_> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        shards.sort();
        for shard in shards {
            if let Ok(meta) = cuteafd_loader_io::read_safetensors_metadata(&shard) {
                if meta.iter().any(|t| t.name == target) {
                    return Ok(true);
                }
            }
        }
    }
    Ok(false)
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
            cuteafd_loader_placement::plan::names::indexed(name, prefix).is_some_and(|(layer, _)| layers.contains(&layer)))
    }
    /// Header-only routed storage evidence needed before opening a role. Names
    /// and formats remain family facts; the shared view owns the header pass.
    fn eager_expert_header(&self, _name: &str) -> bool { false }
    /// Shipping native trellis widths for the resident head borrowed by drafters.
    fn native_head_widths(&self) -> &'static [usize] { &[] }
    fn exlr8_execution(&self) -> Exlr8Execution { Exlr8Execution::default() }
    /// Base timing estimate and hard executor limits, consumed unchanged by
    /// shared planning, serving and golden. Pins bypass only the estimate.
    fn prefill_limits(&self) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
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
    /// Routed expert TP width used by `plan::fitq2::inspect` for `(sparks, rtx)`.
    /// Defaults to `rtx` when `sparks == 0` and `sparks` when `sparks > 0`;
    /// families using EP×TP sharding on Sparks (e.g. 8-Spark EP2×TP4) may override
    /// this to return the per-group TP width (e.g. `4`).
    fn fitq2_routed_tp(&self, sparks: usize, rtx: usize) -> usize {
        if sparks == 0 { rtx } else { sparks }
    }
    /// Opt a validated, expert-free FITQ manifest into the ordinary family
    /// placement path. The family must validate every logical record and use
    /// native FITQ slices in the same physical arena as its exact tensors.
    fn fitq2_dense_accounting(&self, _ctx: &super::fitq2::Fitq2PlanContext<'_>)
        -> anyhow::Result<Option<super::fitq2::ResidentAccounting>> { Ok(None) }

    /// Whether [`FamilyModel::placement`] prices a FITQ 2.0 package too, with its experts. The package then takes the
    /// family's ordinary path, with the components of [`Self::fitq2_components`]; its layout sets the experts'
    /// contract and the resident accounting.
    fn fitq2_family_layout(&self) -> bool { false }

    /// Whether the family runs every FITQ 2.0 package with the slot programs, also one whose codes fit a pair program.
    fn fitq2_slots_only(&self) -> bool { false }

    /// Continue from validated staging into the shared family solver for a deployment.
    fn fitq2_staged_layout(&self, _ctx: &super::fitq2::Fitq2PlanContext<'_>) -> bool { false }

    /// What a FITQ 2.0 package holds, by component, with the tensors that have no program as rejections.
    /// An error means the package itself is wrong. A family without a catalog returns nothing.
    fn fitq2_components(&self, _view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView)
        -> anyhow::Result<Vec<super::ComponentPlan>> { Ok(Vec::new()) }

    /// Dense FITQ weights use each family's existing shape and partition rules.
    /// None leaves the layout unpriced when the family has no such rules.
    fn fitq2_dense_slices(&self, _view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        _ranks: usize, _attention: cuteafd_loader_placement::placement::AttentionPlacement)
        -> anyhow::Result<Option<super::fitq2::DenseSlices>> { Ok(None) }
    /// Executable native FITQ 2.0 memory/staging plan seam.
    /// Returns `Ok(None)` while a family has inventory-only FITQ 2.0 support
    /// (preserving fail-closed admission). Families implementing native FITQ 2.0
    /// dense + routed staging override this to supply exact resident accounting
    /// (`other_bytes == 0`) and their solved `MemoryLayout`.
    fn fitq2_executable_plan(
        &self,
        _ctx: &super::fitq2::Fitq2PlanContext<'_>,
    ) -> anyhow::Result<Option<super::fitq2::ExecutablePlan>> {
        Ok(None)
    }
    fn runtime(&self) -> RuntimeStatus;
    /// Runtime reserves a shared host embedding cache via `with_media_headroom`
    /// when a bundled media tower is admitted.
    fn media_cache_headroom(&self) -> bool { false }
    /// Parses the checkpoint's configuration into the family's canonical model
    /// (the same parser its runtime uses), or the reason the runtime refuses it.
    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError>;
    fn classify(&self, spec: &ModelSpec, name: &str) -> Option<TensorRole>;
    /// Map a Spark expert layer ID (as carried in `WorkerSelection` and
    /// `Fp8ExpertTensors`) to its `ModelSpec::layers` index. Families whose
    /// checkpoint expert layer IDs are 1:1 with `spec.layers` keep the identity.
    fn spark_layer_to_spec_layer(&self, _spec: &ModelSpec, spark_layer: usize) -> Option<usize> {
        Some(spark_layer)
    }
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

    /// Declared native-MTP speculator policy for families whose bundled MTP uses
    /// shared depth/availability resolution in `cuteafd plan`.
    fn native_mtp(&self) -> Option<NativeMtpPolicy> {
        None
    }

    /// Whether `snapshot` carries this family's bundled native-MTP weights
    /// (inspects config and safetensors index/headers without reading tensor payloads).
    fn has_native_mtp_weights(&self, _snapshot: &std::path::Path) -> anyhow::Result<bool> {
        Ok(false)
    }

    /// Human-readable vision encoder attention kernel label for `cuteafd plan` output.
    fn vision_attention_label(&self) -> Option<&'static str> {
        None
    }

    /// Whether the Spark expert service (and the coordinator's local expert
    /// path) opens this family's routed experts through
    /// `read_expert_catalog`: the plan then runs it too, so the staging
    /// contract (storage maps, every projection's header) is checked as
    /// the service checks it.
    fn expert_catalog(&self) -> bool {
        false
    }

    /// Config-only check for `read_expert_catalog(snapshot)` before reading safetensors headers.
    fn matches_expert_catalog_config(&self, _config: &serde_json::Value) -> bool {
        false
    }

    /// Family-owned routed expert catalog reader.
    fn read_expert_catalog(
        &self,
        _snapshot: &std::path::Path,
        _config: &serde_json::Value,
        _checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::ExpertCatalog>> {
        None
    }

    /// Family-owned hybrid codec catalog reader (e.g., Kimi PMUL1x).
    fn read_hybrid_expert_catalog(
        &self,
        _view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::ExpertCatalog>> {
        None
    }

    /// Whether a PMUL1x candidate uses push delivery for this snapshot.
    /// Launch metadata derived directly from `config.json` without reading tensor headers.
    fn launch_description(&self, _config: &serde_json::Value) -> anyhow::Result<super::spec::LaunchDescription> {
        anyhow::bail!("unsupported launch description for {}", self.id())
    }

    fn pmul_uses_push(&self, _snapshot: &std::path::Path) -> anyhow::Result<bool> {
        Ok(false)
    }

    /// Family-specific attention-placement override (e.g., ERNIE 5.5 Flash).
    fn resolve_attention_placement(
        &self,
        _requested: Option<cuteafd_loader_placement::placement::AttentionPlacement>,
        _gpus: usize,
        _peer: bool,
    ) -> Option<Result<cuteafd_loader_placement::placement::AttentionPlacement, (String, &'static str)>> {
        None
    }

    /// Family-specific FP8 prefill route report (e.g., GLM 5.3 Flash).
    fn fp8_prefill_report(
        &self,
        _checkpoint: &Checkpoint,
        _policy: &super::fp8_prefill::Policy,
        _manifest: Option<&serde_json::Value>,
        _ranks: usize,
        _options: &super::layout::LayoutOptions,
    ) -> Option<anyhow::Result<Vec<super::fp8_prefill::Resolution>>> {
        None
    }

    /// Full host cache geometry override (e.g., ERNIE 5.5 Flash).
    fn host_cache_geometry(
        &self,
        _report: &super::PlanReport,
        _options: &super::layout::LayoutOptions,
        _checkpoint: &Checkpoint,
    ) -> Option<anyhow::Result<(cuteafd_core::prefix::HostCacheGeometry, u64, u64)>> {
        None
    }

    /// Placed cache geometry override for host prefix sizing (e.g., GLM 5.3 Flash).
    fn placed_cache_geometry(
        &self,
        _checkpoint: &Checkpoint,
        _options: &super::layout::LayoutOptions,
        _attention: cuteafd_loader_placement::placement::AttentionPlacement,
        _ranks: usize,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>> {
        None
    }

    /// Extra retained draft mark bytes in host prefix cache (e.g., MiMo DFlash).
    fn host_draft_mark_bytes(
        &self,
        _checkpoint: &Checkpoint,
        _options: &super::layout::LayoutOptions,
        _context: u64,
    ) -> anyhow::Result<u64> {
        Ok(0)
    }

    /// Post-resolution host prefix quota check (e.g., ERNIE 5.5 Flash).
    fn validate_host_quota(
        &self,
        _geometry: cuteafd_core::prefix::HostCacheGeometry,
        _bytes: u64,
        _unit_rows: u64,
    ) -> anyhow::Result<()> {
        Ok(())
    }

    /// Custom Spark host transport bytes (e.g., Muse Spark).
    fn host_spark_transport(
        &self,
        _report: &super::PlanReport,
        _options: &super::layout::LayoutOptions,
        _checkpoint: &Checkpoint,
        _ranks: usize,
    ) -> Option<anyhow::Result<[u64; 3]>> {
        None
    }

    /// Custom host staging bytes (e.g., Qwen4 upload arenas).
    fn host_staging_bytes(
        &self,
        _report: &super::PlanReport,
        _options: &super::layout::LayoutOptions,
        _checkpoint: &Checkpoint,
        _unit_rows: u64,
        _ranks: usize,
    ) -> Option<anyhow::Result<u64>> {
        None
    }

    /// Extra family-specific host memory items (e.g., Qwen4 mapped PLE table/row cache).
    fn host_extra_items(
        &self,
        _report: &super::PlanReport,
        _options: &super::layout::LayoutOptions,
        _checkpoint: &Checkpoint,
        _unit_rows: u64,
        _items: &mut Vec<cuteafd_core::memory_layout::Item>,
    ) -> anyhow::Result<()> {
        Ok(())
    }
}

