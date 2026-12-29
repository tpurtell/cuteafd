//! Qwen4-35B-A3B (qwen4_moe): the hybrid Qwen backbone (Gated DeltaNet with a QSA
//! full-attention layer every fourth, hyper-connections, PLE) with 256 per-expert routed
//! experts top-8: the official FP8 release (unit-major `qwen4moe:fp8` W8A8), or an MC EXL3
//! quant (MCG or MUL1 routed experts on the shared
//! EXL3 executor) with a BF16 original or K8/K6 compact trellis core view (#610, #619, #631), or the
//! original BF16 keep-list converted to block FP8 at load (fp8-compact, #613). Placement
//! is the shared `QwenMoe` recipe. A layout without a hardware result serves and warns (`measured`).
use super::qwen::{classify, vision_shape};
use cuteafd_loader_plan::plan::families::{bf16, bf16_or_f32, describe, leaf, require};
use crate::{families::qwen4::moe_fp8::Publication, families::qwen4::moe_fp8::Qwen4MoeFp8, families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config};
use crate::placement::families::qwen4::moe_experts::PACKAGE;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_io::formats::fitq2::slots::SlotPrograms;
use cuteafd_loader_placement::formats::fitq2::{fitq2_layer_codes, fitq2_routed_programs_of};
use cuteafd_loader_plan::{plan::family::ConfigError, plan::family::ExpertContract, plan::family::Family, plan::family::FamilyModel, plan::family::Hint, plan::family::RuntimeStatus};
use cuteafd_loader_placement::{plan::format::Encoding, plan::format::QuantOperand, plan::format::ScaleEncoding};
use cuteafd_loader_plan::plan::spec::*;

pub mod measured;
mod placement;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod mc_tests;
#[cfg(test)]
mod mc_dev_tests;
#[cfg(test)]
mod spark_tests;
#[cfg(test)]
mod spark_dev_tests;

pub struct Qwen4Moe;
pub static QWEN4_MOE: Qwen4Moe = Qwen4Moe;

/// Prefill and decode capacities of the qwen4moe core and routed programs.
pub const CAPACITIES: [u32; 5] = [64, 128, 2048, 2752, 4096];

/// Prefill wave limits for Qwen4 MoE: up to 4 waves with Spark experts
/// (`3 x 2752` default, plus `1 x 4096`, `2 x 4096`, `4 x 2048`), capped to 1
/// wave when running all-local on RTX.
pub fn prefill_limits(local: bool) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
    cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
        max_unit_rows: 4096,
        max_waves: if local { 1 } else { cuteafd_loader_placement::serving_capacity::prefill_waves::MAX_WAVES },
        capacities: &CAPACITIES,
        ..Default::default()
    }
}

impl Family for Qwen4Moe {
    fn fitq2_routed_tp(&self, sparks: usize, rtx: usize) -> usize {
        match sparks {
            0 => rtx,
            // 8 Sparks run EP2 x TP4 (width = 512 / 4 = 128, preserving rot_in = rot_out = 128).
            8 => 4,
            // 1/2/4 Sparks run pure intermediate TP (`sparks`); uneven Spark counts (3, 5, 6, 7)
            // return `sparks` so `routed_slices` fails closed on uneven K splits.
            n => n,
        }
    }

    fn fitq2_dense_slices(&self, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        ranks: usize, _attention: cuteafd_loader_placement::placement::AttentionPlacement)
        -> anyhow::Result<Option<cuteafd_loader_plan::plan::fitq2::DenseSlices>> {
        use cuteafd_loader_placement::formats::fitq2::dense_slices;
        use crate::families::qwen4::{core::expected, fitq2::FITQ2_DENSE_WIDTHS};
        use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
        let cfg = crate::families::qwen4::Qwen4Config::from_moe_hf(&view.config()?)?;
        // A whole-layer owner keeps each dense matrix intact.
        dense_slices(view, ranks, &expected(&cfg), FITQ2_DENSE_WIDTHS, |_| Some(CoreSplit::Whole)).map(Some)
    }

    fn fitq2_executable_plan(
        &self,
        ctx: &cuteafd_loader_plan::plan::fitq2::Fitq2PlanContext<'_>,
    ) -> anyhow::Result<Option<cuteafd_loader_plan::plan::fitq2::ExecutablePlan>> {
        crate::families::qwen4::fitq2::executable_plan(ctx)
    }

    fn launch_description(&self, config: &serde_json::Value) -> anyhow::Result<cuteafd_loader_plan::plan::spec::LaunchDescription> {
        let model_type = config.get("model_type").and_then(serde_json::Value::as_str).unwrap_or("?");
        if model_type != "qwen4_moe" { anyhow::bail!("not qwen4_moe"); }
        let cfg = crate::families::qwen4::Qwen4Config::from_moe_hf(config)?;
        Ok(cuteafd_loader_plan::plan::spec::LaunchDescription {
            family: "qwen4_moe", model_type: model_type.to_owned(), first_expert_layer: 0, last_expert_layer: Some(cfg.layers - 1),
        })
    }

    // Match checkpoint header selection for both legacy and per-view MTP cores.
    fn fp8_native_tensor(&self, _config: &serde_json::Value, name: &str) -> bool {
        name.starts_with("mtp.")
    }
    fn whole_expert_combine(&self) -> cuteafd_loader_plan::plan::family::WholeExpertCombine {
        cuteafd_loader_plan::plan::family::WholeExpertCombine::RoundRoutedThenAdd
    }
    fn decode_lanes(&self) -> cuteafd_loader_plan::plan::decode_lanes::LaneSupport {
        cuteafd_loader_plan::plan::decode_lanes::LaneSupport::One {
            reason: "Qwen4 MoE prices one decode slot per coordinator; a second lane's step workspaces and \
                Spark decode execution have no measured schedule yet (#744)",
        }
    }
    fn decode_rows(&self) -> cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport {
        cuteafd_loader_plan::plan::decode_rows::DecodeRowSupport::fixed(
            64,
            3,
            "the Qwen4 MoE recipe admits one 64-row decode slot (qwen4moe_*_m64 and 64-row routed programs)",
        )
    }
    fn spark_decode(&self) -> Option<cuteafd_loader_plan::plan::spark_executions::SparkDecode> {
        Some(cuteafd_loader_plan::plan::spark_executions::SparkDecode { rows: 64 })
    }
    fn prefill_limits(&self) -> cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillLimits {
        prefill_limits(false)
    }
    fn id(&self) -> &'static str {
        "qwen4_moe"
    }
    fn runtime(&self) -> RuntimeStatus {
        RuntimeStatus::Serving
    }
    fn host_draft_mark_bytes(&self, _: &Checkpoint, options: &cuteafd_loader_plan::plan::layout::LayoutOptions, _: u64)
        -> anyhow::Result<u64> {
        let Some(snapshot) = options.qwen4_moe_drafter_snapshot.as_deref().filter(|_| options.keeps_draft(self.id())) else { return Ok(0) };
        Ok(crate::families::qwen4::draft_prefix::ParsedDrafter::read(snapshot)?.config().ring_bytes(options.draft_kv_cache))
    }
    fn media_cache_headroom(&self) -> bool {
        true
    }
    fn optional(&self, component: Component) -> bool {
        matches!(component, Component::Speculator | Component::SpeculatorExpert | Component::Vision)
    }
    fn detect(&self, checkpoint: &Checkpoint) -> bool {
        checkpoint.architectures().iter().any(|arch| arch == "Qwen4MoeForConditionalGeneration")
    }

    fn open(&self, checkpoint: &Checkpoint) -> Result<Box<dyn FamilyModel>, ConfigError> {
        let cfg = Qwen4MoeFp8::geometry(&checkpoint.config).map_err(|e| ConfigError(e.to_string()))?;
        let publication = Qwen4MoeFp8::publication(&checkpoint.config).map_err(|e| ConfigError(e.to_string()))?;
        if publication == Publication::Fitq2 {
            return Err(ConfigError(
                "Qwen4 MoE native FITQ 2.0 checkpoints are validated via Qwen4Fitq2Catalog::open \
                 (fitq_manifest.json), not the generic HF/MC Family::open path (no MC views or \
                 fp8-compact fallback)".into(),
            ));
        }
        let codebook = match publication {
            Publication::Exl3 => Some(Qwen4MoeFp8::mc_codebook(&checkpoint.config).map_err(|e| ConfigError(e.to_string()))?),
            Publication::Fp8 => None,
            Publication::Fitq2 => unreachable!("Publication::Fitq2 rejected above"),
        };
        let layers = (0..cfg.layers)
            .map(|layer| match cfg.attention[layer] {
                Qwen4Attention::Gdn => LayerSpec { attention: AttentionKind::GatedDeltaNet, ffn: FfnKind::Moe, rope: None },
                Qwen4Attention::Full => LayerSpec {
                    attention: AttentionKind::Gqa { heads: cfg.heads, kv_heads: cfg.kv_heads, head_dim: cfg.head_dim },
                    ffn: FfnKind::Moe,
                    rope: Some(RopeSpec { dims: cfg.rope_dim, theta: cfg.rope_theta }),
                },
            })
            .collect();
        let spec = ModelSpec {
            family: "qwen4_moe",
            architecture: checkpoint.architectures().first().cloned().unwrap_or_default(),
            hidden: cfg.hidden,
            vocab: cfg.vocab_size,
            layers,
            moe: Some(MoeSpec {
                experts: cfg.experts,
                top_k: cfg.topk,
                intermediate: cfg.moe_intermediate,
                shared_experts: 1,
                shared_intermediate: cfg.shared_intermediate,
                scoring: "softmax".into(),
                routed_scaling: None,
                groups: None,
            }),
            speculator: (cfg.mtp_layers > 0).then_some(SpeculatorSpec::NativeMtp { layers: cfg.mtp_layers }),
            tables: vec![MappedTableSpec { name: "ple-ngram".into(), layers: cfg.ple_layers.clone() }],
            vision: checkpoint.config.get("vision_config").is_some(),
            notes: vec![format!(
                "hyper-connections {} (low rank {}), indexer budget {}; routed experts {}",
                cfg.hc_count, cfg.hc_lowrank, cfg.index_budget, match publication {
                    Publication::Fp8 => format!("{PACKAGE} (per-expert E4M3 with FP32 128x128 scales, W8A8)"),
                    Publication::Exl3 => "MC EXL3 K2/K3/K4/K5 (exl3-qwen4moe packages, BF16 token rows)".into(),
                    Publication::Fitq2 => "native FITQ 2.0 (fitq_manifest.json, per-projection dense codes, rot_in=rot_out=128, FP32 row scales)".into(),
                }
            )],
        };
        Ok(Box::new(Model { cfg, spec, publication, codebook, fitq_slots: checkpoint_fitq_slots(checkpoint)
            .map_err(|e| format!("{e:#}")), core_view: checkpoint.core_view() }))
    }

    fn classify(&self, _spec: &ModelSpec, name: &str) -> Option<TensorRole> {
        // A compact view stores the head as one trellis module (`lm_head.{trellis, suh, svh,
        // mcg|mul1|fitq}`), not `lm_head.weight`; `accepts` checks its storage.
        if name.starts_with("lm_head.") {
            return Some(TensorRole::new(Component::LmHead));
        }
        classify(name)
    }

    fn component_hint(&self, component: Component) -> Option<Hint> {
        let (what, how) = match component {
            Component::RoutedExpert => (
                "256 experts top-8 (hidden 2048, intermediate 512, SiLU unclamped) outside the official FP8 or \
                    MC EXL3 storage".to_string(),
                format!("{PACKAGE} runs per-expert E4M3 with FP32 128x128 scales as W8A8 rank units; MC quants \
                    run per-expert EXL3 MCG or MUL1 on the \
                    exl3-qwen4moe packages.")
            ),
            Component::Speculator | Component::SpeculatorExpert => (
                "native MTP layer (layer-0 BF16 core + 256 routed experts in the publication's expert storage) \
                    outside the official or MC contract".to_string(),
                format!("Qwen4 MoE native MTP accepts the 29 BF16 layer-0 dense tensors and 256 routed experts on \
                    mtp.layers.0: {PACKAGE} in the official FP8 release, the target's EXL3 codebook at a width its routed package decodes in an MC quant."),
            ),
            Component::Vision => (
                "Qwen resident BF16 ViT with native-id M-RoPE".to_string(),
                "27 blocks, H1152, merger output H2048; the bundled tower's device encode is unqualified (#779)."
                    .to_string(),
            ),
            Component::MappedTable | Component::TableProjection => (
                "PLE n-gram table outside unscaled E4M3 shards with one BF16 scale".to_string(),
                "qwen4moe_ple_fp8 gathers 16 rows of 128 per token from the mapped host table.".to_string(),
            ),
            _ => (
                format!("{} tensors in a format other than BF16", component.label()),
                "The qwen4moe coordinator programs take the publication's BF16 core weights.".to_string(),
            ),
        };
        Some(Hint { what, how })
    }


    fn matches_expert_catalog_config(&self, config: &serde_json::Value) -> bool {
        config.get("model_type").and_then(serde_json::Value::as_str) == Some("qwen4_moe")
    }
    fn read_expert_catalog(
        &self,
        snapshot: &std::path::Path,
        config: &serde_json::Value,
        checkpoint: Option<&Checkpoint>,
    ) -> Option<anyhow::Result<cuteafd_loader_placement::OfficialV41Catalog>> {
        Some((|| {
            let cfg = crate::families::qwen4::Qwen4Config::from_moe_hf(config)?;
            let shape = cuteafd_loader_io::RoutedExpertShape {
                layers: cfg.layers, first_layer: 0, experts: cfg.experts, topk: cfg.topk,
                hidden: cfg.hidden, intermediate: cfg.moe_intermediate,
                draft_stages: 0, draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped,
            };
            match config["quantization_config"]["quant_method"].as_str() {
                // The decoder tiers follow the target layers' stored widths: k23 (K2 or K3) or k45 (K4 or
                // K5) for MCG/MUL1. The first
                // preferred pair that covers the stored bits wins: a uniform K3 lands on k23's K3 tier (its
                // own family would be [3, 4], which no package ships) and a uniform K5 on k45's K5 tier.
                Some("exl3") => cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3_catalog_or_read(snapshot, shape, &[2, 3, 4, 5], checkpoint),
                Some("fp8") => anyhow::bail!("Qwen4 MoE FP8 routed experts are the unit-major qwen4moe:fp8 sets                     (ExpertSources), not an expert catalog"),
                other => anyhow::bail!("Qwen4 MoE routed experts stored as {other:?} have no expert package: serve the                     official FP8 release or an MC EXL3 quant (wrldsuksgo2mars/Qwen4-35B-A3B-*-K<n>-MC)"),
            }
        })())
    }
}

struct Model {
    // Keep the descriptor available for role discovery on partial downloads.
    fitq_slots: Result<Option<SlotPrograms>, String>,
    cfg: Qwen4Config,
    spec: ModelSpec,
    publication: Publication,
    /// An MC checkpoint's EXL3 codebook (routed experts and compact core share it).
    codebook: Option<cuteafd_loader_io::formats::exl3_storage::Exl3Codebook>,
    /// The selected core view: fixes the keep-list's storage (BF16 at `original`, K8/K6
    /// trellis at `k8-compact`/`k6-compact`).
    core_view: cuteafd_loader_placement::plan::checkpoint::CoreView,
}

impl Model {
    /// The trellis width the selected view stores the keep-list at (`None`: BF16).
    fn compact_width(&self) -> Option<usize> {
        match self.core_view {
            cuteafd_loader_placement::plan::checkpoint::CoreView::K8Compact => Some(8),
            cuteafd_loader_placement::plan::checkpoint::CoreView::K6Compact => Some(6),
            _ => None,
        }
    }
}

impl FamilyModel for Model {
    /// The QwenMoe recipe owns host admission (the shared Qwen host ledger) and the prefill shape.
    fn contract_admission(&self) -> bool {
        true
    }

    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn mapped_only_table_placement(&self, checkpoint: &Checkpoint)
        -> Option<cuteafd_loader_io::formats::mapped_preload::MappedPlacement> {
        Some(Qwen4MoeFp8::mapped_ple_headers(checkpoint, &self.cfg).unwrap_or_else(|error| {
            cuteafd_loader_io::formats::mapped_preload::MappedPlacement {
                reason: format!("Qwen4 MoE PLE headers unverified: {error}"),
                ..Default::default()
            }
        }))
    }

    fn placement(&self, input: &cuteafd_loader_plan::plan::PlanInput, report: &mut cuteafd_loader_plan::plan::PlanReport,
        options: &mut cuteafd_loader_plan::plan::layout::LayoutOptions, requested: cuteafd_loader_plan::plan::ExpertPlacement)
        -> Option<anyhow::Result<cuteafd_core::memory_layout::MemoryLayout>> {
        Some(Ok(placement::layout(&self.cfg, input, report, options, requested)))
    }

    /// Budget-free cache geometry report.
    ///
    /// For 2 coordinator ranks, aggregate whole-model totals (`persistent_unit_bytes`,
    /// `active_state_per_sequence_bytes`, `retained_mark_bytes`) are invariant across every
    /// contiguous layer cut `1..self.cfg.layers`. Individual per-rank splits reported here
    /// use an illustrative balanced midpoint cut (`self.cfg.layers / 2`), not a rank-exact
    /// placement commitment; actual per-rank layer ownership is solved across all legal
    /// contiguous cuts by [`crate::placement::families::qwen4::moe_plan::QwenMoe`] and
    /// reported in the solved per-rank phase ledger.
    fn cache_geometry(&self, options: cuteafd_loader_placement::serving_capacity::CacheOptions)
        -> Result<Option<cuteafd_loader_placement::serving_capacity::FamilyCacheGeometry>, cuteafd_loader_placement::serving_capacity::CacheGeometryError> {
        use cuteafd_loader_placement::serving_capacity::CacheGeometryError;
        use crate::serving_capacity::qwen_cache_geometry_rows_for_moe_rht128;
        use crate::{serving_capacity::qwen_graphs::qwen_cache_geometry_placed_rows, serving_capacity::qwen_graphs::qwen_cache_geometry_placed_rows_bms_candidate};
        if !(1..=2).contains(&options.coordinator_ranks) || options.native_mtp_layers > 1 {
            return Err(CacheGeometryError::Unsupported {
                family: "qwen4_moe",
                what: "supports 1 or 2 coordinator ranks and at most one native MTP layer",
            });
        }
        let mtp = options.native_mtp_layers == 1;
        if options.coordinator_ranks == 1 {
            qwen_cache_geometry_rows_for_moe_rht128(
                &self.cfg, self.cfg.layers, mtp, options.qwen_kv, 64, 1, 0,
            )
                .map_err(|error| CacheGeometryError::Unsupported {
                    family: "qwen4_moe",
                    what: if error.to_string().contains("kv") { "unsupported Qwen4 MoE KV format" } else { "invalid Qwen4 MoE cache geometry" },
                })
                .map(Some)
        } else if options.attention_placement == Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads) {
            crate::serving_capacity::qwen_cache_geometry_heads_rows(
                &self.cfg, self.cfg.layers, mtp, options.qwen_kv, 64,
            ).map(Some)
        } else {
            // Illustrative balanced midpoint split for budget-free shape reporting;
            // the placement solver searches all contiguous cuts `1..self.cfg.layers`.
            let illustrative_balanced_cut = self.cfg.layers / 2;
            let owners: Vec<_> = (0..self.cfg.layers)
                .map(|layer| usize::from(layer >= illustrative_balanced_cut))
                .collect();
            let allow_rotated = crate::placement::families::qwen4::moe_plan::is_public_rht128_i4mr(
                2, 0, options.qwen_kv,
            );
            let geom = if allow_rotated {
                qwen_cache_geometry_placed_rows_bms_candidate(&self.cfg, &owners, mtp, options.qwen_kv, 64)
            } else {
                qwen_cache_geometry_placed_rows(&self.cfg, &owners, mtp, options.qwen_kv, 64)
            };
            geom
                .map_err(|_| CacheGeometryError::Unsupported {
                    family: "qwen4_moe",
                    what: "invalid Qwen4 MoE dual-rank cache geometry",
                })
                .map(Some)
        }
    }

    fn accepts(&self, role: &TensorRole, stem: &str, operand: &mut QuantOperand) -> Result<(), String> {
        let name = leaf(stem);
        match role.component {
            Component::Speculator => {
                if self.cfg.mtp_layers != 1 {
                    return Err(format!("Qwen4 MoE native MTP requires exactly 1 MTP layer, found {}", self.cfg.mtp_layers));
                }
                let shape = mtp_dense_shape(&self.cfg, stem)
                    .ok_or_else(|| format!("{stem} is not a Qwen4 MoE layer-0 native MTP tensor"))?;
                require(operand.is_plain(&[Encoding::Bf16]) && operand.logical == shape, ||
                    format!("{stem} needs BF16 {shape:?}, found {}", describe(operand)))
            }
            Component::SpeculatorExpert => {
                if self.cfg.mtp_layers != 1 {
                    return Err(format!("Qwen4 MoE native MTP requires exactly 1 MTP layer, found {}", self.cfg.mtp_layers));
                }
                if self.publication == Publication::Exl3 && operand.exl3_codebook().is_none() {
                    return Err("Qwen4 MoE native MTP requires EXL3 draft experts; BF16 fused stacks require DFlash2 or off".into());
                }
                let shape = mtp_expert_shape(&self.cfg, stem)
                    .ok_or_else(|| format!("{stem} is not a Qwen4 MoE layer-0 native MTP routed expert"))?;
                require(operand.logical == shape, || format!("MTP experts are {shape:?}, found {}", describe(operand)))?;
                match self.publication {
                    Publication::Fp8 => require(operand.is_fp8_block(128, &[ScaleEncoding::F32]), ||
                        format!("{PACKAGE} MTP runs E4M3 with FP32 128x128 scales; found {}", describe(operand))),
                    // The MTP layer's experts run whole on RTX rank 0 from the target's package (#615).
                    Publication::Exl3 => mc_routed(&self.fitq_slots, operand, "MC native MTP experts"),
                    Publication::Fitq2 => Err("native FITQ 2.0 MTP experts are inactive and inventoried via fitq_manifest.json".into()),
                }
            }
            Component::Vision => {
                let shape = vision_shape(stem, self.cfg.hidden)
                    .ok_or_else(|| format!("{stem} is not read by the resident Qwen tower"))?;
                require(operand.is_plain(&[Encoding::Bf16]) && operand.logical == shape, ||
                    format!("{stem} needs BF16 {shape:?}, found {}", describe(operand)))
            }
            Component::RoutedExpert => {
                let shape = cuteafd_loader_plan::plan::families::routed_shape(stem, self.cfg.hidden, self.cfg.moe_intermediate)
                    .ok_or("not a routed projection (gate/up/down_proj)")?;
                require(operand.logical == shape, || format!("experts are {shape:?}, found {}", describe(operand)))?;
                match self.publication {
                    Publication::Fp8 => require(operand.is_fp8_block(128, &[ScaleEncoding::F32]), ||
                        format!("{PACKAGE} runs E4M3 with FP32 128x128 scales; found {}", describe(operand))),
                    Publication::Exl3 => mc_routed(&self.fitq_slots, operand, "MC routed experts"),
                    Publication::Fitq2 => Err("native FITQ 2.0 routed experts are validated via Qwen4Fitq2Catalog (fitq_manifest.json)".into()),
                }
            }
            // Compact core views (k8-compact, k6-compact): every keep-list projection is one whole
            // EXL3 trellis module at K6 or K8 in the routed experts' codebook.
            _ if operand.exl3_codebook().is_some() => {
                use crate::{families::qwen4::core::compact_core_shape, families::qwen4::core::COMPACT_CORE_WIDTHS};
                let (bits, codebook) = operand.exl3_codebook().expect("trellis operand");
                let bits = cuteafd_loader_io::formats::exl3_storage::core_width(bits);
                let shape = compact_core_shape(&self.cfg, stem)
                    .ok_or_else(|| format!("{stem}: outside the Qwen4 MoE trellis core keep-list"))?;
                let declared = self.codebook.filter(|_| self.publication == Publication::Exl3).ok_or_else(|| format!(
                    "{stem}: a trellis core needs an MC EXL3 checkpoint (the official FP8 core is BF16; \
                     native FITQ 2.0 uses Qwen4Fitq2Catalog / fitq_manifest.json with no MC views)"))?;
                require(COMPACT_CORE_WIDTHS.contains(&bits), || format!(
                    "{stem}: Qwen4 MoE compact cores store K6 or K8 trellis; found K{bits}"))?;
                let width = self.compact_width().ok_or_else(|| format!("{stem}: CORE_VIEW={} stores the Qwen4 MoE \
                    core keep-list in BF16, found K{bits} trellis", self.core_view.name()))?;
                require(bits == width, || format!("{stem}: CORE_VIEW={} requires K{width} trellis, found K{bits}",
                    self.core_view.name()))?;
                require(codebook == declared, || format!("{stem}: trellis core codebook {}, the checkpoint \
                    declares {}", codebook.marker(), declared.marker()))?;
                require(operand.logical == shape, || format!("{stem}: trellis core is {shape:?}, found {}",
                    describe(operand)))
            }
            // fp8-compact converts the original view's BF16 keep-list at load (row-major E4M3,
            // FP32 128x128 block scales): each source must be the BF16 [out, in] matrix itself.
            _ if self.core_view == cuteafd_loader_placement::plan::checkpoint::CoreView::Fp8Compact
                && crate::families::qwen4::core::compact_core_shape(&self.cfg, stem).is_some() => {
                let shape = crate::families::qwen4::core::compact_core_shape(&self.cfg, stem).expect("keep-list stem");
                require(self.publication == Publication::Exl3 && self.codebook.is_some(), || format!(
                    "{stem}: CORE_VIEW=fp8-compact needs an MC EXL3 checkpoint (the official FP8 \
                     publication and native FITQ 2.0 have no fp8-compact view)"))?;
                require(operand.is_plain(&[Encoding::Bf16]) && operand.logical == shape, || format!(
                    "{stem}: CORE_VIEW=fp8-compact converts the BF16 {shape:?} keep-list projection to block FP8; \
                     found {}", describe(operand)))
            }
            // A compact view stores the whole keep-list as trellis: a native operand there is
            // not the view the engine would select.
            _ if self.compact_width().is_some()
                && crate::families::qwen4::core::compact_core_shape(&self.cfg, stem).is_some() => {
                if self.publication != Publication::Exl3 {
                    return Err(format!(
                        "{stem}: CORE_VIEW={} needs an MC EXL3 checkpoint (official FP8 and native FITQ 2.0 \
                         have no MC compact views)",
                        self.core_view.name()
                    ));
                }
                Err(format!(
                    "{stem}: CORE_VIEW={} stores this Qwen4 MoE keep-list projection as K{} trellis; found {}",
                    self.core_view.name(), self.compact_width().unwrap_or_default(), describe(operand)))
            }
            // Unscaled E4M3 table shards with one BF16 scale, and the integer hash parameters.
            Component::MappedTable => require(
                operand.is_plain(&[Encoding::E4m3, Encoding::Bf16]) || matches!(operand.encoding, Encoding::Int { .. }),
                || format!("PLE table data must be unscaled E4M3 shards, a BF16 scale or integer; found {}",
                    describe(operand)),
            ),
            _ if matches!(name, "conv1d" | "A_log" | "dt_bias") => bf16_or_f32(operand, name),
            _ => bf16(operand, "qwen4moe coordinator tensors"),
        }
    }

    fn experts(&self, operand: &QuantOperand) -> Option<ExpertContract> {
        let geometry = cuteafd_core::ExpertGeometry {
            hidden: self.cfg.hidden as u32,
            experts: self.cfg.experts as u32,
            topk: self.cfg.topk as u32,
            intermediate: self.cfg.moe_intermediate as u32,
            layers: self.cfg.layers as u32,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped,
        };
        if geometry != cuteafd_core::ExpertGeometry::QWEN4_MOE {
            return None;
        }
        if let Some((bits, codebook)) = operand.exl3_codebook().filter(|_| self.publication == Publication::Exl3) {
            let package = mc_package(*self.fitq_slots.as_ref().ok()?, bits, codebook)?;
            return Some(ExpertContract {
                // Spark ranks require an even H128 split of a measured package.
                spark_worlds: cuteafd_loader_placement::plan::experts_core::spark_worlds(&package, self.cfg.moe_intermediate),
                package,
                block: 128,
                local: Ok("serve-qwen4 (shared EXL3 whole / TP2 executor over exl3-qwen4moe packages, \
                    1 or 2 RTX)".into()),
            });
        }
        (self.publication == Publication::Fp8 && operand.is_fp8_block(128, &[ScaleEncoding::F32]))
            .then(|| ExpertContract {
                package: PACKAGE.into(),
                block: 128,
                // Every rank map the package declares; program coverage is the recipe's own gap.
                spark_worlds: cuteafd_loader_placement::plan::experts_core::TRANSPORT_WORLDS.to_vec(),
                local: Ok("serve-qwen4 (resident qwen4moe:fp8 RTX ranks through the QwenMoe recipe)".into()),
            })
    }
}

/// An MC EXL3 routed operand (target or MTP layer) at a width some qwen4moe package decodes
/// ([`mc_package`]); whether the target's package decodes the MTP layer's width is checked
/// where the package is known (`moe_plan::Exl3Experts::with_mtp`).
fn mc_routed(fitq_slots: &Result<Option<SlotPrograms>, String>, operand: &QuantOperand, what: &str) -> Result<(), String> {
    let fitq_slots = *fitq_slots.as_ref().map_err(Clone::clone)?;
    require(operand.exl3_codebook().is_some_and(|(bits, codebook)| mc_package(fitq_slots, bits, codebook).is_some()),
        || format!(
        "{what} run EXL3 K4/K5 MCG or MUL1 (qwen4moe:exl3-k45[-mul1]), K2/K3 MCG or MUL1 \
         (qwen4moe:exl3-k23[-mul1]) or the target's FITQ 2.0 slot class {:?}, found {}",
        fitq_slots.map(|slots| slots.class.name()), describe(operand)))
}

/// The slot programs of the backbone's routed codes, before the family is queried about individual operands.
/// Native MTP and dense/core projections cannot select this package.
fn checkpoint_fitq_slots(checkpoint: &Checkpoint) -> anyhow::Result<Option<SlotPrograms>> {
    let Some(view) = checkpoint.view.as_ref().filter(|view| view.fitq2().is_some()) else {
        return Ok(None);
    };
    let codes = fitq2_layer_codes(view)?;
    if codes.is_empty() {
        return Ok(None);
    }
    Ok(Some(fitq2_routed_programs_of(&codes, true)?))
}

fn mc_package(fitq_slots: Option<SlotPrograms>, bits: usize, codebook: cuteafd_loader_io::Exl3Codebook) -> Option<String> {
    if codebook.is_fitq() {
        let class = fitq_slots?.class;
        return class.codes().contains(&bits).then(|| crate::families::qwen4::fitq2::planner_package_key(class.menu()));
    }
    let tiers = match bits {
        4 | 5 => "k45",
        2 | 3 => "k23",
        _ => return None,
    };
    Some(format!("qwen4moe:exl3-{tiers}{}", codebook.package_suffix()))
}

/// Exact shapes for the 29 non-routed BF16 tensors of Qwen4 MoE's single native
/// MTP layer (`mtp.*` and `mtp.layers.0.*`). Extra layers and unknown stems return `None`.
pub(crate) fn mtp_dense_shape(cfg: &Qwen4Config, stem: &str) -> Option<Vec<usize>> {
    let hc = cfg.hc_width();
    let shape: Vec<usize> = match stem {
        "mtp.pre_fc_norm_hidden" | "mtp.hyper_connection_mixer.hc_norm" => vec![hc],
        "mtp.pre_fc_norm_embedding" => vec![cfg.hidden],
        "mtp.fc_hidden" | "mtp.fc_embedding" => vec![cfg.hidden, cfg.hidden],
        "mtp.hyper_connection_mixer.input_mix_weight_down" => vec![cfg.hc_lowrank, hc],
        "mtp.hyper_connection_mixer.input_mix_weight_up" => vec![hc, cfg.hc_lowrank],
        _ => {
            let rest = stem.strip_prefix("mtp.layers.0.")?;
            match rest {
                "attn_hyper_connection.hc_norm" | "mlp_hyper_connection.hc_norm" => vec![hc],
                "attn_hyper_connection.input_mix_weight_down"
                | "mlp_hyper_connection.input_mix_weight_down" => vec![cfg.hc_lowrank, hc],
                "attn_hyper_connection.block_inject_weight"
                | "mlp_hyper_connection.block_inject_weight" => vec![cfg.hc_count, hc],
                "attn_hyper_connection.input_mix_weight_up"
                | "mlp_hyper_connection.input_mix_weight_up" => vec![hc, cfg.hc_lowrank],
                "self_attn.q_norm" | "self_attn.k_norm" => vec![cfg.head_dim],
                "self_attn.indexer.q_layernorm" | "self_attn.indexer.k_layernorm" => vec![cfg.index_head_dim],
                "self_attn.q_proj" => vec![cfg.heads * cfg.head_dim * 2, cfg.hidden],
                "self_attn.k_proj" | "self_attn.v_proj" => vec![cfg.kv_heads * cfg.head_dim, cfg.hidden],
                "self_attn.indexer.index_qk_proj" => vec![(cfg.index_heads + 1) * cfg.index_head_dim, cfg.hidden],
                "self_attn.o_proj" => vec![cfg.hidden, cfg.heads * cfg.head_dim],
                "mlp.gate" => vec![cfg.experts, cfg.hidden],
                "mlp.shared_expert.gate_proj" | "mlp.shared_expert.up_proj" => {
                    vec![cfg.shared_intermediate, cfg.hidden]
                }
                "mlp.shared_expert_gate" => vec![1, cfg.hidden],
                "mlp.shared_expert.down_proj" => vec![cfg.hidden, cfg.shared_intermediate],
                _ => return None,
            }
        }
    };
    Some(shape)
}

/// Exact shapes for layer-0 native MTP routed experts (`mtp.layers.0.mlp.experts.{e}.{gate,up,down}_proj`).
fn mtp_expert_shape(cfg: &Qwen4Config, stem: &str) -> Option<[usize; 2]> {
    let rest = stem.strip_prefix("mtp.layers.0.mlp.experts.")?;
    let (expert_str, proj) = rest.split_once('.')?;
    if expert_str.is_empty() || !expert_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let expert: usize = expert_str.parse().ok()?;
    if expert >= cfg.experts {
        return None;
    }
    match proj {
        "gate_proj" | "up_proj" => Some([cfg.moe_intermediate, cfg.hidden]),
        "down_proj" => Some([cfg.hidden, cfg.moe_intermediate]),
        _ => None,
    }
}
